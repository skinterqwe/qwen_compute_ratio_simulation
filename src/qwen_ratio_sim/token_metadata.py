"""Ownership of the logical rows and tiles emitted by a batched layer."""
from .model import ResourceKind
from .operators import ceildiv, gemm_work_report


def executed_kv_stop(impl, visible, bucket_span, kv_block):
    """Physical key endpoint for one query block, before native MMA tile rounding."""
    if impl == "unfused":
        return bucket_span
    return min(bucket_span, ceildiv(visible, kv_block) * kv_block)


def bucket_work(chunks, members, impl, causal, q_block, kv_block):
    """Count distinct physical KV positions once per request, plus query-key pairs per head."""
    contexts = [sum(chunks[i]) for i in members]
    span = max(contexts)
    physical = []
    useful_pairs = scheduled_pairs = bucket_pairs = 0
    for i, context in zip(members, contexts):
        rows, past = chunks[i]
        # The last query block reaches the end of the request (causal or full).
        physical.append(executed_kv_stop(impl, context, span, kv_block))
        useful_pairs += rows*past + rows*(rows+1)//2 if causal else rows*context
        for q in range(0, rows, q_block):
            n = min(rows - q, q_block)
            visible = past + q + n if causal else context
            stop = executed_kv_stop(impl, visible, span, kv_block)
            scheduled_pairs += n * stop
            bucket_pairs += n * max(0, stop - context)
    return dict(bucket_span=span, nominal_allocated_rows=span * len(members),
                physical_rows_per_request=physical,
                useful_query_key_pairs_per_head=useful_pairs,
                executed_query_key_pairs_per_head=scheduled_pairs,
                bucket_padding_pairs_per_head=bucket_pairs)


class TokenMetadata:
    def __init__(self, resources, layer, chunks, phases):
        self.resources = resources
        self.layer = layer
        self.requests = [dict(request_id=i, phase=phase, past_tokens=past, query_tokens=n, kv_tokens=past+n)
                         for i, ((n, past), phase) in enumerate(zip(chunks, phases))]
        self.nodes = {}
        self.terminal_nodes = {}
        self.batch_groups = []

    def group(self, kind, index, members, before, physical, **extra):
        group_id = f"{kind}:{index}"
        logical = sum(before)
        self.batch_groups.append(dict(batch_group=group_id, kind=kind, requests=list(members),
                                      rows_before_merge=before, logical_rows=logical, allocated_rows=physical,
                                      padding_ratio=(physical-logical)/physical, **extra))
        return group_id

    def node(self, name, ranges, group, output_state, tile, merge=False):
        self.nodes[name] = dict(layer=self.layer, token_ranges=ranges, batch_group=group,
                                output_state=output_state, tile=tile, is_split_k_merge=merge)

    def linear_nodes(self, stages, ranges, group, packed_start):
        tile = dict(packed_start=packed_start, packed_rows=sum(end-start for _, start, end in ranges))
        for stage in stages:
            self.node(stage.name, ranges, group, stage.name.rsplit("/", 1)[-1], tile)

    def attention_nodes(self, private, first_stage, request, q, length, group, physical_kv):
        info = self.requests[request]
        start = info["past_tokens"] + q
        for stage in private.stages[first_stage:]:
            tag = private.tile_tags.get(stage.name, {})
            ranges = [(request, start, start + length)]
            if "position" in tag:
                position = info["past_tokens"] + tag["position"]
                ranges = [(request, position, position + 1)]
            tile = {"query_range": [start, start + length]}
            if not private.linear:
                tile.update(logical_context=info["kv_tokens"], bucket_context=physical_kv)
                for key in ("kv_start", "kv_stop", "kv_physical_stop", "partition", "partitions"):
                    if key in tag:
                        tile[key] = tag[key]
                if private.shape.resolved_attention_impl == "unfused":
                    tile.update(kv_start=0, kv_stop=info["kv_tokens"], kv_physical_stop=physical_kv)
            self.node(f"request{request}/{stage.name}", ranges, group,
                      tag.get("state", stage.name.rsplit("/", 1)[-1]), tile, tag.get("merge", False))

    def report(self, graph):
        geometry = gemm_work_report(graph)["stages"]
        for stage in graph:
            node = self.nodes[stage.name]
            node.update(operator=stage.operator, kernel=stage.kernel or stage.operator, resource=stage.resource.value,
                        deps=stage.deps, parallelism=stage.parallelism,
                        slots_per_full_wave=min(stage.parallelism, self.resources.slots[stage.resource])
                        if stage.allocated_work else 0,
                        useful_work=stage.useful_work, allocated_work=stage.allocated_work)
            if stage.name in geometry:
                node["tile"] = dict(node["tile"], gemm=geometry[stage.name])
            elif stage.allocated_work:
                width = self.resources.tiles.sfu_vector if stage.resource == ResourceKind.SFU else self.resources.tiles.cuda_vector
                node["tile"] = dict(node["tile"], vector_width=width,
                                    allocated_vectors=ceildiv(int(stage.allocated_work), width))
        return dict(nodes=self.nodes, terminal_nodes=self.terminal_nodes, batch_groups=self.batch_groups,
                    requests=self.requests)
