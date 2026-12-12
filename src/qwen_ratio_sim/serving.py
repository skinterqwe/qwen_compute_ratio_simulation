"""Iteration-level batching with request-private attention and shared linear layers."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from math import isfinite
from random import Random

from .model import ResourceKind, Stage, TaskGraph
from .operators import BlockBuilder, MAX_STAGES, block_starts, ceildiv
from .scheduler import simulate
from .service_metrics import ServiceResources, phase_row_counts, request_metrics, template_instances
from .token_metadata import TokenMetadata, bucket_work


@dataclass
class Request:
    index: int
    prompt: int
    arrival: float
    admitted: float = 0.
    consumed: int = 0
    tokens: list = field(default_factory=list)


@dataclass
class BatchLayout:
    linear: list
    attention: list

    @classmethod
    def build(cls, chunks, phases, linear_merge, context_bucket_size):
        if linear_merge not in ("all", "phase", "request"):
            raise ValueError("linear_merge must be all, phase or request")
        if type(context_bucket_size) is not int or context_bucket_size < 0:
            raise ValueError("context_bucket_size must be a nonnegative integer")
        if len(phases) != len(chunks):
            raise ValueError("each request needs a phase")
        linear, attention = {}, {}
        for index, ((length, past), phase) in enumerate(zip(chunks, phases)):
            if linear_merge == "request":
                key = index
            elif linear_merge == "phase":
                key = phase
            else:
                key = "all"
            linear.setdefault(key, []).append(index)
            bucket = ceildiv(length + past, context_bucket_size) if context_bucket_size else index
            attention.setdefault(bucket, []).append(index)
        return cls(list(linear.values()), list(attention.values()))


def _batch_layer(model, resources, merged, chunks, layer_index, layout=None, metadata=None):
    if layout is None:
        layout = BatchLayout.build(chunks, [None] * len(chunks), "all", 0)
    shared = BlockBuilder(model, merged, resources, layer_index=layer_index)
    width = merged.linear_block or resources.tiles.tc_m
    offsets = [0] * len(chunks)
    block_rows = {}
    projections = {}
    # Assign row addresses in the packed GEMMs. Align group starts so one
    # physical block can span requests only within the same merge group.
    group_start = 0
    block_ranges = {}
    linear_groups = {}
    block_group_rows = {}
    for index, members in enumerate(layout.linear):
        stop = group_start
        for i in members:
            offsets[i] = stop
            stop += chunks[i][0]
            if metadata is not None:
                for start in block_starts(offsets[i], stop, width):
                    absolute = chunks[i][1]
                    lo = max(offsets[i], start) - offsets[i] + absolute
                    hi = min(stop, start + width) - offsets[i] + absolute
                    block_ranges.setdefault(start, []).append((i, lo, hi))
        if metadata is not None:
            block_lengths = [min(width, stop - t) for t in range(group_start, stop, width)]
            physical = sum(ceildiv(n, resources.tiles.tc_m) * resources.tiles.tc_m for n in block_lengths)
            group = metadata.group("linear", index, members, [chunks[i][0] for i in members],
                                   physical, block_rows=block_lengths, row_unit="token")
        shared.dequant_group_rows = stop - group_start
        for start in range(group_start, stop, width):
            rows = min(width, stop - start)
            block_rows[start] = rows
            block_group_rows[start] = stop - group_start
            first = len(shared.stages)
            projections[start] = shared.project(start, rows)
            if metadata is not None:
                linear_groups[start] = group
                metadata.linear_nodes(shared.stages[first:], block_ranges[start], group, start)
        group_start = ceildiv(stop, width) * width
    outputs = {start: [] for start in block_rows}

    q_block = merged.q_block or resources.tiles.attention_q
    kv_block = merged.kv_block or resources.tiles.attention_kv
    # DeltaNet runs a private recurrent state over the new tokens of each request.
    buckets = [[i] for i in range(len(chunks))] if shared.linear else layout.attention
    for bucket_index, members in enumerate(buckets):
        padded_kv = max(sum(chunks[i]) for i in members)
        if metadata is not None:
            spans = [chunks[i][0] if shared.linear else sum(chunks[i]) for i in members]
            # Full attention bins context lengths; recurrence only sweeps new tokens.
            accounting = {} if shared.linear else bucket_work(chunks, members, merged.resolved_attention_impl,
                                                               model.causal, q_block, kv_block)
            allocated = sum(spans) if shared.linear else sum(accounting["physical_rows_per_request"])
            group = metadata.group("attention", bucket_index, members, spans, allocated, **accounting,
                                   query_rows_per_request=[chunks[i][0] for i in members],
                                   row_unit="token" if shared.linear else "KV position")
        barrier = None
        if len(members) > 1:
            # One batched attention launch waits for all its operands.
            barrier = f"bucket{bucket_index}/ready"
            starts = dict.fromkeys(start for i in members
                                   for start in block_starts(offsets[i], offsets[i] + chunks[i][0], width))
            deps = tuple(dict.fromkeys(d for start in starts for d in projections[start].values()))
            shared.stages.append(Stage(barrier, ResourceKind.CUDA, 0, 0, deps, operator="barrier"))
            if metadata is not None:
                ranges = [(i, chunks[i][1], sum(chunks[i])) for i in members]
                metadata.node(barrier, ranges, group, "bucket_ready", {})
        for i in members:
            length, past = chunks[i]
            shape = replace(merged, query_tokens=length, kv_tokens=length + past, past_tokens=past)
            private = BlockBuilder(model, shape, resources, layer_index=layer_index, capture_tiles=metadata is not None)
            prefix = f"request{i}/"
            for q in range(0, length, q_block):
                q_len = min(q_block, length - q)
                first = len(private.stages)
                out = private.attention(q, q_len, projections, width, kv_block, padded_kv,
                                        projection_offset=offsets[i])
                if metadata is not None:
                    metadata.attention_nodes(private, first, i, q, q_len, group, padded_kv)
                for start in block_starts(offsets[i] + q, offsets[i] + q + q_len, width):
                    outputs[start].append(prefix + out)
            names = {stage.name for stage in private.stages}
            if len(shared.stages) + len(names) > MAX_STAGES:
                raise ValueError("batch layer exceeds stage budget; reduce chunk size or concurrency")
            for stage in private.stages:
                deps = tuple(prefix + d if d in names else d for d in stage.deps)
                if barrier and not any(d in names for d in stage.deps):
                    deps += (barrier,)
                shared.stages.append(replace(stage, name=prefix + stage.name, deps=deps))

    for start, rows in block_rows.items():
        first = len(shared.stages)
        shared.dequant_group_rows = block_group_rows[start]
        shared.finish(start, rows, outputs[start])
        if metadata is not None:
            ranges = block_ranges[start]
            metadata.linear_nodes(shared.stages[first:], ranges, linear_groups[start], start)
            end = shared.stages[-1].name
            for request, lo, hi in ranges:
                for position in range(lo, hi):
                    metadata.terminal_nodes[(request, position)] = end
    return TaskGraph(tuple(shared.stages))


def build_token_graph(model, resources, shape, chunks, phases, layer_index=0, linear_merge="all",
                      context_bucket_size=0):
    """Build one layer at a batch boundary. Chunks are (new query count, prior KV count).

    Layer inputs for every request and its prior KV or DeltaNet state are ready at tick 0.
    Request IDs follow input order. Token positions in the report are absolute, zero-based.
    """
    if not chunks or len(phases) != len(chunks):
        raise ValueError("provide a phase and chunk for each request")
    if not 0 <= layer_index < model.num_layers:
        raise ValueError("layer_index must be in the model stack")
    for (length, past), phase in zip(chunks, phases):
        if type(length) is not int or type(past) is not int or length < 1 or past < 0:
            raise ValueError("chunks require a positive query count and nonnegative history")
        if phase not in ("prefill", "decode") or (phase == "decode" and length != 1):
            raise ValueError("each phase must be prefill or single-token decode")
    rows = sum(length for length, _ in chunks)
    merged = replace(shape, batch=1, query_tokens=rows, kv_tokens=rows, past_tokens=0)
    layout = BatchLayout.build(chunks, phases, linear_merge, context_bucket_size)
    metadata = TokenMetadata(resources, layer_index, chunks, phases)
    graph = _batch_layer(model, resources, merged, chunks, layer_index, layout, metadata)
    return graph, metadata.report(graph)


def iteration(model, resources, base, chunks, readouts, layers, vocab, layout=None, emit=None):
    elapsed, busy, _ = _iteration(model, resources, base, chunks, readouts, layers, vocab, layout, emit, 0.)
    return elapsed, busy


def readout_graph(model, resources, shape, readouts, vocab, layout, emit, phases=None, priority="fifo"):
    """Build the final norm, LM head and greedy readout for the emitting rows."""
    head = BlockBuilder(model, shape, resources)
    groups = [list(range(readouts))] if emit is None else [
        [i for i in group if emit[i]] for group in layout.linear]
    width = shape.linear_block or resources.tiles.tc_m
    owners = {} if priority != "fifo" else None
    for index, group in enumerate(groups):
        head.dequant_group_rows = len(group)
        for start in range(0, len(group), width):
            rows = group[start:start + width]
            head.prefix = f"group{index}/q{start}/"
            first = len(head.stages)
            head.readout(len(rows), vocab)
            if owners is not None:
                prefill = sum(phases[i] == "prefill" for i in rows)
                for stage in head.stages[first:]:
                    owners[stage.name] = (prefill, len(rows)-prefill)
    return TaskGraph(tuple(head.stages)), owners


def _iteration(model, resources, base, chunks, readouts, layers, vocab, layout, emit, initial_delay, *,
               phases=None, priority="fifo", timeslice_ticks=None, resources_used=None, templates=None):
    """Fold each layer at its barrier and carry the issue cooldown between graphs."""
    if layout is None:
        layout = BatchLayout.build(chunks, [None] * len(chunks), "all", 0)
    total = sum(length for length, _ in chunks)
    population = None if phases is None else tuple(
        sum(length for (length, _), owner in zip(chunks, phases) if owner == phase)
        for phase in ("prefill", "decode"))
    merged = replace(base, batch=1, query_tokens=total, kv_tokens=total, past_tokens=0, include_mlp=True)
    interval = model.full_attention_interval or 1
    full_layers = layers // interval
    elapsed = initial_delay
    terminal_delay = 0.
    busy = dict.fromkeys(ResourceKind, 0.)
    for representative, count in ((0, layers - full_layers), (interval - 1, full_layers)):
        if count:
            owners = None
            if priority != "fifo":
                owners = TokenMetadata(resources, representative, chunks, phases)
            graph = _batch_layer(model, resources, merged, chunks, representative, layout, owners)
            counts = phase_row_counts(owners, phases) if owners is not None else None
            layer = simulate(graph, resources, priority, phase_tokens=counts, timeslice_ticks=timeslice_ticks, phase_population=population)
            if resources_used is not None:
                record = resources_used.record(graph, layer, count, templates is not None)
                if templates is not None:
                    templates[model.layer_type(representative)] = record
            cooldown = max(0., layer.issue_available_at - layer.makespan)
            # Every repetition delays its successor. Exclude the final cooldown
            # from token latency and return it for the next iteration.
            elapsed += (layer.makespan + cooldown) * count
            if model.layer_type(representative) == model.layer_type(layers - 1):
                terminal_delay = cooldown
            for k in busy:
                busy[k] += layer.busy_slot_time[k] * count
    if readouts:
        graph, owners = readout_graph(model, resources, merged, readouts, vocab, layout, emit, phases, priority)
        result = simulate(graph, resources, priority, phase_tokens=owners, timeslice_ticks=timeslice_ticks, phase_population=population)
        if resources_used is not None:
            record = resources_used.record(graph, result, 1, templates is not None)
            if templates is not None:
                templates["readout"] = record
        terminal_delay = max(0., result.issue_available_at - result.makespan)
        elapsed += result.makespan + terminal_delay
        for k in busy:
            busy[k] += result.busy_slot_time[k]
    return elapsed - terminal_delay, busy, terminal_delay


def serve(model, resources, shape, layers, vocab, prompts, output_tokens, request_count,
          concurrency, chunk_size, arrival, rate, seed, linear_merge="all", context_bucket_size=0, *,
          batching="continuous", priority="fifo", timeslice_ticks=None, details=None, baselines=False):
    if batching not in ("continuous", "static"):
        raise ValueError("batching must be static or continuous")
    if not prompts or min(*prompts, layers, vocab, output_tokens, request_count, concurrency, chunk_size) < 1:
        raise ValueError("request and batch dimensions must be positive")
    if arrival not in ("open", "closed") or not isfinite(rate) or rate <= 0:
        raise ValueError("provide a positive finite arrival rate and open or closed arrivals")
    pending = deque()
    requests = []
    rng = Random(seed)
    now = 0.
    def submit(at):
        idx = len(requests)
        request = Request(idx, prompts[idx % len(prompts)], at)
        pending.append(request)
        requests.append(request)

    if arrival == "open":
        at = 0.
        for _ in range(request_count):
            submit(at)
            at += rng.expovariate(rate)
    else:
        for _ in range(min(concurrency, request_count)):
            submit(0.)
    active = []
    timeline = []
    issue_ready_at = 0.
    used = ServiceResources()
    if details is not None:
        details.update(slots=dict(resources.slots), iterations=[])
    mixed_cost = dict.fromkeys(("prefill", "decode"), 0.)
    solo_cost = dict.fromkeys(("prefill", "decode"), 0.)
    busy = dict.fromkeys(ResourceKind, 0.)
    while pending or active:
        if not active:
            now = max(now, pending[0].arrival)
        if not active or batching == "continuous":
            while pending and pending[0].arrival <= now and len(active) < concurrency:
                req = pending.popleft()
                req.admitted = now
                active.append(req)
        chunks, emit = [], []
        for req in active:
            past = req.consumed + max(0, len(req.tokens) - 1)
            length = min(chunk_size, req.prompt - req.consumed) if req.consumed < req.prompt else 1
            chunks.append((length, past))
            emit.append(req.consumed + length >= req.prompt)
        phases = ["prefill" if req.consumed < req.prompt else "decode" for req in active]
        layout = BatchLayout.build(chunks, phases, linear_merge, context_bucket_size)
        delay = max(0., issue_ready_at - now)
        templates = {} if details is not None else None
        duration, slot_time, cooldown = _iteration(
            model, resources, shape, chunks, sum(emit), layers, vocab, layout, emit, delay,
            phases=phases, priority=priority, timeslice_ticks=timeslice_ticks, resources_used=used, templates=templates)
        if details is not None:
            instances = template_instances(templates, model, layers, now, delay)
            details["iterations"].append(dict(start=now, end=now + duration, templates=templates, instances=instances,
                                              requests=[r.index for r in active], phases=phases))
        if baselines and len(set(phases)) == 2:
            for phase in ("prefill", "decode"):
                members = [i for i,p in enumerate(phases) if p == phase]
                phase_chunks = [chunks[i] for i in members]
                phase_emit = [emit[i] for i in members]
                phase_names = [phase] * len(members)
                isolated = BatchLayout.build(phase_chunks, phase_names, linear_merge, context_bucket_size)
                solo, _, _ = _iteration(model, resources, shape, phase_chunks, sum(phase_emit), layers,
                                        vocab, isolated, phase_emit, delay, phases=phase_names,
                                        priority=priority, timeslice_ticks=timeslice_ticks)
                mixed_cost[phase] += len(members) * duration
                solo_cost[phase] += len(members) * solo
        issue_ready_at = now + duration + cooldown
        linear_rows = [sum(chunks[i][0] for i in g) for g in layout.linear]
        width = shape.linear_block or resources.tiles.tc_m
        def block_lengths(group_rows):
            return [min(width, group_rows - start) for start in range(0, group_rows, width)]

        linear_blocks = [block_lengths(rows) for rows in linear_rows]
        readout_rows = [sum(emit[i] for i in g) for g in layout.linear]
        context_lengths = [sum(chunk) for chunk in chunks]
        full_layers = layers // (model.full_attention_interval or 1)
        buckets = layout.attention if full_layers else []
        bucket_stats = [bucket_work(chunks, g, shape.resolved_attention_impl, model.causal,
                                    shape.q_block or resources.tiles.attention_q,
                                    shape.kv_block or resources.tiles.attention_kv) for g in buckets]
        physical_kv = [s["physical_rows_per_request"] for s in bucket_stats]
        padding = sum(sum(positions) - sum(context_lengths[i] for i in g)
                      for g, positions in zip(buckets, physical_kv))
        nominal_padding = sum(s["nominal_allocated_rows"] - sum(context_lengths[i] for i in g)
                              for g, s in zip(buckets, bucket_stats))
        n_prefill = sum(req.consumed < req.prompt for req in active)
        timeline.append(dict(start=now, end=now + duration, prefill_requests=n_prefill,
                             decode_requests=len(active)-n_prefill, linear_rows=sum(x for x,_ in chunks),
                             linear_group_rows=linear_rows,
                             linear_group_requests=[[active[i].index for i in g] for g in layout.linear],
                             linear_block_rows=linear_blocks,
                             linear_tc_padded_rows=[sum(ceildiv(n, resources.tiles.tc_m) * resources.tiles.tc_m
                                                        for n in blocks) for blocks in linear_blocks],
                             readout_group_rows=readout_rows,
                             readout_block_rows=[block_lengths(rows) for rows in readout_rows],
                             attention_bucket_requests=[[active[i].index for i in g] for g in buckets],
                             attention_bucket_kv=[s["bucket_span"] for s in bucket_stats],
                             attention_executed_kv_rows=physical_kv,
                             attention_kv_padding_tokens=padding, attention_nominal_kv_padding_tokens=nominal_padding,
                             attention_executed_pairs_per_head=sum(s["executed_query_key_pairs_per_head"]
                                                                   for s in bucket_stats),
                             attention_bucket_padding_pairs_per_head=sum(s["bucket_padding_pairs_per_head"]
                                                                         for s in bucket_stats),
                             readout_rows=sum(emit), request_ids=",".join(str(r.index) for r in active)))
        now += duration
        for k in busy:
            busy[k] += slot_time[k]
        keep = []
        for req, (length, _), emits in zip(active, chunks, emit):
            req.consumed = min(req.prompt, req.consumed + length)
            if emits:
                req.tokens.append(now)
            if len(req.tokens) < output_tokens:
                keep.append(req)
            elif arrival == "closed" and len(requests) < request_count:
                submit(now)
        active = keep
    if details is not None:
        details.update(requests=[request_metrics(r) for r in requests], makespan=now)
    ttft = sum(r.tokens[0] - r.arrival for r in requests) / request_count
    row = dict(makespan=now, prefill_ttft=ttft, output_tokens_per_tick=request_count * output_tokens / now,
               iterations=len(timeline), mixed_iterations=sum(bool(b["prefill_requests"] and b["decode_requests"])
                                                               for b in timeline))
    prompt_tokens = sum(r.prompt for r in requests)
    decode_tokens = request_count * (output_tokens - 1)
    row.update(request_count=request_count, prompt_tokens=prompt_tokens, decode_tokens=decode_tokens,
               output_tokens=request_count*output_tokens, requests_per_tick=request_count/now,
               prefill_tokens_per_tick=prompt_tokens/now, decode_tokens_per_tick=decode_tokens/now,
               prefill_latency=sum(r.tokens[0]-r.admitted for r in requests)/request_count,
               mean_queue_ticks=sum(r.admitted-r.arrival for r in requests)/request_count)
    if baselines:
        for phase in mixed_cost:
            row[phase+"_mixed_iter_slowdown"] = mixed_cost[phase]/solo_cost[phase] if solo_cost[phase] else None
    row.update(used.columns(resources, now))
    if output_tokens > 1:
        row["decode_mean_itl"] = sum(r.tokens[-1] - r.tokens[0] for r in requests) / (request_count * (output_tokens - 1))
        row["decode_tpot"] = row["decode_mean_itl"]
    for k in busy:
        row[k.value + "_busy"] = busy[k] / (now * resources.slots[k])
    return timeline, row
