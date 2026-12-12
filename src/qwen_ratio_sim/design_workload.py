"""Folded Qwen workload evaluation for hardware search with a closed FIFO batch trace.

The admission/emission sequence depends only on token counts. Each layer and each
iteration ends at a barrier. Summing per-graph lower bounds over these intervals
therefore bounds the measured makespan and individual request latency windows.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

from .model import ResourceKind
from .operators import ceildiv
from .scheduler import _topological_order, simulate
from .serving import BatchLayout, _batch_layer, readout_graph


POOLS = tuple(ResourceKind)


class _Template:
    def __init__(self, graph):
        self.graph = graph
        stages = _topological_order(graph)
        indices = {s.name: i for i, s in enumerate(stages)}
        self.parents = [tuple(indices[d] for d in s.deps) for s in stages]
        self.ordered = stages
        self.useful = [0.] * len(POOLS)
        self.allocated = [0.] * len(POOLS)
        self._waves = {}
        for s in stages:
            index = POOLS.index(s.resource)
            self.useful[index] += s.useful_work
            self.allocated[index] += s.allocated_work

    def lower_bound(self, slots, inverse_capacity):
        # Work in resource units per wave of execution. Only the three inverse
        # capacities vary over a fixed-slot hardware grid.
        if slots not in self._waves:
            weights = []
            for s in self.ordered:
                i = POOLS.index(s.resource)
                waves = (s.parallelism + slots[i] - 1) // slots[i]
                weights.append((i, s.allocated_work * (waves * slots[i] / s.parallelism)))
            self._waves[slots] = weights
        finishes = []
        for (i, weight), deps in zip(self._waves[slots], self.parents):
            ready = max((finishes[d] for d in deps), default=0.)
            finishes.append(ready + weight * inverse_capacity[i])
        span = max(finishes, default=0.)
        service = max(work * price for work, price in zip(self.allocated, inverse_capacity))
        return max(service, span)


@dataclass(frozen=True)
class _Iteration:
    # Unfold the type indices only: the DAG itself is shared across equal layers.
    layers: tuple
    pending_first: int
    pending_decode: int


class DesignWorkload:
    def __init__(self, iterations, templates, resources, mode, request_count, prompts, outputs, layers, full):
        self.iterations = iterations
        self.templates = templates
        self.mode = mode
        self.request_count = request_count
        self.prompt_tokens = prompts
        self.output_tokens = outputs
        self.layers = layers
        self.include_mlp = full
        self.tiles = resources.tiles
        self.units = dict(resources.special_function_units)
        counts = Counter(i for it in iterations for i in it.layers)
        self.repetitions = counts
        self.useful = {k: sum(n * templates[i].useful[j] for i, n in counts.items())
                       for j, k in enumerate(POOLS)}
        self.allocated = {k: sum(n * templates[i].allocated[j] for i, n in counts.items())
                          for j, k in enumerate(POOLS)}
        self.expanded_stages = sum(n * len(templates[i].ordered) for i, n in counts.items())
        self.compiled_stages = sum(len(t.ordered) for t in templates)

    def evaluate(self, hw, analytical=False):
        if hw.tiles != self.tiles or hw.special_function_units != self.units:
            raise ValueError("recompile the workload after changing tiles or instruction mappings")
        for k in POOLS:
            hw.validate_work(k, self.allocated[k])
        times = []
        cooldown = []
        busy = dict.fromkeys(POOLS, 0.)
        if analytical:
            slots = tuple(hw.slots[k] for k in POOLS)
            inverse = tuple(1/hw.capacity(k) if hw.capacity(k) else 0. for k in POOLS)
            times = [g.lower_bound(slots, inverse) for g in self.templates]
            cooldown = [0.] * len(times)
        else:
            for i, g in enumerate(self.templates):
                r = simulate(g.graph, hw)
                for k in POOLS:
                    busy[k] += self.repetitions[i] * r.busy_slot_time[k]
                times.append(r.makespan)
                cooldown.append(max(0., r.issue_available_at - r.makespan))

        elapsed = first = later = first_decode = 0.
        incoming = 0.
        for it in self.iterations:
            duration = incoming + sum(times[i] + cooldown[i] for i in it.layers)
            incoming = cooldown[it.layers[-1]]
            duration -= incoming
            if elapsed == 0:
                first_decode = duration
            elapsed += duration
            first += it.pending_first * duration
            later += it.pending_decode * duration
        row = self.latency_metrics(elapsed, first, later, first_decode)
        if not analytical:
            for k in POOLS:
                possible = hw.capacity(k) * elapsed
                work = self.allocated[k]
                row[k.value+"_useful_work"] = self.useful[k]
                row[k.value+"_allocated_work"] = work
                row[k.value+"_busy"] = busy[k] / (hw.slots[k] * elapsed)
                row[k.value+"_effective"] = self.useful[k]/possible if possible else 0.
                row[k.value+"_tile_efficiency"] = self.useful[k]/work if work else None
        return row

    def latency_metrics(self, elapsed, first, later, first_decode):
        """Convert summed request windows to the common per-request metrics."""
        count = self.request_count
        intervals = self.output_tokens - count
        itl = later / intervals if intervals else None
        decode_tokens = self.output_tokens if self.mode == "decode" else intervals
        row = dict(makespan=elapsed, prefill_ttft=first/count if self.mode != "decode" else None,
                   decode_mean_itl=itl,
                   decode_tpot=elapsed*count/self.output_tokens if self.mode == "decode" else itl,
                   first_decode_step=first_decode if self.mode == "decode" else None,
                   request_count=count, prompt_tokens=self.prompt_tokens, output_tokens=self.output_tokens,
                   decode_tokens=decode_tokens, prefill_tokens_per_tick=self.prompt_tokens / elapsed,
                   decode_tokens_per_tick=decode_tokens / elapsed, requests_per_tick=count / elapsed,
                   output_tokens_per_tick=self.output_tokens/elapsed, iterations=len(self.iterations),
                   layers=self.layers, compiled_stages=self.compiled_stages, expanded_stages=self.expanded_stages,
                   timing_scope="full_model" if self.include_mlp else "attention_path")
        return row


def _scale_geometry(model, resources, shape, mode, prompts, outputs, count, chunk, context, layers,
                    stage_budget, byte_budget):
    """Estimate an upper envelope before allocating any request list or layer DAG.

    Count each input chunk separately (packing and template reuse can reduce it).
    The byte estimate charges Python node/index/scratch storage and worst-case
    predecessor references. It is a planning model for a compiled workload.
    """
    for value in (stage_budget, byte_budget):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("compile budgets must be positive integers")
    q = shape.q_block or resources.tiles.attention_q
    kv = shape.kv_block or resources.tiles.attention_kv
    linear = shape.linear_block or resources.tiles.tc_m
    requested = dict(q_block=q, kv_block=kv, linear_block=linear)
    info = dict(requested=requested, effective=requested.copy(), attempts=[],
                max_compiled_stages=stage_budget, max_estimated_bytes=byte_budget)
    if stage_budget is None and byte_budget is None:
        return shape, info
    full = not model.full_attention_interval or layers >= model.full_attention_interval
    recurrent = model.full_attention_interval > 1
    # Triples of (query rows, largest logical context, multiplicity). For
    # prefills the final context upper-bounds every earlier prompt chunk.
    segments = []
    if mode == "serving":
        for i, length in enumerate(prompts[:count]):
            repeats = (count-1-i)//len(prompts) + 1
            chunks, tail = divmod(length,chunk)
            segments.extend(((chunk,length,repeats*chunks),(tail,length,repeats),
                             (1,length+outputs-1,repeats*(outputs-1))))
    elif mode == "decode":
        segments = [(1,context+outputs,count*outputs)]
    else:
        segments = [(shape.query_tokens,shape.kv_tokens,count)]
    segments = [(n,ctx,num) for n,ctx,num in segments if n and num]
    max_query = max(n for n,ctx,num in segments)
    max_context = max(ctx for n,ctx,num in segments)
    # Packed groups can span all requests in an iteration.
    max_linear = max_query * count
    # Upper bound on actual individual iteration count and linear readout rows.
    visits = sum(num for n,ctx,num in segments)
    while True:
        nodes = 5 * count * outputs if shape.include_mlp else 0
        fanin = 8
        for length, history, repeats in segments:
            qb, kb, lb = ceildiv(length,q), ceildiv(history,kv), ceildiv(length,linear)
            # Both layer types have <48 projection, finish and MLP stages per linear block.
            full_nodes = 48*lb + qb*(32 + (24*kb if shape.resolved_attention_impl != "unfused" else 0))
            delta_steps = 18 * ceildiv(length, shape.delta_chunk) if (shape.delta_impl == "chunkwise" and length > 1) else 2 * length
            linear_nodes = 48*lb + 32*qb + delta_steps
            # One additional, possibly cross-request, bucket-ready barrier.
            nodes += repeats * (full * (full_nodes+1) + recurrent * linear_nodes)
            fanin = max(fanin, 4*lb + 2*qb + shape.partitions + 4)
            if shape.resolved_attention_impl == "online":
                fanin = max(fanin, kb + lb + 4)
        # Include packing/serving containers, layer indices, indices for
        # dependency traversal, replicated string refs and DES scratch buffers.
        edges = nodes * fanin + 8 * count * visits * (1 + ceildiv(max_query,linear))
        bytes_est = 8192 * nodes + 96 * edges + visits*(2048 + layers*16) + 512*count
        geometry = dict(q_block=q, kv_block=kv, linear_block=linear)
        exceeded = []
        if stage_budget is not None and nodes > stage_budget:
            exceeded.append("stages")
        if byte_budget is not None and bytes_est > byte_budget:
            exceeded.append("estimated_bytes")
        info["attempts"].append(dict(geometry=geometry, estimated_stages=nodes,
                                     estimated_bytes=bytes_est, exceeded=exceeded))
        if not exceeded:
            info["effective"] = geometry
            return replace(shape, **geometry), info
        larger = tuple(max(old,min(limit,2*old)) for old,limit in
                       ((q,max_query),(kv,max_context),(linear,max_linear)))
        if larger == (q,kv,linear):
            raise ValueError(f"workload exceeds compile budget at coarsest geometry {geometry}: "
                             f"estimated {nodes} stages and {bytes_est} bytes "
                             f"(limits {stage_budget}, {byte_budget}); reduce workload or raise limits")
        q,kv,linear = larger


def compile_workload(model, resources, shape, *, mode, prompts=(16,), output_tokens=3, request_count=4,
                     concurrency=2, chunk_size=16, context=128, vocab=248320, layers=None,
                     linear_merge="phase", context_bucket_size=0, max_compiled_stages=None, max_estimated_bytes=None,
                     physical_traffic=False):
    """Compile Prefill, cached Decode or closed continuous serving using one FIFO layer per type.

    For prefill/decode shape.batch is the number of simultaneous requests.
    Prefill emits once; cached decode emits output_tokens times and starts with
    context cached tokens. Serving admits at most concurrency distinct requests
    and refills a freed slot at the next iteration boundary.
    """
    layers = model.num_layers if layers is None else layers
    if mode not in ("prefill", "decode", "serving"):
        raise ValueError("mode must be prefill, decode or serving")
    dimensions = (output_tokens, request_count, concurrency, chunk_size, vocab, layers)
    if any(type(n) is not int or n < 1 for n in dimensions) or type(context) is not int or context < 0:
        raise ValueError("request, token, layer and vocabulary sizes must be positive; history must be nonnegative")
    if not prompts or any(type(n) is not int or n < 1 for n in prompts):
        raise ValueError("prompts must contain positive lengths")

    count = request_count if mode == "serving" else shape.batch
    outputs = 1 if mode == "prefill" else output_tokens
    shape, scale = _scale_geometry(model,resources,shape,mode,prompts,outputs,count,chunk_size,context,layers,
                                   max_compiled_stages,max_estimated_bytes)
    lengths = [prompts[i % len(prompts)] for i in range(count)] if mode == "serving" else [shape.query_tokens] * count
    limit = concurrency if mode == "serving" else count
    consumed = [0] * count
    produced = [0] * count
    active = []
    next_id = 0
    iterations = []
    templates = []
    layouts = {}
    def record(graph, merged, chunks, layout, layer_index, readout=None):
        template = _Template(graph)
        if physical_traffic:
            from .physical_timing import compile_kernels
            from .traffic import traffic_for_template
            traffic = traffic_for_template(model, merged, resources, chunks, layout, layer_index,
                                          graph=graph, vocab=vocab if readout is not None else None,
                                          emit=readout, dtype=model.dtype)
            template.physical_kernels = compile_kernels(graph, traffic)
        templates.append(template)

    while next_id < count or active:
        while next_id < count and len(active) < limit:
            active.append(next_id)
            next_id += 1
        chunks, phases, emit = [], [], []
        for i in active:
            if mode == "decode":
                length, history, phase, send = 1, context + produced[i], "decode", True
            elif consumed[i] < lengths[i]:
                length = min(chunk_size, lengths[i]-consumed[i]) if mode == "serving" else lengths[i]
                history = consumed[i] + (shape.past_tokens if mode == "prefill" else 0)
                phase, send = "prefill", consumed[i] + length == lengths[i]
            else:
                length, history, phase, send = 1, lengths[i] + produced[i] - 1, "decode", True
            chunks.append((length, history))
            phases.append(phase)
            emit.append(send)
        key = (tuple(chunks),tuple(phases),tuple(emit))
        if key not in layouts:
            total = sum(length for length, _ in chunks)
            merged = replace(shape, batch=1, query_tokens=total, kv_tokens=total, past_tokens=0)
            layout = BatchLayout.build(chunks, phases, linear_merge, context_bucket_size)
            ids = {}
            execution = []
            for layer in range(layers):
                kind = model.layer_type(layer)
                if kind not in ids:
                    graph = _batch_layer(model, resources, merged, chunks, layer, layout)
                    ids[kind] = len(templates)
                    record(graph, merged, chunks, layout, layer)
                execution.append(ids[kind])
            if shape.include_mlp and any(emit):
                graph, _ = readout_graph(model, resources, merged, sum(emit), vocab, layout, emit)
                execution.append(len(templates))
                record(graph, merged, chunks, layout, None, emit)
            layouts[key] = tuple(execution)
        first = sum(produced[i] == 0 for i in active)
        iterations.append(_Iteration(layouts[key], first, len(active)-first))
        keep = []
        for i, (length,_), phase, send in zip(active, chunks, phases, emit):
            if phase == "prefill":
                consumed[i] += length
            produced[i] += int(send)
            if produced[i] < outputs:
                keep.append(i)
        active = keep

    workload = DesignWorkload(iterations, templates, resources, mode, count, sum(lengths) if mode != "decode" else 0,
                              count * outputs, layers, shape.include_mlp)
    scale["compiled_stages"] = workload.compiled_stages
    scale["expanded_stages"] = workload.expanded_stages
    workload.scale_control = scale
    return workload
