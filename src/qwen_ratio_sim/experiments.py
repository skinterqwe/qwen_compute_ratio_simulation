from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import groupby, product
from math import isfinite

from .model import ResourceKind, Stage, TaskGraph
from .operators import BlockBuilder, MAX_STAGES, build_attention_graph
from .scheduler import analytical_lower_bound, simulate


def mixed_graph(model, resources, prefill, context, steps, layers, decode_batch, vocab, *, phase_tokens=None):
    """Two cohorts ready at t=0. Decode tokens depend on completion of the previous step."""
    if min(steps, layers, decode_batch, vocab) < 1 or context < 0:
        raise ValueError("invalid request dimensions")
    stages = []

    def append(graph, prefix, previous, shape):
        if len(stages) + len(graph.stages) + 1 > MAX_STAGES:
            raise ValueError("mixed experiment exceeds stage budget; reduce layers or steps")
        for stage in graph:
            deps = tuple(prefix + d for d in stage.deps) if stage.deps else previous
            name = prefix + stage.name
            stages.append(replace(stage, name=name, deps=deps))
            if phase_tokens is not None:
                # Mixed cohort GEMMs pack the same token block across the batch.
                length = 1
                if stage.operator != "readout":
                    q_start = int(stage.name.split("/", 1)[0][1:])
                    width = ((shape.q_block or resources.tiles.attention_q) if stage.operator == "attention"
                             else (shape.linear_block or resources.tiles.tc_m))
                    if stage.kernel != "delta_recurrence":
                        length = min(shape.query_tokens - q_start, width)
                rows = length * shape.batch
                phase_tokens[name] = (rows, 0) if prefix.startswith("prefill/") else (0, rows)
        parents = {d for s in graph for d in s.deps}
        leaves = tuple(prefix + s.name for s in graph if s.name not in parents)
        if len(leaves) < 2:
            return leaves
        barrier = prefix + "barrier"
        stages.append(Stage(barrier, ResourceKind.CUDA, 0, 0, leaves, operator="barrier"))
        return (barrier,)

    def token_step(shape, prefix, previous):
        templates = {}
        for layer in range(layers):
            kind = model.layer_type(layer)
            if kind not in templates:
                templates[kind] = build_attention_graph(model, shape, resources, layer_index=layer)
            graph = templates[kind]
            previous = append(graph, prefix + f"L{layer}/", previous, shape)
        head = BlockBuilder(model, shape, resources)
        head.readout(shape.batch, vocab)
        return append(TaskGraph(tuple(head.stages)), prefix, previous, shape)

    token_step(replace(prefill, include_mlp=True), "prefill/0/", ())
    previous = ()
    for step in range(steps):
        history = context + step
        shape = replace(prefill, batch=decode_batch, query_tokens=1, kv_tokens=history + 1,
                        past_tokens=history, include_mlp=True)
        previous = token_step(shape, f"decode/{step}/", previous)
    return TaskGraph(tuple(stages), tuple(model.layer_type(i) for i in range(layers)))


def operator_barrier_graph(graph):
    """Control schedule for one layer: drain each major operator group before the next."""
    groups = {name: [] for name in ("input_norm", "qkv", "rope_norm", "attention", "output", "mlp")}
    for stage in graph:
        # KV bucket readiness is part of launching attention.
        group = "attention" if stage.operator == "barrier" else stage.operator
        groups[group].append(stage)
    stages, previous = [], None
    for group, members in groups.items():
        if not members:
            continue
        local = {s.name for s in members}
        parents = set()
        for stage in members:
            parents.update(stage.deps)
            if previous and local.isdisjoint(stage.deps):
                stage = replace(stage, deps=stage.deps + (previous,))
            stages.append(stage)
        previous = "control/" + group
        leaves = tuple(s.name for s in members if s.name not in parents)
        stages.append(Stage(previous, ResourceKind.CUDA, 0, 0, leaves, operator="barrier"))
    return TaskGraph(tuple(stages))


def experiment(graph, resources, policy, **schedule):
    result = simulate(graph, resources, policy, **schedule)
    throughput, span, lower = analytical_lower_bound(graph, resources)
    row = {f"share_{k.value}": resources.budget_shares[k] for k in ResourceKind}
    row.update(makespan=result.makespan, throughput_bound=throughput, span=span, lower_bound=lower)
    events = []
    by_name = graph.by_name
    for stage in result.dispatches:
        if stage.end <= stage.start:
            continue
        # (request group, step, layer, query range) identifies one token block.
        path = stage.name.split("/")
        q_index = next((i for i, part in enumerate(path) if part.startswith("q") and part[1:].isdigit()), None)
        block = tuple(path[:q_index + 1]) if q_index is not None else tuple(path[:-1])
        if by_name[stage.name].operator == "readout":
            block = tuple(path[:-1]) + ("readout",)
        label = (block, by_name[stage.name].operator)
        events.append((stage.start, stage.resource, stage.slots, label))
        events.append((stage.end, stage.resource, -stage.slots, label))
    slots = dict.fromkeys(ResourceKind, 0)
    labels = Counter()
    peak = dict(slots)
    previous = overlap = triple = cross_block = 0.
    for time, simultaneous in groupby(sorted(events), key=lambda e: e[0]):
        interval = time - previous
        active = sum(n > 0 for n in slots.values())
        overlap += interval * (active >= 2)
        triple += interval * (active == 3)
        if len(labels) > 1:
            blocks, operators = zip(*labels)
            if len(set(blocks)) > 1 and len(set(operators)) > 1:
                cross_block += interval
        for _, kind, delta, label in simultaneous:
            slots[kind] += delta
            if label[0]:
                labels[label] += delta
                if not labels[label]:
                    del labels[label]
        for kind in ResourceKind:
            peak[kind] = max(peak[kind], slots[kind])
        previous = time
    row["cross_token_block_operator_overlap"] = cross_block / result.makespan if result.makespan else 0.0
    for kind in ResourceKind:
        row[kind.value + "_busy"] = result.average_occupancy[kind]
        row[kind.value + "_effective"] = result.effective_utilization[kind]
        row[kind.value + "_peak_slots"] = peak[kind]
    row["overlap_2plus"] = overlap / result.makespan if result.makespan else 0.0
    row["overlap_3"] = triple / result.makespan if result.makespan else 0.0
    finished = sorted((s.end for s in result.stages if s.name.startswith("decode/") and s.name.endswith("/argmax")))
    prefill = [s.end for s in result.stages if s.name.startswith("prefill/") and s.name.endswith("/argmax")]
    if prefill:
        row["prefill_ttft"] = min(prefill)
    if finished:
        row["first_decode_step"] = finished[0]
        row["decode_mean_step"] = finished[-1] / len(finished)
        if len(finished) > 1:
            row["decode_mean_itl"] = (finished[-1] - finished[0]) / (len(finished) - 1)
            # Clip the union of actual Prefill dispatch intervals to each ITL window.
            intervals = []
            for event in result.dispatches:
                if not event.name.startswith("prefill/") or event.end <= event.start:
                    continue
                if intervals and event.start <= intervals[-1][1]:
                    intervals[-1][1] = max(intervals[-1][1], event.end)
                else:
                    intervals.append([event.start, event.end])
            covered = [sum(max(0., min(b, end) - max(a, start)) for a, b in intervals)
                       for start, end in zip(finished, finished[1:])]
            row["itl_prefill_ticks"] = covered
            row["itl_windows"] = len(covered)
            row["itl_windows_with_prefill"] = sum(t > 0 for t in covered)
            row["itl_prefill_fraction"] = sum(covered) / (finished[-1] - finished[0]) if finished[-1] > finished[0] else 0.
    return result, row


def solo_steps(graph, resources, cohort, policy="fifo", **schedule):
    """Fold isolated layers by template type at layer barriers."""
    if resources.issue_interval or policy not in ("fifo", "decode", "prefill"):
        # Issue cooldown can outlive both a layer and a token. Preserve that
        # clock when measuring the solo baseline for interference ratios.
        isolated = TaskGraph(tuple(s for s in graph if s.name.startswith(cohort + "/")))
        if schedule.get("phase_tokens"):
            schedule["phase_tokens"] = {s.name: schedule["phase_tokens"][s.name] for s in isolated if s.allocated_work}
        result = simulate(isolated, resources, policy, **schedule)
        finishes = sorted(s.end for s in result.stages if s.name.endswith("/argmax"))
        return [b - a for a, b in zip([0.0] + finishes, finishes)]
    steps = {}
    for stage in graph:
        parts = stage.name.split("/")
        if parts[0] == cohort:
            steps.setdefault(parts[1], {}).setdefault(parts[2], []).append(stage)
    times = []
    for groups in steps.values():
        layers = [key for key in groups if key.startswith("L") and key[1:].isdigit()]
        def elapsed(stages):
            names = {s.name for s in stages}
            local = TaskGraph(tuple(replace(s, deps=tuple(d for d in s.deps if d in names)) for s in stages))
            return simulate(local, resources).makespan
        times_by_type = {}
        layer_time = 0.
        for layer in layers:
            kind = graph.layer_types[int(layer[1:])] if graph.layer_types else layer
            if kind not in times_by_type:
                times_by_type[kind] = elapsed(groups[layer])
            layer_time += times_by_type[kind]
        head = [s for key, stages in groups.items() if key not in layers for s in stages]
        times.append(layer_time + elapsed(head))
    return times


def mixed_baselines(graph, resources, row, policy="fifo", **schedule):
    for cohort, metric in (("prefill", "prefill_ttft"), ("decode", "decode_mean_step")):
        if metric not in row:
            continue
        times = solo_steps(graph, resources, cohort, policy, **schedule)
        solo = sum(times) / len(times)
        row[metric + "_solo"] = solo
        row[metric + "_slowdown"] = row[metric] / solo if solo else 0.
        if cohort == "decode" and len(times) > 1:
            solo_itl = sum(times[1:]) / (len(times) - 1)
            row["decode_mean_itl_solo"] = solo_itl
            row["decode_itl_slowdown"] = row["decode_mean_itl"] / solo_itl if solo_itl else 0.


def throughput_ratio(resources):
    """Peak rates per tick, with the rightmost nonzero entry normalized to one."""
    capacities = {k: resources.capacity(k) for k in ResourceKind}
    base = next(k for k in reversed(tuple(ResourceKind)) if capacities[k] > 0)
    row = {"ratio_base": base.value}
    for k, capacity in capacities.items():
        row["capacity_" + k.value] = capacity
        row["ratio_" + k.value] = capacity / capacities[base]
    return row


def budget_for_rates(resources, rates):
    """Scale a peak-throughput vector to the configured total hardware budget."""
    if len(rates) != len(ResourceKind) or any(not isfinite(x) or x < 0 for x in rates) or not any(rates):
        raise ValueError("specify three finite, nonnegative peak rates, including at least one positive rate")
    # The input specifies a direction. Normalize first to avoid overflow for large units.
    scale = max(rates)
    cost = {k: (x / scale) / resources.kappa[k] for k, x in zip(ResourceKind, rates)}
    total = sum(cost.values())
    return replace(resources, budget_shares={k: amount / total for k, amount in cost.items()})


def peak_grid(graph, resources, level=0, center=None):
    """Vary peak ratios on log2 axes and rescale each candidate to the same budget."""
    active = tuple(k for k in ResourceKind if graph is None or any(
        s.resource == k and s.allocated_work > 0 for s in graph
    ))
    if not active:
        yield resources
        return
    base = active[-1]
    origins = {k: resources.kappa[k] / resources.kappa[base] for k in active}
    if center is not None:
        origins = {k: center["capacity_" + k.value] / center["capacity_" + base.value] for k in active}
    # First cover 2^-9..2^9 of the reference ratios. Each subsequent level
    # divides the previous log spacing by three around the best sampled point.
    spacing = 3 * (1/3)**level
    offsets = range(-3, 4) if level == 0 else range(-2, 3)
    for coordinates in product(offsets, repeat=len(active)-1):
        rates = {base: 1.0}
        for k, offset in zip(active[:-1], coordinates):
            rates[k] = origins[k] * 2**(spacing * offset)
        cost = {k: rates.get(k, 0.0) / resources.kappa[k] for k in ResourceKind}
        total = sum(cost.values())
        yield replace(resources, budget_shares={k: v / total for k, v in cost.items()})


def near_best_makespan(rows, pct):
    """Annotate feasible measured points and summarize marginal ranges per ratio basis."""
    if not isfinite(pct) or pct < 0:
        raise ValueError("--near-best-pct must be a finite nonnegative percentage")
    feasible = [r for r in rows if r.get("slo_feasible", True)]
    fastest = min((r["makespan"] for r in feasible), default=None)
    ranges = {}
    count = 0
    for row in rows:
        elapsed = row["makespan"]
        relative = elapsed / fastest if fastest else (1.0 if elapsed == fastest else None)
        row["relative_makespan"] = relative
        keep = bool(row.get("slo_feasible", True) and relative is not None and relative <= 1 + pct / 100)
        row["near_best_makespan"] = keep
        if keep:
            count += 1
            group = ranges.setdefault(row["ratio_base"], {})
            for k in ResourceKind:
                value = row["ratio_" + k.value]
                lo, hi = group.get(k.value, (value, value))
                group[k.value] = (min(lo, value), max(hi, value))
    return {"threshold_pct": pct, "sample_count": count, "ratio_ranges_by_base": ranges}


def ratio_grid(graph, resources, divisions):
    if divisions < 1:
        raise ValueError("grid divisions must be positive")
    active = set(ResourceKind) if graph is None else {s.resource for s in graph if s.allocated_work}
    for tc in range(divisions + 1):
        for cuda in range(divisions - tc + 1):
            weights = (tc, cuda, divisions - tc - cuda)
            shares = {kind: n / divisions for kind, n in zip(ResourceKind, weights)}
            if all(shares[kind] > 0 for kind in active):
                yield replace(resources, budget_shares=shares)


def refined_grid(graph, resources, coarse, factor, center):
    """One coarse cell in each direction around the best measured coarse point."""
    n = coarse * factor
    origin = [round(center["share_" + k.value] * n) for k in ResourceKind]
    active = set(ResourceKind) if graph is None else {s.resource for s in graph if s.allocated_work}
    for tc in range(max(0, origin[0] - factor), min(n, origin[0] + factor) + 1):
        for cuda in range(max(0, origin[1] - factor), min(n - tc, origin[1] + factor) + 1):
            sfu = n - tc - cuda
            if abs(sfu - origin[2]) > factor:
                continue
            shares = dict(zip(ResourceKind, (tc/n, cuda/n, sfu/n)))
            if all(shares[kind] > 0 for kind in active):
                yield replace(resources, budget_shares=shares)


def pareto(rows):
    keys = ("makespan", "prefill_ttft", "decode_mean_itl")
    def dominates(a, b):
        return all(a[k] <= b[k] for k in keys) and any(a[k] < b[k] for k in keys)
    frontier = []
    for row in rows:
        if row.get("slo_feasible", True) and not any(dominates(p, row) for p in frontier):
            frontier = [p for p in frontier if not dominates(row, p)]
            frontier.append(row)
    return frontier


def tc_edge_grid(graph, resources):
    """Resolve the TC-rich edge, including both CUDA-heavy and SFU-heavy complements."""
    active = set(ResourceKind) if graph is None else {s.resource for s in graph if s.allocated_work}
    for percent in range(85, 100):
        for quarter in range(5):
            weights = (4 * percent, (100 - percent) * quarter, (100 - percent) * (4 - quarter))
            shares = {kind: weight / 400 for kind, weight in zip(ResourceKind, weights)}
            if all(shares[k] > 0 for k in active):
                yield replace(resources, budget_shares=shares)
