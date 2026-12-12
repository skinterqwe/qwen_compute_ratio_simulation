"""Token-level measurements for one layer whose request inputs are ready at tick zero."""
from __future__ import annotations

from itertools import combinations, groupby
from math import ceil

from .diagnostics import phase1_columns, phase1_diagnostics
from .model import ResourceKind


def _fraction(value, total):
    return value / total if total else 0.0


def _disjoint(left, right):
    """Intersect half-open ranges only within the same request."""
    return bool(left and right) and not any(
        req_a == req_b and lo_a < hi_b and lo_b < hi_a
        for req_a, lo_a, hi_a in left for req_b, lo_b, hi_b in right
    )


def _overlap(dispatches, by_name, nodes, makespan):
    events = []
    for event in dispatches:
        if event.end > event.start:
            events.extend(((event.start, 1, event.name), (event.end, -1, event.name)))
    active = set()
    previous = 0.
    ticks = dict.fromkeys(("tc_cuda", "tc_sfu", "cuda_sfu", "2plus", "3",
                           "cross_token_operator", "cross_token_kernel", "split_k_merge"), 0.)
    examples = {}
    for now, changes in groupby(sorted(events), key=lambda e: e[0]):
        duration = now - previous
        pools = {by_name[n].resource for n in active}
        for first, second in combinations(ResourceKind, 2):
            if first in pools and second in pools:
                ticks[first.value + "_" + second.value] += duration
        if len(pools) >= 2:
            ticks["2plus"] += duration
        if len(pools) == 3:
            ticks["3"] += duration
        if any(nodes[n]["is_split_k_merge"] for n in active):
            ticks["split_k_merge"] += duration

        # A pair test counts a time slice once, even if many dispatches qualify.
        # Keys such as q0 in two independent requests do not imply an overlap.
        found = set()
        for left, right in combinations(sorted(active), 2):
            different = []
            if by_name[left].operator != by_name[right].operator:
                different.append("cross_token_operator")
            if by_name[left].kernel != by_name[right].kernel:
                different.append("cross_token_kernel")
            needed = set(different) - found
            if needed and _disjoint(nodes[left]["token_ranges"], nodes[right]["token_ranges"]):
                for key in needed:
                    ticks[key] += duration
                    examples.setdefault(key, {"start": previous, "end": now, "stages": [left, right]})
                found.update(needed)
            if len(found) == 2:
                break
        for _, sign, name in changes:  # ends sort before starts at equal times
            if sign < 0:
                active.remove(name)
            else:
                active.add(name)
        previous = now
    return {"ticks": ticks, "fractions": {k: _fraction(t, makespan) for k, t in ticks.items()},
            "examples": examples}


def _tokens(metadata, stages):
    tokens = []
    for (request_id, index), name in sorted(metadata["terminal_nodes"].items()):
        terminal = stages[name]
        tokens.append({"request_id": request_id, "token_index": index, "terminal_node": name,
                       "input_ready": 0., "terminal_ready": terminal["ready_at"],
                       "output_ready": terminal["end"], "latency": terminal["end"]})
    values = sorted(t["latency"] for t in tokens)
    count = len(values)
    stats = {"token_count": count, "token_mean_ticks": _fraction(sum(values), count),
             "token_first_ticks": values[0] if count else None, "token_last_ticks": values[-1] if count else None,
             "token_p95_ticks": values[ceil(.95 * count) - 1] if count else None}
    return tokens, stats


def phase2_diagnostics(graph, metadata, resources, result):
    """Analyze intrinsic spans, actual service, scheduling and query-owner token ranges.

    Cross-token overlap requires simultaneous execution on disjoint output-token sets.
    Pairwise pool overlap includes intervals where the third pool is also active.
    Stage running times sum for the serial-service reference; this excludes dispatch stalls.
    The layer efficiency is the Work–Span lower bound divided by elapsed time.
    """
    diag = phase1_diagnostics(graph, resources, result)
    nodes = metadata["nodes"]
    by_name = graph.by_name
    overlap = _overlap(result.dispatches, by_name, nodes, result.makespan)
    stages = {s["name"]: s for s in diag["stages"]}
    tokens, token_stats = _tokens(metadata, stages)

    operators = {}
    merge_work = {k.value: {"useful_work": 0., "allocated_work": 0.} for k in ResourceKind}
    merge = {"work": merge_work, "stage_count": 0, "execution_ticks": 0., "wait_ticks": 0.,
             "active_ticks": overlap["ticks"]["split_k_merge"]}
    for s in diag["stages"]:
        key = s["kernel"] or s["operator"]
        if key not in operators:
            operators[key] = {"stage_count": 0, "dispatch_count": 0, "execution_ticks": 0., "wait_ticks": 0.,
                              "initial_wait_ticks": 0., "redispatch_wait_ticks": 0.,
                              "first_dispatch": s["start"], "last_completion": s["end"]}
        op = operators[key]
        op["stage_count"] += 1
        op["first_dispatch"] = min(op["first_dispatch"], s["start"])
        op["last_completion"] = max(op["last_completion"], s["end"])
        for field in ("execution_ticks", "wait_ticks", "initial_wait_ticks", "redispatch_wait_ticks"):
            op[field] += s[field]
        if nodes[s["name"]]["is_split_k_merge"]:
            merge["stage_count"] += 1
            merge["execution_ticks"] += s["execution_ticks"]
            merge["wait_ticks"] += s["wait_ticks"]
            for field in ("useful_work", "allocated_work"):
                merge_work[s["resource"]][field] += s[field]
    for dispatch in result.dispatches:
        if dispatch.slots:
            stage = by_name[dispatch.name]
            operators[stage.kernel or stage.operator]["dispatch_count"] += 1

    serial = sum(stage["execution_ticks"] for stage in diag["stages"])
    for pool in diag["resources"].values():
        efficiency = pool["tile_efficiency"]
        pool["padding_ratio"] = 1 - efficiency if efficiency is not None else None
    diag.update(nodes=nodes, requests=metadata["requests"], batch_groups=metadata["batch_groups"],
                tokens=tokens, token_stats=token_stats, operators=operators, pool_overlap=overlap,
                split_k=merge, serial_stage_ticks=serial,
                serial_speedup=_fraction(serial, result.makespan),
                pipeline_efficiency=_fraction(diag["lower_bound"], result.makespan))
    return diag


def phase2_columns(profile):
    """One CSV row of scalar measurements, suitable for a hardware-ratio sweep."""
    row = phase1_columns(profile)
    row.update(profile["token_stats"])
    for field in ("serial_stage_ticks", "serial_speedup", "pipeline_efficiency"):
        row[field] = profile[field]
    fractions = profile["pool_overlap"]["fractions"]
    for key in ("tc_cuda", "tc_sfu", "cuda_sfu", "2plus", "3"):
        row["overlap_" + key] = fractions[key]
    for key in ("cross_token_operator", "cross_token_kernel"):
        row[key + "_overlap"] = fractions[key]
    merge = profile["split_k"]
    for field in ("stage_count", "execution_ticks", "active_ticks", "wait_ticks"):
        row["merge_" + field] = merge[field]
    for kind, work in merge["work"].items():
        row["merge_" + kind + "_allocated_work"] = work["allocated_work"]
    row["completion_chain"] = " -> ".join(profile["completion_chain"])
    return row
