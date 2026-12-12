"""Single-operator work/span and DES diagnostics in normalized ticks."""
from __future__ import annotations

from collections import defaultdict
from math import isclose

from .model import ResourceKind, ResourceModel, TaskGraph
from .scheduler import SimulationResult, work_span


def slot_intervals(dispatches, makespan):
    # Apply all deltas at one timestamp together. Zero-time barriers occupy no slots.
    changes = defaultdict(lambda: dict.fromkeys(ResourceKind, 0))
    for event in dispatches:
        if event.start != event.end:
            changes[event.start][event.resource] += event.slots
            changes[event.end][event.resource] -= event.slots
    changes.setdefault(makespan, {})
    intervals = []
    active = dict.fromkeys(ResourceKind, 0)
    previous = 0.0
    for time, delta in sorted(changes.items()):
        if not any(delta.values()) and time != makespan:
            continue
        if time > previous:
            intervals.append({"start": previous, "end": time,
                              "active_slots": {k.value: active[k] for k in ResourceKind}})
        for kind, change in delta.items():
            active[kind] += change
        previous = time
    return intervals


def phase1_diagnostics(graph: TaskGraph, resources: ResourceModel, result: SimulationResult):
    """Report contention-free bounds and one actual schedule on the same graph.

    Wait is elapsed time after dependencies are ready, summed per stage. It includes
    the first queue delay and later gaps between dispatches, including issue and
    residency stalls. Concurrent stages can accumulate wait in the same interval.
    The completion chain follows the last-finished dependency at each join; on
    that chain service plus wait accounts for the observed makespan.
    """
    service, span, path = work_span(graph, resources, include_path=True)
    throughput = max(service.values())
    lower = max(throughput, span)
    limiting_bounds = []
    if lower:
        if isclose(throughput, lower):
            limiting_bounds.append("throughput")
        if isclose(span, lower):
            limiting_bounds.append("span")

    intervals = slot_intervals(result.dispatches, result.makespan)
    pools = {}
    for kind in ResourceKind:
        pools[kind.value] = {
            "capacity": resources.capacity(kind), "slot_count": resources.slot_count(kind),
            "useful_work": 0.0, "allocated_work": 0.0,
            "average_occupancy": result.average_occupancy[kind],
            "effective_utilization": result.effective_utilization[kind],
            "peak_slots": max((i["active_slots"][kind.value] for i in intervals), default=0),
            "busy_slot_ticks": result.busy_slot_time[kind], "service_bound": service[kind],
            "wait_ticks": 0.0, "initial_wait_ticks": 0.0, "redispatch_wait_ticks": 0.0,
        }

    by_name = graph.by_name
    finished = {s.name: s.end for s in result.stages}
    parents = {dep for s in graph for dep in s.deps}
    tail = max((name for name in finished if name not in parents), key=finished.__getitem__, default=None)
    chain = []
    while tail is not None:
        chain.append(tail)
        tail = max(by_name[tail].deps, key=finished.__getitem__, default=None)
    chain.reverse()

    dispatches = []
    previous_end = {}
    wait_after_first = defaultdict(float)
    running_ticks = defaultdict(float)
    for e in result.dispatches:
        queued_at = previous_end.get(e.name, e.ready_at)
        wait = e.start - queued_at
        if e.name in previous_end:
            wait_after_first[e.name] += wait
        previous_end[e.name] = e.end
        running_ticks[e.name] += e.end - e.start
        dispatches.append({"stage": e.name, "resource": e.resource.value, "queued_at": queued_at,
                           "wait_ticks": wait, "start": e.start, "end": e.end, "slots": e.slots,
                           "useful_work": e.useful_work, "allocated_work": e.allocated_work})

    stages = []
    for e in result.stages:
        initial = e.start - e.ready_at
        resumed = wait_after_first[e.name]
        source = by_name[e.name]
        pool = pools[e.resource.value]
        pool["initial_wait_ticks"] += initial
        pool["redispatch_wait_ticks"] += resumed
        pool["wait_ticks"] += initial + resumed
        pool["useful_work"] += source.useful_work
        pool["allocated_work"] += source.allocated_work
        stages.append({"name": e.name, "operator": source.operator, "kernel": source.kernel, "deps": list(source.deps),
                       "resource": e.resource.value, "ready_at": e.ready_at, "start": e.start, "end": e.end,
                       "useful_work": source.useful_work, "allocated_work": source.allocated_work,
                       "parallelism": source.parallelism, "execution_ticks": running_ticks[e.name],
                       "initial_wait_ticks": initial, "redispatch_wait_ticks": resumed,
                       "wait_ticks": initial + resumed})
    for pool in pools.values():
        allocated = pool["allocated_work"]
        pool["tile_efficiency"] = pool["useful_work"] / allocated if allocated else None

    return {
        "makespan": result.makespan, "throughput_bound": throughput, "span": span, "lower_bound": lower,
        "throughput_bottlenecks": [k.value for k in ResourceKind if throughput and isclose(service[k], throughput)],
        "limiting_bounds": limiting_bounds, "critical_dependency_path": path, "completion_chain": chain,
        "resources": pools, "stages": stages, "dispatches": dispatches, "slot_intervals": intervals,
    }


def phase1_columns(diag):
    """Scalar metrics for a single point on a fixed-budget sweep."""
    row = {key: diag[key] for key in ("makespan", "throughput_bound", "span", "lower_bound")}
    for key in ("throughput_bottlenecks", "limiting_bounds"):
        row[key] = "|".join(diag[key])
    row["critical_dependency_path"] = " -> ".join(diag["critical_dependency_path"])
    for pool, stats in diag["resources"].items():
        for key, value in stats.items():
            column = {"average_occupancy": "busy", "effective_utilization": "effective"}.get(key, key)
            row[f"{pool}_{column}"] = value
    return row
