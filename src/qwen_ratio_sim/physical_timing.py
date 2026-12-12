"""Device-wide timing in nanoseconds with one ordered stream of kernel groups.

Each group has its own dependency-aware compute schedule. Within a group the
configured fraction of the shorter of compute and HBM service can overlap.
Groups on the single stream draw on the same HBM bandwidth in succession.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from math import inf, isfinite

from .design_workload import _Template
from .model import ResourceKind, TaskGraph
from .scheduler import simulate


@dataclass(frozen=True)
class _PhysicalKernel:
    traffic: object
    template: _Template


def compile_kernels(graph, traffic):
    """Partition the graph into ordered kernel groups, retaining intra-group edges."""
    stages = graph.by_name
    seen = set()
    groups = []
    for kernel in traffic.kernels:
        names = set(kernel.stage_names)
        if len(names) != len(kernel.stage_names) or seen & names or not names <= stages.keys():
            raise ValueError(f"invalid stage partition for kernel group {kernel.name}")
        local = []
        for name in kernel.stage_names:
            stage = stages[name]
            if any(dep not in names and dep not in seen for dep in stage.deps):
                raise ValueError(f"kernel order violates an input dependency of {name}")
            local.append(replace(stage, deps=tuple(dep for dep in stage.deps if dep in names)))
        seen.update(names)
        groups.append(_PhysicalKernel(kernel, _Template(TaskGraph(tuple(local)))))
    if len(seen) != len(stages):
        raise ValueError("kernel groups must cover all compute stages of the template")
    return tuple(groups)


def evaluate_physical(workload, hw, *, bandwidth_bytes_per_ns, launch_ns, sync_ns,
                      overlap=1.0, analytical=False, details=None):
    """Evaluate a physically calibrated ResourceModel (capacities in operations/ns).

    launch_ns is a non-overlapped stream dispatch cost per launch. sync_ns is
    the residual synchronization latency per counted boundary. After launch,
    compute and memory can start once the previous grant cooldown expires.
    Reported pool busy fractions integrate the original compute DES dispatches
    over the full compute+memory+overhead time.
    """
    if bandwidth_bytes_per_ns != inf and (not isfinite(bandwidth_bytes_per_ns) or bandwidth_bytes_per_ns <= 0):
        raise ValueError("bandwidth_bytes_per_ns must be positive (infinity enables ideal HBM)")
    if not all(isfinite(v) and v >= 0 for v in (launch_ns, sync_ns)) or not 0 <= overlap <= 1:
        raise ValueError("overhead must be finite and nonnegative and overlap must be between zero and one")
    if workload.tiles != hw.tiles or workload.units != hw.special_function_units:
        raise ValueError("recompile physical traffic after changing tiles or operation mappings")
    if not all(hasattr(t, "physical_kernels") for t in workload.templates):
        raise ValueError("compile_workload(..., physical_traffic=True) is required for hardware timing")

    slots = tuple(hw.slots[k] for k in ResourceKind)
    for k in ResourceKind:
        hw.validate_work(k, workload.allocated[k])
    inv = tuple(1 / hw.capacity(k) if hw.capacity(k) else 0. for k in ResourceKind)
    totals = Counter()
    byte_totals = Counter()
    busy = Counter()
    timings = []
    template_reports = []
    for index, template in enumerate(workload.templates):
        repetitions = workload.repetitions[index]
        span = cooldown = 0.
        first_grant = None
        kernel_rows = []
        for kernel in template.physical_kernels:
            traffic = kernel.traffic
            local = kernel.template
            if analytical:
                compute = local.lower_bound(slots, inv)
                next_issue = 0.
            else:
                schedule = simulate(local.graph, hw)
                compute = schedule.makespan
                next_issue = schedule.issue_available_at
                for k in ResourceKind:
                    busy[k] += repetitions * schedule.busy_slot_time[k]
            memory = traffic.total_bytes / bandwidth_bytes_per_ns
            hidden = overlap * min(compute, memory)
            launch = traffic.launches * launch_ns
            sync = traffic.syncs * sync_ns
            body = compute + memory - hidden
            if compute:
                if first_grant is None:
                    first_grant = span + launch
                wait = max(0., cooldown - launch)
                cooldown = max(0., next_issue - body - sync)
            else:
                wait = 0.
                cooldown = max(0., cooldown - launch - body - sync)
            duration = launch + wait + body + sync
            span += duration
            stats = dict(compute_ns=compute, hbm_ns=memory, overlap_ns=hidden,
                         launch_overhead_ns=launch, sync_overhead_ns=sync, issue_wait_ns=wait,
                         launches=traffic.launches, syncs=traffic.syncs, hbm_bytes=traffic.total_bytes)
            for key, value in stats.items():
                totals[key] += repetitions * value
            for key, value in traffic.bytes.items():
                byte_totals[key] += repetitions * value
            if details is not None:
                kernel_rows.append(dict(name=traffic.name, duration_ns=duration, hbm_by_category=dict(traffic.bytes),
                                        **stats))
        timings.append((span, cooldown, first_grant))
        if details is not None:
            template_reports.append(dict(template=index, repetitions=repetitions, duration_ns=span,
                                         remaining_issue_ns=cooldown, kernels=kernel_rows))

    elapsed = first = later = first_decode = incoming = 0.
    iteration_rows = []
    for i, iteration in enumerate(workload.iterations):
        duration = 0.
        for template_id in iteration.layers:
            span, cooldown, first_grant = timings[template_id]
            if first_grant is None:
                wait = 0.
                incoming = max(0., incoming - span)
            else:
                wait = max(0., incoming - first_grant)
                incoming = cooldown
            totals["issue_wait_ns"] += wait
            duration += span + wait
        if i == 0:
            first_decode = duration
        if details is not None:
            iteration_rows.append(dict(start_ns=elapsed, end_ns=elapsed + duration,
                                       pending_first=iteration.pending_first, pending_decode=iteration.pending_decode,
                                       templates=iteration.layers))
        elapsed += duration
        first += iteration.pending_first * duration
        later += iteration.pending_decode * duration

    row = workload.latency_metrics(elapsed, first, later, first_decode)
    row.update(totals)
    row.update({"hbm_" + key + "_bytes":value for key,value in byte_totals.items()})
    row.update(time_unit="ns", output_tokens_per_second=row["output_tokens_per_tick"] * 1e9,
               hbm_utilization=row["hbm_ns"]/elapsed)
    if not analytical:
        for k in ResourceKind:
            allocated = workload.allocated[k]
            useful = workload.useful[k]
            possible = hw.capacity(k) * elapsed
            row.update({k.value+"_busy": busy[k] / (elapsed * hw.slots[k]),
                        k.value+"_allocated_work": allocated, k.value+"_useful_work": useful,
                        k.value+"_effective": useful/possible if possible else 0.,
                        k.value+"_tile_efficiency": useful/allocated if allocated else None})
    if details is not None:
        details.update(templates=template_reports, iterations=iteration_rows, time_unit="ns",
                       makespan_ns=elapsed, hbm_by_category=dict(byte_totals))
    return row
