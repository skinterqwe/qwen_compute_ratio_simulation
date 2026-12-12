from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, inf, isfinite
import heapq
from collections import deque

from .queue_policy import POLICIES, ROTATING_POLICIES, PhaseQueues, token_owners
from .model import ResourceKind, ResourceModel, Stage, TaskGraph


@dataclass(frozen=True)
class StageResult:
    name: str
    resource: ResourceKind
    start: float
    end: float
    slots: int
    ready_at: float
    useful_work: float
    allocated_work: float


@dataclass(frozen=True)
class SimulationResult:
    makespan: float
    stages: tuple[StageResult, ...]
    dispatches: tuple[StageResult, ...]
    busy_slot_time: dict[ResourceKind, float]
    average_occupancy: dict[ResourceKind, float]
    effective_utilization: dict[ResourceKind, float]
    issue_available_at: float = 0.0

    def stage(self, name: str) -> StageResult:
        for result in self.stages:
            if result.name == name:
                return result
        raise KeyError(name)


def _wave_time(stage, resources):
    if not stage.allocated_work:
        return 0.0
    resources.validate_work(stage.resource, stage.allocated_work)
    return stage.allocated_work / stage.parallelism / resources.slot_capacity(stage.resource)


def _topological_order(graph: TaskGraph) -> list[Stage]:
    by_name = graph.by_name
    successors = {stage.name: [] for stage in graph}
    counts = {stage.name: len(stage.deps) for stage in graph}
    ready = deque(s for s in graph if not s.deps)
    for stage in graph:
        for dep in stage.deps:
            successors[dep].append(stage.name)
    order = []
    while ready:
        stage = ready.popleft()
        order.append(stage)
        for child in successors[stage.name]:
            counts[child] -= 1
            if counts[child] == 0:
                ready.append(by_name[child])
    if len(order) != len(by_name):
        raise ValueError("task graph contains a dependency cycle")
    return order


def work_span(graph: TaskGraph, resources: ResourceModel, *, include_path=False):
    """Per-pool service times, intrinsic DAG span and optionally one longest path."""
    work = dict.fromkeys(ResourceKind, 0.0)
    for stage in graph:
        work[stage.resource] += stage.allocated_work

    service = dict.fromkeys(ResourceKind, 0.0)
    for kind, amount in work.items():
        if amount:
            resources.validate_work(kind, amount)
            service[kind] = amount / resources.capacity(kind)

    finishes = {}
    parents = {}
    for stage in _topological_order(graph):
        width = resources.slot_count(stage.resource)
        duration = ((stage.parallelism + width - 1) // width) * _wave_time(stage, resources)
        parent = max(stage.deps, key=finishes.__getitem__, default=None)
        finishes[stage.name] = (finishes[parent] if parent is not None else 0.0) + duration
        if include_path:
            parents[stage.name] = parent

    tail = max(reversed(finishes), key=finishes.__getitem__, default=None)
    span = finishes[tail] if tail is not None else 0.0
    path = []
    if include_path:
        while tail is not None:
            path.append(tail)
            tail = parents[tail]
        path.reverse()
    return service, span, path


def analytical_lower_bound(graph: TaskGraph, resources: ResourceModel) -> tuple[float, float, float]:
    """Return throughput bound, span bound, and their maximum."""
    service, span, _ = work_span(graph, resources)
    throughput = max(service.values())
    return throughput, span, max(throughput, span)


def simulate(graph: TaskGraph, resources: ResourceModel, priority: str = "fifo", *,
             issue_available_at: float = 0.0, phase_tokens=None, timeslice_ticks=None, phase_population=None) -> SimulationResult:
    """Schedule a ready DAG with per-pool Prefill/Decode arbitration.

    phase_tokens gives each stage's (prefill rows, decode rows). The fallback
    uses cohort prefixes for separate requests. For weighted scheduling,
    phase_population counts distinct active input rows per phase in this batch.
    Direct callers with repeated row ownership should supply this count. Rotating policies arbitrate
    at quantum boundaries while both phases are ready. Only preemptive mode
    can interrupt an incomplete wave; it resumes the residual with the same lanes.
    """
    if priority not in POLICIES:
        raise ValueError("unknown scheduling policy")
    if not isfinite(issue_available_at) or issue_available_at < 0:
        raise ValueError("issue_available_at must be finite and nonnegative")
    if timeslice_ticks is not None and (not isfinite(timeslice_ticks) or timeslice_ticks <= 0):
        raise ValueError("timeslice_ticks must be positive and finite")
    interval = resources.issue_interval
    quantum = resources.max_waves_per_dispatch
    if interval and resources.max_issue_events:
        grants = 0
        for stage in graph:
            waves, tail = divmod(stage.parallelism, resources.slots[stage.resource])
            if stage.allocated_work:
                grants += (waves + quantum - 1) // quantum + bool(tail)
        if grants > resources.max_issue_events:
            raise ValueError(f"shared issue needs {grants} trace events (limit {resources.max_issue_events}); "
                             "increase max_waves_per_dispatch or --max-issue-events")
    by_name = graph.by_name
    dependents = {s.name: [] for s in graph}
    counts = {s.name: len(s.deps) for s in graph}
    for stage in graph:
        for dep in stage.deps:
            dependents[dep].append(stage.name)
    available = dict(resources.slots)
    queues = {kind: [] for kind in ResourceKind}
    owners = token_owners(by_name, phase_tokens) if phase_tokens is not None or priority in ROTATING_POLICIES else {}
    rotating = PhaseQueues(priority, owners, ResourceKind, phase_population) if priority in ROTATING_POLICIES else None
    # Fraction of one already executed wave, retained only on a mid-wave interruption.
    progress = {}
    slice_active = priority == "preemptive"

    def push(kind, ticket):
        if rotating:
            rotating.push(kind, ticket[2], ticket[1])
        else:
            heapq.heappush(queues[kind], ticket)

    def head(kind):
        if rotating:
            return rotating.head(kind)
        return queues[kind][0] if queues[kind] else None

    left = {s.name: s.parallelism for s in graph}
    active = {}
    events = []
    stage_results = {}
    ready_times = {}
    first_start = {}
    busy_slot_time = dict.fromkeys(ResourceKind, 0.0)
    sequence = 0
    completed_dispatches = 0
    now = 0.0

    def release(names):
        nonlocal sequence
        pending = deque(names)
        while pending:
            name = pending.popleft()
            stage = by_name[name]
            ready_times[name] = now
            if stage.allocated_work:
                if owners and priority in ("prefill", "decode"):
                    rank = int(not owners[name][int(priority == "decode")])
                else:
                    rank = int(priority != "fifo" and not name.startswith(priority + "/"))
                push(stage.resource, (rank, sequence, name))
                sequence += 1
            else:
                empty = StageResult(name, stage.resource, now, now, 0, now, 0, 0)
                stage_results[name] = empty
                events.append(empty)
                for child in dependents[name]:
                    counts[child] -= 1
                    if counts[child] == 0:
                        pending.append(child)

    def dispatch(kind, ticket):
        nonlocal issue_available_at
        name = ticket[2]
        if rotating:
            rotating.pop(kind, name)
        else:
            heapq.heappop(queues[kind])
        slots = min(resources.slots[kind], left[name])
        available[kind] -= slots
        waves = left[name] // slots
        if interval:
            waves = min(waves, quantum)
            issue_available_at = now + interval
        first_start.setdefault(name, now)
        active[name] = (ticket, slots, now, waves, _wave_time(by_name[name], resources))

    def eligible_heads():
        for kind in ResourceKind:
            ticket = head(kind)
            if ticket is not None:
                if min(resources.slots[kind], left[ticket[2]]) <= available[kind]:
                    yield ticket, kind

    release(s.name for s in graph if not s.deps)
    while True:
        next_issue = inf
        if interval or resources.resident_limit is not None:
            # A resident is one active nonzero dispatch, independent of its pool
            # and lane count. Arbitrate by cohort rank then arrival for shared grants.
            while resources.resident_limit is None or len(active) < resources.resident_limit:
                candidate = min(eligible_heads(), default=None)
                if candidate is None:
                    break
                if now < issue_available_at:
                    next_issue = issue_available_at
                    break
                ticket, kind = candidate
                dispatch(kind, ticket)
        else:
            # Independent pools issue simultaneously in deterministic pool order.
            for kind in ResourceKind:
                while True:
                    ticket = head(kind)
                    if ticket is None or min(resources.slots[kind], left[ticket[2]]) > available[kind]:
                        break
                    dispatch(kind, ticket)

        # With no issue interval, coalesce consecutive waves until a higher
        # priority task competes for the pool or for a shared resident.
        resident_rank = inf
        if not rotating and not interval and len(active) == resources.resident_limit:
            resident_rank = min((ticket[0] for ticket, _ in eligible_heads()), default=inf)
        ends = {}
        for name, (ticket, slots, start, waves, wave_time) in active.items():
            kind = by_name[name].resource
            pending_fraction = progress.get(name, 0.)
            if rotating:
                contested = rotating.competitors(kind, name)
                if not contested and len(active) == resources.resident_limit:
                    contested = any(rotating.labels[t[2]] != rotating.labels[name] for t, _ in eligible_heads())
                if contested:
                    # Within a grant the owner can yield only at a wave boundary;
                    # the explicitly preemptive policy also allows fractional waves.
                    slice_duration = quantum * wave_time if timeslice_ticks is None else timeslice_ticks
                    if not slice_active:
                        slice_duration = max(1, ceil(slice_duration / wave_time)) * wave_time
                    boundary = max(1, ceil((now - start) / slice_duration))
                    block = boundary * slice_duration / wave_time
                    if not slice_active:
                        block = round(block)
                    candidate = pending_fraction + block
                    # A nearly complete wave must finish here, before the other phase's turn.
                    # Keep genuine sub-wave progress near zero (no artificial grants).
                    if slice_active:
                        nearest = round(candidate)
                        if nearest > pending_fraction and abs(candidate - nearest) <= 1e-12:
                            candidate = nearest
                    waves = min(waves, candidate)
            else:
                queue = queues[kind]
                if not interval and (resident_rank < ticket[0] or (queue and queue[0][0] < ticket[0])):
                    boundary = max(1, ceil((now - start) / (quantum * wave_time)))
                    waves = min(waves, boundary * quantum)
            ends[name] = (max(now, start + (waves - pending_fraction) * wave_time), waves)
        completion = min((end for end, _ in ends.values()), default=inf)
        next_time = min(completion, next_issue)
        if next_time == inf:
            break
        if rotating:
            for name, (_, slots, _, _, _) in active.items():
                rotating.charge(by_name[name].resource, name, (next_time - now) * slots)
        now = next_time
        ready = []
        for name, (end, waves) in ends.items():
            if end != now:
                continue
            ticket, slots, start, _, _ = active.pop(name)
            stage = by_name[name]
            jobs = (waves - progress.get(name, 0.)) * slots
            whole = int(waves)
            left[name] -= whole * slots
            if slice_active:
                progress[name] = waves - whole
            available[stage.resource] += slots
            fraction = jobs / stage.parallelism
            event = StageResult(name, stage.resource, start, end, slots, ready_times[name],
                                stage.useful_work * fraction, stage.allocated_work * fraction)
            busy_slot_time[stage.resource] += (end - start) * slots
            events.append(event)
            completed_dispatches += 1
            if left[name]:
                push(stage.resource, ticket)
            else:
                stage_results[name] = replace(event, start=first_start[name], useful_work=stage.useful_work,
                                              allocated_work=stage.allocated_work,
                                              slots=min(stage.parallelism, resources.slots[stage.resource]))
                for child in dependents[name]:
                    counts[child] -= 1
                    if counts[child] == 0:
                        ready.append(child)
        release(ready)
        if rotating and resources.max_issue_events and completed_dispatches > resources.max_issue_events:
            raise ValueError(f"rotation trace exceeds {resources.max_issue_events} events; "
                             "increase --timeslice-ticks, --max-waves-per-dispatch or --max-issue-events")
    if len(stage_results) != len(by_name):
        raise ValueError("task graph contains a dependency cycle")
    makespan = max((result.end for result in stage_results.values()), default=0.0)
    average_occupancy = {
        kind: (busy_slot_time[kind] / (resources.slot_count(kind) * makespan) if makespan else 0.0)
        for kind in ResourceKind
    }
    effective_utilization = {
        kind: (
            sum(result.useful_work for result in stage_results.values() if result.resource is kind)
            / (resources.capacity(kind) * makespan)
            if makespan and resources.capacity(kind) > 0
            else 0.0
        )
        for kind in ResourceKind
    }
    return SimulationResult(
        makespan=makespan,
        stages=tuple(sorted(stage_results.values(), key=lambda result: (result.start, result.name))),
        dispatches=tuple(sorted(events, key=lambda e: (e.start, e.name))),
        busy_slot_time=busy_slot_time,
        average_occupancy=average_occupancy,
        effective_utilization=effective_utilization,
        issue_available_at=issue_available_at,
    )
