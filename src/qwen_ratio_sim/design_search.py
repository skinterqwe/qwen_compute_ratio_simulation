"""Two-stage hardware search on a shared, fixed-budget simplex.

Callbacks receive (scenario_name, (tc_share, cuda_share, sfu_share)). Analytical
latencies must be lower bounds and analytical throughput an upper bound. Bounds
and certificates only concern the enumerated points, including local refinements.
"""
from itertools import product
from math import isclose, isfinite

POOLS = ("tc", "cuda", "sfu")


def _point(shares):
    if len(shares) != 3 or any(not isfinite(x) or x < 0 for x in shares):
        raise ValueError("specify three finite nonnegative budget shares")
    if not isclose(sum(shares), 1.0, rel_tol=0, abs_tol=1e-10):
        raise ValueError("budget shares must sum to one")
    return tuple(round(x, 13) for x in shares)


def simplex(divisions, active_pools=POOLS):
    """All feasible lattice points, including zero shares on inactive pools."""
    if type(divisions) is not int or divisions < 1:
        raise ValueError("divisions must be a positive integer")
    for tc in range(divisions + 1):
        for cuda in range(divisions + 1 - tc):
            units = (tc, cuda, divisions - tc - cuda)
            if all(n > 0 or k not in active_pools for k, n in zip(POOLS, units)):
                yield _point(tuple(n / divisions for n in units))


def _neighbors(center, divisions, active):
    rounded = tuple(round(v * divisions) for v in center)
    for i, j in product(range(-2, 3), repeat=2):
        tc, cuda = rounded[0] + i, rounded[1] + j
        units = (tc, cuda, divisions - tc - cuda)
        if (min(units) >= 0 and abs(units[2] - rounded[2]) <= 2
                and all(n > 0 or k not in active for k, n in zip(POOLS, units))):
            yield _point(tuple(n / divisions for n in units))


def _canonical_metrics(metrics):
    row = dict(metrics)
    for key, alias in (("ttft", "prefill_ttft"), ("itl", "decode_mean_itl"),
                       ("throughput", "output_tokens_per_tick")):
        row.setdefault(key, row.get(alias))
    for key in ("makespan", "throughput", "ttft", "itl"):
        if row.get(key) is None and key in ("ttft", "itl"):
            continue
        if row.get(key) is None or not isfinite(row[key]) or row[key] <= 0:
            raise ValueError(f"expected a positive finite {key} or an inapplicable latency")
    return row


def normalized_objective(row, ref, weights):
    """Latency ratios minus the throughput ratio. Absent latency terms contribute zero."""
    j = -weights[2] * row["throughput"] / ref["throughput"]
    for w, key in zip(weights, ("ttft", "itl")):
        if (row[key] is None) != (ref[key] is None):
            raise ValueError(f"{key} applicability must be constant within a scenario")
        if row[key] is not None:
            j += w * row[key] / ref[key]
    return j


def _feasible(row, limits, *, optimistic=False):
    for key, limit in zip(("ttft", "itl"), limits):
        if limit is None:
            continue
        value = row[key]
        if value is None or (value > limit and not (optimistic and isclose(value, limit, rel_tol=1e-8))):
            return False
    return True


def _shares(row):
    return tuple(row["share_" + k] for k in POOLS)


def _objective_vector(row):
    return tuple(v for v in (row["ttft"], row["itl"], -row["throughput"]) if v is not None)


def pareto_points(rows):
    """Unconstrained nondominated measured (or optimistic) TTFT, ITL, throughput triples."""
    # Lexicographic order ensures that a subsequent vector cannot dominate an
    # earlier vector. Equal vectors retain all equally good physical designs.
    ranked = sorted(((_objective_vector(r), r) for r in rows), key=lambda item: item[0])
    front = []
    for vec, row in ranked:
        if not any(old != vec and all(x <= y for x, y in zip(old, vec)) for old, _ in front):
            front.append((vec, row))
    return [row for _, row in front]


def _spread(points, count):
    """Deterministic farthest-point sampling in budget space, seeded by the sorted first point."""
    pool = set(points)
    if not pool:
        return []
    chosen = [min(pool)]
    pool.remove(chosen[0])
    while pool and len(chosen) < count:
        p = max(pool, key=lambda v: (min(sum((a-b)**2 for a,b in zip(v, w)) for w in chosen), v))
        chosen.append(p)
        pool.remove(p)
    return chosen


def _anchors(rows, count):
    """Retain single-objective extremes, SLO and weighted optima, plus a spread along the front."""
    points = set()
    for key in ("makespan", "ttft", "itl", "J"):
        if rows[0][key] is not None:
            points.add(_shares(min(rows, key=lambda r: r[key])))
    points.add(_shares(max(rows, key=lambda r: r["throughput"])))
    feasible = [r for r in rows if r["slo_feasible"]]
    if feasible:
        points.add(_shares(max(feasible, key=lambda r: r["throughput"])))
    points.update(_spread((_shares(r) for r in pareto_points(rows)), count))
    return points


def _minimax(names, tables):
    minima = {name: min(row["makespan"] for row in tables[name].values()) for name in tables}
    result = []
    # All selected designs are evaluated for every scenario. On an exact tie
    # over `names` (e.g. an HBM-saturated plateau), prefer lower slowdown across
    # all scenarios rather than falling back to the smallest-TC corner.
    for point in tables[names[0]]:
        relative = {name + "_relative": tables[name][point]["makespan"] / minima[name] for name in names}
        all_relative = [tables[name][point]["makespan"] / minima[name] for name in tables]
        result.append((
            max(relative.values()),
            max(all_relative),
            sum(all_relative) / len(all_relative),
            point,
            dict(_share_fields(point), worst_relative=max(relative.values()), **relative),
        ))
    return [row for *_, row in sorted(result, key=lambda item: item[:-1])]


def _share_fields(point, prefix=""):
    return {prefix + "share_" + k: v for k, v in zip(POOLS, point)}


def search_designs(names, analytic, simulate_point, *, divisions=12, shortlist=4,
                   refinements=2, reference=(1/3, 1/3, 1/3), weights=(1., 1., 1.),
                   slo_factors=(1.15, 1.15), slos=None, robust_names=None, active_pools=POOLS, seed_shares=()):
    """Analyze an entire coarse grid and nested local grids, then run paired DES.

    The reference is DES-measured before normalizing J or binding relative SLOs.
    slos maps a scenario to (absolute_ttft, absolute_itl); use None to omit a limit.
    TTFT/ITL absent for a workload are omitted when deriving reference-relative SLOs.
    Bounds validate the SLO winner, all Pareto points including ties, minimum J,
    minimum makespan and the joint minimax winner over this finite candidate set.
    Each unmeasured Pareto candidate must be strictly dominated even at its
    optimistic vector. The minimax pass uses the certified individual minima.
    """
    names = tuple(names)
    active = set(active_pools)
    if not names or len(set(names)) != len(names) or not active.issubset(POOLS):
        raise ValueError("specify unique scenarios and valid active pools")
    if type(shortlist) is not int or shortlist < 1 or type(refinements) is not int or refinements < 0:
        raise ValueError("shortlist must be positive and refinements nonnegative")
    if len(weights) != 3 or any(not isfinite(w) or w < 0 for w in weights) or not sum(weights):
        raise ValueError("specify three finite nonnegative weights with positive sum")
    if len(slo_factors) != 2 or any(f is not None and (not isfinite(f) or f <= 0) for f in slo_factors):
        raise ValueError("specify two positive finite relative SLO limits or None")
    if slos and set(slos) - set(names):
        raise ValueError("SLO names must match input scenarios")
    robust_names = names if robust_names is None else tuple(robust_names)
    if not robust_names or set(robust_names) - set(names):
        raise ValueError("robust scenarios must be a nonempty subset of scenarios")
    points = sorted(simplex(divisions, active))
    if not points:
        raise ValueError("no feasible coarse point: increase divisions")
    ref = _point(reference)
    if any(value == 0 and k in active for k, value in zip(POOLS, ref)):
        raise ValueError("reference needs capacity for all active pools")
    seeds = {_point(s) for s in seed_shares}
    if any(v == 0 and k in active for p in seeds for k, v in zip(POOLS, p)):
        raise ValueError("seed designs need capacity for all active pools")
    refs = {name: _canonical_metrics(simulate_point(name,ref)) for name in names}
    limits = {}
    for name in names:
        default = tuple(refs[name][k]*factor if refs[name][k] is not None and factor is not None else None
                        for k, factor in zip(("ttft", "itl"), slo_factors))
        value = (slos or {}).get(name, default)
        if len(value) != 2 or any(v is not None and (not isfinite(v) or v <= 0 or refs[name][k] is None)
                                  for k, v in zip(("ttft", "itl"), value)):
            raise ValueError(f"invalid absolute SLO for {name}")
        limits[name] = value

    estimates = {n: {} for n in names}
    measurements = {n: {} for n in names}
    rounds = []

    def decorated(name, point, raw, level, *, optimistic=False):
        r = _canonical_metrics(raw)
        r.update(_share_fields(point), scenario=name, round=level, reference=(point == ref),
                 J=normalized_objective(r, refs[name], weights), slo_feasible=_feasible(r, limits[name], optimistic=optimistic),
                 slo_ttft_limit=limits[name][0], slo_itl_limit=limits[name][1])
        return r

    def measure(point, reason, level):
        if point in measurements[names[0]]:
            return
        for name in names:
            raw = refs[name] if point == ref else simulate_point(name, point)
            row = decorated(name, point, raw, level)
            e = estimates[name][point]
            for k in ("makespan", "ttft", "itl", "throughput"):
                if row[k] is None:
                    continue
                bound, observed = (row[k], e[k]) if k == "throughput" else (e[k], row[k])
                if bound > observed and not isclose(bound, observed, rel_tol=1e-8):
                    raise ValueError(f"invalid analytical bound for {name} {point} {k}: {e[k]} vs {row[k]}")
            row["selection"] = reason
            measurements[name][point] = row

    for level in range(refinements+1):
        if level == 0:
            candidates = set(points) | seeds | {ref}
        else:
            centers = {_shares(_minimax(robust_names, measurements)[0])}
            for name in names:
                centers.update(_anchors(list(measurements[name].values()), shortlist))
            candidates = {v for center in centers for v in _neighbors(center, divisions*2**level, active)}
        new = sorted(candidates - estimates[names[0]].keys())
        for p in new:
            for name in names:
                estimates[name][p] = decorated(name, p, analytic(name,p), level, optimistic=True)
        before = len(measurements[names[0]])
        if new:
            selected = set(_spread(new, shortlist))
            for name in names:
                selected.update(_anchors([estimates[name][p] for p in new], shortlist))
            if level == 0:
                selected.update(seeds)
                selected.add(ref)
                selected.add(_shares(_minimax(robust_names, estimates)[0]))
            for p in sorted(selected):
                reason = "seed" if p in seeds else "analytic_shortlist"
                measure(p, "reference" if p == ref else reason, level)
        rounds.append(dict(round=level, analytical_designs=len(new),
                           des_designs=len(measurements[names[0]])-before,
                           cumulative_analytic=len(estimates[names[0]]), cumulative_des=len(measurements[names[0]]),
                           worst_relative=_minimax(robust_names, measurements)[0]["worst_relative"]))

    # A makespan-only top K cannot certify an SLO optimum. Visit every
    # unmeasured design whose optimistic limits and throughput could beat an
    # incumbent, updating incumbents after each paired DES.
    unmeasured = estimates[names[0]].keys() - measurements[names[0]].keys()
    best_rates = {n: max((r["throughput"] for r in measurements[n].values() if r["slo_feasible"]), default=-1)
                  for n in names}
    before = len(measurements[names[0]])
    candidates = sorted(unmeasured, key=lambda p: (-max(estimates[n][p]["throughput"] / refs[n]["throughput"]
                                                         for n in names), p))
    for p in candidates:
        if any(estimates[n][p]["slo_feasible"] and
               (estimates[n][p]["throughput"] >= best_rates[n] or
                isclose(estimates[n][p]["throughput"], best_rates[n], rel_tol=1e-8))
               for n in names):
            measure(p, "slo_bound", refinements+1)
            for name in names:
                row = measurements[name][p]
                if row["slo_feasible"]:
                    best_rates[name] = max(best_rates[name], row["throughput"])
    rounds.append(dict(round="slo_bound", analytical_designs=0, des_designs=len(measurements[names[0]])-before,
                       cumulative_analytic=len(estimates[names[0]]), cumulative_des=len(measurements[names[0]]),
                       worst_relative=_minimax(robust_names, measurements)[0]["worst_relative"]))

    # A design screened out by its SLO can still be Pareto-optimal for the
    # unconstrained problem. Compare its optimistic vector to *measured* values.
    def dominates(left, right):
        return left != right and all(a <= b for a, b in zip(left, right))

    fronts = {n: {_objective_vector(r) for r in pareto_points(measurements[n].values())} for n in names}
    fastest_times = {n: min(r["makespan"] for r in measurements[n].values()) for n in names}
    before = len(measurements[names[0]])
    for p in candidates:
        if p in measurements[names[0]]:
            continue
        def can_improve(n):
            optimistic = estimates[n][p]
            return (optimistic["makespan"] < fastest_times[n] or
                    not any(dominates(v, _objective_vector(optimistic)) for v in fronts[n]))
        if not any(can_improve(n) for n in names):
            continue
        measure(p, "pareto_bound", refinements+2)
        for n in names:
            row = measurements[n][p]
            fastest_times[n] = min(fastest_times[n], row["makespan"])
            vector = _objective_vector(row)
            if vector not in fronts[n] and not any(dominates(v, vector) for v in fronts[n]):
                fronts[n] = {v for v in fronts[n] if not dominates(vector, v)} | {vector}
    rounds.append(dict(round="pareto_bound", analytical_designs=0, des_designs=len(measurements[names[0]])-before,
                       cumulative_analytic=len(estimates[names[0]]), cumulative_des=len(measurements[names[0]]),
                       worst_relative=_minimax(robust_names, measurements)[0]["worst_relative"]))

    # A design dominated by *different* measured designs in individual scenarios
    # can still win across them. Re-open every potential joint improvement.
    def optimistic_regret(point):
        return max(estimates[n][point]["makespan"] / fastest_times[n] for n in robust_names)

    incumbent = _minimax(robust_names, measurements)[0]["worst_relative"]
    before = len(measurements[names[0]])
    for p in sorted(estimates[names[0]].keys() - measurements[names[0]].keys(), key=lambda p: (optimistic_regret(p), p)):
        if optimistic_regret(p) >= incumbent:
            break
        measure(p, "minimax_bound", refinements+3)
        attained = max(measurements[n][p]["makespan"] / fastest_times[n] for n in robust_names)
        incumbent = min(incumbent, attained)
    rounds.append(dict(round="minimax_bound", analytical_designs=0, des_designs=len(measurements[names[0]])-before,
                       cumulative_analytic=len(estimates[names[0]]), cumulative_des=len(measurements[names[0]]),
                       worst_relative=incumbent))

    front, summary = [], []
    for name in names:
        rows = list(measurements[name].values())
        fastest = min(rows, key=lambda r: r["makespan"])
        best_j = min(rows, key=lambda r: r["J"])
        best_slo = max((r for r in rows if r["slo_feasible"]), key=lambda r: r["throughput"], default=None)
        pareto = pareto_points(rows)
        keys = {_shares(r) for r in pareto}
        front.extend(pareto)
        for r in rows:
            r["relative_makespan"] = r["makespan"] / fastest["makespan"]
            r["pareto"] = _shares(r) in keys
        lower = fastest["makespan"]
        for p, row in estimates[name].items():
            measured = p in measurements[name]
            row["selected"] = measured
            if not measured:
                lower = min(lower, row["makespan"])
        s = dict(scenario=name, candidate_count=len(estimates[name]), measured_count=len(rows),
                 fastest_ticks=fastest["makespan"], min_J=best_j["J"], slo_ttft_limit=limits[name][0],
                 slo_itl_limit=limits[name][1], slo_status="feasible" if best_slo else "infeasible",
                 slo_best_throughput=best_slo["throughput"] if best_slo else None,
                 finite_grid_lower_bound=lower, certificate_gap=max(0., fastest["makespan"] / lower - 1.))
        for prefix, row in (("fastest_",fastest),("min_J_",best_j),("slo_best_",best_slo)):
            s.update(_share_fields(_shares(row) if row else (None,)*3, prefix))
        summary.append(s)
    return dict(analytic=[r for name in names for r in estimates[name].values()],
                measured=[r for name in names for r in measurements[name].values()],
                summary=summary, pareto=front, robust=_minimax(robust_names, measurements), rounds=rounds)
