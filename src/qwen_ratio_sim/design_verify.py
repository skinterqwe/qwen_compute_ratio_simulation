"""Recalculate metrics, dominance, SLO decisions and minimax from a saved experiment."""
import csv
import json
from collections import defaultdict
from math import isclose

from .budget import normalized_densities


def verify(directory):
    manifest = json.loads((directory/"manifest.json").read_text())
    cfg = manifest["config"]

    def read(name):
        with (directory/(name+".csv")).open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != manifest["table_rows"][name]:
            raise ValueError("row count mismatch in " + name)
        return rows

    def require(test, msg):
        if not test:
            raise ValueError("invalid experiment: " + msg)

    def close(x, y):
        return isclose(float(x), float(y), rel_tol=1e-8, abs_tol=1e-25)

    def shares(row, prefix=""):
        return tuple(float(row[prefix + "share_" + k]) for k in ("tc","cuda","sfu"))

    def grouped(name):
        groups = defaultdict(dict)
        for r in read(name):
            g = groups[r["scenario"]]
            key = shares(r)
            require(key not in g, f"duplicate {name} design")
            g[key] = r
        return groups

    def vector(r):
        return tuple(float(r[k]) for k in ("ttft","itl") if r[k]) + (-float(r["throughput"]),)

    def dominates(a,b):
        return a != b and all(x <= y for x,y in zip(a,b))

    analytic, measured, front = (grouped(n) for n in ("analytic","measured","pareto"))
    scenarios = manifest["scenarios"]
    require(set(analytic) == set(measured) == set(front) == set(scenarios), "scenario coverage")
    summary = {r["scenario"]:r for r in read("summary")}
    require(set(summary)==set(scenarios), "summary coverage")
    anchor = tuple(round(x,13) for x in cfg["reference"])
    first = next(iter(scenarios))
    enumerated, tested = set(analytic[first]), set(measured[first])
    require(tested <= enumerated and anchor in tested, "design coverage")
    require(all(tuple(round(x,13) for x in p) in tested for p in cfg.get("seed_shares",[])), "seed designs")
    divisions = cfg["divisions"]
    for i in range(1,divisions):
        for j in range(1,divisions-i):
            require(tuple(round(x/divisions,13) for x in (i,j,divisions-i-j)) in enumerated, "missing coarse point")

    best_times = {}
    for name in scenarios:
        scale = scenarios[name].get("scale_control", {})
        if scale.get("attempts"):
            accepted = scale["attempts"][-1]
            require(not accepted["exceeded"] and accepted["geometry"] == scale["effective"], "scale decision")
            require(all(a["exceeded"] for a in scale["attempts"][:-1]), "coarsening reason")
        predictions, observations, saved = analytic[name], measured[name], summary[name]
        require(set(predictions)==enumerated and set(observations)==tested, "unpaired candidate matrix")
        require(int(saved["candidate_count"])==len(predictions) and int(saved["measured_count"])==len(tested),
                "summary counts")
        reference = observations[anchor]
        expected_limits = cfg.get("slos",{}).get(name, tuple(
            float(reference[key])*factor if reference[key] and factor is not None else None
            for key, factor in zip(("ttft","itl"),cfg["slo_factors"])))
        for key, limit in zip(("slo_ttft_limit","slo_itl_limit"), expected_limits):
            require(close(saved[key],limit) if limit is not None else not saved[key],"configured SLO")
        for p, bound in predictions.items():
            require(close(sum(p),1.) and min(p)>=0, "budget simplex")
            require((bound["selected"]=="True") == (p in tested), "selected flag")
        vectors = {}
        feasible = []
        for p,r in observations.items():
            duration = float(r["makespan"])
            require(close(float(r["throughput"])*duration, r["output_tokens"]), "output throughput")
            latency_score = 0.
            passes = True
            for key,limit,weight in zip(("ttft","itl"),("slo_ttft_limit","slo_itl_limit"),cfg["weights"]):
                if r[key]:
                    latency_score += weight * float(r[key]) / float(reference[key])
                if r[limit]:
                    passes = passes and float(r[key]) <= float(r[limit])
            expected = latency_score - cfg["weights"][2] * float(r["throughput"]) / float(reference["throughput"])
            require(isclose(float(r["J"]),expected,rel_tol=1e-9,abs_tol=1e-12),"normalized J")
            require(passes == (r["slo_feasible"]=="True"), "SLO flag")
            if passes:
                feasible.append(r)
            expected_kappa = normalized_densities(
                manifest["hardware_catalog"][cfg["hardware"]], r["dtype"], cfg.get("anchor_shares")
            )
            for k,share in zip(("tc","cuda","sfu"),p):
                require(close(r["kappa_"+k], expected_kappa[k]), "throughput density " + k)
                capacity = float(r["capacity_"+k])
                require(close(capacity,share*float(r["kappa_"+k])*cfg["budget"]), "density conversion")
                require(close(float(r[k+"_busy"])*duration*capacity, r[k+"_allocated_work"]), "resource conservation")
                require(close(float(r[k+"_effective"])*duration*capacity,r[k+"_useful_work"]), "useful work")
                if float(r[k+"_allocated_work"]):
                    require(close(float(r[k+"_tile_efficiency"])*float(r[k+"_allocated_work"]),r[k+"_useful_work"]),
                            "tile utilization")
            vectors[p] = vector(r)
            require(all(x <= y or close(x,y) for x,y in zip(vector(predictions[p]),vectors[p])), "analytical bound")

        actual_front = {p for p,y in vectors.items() if not any(dominates(x,y) for x in vectors.values())}
        require(actual_front==set(front[name]), "Pareto frontier")
        require(all((observations[p]["pareto"]=="True")==(p in actual_front) for p in tested),"Pareto flag")
        best = min(float(r["makespan"]) for r in observations.values())
        best_times[name] = best
        require(close(observations[shares(saved,"fastest_")]["makespan"],best), "fastest selection")
        require(close(observations[shares(saved,"min_J_")]["J"], min(float(r["J"]) for r in observations.values())),
                "weighted selection")
        if feasible:
            choice = observations[shares(saved,"slo_best_")]
            require(saved["slo_status"] == "feasible" and choice in feasible and close(choice["throughput"],max(float(r["throughput"]) for r in feasible)),
                    "SLO throughput")
        else:
            require(saved["slo_status"]=="infeasible" and not saved["slo_best_share_tc"],"infeasible SLO")
        for p in enumerated - tested:
            b = predictions[p]
            could_meet = all(not b[k] or float(b[m]) <= float(b[k])
                             for m,k in (("ttft","slo_ttft_limit"),("itl","slo_itl_limit")))
            if could_meet:
                require(feasible and (float(b["throughput"]) <= float(saved["slo_best_throughput"])
                                      or close(b["throughput"],saved["slo_best_throughput"])),
                        "unresolved SLO candidate")
            require(any(dominates(vectors[q],vector(predictions[p])) for q in actual_front),"skipped Pareto candidate")
            require(float(predictions[p]["makespan"]) >= best or close(predictions[p]["makespan"],best),
                    "skipped makespan candidate")

    robust = read("robust")
    names = cfg.get("robust_names") or list(scenarios)
    require(len(robust)==len(tested) and {shares(r) for r in robust}==tested,"robust candidate coverage")
    for row in robust:
        relative = [float(measured[n][shares(row)]["makespan"]) / best_times[n] for n in names]
        require(close(row["worst_relative"],max(relative)), "minimax evaluation")
    score = float(robust[0]["worst_relative"])
    require(all(float(r["worst_relative"]) >= score for r in robust),"minimax ranking")
    for p in enumerated - tested:
        lower = max(float(analytic[n][p]["makespan"])/best_times[n] for n in names)
        require(lower >= score or close(lower,score),"skipped minimax candidate")
    rounds = read("rounds")
    require(sum(int(r["analytical_designs"]) for r in rounds)==len(enumerated),"analytic round accounting")
    require(sum(int(r["des_designs"]) for r in rounds)==len(tested),"DES round accounting")
    return dict(scenarios=len(scenarios), analytical_designs=len(enumerated), des_designs=len(tested),
                pareto_rows=sum(map(len,front.values())), worst_relative=score)
