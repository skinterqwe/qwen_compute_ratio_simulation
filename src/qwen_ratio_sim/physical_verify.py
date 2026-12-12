"""Independent audit of saved, finite-grid physical timing experiments."""
from collections import Counter, defaultdict
import csv
import json
from math import inf, isclose
from pathlib import Path

from .traffic import BYTE_KINDS


POOLS = ("tc", "cuda", "sfu")
VARIANTS = ("physical", "infinite_hbm", "half_hbm", "double_hbm", "no_overlap", "no_launch",
            "fence_200ns", "no_shared_issue", "no_resident_cap", "compute_only_dag")


def require(value, message):
    if not value:
        raise ValueError("invalid physical report: " + message)


def equal(actual, expected, message):
    require(isclose(float(actual), float(expected), rel_tol=1e-8, abs_tol=1e-18), message)


def shares(row):
    return tuple(float(row["share_" + k]) for k in POOLS)


def rates(row, split, profile):
    anchor = profile.get("anchor_shares", dict.fromkeys(POOLS, 1/3))
    capacity = [fraction * profile["reference_rates"][k] / anchor[k] for k, fraction in zip(POOLS, split)]
    peak = [fraction * profile["peak_rates"][k] / anchor[k] for k, fraction in zip(POOLS, split)]
    for i, k in enumerate(POOLS):
        equal(row["capacity_"+k], capacity[i], "effective capacity "+k)
        equal(row["ratio_"+k], capacity[i]/capacity[-1], "effective ratio "+k)
        equal(row["peak_ratio_"+k], peak[i]/peak[-1], "hardware peak ratio "+k)
    return capacity


def compute_accounting(row, capacities):
    duration = float(row["makespan"])
    for k, cap in zip(POOLS, capacities):
        equal(float(row[k+"_busy"])*duration*cap, row[k+"_allocated_work"], "allocated work "+k)
        equal(float(row[k+"_effective"])*duration*cap, row[k+"_useful_work"], "effective work "+k)
        if float(row[k+"_allocated_work"]):
            equal(float(row[k+"_tile_efficiency"])*float(row[k+"_allocated_work"]),row[k+"_useful_work"],"tile efficiency")
        require(0 <= float(row[k+"_busy"]) <= 1+1e-8,"busy slots "+k)


def timing(row, bandwidth, launch_ns, sync_ns, capacities=None, overlap=1):
    duration = float(row["makespan"])
    require(duration > 0 and row["time_unit"]=="ns", "physical time unit")
    checksum = sum(float(row[k]) for k in ("compute_ns","hbm_ns","launch_overhead_ns","sync_overhead_ns","issue_wait_ns"))
    equal(duration, checksum-float(row["overlap_ns"]), "time decomposition")
    require(0 <= float(row["overlap_ns"]) <= overlap * min(float(row["compute_ns"]),float(row["hbm_ns"])) * (1+1e-10),
            "compute/HBM overlap")
    total_bytes = sum(float(row["hbm_"+k+"_bytes"]) for k in BYTE_KINDS)
    equal(row["hbm_bytes"], total_bytes, "HBM bytes")
    equal(row["hbm_ns"], total_bytes / bandwidth, "HBM service")
    equal(row["launch_overhead_ns"], int(row["launches"])*launch_ns, "launch overhead")
    equal(row["sync_overhead_ns"], int(row["syncs"])*sync_ns, "synchronization overhead")
    equal(row["hbm_utilization"], float(row["hbm_ns"])/duration, "HBM utilization")
    equal(row["output_tokens_per_second"], 1e9 * int(row["output_tokens"])/duration, "output rate")
    if capacities is not None:
        compute_accounting(row, capacities)


def _kernel_trace(detail, row, device, overlap):
    total = Counter()
    templates = {}
    for t in detail["templates"]:
        templates[t["template"]] = t
        elapsed = 0.
        for kernel in t["kernels"]:
            equal(kernel["hbm_bytes"],sum(kernel["hbm_by_category"].values()),"kernel bytes")
            equal(kernel["hbm_ns"],kernel["hbm_bytes"]/device["bandwidth_bytes_per_ns"],"kernel HBM service")
            equal(kernel["overlap_ns"],overlap*min(kernel["compute_ns"],kernel["hbm_ns"]),"kernel overlap")
            equal(kernel["launch_overhead_ns"],kernel["launches"]*device["launch_ns"],"kernel launch")
            equal(kernel["sync_overhead_ns"],kernel["syncs"]*device["sync_ns"],"kernel fence")
            equal(kernel["duration_ns"],kernel["compute_ns"]+kernel["hbm_ns"]-kernel["overlap_ns"]+
                  kernel["launch_overhead_ns"]+kernel["sync_overhead_ns"]+kernel["issue_wait_ns"],"kernel elapsed")
            elapsed += kernel["duration_ns"]
            for k,n in kernel["hbm_by_category"].items():
                total[k] += n*t["repetitions"]
        equal(t["duration_ns"],elapsed,"template elapsed")
    counts = Counter()
    end = incoming = first = later = 0.
    for i in detail["iterations"]:
        equal(i["start_ns"],end,"iteration start")
        start = end
        for ident in i["templates"]:
            t = templates[ident]
            counts[ident] += 1
            # Issue cooldown can elapse during earlier memory-only groups and
            # the first compute launch. A memory-only template issues no grant.
            prefix = 0.
            for k in t["kernels"]:
                if k["compute_ns"]:
                    first_launch = prefix + k["launch_overhead_ns"]
                    end += max(0., incoming - first_launch)
                    incoming = t["remaining_issue_ns"]
                    break
                prefix += k["duration_ns"]
            else:
                incoming = max(0., incoming - prefix)
            end += t["duration_ns"]
        equal(end,i["end_ns"],"iteration completion")
        first += i["pending_first"]*(end-start)
        later += i["pending_decode"]*(end-start)
    require(all(counts[i]==t["repetitions"] for i,t in templates.items()),"template repetitions")
    equal(end,row["makespan"],"expanded trace makespan")
    equal(end,detail["makespan_ns"],"detailed makespan")
    requests, outputs = int(row["request_count"]), int(row["output_tokens"])
    if row["prefill_ttft"]:
        equal(first/requests,row["prefill_ttft"],"trace TTFT")
    if outputs > requests:
        equal(later/(outputs-requests),row["decode_mean_itl"],"trace ITL")
    for k in BYTE_KINDS:
        equal(total[k],detail["hbm_by_category"][k],"trace category")
        equal(total[k],row["hbm_"+k+"_bytes"],"expanded traffic")


def _vec(r):
    return tuple(float(r[k]) for k in ("ttft", "itl") if r[k]) + (-float(r["throughput"]),)


def _dominates(left,right):
    return left != right and all(x <= y for x,y in zip(left,right))


def verify(directory):
    directory = Path(directory)
    manifest = json.loads((directory/"manifest.json").read_text())
    detailed = json.loads((directory/"kernel_timing.json").read_text())
    config = manifest["configuration"]
    counts = manifest["counts"]
    tables = {}
    devices = set(config["devices"])
    require(set(detailed)==set(manifest["devices"])==devices,"device coverage")
    for name in ("analytic","measured","summary","common","pareto","rounds","controls"):
        with (directory/(name+".csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        require(len(rows)==counts[name] and {r["device"] for r in rows}==devices,"table size/devices "+name)
        require(all(r["dtype"]==config["dtype"] for r in rows),"precision "+name)
        tables[name] = rows
    for device in devices:
        profile = manifest["devices"][device]
        by_device = {name:[r for r in rows if r["device"]==device] for name,rows in tables.items()}
        names = set(config["workloads"])
        table = {}
        for name in ("analytic","measured","pareto"):
            result = defaultdict(dict)
            for r in by_device[name]:
                p = shares(r)
                equal(sum(p), 1., "budget")
                require(min(p)>0 and p not in result[r["scenario"]], "positive, unique design")
                result[r["scenario"]][p]=r
            require(set(result)==names,"scenario coverage "+name)
            table[name]=result
        summaries = {r["scenario"]:r for r in by_device["summary"]}
        require(set(summaries)==names and len(summaries)==len(by_device["summary"]),"summaries")
        controls = {(r["scenario"],r["variant"]):r for r in by_device["controls"]}
        require(set(controls)=={(name,v) for name in names for v in VARIANTS}
                and len(controls)==len(by_device["controls"]),"control coverage")
        enumerated = set(next(iter(table["analytic"].values())))
        tested = set(next(iter(table["measured"].values())))
        div = config["divisions"]
        expected_coarse = {(round(i/div,13),round(j/div,13),round((div-i-j)/div,13))
                           for i in range(1,div) for j in range(1,div-i)}
        require(expected_coarse<=enumerated and tested<=enumerated,"coarse simplex coverage")
        require(all(tuple(round(a,13) for a in s) in tested for s in config["seed_shares"]),"seed coverage")
        common = by_device["common"]
        require(len(common)==len(tested) and {shares(r) for r in common}==tested,"common candidates")
        shared = shares(common[0])
        prior = profile.get("anchor_shares", dict.fromkeys(POOLS, 1/3))
        anchor = tuple(round(prior[k],13) for k in POOLS)
        require(min(anchor) > 0, "positive physical anchor")
        equal(sum(anchor), 1., "physical anchor budget")
        reference = config.get("reference", prior)
        reference = tuple(round(reference[k],13) for k in POOLS) if isinstance(reference, dict) else tuple(round(v,13) for v in reference)
        require(anchor in tested and reference in tested, "anchor and reference design coverage")
        bests = {}
        for name in names:
            predictions,obs,front = [table[k][name] for k in ("analytic","measured","pareto")]
            require(set(predictions)==enumerated and set(obs)==tested,"matched budgets")
            options = config["workloads"][name]
            mode = options["mode"]
            request_count = options.get("request_count",4) if mode == "serving" else options.get("batch",1)
            output_count = request_count * (1 if mode == "prefill" else options.get("output_tokens",3))
            require(all(int(r["request_count"])==request_count and int(r["output_tokens"])==output_count
                        for r in obs.values()),"request throughput denominator")
            for p,b in predictions.items():
                rates(b,p,profile)
                timing(b, profile["bandwidth_bytes_per_ns"],profile["launch_ns"],profile["sync_ns"],overlap=config["overlap"])
                require((b["selected"]=="True")== (p in tested), "selection marker")
            for p,r in obs.items():
                cap = rates(r,p,profile)
                timing(r,profile["bandwidth_bytes_per_ns"],profile["launch_ns"],profile["sync_ns"],cap,config["overlap"])
                equal(r["throughput"],output_count/float(r["makespan"]),"Pareto throughput")
                if mode != "decode":
                    equal(r["ttft"],r["prefill_ttft"],"Pareto TTFT")
                if mode != "prefill" and (r["decode_mean_itl"] or r["decode_tpot"]):
                    equal(r["itl"],r["decode_mean_itl"] or r["decode_tpot"],"Pareto ITL")
                require(all(a<=b or isclose(a,b,rel_tol=1e-8) for a,b in zip(_vec(predictions[p]),_vec(r))),"optimistic bounds")
                require(float(predictions[p]["makespan"])<=float(r["makespan"])*(1+1e-8),"makespan bound")
            best = min(float(r["makespan"]) for r in obs.values())
            bests[name] = best
            summary = summaries[name]
            equal(summary["best_ms"],best/1e6,"scenario winner")
            equal(summary["makespan"],best,"summary time")
            equal(obs[shares(summary)]["makespan"],best,"winning coordinates")
            equal(summary["reference_ms"],float(obs[reference]["makespan"])/1e6,"reference milliseconds")
            if "device_reference_ms" in summary:
                equal(summary["device_reference_ms"],float(obs[anchor]["makespan"])/1e6,"device anchor milliseconds")
            require({p for p,r in obs.items() if r["reference"]=="True"} == {reference}, "objective reference marker")
            equal(summary["common_over_best"],float(obs[shared]["makespan"])/best,"common design slowdown")
            equal(summary["common_ms"],float(obs[shared]["makespan"])/1e6,"common design milliseconds")
            near = {p for p,r in obs.items() if float(r["makespan"])<=best*1.01}
            require(near=={p for p,r in obs.items() if r["within_one_percent"]=="True"}
                    and len(near)==int(summary["within_one_percent_count"]), "near-optimal set")
            vectors = {p:_vec(r) for p,r in obs.items()}
            actual = {p for p,y in vectors.items() if not any(_dominates(x,y) for x in vectors.values())}
            require(actual==set(front)=={p for p,r in obs.items() if r["pareto"]=="True"},"complete Pareto set")
            for p in actual:
                require(_vec(front[p])==vectors[p],"Pareto timing")
            for p in enumerated-tested:
                require(any(_dominates(vectors[w], _vec(predictions[p])) for w in actual),"unresolved Pareto candidate")
                require(float(predictions[p]["makespan"])>=best*(1-1e-8),"unresolved fastest point")
            for variant in VARIANTS:
                r = controls[name,variant]
                equal(r["relative"],float(r["makespan"])/float(obs[shared]["makespan"]),"control ratio")
                if variant=="compute_only_dag":
                    compute_accounting(r, rates(obs[shared],shared,profile))
                    equal(r["output_tokens_per_tick"],int(r["output_tokens"])/float(r["makespan"]),"ideal throughput")
                    continue
                bw = profile["bandwidth_bytes_per_ns"]
                bw = {"infinite_hbm":inf,"half_hbm":bw/2,"double_hbm":bw*2}.get(variant,bw)
                timing(r,bw,0 if variant=="no_launch" else profile["launch_ns"],
                       200 if variant=="fence_200ns" else profile["sync_ns"],
                       rates(obs[shared],shared,profile),0 if variant=="no_overlap" else config["overlap"])
                equal(r["hbm_bytes"],obs[shared]["hbm_bytes"],"fixed-design HBM bytes")
            equal(controls[name,"physical"]["relative"],1,"physical control")
        for r in common:
            p = shares(r)
            rates(r,p,profile)
            ratios=[]
            for n in config["robust_names"]:
                loss = float(table["measured"][n][p]["makespan"])/bests[n]
                equal(loss,r[n+"_relative"],"common loss")
                ratios.append(loss)
            equal(r["worst_relative"],max(ratios),"common worst loss")
        score = float(common[0]["worst_relative"])
        require(all(float(r["worst_relative"])>=score for r in common),"minimax winner")
        for p in enumerated-tested:
            optimistic = max(float(table["analytic"][n][p]["makespan"])/bests[n] for n in config["robust_names"])
            require(optimistic>=score*(1-1e-8),"unresolved common design")
        require(set(detailed[device])==names.intersection(("decode_short","service_prefill")),"kernel details")
        for n, detail in detailed[device].items():
            _kernel_trace(detail,table["measured"][n][shared],profile,config["overlap"])
        require(sum(int(r["des_designs"]) for r in by_device["rounds"])==len(tested),"round DES count")
        require(sum(int(r["analytical_designs"]) for r in by_device["rounds"])==len(enumerated),"round analytical count")
    return dict(devices=len(devices),workloads=len(config["workloads"]),analytical_points=counts["analytic"],
                measured_points=counts["measured"],pareto_points=counts["pareto"],controls=counts["controls"])
