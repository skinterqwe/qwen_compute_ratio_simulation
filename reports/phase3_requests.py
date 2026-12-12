"""Reproduce Phase 3 request experiments with the Qwen3.8-27B CLI (64 text layers)."""
import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/qwen3.8-27b/phase3"
BASE = ["--model", "qwen3.8-27b", "--hardware", "h100", "--dtype", "bf16", "--layers", "64",
        "--flash-attention", "--phase3-metrics", "--max-waves-per-dispatch", "64"]
SERVE = ["--scope", "serving", "--requests", "4", "--concurrency", "2", "--linear-merge", "phase"]
POLICIES = ("fifo", "prefill", "decode", "weighted", "timeslice", "fair")
SLICE = "2000000"
REFERENCE = (256., 8.)
WORKLOADS = {
    "decode_heavy": ["--prompts", "1", "3", "--decode-steps", "8", "--chunk-size", "2"],
    "prefill_heavy": ["--prompts", "16", "128", "--decode-steps", "3", "--chunk-size", "16"],
}
POLICY_LOAD = ["--prompts", "4", "32", "--decode-steps", "4", "--chunk-size", "8"]
METRICS = ("makespan", "prefill_ttft", "decode_mean_itl")


def run_points(args, ratios, detail=None):
    with TemporaryDirectory() as temp:
        path = Path(temp) / "measure.csv"
        argv = [sys.executable, "-m", "qwen_ratio_sim.cli", *BASE, *args, "--csv", str(path)]
        for tc, cuda in ratios:
            argv.extend(["--sample-ratio", str(tc), str(cuda), "1"])
        if detail:
            argv.extend(["--request-report", str(Path(temp) / "detail.json")])
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        subprocess.run(argv, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, check=True)
        if detail:
            # All original times, phase attribution, request records and slot intervals.
            raw = (Path(temp) / "detail.json").read_bytes()
            detail.write_bytes(gzip.compress(raw, mtime=0))
        with path.open() as f:
            return list(csv.DictReader(f))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def ratio(row):
    return (round(float(row["ratio_tc"]), 8), round(float(row["ratio_cuda"]), 8))


def add_relative(rows):
    best = min(float(r["makespan"]) for r in rows)
    for r in rows:
        r["relative_makespan"] = float(r["makespan"]) / best
        r["near_best_makespan"] = r["relative_makespan"] <= 1.01


def minimax(rows):
    maps = {w: {ratio(r): float(r["relative_makespan"]) for r in rows if r["workload"] == w}
            for w in WORKLOADS}
    candidates = set.intersection(*(set(m) for m in maps.values()))
    shared = [{"ratio_tc": t, "ratio_cuda": c, "ratio_sfu": 1,
               **{w + "_relative": m[t,c] for w, m in maps.items()},
               "worst_relative": max(m[t,c] for m in maps.values())}
              for t,c in sorted(candidates)]
    return sorted(shared, key=lambda r: r["worst_relative"])


def hardware_search(out):
    # Same designs for both workloads. Refine around both individual minima and
    # the measured minimax candidate rather than averaging incompatible optima.
    pending = {(2.**t, 2.**c) for t in range(5,18,2) for c in range(-1,12,2)} | {REFERENCE}
    measured = {w: [] for w in WORKLOADS}
    seen = set()
    for step in (1., .5, .25, None):
        candidates = sorted(pending - seen)
        for name, opts in WORKLOADS.items():
            new = run_points(SERVE + opts, candidates)
            measured[name].extend(dict(workload=name, **r) for r in new)
            add_relative(measured[name])
        seen.update(candidates)
        print("FIFO hardware designs per workload:", len(seen), flush=True)
        if step is None:
            break
        all_rows = [r for rows in measured.values() for r in rows]
        centers = {ratio(min(rows, key=lambda r: float(r["makespan"]))) for rows in measured.values()}
        centers.add(ratio(minimax(all_rows)[0]))
        pending = {(round(tc*2**(i*step),8), round(cuda*2**(j*step),8))
                   for tc,cuda in centers for i in (-1,0,1) for j in (-1,0,1)}
    rows = [r for group in measured.values() for r in group]
    write_csv(out/"hardware.csv", rows)
    write_csv(out/"shared_hardware.csv", minimax(rows))


def nondominated(rows):
    keys = [tuple(float(r[k]) for k in METRICS) for r in rows]
    return [r for i,r in enumerate(rows) if not any(
            other != keys[i] and all(x <= y for x,y in zip(other, keys[i])) for other in keys)]


def compare(out):
    shared = ratio(load(out/"shared_hardware.csv")[0])
    local = {(round(shared[0] * 2**(i/2), 8), round(shared[1] * 2**(j/2), 8))
             for i in range(-2,3) for j in range(-2,3)}
    ratios = sorted(local | {shared, REFERENCE} | {(t,c) for t in (1024.,4096.,16384.) for c in (8.,32.,128.)})
    rows, fronts = [], []
    args = SERVE + POLICY_LOAD
    for policy in POLICIES:
        options = ["--priority", policy]
        if policy == "timeslice":
            options += ["--timeslice-ticks", SLICE]
        group = run_points(args + options, ratios)
        add_relative(group)
        rows += group
        fronts += [dict(front=policy, **r) for r in nondominated(group)]
        print("queue policy", policy, flush=True)
    fronts += [dict(front="all_nonpreemptive", **r) for r in nondominated(rows)]
    write_csv(out/"policies.csv", rows)
    write_csv(out/"pareto.csv", fronts)
    preempt = run_points(args + ["--priority", "preemptive", "--timeslice-ticks", SLICE], ratios)
    add_relative(preempt)
    write_csv(out/"preemptive.csv", preempt)
    admission = []
    for arrival in ("closed", "open"):
        for batching in ("continuous", "static"):
            opts = args + ["--arrival", arrival, "--batching", batching, "--arrival-rate", "2e-10", "--seed", "7"]
            name = f"{arrival}_{batching}"
            row = run_points(opts, [shared], detail=out/(name+".json.gz"))[0]
            admission.append(dict(cohort_case=name, **row))
    write_csv(out/"admission.csv", admission)
    independent = []
    for name, length, context, n_prefill, n_decode, steps in (
            ("prefill_heavy", 64, 128, 2, 1, 3), ("decode_heavy", 16, 2048, 1, 4, 4)):
        opts = ["--scope","mixed","--query-tokens",str(length),"--decode-context",str(context),
                "--prefill-requests",str(n_prefill),"--decode-requests",str(n_decode),"--decode-steps",str(steps)]
        for policy in ("fifo", "prefill", "decode"):
            group = run_points(opts + ["--priority", policy], [shared])
            independent.extend(dict(workload=name, **r) for r in group)
    write_csv(out/"interference.csv", independent)


def close(x,y):
    return math.isclose(float(x),float(y),rel_tol=1e-6,abs_tol=1e-10)


def detailed_requests(out):
    flat = []
    for case in ("open_static", "open_continuous", "closed_static", "closed_continuous"):
        with gzip.open(out/(case + ".json.gz"), "rt") as source:
            report = json.load(source)
        d, point = report["details"], report["point"]
        requests = d["requests"]
        assert len(requests) == point["request_count"] and close(d["makespan"],point["makespan"])
        assert sum(r["prompt_tokens"] for r in requests) == point["prompt_tokens"]
        assert sum(len(r["output_times"])-1 for r in requests) == point["decode_tokens"]
        for r in requests:
            times = r["output_times"]
            assert r["arrival"] <= r["admitted"] <= times[0] <= times[-1] == r["finished"]
            assert close(r["ttft"], times[0] - r["arrival"])
            assert close(r["prefill_latency"], times[0] - r["admitted"])
            assert close(r["queue_ticks"], r["admitted"] - r["arrival"])
            assert r["itls"] == [b-a for a,b in zip(times, times[1:])]
            assert close(r["tpot"], sum(r["itls"]) / len(r["itls"]))
            flat.append(dict(case=case, **r))
        busy = dict.fromkeys(("tc","cuda","sfu"),0.)
        peaks = dict.fromkeys(busy,0)
        for iteration in d["iterations"]:
            end = iteration["start"]
            instances = iteration["instances"]
            assert [i["layer"] for i in instances if i["layer"] is not None] == list(range(64))
            for instance in instances:
                assert instance["start"] >= end or close(instance["start"],end)
                end = instance["end"]
                template = iteration["templates"][instance["template"]]
                assert close(template["span"],end-instance["start"])
                for interval in template["slot_intervals"]:
                    dt = interval["end"] - interval["start"]
                    assert dt > 0
                    for k,n in interval["active_slots"].items():
                        assert 0 <= n <= report["details"]["slots"][k]
                        busy[k] += dt*n
                        peaks[k] = max(peaks[k],n)
            assert close(end,iteration["end"])
        for k in busy:
            assert close(busy[k], point[k+"_busy"]*d["slots"][k]*d["makespan"])
            assert peaks[k] == point[k+"_peak_slots"]
    return flat


def verify(out):
    hardware, policies, preempt, admission, mixed = [
        load(out/(n+".csv")) for n in ("hardware","policies","preemptive","admission","interference")]
    for rows in (hardware, policies, preempt, admission, mixed):
        for r in rows:
            ticks = float(r["makespan"])
            for k in ("tc","cuda","sfu"):
                work = float(r[k+"_allocated_work"])
                assert close(float(r[k+"_busy"]) * ticks * float(r["capacity_"+k]), work)
                assert close(float(r[k+"_effective"]) * ticks * float(r["capacity_"+k]),r[k+"_useful_work"])
                assert close(float(r[k+"_tile_efficiency"]) * work,r[k+"_useful_work"])
            for count, rate in (("request_count","requests_per_tick"),("prompt_tokens","prefill_tokens_per_tick"),
                                ("decode_tokens","decode_tokens_per_tick"),("output_tokens","output_tokens_per_tick")):
                assert close(int(r[count]), ticks * float(r[rate]))
    designs = {w:{ratio(r) for r in hardware if r["workload"] == w} for w in WORKLOADS}
    assert designs["decode_heavy"] == designs["prefill_heavy"] and REFERENCE in designs["decode_heavy"]
    shared = load(out/"shared_hardware.csv")
    assert len(shared) == len(designs["prefill_heavy"])
    for expected,actual in zip(minimax(hardware),shared):
        assert all(close(actual[k],v) for k,v in expected.items())
    for w in WORKLOADS:
        profile = [r for r in hardware if r["workload"] == w]
        fastest = min(profile,key=lambda r:float(r["makespan"]))
        assert close(fastest["relative_makespan"], 1.)
        for k in ("ratio_tc", "ratio_cuda"):
            assert min(float(r[k]) for r in profile) < float(fastest[k]) < max(float(r[k]) for r in profile)
    fronts = load(out/"pareto.csv")
    assert {r["policy"] for r in policies} == set(POLICIES)
    sets = [{ratio(r) for r in policies if r["policy"]==p} for p in POLICIES]
    assert all(s==sets[0] for s in sets)
    assert {r["policy"] for r in preempt} == {"preemptive"} and {ratio(r) for r in preempt}==sets[0]
    for p in (*POLICIES, "all_nonpreemptive"):
        expected = nondominated(policies if p=="all_nonpreemptive" else [r for r in policies if r["policy"]==p])
        assert {(r["policy"],ratio(r)) for r in fronts if r["front"]==p} == {(r["policy"],ratio(r)) for r in expected}
    assert {r["cohort_case"] for r in admission} == {"closed_static","closed_continuous","open_static","open_continuous"}
    assert all(int(r["mixed_iterations"]) > 0 for r in policies)
    assert len(mixed)==6
    for r in mixed:
        for k in ("prefill_ttft", "decode_mean_step"):
            assert close(r[k], float(r[k+"_solo"])*float(r[k+"_slowdown"]))
    requests = detailed_requests(out)
    stored = load(out/"requests.csv")
    assert len(stored)==len(requests)==16
    for actual,expected in zip(stored,requests):
        for k in expected:
            assert actual[k] == str(expected[k])
    print(f"Verified {len(hardware)} hardware points, {len(policies)} queue-policy points, "
          f"{len(preempt)} preemptive controls, {len(admission)} admission controls and {len(mixed)} paired mixed runs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if not args.check:
        out.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out) as temp:
            path = Path(temp)
            hardware_search(path)
            compare(path)
            write_csv(path/"requests.csv", detailed_requests(path))
            verify(path)
            for child in path.iterdir():
                child.replace(out/child.name)
    else:
        verify(out)


if __name__ == "__main__":
    main()
