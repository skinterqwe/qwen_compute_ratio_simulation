"""Reproduce the single-layer Qwen3.8-27B token/tile experiments through the simulator CLI."""
import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from itertools import groupby
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "qwen3.8-27b" / "phase2"
POOLS = ("tc", "cuda", "sfu")
RAGGED = ["--token-request", "prefill:29:0", "--token-request", "decode:1:64",
          "--token-request", "decode:1:128"]


def scenarios():
    for name, layer in (("linear", "0"), ("full", "3")):
        for length in (32, 512):
            yield f"{name}_prefill_{length}", layer, ["--query-tokens", str(length)]
        yield f"{name}_decode_128", layer, ["--query-tokens", "1", "--past-tokens", "128"]
    for partitions in (1, 2, 4, 8):
        yield f"decode_4095_p{partitions}", "3", ["--query-tokens", "1", "--past-tokens", "4095",
                                                  "--partitions", str(partitions)]
    for width in (4, 16, 64):
        yield f"block_{width}", "3", ["--query-tokens", "65", "--token-block", str(width)]
    for batch in (1, 4):
        yield f"batch_{batch}", "3", ["--query-tokens", "8", "--batch", str(batch)]
    for merge, bucket in (("all", 0), ("phase", 0), ("request", 0), ("all", 256), ("all", 64)):
        yield f"ragged_{merge}_{bucket}", "3", [*RAGGED, "--attention-impl", "unfused", "--include-mlp",
                                               "--linear-merge", merge, "--context-bucket-size", str(bucket)]


def invoke(args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    proc = subprocess.run([sys.executable, "-m", "qwen_ratio_sim.cli", *args], cwd=ROOT,
                          env=env, check=True, text=True, stdout=subprocess.PIPE)
    return json.loads(proc.stdout)


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    summaries, samples, tokens, waits, batches = [], [], [], [], []
    with TemporaryDirectory(dir=output) as directory:
        temp = Path(directory)
        for name, layer, options in scenarios():
            args = ["--scope", "tokens", "--model", "qwen3.8-27b", "--hardware", "h100", "--dtype", "bf16",
                    "--layer-index", layer, "--attention-impl", "flash", "--q-block", "16", "--kv-block", "64",
                    "--token-block", "16", *options]
            ref_path = temp / "ref.json"
            common = ["--sample-ratio", "256", "8", "1"]
            invoke([*args, *common, "--diagnostics", str(ref_path)])
            ref = json.loads(ref_path.read_text())
            p = ref["metrics"]
            refrow = ref["point"]
            grid = temp / "grid.csv"
            scan = invoke([*args, *common, "--sample-ratio", "64", "32", "1", "--sample-ratio", "2048", "8", "1",
                           "--peak-grid", "3", "--csv", str(grid)])
            best = scan["minimum_makespan_point"]
            row = dict(case=name, layer_index=layer, requests=json.dumps(ref["settings"]["token_request"]),
                       samples=scan["grid_points"], best_ticks=best["makespan"])
            for key in ("makespan","operator_barrier_ticks","operator_pipeline_speedup","pipeline_efficiency",
                        "span","throughput_bound","lower_bound","cross_token_operator_overlap",
                        "cross_token_kernel_overlap","overlap_tc_cuda","overlap_tc_sfu","overlap_cuda_sfu",
                        "overlap_2plus","overlap_3","token_count","token_first_ticks","token_mean_ticks",
                        "token_p95_ticks","token_last_ticks","merge_stage_count","merge_active_ticks",
                        "merge_tc_allocated_work","merge_cuda_allocated_work","merge_sfu_allocated_work"):
                row["ref_" + key] = refrow[key]
            for pool in POOLS:
                row["best_ratio_" + pool] = best["ratio_" + pool]
                for metric in ("busy","effective","tile_efficiency","wait_ticks","useful_work","allocated_work"):
                    row[f"ref_{pool}_{metric}"] = refrow[f"{pool}_{metric}"]
            kernels = {stage["name"]:stage["kernel"] or stage["operator"] for stage in p["stages"]}
            # Compact consecutive occurrences; full paths remain in diagnostics.
            row["ref_critical_kernels"] = " -> ".join(k for k, _ in groupby(kernels[n] for n in p["critical_dependency_path"]))
            row["ref_critical_stages"] = len(p["critical_dependency_path"])
            summaries.append(row)
            tokens.extend(dict(case=name, **t) for t in p["tokens"])
            waits.extend(dict(case=name, kernel=k, **w) for k,w in p["operators"].items())
            batches.append(dict(case=name, requests=p["requests"], groups=p["batch_groups"]))
            with grid.open() as f:
                for sample in csv.DictReader(f):
                    sample.pop("critical_dependency_path")
                    sample.pop("completion_chain")
                    samples.append(dict(case=name, **sample))
            if name == "full_prefill_32":
                ref_path.replace(temp / "prefill_dag.json")
            print(name, row["samples"], flush=True)
        for row in summaries:
            if row["case"].startswith("decode_4095_"):
                control = next(r for r in summaries if r["case"] == "decode_4095_p1")
                row["ref_split_k_speedup"] = control["ref_makespan"] / row["ref_makespan"]
            else:
                row["ref_split_k_speedup"] = None
        write_table(temp / "layers.csv", summaries)
        write_table(temp / "sweeps.csv", samples)
        write_table(temp / "tokens.csv", tokens)
        write_table(temp / "operator_wait.csv", waits)
        (temp / "batch_groups.json").write_text(json.dumps(batches, indent=2) + "\n")
        for filename in ("layers.csv","sweeps.csv","tokens.csv","operator_wait.csv","batch_groups.json","prefill_dag.json"):
            (temp / filename).replace(output / filename)


def verify(output):
    def table(name):
        with (output/name).open() as f:
            return list(csv.DictReader(f))
    def close(a,b):
        return isclose(float(a),float(b),rel_tol=1e-6,abs_tol=1e-7)
    rows = {r["case"]:r for r in table("layers.csv")}
    assert set(rows) == {name for name,_,_ in scenarios()}
    grids = defaultdict(list)
    for s in table("sweeps.csv"):
        grids[s["case"]].append(s)
        ticks = float(s["makespan"])
        assert 0 < float(s["lower_bound"]) <= ticks * (1+1e-7)
        assert close(s["pipeline_efficiency"], float(s["lower_bound"])/ticks)
        for pool in POOLS:
            assert close(s[pool+"_allocated_work"], float(s["capacity_"+pool]) * ticks * float(s[pool+"_busy"]))
        assert float(s["overlap_3"]) <= float(s["overlap_2plus"]) + 1e-9
    tokens = defaultdict(list)
    for t in table("tokens.csv"):
        tokens[t["case"]].append(t)
    operators = defaultdict(list)
    for op in table("operator_wait.csv"):
        operators[op["case"]].append(op)
    with (output / "batch_groups.json").open() as f:
        batch_info = {r["case"]: r for r in json.load(f)}
    assert set(batch_info) == set(rows) == set(operators) == set(grids) == set(tokens)
    for case,row in rows.items():
        assert int(row["samples"]) == len(grids[case])
        assert close(row["best_ticks"],min(float(s["makespan"]) for s in grids[case]))
        ids = {(int(t["request_id"]),int(t["token_index"])) for t in tokens[case]}
        requests = json.loads(row["requests"])
        assert ids == {(i,t) for i,(_,q,past) in enumerate(requests) for t in range(past,past+q)}
        assert len(ids) == len(tokens[case]) == int(row["ref_token_count"])
        assert close(max(float(t["output_ready"]) for t in tokens[case]),row["ref_makespan"])
        assert close(sum(float(op["wait_ticks"]) for op in operators[case]),
                     sum(float(row["ref_" + k + "_wait_ticks"]) for k in POOLS))
        for group in batch_info[case]["groups"]:
            assert sum(group["rows_before_merge"]) == group["logical_rows"] <= group["allocated_rows"]
            assert close(group["padding_ratio"], 1 - group["logical_rows"] / group["allocated_rows"])
        reference = next(s for s in grids[case] if close(s["ratio_tc"],256) and close(s["ratio_cuda"],8)
                         and close(s["ratio_sfu"],1))
        assert close(row["ref_makespan"],reference["makespan"])
        assert close(row["ref_operator_pipeline_speedup"],float(reference["operator_barrier_ticks"])/float(reference["makespan"]))
    with (output / "prefill_dag.json").open() as f:
        details = json.load(f)["metrics"]
    nodes = details["nodes"]
    measured = {s["name"]: s for s in details["stages"]}
    assert nodes.keys() == measured.keys()
    for name,node in nodes.items():
        assert measured[name]["start"] >= max((measured[d]["end"] for d in node["deps"]),default=0)
        assert node["token_ranges"] and node["tile"] and node["output_state"]
    witness = details["pool_overlap"]["examples"]["cross_token_operator"]
    lhs, rhs = (nodes[n] for n in witness["stages"])
    assert lhs["operator"] != rhs["operator"] and witness["end"] > witness["start"]
    assert all(i != j or b <= c or d <= a
               for i,a,b in lhs["token_ranges"] for j,c,d in rhs["token_ranges"])
    assert int(rows["decode_4095_p1"]["ref_merge_stage_count"]) == 0
    assert int(rows["decode_4095_p4"]["ref_merge_stage_count"]) > 0
    assert any(float(r["ref_cross_token_operator_overlap"]) > 0 for r in rows.values())
    print(f"Verified {len(rows)} scenarios and {sum(map(len, grids.values()))} sampled points")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check:
        run(args.output_dir.resolve())
    verify(args.output_dir.resolve())
