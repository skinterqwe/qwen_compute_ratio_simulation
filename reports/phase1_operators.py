"""Reproduce the isolated Qwen3.8 operator experiment via the public simulator CLI."""
import argparse
import csv
import json
import os
from collections import defaultdict
from math import isclose
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "qwen3.8-27b" / "phase1"
POOLS = ("tc", "cuda", "sfu")
COMMON = ("rmsnorm", "q_proj", "k_proj", "v_proj", "qkv_split", "qkv_bias", "output_proj",
          "residual", "mlp_norm", "gate_proj", "up_proj", "silu", "down_proj", "mlp_residual")
FULL = ("qk_norm", "rope", "qk", "scale_mask", "softmax", "softmax_max", "softmax_sum",
        "softmax_exp", "softmax_reciprocal", "softmax_scale", "pv", "output_gate")
LINEAR = ("z_proj", "a_proj", "b_proj", "delta_conv", "delta_qk_norm", "delta_gates", "delta_recurrence", "delta_output_gate")


def cases():
    for layer, index, extra in (("linear", 0, LINEAR), ("full", 3, FULL)):
        for op in COMMON + extra:
            layout = "separate" if op in ("q_proj", "k_proj", "v_proj") else "native"
            yield layer, index, op, layout, "flash", ()
        yield layer, index, "packed_qkv", "fused", "flash", ()
        for layout in ("separate", "fused"):
            yield layer, index, "qkv", layout, "flash", ()
            yield layer, index, "block", layout, "flash", ()
        yield layer, index, "qkv_split", "fused", "flash", ("--materialize-qkv-split",)
        for impl in (("unfused", "online", "flash") if layer == "full" else ("flash",)):
            yield layer, index, "attention", "native", impl, ()


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run_cli(args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    result = subprocess.run([sys.executable, "-m", "qwen_ratio_sim.cli", *args], cwd=ROOT,
                            env=env, check=True, text=True, stdout=subprocess.PIPE)
    return json.loads(result.stdout)


def benchmark(output):
    output.mkdir(parents=True, exist_ok=True)
    summaries, samples = [], []
    with TemporaryDirectory(dir=output) as temp:
        temp = Path(temp)
        for workload, tokens, past in (("prefill", 65, 0), ("decode", 1, 128)):
            for layer, index, op, layout, impl, extra in cases():
                args = ["--model", "qwen3.8-27b", "--hardware", "h100", "--dtype", "bf16",
                        "--scope", op, "--layer-index", str(index), "--query-tokens", str(tokens),
                        "--past-tokens", str(past), "--q-block", "16", "--kv-block", "16",
                        "--qkv-layout", layout, "--attention-impl", impl, *extra]
                identity = dict(workload=workload, query_tokens=tokens, past_tokens=past, layer=layer,
                                scope=op, qkv_layout=layout, attention_impl=impl if layer == "full" else "recurrent",
                                materialize_split=bool(extra))
                details = temp / "details.json"
                ref = run_cli(args + ["--tc-share", str(1/3), "--cuda-share", str(1/3),
                                      "--sfu-share", str(1/3), "--diagnostics", str(details)])
                report = json.loads(details.read_text())
                # Keep one full timeline as a small readable example; any row can be regenerated.
                if workload == "prefill" and layer == "full" and op == "attention" and impl == "flash":
                    details.replace(temp / "flash_prefill.json")
                grid = temp / "grid.csv"
                # Common absolute hardware designs let even a TC-only operation be compared
                # across budgets. The log search also visits the active-pool boundaries.
                compare = ["--sample-ratio", "256", "8", "1", "--sample-ratio", "64", "32", "1",
                           "--sample-ratio", "2048", "8", "1"]
                best = run_cli(args + compare + ["--peak-grid", "3", "--diagnostics", str(details), "--csv", str(grid)])
                reference = ref["minimum_makespan_point"]
                winner = best["minimum_makespan_point"]
                geom = report["gemm"]
                row = dict(identity, samples=best["grid_points"], ref_ticks=reference["makespan"],
                           best_ticks=winner["makespan"], ref_throughput_bound=reference["throughput_bound"],
                           ref_span=reference["span"], ref_lower_bound=reference["lower_bound"],
                           ref_bottlenecks=reference["throughput_bottlenecks"],
                           ref_critical_path=reference["critical_dependency_path"], mma_tiles=geom["mma_tiles"])
                for product, counts in geom["attention_pairs"].items():
                    for field, value in counts.items():
                        row[f"{product}_pairs_{field}"] = value
                for pool in POOLS:
                    row["best_ratio_" + pool] = winner["ratio_" + pool] if winner["makespan"] else None
                    for metric in ("busy", "effective", "tile_efficiency", "peak_slots", "wait_ticks",
                                   "useful_work", "allocated_work"):
                        row[f"ref_{pool}_{metric}"] = reference[f"{pool}_{metric}"]
                summaries.append(row)
                with grid.open() as f:
                    for point in csv.DictReader(f):
                        # Keep measured rates and units, utilization and waiting at every sampled point.
                        point.pop("critical_dependency_path")
                        samples.append(dict(identity, **point))
        write_table(temp / "operators.csv", summaries)
        write_table(temp / "sweeps.csv", samples)
        for name in ("operators.csv", "sweeps.csv", "flash_prefill.json"):
            (temp / name).replace(output / name)
    print(f"{len(summaries)} operator cases, {len(samples)} sampled points")


def verify(output):
    """Check the saved report, including the zero-work view and each sampled budget."""
    def close(a, b):
        return isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-7)

    def key(row):
        return tuple(row[k] for k in ("workload", "layer", "scope", "qkv_layout", "attention_impl", "materialize_split"))

    groups = defaultdict(list)
    with (output / "sweeps.csv").open() as f:
        for r in csv.DictReader(f):
            groups[key(r)].append(r)
            elapsed = float(r["makespan"])
            assert float(r["lower_bound"]) <= elapsed * (1 + 1e-6)
            assert close(r["lower_bound"], max(float(r["span"]), float(r["throughput_bound"])))
            for pool in POOLS:
                capacity = float(r["capacity_" + pool])
                allocated = float(r[pool + "_allocated_work"])
                useful = float(r[pool + "_useful_work"])
                assert 0 <= useful <= allocated
                assert close(allocated, capacity * elapsed * float(r[pool + "_busy"]))
                assert close(useful, capacity * elapsed * float(r[pool + "_effective"]))
                if allocated:
                    assert close(useful / allocated, r[pool + "_tile_efficiency"])
                else:
                    assert r[pool + "_tile_efficiency"] == ""
    with (output / "operators.csv").open() as f:
        cases_seen = list(csv.DictReader(f))
    assert len(cases_seen) == len(groups) == 2 * len(list(cases()))
    for r in cases_seen:
        samples = groups[key(r)]
        assert int(r["samples"]) == len(samples)
        assert close(r["best_ticks"], min(float(s["makespan"]) for s in samples))
        for tc, cuda in ((256, 8), (64, 32), (2048, 8)):
            assert any(close(s["ratio_tc"], tc) and close(s["ratio_cuda"], cuda) and
                       close(s["ratio_sfu"], 1) for s in samples)
        reference = next(s for s in samples if close(s["ratio_tc"], 256) and close(s["ratio_cuda"], 8)
                         and close(s["ratio_sfu"], 1))
        assert close(r["ref_ticks"], reference["makespan"])
        if r["scope"] in ("qk", "pv", "attention") and r["layer"] == "full":
            query, past = int(r["query_tokens"]), int(r["past_tokens"])
            expected = 24 * (query * past + query * (query + 1) // 2)
            for product in ("qk", "pv"):
                if r["scope"] in (product, "attention"):
                    assert int(r[product + "_pairs_useful"]) == expected
                    assert int(r[product + "_pairs_allocated"]) >= expected
    with (output / "flash_prefill.json").open() as f:
        report = json.load(f)
    diag = report["metrics"]
    interval_ticks = {p: sum((i["end"] - i["start"]) * i["active_slots"][p] for i in diag["slot_intervals"])
                      for p in POOLS}
    stages = {s["name"]: s for s in diag["stages"]}
    for pool in POOLS:
        assert close(interval_ticks[pool], diag["resources"][pool]["busy_slot_ticks"])
    assert close(sum(stages[n]["execution_ticks"] + stages[n]["wait_ticks"] for n in diag["completion_chain"]),
                 diag["makespan"])
    print(f"Verified {len(cases_seen)} cases and {sum(map(len, groups.values()))} sampled points")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="verify the saved CSVs and reference timeline")
    options = parser.parse_args()
    output = options.output_dir.resolve()
    if not options.check:
        benchmark(output)
    verify(output)


if __name__ == "__main__":
    main()
