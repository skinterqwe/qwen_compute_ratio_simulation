"""Reproduce published hardware anchors, independent holdouts and Qwen decode comparisons.

Run from the project root with python3 reports/phase5_calibration.py [--check].
"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qwen_ratio_sim.calibration import holdout_checks, load_calibration
from qwen_ratio_sim.design import model_from_config
from qwen_ratio_sim.design_workload import compile_workload
from qwen_ratio_sim.model import AttentionShape
from qwen_ratio_sim.physical_timing import evaluate_physical


def hardware_rows():
    rows = []
    for device, dtypes in (("h100", ("bf16", "fp16", "fp8")), ("a100", ("bf16", "fp16"))):
        for dtype in dtypes:
            profile = load_calibration(device, dtype)
            provenance = profile.provenance
            entry = provenance["profile"]
            source = ("kempner" if device == "h100" else "ampere_bf16" if dtype == "bf16" else "cloud_lottery")
            for metric, value, unit, kind, field, src in (
                ("tc", profile.reference_rates["tc"], "FLOP/ns", "published_measurement", "compute", source),
                ("hbm", profile.bandwidth_bytes_per_ns, "byte/ns", "published_measurement", "memory",
                 "kempner" if device == "h100" else "ampere_copy"),
                ("launch", profile.launch_ns, "ns", "host_platform_proxy", "launch", "launch"),
            ):
                rows.append(dict(device=device, dtype=dtype, metric=metric, unit=unit, input_kind=kind, model=value,
                                 independent_observation=None, signed_relative_error=None,
                                 conditions=entry["observations"][field], source=provenance["sources"][src]))
            for check in holdout_checks(profile):
                rows.append(dict(device=device, dtype=dtype, metric=check["metric"],
                                 unit="byte/ns" if check["metric"].startswith("bandwidth") else "TFLOP/s",
                                 input_kind="independent_holdout", model=check["calibrated"],
                                 independent_observation=check["observed"], signed_relative_error=check["relative_error"],
                                 conditions=check["context"], source=check["url"]))
    return rows


def inference_rows():
    """A frozen anchor compared with stock dense-KV SGLang decode; no fit to these data."""
    model, vocab = model_from_config("qwen3.8-27b")
    rows = []
    cases = (
        ("a100", "bf16", 65536, 27.5, "Table 6. Single A100-80GB; the section covers both PCIe/SXM sites "
         "and does not label the form factor of this specific run. Stock BF16 weights and KV, CUDA graphs on."),
        ("h100", "fp8", 65000, 28.1, "Table 15. H100 80GB HBM3, stock block-FP8 weights and FP8 E5M2 KV, "
         "no MTP. Activation precision, block scales and FA3 kernel specialization differ from this model."),
    )
    for device, dtype, history, measured, conditions in cases:
        profile = load_calibration(device, dtype)
        hw = profile.resources()
        shape = AttentionShape(1, 1, 1, include_mlp=True, attention_impl="flash", q_block=16, kv_block=64,
                               linear_block=16)
        work = compile_workload(replace(model, dtype=dtype), hw, shape, mode="decode", context=history,
                                output_tokens=1, vocab=vocab, physical_traffic=True)
        for policy, launch in (("profile_launch", profile.launch_ns), ("device_graph_proxy", 0.0)):
            result = evaluate_physical(work, hw, bandwidth_bytes_per_ns=profile.bandwidth_bytes_per_ns,
                                       launch_ns=launch, sync_ns=profile.sync_ns, overlap=1.)
            rate = result["output_tokens_per_second"]
            rows.append(dict(device=device, profile=profile.name, dtype=dtype, kv_dtype=dtype, batch=1,
                             context=history, steps_modeled=1, policy=policy, launch_ns=launch,
                             modeled_decode_tps=rate, reported_decode_tps=measured,
                             signed_relative_error=rate / measured - 1,
                             model_ms=result["makespan"]/1e6, reported_ms=1000/measured,
                             hbm_bytes=result["hbm_bytes"], conditions=conditions,
                             window="Model: one cached step. Observation: mean decode tokens/s at about 64K; "
                                    "step count and exact token positions unspecified. Both exclude prefill.",
                             source="https://zellige.ai/research/basinkv"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/qwen3.8-27b/phase5")
    parser.add_argument("--check", action="store_true", help="recompute using the current profiles and compare CSVs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as temp:
        for name, rows in (("calibration_checks.csv", hardware_rows()), ("decode_holdouts.csv", inference_rows())):
            path = Path(temp) / name
            with path.open("w", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            target = args.output_dir / name
            if args.check:
                if path.read_bytes() != target.read_bytes():
                    parser.error("regenerated holdout data differs from " + str(target))
            else:
                path.replace(target)
            print(name, len(rows), "rows")


if __name__ == "__main__":
    main()
