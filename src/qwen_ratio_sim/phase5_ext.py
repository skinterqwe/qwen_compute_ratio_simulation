"""Phase 5 extended physical sweeps: 64K long context, Chunkwise WY DeltaNet, and W4A16 dequantization."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from dataclasses import replace
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from .calibration import Calibration, load_calibration
from .design import model_from_config
from .design_search import search_designs
from .design_workload import compile_workload
from .experiments import throughput_ratio
from .model import AttentionShape, ResourceKind
from .physical import POOLS, profile_row, write_csv
from .physical_timing import evaluate_physical
from .traffic import BYTE_KINDS

DEFAULT = Path(__file__).with_name("configs") / "phase5_ext.json"


def _load_profile(cfg, device, dtype):
    survey = cfg.get("survey_profiles", {})
    if device not in survey:
        prof = load_calibration(device, dtype)
        return replace(prof, max_waves_per_dispatch=cfg["max_waves_per_dispatch"])
    entry = survey[device]
    tc_dtype = "bf16" if dtype == "w4a16" else dtype
    if tc_dtype not in entry["peak_tc_tflops"]:
        raise ValueError(f"no {dtype} entry for survey device {device}")
    peak = {
        ResourceKind.TC: entry["peak_tc_tflops"][tc_dtype] * 1000.0,
        ResourceKind.CUDA: entry["simd_fp32_tflops"] * 500.0,  # 1 FFMA instruction = 2 FP32 FLOP
        ResourceKind.SFU: entry["sfu_tops"] * 1000.0,
    }
    reference = dict(peak)
    reference[ResourceKind.TC] = entry["sustained_tc_tflops"][tc_dtype] * 1000.0
    anchor = {k: 1.0 / 3.0 for k in POOLS}
    return Calibration(
        device=device,
        name=entry["name"],
        dtype=dtype,
        peak_rates=peak,
        reference_rates=reference,
        bandwidth_bytes_per_ns=entry["sustained_bandwidth_gb_s"],
        launch_ns=entry["launch_ns"],
        sync_ns=entry["sync_ns"],
        issue_interval_ns=1.0 / entry["scalar_clock_ghz"],
        resident_limit=entry["resident_limit"],
        slots={ResourceKind(k): int(v) for k, v in entry["slots"].items()},
        max_waves_per_dispatch=cfg["max_waves_per_dispatch"],
        provenance={"profile_kind": entry["profile_kind"], "profile": entry},
        anchor_shares=anchor,
    )


def _resources(profile, shares, max_issue_events):
    hw = profile.resources(shares)
    return replace(hw, max_issue_events=max_issue_events)


def _compile_sweep_workloads(cfg, sweep, profile):
    model, vocab = model_from_config(sweep["model"])
    updates = {"dtype": profile.dtype}
    for key in ("quant_group_size", "quant_meta_bytes_per_group", "dequant_ops_per_weight",
                "dequant_m_tile", "quantize_lm_head"):
        if key in sweep:
            updates[key] = sweep[key]
    model = replace(model, **updates)
    base = _resources(profile, None, cfg["max_issue_events"])
    cases = {}
    for name, definition in sweep["workloads"].items():
        options = dict(definition)
        query = options.pop("query_tokens", 1)
        batch = options.pop("batch", 1)
        partitions = options.pop("partitions", 1)
        impl = options.pop("attention_impl", "flash")
        past = options.pop("past_tokens", 0)
        q_block = options.pop("query_block", 64)
        kv_block = options.pop("kv_block", 64)
        linear_block = options.pop("linear_block", 64)
        delta_impl = options.pop("delta_impl", sweep.get("delta_impl", "recurrent"))
        delta_chunk = options.pop("delta_chunk", sweep.get("delta_chunk", 64))
        flash_sram_q_block = options.pop("flash_sram_q_block", sweep.get("flash_sram_q_block", None))
        options.setdefault("linear_merge", cfg["linear_merge"])
        shape = AttentionShape(
            batch, query, past + query, past_tokens=past, include_mlp=True,
            attention_impl=impl, partitions=partitions,
            q_block=q_block, kv_block=kv_block, linear_block=linear_block,
            delta_impl=delta_impl, delta_chunk=delta_chunk,
            flash_sram_q_block=flash_sram_q_block,
        )
        cases[name] = compile_workload(model, base, shape, physical_traffic=True, vocab=vocab, **options)
    return cases


def _enrich_ratios(row):
    ptc = float(row["peak_ratio_tc"])
    pcu = float(row["peak_ratio_cuda"])
    row["industry_peak_tc_per_simd_flop"] = ptc / (2.0 * pcu) if pcu > 0 else 0.0
    row["industry_peak_simd_flop_per_sfu"] = 2.0 * pcu
    row["industry_peak_tc_per_sfu"] = ptc
    etc = float(row["ratio_tc"])
    ecu = float(row["ratio_cuda"])
    row["industry_sust_tc_per_simd_flop"] = etc / (2.0 * ecu) if ecu > 0 else 0.0
    return row


def run_sweep(cfg, sweep):
    profile = _load_profile(cfg, sweep["device"], sweep["dtype"])
    cases = _compile_sweep_workloads(cfg, sweep, profile)
    timing = dict(
        bandwidth_bytes_per_ns=profile.bandwidth_bytes_per_ns,
        launch_ns=profile.launch_ns,
        sync_ns=profile.sync_ns,
        overlap=cfg["overlap"],
    )

    def hardware(shares):
        return _resources(profile, shares, cfg["max_issue_events"])

    def measure(name, shares, analytic):
        hw = hardware(shares)
        r = evaluate_physical(cases[name], hw, analytical=analytic, **timing)
        r.update(profile_row(profile, hw))
        _enrich_ratios(r)
        r["ttft"] = r["prefill_ttft"]
        r["itl"] = r["decode_mean_itl"] if r["decode_mean_itl"] is not None else r["decode_tpot"]
        r["throughput"] = r["output_tokens_per_tick"]
        return r

    anchor = tuple(profile.anchor_shares[k] for k in POOLS)
    result = search_designs(
        list(cases),
        lambda n, s: measure(n, s, True),
        lambda n, s: measure(n, s, False),
        divisions=cfg["divisions"],
        shortlist=2,
        refinements=cfg["refinements"],
        seed_shares=[*cfg["seed_shares"], anchor],
        reference=anchor,
        robust_names=sweep["robust_names"],
        slo_factors=(None, None),
    )
    measured = result["measured"]
    common = result["robust"]

    def shares_of(row):
        return tuple(row["share_" + k.value] for k in POOLS)

    meta = {
        "sweep_id": sweep["id"],
        "device": sweep["device"],
        "device_name": profile.name,
        "dtype": sweep["dtype"],
        "model": sweep["model"],
        "delta_impl": sweep.get("delta_impl", "na"),
        "dequant_ops_per_weight": sweep.get("dequant_ops_per_weight", 0),
    }

    for row in common:
        row.update(profile_row(profile, hardware(shares_of(row))))
        _enrich_ratios(row)

    summary_rows = []
    stock_shares = tuple(round(v, 13) for v in anchor)
    common_shares = shares_of(common[0])
    for name in cases:
        rows = [r for r in measured if r["scenario"] == name]
        best = min(rows, key=lambda r: r["makespan"])
        stock = next(r for r in rows if shares_of(r) == stock_shares)
        incumbent = next(r for r in rows if shares_of(r) == common_shares)
        near = [r for r in rows if r["makespan"] <= best["makespan"] * 1.01]
        summary_rows.append(dict(
            **meta,
            scenario=name,
            stock_ms=stock["makespan"] / 1e6,
            best_ms=best["makespan"] / 1e6,
            common_ms=incumbent["makespan"] / 1e6,
            best_speedup_vs_stock=stock["makespan"] / best["makespan"],
            common_speedup_vs_stock=stock["makespan"] / incumbent["makespan"],
            common_over_best=incumbent["makespan"] / best["makespan"],
            within_1pct_count=len(near),
            measured_count=len(rows),
            stock_hbm_util=stock["hbm_utilization"],
            stock_tc_busy=stock["tc_busy"],
            stock_cuda_busy=stock["cuda_busy"],
            stock_sfu_busy=stock["sfu_busy"],
            stock_compute_ms=stock["compute_ns"] / 1e6,
            stock_hbm_ms=stock["hbm_ns"] / 1e6,
            stock_launch_ms=stock["launch_overhead_ns"] / 1e6,
            stock_issue_wait_ms=stock["issue_wait_ns"] / 1e6,
            stock_overlap_ms=stock["overlap_ns"] / 1e6,
            stock_hbm_bytes=stock["hbm_bytes"],
            stock_hbm_weights_bytes=stock["hbm_weights_bytes"],
            stock_hbm_kv_read_bytes=stock["hbm_kv_read_bytes"],
            best_share_tc=best["share_tc"],
            best_share_cuda=best["share_cuda"],
            best_share_sfu=best["share_sfu"],
            best_peak_ratio_tc=best["peak_ratio_tc"],
            best_peak_ratio_cuda=best["peak_ratio_cuda"],
            best_peak_ratio_sfu=best["peak_ratio_sfu"],
            best_industry_tc_simd=best["industry_peak_tc_per_simd_flop"],
            best_industry_simd_sfu=best["industry_peak_simd_flop_per_sfu"],
            best_tc_busy=best["tc_busy"],
            best_cuda_busy=best["cuda_busy"],
            best_sfu_busy=best["sfu_busy"],
            common_share_tc=common[0]["share_tc"],
            common_share_cuda=common[0]["share_cuda"],
            common_share_sfu=common[0]["share_sfu"],
            common_peak_ratio_tc=common[0]["peak_ratio_tc"],
            common_peak_ratio_cuda=common[0]["peak_ratio_cuda"],
            common_peak_ratio_sfu=common[0]["peak_ratio_sfu"],
            common_industry_tc_simd=common[0]["industry_peak_tc_per_simd_flop"],
            common_industry_simd_sfu=common[0]["industry_peak_simd_flop_per_sfu"],
            tc_useful_work=stock["tc_useful_work"],
            tc_allocated_work=stock["tc_allocated_work"],
            cuda_allocated_work=stock["cuda_allocated_work"],
            sfu_allocated_work=stock["sfu_allocated_work"],
            tc_tile_efficiency=stock["tc_tile_efficiency"],
        ))
    common_row = dict(**meta, **common[0])
    # Also retain stock reference physical ratios for easy side-by-side comparison.
    stock_row = next(r for r in measured if shares_of(r) == stock_shares)
    common_row["stock_peak_ratio_tc"] = stock_row["peak_ratio_tc"]
    common_row["stock_peak_ratio_cuda"] = stock_row["peak_ratio_cuda"]
    common_row["stock_industry_tc_simd"] = stock_row["industry_peak_tc_per_simd_flop"]
    common_row["stock_industry_simd_sfu"] = stock_row["industry_peak_simd_flop_per_sfu"]
    return summary_rows, common_row, profile


def run_dequant_sensitivity(cfg):
    rows = []
    model_base, vocab = model_from_config("qwen3.8-27b")
    workloads = {
        "decode_4k_b1": ("decode", dict(context=4096, output_tokens=1),
                         AttentionShape(1, 1, 4097, past_tokens=4096, include_mlp=True,
                                        attention_impl="flash", q_block=16, kv_block=256, linear_block=16,
                                        delta_impl="chunkwise", delta_chunk=64)),
        "decode_4k_b32": ("decode", dict(context=4096, output_tokens=1),
                          AttentionShape(32, 1, 4097, past_tokens=4096, include_mlp=True,
                                         attention_impl="flash", q_block=16, kv_block=256, linear_block=64,
                                         delta_impl="chunkwise", delta_chunk=64)),
        "prefill_4k": ("prefill", {},
                       AttentionShape(1, 4096, 4096, past_tokens=0, include_mlp=True,
                                      attention_impl="flash", q_block=256, kv_block=256, linear_block=256,
                                      delta_impl="chunkwise", delta_chunk=64, flash_sram_q_block=128)),
    }
    h100_base = _resources(_load_profile(cfg, "h100", "w4a16"), None, cfg["max_issue_events"])
    compiled = {}
    for ops in cfg["dequant_sensitivity_ops"]:
        m = replace(model_base, dtype="w4a16", quant_group_size=128, dequant_ops_per_weight=ops, dequant_m_tile=64)
        for sname, (mode, opts, shape) in workloads.items():
            compiled[ops, sname] = compile_workload(m, h100_base, shape, mode=mode,
                                                    physical_traffic=True, vocab=vocab,
                                                    linear_merge="all", **opts)
    for device in cfg["dequant_sensitivity_devices"]:
        prof = _load_profile(cfg, device, "w4a16")
        hw = _resources(prof, None, cfg["max_issue_events"])
        for ops in cfg["dequant_sensitivity_ops"]:
            for sname in workloads:
                r = evaluate_physical(compiled[ops, sname], hw,
                                      bandwidth_bytes_per_ns=prof.bandwidth_bytes_per_ns,
                                      launch_ns=prof.launch_ns, sync_ns=prof.sync_ns,
                                      overlap=cfg["overlap"], analytical=False)
                # Raw dequant SIMD time vs HBM time
                t_ms = r["makespan"] / 1e6
                tok = 4096 if sname == "prefill_4k" else (32 if sname == "decode_4k_b32" else 1)
                rows.append(dict(
                    device=device,
                    device_name=prof.name,
                    dequant_ops_per_weight=ops,
                    scenario=sname,
                    makespan_ms=t_ms,
                    tokens_per_second=tok / (t_ms / 1000.0),
                    compute_ms=r["compute_ns"] / 1e6,
                    hbm_ms=r["hbm_ns"] / 1e6,
                    launch_ms=r["launch_overhead_ns"] / 1e6,
                    issue_wait_ms=r["issue_wait_ns"] / 1e6,
                    overlap_ms=r["overlap_ns"] / 1e6,
                    hbm_utilization=r["hbm_utilization"],
                    tc_busy=r["tc_busy"],
                    cuda_busy=r["cuda_busy"],
                    sfu_busy=r["sfu_busy"],
                    hbm_bytes=r["hbm_bytes"],
                    hbm_weights_bytes=r["hbm_weights_bytes"],
                ))
    return rows


def run_holdout_bridge(cfg):
    """Compare BF16, uniform FP8, and W4A16 (dequant=0/3/6/8) on H100 @ 65K B=1 vs SGLang 28.1 tok/s."""
    rows = []
    model_base, vocab = model_from_config("qwen3.8-27b")
    observed_fp8_tps = 28.1
    shape = AttentionShape(1, 1, 65001, past_tokens=65000, include_mlp=True,
                           attention_impl="flash", q_block=16, kv_block=4096, linear_block=16)
    configs = [
        ("bf16_stock", "bf16", 0, 128),
        ("fp8_uniform_ideal", "fp8", 0, 128),
        ("fp8_plus_scale_deq4", "fp8", 4, 128),
        ("fp8_plus_scale_deq8", "fp8", 8, 128),
        ("w4a16_native_deq0", "w4a16", 0, 128),
        ("w4a16_marlin_deq3", "w4a16", 3, 128),
        ("w4a16_std_deq6", "w4a16", 6, 128),
        ("w4a16_q4km_deq8", "w4a16", 8, 128),
    ]
    for label, dtype, deq_ops, gsize in configs:
        prof = _load_profile(cfg, "h100", dtype)
        hw = _resources(prof, None, cfg["max_issue_events"])
        m = replace(model_base, dtype=dtype, quant_group_size=gsize, dequant_ops_per_weight=deq_ops, dequant_m_tile=64)
        wl = compile_workload(m, hw, shape, mode="decode", context=65000, output_tokens=1,
                              physical_traffic=True, vocab=vocab, linear_merge="all")
        r = evaluate_physical(wl, hw, bandwidth_bytes_per_ns=prof.bandwidth_bytes_per_ns,
                              launch_ns=prof.launch_ns, sync_ns=0.0, overlap=1.0, analytical=False)
        tps = r["output_tokens_per_second"]
        rows.append(dict(
            variant=label,
            dtype=dtype,
            dequant_ops_per_weight=deq_ops,
            makespan_ms=r["makespan"] / 1e6,
            modeled_tps=tps,
            observed_sglang_fp8_tps=observed_fp8_tps,
            ratio_vs_observed=tps / observed_fp8_tps,
            compute_ms=r["compute_ns"] / 1e6,
            hbm_ms=r["hbm_ns"] / 1e6,
            launch_ms=r["launch_overhead_ns"] / 1e6,
            hbm_bytes=r["hbm_bytes"],
            hbm_weights_bytes=r["hbm_weights_bytes"],
            tc_busy=r["tc_busy"],
            cuda_busy=r["cuda_busy"],
            sfu_busy=r["sfu_busy"],
        ))
    return rows


def verify(directory: Path):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    summary_rows = list(csv.DictReader((directory / "summary.csv").open(encoding="utf-8")))
    common_rows = list(csv.DictReader((directory / "common.csv").open(encoding="utf-8")))
    deq_rows = list(csv.DictReader((directory / "dequant_sensitivity.csv").open(encoding="utf-8")))
    holdout_rows = list(csv.DictReader((directory / "holdout_bridge.csv").open(encoding="utf-8")))
    for r in summary_rows:
        stock_ms = float(r["stock_ms"])
        checksum = (float(r["stock_compute_ms"]) + float(r["stock_hbm_ms"])
                    + float(r["stock_launch_ms"]) + float(r["stock_issue_wait_ms"]) - float(r["stock_overlap_ms"]))
        if not isclose(stock_ms, checksum, rel_tol=1e-8, abs_tol=1e-9):
            raise ValueError(f"timing decomposition mismatch for {r['sweep_id']}/{r['scenario']}: {stock_ms} vs {checksum}")
        if float(r["common_over_best"]) < 1.0 - 1e-9:
            raise ValueError(f"common faster than best for {r['sweep_id']}/{r['scenario']}")
        if float(r["best_speedup_vs_stock"]) < 1.0 - 1e-9:
            raise ValueError(f"best slower than stock for {r['sweep_id']}/{r['scenario']}")
    for r in deq_rows:
        ms = float(r["makespan_ms"])
        checksum = (float(r["compute_ms"]) + float(r["hbm_ms"])
                    + float(r["launch_ms"]) + float(r["issue_wait_ms"]) - float(r["overlap_ms"]))
        if not isclose(ms, checksum, rel_tol=1e-8, abs_tol=1e-9):
            raise ValueError(f"dequant timing mismatch for {r['device']}/{r['scenario']}/ops={r['dequant_ops_per_weight']}")
    return {
        "verified": True,
        "sweeps": len(common_rows),
        "summary_rows": len(summary_rows),
        "dequant_rows": len(deq_rows),
        "holdout_rows": len(holdout_rows),
    }


def _run_sweep_job(args):
    cfg, sweep = args
    srows, crow, prof = run_sweep(cfg, sweep)
    prof_meta = {
        "device": prof.device,
        "name": prof.name,
        "dtype": prof.dtype,
        "bandwidth_bytes_per_ns": prof.bandwidth_bytes_per_ns,
        "peak_rates": {k.value: v for k, v in prof.peak_rates.items()},
        "reference_rates": {k.value: v for k, v in prof.reference_rates.items()},
    }
    return sweep["id"], srows, crow, prof_meta


def run_all(cfg, directory: Path, workers: int = 4):
    directory.mkdir(parents=True, exist_ok=True)
    all_summary = []
    all_common = []
    profiles_meta = {}
    sweeps = list(cfg["datacenter_64k_sweeps"]) + list(cfg["w4a16_sweeps"])
    if workers > 1 and len(sweeps) > 1:
        print(f"Running {len(sweeps)} extended Phase 5 sweeps with {workers} parallel workers...", flush=True)
        with ProcessPoolExecutor(max_workers=min(workers, len(sweeps))) as pool:
            results = list(pool.map(_run_sweep_job, [(cfg, s) for s in sweeps]))
    else:
        results = [_run_sweep_job((cfg, s)) for s in sweeps]
    for idx, (sid, srows, crow, prof_meta) in enumerate(results, 1):
        all_summary.extend(srows)
        all_common.append(crow)
        profiles_meta[sid] = prof_meta
        print(
            f"[{idx:2d}/{len(sweeps)}] {sid:36s} | common peak TC:CU:SFU = {crow['peak_ratio_tc']:7.1f}:{crow['peak_ratio_cuda']:5.2f}:1 | "
            f"industry TC:SIMD={crow['industry_peak_tc_per_simd_flop']:5.1f}:1 SIMD:SFU={crow['industry_peak_simd_flop_per_sfu']:5.1f}:1 | "
            f"shares={crow['share_tc']*100:4.1f}/{crow['share_cuda']*100:4.1f}/{crow['share_sfu']*100:4.1f}% | worst={crow['worst_relative']:.4f}",
            flush=True,
        )
    print("Running W4A16 dequantization kernel sensitivity sweep...", flush=True)
    deq_rows = run_dequant_sensitivity(cfg)
    print("Running H100 65K holdout precision/dequant bridge...", flush=True)
    holdout_rows = run_holdout_bridge(cfg)

    with TemporaryDirectory(dir=directory) as tmp:
        tmp = Path(tmp)
        write_csv(tmp / "summary.csv", all_summary)
        write_csv(tmp / "common.csv", all_common)
        write_csv(tmp / "dequant_sensitivity.csv", deq_rows)
        write_csv(tmp / "holdout_bridge.csv", holdout_rows)
        manifest = {
            "configuration": cfg,
            "profiles": profiles_meta,
            "counts": {
                "summary": len(all_summary),
                "common": len(all_common),
                "dequant_sensitivity": len(deq_rows),
                "holdout_bridge": len(holdout_rows),
            },
        }
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        audit = verify(tmp)
        print("Audit:", json.dumps(audit), flush=True)
        for p in tmp.iterdir():
            p.replace(directory / p.name)
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run or verify Phase 5 extended sweeps (64K, Chunkwise WY, W4A16).")
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=Path("results/phase5_ext"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        print(json.dumps(verify(args.output), indent=2))
        return
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    run_all(cfg, args.output, workers=args.workers)


if __name__ == "__main__":
    main()
