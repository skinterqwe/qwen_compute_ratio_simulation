"""Hardware-calibrated, single-device Qwen text inference design experiment."""
import argparse
import csv
import json
from dataclasses import replace
from math import inf
from pathlib import Path
from tempfile import TemporaryDirectory

from .budget import anchor_shares as validate_anchor_shares
from .calibration import load_calibration
from .design import model_from_config
from .design_search import search_designs
from .design_workload import compile_workload
from .experiments import throughput_ratio
from .model import AttentionShape, ResourceKind
from .physical_timing import evaluate_physical

DEFAULT = Path(__file__).with_name("configs") / "phase5.json"
POOLS = tuple(ResourceKind)


def profile_row(profile, hw):
    # Both rate families reproduce their respective reference values at the anchor.
    peaks = {k: hw.budget_shares[k] * profile.peak_rates[k] / profile.anchor_shares[k] for k in POOLS}
    rates = throughput_ratio(hw)
    rates.update({"peak_ratio_" + k.value: peaks[k] / peaks[ResourceKind.SFU] for k in POOLS})
    return rates


def run_device(cfg, profile):
    base = profile.resources()
    model, vocab = model_from_config(cfg["model"])
    model_updates = {"dtype": profile.dtype}
    for key in ("quant_group_size", "quant_meta_bytes_per_group", "dequant_ops_per_weight",
                "dequant_m_tile", "quantize_lm_head"):
        if key in cfg:
            model_updates[key] = cfg[key]
    model = replace(model, **model_updates)
    cases = {}
    for name, definition in cfg["workloads"].items():
        options = dict(definition)
        def setting(key, default):
            return options.pop(key, cfg.get(key, default))
        query = options.pop("query_tokens", 1)
        batch = options.pop("batch", 1)
        partitions = options.pop("partitions", 1)
        impl = setting("attention_impl", "flash")
        past = setting("past_tokens", 0)
        q_block = setting("query_block", cfg["query_block"])
        kv_block = setting("kv_block", cfg["kv_block"])
        linear_block = setting("linear_block", cfg["linear_block"])
        delta_impl = setting("delta_impl", "recurrent")
        delta_chunk = setting("delta_chunk", 64)
        flash_sram_q_block = setting("flash_sram_q_block", None)
        if past and options["mode"] != "prefill":
            raise ValueError("past_tokens applies to prefill; cached decode uses context")
        for key in ("linear_merge", "context_bucket_size"):
            if key in cfg:
                options.setdefault(key, cfg[key])
        shape = AttentionShape(batch, query, past + query, past_tokens=past, include_mlp=True,
                               attention_impl=impl, partitions=partitions,
                               q_block=q_block, kv_block=kv_block,
                               linear_block=linear_block,
                               delta_impl=delta_impl, delta_chunk=delta_chunk,
                               flash_sram_q_block=flash_sram_q_block)
        cases[name] = compile_workload(model, base, shape, physical_traffic=True, vocab=vocab, **options)

    timing = dict(bandwidth_bytes_per_ns=profile.bandwidth_bytes_per_ns, launch_ns=profile.launch_ns,
                  sync_ns=profile.sync_ns, overlap=cfg["overlap"])
    def hardware(shares):
        return replace(base, budget_shares=dict(zip(POOLS,shares)))

    def measure(name, shares, analytic):
        hw = hardware(shares)
        r = evaluate_physical(cases[name], hw, analytical=analytic, **timing)
        r.update(profile_row(profile,hw))
        r["ttft"] = r["prefill_ttft"]
        r["itl"] = r["decode_mean_itl"] if r["decode_mean_itl"] is not None else r["decode_tpot"]
        r["throughput"] = r["output_tokens_per_tick"]
        return r

    anchor = tuple(profile.anchor_shares[k] for k in POOLS)
    reference = validate_anchor_shares(cfg.get("reference", anchor))
    result = search_designs(list(cases), lambda n,s: measure(n,s,True), lambda n,s: measure(n,s,False),
                            divisions=cfg["divisions"], shortlist=2, refinements=cfg["refinements"],
                            seed_shares=[*cfg["seed_shares"], anchor], reference=tuple(reference[k] for k in POOLS),
                            robust_names=cfg["robust_names"],
                            slo_factors=(None,None))
    measured = result["measured"]
    common = result["robust"]
    def shares(row):
        return tuple(row["share_"+k.value] for k in POOLS)
    for row in common:
        row.update(profile_row(profile,hardware(shares(row))))
    summary = []
    control = []
    detail = {}
    for name, workload in cases.items():
        rows = [r for r in measured if r["scenario"] == name]
        best = min(rows,key=lambda r:r["makespan"])
        incumbent = next(r for r in rows if shares(r) == shares(common[0]))
        reference = next(r for r in rows if r["reference"])
        device_reference = next(r for r in rows if shares(r) == tuple(round(v,13) for v in anchor))
        # All rates within 1% of the winner are retained in the measurement table.
        near = [r for r in rows if r["makespan"] <= best["makespan"] * 1.01]
        for r in rows:
            r["within_one_percent"] = r["makespan"] <= best["makespan"] * 1.01
        summary.append(dict(best, within_one_percent_count=len(near), common_ms=incumbent["makespan"]/1e6,
                            common_over_best=incumbent["makespan"]/best["makespan"],
                            device_reference_ms=device_reference["makespan"]/1e6,
                            reference_ms=reference["makespan"]/1e6, best_ms=best["makespan"]/1e6))
        hw = hardware(shares(common[0]))
        for label, overrides, resource in (
            ("physical", {}, hw),
            ("infinite_hbm", {"bandwidth_bytes_per_ns": inf}, hw),
            ("half_hbm", {"bandwidth_bytes_per_ns": profile.bandwidth_bytes_per_ns/2}, hw),
            ("double_hbm", {"bandwidth_bytes_per_ns": profile.bandwidth_bytes_per_ns*2}, hw),
            ("no_overlap", {"overlap": 0.}, hw),
            ("no_launch", {"launch_ns": 0.}, hw),
            ("fence_200ns", {"sync_ns": 200.}, hw),
            ("no_shared_issue", {}, replace(hw, issue_interval=0.)),
            ("no_resident_cap", {}, replace(hw, resident_limit=None)),
        ):
            opts = dict(timing, **overrides)
            info = {} if label == "physical" and name in ("decode_short","service_prefill") else None
            r = evaluate_physical(workload, resource, details=info, **opts)
            control.append(dict(r, scenario=name, variant=label, relative=r["makespan"]/incumbent["makespan"]))
            if info is not None:
                detail[name] = info
        ideal = workload.evaluate(replace(hw,issue_interval=0.,resident_limit=None))
        control.append(dict(ideal,scenario=name, variant="compute_only_dag",time_unit="ns",
                            relative=ideal["makespan"]/incumbent["makespan"]))
    return dict(analytic=result["analytic"],measured=measured, summary=summary, common=common,
                pareto=result["pareto"], controls=control, rounds=result["rounds"]), detail


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,keys)
        writer.writeheader()
        writer.writerows(rows)


def experiment(cfg, overrides, directory):
    tables = {}
    manifest = {"configuration":cfg, "overrides":overrides, "devices":{}}
    if not cfg["devices"] or len(cfg["devices"]) != len(set(cfg["devices"])):
        raise ValueError("devices must be nonempty and unique")
    if set(overrides) - set(cfg["devices"]):
        raise ValueError("override keys must match a selected device")
    directory.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        temp = Path(temp)
        details = {}
        for device in cfg["devices"]:
            profile = load_calibration(device,cfg["dtype"],overrides=overrides.get(device),
                                       anchor_shares=cfg.get("anchor_shares"))
            groups, detail = run_device(cfg,profile)
            manifest["devices"][device] = profile.to_dict()
            details[device] = detail
            for key, rows in groups.items():
                tables.setdefault(key,[]).extend(dict(device=device,dtype=cfg["dtype"],**r) for r in rows)
            top = groups["common"][0]
            print(f"{device}: common TC / CUDA / SFU = {top['peak_ratio_tc']:.3f} / {top['peak_ratio_cuda']:.3f} / 1",flush=True)
        manifest["counts"] = {k:len(rows) for k,rows in tables.items()}
        for k,rows in tables.items():
            write_csv(temp/(k+".csv"), rows)
        (temp/"kernel_timing.json").write_text(json.dumps(details,allow_nan=False)+"\n", encoding="utf-8")
        (temp/"manifest.json").write_text(json.dumps(manifest,allow_nan=False,indent=2)+"\n",encoding="utf-8")
        from .physical_verify import verify
        print(json.dumps(verify(temp),indent=2))
        for path in sorted(temp.iterdir(),key=lambda p:p.name=="manifest.json"):
            path.replace(directory/path.name)


def main(argv):
    parser = argparse.ArgumentParser(prog="qwen-ratio physical",description=__doc__)
    parser.add_argument("--config",type=Path,default=DEFAULT)
    parser.add_argument("--device", choices=("a100","h100"),help="run one selected GPU profile")
    parser.add_argument("--anchor-shares", type=float, nargs=3, metavar=("TC","CUDA","SFU"),
                        help="assumed cost fractions of the physical peak anchor; default historical equal thirds")
    parser.add_argument("--dtype",choices=("bf16","fp16","fp8"))
    parser.add_argument("--overrides",type=Path,help="JSON mapping device names to calibrated field overrides")
    parser.add_argument("--output-dir",type=Path,default=Path("results/qwen3.8-27b/phase5"))
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.check:
            from .physical_verify import verify
            print(json.dumps(verify(args.output_dir),indent=2))
            return
        cfg = json.loads(args.config.read_text())
        if args.device:
            cfg["devices"] = [args.device]
        if args.anchor_shares is not None:
            cfg["anchor_shares"] = args.anchor_shares
        if args.dtype:
            cfg["dtype"] = args.dtype
        overrides = json.loads(args.overrides.read_text()) if args.overrides else {}
        experiment(cfg,overrides,args.output_dir)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
