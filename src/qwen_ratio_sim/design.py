"""Cross-workload search for one physical budget split (qwen-ratio design)."""
import argparse
import csv
import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from .budget import anchor_shares, normalized_densities
from .cli import catalog, model_preset
from .design_workload import compile_workload
from .design_search import search_designs
from .experiments import throughput_ratio
from .model import AttentionShape, ModelConfig, ResourceKind, ResourceModel, TileConfig

DEFAULT = Path(__file__).with_name("configs") / "phase4.json"
TABLES = ("analytic", "measured", "summary", "pareto", "robust", "rounds")


def model_from_config(name):
    fields = dict(model_preset(name))
    vocab = fields.pop("vocab_size")
    fields["num_layers"] = fields.pop("layers")
    fields["num_q_heads"] = fields.pop("q_heads")
    fields["num_kv_heads"] = fields.pop("kv_heads")
    return ModelConfig(**fields), vocab


def build_cases(config):
    model, vocab = model_from_config(config["model"])
    hw = catalog("hardware")[config["hardware"]]
    prior = anchor_shares(config.get("anchor_shares", hw.get("anchor_shares")))
    if not config["dtypes"] or not config["include_mlp"] or any(type(v) != bool for v in config["include_mlp"]):
        raise ValueError("provide dtypes and boolean include_mlp modes")
    cases, templates = {}, {}
    for workload, definition in config["workloads"].items():
        for full in config["include_mlp"]:
            for dtype in config["dtypes"]:
                if dtype not in hw["tc"]:
                    raise ValueError(f"{config['hardware']} has no dense {dtype} throughput preset")
                name = workload + ("" if full else "_attention") + ("" if dtype == "bf16" else "_" + dtype)
                if name in cases:
                    raise ValueError(f"duplicate scenario {name}")
                kappa = normalized_densities(hw, dtype, prior)
                options = dict(definition)
                def setting(name, default):
                    return options.pop(name, config.get(name, default))
                impl = setting("attention_impl", "flash")
                past = setting("past_tokens", 0)
                if past and options["mode"] != "prefill":
                    raise ValueError("past_tokens applies to prefill; cached decode uses context")
                resources = ResourceModel(total_budget=config["budget"], kappa=kappa, slots=config["slots"],
                                          tiles=TileConfig(**config["tiles"]),
                                          max_waves_per_dispatch=config["max_waves_per_dispatch"],
                                          special_function_units=setting("special_function_units", {}),
                                          issue_interval=setting("issue_interval", 0.),
                                          resident_limit=setting("resident_limit", None))
                template_key = (workload, full)
                # Shape/tile/work are shared across dtypes; native precision selects TC throughput.
                if template_key not in templates:
                    length = options.pop("query_tokens", 1)
                    batch = options.pop("batch", 1)
                    partitions = options.pop("partitions", 1)
                    shape = AttentionShape(batch, length, past + length, past_tokens=past, attention_impl=impl, include_mlp=full,
                                           partitions=partitions, linear_block=config["linear_block"])
                    for budget in ("max_compiled_stages", "max_estimated_bytes"):
                        if budget in config:
                            options.setdefault(budget, config[budget])
                    compiled = compile_workload(model, resources, shape, vocab=vocab, **options)
                    templates[template_key] = compiled
                cases[name] = (resources, templates[template_key],
                               dict(workload=workload, mode=definition["mode"], dtype=dtype, include_mlp=full,
                                    anchor=config["hardware"], kappa_tc=kappa["tc"], kappa_cuda=kappa["cuda"],
                                    kappa_sfu=kappa["sfu"]))
    return cases


def run_search(config):
    cases = build_cases(config)

    @lru_cache(maxsize=None)
    def cached(work, analytical, shares, densities):
        resources, compiled = by_template[work]
        hw = replace(resources, budget_shares=dict(zip(ResourceKind, shares)), kappa=dict(zip(ResourceKind,densities)))
        return dict(compiled.evaluate(hw, analytical=analytical), **throughput_ratio(hw))

    by_template = {id(compiled): (hw, compiled) for hw, compiled, _ in cases.values()}
    def evaluate(name, shares, analytical):
        hw, compiled, labels = cases[name]
        row = dict(cached(id(compiled), analytical, tuple(shares), tuple(hw.kappa[k] for k in ResourceKind)),
                   **labels)
        row["ttft"] = row["prefill_ttft"]
        row["itl"] = row["decode_mean_itl"]
        if labels["mode"] == "decode" and row["itl"] is None:
            row["itl"] = row["decode_tpot"]
        row["throughput"] = row["output_tokens_per_tick"]
        return row

    controls = {key:config[key] for key in ("divisions","shortlist","refinements","reference","weights",
                                           "slo_factors","robust_names","slos","seed_shares") if key in config}
    results = search_designs(list(cases), lambda n,s:evaluate(n,s,True), lambda n,s:evaluate(n,s,False), **controls)
    for row in results["summary"]:
        name = row["scenario"]
        hw, _, labels = cases[name]
        row.update(labels)
        for objective in ("fastest","min_J","slo_best"):
            shares = [row.get(objective + "_share_" + k.value) for k in ResourceKind]
            if all(x is not None for x in shares):
                rates = throughput_ratio(replace(hw,budget_shares=dict(zip(ResourceKind,shares))))
                for k in ResourceKind:
                    row[f"{objective}_ratio_{k.value}"] = rates["ratio_" + k.value]
    # One physical budget split has different peak capabilities at different precisions.
    dtype_hw = {labels["dtype"]: hw for hw, _, labels in cases.values()}
    for row in results["robust"]:
        shares = {k:row["share_"+k.value] for k in ResourceKind}
        for dtype, hw in dtype_hw.items():
            rates = throughput_ratio(replace(hw,budget_shares=shares))
            for k in ResourceKind:
                row[f"{dtype}_ratio_{k.value}"] = rates["ratio_"+k.value]
    return results, {n:dict(labels, compiled_stages=g.compiled_stages, expanded_stages=g.expanded_stages, scale_control=g.scale_control,
                           latency_axis=("tpot" if labels["mode"]=="decode" and g.output_tokens==g.request_count else "itl"))
                     for n,(_,g,labels) in cases.items()}


def export(directory, config, results, scenarios):
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        staging = Path(tmp)
        for name in TABLES:
            rows = results[name]
            # An infeasible SLO still retains the unconstrained measured frontier.
            columns = list(dict.fromkeys(k for row in rows for k in row))
            with (staging/(name+".csv")).open("w", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, columns)
                writer.writeheader()
                writer.writerows(rows)
        manifest = {"config":config,"scenarios":scenarios,"table_rows":{k:len(results[k]) for k in TABLES},
                    "tables":list(TABLES),"time_unit":"normalized_tick",
                    "hardware_catalog":catalog("hardware"),"model_preset":model_preset(config["model"])}
        (staging/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n",encoding="utf8")
        for name in TABLES:
            (staging/(name+".csv")).replace(directory/(name+".csv"))
        (staging/"manifest.json").replace(directory/"manifest.json")


def main(argv):
    parser = argparse.ArgumentParser(prog="qwen-ratio design",description=__doc__)
    parser.add_argument("--config",type=Path,default=DEFAULT,help="JSON design experiment")
    parser.add_argument("--output-dir",type=Path,default=Path("results/qwen3.8-27b/phase4"))
    parser.add_argument("--anchor-shares", type=float, nargs=3, metavar=("TC", "CUDA", "SFU"),
                        help="override the reference budget assumption for throughput-density calibration")
    parser.add_argument("--divisions",type=int,help="coarse simplex subdivisions")
    parser.add_argument("--shortlist",type=int,help="number of spread picks per scenario along the analytical Pareto frontier")
    parser.add_argument("--refinements",type=int,help="local refinement levels")
    parser.add_argument("--weights",type=float,nargs=3,metavar=("TTFT","ITL","THROUGHPUT"))
    parser.add_argument("--slo-factors",type=float,nargs=2,metavar=("TTFT","ITL"))
    parser.add_argument("--max-compiled-stages",type=int,help="per-workload graph budget before automatic coarsening")
    parser.add_argument("--max-estimated-bytes",type=int,help="per-workload conservative graph-memory estimate limit")
    parser.add_argument("--check", action="store_true", help="audit the saved experiment without rerunning DES")
    args = parser.parse_args(argv)
    try:
        from .design_verify import verify
        if args.check:
            print(json.dumps(verify(args.output_dir), indent=2))
            return
        config = json.loads(args.config.read_text(encoding="utf8"))
        for key in ("divisions","shortlist","refinements","weights","slo_factors","max_compiled_stages","max_estimated_bytes","anchor_shares"):
            if getattr(args,key) is not None:
                config[key] = getattr(args,key)
        results, scenarios = run_search(config)
        export(args.output_dir,config,results,scenarios)
        print(json.dumps({"output":str(args.output_dir),"verified":verify(args.output_dir),
                          "rows":{k:len(results[k]) for k in TABLES}},indent=2))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
