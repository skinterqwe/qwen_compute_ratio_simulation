from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
from heapq import nsmallest
from math import isfinite
from dataclasses import asdict, fields, replace
from pathlib import Path

from .budget import anchor_shares, normalized_densities
from .experiments import experiment, mixed_baselines, mixed_graph, pareto, ratio_grid, refined_grid, tc_edge_grid
from .experiments import budget_for_rates, near_best_makespan, operator_barrier_graph, peak_grid, throughput_ratio
from .model import AttentionShape, ModelConfig, ResourceKind, ResourceModel, SPECIAL_FUNCTIONS, TileConfig
from .serving import build_token_graph, serve
from .request_metrics import mixed_request_metrics
from .scheduler import analytical_lower_bound, simulate
from .queue_policy import POLICIES, ROTATING_POLICIES
from .operators import OPERATOR_SCOPES, build_attention_graph, gemm_work_report, summarize_graph
from .diagnostics import phase1_columns, phase1_diagnostics
from .phase2_metrics import phase2_columns, phase2_diagnostics


def catalog(name):
    path = Path(__file__).with_name("configs") / (name + ".json")
    return json.loads(path.read_text(encoding="utf8"))


def model_preset(name):
    models = catalog("models")
    if name in models:
        return models[name]
    path = Path(name)
    if not path.is_file():
        raise ValueError(f"unknown model {name!r}; use a preset name or a model JSON file")
    preset = json.loads(path.read_text(encoding="utf8"))
    required = {"hidden_size", "q_heads", "kv_heads", "head_dim", "intermediate_size", "layers",
                "vocab_size", "dtype", "qkv_bias", "qk_norm"}
    optional = {"rotary_dim", "causal", "full_attention_interval", "linear_num_key_heads",
                "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim"}
    if not isinstance(preset, dict):
        raise ValueError("model JSON must be one model preset object")
    missing = required - preset.keys()
    unknown = preset.keys() - required - optional
    if missing or unknown:
        raise ValueError(f"model JSON keys: missing {sorted(missing)}, unknown {sorted(unknown)}")
    for key, value in preset.items():
        if key in ("qkv_bias", "qk_norm", "causal"):
            if type(value) is not bool:
                raise ValueError(f"{key} must be boolean")
        elif key == "dtype":
            if value not in ("fp16", "bf16", "fp8"):
                raise ValueError("dtype must be fp16, bf16 or fp8")
        elif key == "rotary_dim" and value is None:
            continue
        elif type(value) is not int or value < (0 if key.startswith(("full_attention_", "linear_")) else 1):
            raise ValueError(f"invalid integer dimension {key}")
    preset.setdefault("causal", True)
    return preset


class ExperimentParser(argparse.ArgumentParser):
    def convert_arg_line_to_args(self, arg_line):
        return shlex.split(arg_line, comments=True)


def _function_assignment(value):
    op, separator, unit = value.partition("=")
    if op == "reciprocal":
        op = "rcp"
    if not separator or op not in SPECIAL_FUNCTIONS or unit not in ("cuda", "sfu"):
        raise argparse.ArgumentTypeError(f"expected OP=cuda or OP=sfu; OP is one of {', '.join(SPECIAL_FUNCTIONS)}")
    return op, unit


def _token_request(value):
    try:
        phase, length, past = value.split(":")
        length, past = int(length), int(past)
    except ValueError:
        raise argparse.ArgumentTypeError("expected prefill:QUERY:PAST or decode:1:PAST")
    if phase not in ("prefill", "decode") or length < 1 or past < 0 or (phase == "decode" and length != 1):
        raise argparse.ArgumentTypeError("invalid phase, query length or history in token request")
    return phase, length, past


def _parser():
    parser = ExperimentParser(description="Qwen compute-only DES. Times are normalized ticks. "
                              "Load options from @path/to/experiment.args. Use qwen-ratio design --help for budget search or physical --help for calibrated GPU timing.", fromfile_prefix_chars="@")
    parser.add_argument("--model", default="qwen3.8-27b", help="preset name or a standalone model JSON file")
    parser.add_argument("--hardware", choices=(*catalog("hardware"), "custom"), default="h100")
    parser.add_argument("--anchor-shares", type=float, nargs=3, metavar=("TC", "CUDA", "SFU"),
                        help="assumed budget shares at the reference device's published peak rates")
    parser.add_argument("--total-budget", type=float, default=1., help="total hardware budget in normalized units")
    parser.add_argument("--special-unit", type=_function_assignment, action="append", default=[],
                        metavar="OP=POOL", help="override one special-function pool (repeatable)")
    parser.add_argument("--cuda-vector", type=int, default=TileConfig.cuda_vector)
    parser.add_argument("--sfu-vector", type=int, default=TileConfig.sfu_vector)
    parser.add_argument("--issue-interval", type=float, default=0., help="shared dispatch grant interval in ticks")
    parser.add_argument("--max-issue-events", type=int, default=ResourceModel.max_issue_events,
                        help="explicit shared-issue trace budget per graph; zero disables the budget")
    parser.add_argument("--resident-limit", type=int, help="maximum concurrent dispatch grants across all pools")
    parser.add_argument("--max-waves-per-dispatch", type=int, default=8)
    parser.add_argument("--linear-block", "--token-block", type=int, help="token rows per linear chunk (default TC M)")
    parser.add_argument("--tc-edge", action="store_true", help="add TC shares 85..99%% at 1%% spacing")
    parser.add_argument("--refine", type=int, help="subdivide grid spacing by this factor near the winner")
    parser.add_argument("--pareto", type=Path, help="export feasible makespan/TTFT/ITL Pareto points")
    parser.add_argument("--weights", type=float, nargs=3, metavar=("TTFT","ITL","RATE"),
                        help="normalized mixed-objective weights; reference uses the specified shares")
    parser.add_argument("--scope", choices=("qkv", "attention", "block", "tokens", "mixed", "serving", *OPERATOR_SCOPES), default="block")
    parser.add_argument("--batch", "--prefill-requests", type=int, default=1)
    parser.add_argument("--token-request", action="append", type=_token_request, metavar="PHASE:QUERY:PAST",
                        help="one request in a ready layer batch, e.g. prefill:16:0 or decode:1:128 (repeatable)")
    parser.add_argument("--query-tokens", type=int)
    parser.add_argument("--past-tokens", type=int, default=0)
    parser.add_argument("--kv-tokens", type=int, help="defaults to past + query")
    parser.add_argument("--attention-impl", choices=("unfused", "online", "flash"))
    parser.add_argument("--flash-attention", action="store_true", help="alias for flash implementation")
    parser.add_argument("--causal", dest="causal", action="store_true", default=None)
    parser.add_argument("--non-causal", dest="causal", action="store_false", help="disable mask in full attention")
    parser.add_argument("--fused-qkv", action="store_true")
    parser.add_argument("--qkv-layout", choices=("native", "separate", "fused"), default="native")
    parser.add_argument("--materialize-qkv-split", action="store_true",
                        help="model an explicit CUDA repack when splitting packed QKV")
    parser.add_argument("--diagnostics", type=Path, help="save layer or isolated-operator diagnostics at the fastest sampled point")
    parser.add_argument("--include-mlp", action="store_true")
    parser.add_argument("--rope-realtime", action="store_true")
    parser.add_argument("--no-reuse-rope-angles", dest="reuse_rope_angles", action="store_false",
                        help="compute independent angles per Q/K head in realtime RoPE")
    parser.add_argument("--qk-norm", action="store_true", default=None)
    parser.add_argument("--no-qk-norm", dest="qk_norm", action="store_false")
    parser.add_argument("--qkv-bias", dest="qkv_bias", action="store_true", default=None)
    parser.add_argument("--no-qkv-bias", dest="qkv_bias", action="store_false")
    parser.add_argument("--rotary-dim", type=int)
    parser.add_argument("--hidden-size", type=int)
    parser.add_argument("--q-heads", type=int)
    parser.add_argument("--kv-heads", type=int)
    parser.add_argument("--head-dim", type=int)
    parser.add_argument("--intermediate-size", type=int)
    parser.add_argument("--dtype", choices=("bf16","fp16","fp8"), default=None,
                        help="select the hardware preset throughput for this dtype")
    for kind, share, slots in zip(ResourceKind, (.7, .2, .1), (8, 8, 4)):
        parser.add_argument("--" + kind.value + "-share", type=float, default=share)
        parser.add_argument("--" + kind.value + "-kappa", type=float, default=None)
        parser.add_argument("--" + kind.value + "-slots", type=int, default=slots)
    for dim in "mnk":
        parser.add_argument("--tc-" + dim, type=int, default=16)
    parser.add_argument("--q-block", type=int, default=TileConfig.attention_q)
    parser.add_argument("--kv-block", type=int, default=64)
    parser.add_argument("--partitions", type=int, default=1)
    parser.add_argument("--layer-index", type=int, default=0, help="zero-based layer for single-layer, token or isolated operator experiments")
    parser.add_argument("--layers", type=int, help="number of layers for mixed or serving (defaults to model preset)")
    parser.add_argument("--decode-context", type=int, default=128)
    parser.add_argument("--decode-steps", type=int, default=3)
    parser.add_argument("--decode-batch", "--decode-requests", type=int, default=1)
    parser.add_argument("--vocab-size", type=int)
    parser.add_argument("--linear-merge", choices=("all", "phase", "request"), default="all",
                        help="cross-request linear GEMM row grouping in tokens/serving")
    parser.add_argument("--context-bucket-size", type=int, default=0,
                        help="KV length bin width for full attention in tokens/serving; zero disables grouping")
    parser.add_argument("--prompts", type=int, nargs="+", help="cycling prompt lengths for serving")
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--arrival", choices=("open", "closed"), default="closed")
    rates = parser.add_mutually_exclusive_group()
    rates.add_argument("--arrival-rate", type=float, help="Poisson requests per normalized tick (default 1e-9)")
    rates.add_argument("--arrival-qps", type=float, help="Poisson requests per second at --ticks-per-second")
    parser.add_argument("--ticks-per-second", type=float, help="user-supplied conversion from normalized ticks")
    parser.add_argument("--batching", choices=("static", "continuous"), help="serving admission policy")
    parser.add_argument("--timeslice-ticks", type=float, help="queue timeslice duration for rotating policies")
    parser.add_argument("--request-report", type=Path, help="save winning mixed/serving request and slot timelines")
    parser.add_argument("--phase3-metrics", action="store_true", help="include request, work and interference metrics")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--priority", choices=POLICIES, default=None)
    parser.add_argument("--sample-ratio", type=float, nargs=3, action="append", metavar=("TC", "CUDA", "SFU"),
                        help="measure a specified peak-rate ratio at the same hardware budget (repeatable)")
    parser.add_argument("--peak-grid", type=int, metavar="LEVELS",
                        help="scan log2 peak-throughput ratios plus this many local refinement levels")
    parser.add_argument("--near-best-pct", type=float, default=1.0,
                        help="mark feasible samples within this percentage of the fastest measured makespan")
    parser.add_argument("--grid", type=int, help="evaluate all feasible shares at spacing 1/N")
    parser.add_argument("--candidates", type=int, help="run DES for N smallest work/span bounds on the grid")
    parser.add_argument("--max-ttft", type=float, help="mixed TTFT limit in ticks")
    parser.add_argument("--max-itl", type=float, help="mixed mean ITL limit in ticks (at least two steps)")
    parser.add_argument("--csv", type=Path, help="all grid points and occupancy metrics")
    parser.add_argument("--trace", type=Path, help="winning point's DES timeline in CSV")
    return parser


def write_csv(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    if args.priority is None:
        args.priority = "decode" if args.scope == "mixed" else "fifo"
    enhanced = args.phase3_metrics or args.request_report is not None
    if enhanced and args.scope not in ("mixed", "serving"):
        raise ValueError("request-level metrics require --scope mixed or serving")
    if args.priority not in ("fifo","prefill","decode") and args.scope not in ("mixed","serving"):
        raise ValueError("phase-aware resource scheduling requires mixed or serving scope")
    if args.timeslice_ticks is not None and (args.priority not in ROTATING_POLICIES
                                           or not isfinite(args.timeslice_ticks) or args.timeslice_ticks <= 0):
        raise ValueError("--timeslice-ticks requires a rotating phase policy and a finite positive duration")
    if args.batching is not None and args.scope != "serving":
        raise ValueError("--batching applies to serving scope")
    if args.batching is None and args.scope == "serving":
        args.batching = "continuous"
    if args.ticks_per_second is not None and (not isfinite(args.ticks_per_second) or args.ticks_per_second <= 0):
        raise ValueError("--ticks-per-second must be positive and finite")
    if args.arrival_qps is not None:
        if args.scope != "serving" or args.arrival != "open" or args.ticks_per_second is None:
            raise ValueError("--arrival-qps requires open serving arrivals and --ticks-per-second")
        args.arrival_rate = args.arrival_qps / args.ticks_per_second
    if args.arrival_rate is None:
        args.arrival_rate = 1e-9
    if args.diagnostics and args.scope in ("mixed", "serving"):
        raise ValueError("--diagnostics applies to isolated operators and single-layer graphs")
    preset = model_preset(args.model)
    layers = args.layers if args.layers is not None else preset["layers"]
    if not 1 <= layers <= preset["layers"]:
        raise ValueError("--layers must be within the selected model stack")
    for key, value in preset.items():
        if key != "layers" and getattr(args, key, None) is None:
            setattr(args, key, value)
    if args.hardware == "custom":
        if args.anchor_shares is not None:
            raise ValueError("--anchor-shares derives densities from a hardware preset; custom supplies its own kappas")
        if any(getattr(args, k.value + "_kappa") is None for k in ResourceKind):
            raise ValueError("custom anchor requires --tc-kappa, --cuda-kappa and --sfu-kappa")
    else:
        hw = catalog("hardware")[args.hardware]
        args.anchor_shares = anchor_shares(args.anchor_shares if args.anchor_shares is not None else hw.get("anchor_shares"))
        densities = normalized_densities(hw, args.dtype, args.anchor_shares)
        if args.tc_kappa is None and args.dtype not in hw["tc"]:
            raise ValueError("selected hardware lacks this dtype; choose another hardware preset or supply --tc-kappa")
        if args.tc_kappa is None:
            args.tc_kappa = densities["tc"]
        if args.cuda_kappa is None:
            args.cuda_kappa = densities["cuda"]
        if args.sfu_kappa is None:
            args.sfu_kappa = densities["sfu"]
    if args.context_bucket_size < 0:
        raise ValueError("--context-bucket-size must be nonnegative")
    if args.scope not in ("tokens", "serving") and (args.linear_merge != "all" or args.context_bucket_size):
        raise ValueError("--linear-merge and --context-bucket-size apply to tokens or serving")
    if args.token_request and (args.scope != "tokens" or args.batch != 1 or args.query_tokens is not None
                               or args.kv_tokens is not None or args.past_tokens):
        raise ValueError("--token-request specifies its own query lengths, histories and batch size in token scope")
    if args.scope == "tokens" and args.priority != "fifo":
        raise ValueError("token scope models one ready layer batch using FIFO")

    if args.query_tokens is None:
        args.query_tokens = 256 if args.scope == "mixed" else 64
    def values(suffix):
        return {k: getattr(args, k.value + "_" + suffix) for k in ResourceKind}
    resources = ResourceModel(total_budget=args.total_budget, budget_shares=values("share"), kappa=values("kappa"), slots=values("slots"),
                              max_waves_per_dispatch=args.max_waves_per_dispatch,
                              special_function_units=dict(args.special_unit), issue_interval=args.issue_interval,
                              resident_limit=args.resident_limit, max_issue_events=args.max_issue_events,
                              tiles=TileConfig(args.tc_m, args.tc_n, args.tc_k, args.q_block, args.kv_block,
                                               args.cuda_vector, args.sfu_vector))
    dimensions = {f.name: getattr(args, f.name) for f in fields(ModelConfig) if hasattr(args, f.name)}
    model = ModelConfig(num_layers=preset["layers"], num_q_heads=args.q_heads, num_kv_heads=args.kv_heads,
                        **dimensions)
    if args.layer_index < 0 or args.layer_index >= preset["layers"]:
        raise ValueError("--layer-index must be within the model stack")
    if args.scope in ("mixed", "serving") and args.layer_index:
        raise ValueError("--layer-index selects a single-layer experiment")
    keys = args.query_tokens + args.past_tokens if args.kv_tokens is None else args.kv_tokens
    shape = AttentionShape(args.batch, args.query_tokens, keys, args.past_tokens, flash_attention=args.flash_attention,
                           fused_qkv=args.fused_qkv, rope_realtime=args.rope_realtime, include_mlp=args.include_mlp,
                           partitions=args.partitions, linear_block=args.linear_block, attention_impl=args.attention_impl,
                           reuse_rope_angles=args.reuse_rope_angles, qkv_layout=args.qkv_layout,
                           materialize_qkv_split=args.materialize_qkv_split)
    schedule = {}
    if args.scope == "serving":
        if args.past_tokens or args.batch != 1:
            raise ValueError("serving models individual uncached prompts; set request count and concurrency")
        graph = None
    elif args.scope == "tokens":
        if args.layers not in (1, None):
            raise ValueError("token scope measures one layer; use --layer-index to select it")
        if args.partitions > 1 and model.layer_type(args.layer_index) == "linear":
            raise ValueError("Split-K requires a full-attention layer in token scope")
        specs = args.token_request or [
            ("decode" if shape.query_tokens == 1 and shape.past_tokens else "prefill",
             shape.query_tokens, shape.past_tokens)] * shape.batch
        chunks = [(q, past) for _, q, past in specs]
        graph, metadata = build_token_graph(model, resources, shape, chunks, [r[0] for r in specs],
                                            args.layer_index, args.linear_merge, args.context_bucket_size)
        barrier_control = operator_barrier_graph(graph)
    elif args.scope == "mixed":
        phase_tokens = {} if args.priority not in ("fifo", "prefill", "decode") else None
        if phase_tokens is not None:
            schedule = dict(phase_tokens=phase_tokens, timeslice_ticks=args.timeslice_ticks,
                            phase_population=(args.batch * args.query_tokens, args.decode_batch))
        graph = mixed_graph(model, resources, shape, args.decode_context, args.decode_steps,
                            layers, args.decode_batch, args.vocab_size, phase_tokens=phase_tokens)
    else:
        if args.layers not in (None, 1):
            raise ValueError("--layers applies to mixed or serving workloads")
        graph = build_attention_graph(model, shape, resources, args.scope, layer_index=args.layer_index)
    if args.peak_grid is not None and (args.peak_grid < 0 or args.grid is not None or args.refine is not None):
        raise ValueError("--peak-grid requires nonnegative levels and uses its own log grid and refinement")
    search_stages = graph
    if graph is None and (args.grid is not None or args.peak_grid is not None or args.tc_edge):
        # In serving, batch membership changes over time. A one-token block of
        # each participating layer type identifies the pools used by the kernels.
        probe = replace(shape, batch=1, past_tokens=0, query_tokens=1, kv_tokens=1, include_mlp=True)
        representatives = {model.layer_type(i): i for i in range(layers)}
        search_stages = tuple(stage for i in representatives.values()
                              for stage in build_attention_graph(model, probe, resources, layer_index=i))
    points = [] if args.sample_ratio else [resources]
    if args.grid is not None:
        points = ratio_grid(search_stages, resources, args.grid)
    if args.peak_grid is not None:
        points = peak_grid(search_stages, resources)
    if args.max_ttft is not None or args.max_itl is not None:
        if args.scope not in ("serving", "mixed") or (args.max_itl is not None and args.decode_steps < 2):
            raise ValueError("latency constraints require mixed or serving scope; ITL requires at least two decode steps")
    if args.candidates is not None:
        if args.candidates <= 0 or args.grid is None:
            raise ValueError("--candidates needs a grid and a positive count")
        if graph is not None and args.max_ttft is None and args.max_itl is None and not (args.weights or args.pareto):
            points = nsmallest(args.candidates, points, key=lambda hw: analytical_lower_bound(graph, hw)[2])
    if args.refine is not None and (args.grid is None or args.refine < 2):
        raise ValueError("--refine requires --grid and a factor of at least two")
    if args.pareto or args.weights:
        if args.scope not in ("serving", "mixed") or args.decode_steps < 2:
            raise ValueError("multi-objective output requires mixed or serving scope and at least two decode steps")
    def measure(point, details=None):
        if args.scope == "tokens":
            return simulate(graph, point), {}
        if args.scope == "serving":
            return serve(model, point, shape, layers, args.vocab_size, args.prompts or [args.query_tokens],
                         args.decode_steps, args.requests, args.concurrency, args.chunk_size,
                         args.arrival, args.arrival_rate, args.seed, linear_merge=args.linear_merge,
                         context_bucket_size=args.context_bucket_size, batching=args.batching, priority=args.priority,
                         timeslice_ticks=args.timeslice_ticks, baselines=enhanced, details=details)
        return experiment(graph, point, args.priority, **schedule)

    ref = None
    if args.weights:
        if any(w < 0 or not isfinite(w) for w in args.weights) or not sum(args.weights):
            raise ValueError("objective weights must be nonnegative and have positive sum")
        _, ref = measure(resources)
    rows, seen = [], set()
    best = timeline = objective_best = best_profile = winning_resources = None

    def evaluate(point):
        nonlocal best, timeline, objective_best, best_profile, winning_resources
        key = tuple(round(point.budget_shares[k], 14) for k in ResourceKind)
        if key in seen:
            return
        seen.add(key)
        result, row = measure(point)
        profile = None
        if args.scope == "tokens":
            profile = phase2_diagnostics(graph, metadata, point, result)
            row.update(phase2_columns(profile))
            barrier_time = simulate(barrier_control, point).makespan
            row["operator_barrier_ticks"] = barrier_time
            row["operator_pipeline_speedup"] = barrier_time / result.makespan
        elif args.diagnostics or args.scope in OPERATOR_SCOPES:
            profile = phase1_diagnostics(graph, point, result)
            row.update(phase1_columns(profile))
        row.update(throughput_ratio(point))
        row["policy"] = args.priority
        row.update({f"share_{k.value}": point.budget_shares[k] for k in ResourceKind})
        if args.scope == "mixed":
            mixed_baselines(graph, point, row, args.priority, **schedule)
            if enhanced:
                row.update(mixed_request_metrics(result, graph, shape, args.decode_batch, args.decode_context))
            row["output_tokens_per_tick"] = (args.batch + args.decode_steps * args.decode_batch) / row["makespan"]
        if args.scope in ("mixed", "serving"):
            if args.ticks_per_second is not None:
                requests = args.requests if args.scope == "serving" else args.batch + args.decode_batch
                row["requests_per_second"] = requests / row["makespan"] * args.ticks_per_second
                row["output_tokens_per_second"] = row["output_tokens_per_tick"] * args.ticks_per_second
            row["slo_feasible"] = ((args.max_ttft is None or row["prefill_ttft"] <= args.max_ttft)
                                   and (args.max_itl is None or row["decode_mean_itl"] <= args.max_itl))
        if ref:
            alpha, beta, gamma = args.weights
            row["J"] = (alpha * row["prefill_ttft"] / ref["prefill_ttft"]
                        + beta * row["decode_mean_itl"] / ref["decode_mean_itl"]
                        - gamma * ref["makespan"] / row["makespan"])
        rows.append(row)
        if not row.get("slo_feasible", True):
            return
        if ref and (objective_best is None or row["J"] < objective_best["J"]):
            objective_best = row
        if best is None or row["makespan"] < best["makespan"]:
            best, timeline, best_profile, winning_resources = row, result, profile, point
    for rates in args.sample_ratio or ():
        evaluate(budget_for_rates(resources, rates))
    for point in points:
        evaluate(point)
    if args.tc_edge:
        for point in tc_edge_grid(search_stages, resources):
            evaluate(point)
    if args.refine and rows:
        center = objective_best or best or min(rows, key=lambda r: r["makespan"])
        for point in refined_grid(search_stages, resources, args.grid, args.refine, center):
            evaluate(point)
    for level in range(1, (args.peak_grid or 0) + 1):
        center = objective_best or best or min(rows, key=lambda r: r["makespan"])
        for point in peak_grid(search_stages, resources, level, center):
            evaluate(point)
    if not rows:
        raise ValueError("grid has no feasible points; increase --grid")
    near_best = near_best_makespan(rows, args.near_best_pct)
    if args.csv:
        write_csv(args.csv, rows)
    if args.pareto:
        write_csv(args.pareto, pareto(rows), rows[0].keys())
    if best is None:
        raise ValueError("no evaluated point satisfies the SLO; no winning trace exists")
    if args.trace and graph is None:
        write_csv(args.trace, timeline)
    elif args.trace:
        by_name = graph.by_name
        trace = [dict(asdict(s), operator=by_name[s.name].operator, resource=s.resource.value) for s in timeline.dispatches]
        if args.scope == "tokens":
            for dispatch in trace:
                node = metadata["nodes"][dispatch["name"]]
                dispatch["token_ranges"] = json.dumps(node["token_ranges"])
                dispatch["batch_group"] = node["batch_group"]
        write_csv(args.trace, trace)
    settings = {k: v for k, v in vars(args).items() if k not in ("trace", "csv", "pareto", "diagnostics", "request_report")}
    settings["special_function_units"] = resources.special_function_units
    settings["attention_impl"] = shape.resolved_attention_impl
    if graph is not None and (args.diagnostics or args.scope in OPERATOR_SCOPES):
        settings["compute_work_present"] = any(s.allocated_work > 0 for s in graph)
        settings["resolved_qkv_layout"] = ("fused" if shape.fused_qkv or shape.qkv_layout == "fused"
                                          or (shape.qkv_layout == "native" and model.layer_type(args.layer_index) == "linear")
                                          else "separate")
        settings["mlp_in_graph"] = any(s.operator == "mlp" for s in graph)
    if args.scope in ("mixed", "serving"):
        settings["mlp_in_graph"] = True
    if args.scope == "tokens":
        settings["batch"] = len(specs)
        settings["token_request"] = specs
        settings["query_tokens"] = [r[1] for r in specs]
        settings["past_tokens"] = [r[2] for r in specs]
        settings["kv_tokens"] = [r[1] + r[2] for r in specs]
    if args.request_report:
        detail = {}
        if args.scope == "mixed":
            mixed_request_metrics(timeline, graph, shape, args.decode_batch, args.decode_context, details=detail)
        else:
            measure(winning_resources, details=detail)
        detail.update(slots=resources.slots, effective_layers=layers, include_mlp=True)
        args.request_report.write_text(json.dumps({"settings": settings, "point":best, "details":detail},
                                                  allow_nan=False, indent=2) + "\n", encoding="utf8")
    if args.diagnostics:
        details = {"settings": settings, "point": best, "metrics": best_profile, "gemm": gemm_work_report(graph)}
        args.diagnostics.write_text(json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({"settings": settings, "scope": args.scope, "effective_layers": layers if args.scope in ("mixed", "serving") else 1, "time_unit": "normalized_tick", "stages": len(graph.stages) if graph is not None else None,
                      "kappa": resources.kappa, "slots": resources.slots, "grid_points": len(rows),
                      "work": {k: asdict(w) for k, w in summarize_graph(graph).items()} if graph is not None else None,
                      "capacity_units": {"tc": "matrix FLOP/tick", "cuda": "scalar result/tick",
                                         "sfu": "special-function result/tick"},
                      "near_best_makespan": near_best,
                      "minimum_J_point": objective_best, "minimum_makespan_point": best}, indent=2))


def main():
    if sys.argv[1:2] == ["physical"]:
        from .physical import main as physical_main
        return physical_main(sys.argv[2:])
    if sys.argv[1:2] == ["design"]:
        from .design import main as design_main
        return design_main(sys.argv[2:])
    parser = _parser()
    try:
        run(parser.parse_args())
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
