"""Compare FlashDecoding partitions at fixed total throughput and varied pool widths."""
import argparse
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qwen_ratio_sim.design import model_from_config
from qwen_ratio_sim.experiments import budget_for_rates
from qwen_ratio_sim.model import AttentionShape, ResourceKind, ResourceModel
from qwen_ratio_sim.operators import build_attention_graph, gemm_work_report
from qwen_ratio_sim.scheduler import analytical_lower_bound, simulate


DEFAULT = ROOT / "results" / "qwen3.8-27b" / "phase2" / "split_k_slots.csv"


def measure():
    model, _ = model_from_config("qwen3.8-27b")
    rows = []
    for rates, kv_block in (((256, 8, 1), 64), ((2048, 4, 1), 256)):
        for slots in ((8, 8, 4), (64, 64, 64), (128, 128, 128), (8, 2048, 512)):
            hw = ResourceModel(kappa=dict(zip(ResourceKind, (256, 8, 1))),
                               slots=dict(zip(ResourceKind, slots)))
            hw = budget_for_rates(hw, rates)
            for scope in ("attention", "block"):
                for partitions in (1, 2, 4, 8):
                    shape = AttentionShape(1, 1, 4096, past_tokens=4095, kv_block=kv_block,
                                           include_mlp=True, flash_attention=True, partitions=partitions)
                    graph = build_attention_graph(model, shape, hw, scope, layer_index=3)
                    result = simulate(graph, hw)
                    if partitions == 1:
                        baseline = result.makespan
                    work, span, lower = analytical_lower_bound(graph, hw)
                    pairs = gemm_work_report(graph)["attention_pairs"]
                    rows.append(dict(model="qwen3.8-27b", layer=3, scope=scope, query_tokens=1,
                                     past_tokens=4095, kv_block=kv_block, partitions=partitions,
                                     **{k.value+"_slots": n for k, n in zip(ResourceKind, slots)},
                                     **{k.value+"_ratio": n for k, n in zip(ResourceKind, rates)},
                                     **{k.value+"_capacity": hw.capacity(k) for k in ResourceKind},
                                     makespan=result.makespan, span_bound=span, throughput_bound=work,
                                     lower_bound=lower, speedup_vs_one=baseline/result.makespan,
                                     qk_pairs=pairs["qk"]["useful"], pv_pairs=pairs["pv"]["useful"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and compare saved rows")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    rows = measure()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        path = Path(directory)/"split_k_slots.csv"
        with path.open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, rows[0])
            writer.writeheader()
            writer.writerows(rows)
        if args.check:
            if path.read_bytes() != args.output.read_bytes():
                parser.error("saved split-K controls differ from recomputed rows")
        else:
            path.replace(args.output)
    print(f"{len(rows)} matched split-K controls")


if __name__ == "__main__":
    main()
