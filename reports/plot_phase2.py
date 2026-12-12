"""Render the archived token-layer dispatch timeline and its first cross-block overlap."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "qwen3.8-27b" / "phase2"
POOLS = ("tc", "cuda", "sfu")
COLORS = ("#28728a", "#c66832")


def timeline(metrics):
    """Piecewise active slots per resource and per query-owner range."""
    changes = defaultdict(list)
    for dispatch in metrics["dispatches"]:
        if dispatch["start"] == dispatch["end"]:
            continue
        ranges = metrics["nodes"][dispatch["stage"]]["token_ranges"]
        owners = tuple(tuple(r) for r in ranges)
        key = dispatch["resource"], owners
        changes[dispatch["start"]].append((key, dispatch["slots"]))
        changes[dispatch["end"]].append((key, -dispatch["slots"]))
    active = defaultdict(int)
    snapshots = []
    for t, deltas in sorted(changes.items()):
        for key, delta in deltas:
            active[key] += delta
        snapshots.append((t, dict(active)))
    owners = sorted({key[1] for key in active})
    return snapshots, owners


def draw_timeline(ax, metrics, snapshots, owners, unit, limits):
    times = [t / unit for t, _ in snapshots]
    for level, pool in enumerate(reversed(POOLS)):
        slots = metrics["resources"][pool]["slot_count"]
        bottom = [level] * len(times)
        ax.axhspan(level, level + .75, color="#edf0f2", zorder=0)
        for owner, color in zip(owners, COLORS):
            top = [base + .75 * snapshot.get((pool, owner), 0) / slots
                   for (_, snapshot), base in zip(snapshots, bottom)]
            ax.fill_between(times, bottom, top, step="post", color=color, linewidth=0)
            bottom = top
    ax.set(ylim=(-.03, 2.8), xlim=limits, yticks=[.375, 1.375, 2.375], yticklabels=["SFU", "CUDA", "TC"])
    ax.tick_params(axis="y", length=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#8a9398")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "phase2_pipeline.png")
    args = parser.parse_args()
    report = json.loads((args.data / "prefill_dag.json").read_text(encoding="utf-8"))
    with (args.data / "layers.csv").open(encoding="utf-8") as stream:
        layers = {r["case"]: r for r in csv.DictReader(stream)}
    metrics = report["metrics"]
    snapshots, owners = timeline(metrics)
    if len(owners) != 2 or any(len(o) != 1 for o in owners):
        raise ValueError("the Phase 2 example figure expects two disjoint query blocks")
    point = report["point"]
    ratio = " : ".join(f"{point['ratio_' + pool]:g}" for pool in POOLS)
    witness = metrics["pool_overlap"]["examples"]["cross_token_operator"]
    fig = plt.figure(figsize=(11.5, 6.3), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.22), width_ratios=(1.12, 1))
    ax = fig.add_subplot(grid[0, :])
    fig.suptitle("Qwen3.8-27B  |  Full-attention layer pipeline", x=.01, ha="left", weight="bold", fontsize=16)
    draw_timeline(ax, metrics, snapshots, owners, 1e6, (0, metrics["makespan"] / 1e6))
    ax.set_title(f"32-token prefill · BF16 · peak rates TC / CUDA / SFU = {ratio}", loc="left", fontsize=12)
    ax.set_xlabel("Elapsed time (million ticks)      •      Band height shows the fraction of slots in use")
    legend = [Patch(facecolor=color, label=f"Query tokens {o[0][1]}–{o[0][2] - 1}")
              for o, color in zip(owners, COLORS)]
    ax.legend(handles=legend, loc="upper right", bbox_to_anchor=(1, 1.22), ncol=2, frameon=False)
    zoom = fig.add_subplot(grid[1, 0])
    start, end = witness["start"], witness["end"]
    stop = end + (end - start)
    draw_timeline(zoom, metrics, snapshots, owners, 1000, (0, stop / 1000))
    zoom.set_title("First cross-block operator overlap", loc="left", fontsize=12, weight="bold", pad=9)
    zoom.axvspan(start / 1000, end / 1000, color="#473454", alpha=.15)
    for name in witness["stages"]:
        node = metrics["nodes"][name]
        _, lo, hi = node["token_ranges"][0]
        label = node["output_state"].replace("_", " ").replace(".", " ")
        y = {"tc": 2.38, "cuda": 1.38, "sfu": .38}[node["resource"]]
        zoom.text((start + end) / 2000, y, f"{label}\n{lo}–{hi-1}", ha="center", va="center",
                  color="white", weight="bold", fontsize=8)
    zoom.set_xlabel(f"Elapsed time (thousand ticks)      •      Shaded interval = {end-start:,.0f} ticks")
    summary = fig.add_subplot(grid[1, 1])
    summary.axis("off")
    summary.set_title("Fastest sampled peak ratios", loc="left", fontsize=12, weight="bold", pad=9)
    values = []
    for case, label in (("full_prefill_32", "32-token prefill"), ("full_prefill_512", "512-token prefill"),
                        ("full_decode_128", "Decode · 128 cached"), ("decode_4095_p1", "Decode · 4095 cached")):
        values.append([label] + [f"{float(layers[case]['best_ratio_' + p]):,.1f}".rstrip("0").rstrip(".")
                                for p in POOLS])
    table = summary.table(cellText=values, colLabels=["Workload", "TC", "CUDA", "SFU"],
                          colWidths=[.45,.23,.18,.14], bbox=[0,.20,1,.75], cellLoc="right")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (r,c), cell in table.get_celld().items():
        cell.visible_edges = "B"
        cell.set_edgecolor("#ced4d8")
        if r == 0:
            cell.get_text().set_weight("bold")
        if c == 0:
            cell.get_text().set_ha("left")
    summary.text(0,.03,"One layer · fixed budget · SFU normalized to 1", fontsize=9, color="#48555d")
    fig.savefig(args.output, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
