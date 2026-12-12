"""Plot measured hardware designs, request Pareto fronts and a compressed slot timeline."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable

ROOT = Path(__file__).resolve().parents[1]
POOL_COLORS = {"tc": "#3e659e", "cuda": "#a75724", "sfu": "#2a806a"}
POLICIES = ("fifo", "prefill", "decode", "weighted", "timeslice", "fair")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plot(directory, image):
    rows = read(directory/"hardware.csv")
    shared = read(directory/"shared_hardware.csv")[0]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    norm = LogNorm(vmin=1., vmax=4., clip=True)
    for ax, workload, title in zip(axes[0], ("prefill_heavy","decode_heavy"),
                                   ("Prefill-heavy · 16/128-token prompts", "Decode-heavy · 1/3-token prompts")):
        group = [r for r in rows if r["workload"] == workload]
        best = min(group, key=lambda r:float(r["makespan"]))
        ax.scatter([float(r["ratio_tc"]) for r in group], [float(r["ratio_cuda"]) for r in group],
                   c=[float(r["relative_makespan"]) for r in group], s=32, cmap="viridis_r", norm=norm)
        for r, label, marker, color in ((best, "Fastest", "*", "black"), (shared, "Common minimax", "s", "#d04b45")):
            ax.scatter(float(r["ratio_tc"]),float(r["ratio_cuda"]), marker=marker, s=112,
                       facecolors="none", edgecolors=color, linewidths=1.5, label=label)
        ax.set(xscale="log", yscale="log", ylabel="CUDA / SFU peak rate", xlabel="TC / SFU peak rate", title=title)
        ax.legend(loc="upper left", fontsize=8)
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap="viridis_r"), ax=axes[0], shrink=.84,
                       ticks=[1,1.25,1.5,2,3,4], extend="max")
    bar.set_ticklabels(["1","1.25","1.5","2","3","4"])
    bar.set_label("Makespan / workload minimum")
    ax = axes[1,0]
    front = read(directory/"pareto.csv")
    # At each TTFT, plot the smallest ITL achieved with that or a tighter TTFT.
    # Each input point is Pareto-optimal in the three recorded objectives.
    for policy, marker in zip(POLICIES, ("o","s","^","v","x","P")):
        group = sorted((r for r in front if r["front"] == policy), key=lambda r: float(r["prefill_ttft"]))
        best_itl = float("inf")
        x, y = [], []
        for r in group:
            itl = float(r["decode_mean_itl"]) / 1e9
            if itl < best_itl:
                x.append(float(r["prefill_ttft"]) / 1e9)
                y.append(itl)
                best_itl = itl
        ax.step(x, y, where="post", marker=marker, label=policy, linewidth=1.0, markersize=5)
    ax.set(title="Queue policies · measured latency frontiers", xlabel="Mean TTFT budget (billion ticks)",
           ylabel="Smallest mean ITL (billion ticks)")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8, ncol=2)
    ax = axes[1,1]
    with gzip.open(directory/"closed_continuous.json.gz","rt") as f:
        detail = json.load(f)["details"]
    i = next(it for it in detail["iterations"] if len(set(it["phases"])) == 2)
    template = i["templates"]["full"]
    spans = template["slot_intervals"]
    x = [s["start"]/1e6 for s in spans] + [spans[-1]["end"]/1e6]
    for j, k in enumerate(POOL_COLORS):
        y = [j + .8*s["active_slots"][k]/detail["slots"][k] for s in spans]
        ax.fill_between(x, j, y+[y[-1]], step="post", color=POOL_COLORS[k], alpha=.83)
        ax.axhline(j+.8, linewidth=.5, color="grey", linestyle=":")
    ax.set(title="First mixed iteration · full-attention layer", xlabel="Time from layer start (million ticks)",
           ylabel="Active slots / pool size", yticks=[.4,1.4,2.4])
    ax.set_yticklabels(["TC","CUDA","SFU"])
    ax.set_xlim(0,x[-1])
    fig.suptitle("Qwen3.8-27B   ·   Prefill and Decode   ·   64-layer compute-only simulation", fontsize=15)
    fig.savefig(image, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT/"results/qwen3.8-27b/phase3")
    parser.add_argument("--output", type=Path, default=ROOT/"reports/phase3_tradeoffs.png")
    args = parser.parse_args()
    plot(args.input_dir, args.output)
