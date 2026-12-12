"""Plot the measured Qwen3.8-27B peak-throughput ratios on log axes."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "qwen3.8-27b"
SCENARIOS = (("linear_block", "Linear-attention layer"),
             ("full_block", "Full-attention layer"),
             ("mixed", "Prefill + Decode"))


def read_samples(name):
    with (RESULTS / (name + ".csv")).open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(r["ratio_base"] != "sfu" for r in rows):
        raise ValueError(f"{name} requires positive SFU capacity at every point")
    return [(float(r["ratio_tc"]), float(r["ratio_cuda"]), float(r["relative_makespan"]),
             r["near_best_makespan"].lower() == "true") for r in rows]


def main():
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.3))
    fig.subplots_adjust(left=.08, right=.98, top=.76, bottom=.30, wspace=.23)
    for ax, (name, title) in zip(axes, SCENARIOS):
        samples = read_samples(name)
        near = [s for s in samples if s[3]]
        best = min(samples, key=lambda s: s[2])
        xlo = min(s[0] for s in near) / 1.45
        xhi = max(s[0] for s in near) * 1.45
        ylo = min(s[1] for s in near) / 1.45
        yhi = max(s[1] for s in near) * 1.45
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        ax.grid(which="both", linewidth=.45, alpha=.22)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10, subs=(1,2,4,6,8)))
            axis.set_major_formatter(ScalarFormatter())
            axis.set_minor_formatter(plt.NullFormatter())
        ax.scatter([s[0] for s in samples], [s[1] for s in samples], color="#929aa6", s=19, zorder=2)
        ax.scatter([s[0] for s in near], [s[1] for s in near], color="#157a6e", s=33, zorder=3)
        ax.scatter(*best[:2], color="#f2a134", marker="*", s=160, edgecolors="#643f00", linewidths=.7, zorder=4)
        ax.set_title(title, fontsize=12, pad=9)
        ax.set_xlabel("TC / SFU")
        ax.text(.5, -.32, f"Fastest   {best[0]:,.0f} : {best[1]:.2f} : 1", transform=ax.transAxes,
                ha="center", fontsize=10)
    axes[0].set_ylabel("CUDA / SFU")
    fig.suptitle("Qwen3.8-27B peak-throughput ratios", y=.97, fontsize=16)
    fig.text(.5,.863,"Sampled ratios near each minimum makespan · BF16, H100 throughput reference",
             ha="center", fontsize=10)
    handles = [Line2D([], [], marker=m, color="none", markerfacecolor=c, markeredgecolor=c, label=label,
                      markersize=size) for m,c,label,size in (("o","#929aa6","Sampled",5),
                      ("o","#157a6e","Within 1% of fastest",6),("*","#f2a134","Fastest sampled",12))]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5,.015))
    fig.savefig(ROOT / "reports" / "qwen38_peak_ratios.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
