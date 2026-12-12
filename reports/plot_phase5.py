"""Plot physical peak ratios and HBM/launch controls for both calibrated devices."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/qwen3.8-27b/phase5"


def read(directory, name):
    with (directory / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def plot(directory, path):
    points, measured, summaries, controls = (read(directory, n) for n in ("common","measured","summary","controls"))
    manifest = json.loads((directory/"manifest.json").read_text())
    devices = manifest["configuration"]["devices"]
    fig, axes = plt.subplots(2, len(devices), figsize=(6*len(devices), 8.5), squeeze=False, layout="constrained")
    peak_error = max(100 * (float(p["worst_relative"])-1) for p in points)
    norm = SymLogNorm(linthresh=.1, vmin=0, vmax=max(1., peak_error), base=10)
    colors = ("#277f96", "#d09b46", "#9a6687", "#5771ad")
    labels = ("HBM service", "Exposed compute", "Launch overhead", "Sync + issue wait")
    variants = (("physical", "Physical"), ("half_hbm", "½ bandwidth"), ("double_hbm", "2× bandwidth"),
                ("infinite_hbm", "∞ bandwidth"), ("no_launch", "Zero launch"))
    for col, device in enumerate(devices):
        group = [p for p in points if p["device"] == device]
        best = min(group, key=lambda p: float(p["worst_relative"]))
        reference_peaks = manifest["devices"][device]["peak_rates"]
        near = [p for p in group if float(p["worst_relative"]) <= 1.01]
        axis = axes[0, col]
        xs = [float(p["peak_ratio_tc"]) for p in group]
        ys = [float(p["peak_ratio_cuda"]) for p in group]
        plot_points = axis.scatter(xs, ys, c=[100*(float(p["worst_relative"])-1) for p in group],
                                   s=29, cmap="viridis_r", norm=norm, linewidths=0)
        axis.scatter([float(p["peak_ratio_tc"]) for p in near], [float(p["peak_ratio_cuda"]) for p in near],
                     facecolors="none", edgecolors=".4", linewidths=.55, s=43)
        axis.scatter(reference_peaks["tc"]/reference_peaks["sfu"], reference_peaks["cuda"]/reference_peaks["sfu"], marker="^",
                     s=85, facecolors="none", edgecolors="#cc563c", linewidths=1.4)
        tc, cuda = (float(best["peak_ratio_"+k]) for k in ("tc","cuda"))
        axis.scatter(tc, cuda, marker="*", s=130, color="white", edgecolor="black", zorder=4)
        axis.set(xscale="log", yscale="log", xlabel="Peak TC FLOP / SFU result",
                 ylabel="Peak CUDA result / SFU result",
                 title=f"{device.upper()} SXM  ·  {len(near)} of {len(group)} designs within 1%")
        axis.grid(alpha=.16, which="major")
        axis.text(.03,.035, f"Shared minimum  {tc:.1f} / {cuda:g} / 1", transform=axis.transAxes,
                  fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=.9))

        axis = axes[1, col]
        rows = {r["variant"]: r for r in controls if r["scenario"]=="service_decode" and r["device"]==device}
        best_ms = float(next(r for r in summaries if r["device"]==device and r["scenario"]=="service_decode")["best_ms"])
        for i,(variant,label) in enumerate(variants):
            r = rows[variant]
            # Account for overlap once by subtracting it from the compute component.
            times = (float(r["hbm_ns"]), float(r["compute_ns"])-float(r["overlap_ns"]),
                     float(r["launch_overhead_ns"]), float(r["sync_overhead_ns"])+float(r["issue_wait_ns"]))
            left = 0.
            for amount,color in zip(times,colors):
                width = amount / 1e6
                axis.barh(i,width,left=left,height=.62,color=color)
                left += width
            axis.annotate(f"{left:.0f}",(left,i),xytext=(4,0),textcoords="offset points",
                          fontsize=8, va="center")
        axis.axvline(best_ms, color="#3a3b41", ls=":", lw=1)
        axis.set(yticks=range(len(variants)),yticklabels=[label for _,label in variants],
                 xlabel="Total elapsed time (ms)", title=f"Decode-heavy service  ·  {device.upper()} shared design")
        axis.margins(x=.12)
        axis.invert_yaxis()
        axis.spines[["top","right"]].set_visible(False)
    fig.colorbar(plot_points,ax=axes[0],shrink=.9, label="Worst slowdown vs each workload minimum (%)")
    fig.suptitle("Qwen3.8-27B   ·   Hardware-calibrated BF16 inference",fontsize=16)
    handles = [Line2D([],[],marker="*",color="black",ls="",mfc="white",ms=11,label="Shared minimax"),
               Line2D([],[],marker="^",color="#cc563c",ls="",mfc="none",ms=8,label="Device peak reference"),
               Line2D([],[],marker="o",color=".4",ls="",mfc="none",ms=7,label="Within 1% on shared workloads"),
               Line2D([],[],color="#3a3b41",ls=":",lw=1,label="Decode-heavy minimum (physical)")]
    handles.extend(Patch(facecolor=c,label=l) for c,l in zip(colors,labels))
    fig.legend(handles=handles,loc="outside lower center",ncols=4,frameon=False,fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",type=Path,default=DEFAULT)
    parser.add_argument("--output",type=Path,default=ROOT/"reports/phase5_hardware.png")
    args = parser.parse_args()
    plot(args.input_dir,args.output)
