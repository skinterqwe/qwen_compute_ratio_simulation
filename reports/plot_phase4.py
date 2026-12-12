"""Plot the archived Qwen design search using each scenario's own precision and budget."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results" / "qwen3.8-27b" / "phase4"
POOLS = ("tc", "cuda", "sfu")
HEIGHT = math.sqrt(3) / 2
MARKERS = {"a100": "s", "h100": "^"}


def groups(path):
    result = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            result[row["scenario"]].append(row)
    return result


def shares(row):
    return tuple(float(row["share_" + k]) for k in POOLS)


def xy(s):
    return s[1] + .5 * s[2], HEIGHT * s[2]


def equivalent_budget(device, dtype, kappa):
    """For peaks P_i and fixed densities, recover shares proportional to P_i / kappa_i."""
    tc = device["tc"].get(dtype)
    if tc is None:
        return None
    costs = [peak / density for peak, density in zip((tc, device["cuda"], device["sfu"]), kappa)]
    return tuple(c / sum(costs) for c in costs)


def scatter_metric(ax, xs, ys, rows, metric, norm):
    values = [float(row[metric]) for row in rows]
    fastest = min(values)
    ax.scatter(xs, ys, c=[v / fastest for v in values], s=20, cmap="viridis_r", norm=norm,
               edgecolors="none", zorder=2)


def simplex(ax):
    for fraction in (.25, .50, .75):
        for i in range(3):
            start, stop = [0.] * 3, [0.] * 3
            start[i] = stop[i] = fraction
            start[(i+1) % 3] = stop[(i+2) % 3] = 1 - fraction
            x, y = zip(xy(start), xy(stop))
            ax.plot(x, y, color="#d7dbe0", linewidth=.55, zorder=0)
    ax.plot([0, 1, .5, 0], [0, 0, HEIGHT, 0], color="#8a919b", linewidth=.7)
    ax.text(-.03, -.04, "TC", ha="center", va="top", fontsize=8)
    ax.text(1.02, -.04, "CUDA", ha="center", va="top", fontsize=8)
    ax.text(.5, HEIGHT + .025, "SFU", ha="center", va="bottom", fontsize=8)
    ax.set(aspect="equal", xlim=(-.09, 1.10), ylim=(-.10, 1.03), xticks=[], yticks=[])
    ax.set_frame_on(False)


def representative_names(measured):
    preferred = ("service_prefill", "service_decode", "service_prefill_attention", "service_prefill_fp8")
    names = [n for n in preferred if n in measured]
    for name in measured:
        if len(names) >= 4:
            break
        if name not in names:
            names.append(name)
    return names


def title(name):
    words = name.replace("_", " ").split()
    words[0] = words[0].capitalize()
    return " ".join(w.upper() if w.lower() in ("fp16", "fp8", "bf16", "mlp") else w for w in words)


def scope_name(row):
    scope = "With MLP" if row["include_mlp"].lower() in ("true", "1") else "Attention only"
    return scope + " · " + row["dtype"].upper()


def budget_figure(analytic, measured, hardware, out):
    names = representative_names(measured)
    norm = LogNorm(vmin=1, vmax=4, clip=True)
    fig, axes = plt.subplots(2, len(names), figsize=(3.45 * len(names) + .6, 6.8),
                             layout="constrained", squeeze=False)
    for col, name in enumerate(names):
        datasets = (analytic[name], measured[name])
        best = min(measured[name], key=lambda r: float(r["makespan"]))
        kappa = [float(best["kappa_" + k]) for k in POOLS]
        for axis_row, rows in enumerate(datasets):
            ax = axes[axis_row, col]
            simplex(ax)
            x, y = zip(*(xy(shares(r)) for r in rows))
            scatter_metric(ax, x, y, rows, "makespan", norm)
            if axis_row == 1:
                ax.scatter(*xy(shares(best)), marker="*", s=130, color="white",
                           linewidth=1, edgecolors="#181e2e", zorder=4)
            for device, marker in MARKERS.items():
                anchor = equivalent_budget(hardware[device], best["dtype"], kappa)
                if anchor is not None:
                    ax.scatter(*xy(anchor), marker=marker, s=49, facecolors="none",
                               edgecolors="#d32768", linewidth=1.4, zorder=3)
            if col == 0:
                ax.set_ylabel(("Analytical lower bound", "DES makespan")[axis_row], fontsize=10)
        axes[0,col].set_title(title(best["workload"]) + "\n" + scope_name(best), fontsize=11)
        axes[1,col].set_xlabel("Fastest budget (%)\n" + " / ".join(f"{100*v:.1f}" for v in shares(best)), fontsize=9)
    handles = [Line2D([], [], marker="*", ls="", color="black", markerfacecolor="white", markersize=10,
                      label="Fastest DES sample")]
    for device, marker in MARKERS.items():
        handles.append(Line2D([], [], marker=marker, ls="", color="#d32768", markerfacecolor="none",
                              label=device.upper() + " equivalent at assumed costs"))
    fig.suptitle("Qwen3.8-27B   ·   Hardware budget allocation\n"
                 "Markers map published peak ratios through the assumed densities. Grid spacing: 25% of budget.",
                 fontsize=13)
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap="viridis_r"), ax=axes, shrink=.73,
                       ticks=[1,1.25,1.5,2,3,4], extend="max")
    bar.set_ticklabels(["1","1.25","1.5","2","3","4"])
    bar.set_label("Time / smallest value in panel")
    fig.savefig(out / "phase4_budget.png", dpi=155)
    plt.close(fig)


def reference(rows):
    return next(r for r in rows if r["reference"].lower() in ("true", "1"))


def latency_metric(ref):
    for key in ("ttft", "itl", "makespan"):
        if ref.get(key) and float(ref[key]) > 0:
            return key
    raise ValueError("no positive reference latency")


def pareto_figure(measured, pareto, out):
    # Plot all workload / path combinations on separate axes, with precision as color.
    panels = defaultdict(list)
    for name, rows in measured.items():
        r = rows[0]
        full = r["include_mlp"].lower() in ("true", "1")
        panels[(r["workload"], full)].append(name)
    workloads = list(dict.fromkeys(w for w, _ in panels))
    scopes = sorted({full for _, full in panels}, reverse=True)
    fig, axes = plt.subplots(len(workloads), len(scopes),
                             figsize=(5.4*len(scopes), 2.4*len(workloads)+1),
                             squeeze=False, layout="constrained")
    colors = {"bf16": "#177365", "fp16": "#b84220", "fp8": "#3c58ac"}
    handles = {}
    for i, workload in enumerate(workloads):
        for j, full in enumerate(scopes):
            ax = axes[i,j]
            names = panels.get((workload, full), [])
            if not names:
                ax.set_visible(False)
                continue
            ordered = sorted(names, key=lambda n: measured[n][0]["dtype"] != "bf16")
            ref = reference(measured[ordered[0]])
            xkey = latency_metric(ref)
            xbase, ybase = float(ref[xkey]), float(ref["throughput"])
            # Combine truly identical precision projections so coincident markers stay legible.
            signatures = defaultdict(list)
            for name in ordered:
                def coords(r):
                    return float(r[xkey])/xbase, float(r["throughput"])/ybase
                points = tuple(sorted(set(map(coords, measured[name]))))
                front = tuple(sorted(set(map(coords, pareto[name]))))
                signatures[(points, front)].append(measured[name][0]["dtype"])
            for (points, front), dtypes in signatures.items():
                color = colors[dtypes[0]]
                label = " / ".join(d.upper() for d in dtypes)
                xs, ys = zip(*points)
                ax.scatter(xs, ys, c=color, alpha=.20, s=10, linewidth=0)
                if front:
                    fx, fy = zip(*front)
                    ax.scatter(fx, fy, fc="none", ec=color, s=33, linewidths=1., zorder=3)
                envelope_x, envelope_y = [], []
                for x, y in sorted(points, key=lambda point: (point[0], -point[1])):
                    if not envelope_y or y > envelope_y[-1]:
                        envelope_x.append(x)
                        envelope_y.append(y)
                ax.step(envelope_x + [max(xs)], envelope_y + [envelope_y[-1]], where="post",
                        color=color, lw=1, zorder=2)
                handles[label] = Line2D([], [], color=color, lw=1.5, label=label)
            ax.plot(1,1, marker="+", color="#2d3440", markersize=8)
            xlabel = {"ttft":"TTFT", "itl":"Decode step time" if not ref.get("decode_mean_itl") else "ITL",
                      "makespan":"Elapsed time"}[xkey]
            ax.set(xscale="log", yscale="log", xlabel=xlabel+" / reference", ylabel="Throughput / reference")
            ax.set_title(title(workload) + "   ·   " + ("With MLP" if full else "Attention only"), fontsize=10)
            ax.grid(alpha=.18)
            # Show values within a decade as decimal ratios when there are few major ticks.
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(matplotlib.ticker.LogLocator(subs=[1,2,5],numticks=8))
                axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x,pos: f"{x:g}"))
                axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.suptitle("Qwen3.8-27B   ·   Measured workload frontiers\n"
                 "Ratios use the BF16 reference for each workload and path.\nRings show Pareto designs. Steps give the best sampled throughput within the latency limit.",
                 fontsize=12)
    fig.legend(handles=list(handles.values()), loc="outside lower center", ncols=len(handles), frameon=False)
    fig.savefig(out/"phase4_pareto.png", dpi=150)
    plt.close(fig)


def utilization_figure(measured, out):
    # Use one identical budget share vector for all rows to isolate workload and dtype effects.
    signatures = {}
    for rows in measured.values():
        row = reference(rows)
        metrics = tuple(row[k+"_"+field] for k in POOLS for field in ("busy", "tile_efficiency"))
        key = (row["include_mlp"].lower() in ("true", "1"), row["workload"], metrics)
        signatures.setdefault(key, [row, []])[1].append(row["dtype"].upper())
    refs = []
    for (full, workload, _), (row, dtypes) in sorted(signatures.items(), key=lambda p: (not p[0][0], p[0][1])):
        label = title(workload) + "   ·   " + ("With MLP" if full else "Attention only") + "   ·   " + " / ".join(dtypes)
        refs.append((label, row))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.1+.43*len(refs)), sharey=True, layout="constrained")
    for ax, key, label in zip(axes, ("busy","tile_efficiency"), ("Average slot occupancy", "Useful / allocated work")):
        data = [[float(r[k+"_"+key]) if r.get(k+"_"+key) else math.nan for k in POOLS] for _,r in refs]
        ax.imshow(data, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="none")
        for i in range(1, len(refs)):
            if refs[i-1][1]["include_mlp"] != refs[i][1]["include_mlp"]:
                ax.axhline(i - .5, color="#304861", lw=1.8)
        for i,row in enumerate(data):
            for j,value in enumerate(row):
                ax.text(j,i,"–" if math.isnan(value) else f"{value*100:.1f}%",ha="center",va="center",
                        color="white" if value>.61 else "#142b42",fontsize=9)
        ax.set(xticks=range(3), yticks=range(len(refs)))
        ax.set_xticklabels([p.upper() for p in POOLS])
        ax.set_yticklabels([label for label,_ in refs],fontsize=9)
        ax.tick_params(length=0)
        ax.set_title(label, fontsize=11)
    fig.suptitle("Qwen3.8-27B   ·   Resource use at the reference budget",fontsize=14)
    fig.savefig(out/"phase4_utilization.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",type=Path,default=INPUT)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"reports")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    measured = groups(args.input_dir/"measured.csv")
    hardware = json.loads((args.input_dir/"manifest.json").read_text())["hardware_catalog"]
    budget_figure(groups(args.input_dir/"analytic.csv"), measured, hardware, args.output_dir)
    pareto_figure(measured, groups(args.input_dir/"pareto.csv"), args.output_dir)
    utilization_figure(measured, args.output_dir)


if __name__ == "__main__":
    main()
