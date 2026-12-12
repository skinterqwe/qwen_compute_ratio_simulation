"""Plot the documented BF16/H100-reference experiments from the project directory."""
import csv
import json
from pathlib import Path
from math import sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


def main():
    fig, axes = plt.subplots(4, 4, figsize=(11, 10), constrained_layout=True)
    height = sqrt(3) / 2
    keys = ("makespan", "tc_busy", "cuda_busy", "sfu_busy")
    hardware = json.loads(Path("src/qwen_ratio_sim/configs/hardware.json").read_text())
    for row_axes, scope in zip(axes, ("qkv", "attention", "block", "mixed")):
        with Path(f"results/{scope}.csv").open() as source:
            rows = list(csv.DictReader(source))
        elapsed = [float(r["makespan"]) for r in rows]
        fastest = elapsed.index(min(elapsed))
        x = [float(r["share_cuda"]) + .5 * float(r["share_sfu"]) for r in rows]
        y = [height * float(r["share_sfu"]) for r in rows]
        for ax, key in zip(row_axes, keys):
            colors = [min(elapsed) / t for t in elapsed] if key == "makespan" else [float(r[key]) for r in rows]
            ax.plot([0, 1, .5, 0], [0, 0, height, 0], color=".7", lw=.8)
            ax.scatter(x, y, c=colors, cmap="viridis", vmin=0, vmax=1, s=35)
            ax.scatter(x[fastest], y[fastest], marker="*", s=115, color="white", edgecolor="black")
            for name, marker in (("a100", "s"), ("h100", "^")):
                hw, ref = hardware[name], hardware["h100"]
                shares = [hw["tc"]["bf16"]/ref["tc"]["bf16"], hw["cuda"]/ref["cuda"], hw["sfu"]/ref["sfu"]]
                total = sum(shares)
                ax.scatter((shares[1]+.5*shares[2])/total, height*shares[2]/total, marker=marker,
                           s=46, facecolors="none", edgecolors="crimson")
            ax.text(.5, height + .025, "SFU", ha="center", fontsize=8)
            ax.text(-.01, -.08, "TC", fontsize=8)
            ax.text(1.01, -.08, "CUDA", ha="right", fontsize=8)
            ax.set(aspect="equal", xlim=(-.13, 1.12), ylim=(-.1, 1.05), xticks=[], yticks=[])
            ax.set_frame_on(False)
        shares = " / ".join(f"{100*float(rows[fastest]['share_'+k]):.1f}" for k in ("tc","cuda","sfu"))
        row_axes[0].set_ylabel(scope.upper(), labelpad=4)
        row_axes[0].set_xlabel("Best shares (%)  " + shares, fontsize=8)
    for ax, title in zip(axes[0], ("Relative speed", "TC occupancy", "CUDA occupancy", "SFU occupancy")):
        ax.set_title(title)
    fig.suptitle("Qwen2.5-7B budget sweep · BF16\n★ fastest sampled point     □ A100     △ H100"
                 "   (peak-equivalent budgets)", fontsize=13)
    fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="viridis"), ax=axes, shrink=.65, label="Fraction")
    fig.savefig("reports/budget_sweep.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
