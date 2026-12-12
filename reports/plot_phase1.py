"""Plot isolated-operator occupancy from the Phase 1 reference-capacity run."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "qwen3.8-27b" / "phase1" / "operators.csv"
DEFAULT_FIGURE = ROOT / "reports" / "phase1_occupancy.png"
POOLS = ("tc", "cuda", "sfu")

# Each tuple identifies one isolated scope and the projection/kernel layout.
ROWS = (
    ("linear", "qkv", "fused", "recurrent", "Input projections · fused"),
    ("linear", "delta_conv", "native", "recurrent", "Causal convolution"),
    ("linear", "delta_recurrence", "native", "recurrent", "State recurrence"),
    ("linear", "delta_output_gate", "native", "recurrent", "Output gate"),
    ("full", "qkv", "separate", "flash", "Q / K / V projections · separate"),
    ("full", "qkv", "fused", "flash", "QKV projection · fused"),
    ("full", "rope", "native", "flash", "RoPE"),
    ("full", "qk", "native", "flash", "QK matmul"),
    ("full", "softmax", "native", "flash", "Softmax"),
    ("full", "pv", "native", "flash", "PV matmul"),
    ("full", "attention", "native", "unfused", "Attention · unfused"),
    ("full", "attention", "native", "online", "Attention · two-pass online"),
    ("full", "attention", "native", "flash", "Attention · Flash"),
)


def read_operators(path):
    with path.open(encoding="utf8", newline="") as stream:
        return {(row["workload"], row["layer"], row["scope"], row["qkv_layout"], row["attention_impl"]): row
                for row in csv.DictReader(stream) if row["materialize_split"].lower() == "false"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_FIGURE)
    args = parser.parse_args()
    rows = read_operators(args.csv)
    cmap = LinearSegmentedColormap.from_list("pool_busy", ["#f2f5f5", "#99d0cc", "#338984", "#064642"])
    norm = Normalize(0, 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 7), gridspec_kw={"wspace": .16})
    fig.subplots_adjust(left=.29, right=.97, bottom=.13, top=.78)
    for ax, workload in zip(axes, ("prefill", "decode")):
        ax.set(xlim=(-.5, 3.6), ylim=(len(ROWS) - .5, -.5))
        ax.set_xticks([0, 1, 2, 3.18], labels=["TC", "CUDA", "SFU", "M ticks"])
        ax.xaxis.tick_top()
        ax.tick_params(axis="both", length=0, labelsize=9.5, pad=6)
        ax.set_yticks(range(len(ROWS)), labels=[r[-1] for r in ROWS] if workload == "prefill" else [])
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, (layer, scope, layout, impl, _) in enumerate(ROWS):
            row = rows[(workload, layer, scope, layout, impl)]
            for j, pool in enumerate(POOLS):
                busy = float(row[f"ref_{pool}_busy"])
                ax.add_patch(plt.Rectangle((j-.48, i-.48), .96, .96, color=cmap(norm(busy)), lw=0))
                pct = (f"{100 * busy:.1f}" if 0 < busy < 1 else f"{100 * busy:.0f}")
                ax.text(j, i, pct, ha="center", va="center", fontsize=9,
                        color="white" if busy > .59 else "#122e2c")
            ax.text(3.54, i, f"{float(row['ref_ticks'])/1e6:.3g}", ha="right", va="center",
                    fontsize=9, color="#29393a")
        ax.axhline(3.5, color="#536a68", lw=.85)
        case = rows[(workload, *ROWS[0][:4])]
        title = (f"Prefill · {case['query_tokens']} tokens" if workload == "prefill" else
                 f"Decode · {case['query_tokens']} token + {case['past_tokens']} cached")
        ax.set_title(title, loc="center", fontsize=13, pad=28)

    for row_at, label in ((1.5,"Linear attention"), (8,"Full attention")):
        axes[0].annotate(label, xy=(-.87,row_at), xycoords=("axes fraction","data"),
                         rotation=90, ha="center", va="center", fontsize=10, color="#486461")
    fig.suptitle("Qwen3.8-27B  |  Isolated operator occupancy and latency",
                 x=.04, y=.976, ha="left", fontsize=16)
    fig.text(.04, .911, "BF16 projections   ·   TC / CUDA / SFU peak-throughput ratio  256 / 8 / 1"
             "   ·   One request", fontsize=10.5)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes([.29,.055,.29,.019]),
                      orientation="horizontal", ticks=[0, .5, 1])
    cb.set_ticklabels(["0%","50%","100%"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=3, labelsize=9)
    fig.text(.60, .056, "Mean busy slots / pool slots", va="bottom", fontsize=9)
    fig.savefig(args.output, dpi=180, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


if __name__ == "__main__":
    main()
