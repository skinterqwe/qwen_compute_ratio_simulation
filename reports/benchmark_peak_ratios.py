"""Reproduce Qwen3.8-27B peak-ratio sweeps. Pass scenario names to run a subset."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen3.8-27b"
SCENARIOS = {
    prefix + "_" + scope: (scope, layer)
    for prefix, layer in (("linear",0),("full",3)) for scope in ("qkv", "attention", "block")
}
SCENARIOS["mixed"] = ("mixed", None)
SCENARIOS["mixed_short"] = ("mixed", None)


def benchmark(name, output_dir, levels):
    scope, layer = SCENARIOS[name]
    args = [
        sys.executable, "-m", "qwen_ratio_sim.cli",
        "--model", MODEL, "--hardware", "h100", "--dtype", "bf16",
        "--scope", scope, "--peak-grid", str(levels), "--near-best-pct", "1",
        "--batch", "1", "--flash-attention",
        "--tc-kappa", "256", "--cuda-kappa", "8", "--sfu-kappa", "1",
    ]
    if scope == "mixed":
        prompt, steps = ("32", "2") if name == "mixed_short" else ("256", "3")
        args.extend(["--layers", "64", "--priority", "decode", "--decode-context", "128",
                     "--decode-steps", steps, "--decode-batch", "1", "--query-tokens", prompt,
                     "--q-block", "64"])
    else:
        args.extend(["--layer-index", str(layer), "--query-tokens", "64", "--q-block", "16"])
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    with TemporaryDirectory(dir=output_dir) as directory:
        csv_path = Path(directory) / (name + ".csv")
        result = subprocess.run(args + ["--csv", str(csv_path)], cwd=ROOT, env=env,
                                check=True, stdout=subprocess.PIPE, text=True)
        report = json.loads(result.stdout)
        json_path = csv_path.with_suffix(".json")
        json_path.write_text(result.stdout, encoding="utf-8")
        csv_path.replace(output_dir / csv_path.name)
        json_path.replace(output_dir / json_path.name)
    best = report["minimum_makespan_point"]
    ratios = " : ".join(f"{best['ratio_' + k]:.4g}" for k in ("tc", "cuda", "sfu"))
    print(f"{name}  {report['grid_points']} points  TC : CUDA : SFU = {ratios}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenarios", nargs="*", metavar="SCENARIO",
                        help="default all except optional mixed_short; choices: " + ", ".join(SCENARIOS))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / MODEL)
    parser.add_argument("--levels", type=int, default=3, help="local refinements after coarse log grid")
    args = parser.parse_args()
    names = args.scenarios or [n for n in SCENARIOS if n != "mixed_short"]
    if args.levels < 0 or any(name not in SCENARIOS for name in names):
        parser.error("provide a nonnegative level count and valid scenario names")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in dict.fromkeys(names):
        benchmark(name, args.output_dir, args.levels)


if __name__ == "__main__":
    main()
