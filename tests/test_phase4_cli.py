import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from qwen_ratio_sim.design import DEFAULT
from qwen_ratio_sim.design_verify import verify


class DesignEntryPointTests(unittest.TestCase):
    def test_search_and_audit_over_multidtype_serving_and_cached_one_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "results"
            config = json.loads(DEFAULT.read_text())
            config.update(divisions=5,refinements=1,shortlist=1,include_mlp=[True,False],
                          robust_names=["service","cached"],seed_shares=[],slos={"service":[1.,1.]},
                          workloads={"service":{"mode":"serving","prompts":[2,3],"layers":2,
                                                "request_count":2,"chunk_size":1,"output_tokens":2},
                                     "cached":{"mode":"decode","layers":2,"context":2,"output_tokens":1}})
            spec = root / "design.json"
            spec.write_text(json.dumps(config))
            cmd = [sys.executable,"-m","qwen_ratio_sim.cli","design","--config",str(spec),"--output-dir",str(output)]
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]/"src"))
            first = subprocess.run(cmd, env=env, capture_output=True, text=True,check=True)
            self.assertEqual(json.loads(first.stdout)["verified"]["scenarios"],12)
            check = subprocess.run(cmd + ["--check"],env=env,capture_output=True,text=True,check=True)
            self.assertEqual(json.loads(check.stdout),verify(output))
            with (output/"summary.csv").open() as f:
                rows = {r["scenario"]:r for r in csv.DictReader(f)}
            self.assertEqual(rows["service"]["slo_status"],"infeasible")
            self.assertEqual(rows["service"]["slo_best_share_tc"],"")
            with (output/"measured.csv").open() as f:
                measured = list(csv.DictReader(f))
            cached = next(r for r in measured if r["scenario"]=="cached")
            self.assertEqual((cached["ttft"],cached["decode_mean_itl"]),("",""))
            self.assertEqual(cached["itl"],cached["decode_tpot"])
            self.assertEqual(cached["throughput"],cached["output_tokens_per_tick"])
            reference = {r["scenario"]:r for r in measured if r["reference"]=="True"}
            for sub in ("cached","service","service_attention"):
                self.assertEqual(reference[sub]["makespan"],reference[sub+"_fp16"]["makespan"])
                self.assertEqual(float(reference[sub+"_fp8"]["ratio_tc"]),2*float(reference[sub]["ratio_tc"]))
            # Verify that design_verify independently checks kappa_* against manifest hardware + anchor_shares.
            measured_path = output / "measured.csv"
            corrupted = [dict(r) for r in measured]
            corrupted[0]["kappa_tc"] = str(float(corrupted[0]["kappa_tc"]) * 2)
            corrupted[0]["capacity_tc"] = str(float(corrupted[0]["capacity_tc"]) * 2)
            with measured_path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(measured[0].keys()))
                writer.writeheader()
                writer.writerows(corrupted)
            with self.assertRaisesRegex(ValueError, "throughput density tc"):
                verify(output)
