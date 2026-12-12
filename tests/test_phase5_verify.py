from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from qwen_ratio_sim.physical import DEFAULT, experiment
from qwen_ratio_sim.physical_verify import verify


class PhysicalReportVerificationTests(unittest.TestCase):
    def test_real_export_and_corrupt_peak_transfer_and_trace(self):
        cfg = json.loads(DEFAULT.read_text())
        cfg.update(devices=["h100"], anchor_shares=[.6,.36,.04], reference=[.5,.4,.1], divisions=4, refinements=0,
                   robust_names=["decode_short","service_prefill"])
        cfg["workloads"] = {
            "decode_short": {"mode":"decode","context":8,"output_tokens":1,"layers":2},
            "service_prefill": {"mode":"serving","prompts":[1,4],"output_tokens":2,
                                "concurrency":2,"request_count":2,"chunk_size":2,"layers":2}
        }
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with redirect_stdout(io.StringIO()):
                experiment(cfg, {}, directory)
            self.assertEqual(verify(directory)["controls"], 20)
            with (directory/"measured.csv").open() as stream:
                observations = list(csv.DictReader(stream))
            for r in observations:
                p = tuple(float(r["share_"+k]) for k in ("tc", "cuda", "sfu"))
                self.assertEqual(r["reference"] == "True", p == (.5,.4,.1))
            device_point = next(r for r in observations if float(r["share_tc"]) == .6 and float(r["share_sfu"]) == .04)
            self.assertAlmostEqual(float(device_point["capacity_tc"]), 710000)
            measured = directory / "measured.csv"
            original = measured.read_text()
            for col, reason in (("peak_ratio_tc","peak ratio"),("hbm_weights_bytes","HBM bytes"),
                                ("issue_wait_ns","decomposition"),("tc_busy","allocated work")):
                with self.subTest(col=col):
                    rd = csv.DictReader(io.StringIO(original))
                    rows = list(rd)
                    rows[0][col] = str(float(rows[0][col])*2 + 1)
                    with measured.open("w", newline="") as output:
                        writer = csv.DictWriter(output, rd.fieldnames)
                        writer.writeheader()
                        writer.writerows(rows)
                    with self.assertRaisesRegex(ValueError,reason):
                        verify(directory)
            measured.write_text(original)
            details = directory / "kernel_timing.json"
            data = json.loads(details.read_text())
            data["h100"]["decode_short"]["templates"][0]["kernels"][0]["hbm_by_category"]["weights"] += 1000
            details.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,"kernel bytes"):
                verify(directory)
