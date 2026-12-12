import csv
from contextlib import redirect_stdout
from io import StringIO
import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from qwen_ratio_sim.cli import _parser, run
from qwen_ratio_sim.experiments import mixed_graph
from qwen_ratio_sim.model import ModelConfig, ResourceModel, AttentionShape


def invoke(args):
    stream = StringIO()
    with redirect_stdout(stream):
        run(_parser().parse_args(args))
    return json.loads(stream.getvalue())


class PhaseThreeInterfaceTests(unittest.TestCase):
    def test_layer_overrides_and_scope_errors(self):
        for scope in ("mixed", "serving", "attention", "tokens"):
            with self.subTest(scope=scope), self.assertRaisesRegex(ValueError, "within the selected model"):
                invoke(["--scope", scope, "--model", "qwen3.8-27b", "--layers", "65"])
        for options in (["--max-ttft", "100"], ["--weights", "1", "1", "1"]):
            with self.assertRaisesRegex(ValueError, "mixed or serving"):
                invoke(["--scope", "qkv", *options])

    def test_weighted_rows_track_actual_tail_across_layers_and_steps(self):
        owners = {}
        model = ModelConfig(16,2,1,8,32,num_layers=1)
        shape = AttentionShape(2,5,5,linear_block=3,q_block=2)
        graph = mixed_graph(model,ResourceModel(),shape,5,2,1,3,32,phase_tokens=owners)
        self.assertEqual(owners["prefill/0/L0/q3/q_proj"], (4,0))
        self.assertEqual(owners["prefill/0/L0/q4/attn/qk_matmul"], (2,0))
        self.assertEqual(owners["prefill/0/argmax"], (2,0))
        self.assertEqual(owners["decode/1/L0/q0/q_proj"], (0,3))
        self.assertTrue(all(s.name in owners for s in graph if s.allocated_work))

    def test_winning_mixed_report_metrics_integrate_to_work_and_completion_times(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            args = ["--scope","mixed","--layers","2","--query-tokens","5","--prefill-requests","2",
                    "--decode-context","12","--decode-requests","3","--decode-steps","2",
                    "--priority","weighted","--max-waves-per-dispatch","100000",
                    "--sample-ratio","64","8","1","--sample-ratio","256","8","1",
                    "--csv",str(path/"points.csv"),"--request-report",str(path/"requests.json")]
            result = invoke(args)
            details = json.loads((path/"requests.json").read_text())
            row = result["minimum_makespan_point"]
            self.assertEqual(row,details["point"])
            d = details["details"]
            p = [r for r in d["requests"] if r["entry_phase"]=="prefill"]
            dec = [r for r in d["requests"] if r["entry_phase"]=="decode"]
            self.assertEqual((len(p),len(dec),row["request_count"]),(2,3,5))
            self.assertEqual((row["prompt_tokens"],row["decode_tokens"],row["output_tokens"]),(10,6,8))
            self.assertEqual(d["makespan"],max(r["finished"] for r in d["requests"]))
            self.assertEqual(dec[0]["output_times"][1]-dec[0]["output_times"][0],row["decode_mean_itl"])
            self.assertEqual(row["prefill_ttft"],p[0]["ttft"])
            for kind,slots in result["slots"].items():
                busy = sum((i["end"]-i["start"]) * i["active_slots"][kind] for i in d["slot_intervals"])
                self.assertTrue(isclose(busy/(slots*row["makespan"]),row[kind+"_busy"]))
                self.assertTrue(isclose(busy*row["capacity_"+kind]/slots,row[kind+"_allocated_work"]))
            with (path/"points.csv").open() as f:
                self.assertEqual(row["makespan"],min(float(r["makespan"]) for r in csv.DictReader(f)))

    def test_arrival_qps_uses_an_explicit_clock_and_policy_is_orthogonal(self):
        args = ["--scope","serving","--layers","1","--prompts","2","5","--requests","3",
                "--chunk-size","2","--decode-steps","2","--arrival","open","--batching","static",
                "--priority","prefill","--ticks-per-second","1000000"]
        a = invoke(args+["--arrival-qps","0.1"])
        b = invoke(args+["--arrival-rate","1e-7"])
        self.assertAlmostEqual(a["settings"]["arrival_rate"],b["settings"]["arrival_rate"])
        row=a["minimum_makespan_point"]
        self.assertAlmostEqual(row["makespan"]/b["minimum_makespan_point"]["makespan"],1.)
        self.assertAlmostEqual(row["requests_per_second"],1e6*row["requests_per_tick"])
        for invalid in (["--batching","static"], ["--arrival-qps","1"], ["--timeslice-ticks","2"]):
            with self.assertRaises(ValueError):
                invoke(invalid)
