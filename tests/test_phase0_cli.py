import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from qwen_ratio_sim.cli import _parser, catalog, run


def report(options):
    output = StringIO()
    with redirect_stdout(output):
        run(_parser().parse_args(options))
    return json.loads(output.getvalue())


class PhaseZeroInterfaceTests(unittest.TestCase):
    def test_file_preset_units_custom_budget_and_vector_padding(self):
        with tempfile.TemporaryDirectory() as folder:
            model = dict(catalog("models")["qwen3-8b"], hidden_size=16, q_heads=2, kv_heads=1,
                         head_dim=8, intermediate_size=32, layers=2, vocab_size=32)
            path = Path(folder) / "tiny.json"
            path.write_text(json.dumps(model))
            spec = Path(folder) / "run.args"
            spec.write_text('# custom experiment\n--model "{}"\n'.format(path)
                            + '--scope attention --hardware custom --tc-kappa 16 --cuda-kappa 8 --sfu-kappa 2\n'
                            + '--total-budget 2 --tc-share 0.5 --cuda-share 0.5 --sfu-share 0\n'
                            + '--special-unit exp=cuda --special-unit reciprocal=cuda\n'
                            + '--attention-impl online --query-tokens 3 --cuda-vector 8\n')
            run1 = report(["@" + str(spec)])
            run2 = report(["@" + str(spec), "--total-budget", "4", "--non-causal"])
            self.assertEqual(run1["work"]["sfu"]["allocated"], 0)
            self.assertEqual(run1["minimum_makespan_point"]["capacity_tc"], 16)
            self.assertEqual(run2["minimum_makespan_point"]["capacity_tc"], 32)
            self.assertEqual(run1["settings"]["special_function_units"]["rcp"], "cuda")
            self.assertGreater(run1["work"]["cuda"]["allocated"], run1["work"]["cuda"]["useful"])
            self.assertGreater(run2["work"]["tc"]["useful"], run1["work"]["tc"]["useful"])
            with self.assertRaisesRegex(ValueError, "custom anchor"):
                report(["--scope", "qkv", "--hardware", "custom"])

    def test_serving_remap_search_includes_zero_sfu_and_batch_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            trace = Path(folder) / "serving.csv"
            args = ["--scope", "serving", "--layers", "4", "--flash-attention", "--prompts", "1", "3",
                    "--requests", "2", "--concurrency", "2", "--chunk-size", "1", "--decode-steps", "2",
                    "--context-bucket-size", "4", "--linear-merge", "phase", "--peak-grid", "0",
                    "--trace", str(trace)]
            for op in ("exp", "rcp", "rsqrt", "log1p"):
                args.extend(["--special-unit", op + "=cuda"])
            result = report(args)
            self.assertEqual(result["minimum_makespan_point"]["share_sfu"], 0.)
            self.assertEqual(result["settings"]["attention_impl"], "flash")
            with trace.open() as stream:
                mixed = next(r for r in csv.DictReader(stream) if r["decode_requests"] == r["prefill_requests"] == "1")
            self.assertEqual(json.loads(mixed["linear_group_rows"]), [1, 1])
            self.assertEqual(json.loads(mixed["attention_bucket_requests"]), [[0, 1]])

    def test_token_block_changes_serving_trace_and_elapsed_time(self):
        opts = ["--model", "qwen3-8b", "--scope", "serving", "--layers", "1",
                "--requests", "2", "--concurrency", "2", "--prompts", "3", "2", "--decode-steps", "1"]
        durations = []
        with tempfile.TemporaryDirectory() as folder:
            trace = Path(folder) / "batches.csv"
            for width, linear, head in ((1, [1] * 5, [1, 1]), (5, [5], [2])):
                result = report(opts + ["--token-block", str(width), "--trace", str(trace)])
                with trace.open() as stream:
                    row = next(csv.DictReader(stream))
                self.assertEqual(json.loads(row["linear_block_rows"]), [linear])
                self.assertEqual(json.loads(row["linear_tc_padded_rows"]), [16 * len(linear)])
                self.assertEqual(json.loads(row["readout_block_rows"]), [head])
                durations.append(result["minimum_makespan_point"]["makespan"])
        self.assertGreater(durations[0], durations[1])

    def test_request_ratio_and_rope_operands(self):
        opts = ["--scope", "mixed", "--layers", "1", "--query-tokens", "2", "--decode-steps", "2",
                "--decode-context", "2", "--prefill-requests", "3", "--decode-requests", "2"]
        row = report(opts)["minimum_makespan_point"]
        self.assertAlmostEqual(row["makespan"] * row["output_tokens_per_tick"], 7)
        opts = ["--model", "qwen3-8b", "--scope", "block", "--query-tokens", "1", "--rope-realtime"]
        shared = report(opts)
        separate = report(opts + ["--no-reuse-rope-angles"])
        self.assertEqual(separate["work"]["sfu"]["useful"] - shared["work"]["sfu"]["useful"],
                         (32 + 8 - 1) * 128)
