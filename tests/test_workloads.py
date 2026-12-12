import csv
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from qwen_ratio_sim import AttentionShape, ModelConfig, ResourceKind, ResourceModel, build_attention_graph
from qwen_ratio_sim.experiments import experiment, mixed_graph, ratio_grid
from qwen_ratio_sim.operators import summarize_graph


class WorkloadTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelConfig(32, 4, 2, 8, 64, qkv_bias=True)
        self.shape = AttentionShape(1, 5, 8, past_tokens=3, q_block=2, kv_block=2,
                                    flash_attention=True)
        self.hw = ResourceModel()

    def graph(self, scope="attention", **changes):
        return build_attention_graph(self.model, replace(self.shape, **changes), self.hw, scope)

    def test_trapezoid_and_one_rcp_per_row(self):
        graph = self.graph()
        work = sum(s.useful_work for s in graph if "/qk_matmul" in s.name)
        self.assertEqual(work, (4 + 5 + 6 + 7 + 8) * 4 * 2 * 8)
        reciprocals = sum(s.useful_work for s in graph if "/reciprocal" in s.name)
        self.assertEqual(reciprocals, 4 * 5)
        self.assertTrue(any(s.name.endswith("output_update") for s in graph))

    def test_split_k_preserves_pairs_and_adds_merge(self):
        a, b = self.graph(), self.graph(partitions=3)
        self.assertEqual(summarize_graph(a)[ResourceKind.TC], summarize_graph(b)[ResourceKind.TC])
        self.assertTrue(any("merge_exp" in s.name for s in b))
        r, _ = experiment(b, self.hw, "fifo")
        self.assertGreater(r.makespan, 0)

    def test_fused_and_split_release(self):
        separate, fused = self.graph("block"), self.graph("block", fused_qkv=True)
        self.assertEqual(separate.by_name["q0/q_bias"].deps, ("q0/q_proj",))
        self.assertEqual(fused.by_name["q0/q_bias"].deps, ("q0/qkv_proj",))
        self.assertNotIn("q0/v_bias", separate.by_name["q0/q_rope"].deps)

    def test_mixed_causality_and_conservation(self):
        graph = mixed_graph(self.model, self.hw, self.shape, 7, 3, 2, 2, 32)
        for policy in ("fifo", "prefill", "decode"):
            result, row = experiment(graph, self.hw, policy)
            self.assertLessEqual(row["lower_bound"], result.makespan * (1 + 1e-10))
            times = {s.name: s for s in result.stages}
            for s in graph:
                for dep in s.deps:
                    self.assertLessEqual(times[dep].end, times[s.name].start)
            self.assertGreaterEqual(times["decode/1/L0/q0/input_norm.reduce"].start,
                                    times["decode/0/argmax"].end)
            for kind, w in summarize_graph(graph).items():
                allocated = result.average_occupancy[kind] * self.hw.capacity(kind) * result.makespan
                self.assertLess(abs(allocated - w.allocated) / w.allocated, 1e-6)
                self.assertLessEqual(row[kind.value + "_peak_slots"], self.hw.slots[kind])
            self.assertGreater(row["overlap_2plus"], 0)
            self.assertGreater(row["decode_mean_itl"], 0)

    def test_grid_keeps_zero_share_for_idle_resource(self):
        qkv = self.graph("qkv")
        self.assertTrue(any(hw.budget_shares[ResourceKind.SFU] == 0 for hw in ratio_grid(qkv, self.hw, 4)))
        self.assertEqual(len(list(ratio_grid(self.graph(), self.hw, 4))), 3)

    def test_cli_trace_and_sweep(self):
        with tempfile.TemporaryDirectory() as directory:
            trace, grid = (Path(directory) / n for n in ("trace.csv", "grid.csv"))
            cmd = [sys.executable, "-m", "qwen_ratio_sim.cli", "--scope", "attention", "--grid", "4",
                   "--flash-attention", "--csv", str(grid), "--trace", str(trace)]
            result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
            summary = json.loads(result.stdout)
            with grid.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), summary["grid_points"])
            self.assertEqual(min(float(r["makespan"]) for r in rows), summary["minimum_makespan_point"]["makespan"])
            with trace.open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), summary["stages"])
