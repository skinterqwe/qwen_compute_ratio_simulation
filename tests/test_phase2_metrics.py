import json
import unittest
from dataclasses import replace

from qwen_ratio_sim import ResourceKind, ResourceModel, Stage, TaskGraph, simulate
from qwen_ratio_sim.phase2_metrics import phase2_columns, phase2_diagnostics


TC, CUDA, SFU = ResourceKind


class TokenMetricsTests(unittest.TestCase):
    def setUp(self):
        self.hw = ResourceModel(total_budget=3., budget_shares=dict.fromkeys(ResourceKind, 1./3),
                                slots=dict.fromkeys(ResourceKind, 1))

    def profile(self, stages, ranges, terminals, merges=(), hw=None, priority="fifo"):
        graph = TaskGraph(tuple(stages))
        meta = {"nodes": {s.name: {"token_ranges": ranges[s.name], "is_split_k_merge": s.name in merges}
                          for s in stages},
                "terminal_nodes": terminals, "batch_groups": [], "requests": []}
        resources = hw or self.hw
        result = simulate(graph, resources, priority)
        report = phase2_diagnostics(graph, meta, resources, result)
        json.dumps(report, allow_nan=False)
        return report, phase2_columns(report)

    def test_token_latency_merge_cost_queues_and_exact_overlap(self):
        stages = [Stage("a", TC, 3, 4, operator="qkv", kernel="q"),
                  Stage("b", CUDA, 3, 3, operator="attention", kernel="sum"),
                  Stage("c", SFU, 2, 2, operator="attention", kernel="exp"),
                  Stage("d", CUDA, 1, 1, ("c",), operator="attention", kernel="sum")]
        ranges = {"a": [(0, 7, 8)], "b": [(0, 8, 9)], "c": [(0, 7, 8)], "d": [(0, 7, 8)]}
        profile, row = self.profile(stages, ranges, {(0, 7): "d", (0, 8): "b"}, merges=("b","c"))
        self.assertEqual(profile["pool_overlap"]["ticks"]["cross_token_operator"], 3)
        self.assertEqual(row["cross_token_operator_overlap"], .75)
        self.assertEqual([row[k] for k in ("overlap_tc_cuda", "overlap_tc_sfu", "overlap_cuda_sfu")],
                         [1., .5, .5])
        self.assertEqual((row["overlap_2plus"], row["overlap_3"]), (1., .5))
        self.assertEqual(row["tc_padding_ratio"], .25)
        self.assertEqual(row["pipeline_efficiency"], 1)
        self.assertEqual(row["serial_stage_ticks"], 10)
        self.assertEqual(row["serial_speedup"], 2.5)
        self.assertEqual([t["output_ready"] for t in profile["tokens"]], [4,3])
        self.assertEqual(row["token_first_ticks"], 3)
        self.assertEqual(row["token_mean_ticks"], 3.5)
        self.assertEqual(row["token_p95_ticks"], 4)
        self.assertEqual(row["merge_stage_count"], 2)
        self.assertEqual(row["merge_active_ticks"], 3)
        self.assertEqual(row["merge_execution_ticks"], 5)
        self.assertEqual(row["merge_sfu_allocated_work"], 2)
        self.assertEqual(row["merge_cuda_allocated_work"], 3)
        self.assertEqual(profile["operators"]["sum"]["wait_ticks"], 1)
        self.assertEqual(profile["operators"]["sum"]["dispatch_count"], 2)

    def test_packed_partial_intersection_is_not_disjoint(self):
        a = Stage("a", TC, 1, 1, operator="qkv", kernel="q")
        b = Stage("b", CUDA, 1, 1, operator="attention", kernel="exp")
        packed = [(0, 16, 19), (1, 0, 3)]
        for other, expected in (([(1, 2, 4)], 0), ([(0, 19, 20)], 1),
                                ([(2, 16, 19)], 1), ([], 0)):
            _, row = self.profile([a, b], {"a": packed, "b": other}, {})
            self.assertEqual(row["cross_token_operator_overlap"], expected)
            self.assertEqual(row["cross_token_kernel_overlap"], expected)

    def test_same_group_can_overlap_different_kernels_on_different_requests(self):
        a = Stage("a", TC, 1, 1, operator="qkv", kernel="q")
        b = Stage("b", SFU, 1, 1, operator="qkv", kernel="k")
        _, row = self.profile([a, b], {"a": [(0, 0, 1)], "b": [(1, 0, 1)]}, {})
        self.assertEqual(row["cross_token_operator_overlap"], 0)
        self.assertEqual(row["cross_token_kernel_overlap"], 1)
        self.assertEqual(row["overlap_tc_sfu"], 1)

    def test_issue_gaps_excluded_from_occupancy_and_counted_as_wait(self):
        hw = replace(self.hw, issue_interval=3., max_waves_per_dispatch=1)
        stages = [Stage("a", TC, 3, 3, parallelism=3, operator="projection", kernel="q")]
        profile, row = self.profile(stages, {"a": [(0, 0, 1)]}, {(0, 0): "a"}, hw=hw)
        self.assertEqual(row["makespan"], 7)
        self.assertEqual(profile["operators"]["q"]["redispatch_wait_ticks"], 4)
        self.assertEqual(profile["operators"]["q"]["dispatch_count"], 3)
        self.assertEqual(profile["operators"]["q"]["execution_ticks"], 3)
        self.assertEqual(row["overlap_2plus"], 0)
        self.assertEqual(row["pipeline_efficiency"], 3/7)
        self.assertIsNone(row["sfu_padding_ratio"])

    def test_empty_graph_and_zero_work(self):
        for stages, ranges, terminals in (([], {}, {}), ([Stage("end", TC, 0, 0)], {"end": []}, {(0, 0): "end"})):
            _, row = self.profile(stages, ranges, terminals)
            self.assertEqual(row["token_count"], len(terminals))
            self.assertEqual(row["makespan"], 0)
            self.assertEqual(row["pipeline_efficiency"], 0)
            self.assertEqual(row["cross_token_operator_overlap"], 0)
