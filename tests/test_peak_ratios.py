import csv
from dataclasses import replace
from io import StringIO
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from qwen_ratio_sim.cli import _parser, run
from qwen_ratio_sim.experiments import budget_for_rates, near_best_makespan, peak_grid, throughput_ratio
from qwen_ratio_sim.model import ResourceKind, ResourceModel, Stage, TaskGraph


class PeakRatioTests(unittest.TestCase):
    def setUp(self):
        self.hw = ResourceModel(total_budget=2, kappa={"tc":256, "cuda":8, "sfu":1},
                                budget_shares={"tc":0.5, "cuda":0.25, "sfu":0.25})

    def test_budget_and_rate_units(self):
        row = throughput_ratio(self.hw)
        self.assertEqual([row["capacity_" + k.value] for k in ResourceKind], [256,4,.5])
        self.assertEqual([row["ratio_" + k.value] for k in ResourceKind], [512,8,1])
        inactive_sfu = replace(self.hw, budget_shares={"tc":.5, "cuda":.5, "sfu":0})
        self.assertEqual(throughput_ratio(inactive_sfu)["ratio_base"], "cuda")
        self.assertEqual(throughput_ratio(inactive_sfu)["ratio_sfu"], 0)

    def test_user_supplied_rate_ratios_at_constant_budget(self):
        for rates in ((256,8,1), (64,32,1), (4,1,0)):
            point = budget_for_rates(self.hw, rates)
            base = next(k for k, x in reversed(tuple(zip(ResourceKind, rates))) if x > 0)
            self.assertAlmostEqual(sum(point.capacity(k) / point.kappa[k] for k in ResourceKind), 2)
            for k, value in zip(ResourceKind, rates):
                self.assertAlmostEqual(point.capacity(k) / point.capacity(base), value / rates[list(ResourceKind).index(base)])
        for rates in ((0,0,0), (-1,1,0), (float("inf"),1,1)):
            with self.assertRaises(ValueError):
                budget_for_rates(self.hw, rates)

    def test_log_search_has_fixed_budget_and_zero_inactive_pools(self):
        graph = TaskGraph((Stage("qkv",ResourceKind.TC,10,10),))
        points = list(peak_grid(graph,self.hw))
        self.assertEqual(len(points),1)
        self.assertEqual(points[0].budget_shares,{"tc":1, "cuda":0, "sfu":0})
        self.assertEqual(throughput_ratio(points[0])["ratio_base"],"tc")
        graph = TaskGraph(tuple(Stage(k.value,k,10,10) for k in ResourceKind))
        points = list(peak_grid(graph,self.hw))
        self.assertEqual(len(points),49)
        for point in points:
            self.assertAlmostEqual(sum(point.capacity(k)/point.kappa[k] for k in ResourceKind),
                                   self.hw.total_budget)
        center = throughput_ratio(points[24])
        fine = [throughput_ratio(p) for p in peak_grid(graph,self.hw,1,center)]
        self.assertTrue(any(abs(p["ratio_tc"] - center["ratio_tc"]) < 1e-8 for p in fine))

    def test_near_best_set_excludes_infeasible(self):
        rows = [dict(throughput_ratio(self.hw), makespan=t, slo_feasible=f)
                for t, f in ((2,False), (10,True), (10.1,True), (11,True))]
        summary = near_best_makespan(rows, 1)
        self.assertEqual([r["near_best_makespan"] for r in rows],[False,True,True,False])
        self.assertEqual(summary["sample_count"], 2)

    def test_cli_exports_ratio_and_objective_for_every_point(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "ratios.csv"
            args = _parser().parse_args(["--model","qwen3-8b","--scope","attention",
                                         "--peak-grid","1","--csv",str(output),"--query-tokens","2"])
            stdout = StringIO()
            with redirect_stdout(stdout):
                run(args)
            summary = json.loads(stdout.getvalue())
            with output.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),summary["grid_points"])
            group = [r for r in rows if r["near_best_makespan"]=="True"]
            self.assertEqual(len(group),summary["near_best_makespan"]["sample_count"])
            self.assertTrue(all(r["ratio_base"]=="sfu" and float(r["ratio_sfu"])==1 for r in rows))
            self.assertEqual(min(float(r["relative_makespan"]) for r in rows),1)
