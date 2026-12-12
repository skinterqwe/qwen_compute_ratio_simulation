import json
import unittest
from dataclasses import replace

from qwen_ratio_sim.diagnostics import phase1_columns, phase1_diagnostics
from qwen_ratio_sim.model import ResourceKind, ResourceModel, Stage, TaskGraph
from qwen_ratio_sim.scheduler import analytical_lower_bound, simulate


TC, CUDA, SFU = ResourceKind


class PhaseOneDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.hw = ResourceModel(total_budget=4, budget_shares={TC: .5, CUDA: .25, SFU: .25},
                                slots={TC: 2, CUDA: 1, SFU: 1}, max_waves_per_dispatch=1)

    def metrics(self, stages, hw=None, priority="fifo", **kwargs):
        hw = self.hw if hw is None else hw
        graph = TaskGraph(tuple(stages))
        result = simulate(graph, hw, priority, **kwargs)
        d = phase1_diagnostics(graph, hw, result)
        self.assertEqual(tuple(d[k] for k in ("throughput_bound", "span", "lower_bound")),
                         analytical_lower_bound(graph, hw))
        json.dumps(d, allow_nan=False)
        for k in ResourceKind:
            stats = d["resources"][k.value]
            occupied = sum((i["end"] - i["start"]) * i["active_slots"][k.value] for i in d["slot_intervals"])
            self.assertAlmostEqual(occupied, result.busy_slot_time[k])
            self.assertAlmostEqual(occupied * hw.slot_capacity(k), stats["allocated_work"])
            if stats["tile_efficiency"] is not None:
                self.assertAlmostEqual(stats["tile_efficiency"] * stats["average_occupancy"],
                                       stats["effective_utilization"])
        stages = {s["name"]: s for s in d["stages"]}
        chain = d["completion_chain"]
        self.assertAlmostEqual(sum(stages[n]["execution_ticks"] + stages[n]["wait_ticks"] for n in chain),
                               result.makespan)
        for dep, child in zip(chain, chain[1:]):
            self.assertIn(dep, stages[child]["deps"])
        return d

    def test_empty_and_no_work(self):
        for stages in ([], [Stage("view", TC, 0, 0)]):
            d = self.metrics(stages)
            self.assertEqual(d["makespan"], 0)
            self.assertEqual(d["slot_intervals"], [])
            self.assertEqual(d["limiting_bounds"], [])
            self.assertEqual(d["throughput_bottlenecks"], [])
            self.assertIsNone(d["resources"]["tc"]["tile_efficiency"])

    def test_ties_and_barrier_wait_free_overlap(self):
        stages = [Stage("a", TC, 6, 6, parallelism=6),
                  Stage("b", CUDA, 3, 3),
                  Stage("c", SFU, 3, 3),
                  Stage("done", TC, 0, 0, ("a","b","c"))]
        d = self.metrics(stages)
        self.assertEqual(d["makespan"], 3)
        self.assertEqual(d["limiting_bounds"], ["throughput","span"])
        self.assertEqual(d["throughput_bottlenecks"], ["tc","cuda","sfu"])
        self.assertEqual(d["critical_dependency_path"], ["a","done"])
        self.assertEqual(d["slot_intervals"], [{"start":0, "end":3, "active_slots":{"tc":2,"cuda":1,"sfu":1}}])
        for s in d["stages"]:
            self.assertEqual(s["wait_ticks"], 0)
        self.assertEqual(phase1_columns(d)["throughput_bottlenecks"], "tc|cuda|sfu")

    def test_intrinsic_path_excludes_resource_contention(self):
        stages = [Stage("other", CUDA, 8, 8),
                  Stage("matrix", TC, 4, 4, parallelism=4),
                  Stage("bias", CUDA, 7, 7, ("matrix",)),
                  Stage("exp", SFU, 3, 3, ("bias",))]
        d = self.metrics(stages)
        self.assertEqual(d["critical_dependency_path"], ["matrix","bias","exp"])
        self.assertEqual((d["throughput_bound"], d["span"], d["makespan"]), (15,12,18))
        self.assertEqual(d["limiting_bounds"], ["throughput"])
        self.assertEqual(d["resources"]["cuda"]["wait_ticks"], 6)
        self.assertEqual(d["completion_chain"], ["matrix","bias","exp"])
        self.assertEqual(phase1_columns(d)["cuda_wait_ticks"], 6)

    def test_contention_changes_which_dependency_finishes_last(self):
        d = self.metrics([Stage("blocker", TC, 14, 14, parallelism=14),
                          Stage("short", TC, 2, 2, parallelism=2),
                          Stage("long", CUDA, 6, 6),
                          Stage("join", SFU, 2, 2, ("short","long"))])
        self.assertEqual((d["span"], d["makespan"]), (8,10))
        self.assertEqual(d["critical_dependency_path"], ["long","join"])
        self.assertEqual(d["completion_chain"], ["short","join"])
        self.assertEqual(d["resources"]["tc"]["initial_wait_ticks"], 7)

    def test_requeued_task_and_initial_queue_delays(self):
        d = self.metrics([Stage("prefill/mma", TC, 16, 16, parallelism=16),
                          Stage("decode/arrive", CUDA, 1, 1),
                          Stage("decode/mma", TC, 2, 2, ("decode/arrive",), 2)],
                         priority="decode")
        stages = {s["name"]: s for s in d["stages"]}
        self.assertEqual(stages["prefill/mma"]["initial_wait_ticks"], 0)
        self.assertEqual(stages["prefill/mma"]["redispatch_wait_ticks"], 1)
        self.assertEqual(d["resources"]["tc"]["wait_ticks"], 1)
        dispatches = [e for e in d["dispatches"] if e["stage"] == "prefill/mma"]
        self.assertEqual([e["wait_ticks"] for e in dispatches], [0,1])

    def test_issue_gaps_tail_padding_and_idle_window(self):
        hw = replace(self.hw, issue_interval=4, max_waves_per_dispatch=2)
        d = self.metrics([Stage("tiny", TC, 2, 11, parallelism=11)], hw, issue_available_at=3)
        tc = d["resources"]["tc"]
        self.assertEqual(tc["tile_efficiency"], 2/11)
        self.assertEqual((tc["initial_wait_ticks"],tc["redispatch_wait_ticks"],tc["wait_ticks"]), (3,7,10))
        self.assertEqual((d["makespan"], d["span"]), (16,6))
        self.assertEqual(d["limiting_bounds"], ["span"])
        timeline = [(i["start"], i["end"], i["active_slots"]["tc"]) for i in d["slot_intervals"]]
        self.assertEqual(timeline, [(0,3,0),(3,5,2),(5,7,0),(7,9,2),(9,11,0),(11,12,2),(12,15,0),(15,16,1)])

    def test_saturated_bound_scales_with_ratio(self):
        graph = [Stage("tc"+str(i), TC, 1, 1) for i in range(16)] + [Stage("vec", CUDA, 2, 2)]
        d = self.metrics(graph)
        self.assertEqual(d["resources"]["tc"]["average_occupancy"], 1)
        self.assertEqual(d["makespan"], d["throughput_bound"])
        self.assertEqual(d["throughput_bottlenecks"], ["tc"])
        hw = replace(self.hw, budget_shares={TC: .9375, CUDA:.0625, SFU:0})
        self.assertEqual(self.metrics(graph, hw)["throughput_bottlenecks"], ["cuda"])
