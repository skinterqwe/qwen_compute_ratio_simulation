import unittest
from dataclasses import replace

from qwen_ratio_sim.model import ResourceKind, ResourceModel, Stage, TaskGraph
from qwen_ratio_sim.scheduler import simulate


TC, CUDA, SFU = ResourceKind


class SharedIssueTests(unittest.TestCase):
    def setUp(self):
        self.hw = ResourceModel(total_budget=4., budget_shares={TC: .5, CUDA: .25, SFU: .25},
                                slots={TC: 2, CUDA: 1, SFU: 1}, max_waves_per_dispatch=1)

    def test_one_issue_port_and_resident_cap_across_all_three_pools(self):
        graph = TaskGraph((Stage("matrix", TC, 8, 8, parallelism=2), Stage("alu", CUDA, 4, 4),
                           Stage("exp", SFU, 4, 4)))
        for limit, expected in ((None, [0, 1, 2]), (2, [0, 1, 4]), (1, [0, 4, 8])):
            with self.subTest(limit=limit):
                hw = replace(self.hw, issue_interval=1., resident_limit=limit)
                sim = simulate(graph, hw)
                self.assertEqual([s.start for s in sim.dispatches], expected)
                for kind, work in ((TC, 8), (CUDA, 4), (SFU, 4)):
                    self.assertAlmostEqual(sim.busy_slot_time[kind] * hw.slot_capacity(kind), work)

    def test_issue_regrant_at_quantum_and_tail_and_initial_cooldown(self):
        hw = replace(self.hw, issue_interval=4., max_waves_per_dispatch=2)
        graph = TaskGraph((Stage("input", TC, 0, 0),
                           Stage("odd", TC, 11, 11, ("input",), parallelism=11)))
        result = simulate(graph, hw, issue_available_at=3.)
        dispatches = [s for s in result.dispatches if s.name == "odd"]
        self.assertEqual([s.start for s in dispatches], [3., 7., 11., 15.])
        self.assertEqual([s.slots for s in dispatches], [2, 2, 2, 1])
        self.assertEqual(result.makespan, 16.)
        self.assertEqual(result.issue_available_at, 19.)
        self.assertEqual(result.stage("input").end, 0.)

    def test_shared_grant_selects_highest_priority(self):
        h = replace(self.hw, issue_interval=1.)
        graph = TaskGraph((Stage("prefill/low", TC, 8, 8, parallelism=2),
                           Stage("decode/urgent", SFU, 4, 4)))
        r = simulate(graph, h, priority="decode")
        self.assertEqual(r.stage("decode/urgent").start, 0)
        self.assertEqual(r.stage("prefill/low").start, 1)

    def test_blocked_tc_head_reserves_tc_slots_but_allows_idle_cuda_to_dispatch(self):
        graph = TaskGraph((
            Stage("decode/busy", TC, 10, 10),
            Stage("decode/wide", TC, 4, 4, parallelism=2),
            Stage("prefill/idle_pool", CUDA, 4, 4, parallelism=4),
            Stage("prefill/narrow", TC, 1, 1),
        ))
        for interval, limit in ((1, None), (1, 2), (0, 2)):
            with self.subTest(interval=interval, limit=limit):
                hw = replace(self.hw, issue_interval=interval, resident_limit=limit)
                result = simulate(graph, hw, priority="decode")
                self.assertEqual(result.stage("prefill/idle_pool").start, interval)
                self.assertEqual(result.stage("decode/wide").start, 10)
                self.assertEqual(result.stage("prefill/narrow").start, 12)
                if interval == 0:
                    cuda_grants = [s for s in result.dispatches if s.resource == CUDA]
                    self.assertEqual(len(cuda_grants), 1)

    def test_resident_owner_yields_at_next_quantum_for_other_pool(self):
        hw = replace(self.hw, resident_limit=2, max_waves_per_dispatch=2)
        graph = TaskGraph((Stage("prefill/bulk", TC, 20, 20, parallelism=20),
                           Stage("decode/ready", CUDA, 1, 1),
                           Stage("decode/hold", CUDA, 8, 8, ("decode/ready",)),
                           Stage("decode/urgent", SFU, 4, 4, ("decode/ready",))))
        result = simulate(graph, hw, priority="decode")
        self.assertEqual(result.stage("decode/urgent").start, 2)
        self.assertEqual(result.stage("decode/hold").start, 1)
        self.assertEqual(result.stage("prefill/bulk").end, 14)
        self.assertEqual(result.issue_available_at, 0.)

    def test_shared_issue_event_budget_reports_recoverable_error(self):
        hw = replace(self.hw, issue_interval=1.)
        large = self.hw.max_issue_events + 1
        graph = TaskGraph((Stage("vector", CUDA, large, large, parallelism=large),))
        with self.assertRaisesRegex(ValueError, "increase max_waves_per_dispatch"):
            simulate(graph, hw)
