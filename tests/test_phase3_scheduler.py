from dataclasses import replace
import math
import unittest

from qwen_ratio_sim.model import ResourceKind, ResourceModel, Stage, TaskGraph
from qwen_ratio_sim.scheduler import analytical_lower_bound, simulate


TC, CUDA, SFU = ResourceKind


class PhaseThreeQueueTests(unittest.TestCase):
    def setUp(self):
        self.hw = ResourceModel(total_budget=3, budget_shares=dict.fromkeys(ResourceKind, 1/3),
                                slots=dict.fromkeys(ResourceKind, 1), max_waves_per_dispatch=1)
        self.graph = TaskGraph((Stage("P", TC, 40, 40, parallelism=4),
                                Stage("D", TC, 30, 30, parallelism=3)))
        self.owners = {"P": (2, 0), "D": (0, 1)}

    def simulate(self, policy, hw=None, graph=None, **kwargs):
        return simulate(graph or self.graph, hw or self.hw, policy, phase_tokens=self.owners, **kwargs)

    def test_weighted_fair_and_round_robin(self):
        expected = {"fair":"PDPDPDP", "timeslice":"PDPDPDP", "weighted":"PDPPDPD"}
        for policy, sequence in expected.items():
            result = self.simulate(policy, timeslice_ticks=4)
            self.assertEqual("".join(e.name for e in result.dispatches),sequence)
            self.assertEqual(result.makespan,70)
            self.assertEqual(result.stage("D").end, 70 if policy=="weighted" else 60)
        result = self.simulate("timeslice", timeslice_ticks=11)
        self.assertEqual([e.end-e.start for e in result.dispatches], [20,20,20,10])

    def test_priority_uses_mixed_batch_membership(self):
        for cohort in ("prefill","decode"):
            result = self.simulate(cohort)
            self.assertEqual(result.dispatches[0].name, {"prefill":"P","decode":"D"}[cohort])
        graph = TaskGraph((Stage("pure", TC, 4, 4), Stage("packed", TC, 8, 8)))
        result = simulate(graph,self.hw,"decode",phase_tokens={"pure": (2,0), "packed": (2,1)})
        self.assertEqual(result.dispatches[0].name,"packed")

    def test_preempt_resume_from_fractional_wave_before_tail(self):
        # One wave takes 10 ticks. Two full waves use two slots and a final job uses one.
        hw = replace(self.hw, slots={TC:2,CUDA:1,SFU:1})
        graph = TaskGraph((Stage("P",TC,15,25,parallelism=5),
                           Stage("arrival",CUDA,2,2), Stage("D",TC,3,5,("arrival",),2)))
        for policy, expected_start in (("timeslice",10.),("preemptive",4.)):
            result = self.simulate(policy,hw,graph,timeslice_ticks=4.)
            self.assertEqual(result.stage("D").start, expected_start)
            runs = [s for s in result.dispatches if s.name=="P"]
            self.assertEqual(runs[-1].slots,1)
            self.assertAlmostEqual(sum(e.allocated_work for e in runs),25.)
            self.assertAlmostEqual(sum(e.useful_work for e in runs),15.)
            self.assertEqual(runs[0].end,expected_start)
            self.assertAlmostEqual(result.makespan,35.)

    def test_mixed_fractional_work_and_stalls_conserve_slot_time(self):
        graph = TaskGraph((Stage("x",TC,73,101,parallelism=13),Stage("y",TC,21,71,parallelism=9),
                           Stage("joint",CUDA,7,11,("x",),3),Stage("z",CUDA,13,43,parallelism=5),
                           Stage("token",SFU,1,3,("joint","y","z"),2)))
        owners = {"x":(3,0),"y":(0,1),"joint":(3,1),"z":(0,1),"token":(1,1)}
        for interval,resident in ((0,None),(.7,2),(.3,1)):
            hw = replace(self.hw, slots={TC:4,CUDA:2,SFU:1}, issue_interval=interval,
                         resident_limit=resident,max_waves_per_dispatch=2)
            for policy in ("preemptive","timeslice","fair","weighted"):
                r = simulate(graph,hw,policy,phase_tokens=owners,timeslice_ticks=2.13)
                for s in graph:
                    ds = [e for e in r.dispatches if e.name==s.name]
                    self.assertAlmostEqual(sum(d.allocated_work for d in ds),s.allocated_work)
                    self.assertTrue(all(d.end >= d.start >= max((r.stage(p).end for p in s.deps),default=0) for d in ds))
                for k in ResourceKind:
                    self.assertAlmostEqual(r.busy_slot_time[k]*hw.slot_capacity(k),
                                           sum(s.allocated_work for s in graph if s.resource==k))
                self.assertGreaterEqual(r.makespan*(1+1e-10),analytical_lower_bound(graph,hw)[-1])
                for a,b in zip(r.dispatches,r.dispatches[1:]):
                    self.assertGreaterEqual(b.start - a.start + 1e-10, interval)

    def test_large_uncontested_work_is_coalesced(self):
        graph = TaskGraph((Stage("prefill/a",TC,10**9,10**9,parallelism=10**9),))
        for policy in ("preemptive","timeslice","fair","weighted"):
            self.assertEqual(len(simulate(graph,self.hw,policy,timeslice_ticks=1).dispatches),1)

    def test_rotation_trace_budget_respects_explicit_unlimited_setting(self):
        small = replace(self.hw, max_issue_events=3)
        with self.assertRaisesRegex(ValueError, "rotation trace"):
            self.simulate("preemptive", small, timeslice_ticks=1)
        result = self.simulate("preemptive", replace(small,max_issue_events=0), timeslice_ticks=1)
        self.assertEqual(result.makespan,70)

    def test_invalid_quantum_and_ownership(self):
        for quantum in (0,-1.,math.nan):
            with self.assertRaises(ValueError):
                self.simulate("timeslice", timeslice_ticks=quantum)
        with self.assertRaisesRegex(ValueError, "phase_tokens"):
            simulate(self.graph,self.hw,"fair",phase_tokens={"P": (-2,1)})


class ReviewedQueueBoundaries(unittest.TestCase):
    def setUp(self):
        self.hw = ResourceModel(total_budget=3., budget_shares=dict.fromkeys(ResourceKind, 1/3),
                                slots=dict.fromkeys(ResourceKind, 1), max_waves_per_dispatch=1)

    def test_fractional_slices_complete_on_final_real_grant(self):
        for n in (6, 7, 10, 13, 14, 15):
            for issue in (0., 1.):
                with self.subTest(n=n, issue=issue):
                    graph = TaskGraph(tuple(Stage(phase+"/task", TC, n, n) for phase in ("prefill", "decode")))
                    hw = replace(self.hw, issue_interval=issue)
                    r = simulate(graph, hw, "preemptive", timeslice_ticks=1.)
                    self.assertEqual(len(r.dispatches), 2*n)
                    self.assertAlmostEqual(r.stage("prefill/task").end, 2*n-1)
                    self.assertAlmostEqual(r.makespan, 2*n)
                    self.assertTrue(all(math.isclose(e.allocated_work, 1.) for e in r.dispatches))

    def test_zero_work_barriers_do_not_consume_grant_budget(self):
        graph = TaskGraph((Stage("first",TC,0,0),Stage("only",TC,1,1,("first",)),Stage("last",TC,0,0,("only",))))
        hw = replace(self.hw, issue_interval=3., max_issue_events=1)
        for priority in ("fifo","preemptive"):
            r = simulate(graph,hw,priority,timeslice_ticks=1.)
            self.assertEqual(r.makespan, 1.)
            self.assertEqual(sum(bool(e.slots) for e in r.dispatches),1)

    def test_weighted_work_is_invariant_to_partitioning_four_prefill_rows(self):
        for split in (False, True):
            p = ((Stage("p1",TC,10,10,parallelism=10),Stage("p2",TC,10,10,parallelism=10)) if split
                 else (Stage("p",TC,20,20,parallelism=20),))
            graph = TaskGraph((*p,Stage("d",TC,20,20,parallelism=20)))
            owners = {s.name:(2 if split else 4,0) for s in p}
            owners["d"] = (0,1)
            for pop in (None,(4,1)):
                r = simulate(graph,self.hw,"weighted",phase_tokens=owners,phase_population=pop)
                finish = max(r.stage(s.name).end for s in p)
                if not split:
                    expected = finish
                self.assertEqual(finish,expected)
                self.assertEqual(r.makespan,40)
