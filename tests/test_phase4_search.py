import math
import unittest

from qwen_ratio_sim.design_search import pareto_points, search_designs, simplex


class DesignSearchTests(unittest.TestCase):
    def test_simplex_covers_all_and_only_feasible_lattice_points(self):
        points = list(simplex(5))
        self.assertEqual(len(points), 6)
        self.assertEqual(len(list(simplex(5, ()))), 21)
        self.assertIn((1.0, 0., 0.), simplex(5, ("tc",)))
        for p in points:
            self.assertTrue(math.isclose(sum(p),1))
            self.assertTrue(all(n>0 for n in p))

    def test_slo_rescue_finds_feasible_point_discarded_by_single_objective_shortlist(self):
        # Lower bounds cannot disambiguate these designs. The unique feasible
        # point would be missed by lexicographic selection or makespan top K.
        target = (0.25,0.375,0.375)
        def estimate(_, s):
            return dict(makespan=3,ttft=1,itl=1,throughput=12)
        def des(_, s):
            if s == target:
                return dict(makespan=8,ttft=2,itl=2,throughput=9)
            return dict(makespan=6,ttft=3,itl=3,throughput=12)
        result = search_designs(["x"],estimate,des,divisions=8,shortlist=1,refinements=0,slos={"x":(2,2)})
        summary, = result["summary"]
        self.assertEqual(tuple(summary["slo_best_share_"+p] for p in ("tc","cuda","sfu")),target)
        selected = [r for r in result["measured"] if r["slo_feasible"]]
        self.assertEqual([r["selection"] for r in selected],["slo_bound"])
        self.assertTrue(any(not r["slo_feasible"] for r in result["pareto"]))

    def test_historical_seed_is_evaluated_once_off_grid_for_every_scenario(self):
        seed = (.773, .193, .034)
        def metrics(name, p):
            return dict(makespan=1+p[0],ttft=1,itl=1,throughput=1/(1+p[0]))
        r = search_designs(["one","two"],metrics,metrics,divisions=4,refinements=0,
                           seed_shares=[seed, seed])
        seeds = [row for row in r["measured"] if row["selection"] == "seed"]
        self.assertEqual([s["scenario"] for s in seeds], ["one", "two"])
        self.assertTrue(all(s["round"] == 0 and s["share_sfu"] == seed[2] for s in seeds))
        with self.assertRaisesRegex(ValueError, "seed designs"):
            search_designs(["x"],metrics,metrics,seed_shares=[(1,0,0)])

    def test_unknown_slo_impossible_is_disproved_with_bounds(self):
        def estimate(_, s):
            return dict(makespan=100+s[1],ttft=70+s[1],itl=None,throughput=.01)
        def des(_, s):
            return dict(makespan=100+s[1],ttft=70+s[1],itl=None,throughput=.01)
        r = search_designs(["x"],estimate,des,divisions=10,refinements=0,shortlist=1,
                           slos={"x":(20,None)})
        summary, = r["summary"]
        self.assertEqual(summary["slo_status"],"infeasible")
        self.assertIsNone(summary["slo_best_throughput"])
        self.assertGreater(summary["candidate_count"],summary["measured_count"])
        actual = min(des("x", tuple(p["share_"+k] for k in ("tc","cuda","sfu")))["makespan"] for p in r["analytic"])
        self.assertLessEqual(summary["fastest_ticks"]/actual-1,summary["certificate_gap"])
        self.assertEqual(summary["certificate_gap"],0)

    def test_normalization_paired_minimax_and_true_front_with_ties(self):
        def estimate(name, s):
            return dict(makespan=10+4/s[0]+1/s[1],
                        prefill_ttft=(6+1/s[0]) if name=="service" else None,
                        itl=2/s[1], throughput=1/(10+4/s[0]+1/s[1]))
        def des(name, s):
            x=estimate(name,s)
            x["makespan"] += 2*s[2] + (3/s[1] if name=="decode" else 0.)
            x["throughput"] = 1/x["makespan"]
            return x
        names = ("service","decode")
        w=(2,3,4)
        r=search_designs(names,estimate,des,weights=w,refinements=2,divisions=6,shortlist=1)
        def key(row):
            return tuple(row["share_"+k] for k in ("tc","cuda","sfu"))
        tables = {n:{key(x): x for x in r["measured"] if x["scenario"]==n} for n in names}
        self.assertEqual(tables["service"].keys(),tables["decode"].keys())
        for n,table in tables.items():
            ref,=[v for v in table.values() if v["reference"]]
            self.assertEqual(ref["J"],1 if n=="service" else -1)
            for row in table.values():
                score = 3*row["itl"]/ref["itl"]-4*row["throughput"]/ref["throughput"]
                if n=="service":
                    score+=2*row["ttft"]/ref["ttft"]
                self.assertAlmostEqual(row["J"],score)
                dims=("itl","ttft") if n=="service" else ("itl",)
                vec=lambda v: tuple(v[d] for d in dims)+(-v["throughput"],)
                dominated=any(vec(other)!=vec(row) and all(a<=b for a,b in zip(vec(other),vec(row)))
                              for other in table.values())
                self.assertEqual(row["pareto"],not dominated)
        oracle=min(max(tables[n][p]["relative_makespan"] for n in names) for p in tables["decode"])
        self.assertEqual(r["robust"][0]["worst_relative"],oracle)
        self.assertGreater(r["rounds"][2]["cumulative_analytic"],r["rounds"][0]["cumulative_analytic"])
        self.assertEqual(len(r["rounds"]),6)
        ties=[dict(ttft=1,itl=2,throughput=3,id=i) for i in [1,2]]
        self.assertEqual(pareto_points(ties),ties)

    def test_joint_bound_recovers_point_dominated_by_different_designs(self):
        # A excels only on workload A; B only on B. C is dominated in both
        # objective spaces yet can minimize the worst-case slowdown by a lot.
        a, b, c = (.125,.125,.75),(.75,.125,.125),(.25,.375,.375)
        def values(name, point, analytic):
            good, bad = (a,b) if name=="a" else (b,a)
            t = {good:1., bad:6., c:2.}.get(point,4.)
            optimistic = {good:.5, bad:1.2, c:1.5}.get(point,1.75)
            return dict(makespan=optimistic if analytic else t, ttft=t, itl=t, throughput=1/t)
        r=search_designs(["a","b"], lambda n,p: values(n,p,True),lambda n,p: values(n,p,False),
                         divisions=8,shortlist=1,refinements=0,slos={"a":(.1,.1),"b":(.1,.1)})
        self.assertEqual(r["robust"][0]["worst_relative"],2)
        self.assertTrue(any(x["selection"]=="minimax_bound" and x["share_tc"]==c[0] and x["share_cuda"]==c[1]
                            for x in r["measured"]))
        self.assertTrue(all(x["certificate_gap"]==0 for x in r["summary"]))

    def test_frontier_includes_unmeasured_optimistic_pareto_ties(self):
        def m(_,p):
            return dict(makespan=8, ttft=3, itl=4, throughput=9)
        r=search_designs(["x"],m,m,divisions=8,shortlist=1,refinements=0,slos={"x":(.1,.1)})
        self.assertEqual(len(r["pareto"]),len(r["analytic"]))
        self.assertTrue(any(x["selection"]=="pareto_bound" for x in r["measured"]))

    def test_inconsistent_bounds_and_undefined_constraints_are_rejected(self):
        def metrics(n,p):
            return dict(makespan=3,itl=None,ttft=1,throughput=.5)
        with self.assertRaisesRegex(ValueError, "analytical bound"):
            search_designs(["x"],lambda n,p: dict(metrics(n,p),makespan=5),metrics,divisions=3)
        with self.assertRaisesRegex(ValueError, "absolute SLO"):
            search_designs(["x"],metrics,metrics,slos={"x":(None,5)})

    def test_minimax_tie_breaker_prefers_lower_all_scenario_slowdown(self):
        # All designs tie identically on the robust subset ("hbm"), while higher TC
        # accelerates the non-robust compute scenario ("compute"). Tie-breaking must
        # select the best overall design instead of the lexicographically smallest TC.
        def metrics(name, p):
            t = 10.0 if name == "hbm" else 1.0 / p[0]
            return dict(makespan=t, ttft=t, itl=None, throughput=1.0 / t)
        r = search_designs(["hbm", "compute"], metrics, metrics, divisions=5, shortlist=2,
                           refinements=0, robust_names=["hbm"])
        winner = r["robust"][0]
        self.assertEqual(winner["worst_relative"], 1.0)
        self.assertEqual(winner["share_tc"], 0.6)
