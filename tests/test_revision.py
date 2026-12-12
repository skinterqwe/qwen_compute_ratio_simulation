import unittest
from dataclasses import replace
from qwen_ratio_sim import (AttentionShape, ModelConfig, ResourceKind, ResourceModel, Stage, TaskGraph,
                            analytical_lower_bound, build_attention_graph, simulate)
from qwen_ratio_sim.experiments import experiment, mixed_graph

TC, CUDA, SFU = ResourceKind

class SchedulingRegression(unittest.TestCase):
    def setUp(self):
        self.hw = ResourceModel(total_budget=8, budget_shares={TC:.5,CUDA:.25,SFU:.25},
                                slots={TC:4,CUDA:2,SFU:2})

    def test_priority_reservation(self):
        graph = TaskGraph((Stage("holder", TC, 8, 8, requested_slots=2),
                           Stage("release", CUDA, 1, 1),
                           Stage("decode/urgent", TC, 4, 4, ("release",), 4),
                           Stage("prefill/sneak", TC, 400, 400, ("release",), 2)))
        r = simulate(graph, self.hw, "decode")
        self.assertEqual(r.stage("decode/urgent").start, 4)
        self.assertEqual(r.stage("prefill/sneak").start, 5)

    def test_empty_and_decode_only(self):
        for graph in (TaskGraph(()), TaskGraph((Stage("zero", TC, 0, 0),))):
            self.assertEqual(experiment(graph,self.hw,"fifo")[1]["overlap_3"],0)
        g = TaskGraph((Stage("decode/0/argmax",CUDA,1,1),))
        self.assertNotIn("prefill_ttft",experiment(g,self.hw,"fifo")[1])

    def test_live_rows(self):
        model = ModelConfig(16,2,1,8,32)
        shape = AttentionShape(1,32,32,flash_attention=True,q_block=32,kv_block=16)
        graph = build_attention_graph(model,shape,self.hw,"attention")
        alpha = graph.by_name["q0/kv16/alpha"]
        self.assertEqual((alpha.useful_work,alpha.allocated_work),(32,64))
        merge = build_attention_graph(model,replace(shape,partitions=2),self.hw,"attention")
        self.assertEqual(merge.by_name["q0/attn/merge_max"].useful_work,32)

    def test_quantum_and_tail(self):
        graph = TaskGraph((Stage("prefill/gemm", TC, 41, 41, parallelism=41),
                           Stage("feed", CUDA, 1, 1),
                           Stage("decode/gemm", TC, 4, 4, ("feed",), 4)))
        for quantum in (1, 2, 8):
            hw = replace(self.hw, max_waves_per_dispatch=quantum)
            r = simulate(graph, hw, "decode")
            self.assertEqual(r.stage("decode/gemm").start, quantum)
            self.assertEqual(sum(e.allocated_work for e in r.dispatches if e.name == "prefill/gemm"), 41)
            self.assertEqual(r.stage("prefill/gemm").end,12)

    def test_reuse_slots_and_span(self):
        shape = AttentionShape(1,23,23,q_block=10)
        model = ModelConfig(24,3,1,8,48)
        wide = replace(self.hw, slots={TC:16,CUDA:4,SFU:8})
        graph = build_attention_graph(model,shape,self.hw)
        self.assertEqual(graph,build_attention_graph(model,shape,wide))
        tail = TaskGraph((Stage("jobs",TC,17,17,parallelism=17),))
        for hw in (self.hw,wide):
            slots = hw.slots[TC]
            expected = ((17+slots-1)//slots)/hw.slot_capacity(TC)
            self.assertEqual(analytical_lower_bound(tail,hw)[1],expected)
            self.assertEqual(simulate(tail,hw).makespan,expected)

    def test_padding_and_norm_angles(self):
        model = ModelConfig(32,4,2,8,64,qk_norm=True)
        shape = AttentionShape(1,24,24,q_block=10,rope_realtime=True)
        def work(shape, suffix, field):
            graph = build_attention_graph(model,shape,self.hw)
            return sum(getattr(s,field) for s in graph if s.name.endswith(suffix))
        self.assertEqual(work(shape,"/q_proj","allocated_work"),2*32*32*32)
        self.assertEqual(work(shape,"/q_norm.rsqrt","useful_work"),24*4)
        self.assertEqual(work(shape,"/k_norm.rsqrt","useful_work"),24*2)
        self.assertEqual(work(shape,"/sincos","useful_work"),24*8)
        self.assertEqual(work(replace(shape,reuse_rope_angles=False),"/sincos","useful_work"),24*8*6)

    def test_readout_and_layer_barriers(self):
        g = TaskGraph((Stage("decode/0/lm_head",TC,8,8,operator="readout"),
                       Stage("prefill/0/L0/q0/exp",CUDA,8,8,operator="attention")))
        row = experiment(g,self.hw,"fifo")[1]
        self.assertGreater(row["cross_token_block_operator_overlap"],0)
        model = ModelConfig(32,4,2,8,64)
        shape = AttentionShape(1,33,33)
        graph = mixed_graph(model,self.hw,shape,5,2,3,1,32)
        roots = [s for s in graph if s.name.startswith("prefill/0/L1") and "input_norm.reduce" in s.name]
        self.assertTrue(roots)
        self.assertTrue(all(s.deps==("prefill/0/L0/barrier",) for s in roots))
        from qwen_ratio_sim.experiments import solo_steps
        for cohort in ("prefill","decode"):
            isolated = TaskGraph(tuple(s for s in graph if s.name.startswith(cohort+"/")))
            self.assertAlmostEqual(sum(solo_steps(graph,self.hw,cohort)),simulate(isolated,self.hw).makespan)

    def test_arrival_and_batching(self):
        from qwen_ratio_sim.serving import serve
        model = ModelConfig(32,4,2,8,64)
        shape = AttentionShape(1,8,8)
        for mode in ("open","closed"):
            args = (model,self.hw,shape,2,32,[2,6],3,4,2,2,mode,1.,17)
            trace, row = serve(*args)
            self.assertEqual((trace,row),serve(*args))
            self.assertGreater(row["mixed_iterations"],0)
            self.assertEqual(sum(x["readout_rows"] for x in trace),12)
            self.assertEqual(sum(x["linear_rows"] for x in trace),24)
            self.assertLessEqual(max(x["decode_requests"]+x["prefill_requests"] for x in trace),2)
            self.assertAlmostEqual(row["output_tokens_per_tick"]*row["makespan"],12)

    def test_slo_search_and_empty_trace(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import csv
        import json
        from qwen_ratio_sim.cli import _parser, run
        with TemporaryDirectory() as folder:
            grid, trace = (Path(folder)/s for s in ("grid.csv","trace.csv"))
            opts = ["--scope","mixed","--layers","1","--query-tokens","8","--grid","4",
                    "--csv",str(grid),"--max-itl","1e20","--candidates","1"]
            out = StringIO()
            with redirect_stdout(out):
                run(_parser().parse_args(opts))
            self.assertEqual(json.loads(out.getvalue())["grid_points"],3)
            with self.assertRaisesRegex(ValueError,"no evaluated point"):
                run(_parser().parse_args(opts+["--max-itl","1","--trace",str(trace)]))
            self.assertFalse(trace.exists())
            with grid.open() as f:
                self.assertTrue(all(row["slo_feasible"]=="False" for row in csv.DictReader(f)))
            out = StringIO()
            with redirect_stdout(out):
                run(_parser().parse_args(["--scope","block","--grid","5","--candidates","2",
                                          "--dtype","fp8","--model","qwen3-8b"]))
            report = json.loads(out.getvalue())
            self.assertEqual(report["grid_points"],2)
            self.assertEqual(report["kappa"]["tc"],512)
            self.assertTrue(report["settings"]["qk_norm"])

    def test_pareto_and_normalized_objective(self):
        from contextlib import redirect_stdout
        from io import StringIO
        import json
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from qwen_ratio_sim.cli import _parser, run
        from qwen_ratio_sim.experiments import pareto
        a = dict(makespan=1, prefill_ttft=4, decode_mean_itl=2)
        b = dict(makespan=2, prefill_ttft=3, decode_mean_itl=1)
        self.assertEqual(pareto([a, b, dict(a, makespan=3)]), [a, b])
        with TemporaryDirectory() as tmp:
            output = StringIO()
            with redirect_stdout(output):
                run(_parser().parse_args(["--scope", "mixed", "--layers", "1", "--weights", "2","3","4",
                                          "--pareto", str(Path(tmp)/"front.csv")]))
            self.assertEqual(json.loads(output.getvalue())["minimum_J_point"]["J"], 1)
