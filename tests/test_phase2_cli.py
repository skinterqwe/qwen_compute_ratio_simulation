import csv
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from qwen_ratio_sim.cli import _parser, run
from qwen_ratio_sim.experiments import operator_barrier_graph
from qwen_ratio_sim.model import AttentionShape, ModelConfig, Stage, ResourceKind, TaskGraph, ResourceModel, TileConfig
from qwen_ratio_sim.serving import build_token_graph
from qwen_ratio_sim.scheduler import simulate


class PhaseTwoInterfaceTests(unittest.TestCase):
    def test_control_preserves_work_and_only_gates_operator_groups(self):
        tc, cuda, sfu = ResourceKind
        graph = TaskGraph((Stage("q0",tc,1,1,operator="qkv"), Stage("q1",tc,19,19,operator="qkv"),
                           Stage("rope",cuda,4,4,("q0",),operator="rope_norm"),
                           Stage("attn",sfu,1,1,("rope",),operator="attention")))
        control = operator_barrier_graph(graph)
        self.assertEqual([(s.name,s.allocated_work) for s in graph],
                         [(s.name,s.allocated_work) for s in control if s.allocated_work])
        hw = ResourceModel()
        self.assertLess(simulate(graph,hw).stage("rope").start, simulate(graph,hw).stage("q1").end)
        c = simulate(control, hw)
        self.assertEqual(c.stage("rope").start, c.stage("q1").end)

    def test_different_token_rows_can_use_the_same_pool_concurrently(self):
        model = ModelConfig(8,2,1,4,16)
        shape = AttentionShape(1,4,4,q_block=1,kv_block=2,linear_block=1,flash_attention=True)
        tc,cuda,sfu = ResourceKind
        hw = ResourceModel(slots={tc:64,cuda:1024,sfu:128}, tiles=TileConfig(8,4,4,1,2))
        graph, meta = build_token_graph(model,hw,shape,[(4,0)],["prefill"])
        dispatches = simulate(graph,hw).dispatches
        for kernel in ("q_proj","k_proj","v_proj","qk","softmax_exp","pv"):
            stages = [(s, meta["nodes"][s.name]["token_ranges"]) for s in dispatches
                      if meta["nodes"][s.name]["kernel"] == kernel]
            with self.subTest(kernel=kernel):
                self.assertTrue(any(a_rows != b_rows and max(a.start,b.start)<min(a.end,b.end)
                                    for a,a_rows in stages for b,b_rows in stages))

    def test_token_metadata_wait_and_files_belong_to_winning_point(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            opts = ["--scope","tokens","--layer-index","3","--token-request","prefill:3:2",
                    "--token-request","decode:1:7","--q-block","1","--kv-block","2",
                    "--linear-block","2","--flash-attention","--partitions","2",
                    "--context-bucket-size","8","--sample-ratio","256","8","1",
                    "--sample-ratio","64","32","1","--csv",str(path/"s.csv"),
                    "--diagnostics",str(path/"d.json"),"--trace",str(path/"t.csv")]
            out = StringIO()
            with redirect_stdout(out):
                run(_parser().parse_args(opts))
            report = json.loads((path/"d.json").read_text())
            winner = json.loads(out.getvalue())["minimum_makespan_point"]
            with (path/"s.csv").open() as f:
                self.assertEqual(min(float(r["makespan"]) for r in csv.DictReader(f)),winner["makespan"])
            self.assertEqual(report["point"],winner)
            self.assertEqual(report["settings"]["batch"],2)
            self.assertEqual(report["settings"]["past_tokens"],[2,7])
            m = report["metrics"]
            self.assertEqual(m["token_stats"]["token_count"],4)
            self.assertEqual({(t["request_id"],t["token_index"]) for t in m["tokens"]},
                             {(0,2),(0,3),(0,4),(1,7)})
            with (path/"t.csv").open() as f:
                for row in csv.DictReader(f):
                    n = m["nodes"][row["name"]]
                    self.assertEqual(row["batch_group"],n["batch_group"])
                    self.assertEqual(json.loads(row["token_ranges"]),n["token_ranges"])
            with self.assertRaisesRegex(ValueError,"own query lengths"):
                run(_parser().parse_args(opts + ["--past-tokens","1"]))
