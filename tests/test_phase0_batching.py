import unittest
from dataclasses import replace

from qwen_ratio_sim import AttentionShape, ModelConfig, ResourceKind, ResourceModel, TileConfig, simulate
from qwen_ratio_sim.operators import BlockBuilder
from qwen_ratio_sim.model import TaskGraph
from qwen_ratio_sim.serving import BatchLayout, _batch_layer, build_token_graph, iteration, serve


class BatchPolicyTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelConfig(16, 2, 1, 8, 32)
        self.hw = ResourceModel(tiles=TileConfig(1, 1, 1, 4, 4))
        self.chunks = [(2, 0), (1, 4)]
        self.shape = AttentionShape(1, 3, 3, include_mlp=True)

    def graph(self, width=0, shape=None, model=None, hw=None, policy="all"):
        layout = BatchLayout.build(self.chunks, ["prefill", "decode"], policy, width)
        return _batch_layer(model or self.model, hw or self.hw, shape or self.shape, self.chunks, 0, layout)

    def test_independent_projection_and_attention_groups(self):
        hw = replace(self.hw, tiles=TileConfig(4, 1, 1, 4, 4))
        for width in (0, 4, 8):
            for policy, physical_rows in (("all", 4), ("phase", 8), ("request", 8)):
                graph = self.graph(width, hw=hw, policy=policy)
                for name, n, k in (("q_proj",16,16), ("output_proj",16,16), ("up",32,16), ("down_proj",16,32)):
                    stages = [s for s in graph if s.name.endswith("/" + name)]
                    self.assertEqual(sum(s.allocated_work for s in stages), physical_rows * 2*n*k)
                    self.assertEqual(sum(s.useful_work for s in stages), 3 * 2*n*k)
                if width == 8:
                    self.assertTrue(any(s.name.startswith("bucket") for s in graph))

    def test_token_block_controls_each_linear_gemm_and_readout_padding(self):
        hw = replace(self.hw, tiles=TileConfig(16, 1, 1, 4, 4))
        chunks = [(3, 0), (1, 8), (1, 3)]
        durations = []
        for width, rows in ((1, [1] * 5), (5, [5])):
            shape = replace(self.shape, query_tokens=5, kv_tokens=5, linear_block=width)
            graph = _batch_layer(self.model, hw, shape, chunks, 0)
            for name, n, k in (("q_proj",16,16), ("output_proj",16,16), ("gate",32,16), ("down_proj",16,32)):
                stages = [s for s in graph if s.name.endswith("/" + name)]
                self.assertEqual([s.useful_work for s in stages], [r * 2*n*k for r in rows])
                self.assertEqual(sum(s.allocated_work for s in stages), len(rows) * 16 * 2*n*k)
            elapsed, busy = iteration(self.model, hw, shape, chunks, 3, 1, 32)
            _, trunk_busy = iteration(self.model, hw, shape, chunks, 0, 1, 32)
            head_work = (busy[ResourceKind.TC] - trunk_busy[ResourceKind.TC]) * hw.slot_capacity(ResourceKind.TC)
            self.assertAlmostEqual(head_work, (3 if width == 1 else 1) * 16 * 2 * 16 * 32)
            durations.append(elapsed)
        self.assertGreater(durations[0], durations[1])

    def test_block_crossing_request_boundary_releases_only_covered_rows(self):
        chunks = [(3,0), (3,0)]
        shape = replace(self.shape, query_tokens=6, kv_tokens=6, q_block=1, kv_block=1,
                        linear_block=4, flash_attention=True)
        g = _batch_layer(self.model, self.hw, shape, chunks, 0).by_name
        self.assertEqual(g["request1/q0/kv0/qk_matmul"].deps, ("q0/q_rope", "q0/k_rope"))
        self.assertEqual(g["request1/q1/kv0/qk_matmul"].deps, ("q4/q_rope", "q0/k_rope"))
        self.assertEqual(g["request1/q1/kv1/qk_matmul"].deps, ("q4/q_rope", "q4/k_rope"))
        self.assertEqual(set(g["q0/output_proj"].deps),
                         {f"request0/q{i}/attn/normalize_output" for i in range(3)}
                         | {"request1/q0/attn/normalize_output"})
        self.assertEqual(g["q4/output_proj"].deps, ("request1/q1/attn/normalize_output",
                                                   "request1/q2/attn/normalize_output"))
        hybrid = replace(self.model, full_attention_interval=4, linear_num_key_heads=1,
                         linear_num_value_heads=2, linear_key_head_dim=4, linear_value_head_dim=4,
                         linear_conv_kernel_dim=3)
        g = _batch_layer(hybrid, self.hw, shape, chunks, 0).by_name
        self.assertEqual(g["request1/q1/delta/causal_conv"].deps, ("q0/qkv_proj", "q4/qkv_proj"))
        self.assertIn("request1/q0/delta/state_0", g["request1/q1/delta/state_1"].deps)
        self.assertFalse(any(dep.startswith("request0/") for dep in g["request1/q0/delta/state_0"].deps))

    def test_masked_padding_for_each_full_attention_kernel(self):
        # Real spans are 2 and 5, in the same width-eight bucket. Dense scans the
        # full span. The streamed kernels skip the fully masked second KV block.
        for impl, padded_pairs in (("unfused",15), ("online",13), ("flash",13)):
            shape = replace(self.shape, attention_impl=impl)
            for causal, useful_pairs in ((True,8), (False,9)):
                graph = self.graph(8, shape=shape, model=replace(self.model, causal=causal))
                private_scores = [s for s in graph if s.name.endswith("/qk_matmul")]
                private_pv = [s for s in graph if s.name.endswith("/pv_matmul")]
                for product in (private_scores, private_pv):
                    self.assertEqual(sum(s.useful_work for s in product), 2*8*2*useful_pairs)
                    self.assertEqual(sum(s.allocated_work for s in product), 2*8*2*padded_pairs)
                self.assertGreater(simulate(graph, self.hw).makespan, 0)

    def test_bucket_tail_counts_follow_actual_query_blocks(self):
        # Contexts 2 and 5 share one bucket. Only the first KV tile of the
        # shorter request executes in the streamed kernels (KV block is 4).
        for impl, physical, pairs, extra in (("unfused", [5,5], 15, 6),
                                             ("online", [4,5], 13, 4), ("flash", [4,5], 13, 4)):
            shape = replace(self.shape, attention_impl=impl)
            graph, metadata = build_token_graph(self.model,self.hw,shape,self.chunks,
                                               ["prefill","decode"],0,context_bucket_size=8)
            group = next(g for g in metadata["batch_groups"] if g["kind"]=="attention")
            self.assertEqual(group["physical_rows_per_request"],physical)
            self.assertEqual(group["allocated_rows"],sum(physical))
            self.assertEqual(group["nominal_allocated_rows"],10)
            self.assertEqual(group["bucket_padding_pairs_per_head"],extra)
            self.assertEqual(group["useful_query_key_pairs_per_head"],8)
            self.assertEqual(group["executed_query_key_pairs_per_head"],pairs)
            qk = [s.gemm_metadata for s in graph if s.kernel=="qk"]
            self.assertEqual(sum(q.shape_mnk[0]*q.shape_mnk[1] for q in qk),pairs)

    def test_serving_reports_nominal_and_executed_padding_separately(self):
        for impl in ("unfused","online","flash"):
            shape = replace(self.shape,attention_impl=impl,kv_block=1)
            trace,_ = serve(self.model,self.hw,shape,1,32,[1,4],3,2,2,2,"closed",1.,19,
                            context_bucket_size=8)
            mixed = next(it for it in trace if it["decode_requests"] and it["prefill_requests"])
            self.assertGreater(mixed["attention_nominal_kv_padding_tokens"],0)
            if impl == "unfused":
                self.assertEqual(mixed["attention_kv_padding_tokens"], mixed["attention_nominal_kv_padding_tokens"])
            else:
                self.assertEqual(mixed["attention_kv_padding_tokens"],0)
                self.assertEqual(mixed["attention_bucket_padding_pairs_per_head"],0)

    def test_recurrent_layer_bypasses_context_padding(self):
        model = replace(self.model, full_attention_interval=4, linear_num_key_heads=1,
                        linear_num_value_heads=2, linear_key_head_dim=4, linear_value_head_dim=4,
                        linear_conv_kernel_dim=2)
        self.assertEqual(self.graph(model=model), self.graph(8, model=model))
        for s in self.graph(8, model=model):
            if s.name.startswith("request1/"):
                self.assertTrue(all(not dep.startswith("request0/") for dep in s.deps))

    def test_batch_trace_matches_request_phases_and_padding(self):
        options = (self.model,self.hw,self.shape,1,32,[1,1,4],3,3,3,2,"closed",1.,17)
        traces = {}
        for policy in ("all", "phase", "request"):
            trace, row = serve(*options, linear_merge=policy, context_bucket_size=8)
            chosen = next(b for b in trace if b["decode_requests"] == 2 and b["prefill_requests"] == 1)
            self.assertEqual(chosen["attention_bucket_requests"], [[0,1,2]])
            self.assertEqual(chosen["attention_bucket_kv"], [4])
            self.assertEqual(chosen["attention_kv_padding_tokens"], 4)
            traces[policy] = chosen
        self.assertEqual(traces["all"]["linear_group_rows"], [4])
        self.assertEqual(traces["phase"]["linear_group_rows"], [2,2])
        self.assertEqual(traces["request"]["linear_group_rows"], [1,1,2])
        self.assertEqual(traces["phase"]["readout_group_rows"], [2,1])

    def test_shared_issue_across_layer_types_readout_and_iterations(self):
        hw = replace(self.hw, issue_interval=100000)
        model = replace(self.model, full_attention_interval=3, linear_num_key_heads=1,
                        linear_num_value_heads=2, linear_key_head_dim=4, linear_value_head_dim=4,
                        linear_conv_kernel_dim=2)
        layout = BatchLayout.build(self.chunks, ["prefill", "decode"], "phase", 8)
        for layers in (3,4):
            total, busy = iteration(model,hw,self.shape,self.chunks,2,layers,32,layout,[True,True])
            actual = delay = 0.
            occupied = dict.fromkeys(ResourceKind, 0.)
            head = BlockBuilder(model,self.shape,hw)
            for i in range(2):
                head.prefix = f"group{i}/"
                head.readout(1,32)
            graphs = [_batch_layer(model,hw,self.shape,self.chunks,index,layout) for index in range(layers)]
            for graph in graphs+[TaskGraph(tuple(head.stages))]:
                result = simulate(graph, hw, issue_available_at=delay)
                delay = max(0.,result.issue_available_at-result.makespan)
                actual += result.makespan
                for k in occupied:
                    occupied[k] += result.busy_slot_time[k]
            self.assertAlmostEqual(total, actual)
            for k in occupied:
                self.assertAlmostEqual(occupied[k],busy[k])
        # A single-token request is repeated. A closed-loop client reuses the
        # same issue port immediately, while sparse Poisson arrivals let it cool.
        options = (model,hw,self.shape,1,32,[1],1,2,1,1)
        immediate,_ = serve(*options,"closed",1.,17)
        delayed,_ = serve(*options,"open",1e-10,17)
        first = immediate[0]["end"]
        self.assertGreater(immediate[1]["end"]-immediate[1]["start"], first)
        self.assertAlmostEqual(delayed[1]["end"]-delayed[1]["start"], first, places=4)

    def test_invalid_options(self):
        for policy,width in (("bogus",0),("all",-1),("all",.5)):
            with self.assertRaises(ValueError):
                BatchLayout.build(self.chunks,["prefill","decode"],policy,width)
