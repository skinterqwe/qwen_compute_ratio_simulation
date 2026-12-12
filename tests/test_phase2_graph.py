from dataclasses import replace
import unittest

from qwen_ratio_sim import AttentionShape, ModelConfig, ResourceKind, ResourceModel, TileConfig, simulate
from qwen_ratio_sim.serving import BatchLayout, _batch_layer, build_token_graph


class PhaseTwoGraphTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelConfig(16, 2, 1, 8, 32, num_layers=4, rotary_dim=4, qk_norm=True,
                                 full_attention_interval=4, linear_num_key_heads=1,
                                 linear_num_value_heads=2, linear_key_head_dim=4,
                                 linear_value_head_dim=4, linear_conv_kernel_dim=3)
        self.hw = ResourceModel(tiles=TileConfig(4, 4, 4, 1, 2))
        self.shape = AttentionShape(1, 5, 5, q_block=1, kv_block=2, linear_block=3,
                                    flash_attention=True)
        self.chunks = [(2, 5), (3, 0)]
        self.phases = ["prefill", "prefill"]

    def test_owners_and_dependencies_for_non_aligned_packed_requests(self):
        g, m = build_token_graph(self.model, self.hw, replace(self.shape, kv_block=1), self.chunks, self.phases, 3)
        self.assertEqual(len(g.stages), len(m["nodes"]))
        nodes = m["nodes"]
        self.assertEqual(nodes["q0/q_proj"]["token_ranges"], [(0, 5, 7), (1, 0, 1)])
        self.assertEqual(nodes["q3/q_proj"]["token_ranges"], [(1, 1, 3)])
        self.assertEqual(nodes["request1/q0/kv0/qk_matmul"]["deps"], ("q0/q_rope","q0/k_rope"))
        self.assertEqual(nodes["request1/q1/kv0/qk_matmul"]["deps"], ("q3/q_rope","q0/k_rope"))
        self.assertEqual(m["terminal_nodes"], {(0,5): "q0/attention_residual",
                                              (0,6): "q0/attention_residual",
                                              (1,0): "q0/attention_residual",
                                              (1,1): "q3/attention_residual",
                                              (1,2): "q3/attention_residual"})
        self.assertEqual(m["batch_groups"][0]["allocated_rows"], 8)
        self.assertEqual(m["batch_groups"][0]["padding_ratio"], 3/8)
        for stage in g:
            self.assertEqual(nodes[stage.name]["deps"], stage.deps)
            self.assertIn(nodes[stage.name]["batch_group"], {b["batch_group"] for b in m["batch_groups"]})

    def test_annotated_dag_matches_serving_builder(self):
        chunks = [(2,5), (1,8)]
        shape = replace(self.shape, query_tokens=3, kv_tokens=3, include_mlp=True)
        for layer in (0,3):
            for policy in ("all","phase","request"):
                for bucket in (0,12):
                    with self.subTest(layer=layer, policy=policy, bucket=bucket):
                        g, metadata = build_token_graph(self.model,self.hw,shape,chunks,
                                                        ["prefill","decode"],layer,policy,bucket)
                        original = _batch_layer(self.model,self.hw,shape,chunks,layer,
                                                BatchLayout.build(chunks,["prefill","decode"],policy,bucket))
                        self.assertEqual(g,original)
                        self.assertTrue(all(n.endswith("/mlp_residual") for n in metadata["terminal_nodes"].values()))
                        self.assertGreater(simulate(g,self.hw).makespan,0)

    def test_decode_partitions_and_padded_tail_tiles(self):
        chunks = [(1,4), (1,6)]
        hybrid = replace(self.shape, partitions=3)
        g, m = build_token_graph(self.model,self.hw,hybrid,chunks,["decode","decode"],3,"request",8)
        nodes = m["nodes"]
        qks = [n for name,n in nodes.items() if name.startswith("request0") and n["kernel"]=="qk"]
        self.assertEqual([n["tile"]["partition"] for n in qks], [0,1,2])
        self.assertEqual([(n["tile"]["kv_start"], n["tile"]["kv_stop"], n["tile"]["kv_physical_stop"])
                          for n in qks], [(0,2,2), (2,4,4), (4,5,6)])
        self.assertTrue(all(n["token_ranges"]==[(0,4,5)] for n in qks))
        self.assertEqual(sum(n["tile"]["gemm"]["useful_pairs"] for n in qks), 2 * 5)
        self.assertEqual(m["batch_groups"][-1]["padding_ratio"], 1/13)
        self.assertEqual(m["batch_groups"][-1]["physical_rows_per_request"], [6, 7])
        self.assertEqual(m["batch_groups"][-1]["nominal_allocated_rows"], 14)
        merge = nodes["request0/q0/attn/merge_output"]
        self.assertTrue(merge["is_split_k_merge"])
        self.assertEqual(merge["tile"]["partitions"], 3)

    def test_linear_state_rows_and_dependency_across_query_tiles(self):
        g,m = build_token_graph(self.model,self.hw,replace(self.shape,q_block=2),self.chunks,self.phases,0)
        nodes = m["nodes"]
        self.assertEqual(nodes["request1/q2/delta/state_2"]["token_ranges"],[(1,2,3)])
        self.assertEqual(nodes["request0/q0/delta/state_1"]["token_ranges"],[(0,6,7)])
        self.assertIn("request1/q0/delta/state_1",nodes["request1/q2/delta/state_2"]["deps"])
        self.assertEqual(nodes["request1/q2/delta/state_2"]["output_state"],"recurrent_state")
        self.assertFalse(any(n["is_split_k_merge"] for n in nodes.values()))

    def test_reject_invalid_request_phase_and_shapes(self):
        for chunks,phases in (([],[]), ([(2,4)],["decode"]), ([(1,-1)],["prefill"]),
                              ([(0,3)],["prefill"]), ([(2,3)],[]), ([(1,0)],["bad"])):
            with self.subTest(chunks=chunks,phases=phases), self.assertRaises(ValueError):
                build_token_graph(self.model,self.hw,self.shape,chunks,phases)
