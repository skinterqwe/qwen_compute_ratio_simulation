import unittest
from dataclasses import replace

from qwen_ratio_sim.model import AttentionShape, ModelConfig, ResourceKind, ResourceModel, TileConfig
from qwen_ratio_sim.operators import build_attention_graph, summarize_graph
from qwen_ratio_sim.scheduler import simulate


class FunctionMappingTests(unittest.TestCase):
    def setUp(self):
        self.hw = ResourceModel()
        self.model = ModelConfig(32, 4, 2, 8, 64, qk_norm=True, rotary_dim=4, full_attention_interval=4,
                                 linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=4,
                                 linear_value_head_dim=8, linear_conv_kernel_dim=4)
        self.shape = AttentionShape(1, 3, 11, past_tokens=8, q_block=3, kv_block=2, flash_attention=True,
                                    partitions=2, include_mlp=True, rope_realtime=True)

    def graph(self, layer, resources, **changes):
        return build_attention_graph(self.model, replace(self.shape, **changes), resources, layer_index=layer)

    def move_to_cuda(self, *names):
        units = dict(self.hw.special_function_units)
        units.update(dict.fromkeys(names, ResourceKind.CUDA))
        return replace(self.hw, special_function_units=units)

    def test_all_special_functions_move_to_cuda_and_simulate_without_sfu(self):
        moved = replace(self.move_to_cuda("exp", "rcp", "rsqrt", "sin", "cos", "log1p"),
                        budget_shares={"tc": .6, "cuda": .4, "sfu": 0})
        for layer, flash in ((0, False), (3, False), (3, True)):
            kwargs = dict(flash_attention=flash, partitions=2 if flash else 1)
            with self.subTest(layer=layer, flash=flash):
                before = summarize_graph(self.graph(layer, self.hw, **kwargs))
                graph = self.graph(layer, moved, **kwargs)
                after = summarize_graph(graph)
                self.assertEqual(before[ResourceKind.TC], after[ResourceKind.TC])
                self.assertGreater(before[ResourceKind.SFU].useful, 0)
                self.assertEqual(after[ResourceKind.SFU].allocated, 0)
                self.assertEqual(after[ResourceKind.CUDA].useful,
                                 before[ResourceKind.CUDA].useful + before[ResourceKind.SFU].useful)
                self.assertEqual(simulate(graph, moved).average_occupancy[ResourceKind.SFU], 0)

    def test_exp_mapping_covers_attention_merge_and_mlp(self):
        graph = self.graph(3, self.move_to_cuda("exp"))
        for suffix in ("/exp", "/alpha", "/merge_exp", "/output_gate.exp", "/silu_exp"):
            stages = [s for s in graph if s.name.endswith(suffix)]
            self.assertTrue(stages, suffix)
            self.assertTrue(all(s.resource == ResourceKind.CUDA for s in stages), suffix)
        self.assertEqual(graph.by_name["q0/attn/reciprocal"].resource, ResourceKind.SFU)
        self.assertEqual(graph.by_name["q0/mlp_norm.rsqrt"].resource, ResourceKind.SFU)

    def test_norm_and_reciprocal_are_independent(self):
        for name in ("rcp", "rsqrt"):
            with self.subTest(name=name):
                graph = self.graph(3, self.move_to_cuda(name))
                norm = ResourceKind.CUDA if name == "rsqrt" else ResourceKind.SFU
                reciprocal = ResourceKind.CUDA if name == "rcp" else ResourceKind.SFU
                for stage in ("input_norm.rsqrt", "q_norm.rsqrt", "k_norm.rsqrt", "mlp_norm.rsqrt"):
                    self.assertEqual(graph.by_name["q0/" + stage].resource, norm)
                for stage in ("attn/reciprocal", "attn/output_gate.rcp", "silu_reciprocal"):
                    self.assertEqual(graph.by_name["q0/" + stage].resource, reciprocal)
                self.assertEqual(graph.by_name["q0/attn/merge_exp"].resource, ResourceKind.SFU)

    def test_mixed_rope_units_share_angles_and_use_their_own_vector_widths(self):
        moved = replace(self.move_to_cuda("sin"), tiles=TileConfig(cuda_vector=4, sfu_vector=16))
        graph = self.graph(3, moved)
        sin, cos = (graph.by_name["q0/" + op] for op in ("sin", "cos"))
        self.assertEqual((sin.resource, sin.useful_work, sin.allocated_work), (ResourceKind.CUDA, 6, 8))
        self.assertEqual((cos.resource, cos.useful_work, cos.allocated_work), (ResourceKind.SFU, 6, 16))
        for part in ("q", "k"):
            self.assertTrue({sin.name, cos.name}.issubset(graph.by_name["q0/" + part + "_rope"].deps))
        self.assertEqual(self.graph(3, moved, reuse_rope_angles=False).by_name["q0/sin"].useful_work, 36)
        self.assertNotIn("q0/sin", self.graph(3, moved, rope_realtime=False).by_name)

    def test_mixed_softplus_units_respect_data_dependency(self):
        for cuda_op, remaining in (("log1p", "exp"), ("exp", "log1p")):
            with self.subTest(cuda_op=cuda_op):
                graph = self.graph(0, self.move_to_cuda(cuda_op))
                self.assertEqual(graph.by_name["q0/delta/softplus." + cuda_op].resource, ResourceKind.CUDA)
                self.assertEqual(graph.by_name["q0/delta/softplus." + remaining].resource, ResourceKind.SFU)
                self.assertEqual(graph.by_name["q0/delta/softplus.log1p"].deps, ("q0/delta/softplus.exp",))
                self.assertEqual(graph.by_name["q0/delta/log_decay"].deps, ("q0/delta/softplus.log1p",))
