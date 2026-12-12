import unittest
from dataclasses import replace

from qwen_ratio_sim import (
    AttentionShape, ModelConfig, ResourceKind, ResourceModel, build_attention_graph, summarize_graph,
)


class Qwen38ArchitectureTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelConfig(
            hidden_size=32, intermediate_size=64, num_q_heads=4, num_kv_heads=2, head_dim=8,
            num_layers=64, qk_norm=True, rotary_dim=2, full_attention_interval=4,
            linear_num_key_heads=2, linear_num_value_heads=6, linear_key_head_dim=4,
            linear_value_head_dim=8, linear_conv_kernel_dim=4,
        )
        self.resources = ResourceModel()
        self.shape = AttentionShape(1, 4, 4, q_block=2, linear_block=2, include_mlp=True)

    def graph(self, index, scope='block', shape=None):
        return build_attention_graph(self.model, shape or self.shape, self.resources, scope, layer_index=index)

    def test_64_layer_schedule_and_both_qkv_widths(self):
        linear = self.graph(0, 'qkv')
        self.assertEqual(summarize_graph(linear)[ResourceKind.TC].useful, 2 * 4 * 32 * (16 + 48 + 48 + 12))
        full = self.graph(3, 'qkv')
        self.assertEqual(summarize_graph(full)[ResourceKind.TC].useful, 2 * 4 * 32 * (64 + 16 + 16))
        for index in range(64):
            self.assertEqual(self.graph(index, 'qkv'), full if index % 4 == 3 else linear)

    def test_linear_state_dependencies_and_convolution(self):
        graph = self.graph(0)
        # Per value head: 32 state entries, 8 output columns.
        # State update: 32 decay MUL + 32 prediction dot terms +
        # 8 SUB + 8 MUL + 32 outer-product FFMA. Readout: 32 dot terms.
        self.assertEqual(graph.by_name['q0/delta/state_0'].useful_work, 6 * (32 + 32 + 8 + 8 + 32))
        self.assertEqual(graph.by_name['q0/delta/read_0'].useful_work, 6 * 32)
        self.assertEqual(graph.by_name['q0/delta/qk_l2'].useful_work, 2 * 2 * 2 * (4 + 1))
        self.assertEqual(graph.by_name['q0/delta/qk_l2'].parallelism, 2 * 2 * 2)
        self.assertEqual(graph.by_name['q0/delta/normalize_and_scale'].useful_work, 3 * 2 * 2 * 4)
        self.assertIn('q0/delta/state_1', graph.by_name['q2/delta/state_2'].deps)
        self.assertIn('q0/qkv_proj', graph.by_name['q2/delta/causal_conv'].deps)
        conv = graph.by_name['q0/delta/causal_conv']
        self.assertEqual(conv.useful_work, (16 + 48) * (1 + 2))
        self.assertEqual(conv.allocated_work, (16 + 48) * 2 * 4)
        self.assertEqual(graph.by_name['q2/output_proj'].useful_work, 2 * 2 * 48 * 32)

    def test_linear_decode_reuses_state_independent_of_context(self):
        short = AttentionShape(1, 1, 65, past_tokens=64)
        long = replace(short, kv_tokens=4097, past_tokens=4096)
        self.assertEqual(self.graph(0, 'attention', short), self.graph(0, 'attention', long))
        self.assertGreater(summarize_graph(self.graph(3, 'attention', long))[ResourceKind.TC].useful,
                           summarize_graph(self.graph(3, 'attention', short))[ResourceKind.TC].useful)

    def test_full_gate_projection_norm_rope_and_element_count(self):
        graph = self.graph(3)
        self.assertEqual(graph.by_name['q0/q_proj'].useful_work, 2 * 2 * 32 * (2 * 4 * 8))
        self.assertEqual(graph.by_name['q0/q_norm.rsqrt'].useful_work, 2 * 4)
        self.assertEqual(graph.by_name['q0/q_norm.reduce'].useful_work, 2 * 4 * (8 + 1))
        self.assertEqual(graph.by_name['q0/q_norm.scale'].useful_work, 2 * 2 * 4 * 8)
        self.assertEqual(graph.by_name['q0/q_rope'].useful_work, 2 * 2 * 4 * 2)
        self.assertEqual(graph.by_name['q0/attention_residual'].useful_work, 2 * 32)
        self.assertEqual(graph.by_name['q0/silu_gate'].useful_work, 2 * 2 * 64)
        self.assertEqual(graph.by_name['q0/attn/output_gate.exp'].useful_work, 2 * 4 * 8)
        self.assertIn('q0/attn/gated_output', graph.by_name['q0/output_proj'].deps)
