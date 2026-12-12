"""Execution and work-count checks for the selectable full-attention kernels."""
import unittest
from dataclasses import replace

from qwen_ratio_sim import (
    AttentionShape, ModelConfig, ResourceKind, ResourceModel, build_attention_graph,
    simulate,
)


class AttentionImplementationTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelConfig(hidden_size=8, num_q_heads=2, num_kv_heads=1,
                                 head_dim=4, intermediate_size=16)
        self.shape = AttentionShape(batch=1, query_tokens=4, kv_tokens=6, past_tokens=2,
                                    q_block=4, kv_block=2)
        self.hw = ResourceModel()

    def graph(self, impl=None, shape=None, model=None, hw=None):
        return build_attention_graph(model or self.model, replace(shape or self.shape, attention_impl=impl),
                                     hw or self.hw, "attention")

    @staticmethod
    def work(graph, stage):
        return sum(s.useful_work for s in graph if s.name.rsplit("/", 1)[-1] == stage)

    def test_online_two_pass_dependencies_and_integer_work_counts(self):
        for causal in (True, False):
            with self.subTest(causal=causal):
                model = replace(self.model, causal=causal)
                unfused, online, flash = (self.graph(impl, model=model) for impl in ("unfused", "online", "flash"))
                pairs = 3 + 4 + 5 + 6 if causal else 4 * 6
                for g in (unfused, online, flash):
                    self.assertEqual(self.work(g, "qk_matmul"), 2 * 2 * 4 * pairs)
                    self.assertEqual(self.work(g, "pv_matmul"), 2 * 2 * 4 * pairs)
                    self.assertEqual(self.work(g, "reciprocal"), 2 * 4)
                    self.assertGreater(simulate(g, self.hw).makespan, 0)
                self.assertEqual(self.work(online, "exp"), 2 * pairs)
                self.assertEqual(self.work(online, "final_exp"), 2 * pairs)
                self.assertEqual(self.work(online, "probability"), 2 * pairs)
                self.assertEqual(self.work(online, "output_update"), 0)
                self.assertGreater(self.work(flash, "output_update"), 0)
                self.assertEqual(self.work(unfused, "alpha"), 0)
                self.assertGreater(self.work(online, "alpha"), 0)
                pv = online.by_name["q0/attn/pv_matmul"]
                for lo in (0, 2, 4):
                    self.assertIn("q0/kv%d/probability" % lo, pv.deps)
                    self.assertIn("q0/attn/reciprocal", online.by_name["q0/kv%d/probability" % lo].deps)
                self.assertIn("q0/kv4/running_max", online.by_name["q0/kv0/final_subtract"].deps)

    def test_two_pass_honors_function_mapping(self):
        mapped = replace(self.hw, special_function_units={"exp": "cuda", "rcp": "cuda"})
        g = self.graph("online", hw=mapped)
        self.assertTrue(all(s.resource != ResourceKind.SFU for s in g))
        self.assertEqual(self.work(g, "final_exp"), 36)

    def test_legacy_flash_and_unfused_match_explicit_modes(self):
        self.assertEqual(self.graph(), self.graph("unfused"))
        self.assertEqual(self.graph(shape=replace(self.shape, flash_attention=True)), self.graph("flash"))

    def test_nonflash_split_k_and_conflicting_modes_are_rejected(self):
        for options in (dict(attention_impl="online", partitions=2),
                        dict(attention_impl="unfused", flash_attention=True),
                        dict(attention_impl="invalid")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                replace(self.shape, **options)
        graph = self.graph("flash", replace(self.shape, flash_attention=True, partitions=2))
        self.assertGreater(self.work(graph, "merge_exp"), 0)
