import unittest
from dataclasses import replace
from math import prod

from qwen_ratio_sim import AttentionShape, ModelConfig, ResourceKind, ResourceModel, TileConfig, build_attention_graph
from qwen_ratio_sim.operators import gemm_work_report


class GemmWorkTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelConfig(hidden_size=10, num_q_heads=2, num_kv_heads=1, head_dim=6,
                                 intermediate_size=13)
        self.hw = ResourceModel(tiles=TileConfig(tc_m=4, tc_n=8, tc_k=3))

    def check_geometry(self, graph):
        report = gemm_work_report(graph)
        stages = [s for s in graph if s.resource == ResourceKind.TC]
        self.assertEqual(set(report["stages"]), {s.name for s in stages})
        tile_count = 0
        for stage in stages:
            entry = report["stages"][stage.name]
            tile_count += entry["mma_tiles"]
            self.assertEqual(stage.allocated_work, 2 * entry["mma_tiles"] * prod(entry["tile_mnk"]))
            self.assertEqual(stage.parallelism, entry["output_tiles"])
            self.assertEqual(entry["output_tiles"], entry["copies"] * prod(entry["grid_mnk"][:2]))
        self.assertEqual(report["mma_tiles"], tile_count)
        return report

    def test_qk_and_pv_use_different_padded_pair_axes(self):
        # Three queries with 4 historical keys see 5 + 6 + 7 valid pairs per head.
        shape = AttentionShape(batch=2, query_tokens=3, kv_tokens=7, past_tokens=4)
        graph = build_attention_graph(self.model, shape, self.hw, "attention")
        result = self.check_geometry(graph)
        qk = result["stages"]["q0/attn/qk_matmul"]
        pv = result["stages"]["q0/attn/pv_matmul"]
        self.assertEqual(qk["shape_mnk"], (3, 7, 6))
        self.assertEqual(qk["grid_mnk"], (1, 1, 2))
        self.assertEqual(qk["padded_mnk"], (4, 8, 6))
        self.assertEqual(pv["padded_mnk"], (4, 8, 9))
        self.assertEqual(result["attention_pairs"]["qk"], {"useful": 4 * 18, "allocated": 4 * 4 * 8})
        self.assertEqual(result["attention_pairs"]["pv"], {"useful": 4 * 18, "allocated": 4 * 4 * 9})

    def test_mask_skip_and_two_pass_pv_keep_separate_tile_counts(self):
        hw = replace(self.hw, tiles=TileConfig(2, 2, 2, 4, 4))
        shape = AttentionShape(1, 8, 8)
        for impl, dispatched in (("unfused", 64), ("online", 48), ("flash", 48)):
            for partitions in ([1, 2] if impl == "flash" else [1]):
                with self.subTest(impl=impl, partitions=partitions):
                    graph = build_attention_graph(self.model, replace(shape, attention_impl=impl, partitions=partitions),
                                                  hw, "attention")
                    pairs = self.check_geometry(graph)["attention_pairs"]
                    for product in ("qk", "pv"):
                        self.assertEqual(pairs[product], {"useful": 2 * 36, "allocated": 2 * dispatched})

    def test_qkv_copies_and_padding_across_projection_fusion(self):
        shape = AttentionShape(1, 1, 1)
        hw = replace(self.hw, tiles=TileConfig(4, 16, 3))
        separate = build_attention_graph(self.model, shape, hw, "qkv")
        fused = build_attention_graph(self.model, replace(shape, fused_qkv=True), hw, "qkv")
        for graph, expected_tiles in ((separate, 12), (fused, 8)):
            report = self.check_geometry(graph)
            self.assertEqual(report["mma_tiles"], expected_tiles)
            self.assertEqual(report["attention_pairs"]["qk"], {"useful": 0, "allocated": 0})
            self.assertEqual(sum(s.useful_work for s in graph), 2 * 1 * 10 * 24)

    def test_decode_noncausal_and_serving_bucket_padding(self):
        from qwen_ratio_sim.serving import BatchLayout, _batch_layer
        chunks = [(1, 8), (2, 0)]
        layout = BatchLayout.build(chunks, ["decode", "prefill"], "all", 16)
        shape = AttentionShape(1, 3, 3)
        for causal, useful in ((True, (9 + 1 + 2) * 2), (False, (9 + 2 * 2) * 2)):
            model = replace(self.model, causal=causal)
            graph = _batch_layer(model, self.hw, shape, chunks, 0, layout)
            report = self.check_geometry(graph)
            self.assertEqual(report["attention_pairs"]["qk"]["useful"], useful)
            self.assertEqual(report["attention_pairs"]["pv"]["useful"], useful)
            # Two separate GEMMs (one per request), each with two query heads.
            self.assertEqual(report["attention_pairs"]["qk"]["allocated"], 2 * 2 * 4 * 16)
            self.assertEqual(report["attention_pairs"]["pv"]["allocated"], 2 * 2 * 4 * 9)
