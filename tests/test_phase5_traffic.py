"""HBM byte accounting uses logical tensor rows; SM tile padding is compute-only."""
from dataclasses import replace
import unittest

from qwen_ratio_sim import AttentionShape, ModelConfig, ResourceModel, TileConfig
from qwen_ratio_sim.serving import BatchLayout, _batch_layer, readout_graph
from qwen_ratio_sim.traffic import BYTE_KINDS, traffic_for_template


class TrafficTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelConfig(hidden_size=16, num_q_heads=4, num_kv_heads=2, head_dim=4,
                                 intermediate_size=32, num_layers=4, full_attention_interval=4,
                                 linear_num_key_heads=1, linear_num_value_heads=2,
                                 linear_key_head_dim=4, linear_value_head_dim=8,
                                 linear_conv_kernel_dim=4, qk_norm=True, rotary_dim=2)
        self.hw = ResourceModel(tiles=TileConfig(16,16,16,2,2))
        self.shape = AttentionShape(1,1,1,include_mlp=True, flash_attention=True,linear_block=2)

    def traffic(self, chunks, layer=3, policy="all", bucket=0, vocab=None,
                model=None, storage="bf16", emits=None, **options):
        model = model or self.model
        phases = ["decode" if n == 1 and p else "prefill" for n, p in chunks]
        rows = sum(n for n, p in chunks)
        shape = replace(self.shape,query_tokens=rows,kv_tokens=rows,**options)
        layout = BatchLayout.build(chunks,phases,policy,bucket)
        if vocab is None:
            graph = _batch_layer(model,self.hw,shape,chunks,layer,layout)
        else:
            graph, _ = readout_graph(model,self.hw,shape,sum(emits),vocab,layout,emits)
        report = traffic_for_template(model,shape,self.hw,chunks,layout,layer,graph=graph,
                                      vocab=vocab,emit=emits,dtype=storage)
        by_name = {s:i for i, kernel in enumerate(report.kernels) for s in kernel.stage_names}
        self.assertEqual(len(by_name), sum(len(k.stage_names) for k in report.kernels))
        self.assertEqual(set(by_name), set(graph.by_name))
        for s in graph:
            for dep in s.deps:
                self.assertLessEqual(by_name[dep], by_name[s.name])
        self.assertEqual(report.total_bytes,sum(k.total_bytes for k in report.kernels))
        self.assertEqual(report.total_bytes,sum(report.bytes.values()))
        self.assertEqual(set(report.bytes),set(BYTE_KINDS))
        self.assertTrue(all(type(x)==int and x>=0 for x in report.bytes.values()))
        self.assertEqual(report.syncs,1)
        return report

    def test_linear_and_mlp_weight_streaming_respects_group_reuse(self):
        chunks = [(5,0),(1,10)]
        merged = self.traffic(chunks)
        separate = self.traffic(chunks,policy="phase")
        # Full layer Q+gate width 32, K,V widths 8; O=16->16, gate/up/down=16x32.
        dense_matrices = 16*(32+8+8) + 16*16 + 3*16*32
        norm_scales = 16 + 2*4 + 16
        self.assertEqual(merged.bytes["weights"],(dense_matrices+norm_scales)*2)
        self.assertEqual(separate.bytes["weights"],merged.bytes["weights"]*2)
        self.assertEqual(self.traffic(chunks,linear_block=1).bytes, merged.bytes)
        attention_only = self.traffic(chunks,include_mlp=False)
        self.assertEqual(merged.bytes["weights"]-attention_only.bytes["weights"],(3*16*32+16)*2)

    def test_full_kv_uses_gqa_heads_and_visible_tiles(self):
        # 5 prefill queries in 3 blocks: visit 2,4,5 keys (last real key, no out-of-bounds load).
        flash = self.traffic([(5,0)])
        self.assertEqual(flash.bytes["kv_read"],(2+4+5)*2*2*4*2)
        self.assertEqual(flash.bytes["kv_write"],5*2*2*4*2)
        self.assertEqual(flash.bytes["intermediates"],0)
        dense = self.traffic([(5,0)],flash_attention=False)
        self.assertEqual(dense.bytes["kv_read"],3*5*2*2*4*2)
        self.assertEqual(dense.bytes["intermediates"],4*5*5*(4+4+2+2))

    def test_ragged_kv_bucket_and_second_online_pass(self):
        chunks = [(1,2),(1,4)]
        dense = self.traffic(chunks,flash_attention=False,bucket=8)
        self.assertEqual(dense.bytes["kv_read"],2*5*2*2*4*2)
        online = self.traffic(chunks,flash_attention=False,attention_impl="online",bucket=8)
        self.assertEqual(online.bytes["kv_read"],(4+5)*2*2*4*2)
        self.assertEqual(online.bytes["intermediates"],(4+5)*4*(4+8+2+2))
        independent = self.traffic(chunks,bucket=0)
        self.assertEqual(independent.bytes["kv_read"],(3+5)*2*2*4*2)

    def test_recurrent_fp32_state_and_conv_cache(self):
        first = self.traffic([(1,0)],layer=0)
        cached = self.traffic([(1,128)],layer=0)
        self.assertEqual(first.bytes["recurrent_state"],2*4*8*4)
        self.assertEqual(cached.bytes["recurrent_state"],2*first.bytes["recurrent_state"])
        self.assertEqual(first.bytes["conv_state"],(2*1*4+2*8)*2)
        self.assertEqual(cached.bytes["conv_state"],2*3*(2*1*4+2*8)*2)
        fp8 = self.traffic([(1,128)],layer=0,storage="fp8")
        self.assertEqual(fp8.bytes["recurrent_state"],cached.bytes["recurrent_state"])
        self.assertEqual(fp8.bytes["conv_state"]*2,cached.bytes["conv_state"])
        self.assertEqual(cached.bytes["kv_read"] + cached.bytes["kv_write"],0)

    def test_split_partials_logits_and_launches(self):
        single = self.traffic([(1,8)])
        split = self.traffic([(1,8)],partitions=3)
        self.assertEqual(split.bytes["intermediates"],2*4*3*(4+2)*4)
        self.assertEqual(split.bytes["kv_read"],single.bytes["kv_read"])
        self.assertEqual(split.launches,single.launches+1)
        readout = self.traffic([(2,0),(1,6)],vocab=11,emits=(True,False))
        self.assertEqual(readout.bytes["weights"],(16+16*11)*2)
        self.assertEqual(readout.bytes["activations"],(2*16+16)*2 + 2*11*4 + 8)
        self.assertEqual(readout.launches,3)

    def test_optional_projection_layouts_are_topological(self):
        for layer in (0,3):
            for fmt in ("fused", "separate", "native"):
                for impl in ("flash", "online", "unfused"):
                    self.traffic([(3,2),(1,5)], layer=layer,policy="request",bucket=16,
                                 model=replace(self.model,qkv_bias=True),qkv_layout=fmt,
                                 materialize_qkv_split=fmt=="fused",
                                 flash_attention=impl=="flash",attention_impl=impl)
