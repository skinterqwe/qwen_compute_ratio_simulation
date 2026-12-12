from dataclasses import replace
from math import isclose
import unittest

from qwen_ratio_sim import AttentionShape, ModelConfig, ResourceKind, ResourceModel, TileConfig
from qwen_ratio_sim.design_workload import compile_workload
from qwen_ratio_sim.model import TaskGraph
from qwen_ratio_sim.scheduler import analytical_lower_bound, simulate
from qwen_ratio_sim.serving import BatchLayout, _batch_layer, iteration, readout_graph, serve


class PhaseFourWorkloadTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelConfig(24,3,1,8,32,num_layers=7,qk_norm=True,rotary_dim=4,
                                 full_attention_interval=4,linear_num_key_heads=1,
                                 linear_num_value_heads=3,linear_key_head_dim=4,
                                 linear_value_head_dim=4,linear_conv_kernel_dim=3)
        self.hw = ResourceModel(tiles=TileConfig(4,4,4,3,2),slots={"tc":2,"cuda":3,"sfu":2})
        self.base = AttentionShape(1,5,5,include_mlp=True,linear_block=3,flash_attention=True)

    def test_closed_continuous_matches_original_full_requests_and_conserves_work(self):
        prompts = [2,7,5,3]
        opts = dict(mode="serving",prompts=prompts,output_tokens=3,request_count=8,concurrency=3,
                    chunk_size=3,vocab=64,linear_merge="phase",context_bucket_size=4)
        workload = compile_workload(self.model,self.hw,self.base,**opts)
        for hw in (self.hw, replace(self.hw,issue_interval=3., resident_limit=1),
                   replace(self.hw,slots={"tc":5,"cuda":2,"sfu":4},
                           budget_shares={"tc":.2,"cuda":.3,"sfu":.5})):
            measured = workload.evaluate(hw)
            lower = workload.evaluate(hw, analytical=True)
            trace, control = serve(self.model,hw,self.base,self.model.num_layers,64,prompts,3,8,3,3,
                                   "closed",1.,17,linear_merge="phase",context_bucket_size=4)
            fields = ["makespan", "prefill_ttft", "decode_mean_itl", "output_tokens_per_tick",
                      "requests_per_tick", "prefill_tokens_per_tick", "decode_tokens_per_tick"]
            for k in ResourceKind:
                fields.extend(k.value+suffix for suffix in
                              ("_useful_work","_allocated_work","_busy","_effective","_tile_efficiency"))
                self.assertTrue(isclose(measured[k.value+"_allocated_work"],
                                        hw.capacity(k)*measured["makespan"]*measured[k.value+"_busy"]))
            for key in fields:
                self.assertTrue(isclose(measured[key],control[key]), (key,measured[key],control[key]))
            for key in ("makespan","prefill_ttft","decode_mean_itl"):
                self.assertLessEqual(lower[key], measured[key]*(1+1e-10))
            self.assertGreaterEqual(lower["output_tokens_per_tick"],measured["output_tokens_per_tick"]*(1-1e-10))
            self.assertEqual(len(trace), measured["iterations"])
            self.assertLess(workload.compiled_stages, workload.expanded_stages)

    def test_fast_analytic_bounds_equal_full_layer_sum_including_readout(self):
        chunks = [(5,3),(5,3)]
        shape = replace(self.base, batch=2, query_tokens=5, past_tokens=3, kv_tokens=8)
        w = compile_workload(self.model,self.hw,shape,mode="prefill",vocab=64)
        merged = replace(shape, batch=1, query_tokens=10, past_tokens=0, kv_tokens=10)
        layout = BatchLayout.build(chunks,["prefill"]*2,"phase",0)
        block = [_batch_layer(self.model,self.hw,merged,chunks,i,layout) for i in range(7)]
        head, _ = readout_graph(self.model,self.hw,merged,2,64,layout,[True,True])
        for h in (self.hw,replace(self.hw,slots={"tc":7,"cuda":1,"sfu":5})):
            folded = w.evaluate(h,analytical=True)
            self.assertTrue(isclose(folded["makespan"],sum(analytical_lower_bound(g,h)[2] for g in block+[head])))
            full = w.evaluate(h)
            self.assertTrue(isclose(full["makespan"],sum(simulate(g,h).makespan for g in block+[head])))
            self.assertEqual(full["prefill_ttft"],full["makespan"])
            self.assertEqual((full["prompt_tokens"],full["decode_tokens"],full["output_tokens"]),(10,0,2))
            self.assertIsNone(full["decode_mean_itl"])

    def test_cached_decode_increments_context_and_replays_exact_readout(self):
        shape = replace(self.base,batch=2,query_tokens=1,kv_tokens=1)
        w = compile_workload(self.model,self.hw,shape,mode="decode",context=7,output_tokens=3,vocab=64)
        durations = [iteration(self.model,self.hw,shape,[(1,7+step)]*2,2,7,64)[0] for step in range(3)]
        row = w.evaluate(self.hw)
        self.assertTrue(isclose(row["makespan"],sum(durations)))
        self.assertTrue(isclose(row["first_decode_step"],durations[0]))
        self.assertTrue(isclose(row["decode_mean_itl"],sum(durations[1:])/2))
        self.assertTrue(isclose(row["decode_tpot"],sum(durations)/3))
        self.assertIsNone(row["prefill_ttft"])
        self.assertEqual((row["decode_tokens"],row["prompt_tokens"],row["output_tokens"]),(6,0,6))

    def test_attention_only_has_no_swiglu_or_readout_and_preserves_hybrid_period(self):
        sub = compile_workload(self.model,self.hw,replace(self.base,include_mlp=False),mode="prefill",vocab=64)
        full = compile_workload(self.model,self.hw,self.base,mode="prefill",vocab=64)
        names = {s.kernel for t in sub.templates for s in t.graph}
        self.assertTrue({"delta_recurrence","qk"} <= names)
        self.assertFalse({"gate_proj","silu","readout","down_proj"} & names)
        self.assertEqual(sorted(sub.repetitions.values()), [1,6])
        self.assertLess(sub.allocated[ResourceKind.TC],full.allocated[ResourceKind.TC])
        self.assertEqual(sub.evaluate(self.hw)["timing_scope"],"attention_path")

    def test_requires_recompile_for_mapping_or_tile_changes(self):
        w = compile_workload(self.model,self.hw,self.base,mode="prefill")
        for hw in (replace(self.hw,tiles=TileConfig(tc_m=3)),replace(self.hw,special_function_units={"exp":"cuda"})):
            with self.assertRaisesRegex(ValueError,"recompile"):
                w.evaluate(hw, analytical=True)
        with self.assertRaisesRegex(ValueError,"prompt"):
            compile_workload(self.model,self.hw,self.base, mode="serving", prompts=[])

    def test_optional_scale_budget_is_resolved_before_des_and_logged(self):
        source = replace(self.base,query_tokens=64,kv_tokens=64,q_block=1,kv_block=1,linear_block=1)
        raw = compile_workload(self.model,self.hw,source,mode="prefill")
        bounded = compile_workload(self.model,self.hw,source,mode="prefill",
                                   max_compiled_stages=1500,max_estimated_bytes=10_000_000)
        audit = bounded.scale_control
        self.assertGreater(len(audit["attempts"]), 1)
        self.assertTrue(audit["attempts"][0]["exceeded"])
        self.assertEqual(audit["attempts"][-1]["exceeded"], [])
        self.assertLessEqual(bounded.compiled_stages, audit["attempts"][-1]["estimated_stages"])
        self.assertLessEqual(audit["attempts"][-1]["estimated_stages"],1500)
        self.assertLessEqual(audit["attempts"][-1]["estimated_bytes"],10_000_000)
        self.assertLess(bounded.compiled_stages,raw.compiled_stages)
        same = compile_workload(self.model,self.hw,replace(source,**audit["effective"]),mode="prefill")
        self.assertEqual(bounded.evaluate(self.hw),same.evaluate(self.hw))

    def test_impossible_scale_limit_rejects_before_building_any_graph(self):
        from unittest.mock import patch
        huge = replace(self.base, query_tokens=10**8, kv_tokens=10**8)
        with patch("qwen_ratio_sim.design_workload._batch_layer") as build:
            with self.assertRaisesRegex(ValueError,"coarsest geometry"):
                compile_workload(self.model,self.hw,huge,mode="prefill",max_estimated_bytes=1024)
            build.assert_not_called()
