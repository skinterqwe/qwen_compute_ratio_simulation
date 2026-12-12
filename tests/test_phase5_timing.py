from dataclasses import replace
from math import inf, isclose
from types import SimpleNamespace
import unittest

from qwen_ratio_sim.design_workload import DesignWorkload, _Iteration, _Template, compile_workload
from qwen_ratio_sim.model import AttentionShape, ModelConfig, ResourceKind, ResourceModel, Stage, TaskGraph
from qwen_ratio_sim.physical_timing import compile_kernels, evaluate_physical
from qwen_ratio_sim.scheduler import simulate

TC, CUDA, SFU = ResourceKind


def traffic_group(name, names, byte_count, launches=1, syncs=0):
    return SimpleNamespace(name=name, stage_names=names, total_bytes=byte_count, bytes={"weights":byte_count},
                           launches=launches, syncs=syncs)


def physical_template(stages, *kernels):
    graph = TaskGraph(tuple(stages))
    t = _Template(graph)
    t.physical_kernels = compile_kernels(graph, SimpleNamespace(kernels=kernels))
    return t


class PhysicalTimingTests(unittest.TestCase):
    def setUp(self):
        self.hw = ResourceModel(total_budget=4, budget_shares={TC:.5, CUDA:.25, SFU:.25},
                                slots=dict.fromkeys(ResourceKind,1))
        self.graph = physical_template((Stage("matmul",TC,10,12), Stage("norm",SFU,2,2,("matmul",))),
                                       traffic_group("projection",["matmul"],2),
                                       traffic_group("norm",["norm"],10,syncs=1))
        self.work = DesignWorkload((_Iteration((0,),1,0),), (self.graph,), self.hw,
                                   "prefill", 1, 3, 1, 1, True)

    def test_roofline_applies_per_group_and_preserves_totals(self):
        for overlap, elapsed in ((1,23),(.5,25),(0,27)):
            details = {}
            row = evaluate_physical(self.work,self.hw,bandwidth_bytes_per_ns=1,
                                    launch_ns=3,sync_ns=1,overlap=overlap,details=details)
            self.assertEqual(row["compute_ns"],8)
            self.assertEqual(row["hbm_ns"],12)
            self.assertEqual(row["overlap_ns"],4*overlap)
            self.assertEqual(row["makespan"],elapsed)
            self.assertEqual(row["prefill_ttft"],elapsed)
            self.assertEqual(row["output_tokens_per_second"],1e9 / elapsed)
            self.assertEqual((row["launches"],row["syncs"]),(2,1))
            self.assertEqual(row["hbm_weights_bytes"],12)
            self.assertEqual(sum(k["duration_ns"] for k in details["templates"][0]["kernels"]),elapsed)
            self.assertTrue(isclose(row["tc_busy"]*elapsed*self.hw.capacity(TC),12))
            self.assertTrue(isclose(row["tc_effective"]*elapsed*self.hw.capacity(TC),10))

    def test_ideal_memory_and_shared_issue_cooled_by_memory_or_launches(self):
        hw = replace(self.hw,issue_interval=12)
        # projection starts at 3 ns and grants again at 15, norm launch completes at 12.
        row = evaluate_physical(self.work,hw,bandwidth_bytes_per_ns=inf,launch_ns=3,sync_ns=1)
        self.assertEqual((row["hbm_ns"],row["issue_wait_ns"],row["makespan"]), (0,3,18))
        slow = evaluate_physical(self.work,hw,bandwidth_bytes_per_ns=.1,launch_ns=3,sync_ns=1)
        self.assertEqual(slow["issue_wait_ns"],0)

    def test_folded_token_windows_carry_issue_cooldown_across_layers(self):
        hw = replace(self.hw,issue_interval=12)
        w = DesignWorkload((_Iteration((0,0),1,0), _Iteration((0,),0,1)),(self.graph,),hw,
                           "serving",1,3,2,2,True)
        row = evaluate_physical(w,hw,bandwidth_bytes_per_ns=inf,launch_ns=3,sync_ns=1)
        # Group start grants 3, 15, 27, 39, 51, 63. Norm finishes at grant + 2 + sync.
        self.assertEqual((row["makespan"],row["prefill_ttft"],row["decode_mean_itl"]), (66,42,24))
        self.assertEqual((row["launches"],row["syncs"],row["hbm_bytes"]), (6,3,36))
        self.assertEqual(row["makespan"], row["compute_ns"] + row["issue_wait_ns"]
                         + row["launch_overhead_ns"] + row["sync_overhead_ns"])
        optimistic = evaluate_physical(w,hw,bandwidth_bytes_per_ns=inf,launch_ns=3,sync_ns=1,analytical=True)
        for metric in ("makespan","prefill_ttft","decode_mean_itl"):
            self.assertLessEqual(optimistic[metric],row[metric])

    def test_reject_invalid_order_grouping_and_parameters(self):
        matmul = traffic_group("projection",["matmul"],0)
        norm = traffic_group("norm",["norm"],0)
        for kernels in ((norm,matmul), (matmul,), (matmul,matmul), (traffic_group("x",["absent"],0),)):
            with self.assertRaises(ValueError):
                compile_kernels(self.graph.graph, SimpleNamespace(kernels=kernels))
        for b,l,s,o in ((0,0,0,1), (1,-2,0,1), (1,0,inf,1), (1,0,0,-.1), (1,0,0,float("nan"))):
            with self.assertRaises(ValueError):
                evaluate_physical(self.work,self.hw,bandwidth_bytes_per_ns=b,launch_ns=l,sync_ns=s,overlap=o)

    def test_physical_qwen_layer_templates_cover_readout_decode_and_closed_serving(self):
        model = ModelConfig(32,4,2,8,64,num_layers=4,qk_norm=True,rotary_dim=4,full_attention_interval=4,
                            linear_num_key_heads=2,linear_num_value_heads=4,linear_key_head_dim=8,
                            linear_value_head_dim=8,linear_conv_kernel_dim=4)
        shape = AttentionShape(1,4,4,include_mlp=True,flash_attention=True)
        for mode in ("prefill","decode","serving"):
            w = compile_workload(model,self.hw,shape,mode=mode,context=7,output_tokens=3,vocab=64,
                                 prompts=(2,5),concurrency=2,request_count=2,chunk_size=2,physical_traffic=True)
            row = evaluate_physical(w,self.hw,bandwidth_bytes_per_ns=8,launch_ns=7,sync_ns=1)
            self.assertTrue(isclose(row["makespan"],row["compute_ns"]+row["hbm_ns"]-row["overlap_ns"]
                                    +row["issue_wait_ns"]+row["launch_overhead_ns"]+row["sync_overhead_ns"]))
            self.assertGreater(row["hbm_bytes"],0)
            self.assertGreater(row["launches"],w.layers)
            self.assertTrue(isclose(row["hbm_ns"],row["hbm_bytes"]/8))
            for k in ResourceKind:
                self.assertTrue(isclose(row[k.value+"_allocated_work"],
                                        row[k.value+"_busy"] * row["makespan"] * self.hw.capacity(k)))

    def test_all_64_layers_match_explicit_stream_replay(self):
        from qwen_ratio_sim.design import model_from_config
        model, vocab = model_from_config("qwen3.8-27b")
        hw = replace(self.hw, kappa={TC:1e5,CUDA:4e3,SFU:200}, issue_interval=1.,
                     max_waves_per_dispatch=100000, resident_limit=2)
        shape = AttentionShape(1,1,1,include_mlp=True,flash_attention=True)
        w = compile_workload(model,hw,shape,mode="decode",context=128,output_tokens=2,vocab=vocab,
                             physical_traffic=True)
        estimate = evaluate_physical(w,hw,bandwidth_bytes_per_ns=1700,launch_ns=1000,sync_ns=250,overlap=.5)
        end = grant = 0.
        completions = []
        for iteration in w.iterations:
            for index in iteration.layers:
                for kernel in w.templates[index].physical_kernels:
                    traffic = kernel.traffic
                    end += traffic.launches * 1000
                    if any(stage.allocated_work for stage in kernel.template.graph):
                        end = max(end, grant)
                    result = simulate(kernel.template.graph, hw)
                    if result.issue_available_at:
                        grant = end + result.issue_available_at
                    transfer = traffic.total_bytes / 1700
                    end += (result.makespan + transfer - .5*min(result.makespan, transfer)
                            + traffic.syncs*250)
            completions.append(end)
        self.assertTrue(isclose(estimate["makespan"], end, rel_tol=1e-12))
        self.assertTrue(isclose(estimate["decode_mean_itl"], completions[1]-completions[0], rel_tol=1e-12))
        self.assertGreater(estimate["expanded_stages"], estimate["compiled_stages"])
