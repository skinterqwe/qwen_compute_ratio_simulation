import json
import unittest
from dataclasses import replace
from math import isclose
from unittest.mock import patch

from qwen_ratio_sim import AttentionShape, ModelConfig, ResourceKind, ResourceModel
from qwen_ratio_sim.scheduler import simulate
from qwen_ratio_sim.serving import serve


class ServingMetricsTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelConfig(16,2,1,8,32,num_layers=4,full_attention_interval=4,
                                 linear_num_key_heads=1,linear_num_value_heads=2,
                                 linear_key_head_dim=4,linear_value_head_dim=4,linear_conv_kernel_dim=3)
        self.hw = ResourceModel()
        self.shape = AttentionShape(1,1,1,flash_attention=True)

    def workload(self, batching="continuous", arrival="closed", outputs=3, hw=None, prompts=(1,5,1,1),
                 rate=.001, concurrent=2, chunk=2, **kw):
        details = {}
        timeline, row = serve(self.model, hw or self.hw, self.shape, 4, 32, list(prompts), outputs,
                              len(prompts), concurrent, chunk, arrival, rate, 7, batching=batching,
                              details=details, **kw)
        return timeline, row, details

    def test_static_waits_until_the_previous_cohort_drains(self):
        for arrival in ("open", "closed"):
            with self.subTest(arrival=arrival):
                static, _, d = self.workload("static",arrival)
                for a, b in zip(static, static[1:]):
                    previous = {int(r) for r in a["request_ids"].split(",")}
                    current = {int(r) for r in b["request_ids"].split(",")}
                    if current - previous:
                        self.assertFalse(previous & current)
                for r in d["requests"]:
                    self.assertGreaterEqual(r["admitted"],r["arrival"])
        _,_,s = self.workload("static")
        _,_,c = self.workload()
        self.assertEqual(s["requests"][2]["admitted"], s["requests"][1]["finished"])
        self.assertEqual(c["requests"][2]["admitted"], c["requests"][0]["finished"])
        self.assertLess(c["requests"][2]["admitted"], c["requests"][1]["finished"])

    def test_request_lifecycle_and_denominators(self):
        timeline, row, d = self.workload("static","open",prompts=(1,2,3,4),baselines=True)
        requests = d["requests"]
        latency = sum(r["ttft"] for r in requests) / len(requests)
        self.assertEqual(row["prefill_ttft"],latency)
        self.assertAlmostEqual(row["prefill_ttft"], row["prefill_latency"] + row["mean_queue_ticks"])
        self.assertGreater(row["mean_queue_ticks"],0)
        for r in requests:
            self.assertEqual(len(r["output_times"]),3)
            self.assertEqual(len(r["itls"]),2)
            self.assertEqual(r["finished"],r["output_times"][-1])
            self.assertAlmostEqual(r["finished"]-r["arrival"], r["ttft"] + sum(r["itls"]))
            self.assertAlmostEqual(r["tpot"],sum(r["itls"])/2)
            self.assertTrue(all(t>0 for t in r["itls"]))
        for count, rate in ((4,"requests_per_tick"), (10,"prefill_tokens_per_tick"), (8,"decode_tokens_per_tick"),
                            (12,"output_tokens_per_tick")):
            self.assertAlmostEqual(row["makespan"] * row[rate],count)
        self.assertAlmostEqual(row["decode_tpot"],sum(r["tpot"] for r in requests)/len(requests))
        self.assertEqual(row["iterations"], len(timeline))
        one = self.workload(outputs=1,concurrent=1,baselines=True)
        self.assertNotIn("decode_mean_itl",one[1])
        self.assertEqual(one[1]["decode_tokens_per_tick"],0)
        self.assertIsNone(one[2]["requests"][0]["tpot"])
        self.assertIsNone(one[1]["decode_mixed_iter_slowdown"])

    def test_compressed_timeline_reconstructs_real_layer_order_peaks_and_conservation(self):
        hw = replace(self.hw,issue_interval=10000,max_waves_per_dispatch=128)
        _, row, details = self.workload("continuous","open",hw=hw,rate=1e-12,outputs=1)
        json.dumps(details,allow_nan=False)
        busy = dict.fromkeys(ResourceKind,0.)
        peaks = dict.fromkeys(ResourceKind,0)
        previous = 0.
        idle_between = False
        for it in details["iterations"]:
            self.assertGreaterEqual(it["start"],previous)
            if it["start"] > previous:
                idle_between = True
            previous = it["end"]
            layers = it["instances"]
            expected = ["linear","linear","linear","full"]
            self.assertEqual([r["template"] for r in layers[:4]],expected)
            self.assertTrue(isclose(it["end"], layers[-1]["end"],rel_tol=1e-12))
            t = it["start"]
            for layer in layers:
                self.assertGreaterEqual(layer["start"],t)
                template = it["templates"][layer["template"]]
                for span in template["slot_intervals"]:
                    for k in busy:
                        n = span["active_slots"][k]
                        busy[k] += (span["end"]-span["start"])*n
                        peaks[k] = max(peaks[k],n)
                        self.assertLessEqual(n,hw.slots[k])
                t = layer["end"] + template["issue_cooldown"]
        self.assertTrue(idle_between)
        for k in ResourceKind:
            self.assertTrue(isclose(busy[k]/(row["makespan"]*hw.slots[k]),row[k.value+"_busy"]))
            self.assertTrue(isclose(busy[k]*hw.slot_capacity(k),row[k.value+"_allocated_work"]))
            self.assertEqual(peaks[k],row[k.value+"_peak_slots"])
            self.assertTrue(isclose(row[k.value+"_effective"],row[k.value+"_tile_efficiency"]*row[k.value+"_busy"]))

    def test_directional_interference_single_mixed_iteration_uses_matched_shapes(self):
        # length 1 emits in iteration 1; length 2 prefill chunk 2 is concurrent with its decode.
        _, row, details = self.workload(prompts=(1,2),outputs=2,chunk=1,baselines=True)
        mix = [it for it in details["iterations"] if set(it["phases"])=={"prefill","decode"}]
        self.assertEqual(len(mix),1)
        from qwen_ratio_sim.serving import iteration
        mixed = mix[0]["end"]-mix[0]["start"]
        for phase in ("prefill","decode"):
            standalone, _ = iteration(self.model,self.hw,self.shape,[(1,1)],1,4,32)
            self.assertAlmostEqual(row[phase+"_mixed_iter_slowdown"],mixed/standalone)

    def test_policy_dispatch_receives_all_owners_and_joint_readout_rows(self):
        calls = []
        def capture(graph, hw, priority, **kw):
            calls.append((priority,graph,kw["phase_tokens"]))
            return simulate(graph,hw,priority,**kw)
        with patch("qwen_ratio_sim.serving.simulate",side_effect=capture):
            self.workload(prompts=(1,2),outputs=2,chunk=1,priority="weighted")
        self.assertTrue(all(policy=="weighted" and owners.keys()==graph.by_name.keys() for policy,graph,owners in calls))
        self.assertTrue(any(owners[s.name]==(1,1) for _,g,owners in calls for s in g if "lm_head" in s.name))
        self.assertTrue(any(owners[s.name]==(1,1) for _,g,owners in calls for s in g if s.kernel=="q_proj"))
