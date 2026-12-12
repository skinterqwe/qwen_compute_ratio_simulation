"""Unit tests for Phase 5 extensions: Chunkwise WY DeltaNet, W4A16 dequantization, and 64K long context."""
from dataclasses import replace
import math
import unittest

from qwen_ratio_sim.calibration import load_calibration
from qwen_ratio_sim.design import model_from_config
from qwen_ratio_sim.design_workload import compile_workload
from qwen_ratio_sim.model import AttentionShape, ResourceKind
from qwen_ratio_sim.operators import build_attention_graph, gemm_work_report, summarize_graph
from qwen_ratio_sim.physical_timing import evaluate_physical
from qwen_ratio_sim.serving import build_token_graph


class ChunkwiseDeltaNetTests(unittest.TestCase):
    def setUp(self):
        self.prof = load_calibration("h100", "bf16")
        self.hw = self.prof.resources()
        self.model, self.vocab = model_from_config("qwen3.8-27b")

    def test_decode_single_token_matches_recurrent_exactly(self):
        rec_shape = AttentionShape(1, 1, 129, past_tokens=128, include_mlp=True,
                                   attention_impl="flash", delta_impl="recurrent")
        chk_shape = replace(rec_shape, delta_impl="chunkwise", delta_chunk=64)
        g_rec = build_attention_graph(self.model, rec_shape, self.hw, scope="block", layer_index=0)
        g_chk = build_attention_graph(self.model, chk_shape, self.hw, scope="block", layer_index=0)
        self.assertEqual(summarize_graph(g_rec), summarize_graph(g_chk))

    def test_chunkwise_prefill_moves_recurrence_to_tc_and_preserves_weight_bytes(self):
        rec_shape = AttentionShape(1, 512, 512, past_tokens=0, include_mlp=True,
                                   attention_impl="flash", q_block=64, kv_block=64, linear_block=64,
                                   delta_impl="recurrent")
        chk_shape = replace(rec_shape, delta_impl="chunkwise", delta_chunk=64)
        wl_rec = compile_workload(self.model, self.hw, rec_shape, mode="prefill",
                                  physical_traffic=True, vocab=self.vocab, linear_merge="all")
        wl_chk = compile_workload(self.model, self.hw, chk_shape, mode="prefill",
                                  physical_traffic=True, vocab=self.vocab, linear_merge="all")
        # Chunkwise WY slashes SIMD/CUDA work massively while adding modest WY TC GEMMs.
        self.assertLess(wl_chk.allocated[ResourceKind.CUDA], wl_rec.allocated[ResourceKind.CUDA] * 0.25)
        self.assertGreater(wl_chk.useful[ResourceKind.TC], wl_rec.useful[ResourceKind.TC])
        # Delta WY GEMMs are activation/state products, NOT static learned weights.
        r_rec = evaluate_physical(wl_rec, self.hw, bandwidth_bytes_per_ns=self.prof.bandwidth_bytes_per_ns,
                                  launch_ns=self.prof.launch_ns, sync_ns=0.0, overlap=1.0, analytical=False)
        r_chk = evaluate_physical(wl_chk, self.hw, bandwidth_bytes_per_ns=self.prof.bandwidth_bytes_per_ns,
                                  launch_ns=self.prof.launch_ns, sync_ns=0.0, overlap=1.0, analytical=False)
        self.assertEqual(r_rec["hbm_weights_bytes"], r_chk["hbm_weights_bytes"])
        self.assertEqual(r_rec["launches"], r_chk["launches"])

    def test_chunkwise_remainder_token_and_metadata(self):
        shape = AttentionShape(1, 65, 65, past_tokens=0, include_mlp=True, attention_impl="flash",
                               q_block=65, kv_block=64, linear_block=65,
                               delta_impl="chunkwise", delta_chunk=64)
        graph, report = build_token_graph(self.model, self.hw, shape, [(65, 0)], ["prefill"], layer_index=0)
        gemm = gemm_work_report(graph)
        wy_stages = [s for s, info in gemm["stages"].items() if info.get("attention_product") == "delta_wy"]
        self.assertTrue(wy_stages)
        self.assertTrue(any("state_64" in name for name in report["nodes"]))


class W4A16DequantTests(unittest.TestCase):
    def setUp(self):
        self.bf16_prof = load_calibration("h100", "bf16")
        self.w4_prof = load_calibration("h100", "w4a16")
        self.hw = self.w4_prof.resources()
        self.model, self.vocab = model_from_config("qwen3.8-27b")

    def test_w4a16_calibration_uses_bf16_tc_anchor(self):
        self.assertEqual(self.w4_prof.dtype, "w4a16")
        self.assertEqual(self.w4_prof.peak_rates, self.bf16_prof.peak_rates)
        self.assertEqual(self.w4_prof.reference_rates, self.bf16_prof.reference_rates)

    def test_w4a16_weight_bytes_scales_and_bf16_activations(self):
        m_bf16 = replace(self.model, dtype="bf16")
        m_w4 = replace(self.model, dtype="w4a16", quant_group_size=128, quant_meta_bytes_per_group=2,
                       dequant_ops_per_weight=6)
        shape = AttentionShape(1, 1, 129, past_tokens=128, include_mlp=True,
                               attention_impl="flash", q_block=16, kv_block=64, linear_block=16)
        wl_bf16 = compile_workload(m_bf16, self.hw, shape, mode="decode", context=128, output_tokens=1,
                                   physical_traffic=True, vocab=self.vocab, linear_merge="all")
        wl_w4 = compile_workload(m_w4, self.hw, shape, mode="decode", context=128, output_tokens=1,
                                 physical_traffic=True, vocab=self.vocab, linear_merge="all")
        r_bf16 = evaluate_physical(wl_bf16, self.hw, bandwidth_bytes_per_ns=self.w4_prof.bandwidth_bytes_per_ns,
                                   launch_ns=self.w4_prof.launch_ns, sync_ns=0.0, overlap=1.0, analytical=False)
        r_w4 = evaluate_physical(wl_w4, self.hw, bandwidth_bytes_per_ns=self.w4_prof.bandwidth_bytes_per_ns,
                                 launch_ns=self.w4_prof.launch_ns, sync_ns=0.0, overlap=1.0, analytical=False)
        # W4A16 reduces weight traffic by ~3.88x (2.0 B -> 0.515625 B/weight, ratio = 0.2578125) while keeping KV & activations BF16.
        ratio = r_w4["hbm_weights_bytes"] / r_bf16["hbm_weights_bytes"]
        self.assertAlmostEqual(ratio, 0.515625 / 2.0, delta=0.002)
        self.assertEqual(r_w4["hbm_activations_bytes"], r_bf16["hbm_activations_bytes"])
        self.assertEqual(r_w4["hbm_kv_read_bytes"], r_bf16["hbm_kv_read_bytes"])
        self.assertEqual(r_w4["launches"], r_bf16["launches"])
        # Dequant adds ~6 * 25.6B = ~153.7B CUDA instructions!
        added_cuda = wl_w4.allocated[ResourceKind.CUDA] - wl_bf16.allocated[ResourceKind.CUDA]
        weight_elems = r_bf16["hbm_weights_bytes"] // 2  # includes small norms/conv (<0.1%)
        self.assertAlmostEqual(added_cuda / weight_elems, 6.0, delta=0.02)

    def test_w4a16_dequant_invariant_to_linear_block_and_pipelined_with_tc(self):
        m_w4 = replace(self.model, dtype="w4a16", dequant_ops_per_weight=6, dequant_m_tile=64)
        work_by_lb = {}
        for lb in (16, 64, 128, 512):
            shape = AttentionShape(1, 512, 512, past_tokens=0, include_mlp=True,
                                   attention_impl="flash", q_block=64, kv_block=64, linear_block=lb,
                                   delta_impl="chunkwise", delta_chunk=64)
            wl = compile_workload(m_w4, self.hw, shape, mode="prefill",
                                  physical_traffic=True, vocab=self.vocab, linear_merge="all")
            work_by_lb[lb] = wl.allocated[ResourceKind.CUDA]
        self.assertEqual(len(set(work_by_lb.values())), 1)

        # Verify K-loop pipelining: on isolated gate_proj, makespan ~= max(T_tc, T_deq), NOT T_tc + T_deq.
        shape1 = AttentionShape(1, 1, 1, past_tokens=0, include_mlp=True, linear_block=1)
        g = build_attention_graph(m_w4, shape1, self.hw, scope="gate_proj", layer_index=0)
        names = [s.name for s in g]
        self.assertTrue(any(n.endswith(".dequant") for n in names))
        self.assertTrue(any(n.endswith(".done") for n in names))
        from qwen_ratio_sim.scheduler import simulate
        res = simulate(g, self.hw)
        t_tc = res.stage("q0/gate").end - res.stage("q0/gate").start
        t_deq = res.stage("q0/gate.dequant").end - res.stage("q0/gate.dequant").start
        self.assertAlmostEqual(res.makespan, max(t_tc, t_deq), delta=1e-6 * max(t_tc, t_deq) + 1.0)


class LongContext64KTests(unittest.TestCase):
    def test_64k_prefill_compiles_for_hybrid_chunkwise_and_dense_with_sram_kv_accounting(self):
        prof = load_calibration("h100", "bf16")
        hw = prof.resources()
        for mname in ("qwen3-8b", "qwen3.8-27b"):
            model, vocab = model_from_config(mname)
            coarse = AttentionShape(1, 65536, 65536, past_tokens=0, include_mlp=True,
                                    attention_impl="flash", q_block=2048, kv_block=2048, linear_block=2048,
                                    delta_impl="chunkwise", delta_chunk=64)
            sram = replace(coarse, flash_sram_q_block=128)
            wl_coarse = compile_workload(model, hw, coarse, mode="prefill",
                                         physical_traffic=True, vocab=vocab, linear_merge="all")
            wl_sram = compile_workload(model, hw, sram, mode="prefill",
                                       physical_traffic=True, vocab=vocab, linear_merge="all")
            r_coarse = evaluate_physical(wl_coarse, hw, bandwidth_bytes_per_ns=prof.bandwidth_bytes_per_ns,
                                         launch_ns=prof.launch_ns, sync_ns=0.0, overlap=1.0, analytical=True)
            r_sram = evaluate_physical(wl_sram, hw, bandwidth_bytes_per_ns=prof.bandwidth_bytes_per_ns,
                                       launch_ns=prof.launch_ns, sync_ns=0.0, overlap=1.0, analytical=True)
            # Compute work identical; SRAM Q-tile=128 captures ~16x higher real FA3 KV reload traffic!
            self.assertEqual(wl_coarse.allocated, wl_sram.allocated)
            self.assertGreater(r_sram["hbm_kv_read_bytes"], r_coarse["hbm_kv_read_bytes"] * 10)
            # Physical time decomposition invariant holds at 64K.
            checksum = (r_sram["compute_ns"] + r_sram["hbm_ns"] + r_sram["launch_overhead_ns"]
                        + r_sram["sync_overhead_ns"] + r_sram["issue_wait_ns"] - r_sram["overlap_ns"])
            self.assertTrue(math.isclose(r_sram["makespan"], checksum, rel_tol=1e-9))


if __name__ == "__main__":
    unittest.main()
