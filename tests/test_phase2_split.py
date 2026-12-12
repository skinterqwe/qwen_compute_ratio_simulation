"""Split-K readiness, work and numerical reference checks for Phase 2."""
from dataclasses import replace
from math import exp, fsum
import unittest

from qwen_ratio_sim import AttentionShape, ModelConfig, ResourceKind, ResourceModel, TileConfig
from qwen_ratio_sim import analytical_lower_bound, build_attention_graph, simulate
from qwen_ratio_sim.operators import gemm_work_report


def source_tiles(graph, name):
    """KV ranges reachable through the actual dependencies of an output."""
    by_name = graph.by_name
    pending = [name]
    visited = set()
    keys = []
    while pending:
        stage = by_name[pending.pop()]
        if stage.name in visited:
            continue
        visited.add(stage.name)
        if stage.kernel == "qk":
            start = int(stage.name.split("/")[1][2:])
            keys.extend(range(start, start + stage.gemm_metadata.shape_mnk[1]))
        pending.extend(stage.deps)
    return sorted(keys)


class SplitKTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelConfig(2, 1, 1, 2, 4)
        self.shape = AttentionShape(1, 1, 9, 8, flash_attention=True, kv_block=2, partitions=2)
        self.hw = ResourceModel(slots=dict.fromkeys(ResourceKind, 16), tiles=TileConfig(1, 1, 1, 2, 2))

    def graph(self, **options):
        return build_attention_graph(self.model, replace(self.shape, **options), self.hw, "attention")

    def test_uneven_local_states_cover_each_key_once_and_merge_stably(self):
        # Five KV blocks, nine actual keys. Both updates within the last partition
        # and the final merge must rescale maxima of different magnitudes.
        scores = [997, 998, 983, 999.5, -1001, 994, 1000, 999, 999.75]
        values = [1, -2, 5, 4, 19, -3, 7, -2, 5]
        global_max = max(scores)
        weights = [exp(s - global_max) for s in scores]
        dense = fsum(w * v for w, v in zip(weights, values)) / fsum(weights)

        for partitions in (2, 3, 5, 9):
            graph = self.graph(partitions=partitions)
            by_name = graph.by_name
            maximum = by_name["q0/attn/merge_max"]
            weight = by_name["q0/attn/merge_exp"]
            normalizer = by_name["q0/attn/merge_sum"]
            output = by_name["q0/attn/merge_output"]
            self.assertEqual(weight.deps, ("q0/attn/merge_delta",))
            self.assertIn(maximum.name, by_name[weight.deps[0]].deps)
            self.assertEqual((normalizer.deps[0], output.deps[0]), (weight.name, weight.name))
            self.assertEqual(by_name["q0/attn/reciprocal"].deps, (normalizer.name,))
            self.assertEqual(by_name["q0/attn/normalize_output"].deps, ("q0/attn/reciprocal", output.name))

            groups = [source_tiles(graph, dep) for dep in maximum.deps]
            self.assertEqual(len(groups), min(5, partitions))
            self.assertEqual([k for group in groups for k in group], list(range(9)))
            for operands in (normalizer.deps[1:], output.deps[1:]):
                self.assertEqual([source_tiles(graph, dep) for dep in operands], groups)
            partials = []
            for keys in groups:
                local_max = max(scores[k] for k in keys)
                local_weights = [exp(scores[k] - local_max) for k in keys]
                partials.append((local_max, fsum(local_weights), fsum(w * values[k] for k, w in zip(keys, local_weights))))
            maximum_value = max(m for m, _, _ in partials)
            merged_sum = fsum(exp(m - maximum_value) * l for m, l, _ in partials)
            merged_out = fsum(exp(m - maximum_value) * o for m, _, o in partials)
            self.assertAlmostEqual(merged_out / merged_sum, dense)

    def test_independent_partition_states_overlap_and_final_stages_wait(self):
        graph = self.graph()
        result = simulate(graph, self.hw)
        dispatch = {s.name: s for s in result.stages}
        # The two partitions cover KV starts [0, 2] and [4, 6, 8].
        for kernel in ("running_max", "alpha", "output_update"):
            first, second = [dispatch[f"q0/kv{k}/{kernel}"] for k in (2, 6)]
            self.assertLess(max(first.start, second.start), min(first.end, second.end))
        for s in graph:
            for dep in s.deps:
                self.assertGreaterEqual(dispatch[s.name].start, dispatch[dep].end)
        self.assertEqual(result.stage("q0/attn/normalize_output").end, result.makespan)

    def test_causal_tail_reduction_counts_active_rows_and_allocated_rows(self):
        # 5 queries, block sizes Q=4, KV=2. For Q[0:4] exactly 4 rows
        # participate in partition 0, and only 2 rows in partition 1.
        graph = self.graph(query_tokens=5, kv_tokens=5, past_tokens=0, q_block=4, partitions=9)
        stages = graph.by_name
        self.assertFalse(any(s.name.startswith("q0/kv4/") for s in graph))
        for kernel, useful, allocated in (("merge_max", 2, 4), ("merge_delta", 6, 8),
                                          ("merge_exp", 6, 8), ("merge_sum", 6, 8),
                                          ("merge_output", 12, 16)):
            node = stages["q0/attn/" + kernel]
            self.assertEqual((node.useful_work, node.allocated_work), (useful, allocated))
        pairs = gemm_work_report(graph)["attention_pairs"]
        for product in ("qk", "pv"):
            self.assertEqual(pairs[product]["useful"], 15)
            self.assertEqual(pairs[product]["allocated"], 4 * 4 + 1 * 5)
        self.assertEqual(stages["q4/kv4/qk_matmul"].gemm_metadata.shape_mnk, (1, 1, 2))
        # A one-block context cannot spawn any extra partitions.
        self.assertEqual(self.graph(kv_tokens=2, past_tokens=1, partitions=9),
                         self.graph(kv_tokens=2, past_tokens=1, partitions=1))

    def test_partition_reductions_have_one_job_per_scalar_output(self):
        # One query with a single head, five live partitions and a two-wide value.
        stages = self.graph(partitions=5).by_name
        self.assertEqual(stages["q0/attn/merge_max"].parallelism, 1)
        self.assertEqual(stages["q0/attn/merge_sum"].parallelism, 1)
        self.assertEqual(stages["q0/attn/merge_output"].parallelism, 2)
        self.assertEqual(stages["q0/attn/merge_exp"].parallelism, 5)

    def test_online_rescale_charges_one_fma_per_live_accumulator(self):
        graph = self.graph(query_tokens=5, kv_tokens=5, past_tokens=0, q_block=4, partitions=1)
        stages = graph.by_name
        # Of the four queries only the last two can see KV positions 2..3.
        # Their row sums each need one FFMA; the output vector has width two.
        for name, useful, allocated in (("sum_update", 2, 4), ("output_update", 4, 8)):
            stage = stages["q0/kv2/" + name]
            self.assertEqual((stage.useful_work, stage.allocated_work), (useful, allocated))
        for name in ("alpha", "max_delta", "running_max"):
            stage = stages["q0/kv2/" + name]
            self.assertEqual((stage.useful_work, stage.allocated_work), (2, 4))

    def test_shorter_span_can_have_longer_des_latency(self):
        model = ModelConfig(5120, 24, 4, 256, 17408, qk_norm=True, rotary_dim=64, full_attention_interval=4,
                            linear_num_key_heads=16, linear_num_value_heads=48, linear_key_head_dim=128,
                            linear_value_head_dim=128, linear_conv_kernel_dim=4)
        hw = ResourceModel(budget_shares=dict.fromkeys(ResourceKind, 1/3),
                           kappa=dict(zip(ResourceKind, (256, 8, 1))))
        shape = AttentionShape(1, 1, 4096, past_tokens=4095, flash_attention=True, kv_block=64)
        one = build_attention_graph(model, shape, hw, "attention", layer_index=3)
        four = build_attention_graph(model, replace(shape, partitions=4), hw, "attention", layer_index=3)
        self.assertLess(analytical_lower_bound(four, hw)[1], analytical_lower_bound(one, hw)[1])
        self.assertGreater(simulate(four, hw).makespan, simulate(one, hw).makespan)
        self.assertEqual(gemm_work_report(one)["attention_pairs"], gemm_work_report(four)["attention_pairs"])
