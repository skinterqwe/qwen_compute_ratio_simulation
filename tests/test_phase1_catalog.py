import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from dataclasses import replace

from qwen_ratio_sim import (
    AttentionShape, ModelConfig, ResourceKind, ResourceModel, Stage, analytical_lower_bound,
    build_attention_graph, simulate, summarize_graph,
)
from qwen_ratio_sim.cli import _parser, run
from qwen_ratio_sim.catalog import OPERATOR_SCOPES, isolate


class PhaseOneCatalogTests(unittest.TestCase):
    def setUp(self):
        self.model = ModelConfig(12, 3, 1, 4, 20, qkv_bias=True, qk_norm=True,
                                 full_attention_interval=4, linear_num_key_heads=1,
                                 linear_num_value_heads=2, linear_key_head_dim=4,
                                 linear_value_head_dim=8, linear_conv_kernel_dim=2)
        self.hw = ResourceModel()
        self.shape = AttentionShape(1, 4, 4, q_block=2, kv_block=2, linear_block=2,
                                    flash_attention=True, qkv_layout="separate")

    def graph(self, scope, layer=3, **options):
        return build_attention_graph(self.model, replace(self.shape, **options),
                                     self.hw, scope, layer_index=layer)

    def test_each_catalog_entry_is_runnable_and_bound_by_work_span(self):
        for scope in OPERATOR_SCOPES:
            with self.subTest(scope=scope):
                layer = 0 if scope.startswith("delta_") or scope in ("z_proj","a_proj","b_proj") else 3
                packed = scope in ("qkv_split","packed_qkv")
                graph = self.graph(scope, layer, qkv_layout="fused" if packed else "separate",
                                   materialize_qkv_split=packed)
                self.assertTrue(graph.stages)
                self.assertTrue(all(s.kernel == scope or
                                    (scope == "softmax" and s.kernel.startswith("softmax_")) for s in graph))
                result = simulate(graph, self.hw)
                lower = analytical_lower_bound(graph, self.hw)[2]
                self.assertGreaterEqual(result.makespan + 1e-9, lower)
                self.assertGreater(result.makespan, 0)
                for kind, work in summarize_graph(graph).items():
                    delivered = result.average_occupancy[kind] * self.hw.capacity(kind) * result.makespan
                    self.assertAlmostEqual(delivered, work.allocated)

    def test_fused_padding_logical_output_and_qkv_ready_dependencies(self):
        for layer, packed_parts, separate_parts in (
                (0, ("qkv_proj","z_proj","a_proj","b_proj"), ("q_proj","k_proj","v_proj","z_proj","a_proj","b_proj")),
                (3, ("qkv_proj",), ("q_proj","k_proj","v_proj"))):
            with self.subTest(layer=layer):
                sep = self.graph("qkv", layer)
                packed = self.graph("qkv", layer, qkv_layout="fused")
                for graph, parts in ((packed, packed_parts), (sep, separate_parts)):
                    self.assertEqual({s.name.split("/")[-1] for s in graph if s.resource == ResourceKind.TC}, set(parts))
                a = summarize_graph(sep)[ResourceKind.TC]
                b = summarize_graph(packed)[ResourceKind.TC]
                self.assertEqual(a.useful, b.useful)
                self.assertLess(b.allocated, a.allocated)
                native = self.graph("qkv", layer, qkv_layout="native")
                self.assertEqual(native, packed if layer == 0 else sep)
                self.assertEqual(packed, self.graph("qkv",layer,qkv_layout="native",fused_qkv=True))
        only_q = self.graph("q_proj")
        # The Q projection includes the model's output gate channels.
        self.assertEqual(sum(s.useful_work for s in only_q), 2 * 4 * 12 * (2 * 3 * 4))
        sep = self.graph("block",0)
        self.assertEqual(set(sep.by_name["q0/delta/causal_conv"].deps), {"q0/q_bias","q0/k_bias","q0/v_bias"})

    def test_materialized_split_bias_and_absent_operator(self):
        packed = self.graph("qkv_split", qkv_layout="fused", materialize_qkv_split=True)
        width = (2 * self.model.num_q_heads + 2 * self.model.num_kv_heads) * self.model.head_dim
        self.assertEqual(sum(s.useful_work for s in packed), width * 4)
        self.assertEqual(sum(s.useful_work for s in self.graph("qkv_bias")), width * 4)
        graph = self.graph("block", qkv_layout="fused", materialize_qkv_split=True)
        self.assertEqual(graph.by_name["q0/q_split"].deps, ("q0/qkv_proj",))
        self.assertEqual(graph.by_name["q0/q_bias"].deps, ("q0/q_split",))
        self.assertEqual(simulate(self.graph("qkv_split",qkv_layout="fused"),self.hw).makespan,0)
        no_bias = build_attention_graph(replace(self.model,qkv_bias=False), self.shape, self.hw,"qkv_bias",3)
        self.assertEqual(simulate(no_bias,self.hw).makespan,0)
        with self.assertRaisesRegex(ValueError, "packed"):
            self.graph("q_proj", qkv_layout="fused")
        with self.assertRaisesRegex(ValueError, "absent"):
            self.graph("softmax",0)

    def test_isolation_preserves_order_across_omitted_operations(self):
        stages = (Stage("first",ResourceKind.TC,2,2,kernel="qk"),
                  Stage("intermediate",ResourceKind.CUDA,3,3,("first",),kernel="other"),
                  Stage("second",ResourceKind.TC,4,4,("intermediate",),kernel="qk"))
        graph = isolate(stages,"qk")
        self.assertEqual(graph.by_name["first"].deps,())
        self.assertEqual(graph.by_name["second"].deps,("first",))
        self.assertEqual(sum(s.allocated_work for s in graph),6)

    def test_linear_input_projection_bias_and_chunk_layout_gate_work(self):
        standalone = self.graph("qkv_bias",0)
        self.assertEqual(sum(s.useful_work for s in standalone),4*(2*4+2*8))
        standalone = self.graph("qkv_split",0,qkv_layout="fused",materialize_qkv_split=True)
        self.assertEqual(sum(s.useful_work for s in standalone),4*(2*4+2*8))
        for kernel, width in (("z_proj",16),("a_proj",2),("b_proj",2)):
            self.assertEqual(sum(s.useful_work for s in self.graph(kernel,0)),2*4*12*width)

    def test_zero_cost_view_and_optional_materialization_through_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "split.csv"
            args = ["--model", "qwen3.8-27b", "--scope", "qkv_split", "--qkv-layout", "fused",
                    "--query-tokens", "2", "--layer-index", "3", "--peak-grid", "0", "--csv", str(csv_path)]
            for materialize in (False, True):
                out = StringIO()
                with redirect_stdout(out):
                    run(_parser().parse_args(args + (["--materialize-qkv-split"] if materialize else [])))
                summary = json.loads(out.getvalue())
                expected = 2 * (2 * 24 + 4 + 4) * 256 if materialize else 0
                self.assertEqual(summary["work"]["cuda"]["useful"], expected)
                self.assertEqual(summary["minimum_makespan_point"]["makespan"] > 0, materialize)
                with csv_path.open() as source:
                    self.assertEqual(len(list(csv.DictReader(source))), summary["grid_points"])
