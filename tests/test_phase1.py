import unittest

from qwen_ratio_sim import (
    AttentionShape,
    ModelConfig,
    ResourceKind,
    ResourceModel,
    Stage,
    TaskGraph,
    analytical_lower_bound,
    build_attention_graph,
    simulate,
)


class ResourceModelTests(unittest.TestCase):
    def test_budget_uses_kappa(self) -> None:
        resources = ResourceModel(
            total_budget=10.0,
            budget_shares={ResourceKind.TC: 0.5, ResourceKind.CUDA: 0.3, ResourceKind.SFU: 0.2},
            kappa={ResourceKind.TC: 4.0, ResourceKind.CUDA: 2.0, ResourceKind.SFU: 1.0},
        )
        self.assertEqual(resources.capacity(ResourceKind.TC), 20.0)
        self.assertEqual(resources.capacity(ResourceKind.CUDA), 6.0)
        self.assertEqual(resources.capacity(ResourceKind.SFU), 2.0)


class SchedulerTests(unittest.TestCase):
    def test_independent_resources_overlap(self) -> None:
        resources = ResourceModel(
            budget_shares={ResourceKind.TC: 0.4, ResourceKind.CUDA: 0.4, ResourceKind.SFU: 0.2},
            kappa={ResourceKind.TC: 1.0, ResourceKind.CUDA: 1.0, ResourceKind.SFU: 1.0},
            slots={ResourceKind.TC: 1, ResourceKind.CUDA: 1, ResourceKind.SFU: 1},
        )
        graph = TaskGraph(
            (
                Stage("tc", ResourceKind.TC, 4, 4),
                Stage("cuda", ResourceKind.CUDA, 4, 4),
                Stage("sfu", ResourceKind.SFU, 2, 2),
            )
        )
        result = simulate(graph, resources)
        self.assertAlmostEqual(result.makespan, 10.0)
        self.assertAlmostEqual(result.average_occupancy[ResourceKind.TC], 1.0)
        self.assertAlmostEqual(result.average_occupancy[ResourceKind.CUDA], 1.0)
        self.assertAlmostEqual(result.average_occupancy[ResourceKind.SFU], 1.0)

    def test_dependency_span_is_respected(self) -> None:
        resources = ResourceModel(
            budget_shares={ResourceKind.TC: 0.5, ResourceKind.CUDA: 0.5, ResourceKind.SFU: 0.0},
            slots={ResourceKind.TC: 1, ResourceKind.CUDA: 1, ResourceKind.SFU: 1},
        )
        graph = TaskGraph(
            (
                Stage("first", ResourceKind.TC, 1, 1),
                Stage("second", ResourceKind.CUDA, 1, 1, ("first",)),
            )
        )
        throughput, span, lower = analytical_lower_bound(graph, resources)
        result = simulate(graph, resources)
        self.assertAlmostEqual(span, 4.0)
        self.assertAlmostEqual(lower, 4.0)
        self.assertAlmostEqual(result.makespan, 4.0)
        self.assertGreater(span, throughput)

    def test_resource_conservation(self) -> None:
        resources = ResourceModel(
            budget_shares={ResourceKind.TC: 1.0, ResourceKind.CUDA: 0.0, ResourceKind.SFU: 0.0},
            slots={ResourceKind.TC: 4, ResourceKind.CUDA: 1, ResourceKind.SFU: 1},
        )
        graph = TaskGraph((Stage("tc", ResourceKind.TC, 10, 16, requested_slots=2),))
        result = simulate(graph, resources)
        lhs = result.average_occupancy[ResourceKind.TC] * resources.capacity(ResourceKind.TC) * result.makespan
        self.assertAlmostEqual(lhs, 16.0)


class OperatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = ModelConfig(
            hidden_size=32,
            num_q_heads=4,
            num_kv_heads=2,
            head_dim=8,
            intermediate_size=64,
            qk_norm=True,
        )
        self.resources = ResourceModel(
            budget_shares={ResourceKind.TC: 0.6, ResourceKind.CUDA: 0.3, ResourceKind.SFU: 0.1},
            slots={ResourceKind.TC: 4, ResourceKind.CUDA: 2, ResourceKind.SFU: 2},
        )

    def test_flash_causal_work_skips_fully_masked_tiles(self) -> None:
        unfused = build_attention_graph(
            self.model,
            AttentionShape(batch=1, query_tokens=32, kv_tokens=32, q_block=16, kv_block=16, flash_attention=False),
            self.resources,
        )
        flash = build_attention_graph(
            self.model,
            AttentionShape(batch=1, query_tokens=32, kv_tokens=32, q_block=16, kv_block=16, flash_attention=True),
            self.resources,
        )
        def qk_work(graph):
            return sum(s.allocated_work for s in graph if "/qk_matmul" in s.name)
        self.assertEqual(qk_work(flash) * 4, qk_work(unfused) * 3)

    def test_include_mlp_adds_work(self) -> None:
        attention = build_attention_graph(
            self.model,
            AttentionShape(batch=1, query_tokens=2, kv_tokens=2),
            self.resources,
        )
        full = build_attention_graph(
            self.model,
            AttentionShape(batch=1, query_tokens=2, kv_tokens=2, include_mlp=True),
            self.resources,
        )
        self.assertLess(len(attention.stages), len(full.stages))
        self.assertIn("q0/down_proj", full.by_name)


if __name__ == "__main__":
    unittest.main()
