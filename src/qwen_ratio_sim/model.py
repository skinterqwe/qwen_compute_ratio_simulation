from __future__ import annotations

from dataclasses import dataclass, field, InitVar
from enum import Enum
from math import isclose, isfinite
from typing import Iterable, Mapping


class ResourceKind(str, Enum):
    TC = "tc"
    CUDA = "cuda"
    SFU = "sfu"


SPECIAL_FUNCTIONS = ("exp", "rcp", "rsqrt", "sin", "cos", "log1p")


@dataclass(frozen=True)
class TileConfig:
    """Hardware tile and vector granularity used for allocated work."""

    tc_m: int = 16
    tc_n: int = 16
    tc_k: int = 16
    attention_q: int = 64
    attention_kv: int = 64
    cuda_vector: int = 1
    sfu_vector: int = 1

    def __post_init__(self) -> None:
        for name in (
            "tc_m",
            "tc_n",
            "tc_k",
            "attention_q",
            "attention_kv",
            "cuda_vector",
            "sfu_vector",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass
class ResourceModel:
    """Budget-to-throughput mapping and multi-slot resource pools."""

    total_budget: float = 1.0
    budget_shares: Mapping[ResourceKind | str, float] = field(
        default_factory=lambda: {
            ResourceKind.TC: 0.7,
            ResourceKind.CUDA: 0.2,
            ResourceKind.SFU: 0.1,
        }
    )
    kappa: Mapping[ResourceKind | str, float] = field(
        default_factory=lambda: {
            ResourceKind.TC: 1.0,
            ResourceKind.CUDA: 1.0,
            ResourceKind.SFU: 1.0,
        }
    )
    slots: Mapping[ResourceKind | str, int] = field(
        default_factory=lambda: {
            ResourceKind.TC: 8,
            ResourceKind.CUDA: 8,
            ResourceKind.SFU: 4,
        }
    )
    tiles: TileConfig = field(default_factory=TileConfig)
    max_waves_per_dispatch: int = 8
    issue_interval: float = 0.0
    resident_limit: int | None = None
    max_issue_events: int = 200_000
    special_function_units: Mapping[str, ResourceKind | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.max_issue_events) is not int or self.max_issue_events < 0:
            raise ValueError("max_issue_events must be a nonnegative integer")
        if not isfinite(self.issue_interval) or self.issue_interval < 0:
            raise ValueError("issue_interval must be finite and nonnegative")
        if self.resident_limit is not None and (type(self.resident_limit) is not int or self.resident_limit <= 0):
            raise ValueError("resident_limit must be a positive integer")
        if type(self.max_waves_per_dispatch) is not int or self.max_waves_per_dispatch < 1:
            raise ValueError("max_waves_per_dispatch must be a positive integer")
        if not isfinite(self.total_budget) or self.total_budget <= 0:
            raise ValueError("total_budget must be positive")

        self.budget_shares = self._normalize_float_map(self.budget_shares)
        self.kappa = self._normalize_float_map(self.kappa)
        self.slots = self._normalize_int_map(self.slots)
        unknown = set(self.special_function_units) - set(SPECIAL_FUNCTIONS)
        if unknown:
            raise ValueError(f"unknown special functions: {sorted(unknown)}")
        units = {op: ResourceKind(self.special_function_units.get(op, ResourceKind.SFU))
                 for op in SPECIAL_FUNCTIONS}
        if ResourceKind.TC in units.values():
            raise ValueError("special functions require cuda or sfu")
        self.special_function_units = units

        share_sum = sum(self.budget_shares.values())
        if not isclose(share_sum, 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"resource budget shares must sum to 1, got {share_sum}")

        for kind in ResourceKind:
            if self.budget_shares[kind] < 0:
                raise ValueError(f"negative budget share for {kind.value}")
            if not isfinite(self.kappa[kind]) or self.kappa[kind] <= 0:
                raise ValueError(f"expected finite positive kappa for {kind.value}")
            if self.slots[kind] <= 0:
                raise ValueError(f"slots for {kind.value} must be positive")

    @staticmethod
    def _normalize_float_map(
        values: Mapping[ResourceKind | str, float],
    ) -> dict[ResourceKind, float]:
        if set(values) != set(ResourceKind):
            raise ValueError("provide tc, cuda and sfu values")
        return {kind: float(values[kind]) for kind in ResourceKind}

    @staticmethod
    def _normalize_int_map(values: Mapping[ResourceKind | str, int]) -> dict[ResourceKind, int]:
        if set(values) != set(ResourceKind) or any(type(n) is not int for n in values.values()):
            raise ValueError("provide integer slot counts for tc, cuda and sfu")
        return {kind: values[kind] for kind in ResourceKind}

    def capacity(self, kind: ResourceKind) -> float:
        return self.total_budget * self.budget_shares[kind] * self.kappa[kind]

    def slot_capacity(self, kind: ResourceKind) -> float:
        return self.capacity(kind) / self.slots[kind]

    def slot_count(self, kind: ResourceKind) -> int:
        return self.slots[kind]

    def validate_work(self, kind: ResourceKind, work: float) -> None:
        if work > 0 and self.capacity(kind) <= 0:
            raise ValueError(f"{kind.value} work is non-zero but its capacity is zero")


@dataclass(frozen=True)
class ModelConfig:
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    num_layers: int = 1
    qkv_bias: bool = False
    qk_norm: bool = False
    dtype: str = "bf16"
    rotary_dim: int | None = None
    causal: bool = True
    full_attention_interval: int = 0
    linear_num_key_heads: int = 0
    linear_num_value_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_head_dim: int = 0
    linear_conv_kernel_dim: int = 0
    quant_group_size: int = 128
    quant_meta_bytes_per_group: int = 2
    dequant_ops_per_weight: int | None = None
    dequant_m_tile: int = 64
    quantize_lm_head: bool = True

    @property
    def resolved_dequant_ops_per_weight(self) -> int:
        if self.dequant_ops_per_weight is not None:
            return self.dequant_ops_per_weight
        return 6 if self.dtype == "w4a16" else 0

    def layer_type(self, index):
        if self.full_attention_interval and (index + 1) % self.full_attention_interval:
            return "linear"
        return "full"

    def __post_init__(self) -> None:
        positive = (
            "hidden_size",
            "num_q_heads",
            "num_kv_heads",
            "head_dim",
            "intermediate_size",
            "num_layers",
        )
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.full_attention_interval:
            if self.full_attention_interval < 1 or min(self.linear_num_key_heads, self.linear_num_value_heads,
                    self.linear_key_head_dim, self.linear_value_head_dim, self.linear_conv_kernel_dim) < 1:
                raise ValueError("invalid hybrid attention dimensions")
            if self.linear_num_value_heads % self.linear_num_key_heads:
                raise ValueError("linear value heads must be divisible by key heads")
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError("num_q_heads must be divisible by num_kv_heads")
        if self.rotary_dim is not None and not 0 < self.rotary_dim <= self.head_dim:
            raise ValueError("rotary_dim must be in (0, head_dim]")

        if self.rotary_width % 2:
            raise ValueError("rotary width must be even")
        if type(self.quant_group_size) is not int or self.quant_group_size <= 0:
            raise ValueError("quant_group_size must be a positive integer")
        if type(self.quant_meta_bytes_per_group) is not int or self.quant_meta_bytes_per_group < 0:
            raise ValueError("quant_meta_bytes_per_group must be a nonnegative integer")
        if self.dequant_ops_per_weight is not None and (
            type(self.dequant_ops_per_weight) is not int or self.dequant_ops_per_weight < 0
        ):
            raise ValueError("dequant_ops_per_weight must be a nonnegative integer")
        if type(self.dequant_m_tile) is not int or self.dequant_m_tile <= 0:
            raise ValueError("dequant_m_tile must be a positive integer")

    @property
    def rotary_width(self) -> int:
        return self.rotary_dim or self.head_dim


@dataclass(frozen=True)
class AttentionShape:
    batch: int
    query_tokens: int
    kv_tokens: int
    past_tokens: int = 0
    flash_attention: bool = False
    fused_qkv: bool = False
    rope_realtime: bool = False
    reuse_rope_angles: bool = True
    include_mlp: bool = False
    include_norm: bool = True
    q_block: int | None = None
    kv_block: int | None = None
    partitions: int = 1
    linear_block: int | None = None
    attention_impl: str | None = None
    qkv_layout: str = "native"
    materialize_qkv_split: bool = False
    delta_impl: str = "recurrent"
    delta_chunk: int = 64
    flash_sram_q_block: int | None = None

    @property
    def resolved_attention_impl(self):
        return self.attention_impl or ("flash" if self.flash_attention else "unfused")

    def __post_init__(self) -> None:
        if self.linear_block is not None and self.linear_block <= 0:
            raise ValueError("linear_block must be positive")
        if self.qkv_layout not in ("native", "separate", "fused"):
            raise ValueError("qkv_layout must be native, separate or fused")
        if self.qkv_layout == "separate" and self.fused_qkv:
            raise ValueError("--fused-qkv conflicts with separate qkv_layout")
        if self.qkv_layout == "separate" and self.materialize_qkv_split:
            raise ValueError("materializing QKV requires a packed projection")
        if self.attention_impl not in (None, "unfused", "online", "flash"):
            raise ValueError("attention_impl must be unfused, online or flash")
        if self.flash_attention and self.resolved_attention_impl != "flash":
            raise ValueError("flash_attention conflicts with attention_impl")
        if self.partitions < 1 or (self.partitions > 1 and self.resolved_attention_impl != "flash"):
            raise ValueError("Split-K requires flash attention and a positive partition count")
        for name in ("batch", "query_tokens", "kv_tokens"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.past_tokens < 0:
            raise ValueError("past_tokens cannot be negative")
        if self.kv_tokens != self.past_tokens + self.query_tokens:
            raise ValueError("kv_tokens must equal past_tokens + query_tokens for self-attention")
        if self.q_block is not None and self.q_block <= 0:
            raise ValueError("q_block must be positive")
        if self.kv_block is not None and self.kv_block <= 0:
            raise ValueError("kv_block must be positive")
        if self.delta_impl not in ("recurrent", "chunkwise"):
            raise ValueError("delta_impl must be recurrent or chunkwise")
        if type(self.delta_chunk) is not int or self.delta_chunk <= 0:
            raise ValueError("delta_chunk must be a positive integer")
        if self.flash_sram_q_block is not None and (
            type(self.flash_sram_q_block) is not int or self.flash_sram_q_block <= 0
        ):
            raise ValueError("flash_sram_q_block must be a positive integer")


@dataclass(frozen=True)
class GemmMetadata:
    """Dimensions of one executed GEMM block, including any kernel-level KV padding."""

    shape_mnk: tuple[int, int, int]
    tile_mnk: tuple[int, int, int]
    copies: int
    attention_product: str | None = None
    useful_pairs: int | None = None

    @property
    def grid_mnk(self):
        return tuple((d + t - 1) // t for d, t in zip(self.shape_mnk, self.tile_mnk))


@dataclass(frozen=True)
class Stage:
    name: str
    resource: ResourceKind
    useful_work: float
    allocated_work: float
    deps: tuple[str, ...] = ()
    parallelism: int = 1
    operator: str = ""
    requested_slots: InitVar[int | None] = None
    gemm_metadata: GemmMetadata | None = None
    kernel: str = ""

    def __post_init__(self, requested_slots) -> None:
        if requested_slots is not None:  # Legacy constructor keyword.
            object.__setattr__(self, "parallelism", requested_slots)
        if not all(map(isfinite, (self.useful_work, self.allocated_work))):
            raise ValueError("work must be finite")
        if self.useful_work < 0 or self.allocated_work < 0:
            raise ValueError("stage work cannot be negative")
        if self.useful_work > self.allocated_work + 1e-9:
            raise ValueError(f"useful work exceeds allocated work for {self.name}")
        if type(self.parallelism) is not int or self.parallelism <= 0:
            raise ValueError("parallelism must be a positive integer")


@dataclass(frozen=True)
class TaskGraph:
    stages: tuple[Stage, ...]
    layer_types: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        names = [stage.name for stage in self.stages]
        if len(names) != len(set(names)):
            raise ValueError("stage names must be unique")
        known = set(names)
        for stage in self.stages:
            missing = set(stage.deps) - known
            if missing:
                raise ValueError(f"{stage.name} has unknown dependencies {sorted(missing)}")

    @property
    def by_name(self) -> dict[str, Stage]:
        return {stage.name: stage for stage in self.stages}

    def resources(self) -> set[ResourceKind]:
        return {stage.resource for stage in self.stages}

    def __iter__(self) -> Iterable[Stage]:
        return iter(self.stages)
