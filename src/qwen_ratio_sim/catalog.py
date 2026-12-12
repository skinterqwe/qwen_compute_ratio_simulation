"""Isolated operators and the work each owns in the modeled layer schedule."""
from dataclasses import replace

from .model import TaskGraph


PROJECTION_SCOPES = ("rmsnorm", "q_proj", "k_proj", "v_proj", "qkv_split", "qkv_bias",
                     "packed_qkv", "z_proj", "a_proj", "b_proj", "qk_norm", "rope")
SOFTMAX_KERNELS = ("softmax_max", "softmax_sum", "softmax_exp", "softmax_reciprocal", "softmax_scale")
ATTENTION_SCOPES = ("qk", "scale_mask", "softmax", *SOFTMAX_KERNELS, "pv", "output_gate",
                    "delta_conv", "delta_qk_norm", "delta_gates", "delta_recurrence", "delta_output_gate")
MLP_SCOPES = ("mlp_norm", "gate_proj", "up_proj", "silu", "down_proj", "mlp_residual")
OPERATOR_SCOPES = (*PROJECTION_SCOPES, *ATTENTION_SCOPES, "output_proj", "residual", *MLP_SCOPES)

# All softmax variants keep the statistics, probability and output-accumulator
# work in the softmax operator. PV counts only matrix products.
_ATTENTION_KERNEL = {
    "qk_matmul": "qk", "scale_mask": "scale_mask", "pv_matmul": "pv",
    "max": "softmax_max", "running_max": "softmax_max", "merge_max": "softmax_max",
    "sum": "softmax_sum", "sum_update": "softmax_sum", "merge_sum": "softmax_sum",
    "exp": "softmax_exp", "final_exp": "softmax_exp", "alpha": "softmax_exp", "merge_exp": "softmax_exp",
    "reciprocal": "softmax_reciprocal", "subtract": "softmax_scale", "final_subtract": "softmax_scale",
    "max_delta": "softmax_scale", "merge_delta": "softmax_scale", "probability": "softmax_scale",
    "output_update": "softmax_scale", "merge_output": "softmax_scale", "normalize_output": "softmax_scale",
    "output_gate": "output_gate", "gated_output": "output_gate",
    "causal_conv": "delta_conv", "conv_silu": "delta_conv", "conv_activation": "delta_conv",
    "qk_l2": "delta_qk_norm", "qk_rsqrt": "delta_qk_norm", "normalize_and_scale": "delta_qk_norm",
    "beta": "delta_gates", "decay_bias": "delta_gates", "softplus": "delta_gates",
    "log_decay": "delta_gates", "decay_exp": "delta_gates", "output_norm": "delta_output_gate",
    "z_silu": "delta_output_gate",
}


def stage_kernel(group, name, linear):
    stem = name.partition(".")[0]
    if group == "attention":
        if linear and stem == "gated_output":
            return "delta_output_gate"
        if stem.startswith(("state_", "read_", "chunk_", "wy_")):
            return "delta_recurrence"
        return _ATTENTION_KERNEL[stem]
    if group == "qkv":
        if stem.endswith("_bias"):
            return "qkv_bias"
        if stem.endswith("_split"):
            return "qkv_split"
        return "packed_qkv" if stem == "qkv_proj" else stem
    if group == "rope_norm":
        return "qk_norm" if stem in ("q_norm", "k_norm") else "rope"
    if group == "output":
        return "residual" if stem == "attention_residual" else "output_proj"
    if group == "mlp":
        if stem in ("gate", "up"):
            return stem + "_proj"
        if stem in ("mlp_norm", "down_proj", "mlp_residual"):
            return stem
        return "silu"
    return "rmsnorm" if group == "input_norm" else group


def isolate(stages, scope):
    """Replace omitted intermediate stages by dependencies on their selected predecessors.

    Layer builders append stages in topological order. Inputs with no retained
    producer are ready at t=0. This removes work outside the kernel while
    preserving, for example, a reduction chain that passes through another kernel.
    """
    selected = []
    frontier = {}
    kernels = SOFTMAX_KERNELS if scope == "softmax" else (scope,)
    for stage in stages:
        deps = tuple(dict.fromkeys(p for dep in stage.deps for p in frontier[dep]))
        if stage.kernel in kernels or stage.operator == scope:
            selected.append(replace(stage, deps=deps))
            frontier[stage.name] = (stage.name,)
        else:
            frontier[stage.name] = deps
    return TaskGraph(tuple(selected))
