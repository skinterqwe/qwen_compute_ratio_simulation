"""HBM streams for a specified single-stream Qwen kernel decomposition.

Each linear merge group streams the logical weight matrix once per GEMM.
Traffic uses unpadded matrix dimensions. Native MMA padding consumes compute.
Full attention reads both KV tensors once per query block, with reuse across
GQA heads. DeltaNet retains its FP32 state on chip within one request chunk.
The profile's effective HBM rate converts these modeled bytes to time.
"""
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Tuple

from .operators import ceildiv
from .token_metadata import executed_kv_stop

BYTE_KINDS = ("weights", "activations", "kv_read", "kv_write", "recurrent_state",
              "conv_state", "intermediates")
STORAGE_BYTES = {"fp16": 2, "bf16": 2, "fp8": 1, "w4a16": 2, "fp4": 1}


def _weight_matrix_bytes(n, k, dtype, model, *, is_lm_head=False):
    """Modeled HBM weight footprint for an (n, k) linear projection matrix."""
    elems = n * k
    if dtype == "w4a16":
        if is_lm_head and not model.quantize_lm_head:
            return elems * 2
        return ceildiv(elems, 2) + ceildiv(elems, model.quant_group_size) * model.quant_meta_bytes_per_group
    if dtype == "fp4":
        # NVFP4 microscaling proxy: 4-bit weights + 1-byte FP8 block scale per 16 elements (4.5 bpw).
        return ceildiv(elems, 2) + ceildiv(elems, 16)
    return elems * STORAGE_BYTES[dtype]


@dataclass(frozen=True)
class KernelTraffic:
    name: str
    stage_names: Tuple[str, ...]
    bytes: Dict[str, int]
    launches: int
    syncs: int

    @property
    def total_bytes(self):
        return sum(self.bytes.values())


@dataclass(frozen=True)
class TemplateTraffic:
    kernels: Tuple[KernelTraffic, ...]

    @property
    def bytes(self):
        return {k: sum(g.bytes[k] for g in self.kernels) for k in BYTE_KINDS}

    @property
    def total_bytes(self):
        return sum(k.total_bytes for k in self.kernels)

    @property
    def launches(self):
        return sum(k.launches for k in self.kernels)

    @property
    def syncs(self):
        return sum(k.syncs for k in self.kernels)


# Distinct groups execute in this topological order. Pointwise GEMM epilogues
# share their producer's launch. A bucket-ready node represents a DAG join.
ORDER = ("input_norm", "q_proj", "k_proj", "v_proj", "packed_qkv", "z_proj", "a_proj",
         "b_proj", "qkv_split", "rope_cache", "bucket_ready", "qk", "softmax", "pv",
         "flash", "merge", "conv", "recurrence", "delta_gate", "output", "mlp_norm",
         "gate_proj", "up_proj", "silu", "down", "final_norm", "lm_head", "argmax")


def _attention_kernel(kernel, path, impl, recurrent, split):
    if recurrent:
        return {"delta_conv": "conv", "delta_output_gate": "delta_gate"}.get(kernel, "recurrence")
    if impl == "flash":
        return "merge" if path[2] == "attn" and split else "flash"
    if kernel in ("qk", "scale_mask"):
        return "qk"
    if kernel in ("pv", "output_gate"):
        return "pv"
    return "softmax"


def _linear_kernel(stage, stem, packed, materialize):
    if stage.operator == "input_norm":
        return "input_norm"
    if stage.operator == "rope_norm":
        return "rope_cache"
    if stage.operator == "output":
        return "output"
    if stage.kernel in ("mlp_residual", "down_proj"):
        return "down"
    if stage.kernel == "qkv_bias":
        if packed:
            return "qkv_split" if materialize else "packed_qkv"
        return stem.replace("_bias", "_proj")
    return stage.kernel


def traffic_for_template(model, shape, resources, chunks, layout, layer_index, *, graph,
                         vocab=None, emit=None, dtype=None):
    """Associate every DAG stage with its physical kernel and byte streams.

    shape is the folded, merged iteration shape; chunks give each request's
    actual (new rows, cached positions). For readout pass vocab and emit.
    The chosen physical layout stores model operands (including LM head,
    norm/conv weights, and activations) at size(dtype), logits and
    materialized scores in FP32 and token IDs in int64. Mixed-precision FP8
    deployments (BF16 LM head/norms/activations, block-scale metadata) and
    instruction fetch traffic are outside this uniform-width tensor ledger. A
    Flash launch shares its query tile across Split-K partitions.

    syncs counts one explicit modeled fence at each template end. Stream
    dependencies within the template are enforced by ordered kernel completion.
    """
    dtype_name = dtype or model.dtype
    size = STORAGE_BYTES[dtype_name]
    hidden = model.hidden_size
    qwidth = model.num_q_heads * model.head_dim
    kvwidth = model.num_kv_heads * model.head_dim
    recurrent = layer_index is not None and model.layer_type(layer_index) == "linear"
    if recurrent:
        kh, vh = model.linear_num_key_heads, model.linear_num_value_heads
        kd, vd = model.linear_key_head_dim, model.linear_value_head_dim
        channels = 2*kh*kd + vh*vd
    qblock = shape.q_block or resources.tiles.attention_q
    kvblock = shape.kv_block or resources.tiles.attention_kv
    linear_block = shape.linear_block or resources.tiles.tc_m
    group_rows = []
    row_blocks = {}
    start = 0
    for i, members in enumerate(layout.linear):
        rows = sum(chunks[r][0] for r in members)
        group_rows.append(rows)
        for pos in range(start, start+rows, linear_block):
            row_blocks[pos] = i
        start += ceildiv(rows, linear_block)*linear_block
    buckets = [[i] for i in range(len(chunks))] if recurrent else layout.attention
    bucket_of = {r:i for i, members in enumerate(buckets) for r in members}
    kernels = defaultdict(list)
    traffic = defaultdict(lambda: dict.fromkeys(BYTE_KINDS, 0))

    def charge(op, group, **amounts):
        ledger = traffic[op, group]
        for key, value in amounts.items():
            ledger[key] += value

    def split_count(req, q):
        length, past = chunks[req]
        end = min(q+qblock, length)
        visible = past+end if model.causal else past+length
        return min(shape.partitions, ceildiv(visible, kvblock))

    packed = shape.fused_qkv or shape.qkv_layout == "fused" or (recurrent and shape.qkv_layout == "native")
    mat_weights = set()
    readout_rows = defaultdict(int)
    for stage in graph:
        path = stage.name.split("/")
        kernel = stage.kernel
        stem = path[-1].split(".")[0]
        if vocab is not None:
            i = int(path[0][5:])
            op = stem
        elif stage.operator == "barrier":
            op, i = "bucket_ready", int(path[0][6:])
        elif stage.operator == "attention":
            request = int(path[0][7:])
            i = bucket_of[request]
            split = split_count(request, int(path[1][1:])) > 1
            op = _attention_kernel(kernel, path, shape.resolved_attention_impl, recurrent, split)
        else:
            i = row_blocks[int(path[0][1:])]
            op = _linear_kernel(stage, stem, packed, shape.materialize_qkv_split)
        kernels[op, i].append(stage.name)
        gemm = stage.gemm_metadata
        if gemm is not None and gemm.attention_product is None:
            m, n, k = gemm.shape_mnk
            # The logical M tiles of one launch retain its weight matrix across rows.
            key = (op, i)
            if key not in mat_weights:
                charge(op, i, weights=_weight_matrix_bytes(n, k, dtype_name, model, is_lm_head=(op == "lm_head")))
                mat_weights.add(key)
            if op == "lm_head":
                if n != vocab:
                    raise ValueError("LM head output width differs from vocabulary size")
                readout_rows[i] += m
            out_size = 4 if op == "lm_head" else size
            charge(op, i, activations=m*k*size + m*n*out_size)

    if vocab is not None:
        if emit is not None:
            expected = {i: sum(emit[r] for r in members) for i, members in enumerate(layout.linear)}
            if dict(readout_rows) != {i:n for i,n in expected.items() if n}:
                raise ValueError("LM head row counts differ from emitting rows in the layout")
        for i, rows in readout_rows.items():
            charge("final_norm", i, weights=hidden*size, activations=2*rows*hidden*size)
            charge("argmax", i, activations=rows*vocab*4 + rows*8)
    else:
        for i, rows in enumerate(group_rows):
            if shape.include_norm:
                charge("input_norm", i, weights=hidden*size, activations=2*rows*hidden*size)
            fused_width = (channels if recurrent else (1+int(bool(model.full_attention_interval)))*qwidth + 2*kvwidth)
            if packed and shape.materialize_qkv_split:
                charge("qkv_split", i, activations=2*rows*fused_width*size)
            if model.qkv_bias:
                if packed:
                    charge("qkv_split" if shape.materialize_qkv_split else "packed_qkv", i, weights=fused_width*size)
                else:
                    widths = (kh*kd, kh*kd, vh*vd) if recurrent else (fused_width-2*kvwidth, kvwidth, kvwidth)
                    for op, width in zip(("q_proj","k_proj","v_proj"), widths):
                        charge(op, i, weights=width*size)
            if not recurrent:
                # One post-projection kernel transforms Q and K and appends K/V to cache.
                angle_bytes = 0 if shape.rope_realtime else rows*model.rotary_width*size
                charge("rope_cache", i, weights=2*model.head_dim*size if model.qk_norm else 0,
                       activations=rows*(2*qwidth+2*kvwidth)*size+angle_bytes, kv_write=2*rows*kvwidth*size)
            charge("output", i, activations=rows*hidden*size)  # residual input in GEMM epilogue
            if shape.include_mlp:
                inner = model.intermediate_size
                charge("mlp_norm", i, weights=hidden*size, activations=2*rows*hidden*size)
                charge("silu", i, activations=3*rows*inner*size)
                charge("down", i, activations=rows*hidden*size)

        for i, members in enumerate(buckets):
            physical = max(sum(chunks[r]) for r in members)
            for req in members:
                rows, past = chunks[req]
                if recurrent:
                    history = min(past, model.linear_conv_kernel_dim-1)
                    tail = min(past+rows, model.linear_conv_kernel_dim-1)
                    charge("conv", i, weights=channels*model.linear_conv_kernel_dim*size,
                           activations=2*rows*channels*size, conv_state=(history+tail)*channels*size)
                    charge("recurrence", i, weights=2*vh*4,
                           activations=rows*(channels + 2*vh + vh*vd)*size,
                           recurrent_state=(1+int(past>0))*vh*kd*vd*4)
                    charge("delta_gate", i, weights=vd*size, activations=3*rows*vh*vd*size)
                    continue

                if shape.resolved_attention_impl == "flash" and shape.flash_sram_q_block is not None and shape.flash_sram_q_block < qblock:
                    # Coarsened macro q_block keeps the DAG compact at 64K while preserving
                    # true SRAM-tile KV reload HBM traffic (e.g. FA3 Q-tile = 128).
                    sram_q = shape.flash_sram_q_block
                    for q in range(0, rows, sram_q):
                        n = min(sram_q, rows - q)
                        visible = past + q + n if model.causal else past + rows
                        keys = executed_kv_stop(shape.resolved_attention_impl, visible, physical, kvblock)
                        charge("flash", i, kv_read=2 * keys * kvwidth * size)
                for q in range(0,rows,qblock):
                    n = min(qblock,rows-q)
                    visible = past+q+n if model.causal else past+rows
                    keys = executed_kv_stop(shape.resolved_attention_impl, visible, physical, kvblock)
                    kv_bytes = keys*kvwidth*size
                    gate = int(bool(model.full_attention_interval))
                    if shape.resolved_attention_impl == "flash":
                        partitions = split_count(req,q)
                        if shape.flash_sram_q_block is None or shape.flash_sram_q_block >= qblock:
                            charge("flash", i, kv_read=2*kv_bytes)
                        charge("flash", i, activations=n*qwidth*size)
                        final = "flash" if partitions==1 else "merge"
                        if partitions>1:
                            scratch = n*model.num_q_heads*partitions*(model.head_dim+2)*4
                            charge("flash", i, intermediates=scratch)
                            charge("merge", i, intermediates=scratch)
                        charge(final, i, activations=(1+gate)*n*qwidth*size)
                    else:
                        scores = n*model.num_q_heads*keys
                        charge("qk", i, kv_read=kv_bytes, activations=n*qwidth*size, intermediates=4*scores)
                        passes = 2 if shape.resolved_attention_impl=="online" else 1
                        charge("softmax", i, intermediates=(4*passes+size)*scores)
                        charge("pv", i, kv_read=kv_bytes, activations=(1+gate)*n*qwidth*size,
                               intermediates=size*scores)
    missing = traffic.keys() - kernels.keys()
    if missing:
        raise ValueError(f"traffic entries have no matching dispatch: {sorted(missing)}")
    keys = sorted(kernels, key=lambda key: (ORDER.index(key[0]), key[1]))
    ordered = tuple(KernelTraffic(f"{op}/{i}", tuple(kernels[op,i]), traffic[op,i],
                                 int(op!="bucket_ready"), int(j==len(keys)-1))
                    for j, (op,i) in enumerate(keys))
    return TemplateTraffic(ordered)
