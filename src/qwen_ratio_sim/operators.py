"""Compute work per resource pool.

TC uses matrix FLOPs (two per FMA). CUDA counts scalar arithmetic results: a
multiply-accumulate issues one FFMA. Dot products use a scalar accumulator
(one multiply then FFMA for each remaining term). These are algorithmic
instruction counts; implementation-specific shuffle and address work is
outside this model.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod

from .catalog import MLP_SCOPES, OPERATOR_SCOPES, PROJECTION_SCOPES, isolate, stage_kernel
from .model import AttentionShape, GemmMetadata, ModelConfig, ResourceKind, ResourceModel, Stage, TaskGraph

TC, CUDA, SFU = ResourceKind
MAX_STAGES = 120_000


def ceildiv(x, y):
    return (x + y - 1) // y


def block_starts(start, stop, width):
    """Starts of fixed-width blocks intersecting [start, stop)."""
    if start >= stop:
        return range(0)
    return range(start // width * width, stop, width)


def projection_deps(projections, part, lo, hi, width, offset):
    """Translate request-local positions to their packed GEMM producers."""
    return [projections[t][part] for t in block_starts(offset + lo, offset + hi, width)]


@dataclass(frozen=True)
class WorkSummary:
    useful: float
    allocated: float


class BlockBuilder:
    """Each node batches identical output tiles or vectors up to one pool's width."""

    def __init__(self, model, shape, resources, layer_index=0, capture_tiles=False):
        self.model = model
        self.shape = shape
        interval = model.full_attention_interval
        if layer_index < 0:
            raise ValueError("layer_index must be nonnegative")
        self.linear = bool(interval and (layer_index + 1) % interval)
        self.full_gate = bool(interval and not self.linear)
        native_packed = self.linear and shape.qkv_layout == "native"
        self.packed_qkv = shape.fused_qkv or shape.qkv_layout == "fused" or native_packed
        self.tile_tags = {} if capture_tiles else None
        self.previous_delta_state = None
        self.dequant_group_rows = None
        self.tile = resources.tiles
        self.function_units = resources.special_function_units
        self.stages = []
        self.group = ""
        self.prefix = ""

    def add(self, name, kind, useful, allocated, parallelism, deps, gemm_metadata=None):
        if len(self.stages) >= MAX_STAGES:
            raise ValueError("stage budget exceeded; increase block size or shorten the experiment")
        kernel = stage_kernel(self.group, name, self.linear)
        name = self.prefix + name
        deps = tuple(dict.fromkeys(deps))
        self.stages.append(Stage(name, kind, useful, allocated, deps, max(1, parallelism), self.group,
                                 gemm_metadata=gemm_metadata, kernel=kernel))
        return name

    def vector(self, name, kind, useful, deps, allocated=None, independent=None):
        if allocated is None:
            allocated = useful
        width = self.tile.sfu_vector if kind == SFU else self.tile.cuda_vector
        vectors = ceildiv(allocated, width)
        jobs = vectors if independent is None else min(vectors, independent)
        return self.add(name, kind, useful, vectors * width, jobs, deps)

    def gemm(self, name, m, n, k, deps, copies=1, useful=None, *, attention_product=None, useful_pairs=None):
        tile = self.tile
        geometry = GemmMetadata((m, n, k), (tile.tc_m, tile.tc_n, tile.tc_k),
                                copies, attention_product, useful_pairs)
        grid_m, grid_n, grid_k = geometry.grid_mnk
        jobs = copies * grid_m * grid_n
        allocated = 2 * jobs * grid_k * prod(geometry.tile_mnk)
        if useful_pairs is not None:
            head_dim = k if attention_product == "qk" else n
            useful = 2 * useful_pairs * head_dim
        elif useful is None:
            useful = 2 * copies * m * n * k
        gemm_node = self.add(name, TC, useful, allocated, jobs, deps, gemm_metadata=geometry)
        deq_ops = self.model.resolved_dequant_ops_per_weight
        if attention_product is None and deq_ops > 0 and (name != "lm_head" or self.model.quantize_lm_head):
            group_rows = max(m, self.dequant_group_rows or m)
            total_passes = ceildiv(group_rows, self.model.dequant_m_tile)
            deq_work = round(copies * n * k * deq_ops * total_passes * m / group_rows)
            deq_node = self.vector(name + ".dequant", CUDA, deq_work, deps, independent=jobs)
            return self.add(name + ".done", CUDA, 0, 0, 1, [gemm_node, deq_node])
        return gemm_node

    def norm(self, name, rows, width, deps):
        # W instructions for sum(x*x), then one FFMA for sum*(1/W) + epsilon.
        red = self.vector(name + ".reduce", CUDA, rows * (width + 1), deps, independent=rows)
        inv = self.vector(name + ".rsqrt", self.function_units["rsqrt"], rows, [red])
        return self.vector(name + ".scale", CUDA, 2 * rows * width, [inv])

    def project(self, q_start, length):
        model, shape = self.model, self.shape
        rows = shape.batch * length
        self.prefix = f"q{q_start}/"
        self.group = "input_norm"
        deps = [self.norm("input_norm", rows, model.hidden_size, [])] if shape.include_norm else []
        self.group = "qkv"
        if self.linear:
            key = model.linear_num_key_heads * model.linear_key_head_dim
            value_heads = model.linear_num_value_heads
            value = value_heads * model.linear_value_head_dim
            widths = {"qkv": 2 * key + value} if self.packed_qkv else {"q": key, "k": key, "v": value}
            outputs = {}
            for part, width in widths.items():
                node = self.gemm(part + "_proj", rows, width, model.hidden_size, deps)
                if self.packed_qkv and shape.materialize_qkv_split:
                    node = self.vector("qkv_split", CUDA, rows * width, [node])
                if model.qkv_bias:
                    node = self.vector(part + "_bias", CUDA, rows * width, [node])
                outputs[part] = node
            for part, width in (("z", value), ("a", value_heads), ("b", value_heads)):
                outputs[part] = self.gemm(part + "_proj", rows, width, model.hidden_size, deps)
            return outputs
        heads = {"q": model.num_q_heads, "k": model.num_kv_heads, "v": model.num_kv_heads}
        output = {}
        projection_heads = dict(heads)
        if self.full_gate:
            # Q and the output gate are the two halves of one projection.
            projection_heads["q"] *= 2
        if self.packed_qkv:
            width = sum(projection_heads.values()) * model.head_dim
            fused = self.gemm("qkv_proj", rows, width, model.hidden_size, deps)
            output = dict.fromkeys(heads, fused)
            if shape.materialize_qkv_split:
                for part, count in projection_heads.items():
                    output[part] = self.vector(part + "_split", CUDA, rows * count * model.head_dim, [fused])
        else:
            for part, count in projection_heads.items():
                output[part] = self.gemm(part + "_proj", rows, count * model.head_dim, model.hidden_size, deps)
        if model.qkv_bias:
            for part, count in projection_heads.items():
                output[part] = self.vector(part + "_bias", CUDA, rows * count * model.head_dim, [output[part]])
        if self.full_gate:
            output["gate"] = output["q"]
        self.group = "rope_norm"
        angle = []
        if shape.rope_realtime:
            angles = rows * model.rotary_width
            if not shape.reuse_rope_angles:
                angles *= heads["q"] + heads["k"]
            sin_unit = self.function_units["sin"]
            cos_unit = self.function_units["cos"]
            if sin_unit == cos_unit:
                angle = [self.vector("sincos", sin_unit, angles, [])]
            else:
                angle = [self.vector("sin", sin_unit, angles // 2, []),
                         self.vector("cos", cos_unit, angles // 2, [])]
        for part in ("q", "k"):
            deps = [output[part]]
            if model.qk_norm:
                deps = [self.norm(part + "_norm", rows * heads[part], model.head_dim, deps)]
            # Each rotated coordinate is one product plus one signed FFMA.
            output[part] = self.vector(part + "_rope", CUDA, 2 * rows * heads[part] * model.rotary_width, deps + angle)
        return output

    def score(self, length, keys, pairs, copies, deps):
        d = self.model.head_dim
        useful = copies * pairs
        elements = copies * length * keys
        score = self.gemm("qk_matmul", length, keys, d, deps, copies, attention_product="qk", useful_pairs=useful)
        # Fused predicate convention: one scale result per executed score.
        # Masked scores count toward allocated lanes; causal tests share predication.
        scale = self.vector("scale_mask", CUDA, useful, [score], elements)
        return scale

    def softmax(self, length, keys, pairs, copies, score, previous_max=None, live_rows=None):
        rows = length * copies
        live = rows if live_rows is None else live_rows * copies
        useful = pairs * copies
        elements = length * keys * copies
        reduction = max(0, useful - live)
        mx = self.vector("max", CUDA, reduction, [score], elements - rows, independent=rows)
        if previous_max:
            mx = self.vector("running_max", CUDA, live, [mx, previous_max], rows)
        sub = self.vector("subtract", CUDA, useful, [mx], elements)
        exp = self.vector("exp", self.function_units["exp"], useful, [sub], elements)
        total = self.vector("sum", CUDA, reduction, [exp], elements - rows, independent=rows)
        return mx, exp, total

    def attention(self, start, length, projections, linear_block, kv_block, padded_kv_tokens=None,
                  projection_offset=0):
        if self.linear:
            return self.delta_attention(start, length, projections, linear_block, projection_offset)
        out = self.full_attention(start, length, projections, linear_block, kv_block, padded_kv_tokens,
                                  projection_offset)
        if self.full_gate:
            self.prefix = f"q{start}/attn/"
            source = projection_deps(projections, "gate", start, start + length, linear_block, projection_offset)
            elements = self.shape.batch * length * self.model.num_q_heads * self.model.head_dim
            gate = self.sigmoid("output_gate", elements, source)
            out = self.vector("gated_output", CUDA, elements, [out, gate])
        return out

    def sigmoid(self, name, count, deps):
        neg = self.vector(name + ".neg", CUDA, count, deps)
        exp = self.vector(name + ".exp", self.function_units["exp"], count, [neg])
        denom = self.vector(name + ".plus_one", CUDA, count, [exp])
        return self.vector(name + ".rcp", self.function_units["rcp"], count, [denom])

    def delta_attention(self, start, length, projections, linear_block, projection_offset=0):
        """Direct FP32 gated-delta recurrence; the state is shared across successive query blocks."""
        self.group = "attention"
        self.prefix = f"q{start}/delta/"
        model = self.model
        batch = self.shape.batch
        rows = batch * length
        kh, k = model.linear_num_key_heads, model.linear_key_head_dim
        vh, v = model.linear_num_value_heads, model.linear_value_head_dim
        conv_width = 2 * kh * k + vh * v
        taps = model.linear_conv_kernel_dim

        def sources(part, first=start):
            return projection_deps(projections, part, max(0, first), start + length, linear_block, projection_offset)

        # Tokens with negative absolute position see zero padding. Positive history
        # before this chunk is already cached, whereas this chunk's QKV must be ready.
        useful_taps = sum(min(taps, self.shape.past_tokens + t + 1) for t in range(start, start + length))
        parts = ("qkv",) if self.packed_qkv else ("q", "k", "v")
        conv_inputs = [node for part in parts for node in sources(part, start - taps + 1)]
        # One scalar multiply-accumulate per channel and tap (including issued padding).
        conv = self.vector("causal_conv", CUDA, batch * conv_width * useful_taps,
                           conv_inputs, rows * conv_width * taps)
        conv_gate = self.sigmoid("conv_silu", rows * conv_width, [conv])
        channels = self.vector("conv_activation", CUDA, rows * conv_width, [conv, conv_gate])
        # Normalize each unique Q and K before sharing them among the value heads.
        qk_rows = 2 * rows * kh
        # K instructions for the sum of squares followed by an epsilon add.
        squares = self.vector("qk_l2", CUDA, qk_rows * (k + 1), [channels], independent=qk_rows)
        inv = self.vector("qk_rsqrt", self.function_units["rsqrt"], qk_rows, [squares])
        qk = self.vector("normalize_and_scale", CUDA, 3 * rows * kh * k, [inv, channels])
        gates = rows * vh
        beta = self.sigmoid("beta", gates, sources("b"))
        # -exp(A_log) is a cached per-head constant. Softplus(a+dt_bias) and
        # exp(g) remain data-dependent. Count one exp and one log1p for softplus.
        a = self.vector("decay_bias", CUDA, gates, sources("a"))
        exp_unit = self.function_units["exp"]
        log_unit = self.function_units["log1p"]
        if exp_unit == log_unit:
            softplus = self.vector("softplus", exp_unit, 2 * gates, [a], independent=gates)
        else:
            exp = self.vector("softplus.exp", exp_unit, gates, [a])
            softplus = self.vector("softplus.log1p", log_unit, gates, [exp])
        g = self.vector("log_decay", CUDA, gates, [softplus])
        decay = self.vector("decay_exp", self.function_units["exp"], gates, [g])
        state_rows = batch * vh
        matrix = state_rows * k * v
        columns = state_rows * v
        outputs = []
        if self.shape.delta_impl == "chunkwise" and length > 1:
            chunk_size = self.shape.delta_chunk
            for c_start in range(start, start + length, chunk_size):
                c = min(chunk_size, start + length - c_start)
                if c == 1:
                    deps = [channels, qk, beta, decay]
                    if self.previous_delta_state is not None:
                        deps.append(self.previous_delta_state)
                    self.previous_delta_state = self.vector(f"state_{c_start}", CUDA, 3 * matrix + 2 * columns,
                                                            deps, independent=columns)
                    outputs.append(self.vector(f"read_{c_start}", CUDA, matrix,
                                               [self.previous_delta_state], independent=columns))
                    if self.tile_tags is not None:
                        self.tile_tags[self.previous_delta_state] = {"position": c_start, "state": "recurrent_state"}
                        self.tile_tags[outputs[-1]] = {"position": c_start, "state": "recurrent_readout"}
                else:
                    outputs.append(self._delta_chunk_wy(
                        c_start, c, state_rows, k, v, channels, qk, beta, g, decay,
                    ))
        else:
            for t in range(start, start + length):
                deps = [channels, qk, beta, decay]
                if self.previous_delta_state is not None:
                    deps.append(self.previous_delta_state)
                # Per matrix entry: one decay MUL, one k^T S dot term, one rank-one FFMA.
                # Per output column: v - pred and beta * residual are separate instructions.
                self.previous_delta_state = self.vector(f"state_{t}", CUDA, 3 * matrix + 2 * columns,
                                                        deps, independent=columns)
                outputs.append(self.vector(f"read_{t}", CUDA, matrix,
                                           [self.previous_delta_state], independent=columns))
                if self.tile_tags is not None:
                    self.tile_tags[self.previous_delta_state] = {"position": t, "state": "recurrent_state"}
                    self.tile_tags[outputs[-1]] = {"position": t, "state": "recurrent_readout"}
        norm = self.norm("output_norm", gates, v, outputs)
        count = rows * vh * v
        z = sources("z")
        sig = self.sigmoid("z_silu", count, z)
        return self.vector("gated_output", CUDA, 2 * count, [norm, sig] + z)

    def _delta_chunk_wy(self, c_start, c, copies, k, v, channels, qk, beta, g, decay):
        """Chunkwise WY Gated DeltaNet block (FLA chunk_gated_delta_rule): moves state GEMMs to TC."""
        strict_pairs = c * (c - 1) // 2
        causal_pairs = c * (c + 1) // 2
        # 1. Intra-chunk cumulative log-decay and pairwise causal decay matrix Gamma_{i,j} = exp(g_i - g_j).
        cumsum = self.vector(f"chunk_cumsum_{c_start}", CUDA, copies * c, [g, decay], independent=copies)
        exp_g = self.vector(f"chunk_exp_g_{c_start}", self.function_units["exp"], copies * c, [cumsum])
        diff = self.vector(f"chunk_decay_diff_{c_start}", CUDA, copies * strict_pairs, [cumsum], copies * c * c)
        gamma = self.vector(f"chunk_decay_gamma_{c_start}", self.function_units["exp"],
                            copies * strict_pairs, [diff], copies * c * c)
        # 2. WY representation: A = strict_tril(diag(beta) * (K K^T * Gamma)), T = (I + A)^{-1}.
        wy_kk = self.gemm(f"wy_kk_{c_start}", c, c, k, [qk], copies,
                          useful=2 * copies * strict_pairs * k, attention_product="delta_wy")
        wy_scale = self.vector(f"wy_scale_{c_start}", CUDA, 2 * copies * strict_pairs,
                               [wy_kk, beta, gamma], 2 * copies * c * c)
        wy_solve = self.vector(f"wy_solve_{c_start}", CUDA, copies * (c * (c - 1) * (c + 1) // 6),
                               [wy_scale], independent=copies * c)
        wy_bkv = self.vector(f"wy_beta_kv_{c_start}", CUDA, copies * c * (2 * k + v),
                             [channels, qk, beta, exp_g])
        wy_w = self.gemm(f"wy_w_{c_start}", c, k, c, [wy_solve, wy_bkv], copies, attention_product="delta_wy")
        wy_u = self.gemm(f"wy_u_{c_start}", c, v, c, [wy_solve, wy_bkv], copies, attention_product="delta_wy")
        # 3. Inter-chunk state correction and readout.
        has_prior = self.previous_delta_state is not None or self.shape.past_tokens > 0
        prior_deps = [self.previous_delta_state] if self.previous_delta_state is not None else []
        if has_prior:
            chunk_ws = self.gemm(f"chunk_ws_{c_start}", c, v, k, [wy_w] + prior_deps, copies,
                                 attention_product="delta_wy")
            v_new = self.vector(f"chunk_v_corr_{c_start}", CUDA, copies * c * v, [wy_u, chunk_ws])
            q_dec = self.vector(f"chunk_q_decay_{c_start}", CUDA, copies * c * k, [qk, exp_g])
            chunk_qs = self.gemm(f"chunk_qs_{c_start}", c, v, k, [q_dec] + prior_deps, copies,
                                 attention_product="delta_wy")
        else:
            v_new = wy_u
            chunk_qs = None
        # 4. Inter-chunk state update: S_t = exp(g_last) * S_{t-1} + K_dec^T V_new.
        k_dec = self.vector(f"chunk_k_decay_{c_start}", CUDA, copies * c * k, [qk, gamma])
        state_mm = self.gemm(f"chunk_state_mm_{c_start}", k, v, c, [k_dec, v_new], copies,
                             attention_product="delta_wy")
        if has_prior:
            self.previous_delta_state = self.vector(f"chunk_state_upd_{c_start}", CUDA, copies * k * v,
                                                    [state_mm, exp_g] + prior_deps, independent=copies * v)
        else:
            self.previous_delta_state = state_mm
        # 5. Intra-chunk attention output: (Q K^T * M_causal * Gamma) V_new (+ Q_dec S_{t-1}).
        chunk_qk = self.gemm(f"chunk_qk_{c_start}", c, c, k, [qk], copies,
                             useful=2 * copies * causal_pairs * k, attention_product="delta_wy")
        chunk_mask = self.vector(f"chunk_qk_mask_{c_start}", CUDA, copies * causal_pairs,
                                 [chunk_qk, gamma], copies * c * c)
        chunk_pv = self.gemm(f"chunk_pv_{c_start}", c, v, c, [chunk_mask, v_new], copies,
                             attention_product="delta_wy")
        if chunk_qs is not None:
            chunk_out = self.vector(f"chunk_out_{c_start}", CUDA, copies * c * v, [chunk_qs, chunk_pv])
        else:
            chunk_out = chunk_pv
        if self.tile_tags is not None:
            self.tile_tags[self.previous_delta_state] = {"state": "recurrent_state"}
            self.tile_tags[chunk_out] = {"state": "recurrent_readout"}
        return chunk_out

    def full_attention(self, start, length, projections, linear_block, kv_block, padded_kv_tokens=None,
                       projection_offset=0):
        shape, model = self.shape, self.model
        physical_kv = shape.kv_tokens if padded_kv_tokens is None else padded_kv_tokens
        if physical_kv < shape.kv_tokens:
            raise ValueError("padded KV length must cover every logical key")
        copies = shape.batch * model.num_q_heads
        rows = copies * length
        width = model.head_dim
        self.group = "attention"
        self.prefix = f"q{start}/attn/"
        q = projection_deps(projections, "q", start, start + length, linear_block, projection_offset)
        # Cached positions are ready at time zero. New K/V come from their producer blocks.
        def producers(lo, hi, part):
            lo = max(0, lo - shape.past_tokens)
            hi = min(hi, shape.kv_tokens) - shape.past_tokens
            return projection_deps(projections, part, lo, hi, linear_block, projection_offset)

        def valid_pairs(lo, hi):
            hi = min(hi, shape.kv_tokens)
            if not model.causal:
                return length * (hi - lo), length
            limits = (min(hi, shape.past_tokens + pos + 1) - lo for pos in range(start, start + length))
            pairs = live = 0
            for count in limits:
                pairs += max(0, count)
                live += count > 0
            return pairs, live

        if shape.resolved_attention_impl == "unfused":
            keys = physical_kv
            pairs, live = valid_pairs(0, keys)
            score = self.score(length, keys, pairs, copies, q + producers(0, keys, "k"))
            _, exp, total = self.softmax(length, keys, pairs, copies, score, live_rows=live)
            inv = self.vector("reciprocal", self.function_units["rcp"], rows, [total])
            prob = self.vector("probability", CUDA, copies * pairs, [exp, inv], rows * keys)
            return self.gemm("pv_matmul", length, width, keys, [prob] + producers(0, keys, "v"),
                             copies, attention_product="pv", useful_pairs=copies * pairs)

        limit = min(shape.kv_tokens, shape.past_tokens + start + length) if model.causal else shape.kv_tokens
        blocks = ceildiv(limit, kv_block)
        partitions = min(shape.partitions, blocks)
        materialize_probabilities = shape.resolved_attention_impl == "online"
        score_blocks = []
        states = []
        active_partition_rows = 0
        for partition in range(partitions):
            mx = total = output = None
            for block in range(partition * blocks // partitions, (partition + 1) * blocks // partitions):
                lo = block * kv_block
                hi = min(lo + kv_block, physical_kv)
                keys = hi - lo
                pairs, live = valid_pairs(lo, hi)
                self.prefix = f"q{start}/kv{lo}/"
                if mx is None:
                    active_partition_rows += live * copies
                begin = len(self.stages)
                score = self.score(length, keys, pairs, copies, q + producers(lo, hi, "k"))
                new_max, exp, local_sum = self.softmax(length, keys, pairs, copies, score, mx, live)
                if materialize_probabilities:
                    score_blocks.append((lo, keys, pairs, score))
                else:
                    pv = self.gemm("pv_matmul", length, width, keys, [exp] + producers(lo, hi, "v"),
                                   copies, attention_product="pv", useful_pairs=copies * pairs)
                if mx is not None:
                    delta = self.vector("max_delta", CUDA, live * copies, [mx, new_max], rows)
                    alpha = self.vector("alpha", self.function_units["exp"], live * copies, [delta], rows)
                    # One FFMA for alpha * old + local for each accumulator.
                    total = self.vector("sum_update", CUDA, live * copies, [alpha, total, local_sum], rows)
                    if not materialize_probabilities:
                        output = self.vector("output_update", CUDA, live * copies * width, [alpha, output, pv], rows * width)
                else:
                    total = local_sum
                    if not materialize_probabilities:
                        output = pv
                mx = new_max
                if self.tile_tags is not None:
                    tile = {"kv_start": lo, "kv_stop": min(hi, shape.kv_tokens), "kv_physical_stop": hi,
                            "partition": partition, "partitions": partitions}
                    for stage in self.stages[begin:]:
                        self.tile_tags[stage.name] = tile
                    for name, state in ((mx, "running_max"), (total, "running_sum"), (output, "output_accumulator")):
                        if name is not None:
                            self.tile_tags[name] = dict(tile, state=state)
            states.append((mx, total, output))
        self.prefix = f"q{start}/attn/"
        if len(states) > 1:
            begin = len(self.stages)
            # Each scalar max/sum reduces one row; output columns reduce independently.
            merge_max = self.vector("merge_max", CUDA, active_partition_rows - rows, [s[0] for s in states],
                                    rows * (partitions - 1), independent=rows)
            diff = self.vector("merge_delta", CUDA, active_partition_rows, [merge_max], rows * partitions)
            weights = self.vector("merge_exp", self.function_units["exp"], active_partition_rows, [diff], rows * partitions)
            # Each partition contributes one weighted dot-product term per row/coordinate.
            total = self.vector("merge_sum", CUDA, active_partition_rows, [weights] + [s[1] for s in states],
                                rows * partitions, independent=rows)
            output = self.vector("merge_output", CUDA, width * active_partition_rows,
                                 [weights] + [s[2] for s in states], rows * width * partitions, independent=rows * width)
            if self.tile_tags is not None:
                for stage in self.stages[begin:]:
                    self.tile_tags[stage.name] = {"merge": True, "partitions": partitions}
        inv = self.vector("reciprocal", self.function_units["rcp"], rows, [total])
        if materialize_probabilities:
            # The first pass streamed row maxima and sums. The second pass rereads
            # logits, writes normalized probabilities, then releases one PV GEMM.
            probabilities = []
            total_pairs = 0
            for lo, keys, pairs, score in score_blocks:
                self.prefix = f"q{start}/kv{lo}/"
                useful, allocated = copies * pairs, rows * keys
                begin = len(self.stages)
                sub = self.vector("final_subtract", CUDA, useful, [score, mx], allocated)
                exp = self.vector("final_exp", self.function_units["exp"], useful, [sub], allocated)
                prob = self.vector("probability", CUDA, useful, [exp, inv], allocated)
                if self.tile_tags is not None:
                    tile = self.tile_tags[score]
                    for stage in self.stages[begin:]:
                        self.tile_tags[stage.name] = tile
                probabilities.append(prob)
                total_pairs += pairs
            self.prefix = f"q{start}/attn/"
            return self.gemm("pv_matmul", length, width, sum(keys for _, keys, _, _ in score_blocks),
                             probabilities + producers(0, limit, "v"),
                             copies, attention_product="pv", useful_pairs=copies * total_pairs)
        return self.vector("normalize_output", CUDA, rows * width, [inv, output])

    def readout(self, rows, vocab):
        self.group = "readout"
        norm = self.norm("final_norm", rows, self.model.hidden_size, [])
        logits = self.gemm("lm_head", rows, vocab, self.model.hidden_size, [norm])
        return self.vector("argmax", CUDA, rows * (vocab - 1), [logits], independent=rows)

    def finish(self, start, length, attention):
        model = self.model
        rows = self.shape.batch * length
        self.prefix = f"q{start}/"
        self.group = "output"
        width = (model.linear_num_value_heads * model.linear_value_head_dim if self.linear
                 else model.num_q_heads * model.head_dim)
        out = self.gemm("output_proj", rows, model.hidden_size, width, attention)
        residual = self.vector("attention_residual", CUDA, rows * model.hidden_size, [out])
        if self.shape.include_mlp:
            self.group = "mlp"
            norm = self.norm("mlp_norm", rows, model.hidden_size, [residual])
            inner = model.intermediate_size
            gate = self.gemm("gate", rows, inner, model.hidden_size, [norm])
            up = self.gemm("up", rows, inner, model.hidden_size, [norm])
            elements = rows * inner
            neg = self.vector("negate", CUDA, elements, [gate])
            exp = self.vector("silu_exp", self.function_units["exp"], elements, [neg])
            denom = self.vector("plus_one", CUDA, elements, [exp])
            inv = self.vector("silu_reciprocal", self.function_units["rcp"], elements, [denom])
            act = self.vector("silu_gate", CUDA, 2 * elements, [inv, up, gate])
            down = self.gemm("down_proj", rows, model.hidden_size, inner, [act])
            self.vector("mlp_residual", CUDA, rows * model.hidden_size, [down])


def build_attention_graph(model: ModelConfig, shape: AttentionShape, resources: ResourceModel,
                          scope: str = "block", layer_index: int = 0) -> TaskGraph:
    """One layer, with attention heads aggregated and explicit token/KV dependencies."""
    if scope not in ("qkv", "attention", "block", *OPERATOR_SCOPES):
        raise ValueError(f"unknown operator scope: {scope}")
    if scope in MLP_SCOPES:
        shape = replace(shape, include_mlp=True)
    builder = BlockBuilder(model, shape, resources, layer_index)
    builder.dequant_group_rows = shape.batch * shape.query_tokens
    if scope in ("q_proj", "k_proj", "v_proj") and builder.packed_qkv:
        raise ValueError(f"{scope} is packed in this layout; select --qkv-layout separate")
    q_block = shape.q_block or resources.tiles.attention_q
    kv_block = shape.kv_block or resources.tiles.attention_kv
    chunks = range(0, shape.query_tokens, q_block)
    if len(chunks) > MAX_STAGES:
        raise ValueError("too many query blocks; increase q_block")
    linear_block = shape.linear_block or resources.tiles.tc_m
    linear_starts = range(0, shape.query_tokens, linear_block)
    projections = {start: builder.project(start, min(linear_block, shape.query_tokens - start))
                   for start in linear_starts}
    if scope != "qkv" and scope not in PROJECTION_SCOPES:
        outputs = {}
        for start in chunks:
            length = min(q_block, shape.query_tokens - start)
            outputs[start] = builder.attention(start, length, projections, linear_block, kv_block)
        if scope == "block" or scope in ("output_proj", "residual", *MLP_SCOPES):
            for start in linear_starts:
                length = min(linear_block, shape.query_tokens - start)
                deps = [outputs[q] for q in range(start // q_block * q_block, start + length, q_block)]
                builder.finish(start, length, deps)
    if scope == "block":
        return TaskGraph(tuple(builder.stages))
    selection = isolate(builder.stages, scope)
    if selection.stages:
        return selection
    if scope in ("qkv_split", "qkv_bias"):
        # A metadata-only split or absent bias participates in no resource pool.
        return TaskGraph((Stage(scope + ".noop", CUDA, 0, 0, operator="qkv", kernel=scope),))
    raise ValueError(f"operator {scope!r} is absent from this layer/configuration")


def summarize_graph(graph: TaskGraph) -> dict[ResourceKind, WorkSummary]:
    totals = {kind: [0, 0] for kind in ResourceKind}
    for stage in graph:
        totals[stage.resource][0] += stage.useful_work
        totals[stage.resource][1] += stage.allocated_work
    return {kind: WorkSummary(*work) for kind, work in totals.items()}


def gemm_work_report(graph: TaskGraph) -> dict:
    """Report executed native tiles and count the QK/PV pair planes independently."""
    stages = {}
    pairs = {product: {"useful": 0, "allocated": 0} for product in ("qk", "pv")}
    total_tiles = 0
    for stage in graph:
        gemm = stage.gemm_metadata
        if gemm is None:
            continue
        grid = gemm.grid_mnk
        padded = tuple(count * size for count, size in zip(grid, gemm.tile_mnk))
        output_tiles = gemm.copies * grid[0] * grid[1]
        mma_tiles = output_tiles * grid[2]
        total_tiles += mma_tiles
        entry = dict(shape_mnk=gemm.shape_mnk, tile_mnk=gemm.tile_mnk, padded_mnk=padded, grid_mnk=grid,
                     copies=gemm.copies, output_tiles=output_tiles, mma_tiles=mma_tiles)
        if gemm.attention_product in ("qk", "pv"):
            # QK reduces the head dimension (K); PV reduces the key sequence (K).
            padded_keys = padded[1] if gemm.attention_product == "qk" else padded[2]
            allocated_pairs = gemm.copies * padded[0] * padded_keys
            entry.update(attention_product=gemm.attention_product, useful_pairs=gemm.useful_pairs,
                         allocated_pairs=allocated_pairs)
            counts = pairs[gemm.attention_product]
            counts["useful"] += gemm.useful_pairs
            counts["allocated"] += allocated_pairs
        elif gemm.attention_product is not None:
            entry["attention_product"] = gemm.attention_product
        stages[stage.name] = entry
    return {"mma_tiles": total_tiles, "attention_pairs": pairs, "stages": stages}
