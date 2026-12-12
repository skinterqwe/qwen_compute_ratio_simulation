# Qwen 模型 Tensor Core、CUDA Core 与 SFU 算力配比仿真计划

## 当前实现与实验入口

单算子、token 块流水和 Prefill/Decode 竞争均有可执行的 DES 和回归测试。默认模型预设为 Qwen3.8-27B。它包含 48 个 Gated DeltaNet/linear attention 层和 16 个 full attention 层，代表层由 `layer_index=0` 与 `layer_index=3` 选择。混合基准逐层展开，共享资源的时序由调度器决定。独跑基线及迭代式 continuous batching 在同构层屏障处使用精确层折叠。服务实验支持跨请求 GEMM、chunked Prefill、开环/闭环到达，搜索支持 SLO、归一化目标和 Pareto 导出。[复现命令与假设](README.md)

A100/H100 预设提供峰值参考。Qwen3.8 linear attention 当前采用 FP32 状态更新的逐 token recurrence 近似，full attention 使用模型配置的 head、KV head 和 rotary dimension。共享发射间隔和驻留上限可选配。Phase 5 另提供基于公开设备数据的有限带宽与发射计时模型；面积和功耗密度仍需独立校准。[峰值配比图](reports/qwen38_peak_ratios.png)

## 1. 目标与问题定义

目标是在固定硬件预算下，评估不同 Tensor Core、CUDA Core、SFU 配比对 Qwen 模型的影响，并逐步扩展到 token 并行以及 Prefill/Decode 混合执行。

第一版明确定位为 **Compute-Only Ceiling** 仿真。它用于研究计算资源配比、依赖关系、tile 填充和资源重叠形成的理想计算上界。存储带宽、kernel launch、同步、互联和 DVFS 作为后续硬件校准项加入。

### 1.1 算力配比和硬件代价

`r_i` 表示硬件预算占比，不直接表示有效 FLOP 占比。

$$
r_{TC}+r_{CUDA}+r_{SFU}=1
$$

为每类资源定义单位预算吞吐系数 `κ_i`，并使用总预算 `B_total` 计算有效吞吐率。

$$
C_i=\kappa_i r_i B_{total}
$$

`B_total` 可以表示面积、功耗或归一化硬件预算。`κ_i` 必须与工作量单位匹配，默认资源工作量使用以下单位。

| 资源 | 工作量单位 | `κ_i` 的含义 |
|---|---|---|
| Tensor Core | FP16、BF16 或 FP8 矩阵 FLOP，每个 FMA 计两个 FLOP | 单位预算下的矩阵计算吞吐 |
| CUDA Core | 标量指令结果，MUL、ADD、FFMA 各计一个结果，按向量宽度填充 | 单位预算下的通用计算吞吐 |
| SFU | exp、reciprocal、rsqrt、sin/cos 等指令操作 | 单位预算下的特殊函数吞吐 |

`κ_i` 可以使用目标 GPU 的实测微基准或公开峰值吞吐作为锚点。FP16、BF16、FP8 等 dtype 需要分别配置，因为它们会改变 Tensor Core 吞吐而通常不同比例地改变 CUDA Core 和 SFU 吞吐。

### 1.2 第一版边界条件

- 存储容量无限
- 存储访问延迟为 0
- 存储带宽暂时设为无限
- Tensor Core、CUDA Core、SFU 建模为三个可并行运行的资源池
- 可选启用跨池共享派发间隔和驻留上限，实验默认使用独立资源池
- 操作到资源的映射保持可配置
- 工作量同时记录 useful work 和 tile padding 后的 allocated work

无限存储和零访存延迟不会产生真实硬件的 Decode TPOT。Phase 3 的结果用于比较理想计算上界和资源干扰趋势，不能直接作为真实设备的绝对性能预测。

### 1.3 多槽位资源池和占用率

每类资源 `i` 使用一个 Multi-Slot Pool。

- `M_i` 表示并行执行通道数
- `c_i=C_i/M_i` 表示单通道吞吐率
- `a_i(t)` 表示时刻 `t` 的活跃通道数

瞬时硬件忙碌占用率定义为

$$
u_i(t)=\frac{a_i(t)}{M_i}
$$

窗口 `[0,T]` 内的平均忙碌占用率为

$$
U_i=\frac{1}{T}\int_0^T u_i(t)\,dt
$$

若 `W_i,allocated` 是 tile 填充后的已分配工作量，则资源守恒为

$$
U_i C_i T=\sum W_{i,allocated}
$$

另外记录 tile 有效利用率。

$$
\eta_{tile,i}=\frac{W_{i,useful}}{W_{i,allocated}}
$$

`U_i` 表示硬件通道忙碌程度，`η_tile,i` 表示填充后真正完成有用工作的比例，`U_i η_tile,i` 表示有效算力利用率。`M_i` 和 `c_i` 必须在配比扫描前确定是固定值，还是随预算占比共同变化。

## 2. Phase 0 模型和资源参数化

**已完成。** 模型预设、工作负载和资源参数均可通过 CLI 或参数文件复现。验收覆盖资源映射、三种 full attention 实现、按请求/阶段合并、KV 分桶填充、可选共享发射与驻留限制。回归测试覆盖共享约束下的跨池派发时刻，以及 serving 合并组内 token 分块的工作量、填充和依赖。默认配置覆盖 Qwen3.8-27B 的八个场景；修订 FFMA 计费后重新生成归档。[参数与验收口径](README.md#phase-0-参数与验收) · [示例配置](configs/phase0.args)

### 2.1 Qwen 模型参数

使用可替换的 Qwen 配置文件，不把某个具体模型规模写死。主要参数包括：

- hidden size `D`
- layer 数量
- Q head 数量 `H_Q`
- KV head 数量 `H_KV`
- head dimension `D_H`
- GQA/MQA 配置
- `intermediate_size`
- `qkv_bias`
- `qk_norm`
- dtype，包括 FP16、BF16、FP8
- `rotary_dim`
- causal attention 配置
- RoPE 角度是否预计算

`qkv_bias`、`qk_norm` 和 dtype 必须显式配置。不同 Qwen 版本的默认值不同，不能在仿真器中硬编码。

### 2.2 工作负载参数

- batch size
- prefill token 数 `S`
- decode context length `L_past`
- chunked prefill 的 `S_chunk`
- 并发请求数
- prefill/decode 请求比例
- token block size
- query block size `B_q`
- KV block size `B_c`
- Attention 实现方式
- decode 是否启用 Split-K 或 FlashDecoding
- `include_mlp`
- RoPE 角度是否跨 Q/K head 复用
- linear 层的 token 合并规则
- attention 的 context length 分桶规则

Attention 实现至少支持 unfused attention、online softmax 和 FlashAttention。RoPE 支持预计算表和实时三角函数两种模式。

### 2.3 资源参数

- `B_total`
- `κ_TC`、`κ_CUDA`、`κ_SFU`
- `anchor_device`，例如 A100、H100 或 custom
- `M_TC`、`M_CUDA`、`M_SFU`
- 每类资源的单通道 tile 大小
- Tensor Core 的矩阵维度和 wave quantization
- CUDA Core 和 SFU 的向量宽度
- exp、reciprocal、rsqrt、sin/cos 的资源归属
- 可选的共享发射端和驻留槽位

## 3. Phase 1 单算子与 QKV 粒度仿真

**已完成。** 35 个单算子 scope 可独立执行。Qwen3.8-27B 的 Prefill 与 Decode 实验包含 128 组形状、算子和实现组合、2664 个实测配比点。统一硬件参考用于比较融合和三种 Attention 算法；逐点验收涵盖延迟下界、槽位积分、有效工作量、tile 填充和因果对数。[使用说明](README.md#phase-1-单算子实验) · [逐算子结果](results/qwen3.8-27b/phase1/operators.csv)

### 3.1 Attention 算子目录

| 算子 | 主要计算 | 默认资源 |
|---|---|---|
| RMSNorm | reduction、rsqrt、scale | CUDA + SFU |
| Q projection | GEMM | Tensor Core |
| K projection | GEMM | Tensor Core |
| V projection | GEMM | Tensor Core |
| QKV split、bias | 向量操作 | CUDA Core |
| QK-Norm | per-head reduction、rsqrt、scale | CUDA + SFU |
| RoPE | 乘加、sin/cos | CUDA Core + SFU |
| `QK^T` | GEMM | Tensor Core |
| scale、causal mask | 向量操作 | CUDA Core |
| softmax reduction | max/sum reduction | CUDA Core |
| softmax exp | exp | SFU |
| softmax reciprocal | per-row reciprocal | SFU 或 CUDA Core |
| `PV` | GEMM | Tensor Core |
| output projection | GEMM | Tensor Core |
| residual | 向量加法 | CUDA Core |
| gate projection、up projection | GEMM | Tensor Core |
| SwiGLU SiLU | exp、乘法、除法 | SFU + CUDA Core |
| down projection | GEMM | Tensor Core |

Phase 1 和 Phase 2 可以关闭 MLP 以专注 Attention。进入端到端 Phase 3 配比搜索时，必须提供 `include_mlp=true` 的模式。

### 3.2 工作量口径

每个算子同时生成 useful work 和 allocated work。

$$
W=(W_{TC},W_{CUDA},W_{SFU})
$$

Q projection 的 useful FLOP 为

下面公式中的 `S` 表示当前进入线性层的 token 数。Prefill 时为 prompt token 数，Decode 时通常为每个请求的 1 个新 token，批处理后使用合并 token 数。

$$
W_{Q,useful}=2BSD(H_QD_H)
$$

这里的 Q 公式只计 query 分支。Qwen3.8 全注意力采用 Q 与输出门拼接投影，实际输出宽度为 `2 H_Q D_H`。

K、V projection 的 useful FLOP 为

$$
W_{K,useful}=W_{V,useful}=2BSD(H_{KV}D_H)
$$

QKV projection 的 allocated work 由硬件矩阵 tile 向上取整后计算。对于矩阵维度 `M,N,K`，需要记录实际执行的 padded tile 数和对应的 `W_allocated`，而不是只使用逻辑矩阵的 FLOP 数。

### 3.3 Causal Attention 工作量

定义 query 相对位置为 `q=0...S_Q-1`，历史长度为 `L_past`。有效 query-key 对数量为

$$
N_{pair,useful}=\sum_{q=0}^{S_Q-1}\min\left(S_K,L_{past}+q+1\right)
$$

因此 QK 和 PV 的 useful FLOP 为

$$
W_{QK,useful}=W_{PV,useful}=2BH_QN_{pair,useful}D_H
$$

完整非 causal 计算使用 `S_Q S_K` 个 query-key 对。对 chunked prefill，若 `S_K=L_past+S_chunk`，则

$$
N_{pair,useful}=S_{chunk}(L_{past}+1)+\frac{S_{chunk}(S_{chunk}-1)}{2}
$$

对于 FlashAttention，完全被 causal mask 屏蔽的 KV tile 不执行，部分重叠的边界 tile 仍按实际 tile 填充计入 `W_allocated`。`N_pair,useful` 和 `N_pair,allocated` 分开保存。

### 3.4 Softmax、Norm 和 RoPE 工作量

softmax row 数为

$$
N_{row}=BH_QS_Q
$$

每行最终计算一次 reciprocal（共 `N_row` 次）。Unfused 和两遍 online 实现按分数元素乘该倒数；Flash 实现则缩放每行的 `D_H` 个输出分量。exp 次数等于实际执行的有效或 padded softmax element 数，取决于 kernel 实现。

RMSNorm 的 rsqrt 次数是 per-token 的 `BS`。QK-Norm 的 rsqrt 次数按 Q/K head vector 统计，通常为 `B S (H_Q+H_KV)`。

RoPE 实时模式下，同一 `(batch, position, rotary dimension)` 的 sin/cos 可以在 Q/K head 间共享。SFU 工作量根据 `reuse_rope_angles` 配置统计，不能按所有 Q/K head 重复计算。预计算表模式的 RoPE SFU 工作量为 0，但乘加和访存依赖仍保留在算子图中。

output projection 的 useful FLOP 为

$$
W_{O,useful}=2BS_Q(H_QD_H)D
$$

### 3.5 FlashAttention Online Softmax 工作量

online softmax 需要显式记录每个 query row 在 KV block 之间的状态更新。

- 每个有历史状态的 KV block 计算 `α=exp(m_old-m_new)`，计入 SFU
- 每个 KV block 对输出 tile `O_i` 执行重缩放，计入 CUDA Core
- 每个 query row 最后执行一次 reciprocal
- 完全被 causal mask 屏蔽的 KV block 不生成这些工作
- 边界 KV block 的填充和有效 element 分开计数

因此 FlashAttention 的额外 SFU、CUDA 和 per-row 工作量由 `B_q`、`B_c` 和实际执行的 KV block 数生成。

### 3.6 SwiGLU 工作量

当 `include_mlp=true` 时，加入 gate、up、down 三个 GEMM。

$$
W_{gate,useful}=W_{up,useful}=2BSD\,I
$$

$$
W_{down,useful}=2BSI\,D
$$

其中 `I=intermediate_size`。SiLU 的 exp 按 activation element 统计，门控乘法和除法按 CUDA Core 或配置的 SFU 指令统计。

### 3.7 解析下界和 Span

只使用吞吐下界会忽略算子内部依赖。首先计算基于 allocated work 的吞吐下界。

$$
T_{throughput}=\max_i\frac{W_{i,allocated}}{C_i}
$$

再计算依赖 DAG 的关键路径 Span。对路径上的 stage `e`，以该 stage 的 allocated work、占用 slot 数和单 slot 吞吐率计算。`s_e` 表示该 stage 同时占用的 slot 数。单 tile stage 通常有 `s_e=1`，能够跨多个 slot 并行的归约或矩阵阶段才使用更大的 `s_e`。

$$
T_{span}=\max_{p\in Paths}\sum_{e\in p}\frac{w_{e,allocated}}{s_e c_{resource(e)}}
$$

单算子的解析下界为

$$
T_{lower}=\max\left(T_{throughput},T_{span}\right)
$$

该下界用于快速扫描算力配比，也用于校验离散事件仿真。

### 3.8 单算子事件仿真

每个资源池使用多槽位模型。任务只占用分配到的 slot，不会因为一个 tile 就占用整个资源池。

softmax 可以拆成以下阶段：

```text
max reduction
    -> subtract
    -> exp
    -> sum reduction
    -> reciprocal
    -> scale
```

TC、CUDA、SFU 资源池分别维护就绪队列。不同资源池可以同时执行不同阶段，资源池内部按照 tile 粒度分配 slot。

分离 Q/K/V 和 fused QKV 的差异由三部分产生：

- Q、K、V 输出矩阵的 tile padding
- Q/K/V tile 的依赖释放时间
- fused kernel 内部阶段和跨 tile 流水

### 3.9 Phase 1 输出

- 单算子 latency
- `T_throughput`、`T_span` 和事件仿真 latency
- TC、CUDA、SFU 平均忙碌占用率
- 瞬时活跃 slot 数
- tile 有效利用率
- 有效算力利用率
- 资源等待时间
- 关键路径
- 不同算力配比下的瓶颈资源
- 分离 Q/K/V 和 fused QKV 的差异
- unfused attention、online softmax 和 FlashAttention 的差异

## 4. Phase 2 不同 token 的并行

**已完成。** `--scope tokens` 提供带请求、token 范围、批组、KV 分区和输出状态的单层 DAG，可导出逐 token 延迟、算子等待、槽位占用、跨 token 重叠及关键路径。Qwen3.8-27B 的 20 组 Prefill、Decode、Split-K 与异长批次实验共测量 2440 个配比点。对照实验使用相同工作与硬件，并逐项校验输出 token 覆盖、资源守恒、依赖时序、批组填充和工作量下界。[口径与复现](README.md#phase-2-跨-token-的单层流水) · [实验结果](results/qwen3.8-27b/phase2/layers.csv)

### 4.1 Token/tile 级 DAG

将一个任务节点表示为

```text
(request, layer, token_block, operator, tile)
```

节点还需要保存：

- useful work
- allocated work
- tile shape 和 padding
- 资源类型和所需 slot 数
- 前置依赖
- 输出 token、attention row 或中间状态
- 所属 batch group

### 4.2 跨 token 和跨算子并行

需要同时建模以下关系：

- 同一 token 内的 `QKV -> RoPE -> QK -> softmax -> PV -> output projection` 流水
- 不同 token 的 Q、K、V projection 并行
- 不同 token 的 QK tile 并行
- 不同 attention row 的 softmax 并行
- TC、CUDA、SFU 在不同 token 或不同 tile 上重叠执行
- causal mask 对 query-key tile 的跳过和边界填充

对于 prefill，需要考虑 Q/K/V block 的生成进度。对于 online softmax 和 FlashAttention，需要按 key block 建模每个 query row 的 running max、running sum 和输出重缩放。

### 4.3 Decode Split-K 和 FlashDecoding

单 token decode 每个 head 只有一个 query row。长 context 下需要支持沿 `S_K` 切分的 Split-K 或 FlashDecoding。

- 每个 key partition 独立生成局部 `(m,l,O)` 状态
- 局部状态按 LSE 规则做最终合并
- 合并阶段的 reduction、exp、reciprocal 和 output rescale 计入 CUDA/SFU 工作量
- Split-K 的 partition 数作为 workload 参数
- 短 context 可以关闭 Split-K，避免无意义的归约开销

### 4.4 Continuous Batching 合并规则

- QKV、output projection 和 MLP 将形状兼容的请求沿 token 维拼接成 batched GEMM
- Attention 按请求独立执行，再按 query row 或 context length 分桶
- 不同 context length 的请求使用 padding 或分桶，padding 工作量计入 `W_allocated`
- Prefill token 和 decode token 是否放入同一 GEMM batch 作为独立配置
- 每个 batch group 记录合并前后的有效 token 数和 padding 比例

### 4.5 Phase 2 输出

- token 级 latency
- 每个算子的排队时间
- layer 级流水效率
- TC、CUDA、SFU 的重叠比例
- batch size、token block size 和 context bucket 对资源占用的影响
- padding ratio 和 tile 有效利用率
- Split-K 的并行收益和归约开销
- 短序列、长序列和单 token decode 下的配比变化
- 关键路径随 token 并行度的变化

这一阶段使用离散事件仿真，解析模型作为校验和快速估算工具。

## 5. Phase 3 Prefill/Decode 混合

**已完成。** Qwen3.8-27B 全部 64 层的服务实验覆盖静态/连续合批、开环/闭环、Prefill 分块与共享线性层。资源队列支持 FIFO、两种优先级、按 token 加权、时间片和公平调度，并单列波次内抢占对照。验收核对完整请求生命周期、两阶段独跑基线、同配比吞吐与槽位时间积分、多个策略的三目标非支配点。[实验结果与复现](README.md#phase-3-全网-prefilldecode-服务实验) · [策略与配比图](reports/phase3_tradeoffs.png)

### 5.1 完整 Transformer block

Attention-only 模式用于研究 Attention 子系统。端到端配比搜索必须使用 `include_mlp=true`，模型图至少包含：

```text
RMSNorm
  -> QKV
  -> RoPE
  -> Attention
  -> output projection
  -> residual
  -> RMSNorm
  -> gate/up projection
  -> SiLU and gate
  -> down projection
  -> residual
```

这样可以纳入 SwiGLU 的 Tensor Core GEMM 和 SiLU 的 SFU/CUDA 工作量。

### 5.2 Prefill 请求图

```text
prompt
  -> 多 token QKV
  -> 多 token attention
  -> 多层 Transformer block
  -> 首 token
```

Prefill 侧重点是大矩阵、高 token 并行度和 causal attention 的三角形计算量。

### 5.3 Decode 请求图

```text
KV cache
  -> 当前 token QKV
  -> 当前 token 对历史 KV 做 attention
  -> 多层 Transformer block
  -> 下一个 token
```

Decode 侧重点是小矩阵、长上下文、tile padding、Split-K 和多请求 continuous batching。

### 5.4 两层调度模型

请求编排层和资源队列层分开配置。

请求编排层包括：

- static batching 或 continuous batching
- prefill chunk size
- Prefill 和 Decode 是否合并到同一线性层 batch
- closed-loop 固定并发
- open-loop 泊松到达和指定 QPS

资源队列层包括：

- Prefill 优先
- Decode 优先
- 按 token 数加权
- 时间片调度
- 资源公平调度

时间片默认采用非抢占式 tile 边界切换。抢占式调度作为单独实验，不和非抢占式结果混合。

### 5.5 Phase 3 输出

- Prefill latency
- TTFT
- Decode TPOT 或 ITL
- 请求吞吐率
- Prefill 吞吐率
- Decode 吞吐率
- 三类资源的平均忙碌占用率
- 三类资源的瞬时活跃 slot 数
- tile 有效利用率
- Prefill 对 Decode 的干扰
- Decode 对 Prefill 的干扰
- 不同调度策略下的 Pareto 曲线

## 6. DES 规模控制

Attention 的 token、head、query block 和 KV block 数量会快速放大事件数量。仿真器必须在建模初期加入规模控制。

### 6.1 Layer Folding

默认只对 1 至 2 个代表层做精细 token/tile DES，再在层结构相同且没有跨层流水时将稳态结果外推到全部层。

完整展开所有 layer 作为验证模式，用于检查层间异构、首层/末层差异和特殊调度。

### 6.2 Macro-Tile

提供可配置的 Macro-Tile，将多个同构 head、query block 或 KV block 聚合成一个调度节点。每次增大聚合粒度时，比较 latency、占用率和配比 Pareto 前沿，直到结果收敛。

### 6.3 两阶段搜索

1. 使用解析模型对完整 workload、完整 layer 数和大范围配比做粗粒度扫描
2. 仅对候选区域、Pareto 前沿和代表性 workload 运行细粒度 DES
3. 对不同 Macro-Tile、Layer Folding 和 Split-K 参数做收敛性验证

事件预算和最大内存占用写入仿真配置。超过预算时自动切换到更大的 Macro-Tile 或 Layer Folding 模式，并记录降阶方式。

## 7. Phase 4 算力配比搜索

**已完成。** 完整模型与 Attention-only 对照覆盖 6 种负载和 FP16/BF16/FP8。两阶段搜索对全体场景使用相同预算设计，并用乐观界复核 SLO、Pareto 前沿与 minimax 折中。敏感性实验对 κ、槽位、分块和 Split-K 做单因素扰动并复核 64 层折叠。[Phase 4 复现与限定条件](README.md#phase-4-跨负载算力配比搜索) · [各场景选点](results/qwen3.8-27b/phase4/summary.csv)

对满足以下约束的预算配比进行扫描。

$$
r_{TC}+r_{CUDA}+r_{SFU}=1
$$

第一阶段使用解析模型全网格粗扫。第二阶段围绕候选区域和 Pareto 前沿运行 DES。

每个配比至少运行以下场景：

- 单 token decode
- 短 prompt prefill
- 长 prompt prefill
- 短 context decode
- 长 context decode
- 多请求 continuous batching
- 多种 prefill/decode 比例
- `include_mlp=false` 的 Attention 子系统
- `include_mlp=true` 的完整 Transformer block
- FP16、BF16 和 FP8 配置

### 7.1 无量纲目标

TTFT、TPOT 和吞吐率先相对于参考配比或参考硬件归一化。

$$
J=\alpha\frac{TTFT}{TTFT_{ref}}+\beta\frac{TPOT}{TPOT_{ref}}-\gamma\frac{Throughput}{Throughput_{ref}}
$$

权重只用于生成单一排序，最终结果同时保留完整 Pareto 前沿。

### 7.2 SLO 约束模式

建议增加以下约束优化模式。

$$
\max Throughput
$$

满足

$$
TTFT\leq T_1,\qquad TPOT\leq T_2
$$

### 7.3 可视化

- 三元热力图或三元等高线图展示 `r_TC`、`r_CUDA`、`r_SFU`
- 标出目标 GPU 参考点
- 绘制每个 workload 的 Pareto 前沿
- 单独绘制 tile 有效利用率和资源忙碌占用率
- 将 Attention-only 和完整 MLP 模式分开展示

## 8. 实施顺序和验收标准

### 8.1 实施顺序

1. 完成工作量单位、`κ_i` 和硬件预算模型
2. 完成 Qwen 配置、算子目录和 tile quantization
3. 完成多槽位资源池和单算子解析模型
4. 完成单算子事件仿真与资源守恒测试
5. 完成 token/tile DAG、Layer Folding 和 Macro-Tile
6. 完成 Prefill、Decode、Split-K 和 continuous batching
7. 完成 `include_mlp` 和 SwiGLU 工作量
8. 完成配比搜索、Pareto 分析和敏感性分析
9. 根据真实硬件数据加入共享发射端、驻留限制、同步和带宽模型

### 8.2 定量验收标准

- 工作量公式与算子目录一致
- `W_useful` 不超过 `W_allocated`
- 资源守恒相对误差小于 `1e-6`
- 单任务 DES latency 与 `T_span` 在纯串行测试中严格匹配
- 资源吞吐受限时，DES 结果收敛到 `T_throughput`
- 所有任务依赖满足后才进入资源池
- TC、CUDA、SFU 可以在时间线上重叠执行
- `U_i`、`η_tile,i` 和有效算力利用率满足定义
- Q/K/V、Attention、MLP、Prefill、Decode 均可独立统计
- 极小矩阵可以复现 tile padding 导致的有效利用率下降
- Split-K 结果在 partition 数变化时具有可解释的归约开销
- 结果可以生成单算子、token 级和请求级三类报告

### 8.3 Phase 5 硬件校准验收

**已完成。** 单设备物理模式使用 H100 SXM5 80 GB 与 A100 SXM4 80 GB 的吞吐参考、有限 HBM、共享发射与驻留估计、启动及可配置同步开销。Qwen3.8-27B 的 Prefill、缓存 Decode、连续合批运行完整文本主干。校验包括形状与 tile、权重及缓存字节、核组依赖、计算与访存重叠、64 层折叠和独立测量误差。另保留原计算上界作为对照。具体精度缺口（特别是 H100 FP8 的长上下文 Decode 高估）见[实测对照与复现说明](README.md#phase-5-硬件校准与有限-hbm)。

## 9. 工程目录与入口

```text
qwen_compute_ratio_simulation/
├── PLAN.md
├── README.md
├── pyproject.toml
├── configs/phase0.args
├── src/qwen_ratio_sim/
│   ├── cli.py, design.py, physical.py
│   ├── model.py, operators.py, catalog.py
│   ├── scheduler.py, queue_policy.py, serving.py
│   ├── design_search.py, design_workload.py, calibration.py, traffic.py, physical_timing.py
│   └── configs/    模型、硬件、校准与实验 JSON
├── reports/       实验脚本与绘图
├── results/       扫描数据、核验记录与历史基准
└── tests/         单元测试与端到端回归
```

`qwen-ratio` 运行仿真，`qwen-ratio design` 搜索跨负载配比，`qwen-ratio physical` 运行物理校准实验。绘图依赖可用 `pip install '.[plots]'` 安装。
