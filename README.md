# Qwen 算力配比仿真

在固定预算下扫描 Tensor Core、CUDA Core、SFU 的份额，用带依赖的离散事件仿真（DES）测量计算延迟、槽位占用和跨池并行。容量与带宽无限，访存和启动延迟为零。时间单位为归一化 tick。仿真器支持 Python 3.8+，核心只用标准库。

## Phase 4 跨负载算力配比搜索

**以两种完整 BF16 服务负载的最大相对耗时损失最小为目标，共用峰值配比为 TC ∶ CUDA ∶ SFU = 5632 ∶ 40 ∶ 1。** 它对应约 78.57%、17.86%、3.57% 的模型预算。TC 按矩阵 FLOP 计，CUDA 和 SFU 分别按标量操作和特殊函数结果计。两种负载采用相同的 64 层模型、闭环 4 请求、并发 2、连续合批和 FIFO。表中损失相对每个场景自己的最快设计计算。

| 完整 BF16 服务负载 | 场景最快峰值比 | 采用共同设计的耗时增幅 | 共同设计下的 TC / CUDA / SFU 忙碌占用 |
|---|---:|---:|---:|
| Prefill 较重，16/128-token prompt，每请求输出 3 个 token | 4871 ∶ 53.82 ∶ 1 | 5.90% | 67.7% / 38.3% / 22.0% |
| Decode 较重，1/3-token prompt，每请求输出 8 个 token | 13777 ∶ 53.82 ∶ 1 | 4.95% | 93.9% / 7.4% / 4.2% |

搜索也实测了 Phase 3 的两个专用最快点及共用点。新增候选把这两种服务场景的最坏损失从 6.16% 降到 5.90%。[共同设计排序](results/qwen3.8-27b/phase4/robust.csv) · [各场景最快、加权目标及 SLO 选点](results/qwen3.8-27b/phase4/summary.csv)

### 搜索范围和指标

- 6 种负载覆盖 16/512-token Prefill、128-token 历史上生成单个 token、4095-token 历史上的连续 Decode，以及两种连续批处理混合比例。每种负载均运行 BF16、FP16、FP8 与两种计算范围，共 36 个场景。完整模型包含 SwiGLU 和末端 LM head、argmax；Attention-only 模式的终点是第 64 层的 attention 残差。该模式输出速率以处理完的对应 token 位置计量。
- 所有场景共用一组预算坐标。在 H100 参考假设下，单位预算吞吐 κ 对 BF16/FP16 取 256/8/1，对 FP8 取 512/8/1。示例将参考预算三等分，固定槽数和 tile，按精度更换 TC 峰值。相同预算在 FP8 下可得到双倍的 TC 峰值；BF16 与 FP16 在本模型中有相同计时。精度结果描述理想计算吞吐，量化、格式转换、精度质量和真实芯片面积需另行评估。[三元预算图及硬件参考位置](reports/phase4_budget.png) · [槽位占用与 tile 有效利用率](reports/phase4_utilization.png)
- 先对预算单纯形做解析粗扫，再在各目标、Pareto 边界和服务折中点附近做两轮局部加密。相同层类型在层同步点折叠。Work–Span 给出每次迭代的耗时下界；固定的闭环入批序列使请求延迟窗口也可逐段求下界，从而得到输出吞吐上界。一个设计一旦入选，所有场景都在该预算点求 DES。FP16/BF16 同形状且有效峰值相同时复用同一次计算。
- 默认目标 `J = TTFT/TTFT_ref + ITL/ITL_ref − Throughput/Throughput_ref`，基准为当前场景在三等分预算下的实测值。纯 Prefill 省去 ITL 项，缓存 Decode 省去 TTFT 项，单个 Decode 步使用从就绪到输出的 TPOT。对每个场景分别报告最快点、最低 J 点、满足绝对 SLO 的最高吞吐点及完整非支配集。示例多数延迟限值取参考延迟的 0.8 倍；BF16/FP16 的 Prefill 较重服务显式采用平均 TTFT ≤ 480 亿 tick、ITL ≤ 82 亿 tick。该 BF16 场景的约束内最快比是 **5248 ∶ 52 ∶ 1**，ITL 从无约束最快点的 82.11 亿降至 81.75 亿 tick，吞吐下降 0.71%。[Pareto 图](reports/phase4_pareto.png) · [前沿数据](results/qwen3.8-27b/phase4/pareto.csv)
- 通过补测仍可能改善 SLO、最快点、加权目标、前沿或联合折中点的候选，对实际枚举的 237 个设计验证了最优性。每个场景有 191 个 DES 设计点；其余点的乐观界已经足以排除。结论限定在这组有限候选及已配置负载，连续预算空间还可继续加密。[各轮覆盖数](results/qwen3.8-27b/phase4/rounds.csv) · [全部解析点](results/qwen3.8-27b/phase4/analytic.csv) · [DES 数据](results/qwen3.8-27b/phase4/measured.csv)

### 单因素敏感性和复现

在独立的 22 个相同预算配比上做 38 组对照，共 836 次 DES，分别改变 κ、槽数、矩阵/Attention 分块、kernel 或 Split-K。固定预算 **77% / 19% / 4%** 时，TC 的 κ 减半使 Prefill 较重服务和长上下文 Decode 的耗时分别增加 **63.94%** 和 **95.51%**；SFU 的 κ 减半则分别增加 **16.93%** 和 **0.34%**。报告同时比较重新选点后的损失、前三名重合数和 Pareto 设计集合交并比。两项 64 层逐层执行对照复现层折叠计时。[逐点敏感性](results/qwen3.8-27b/phase4/sensitivity.csv) · [排名、前沿与收敛性](results/qwen3.8-27b/phase4/convergence.csv)

```bash
export PYTHONPATH=src
python3 -m qwen_ratio_sim.cli design
python3 -m qwen_ratio_sim.cli design --check
python3 reports/phase4_sensitivity.py
python3 reports/phase4_sensitivity.py --check
python3 reports/plot_phase4.py
```

已安装的 CLI 同样接受 `qwen-ratio design`。通过 `--config` 更换场景、绝对 SLO 与参考预算，`--weights` 调整 J，`--divisions` 和 `--refinements` 调整候选密度。`robust_names` 选择要共用同一硬件的场景，`seed_shares` 可加入已有设计。每个场景先做同构层折叠；开启 `--max-compiled-stages` 或 `--max-estimated-bytes` 后，构图前按预算估算，必要时共同放大 q/KV/linear 块以减少事件数。manifest 保留请求的分块、各次尝试和最终分块，同一场景的所有设计共用最终分块。内存预算约束的是每个编译负载的估算量。时延采用归一化 tick，存储容量及带宽无限，访存延迟为零。[默认实验配置](src/qwen_ratio_sim/configs/phase4.json) · [实际运行记录](results/qwen3.8-27b/phase4/manifest.json)

## Phase 3 全网 Prefill/Decode 服务实验

**在两种服务负载共同实测的 110 种硬件设计中，TC ∶ CUDA ∶ SFU ≈ 5793 ∶ 45.25 ∶ 1 的最大相对耗时损失最小，为 6.16%。** 两组都包含 Qwen3.8-27B 全部 64 层、SwiGLU、末端归一化、LM head 和 greedy argmax。采用闭环、4 个请求、并发 2、连续合批、Prefill 与 Decode 分组拼接线性层、FIFO 资源队列。目标是在相同计算预算下完成全部输出。粗扫后取各组最快点和折中点附近的候选，在两个负载上使用完全相同的采样集合。

| 服务负载 | Prompt 长度循环 | 每请求输出 / Prefill 块长 | 最快采样峰值比 | 共用 5793 ∶ 45.25 ∶ 1 的总耗时增幅 |
|---|---|---:|---:|---:|
| Prefill 较重 | 16、128 | 3 / 16 | 4871 ∶ 53.82 ∶ 1 | 4.63% |
| Decode 较重 | 1、3 | 8 / 2 | 13777 ∶ 53.82 ∶ 1 | 6.16% |

在折中点上，对实际有两阶段共存的迭代做同形状独跑对照。Prefill 较重场景中，Prefill 和 Decode 所经历的混合迭代时长分别为各自独跑的 1.28 倍和 2.22 倍。这里以该阶段参与的请求数加权，同一迭代中的请求统一释放输出。独立双队列实验还记录了以整请求 TTFT、Decode 步长和 ITL 计的双向干扰。[配比与策略曲线](reports/phase3_tradeoffs.png) · [统一配比排序](results/qwen3.8-27b/phase3/shared_hardware.csv) · [每个候选的实测结果](results/qwen3.8-27b/phase3/hardware.csv) · [独立请求组对照](results/qwen3.8-27b/phase3/interference.csv)

### 服务编排与资源队列

- `--scope serving --batching continuous` 在每个迭代边界接纳已到达请求。`--batching static` 待上一批全部完成后，用当时已经到达的请求组新批。两种编排都支持 `--chunk-size`、`--linear-merge all/phase/request`、开环泊松到达和闭环固定客户数。请求的上下文和 KV/DeltaNet 状态独立。默认按 tick 输入到达率，`--arrival open --arrival-qps Q --ticks-per-second F` 使用用户给定时钟换算为 Q/F 个请求每 tick。
- `--priority fifo/prefill/decode` 分别按就绪先后或指定阶段优先派发。涉及优先阶段的合并 GEMM 也可获得该优先级。`weighted` 按阶段所服务的 token 行数归一化资源池已用槽位时间，`fair` 直接按已用槽位时间调度。共享 GEMM 的槽位时间按两阶段的实际行数分摊。迭代式服务按代表层处理资源队列，每个层屏障后重新开始仲裁；独立队列 `mixed` 在整个展开的 DAG 上连续仲裁。
- `timeslice` 在竞争的任务类别之间轮转，在完整波次边界切换。`preemptive` 可在波次中途切换并恢复剩余服务，仿真按零上下文切换开销计。可指定 `--timeslice-ticks`，默认使用 `--max-waves-per-dispatch` 定义波次数。不同资源池独立运行，可选共享发射与驻留约束仍有效。报告中的主前沿使用 6 种非抢占策略，抢占实验另有对照数据。[策略采样](results/qwen3.8-27b/phase3/policies.csv) · [各策略及总体三目标前沿](results/qwen3.8-27b/phase3/pareto.csv) · [抢占对照](results/qwen3.8-27b/phase3/preemptive.csv)

### 请求指标与复现

`--phase3-metrics` 启用请求级指标及相同硬件、调度方式和输入形状下的独跑干扰对照。`--request-report PATH` 同时输出最快可行采样点的请求时刻与资源时间线。TTFT 从到达计至首 token，Prefill latency 从入批计至首 token，二者之差是入批等待。服务 TPOT 取首 token 之后相邻完成时刻的平均间隔。独立 `mixed` 模式下，已有缓存请求从当前 Decode 步开始计时，首步等待单列。吞吐率的统一分母为完整观测窗口；请求数、处理的 prompt token 数、Decode 输出数分别给出请求、Prefill、Decode 吞吐率。服务实验中首 token 由 Prefill 产生。

服务详细报告用代表层的 `slot_intervals` 和有序实例的 `start/end` 恢复绝对时刻的槽位数；到达空闲区间和发射冷却空隙的占用为零。可从时间线积分复核平均占用、峰值、allocated work 及 useful/allocated。静态/连续×开环/闭环对照保留了逐请求 CSV 和四份完整 JSON 压缩档。[接纳策略结果](results/qwen3.8-27b/phase3/admission.csv) · [逐请求指标](results/qwen3.8-27b/phase3/requests.csv) · [连续闭环时间线](results/qwen3.8-27b/phase3/closed_continuous.json.gz)

```bash
export PYTHONPATH=src
python3 -m qwen_ratio_sim.cli --scope serving --batching continuous --priority fair --prompts 16 128 --requests 4 --concurrency 2 --chunk-size 16 --decode-steps 3 --linear-merge phase --flash-attention --max-waves-per-dispatch 64 --sample-ratio 5792.61875148 45.254834 1 --request-report /tmp/qwen-requests.json
python3 reports/phase3_requests.py
python3 reports/phase3_requests.py --check
python3 reports/plot_phase3.py
```

## 独立请求组的峰值配比

在两组 64 层混合请求中，**TC ∶ CUDA ∶ SFU = 4096 ∶ 40.32 ∶ 1** 是共同评估过的配比中最大相对耗时损失最小的一点。与各自的最快采样点相比，256-token Prefill + 3 步 Decode 的总耗时增加 0.28%，32-token Prefill + 2 步 Decode 增加 0.78%。两组均使用 128-token Decode 历史、每组一个请求、Decode 优先。[主场景逐点数据](results/qwen3.8-27b/mixed.csv) · [短场景逐点数据](results/qwen3.8-27b/mixed_short.csv)

| 仿真范围 | 最短总时间对应的 TC ∶ CUDA ∶ SFU 峰值比 |
|---|---:|
| 单独 QKV 输入投影，两类层 | 1 ∶ 0 ∶ 0 |
| 线性 Attention 核心，64-token Prefill | 0 ∶ 37.33 ∶ 1 |
| 全 Attention 核心，64-token Prefill | 94.06 ∶ 3.17 ∶ 1 |
| 线性层 Attention 路径含投影与残差 | 2389 ∶ 80.63 ∶ 1 |
| 全注意力层 Attention 路径含投影与残差 | 3251 ∶ 6.86 ∶ 1 |
| 64 层含 MLP，256-token Prefill + 3 步 Decode | 5161 ∶ 47.03 ∶ 1 |
| 64 层含 MLP，32-token Prefill + 2 步 Decode | 4096 ∶ 34.56 ∶ 1 |

## Phase 2 跨 token 的单层流水

`--scope tokens` 模拟一次已经就绪的单层请求批次。默认使用 Qwen3.8-27B 的线性注意力层，`--layer-index 3` 选择全注意力层。每个请求的本层输入、旧 KV 或递归状态都在 tick 0 就绪。token 的完成时刻取其所在输出块完成 attention residual 的时刻；`--include-mlp` 将终点移至 MLP residual。同一块内的 token 可以同时完成。

| 单层工作负载 | 线性层 Attention 路径最快峰值比 | 全注意力层 Attention 路径最快峰值比 |
|---|---:|---:|
| 32-token Prefill | 2048 ∶ 64 ∶ 1 | 2787 ∶ 6.86 ∶ 1 |
| 512-token Prefill | 5574 ∶ 149.32 ∶ 1 | 4778 ∶ 9.33 ∶ 1 |
| 单步 Decode，128-token 历史 | 8848 ∶ 59.26 ∶ 1 | 16384 ∶ 18.66 ∶ 1 |

表中每个配比都在固定预算下以本层完成时间最短为目标，三项依次是 TC 矩阵 FLOP、CUDA 标量操作和 SFU 特殊函数结果每 tick。上述六组均含输入 Norm、所有投影、Attention 和残差，MLP 关闭。采用 BF16、TC/CUDA/SFU 槽数 8/8/4、`q_block=16`、`kv_block=64`、线性块宽 16 和 FIFO。DeltaNet 使用逐 token 的 FP32 状态更新，Full Attention 使用 Flash。异长合批的专门对照另启用 MLP 和 unfused Attention，以测量 KV padding。

**流水证据。** 在参考峰值比 256∶8∶1 的 32-token 全注意力层中，tick 184332 至 245772 之间，TC 正在做 token 0–15 的 Q 投影，CUDA 同时缩放 token 16–31 的 RMSNorm 输出。线性注意力层从 32 增至 512 个输入 token 时，粗粒度跨 token 算子重叠占比从 38.35% 增至 76.70%。512-token 场景若在各大算子组之间设全批屏障，总时间为原流水时间的 1.807 倍。[时间线与配比图](reports/phase2_pipeline.png)

**指标。** `cross_token_operator_overlap` 对同时在**互不相交的请求/token 集合**上执行的不同大算子组取时间并集。`cross_token_kernel_overlap` 细化到 Q 投影、softmax exp 等 kernel。两池重叠占比包含三池同时运行的窗口。`pipeline_efficiency` 是 Work–Span 下界除以 DES makespan。`operator_pipeline_speedup` 是有屏障的对照时间除以流水 DES 时间；屏障顺序为 input_norm、qkv、rope_norm、attention、output，以及启用时的 mlp，组内仍可并行。每个 kernel 的首次等待和重新派发等待按阶段累加。关键路径按数据依赖计算，完成链可追溯实际执行和等待。

**Split-K。** 在 4095-token 历史的单步 Decode 中，参考硬件将分区数从 1 增至 4，整条全注意力路径的 span 从 36,033,120 降至 35,828,064 tick，DES 总时间从 58,241,679 增至 58,257,807 tick。4 分区的显式合并操作占用 16,542 tick 的时间并集，其中部分与其他工作重叠。归并列只累计额外的分区 max、exp、加权 sum/output；各方案都需要的逐行 reciprocal 与最终缩放计入整层工作量。

```bash
export PYTHONPATH=src
python3 -m qwen_ratio_sim.cli --scope tokens --layer-index 3 --flash-attention --query-tokens 32 --q-block 16 --sample-ratio 256 8 1 --diagnostics /tmp/layer.json --trace /tmp/dispatch.csv
python3 -m qwen_ratio_sim.cli --scope tokens --layer-index 3 --token-request prefill:29:0 --token-request decode:1:128 --linear-merge phase --context-bucket-size 64 --peak-grid 3 --csv /tmp/ratios.csv
python3 reports/phase2_tokens.py
python3 reports/phase2_tokens.py --check
python3 reports/plot_phase2.py
```

每项 `--token-request` 给出阶段、新 token 数和历史长度。重复指定可以构建异长批次。等长批次可直接用 `--batch`、`--query-tokens` 和 `--past-tokens`。节点与 trace 用三个字段记录 token 范围 `[请求编号, 绝对起点, 绝对终点]`，位置区间为左闭右开，KV 有效范围和物理填充范围分别记录。打包 GEMM 可以对应多个请求片段，attention 状态仍归各自请求所有。所有参考指标在同一参考配比计算，最快配比来自对各场景独立的 DES 搜索。

[20 组流水与 Split-K 对照](results/qwen3.8-27b/phase2/layers.csv) · [全部配比点](results/qwen3.8-27b/phase2/sweeps.csv) · [逐 token 完成时间](results/qwen3.8-27b/phase2/tokens.csv) · [各算子等待时间](results/qwen3.8-27b/phase2/operator_wait.csv) · [各组合并与填充](results/qwen3.8-27b/phase2/batch_groups.json) · [示例 DAG、关键路径与派发记录](results/qwen3.8-27b/phase2/prefill_dag.json)

## Phase 1 单算子实验

Qwen3.8-27B 支持 35 个独立算子入口。实验把所选算子的输入视为就绪，保留算子内部的依赖；跨过其他阶段的内部依赖仍保留。单层串联效果用 `--scope block` 测量。独立运行的各算子延迟不宜相加作为整层延迟。例子采用 BF16 投影、每批一个请求、线性块/Q 块/KV 块和 TC tile 的各个维度都取 16。Prefill 为 65 个 token，Decode 为 1 个新 token 加 128 个历史 token，存储容量与带宽无限、访存延迟为零。

| 参考峰值 TC ∶ CUDA ∶ SFU = 256 ∶ 8 ∶ 1 | Prefill 完成时间（tick） | Decode 完成时间（tick） |
|---|---:|---:|
| 全注意力，unfused | 3,671,640 | 681,003 |
| 全注意力，两遍 online softmax | 3,376,944 | 676,557 |
| 全注意力，Flash | 2,929,896 | 672,768 |
| 全注意力层的独立 QKV，分离 / 融合 | 137,625,600 / 137,625,600 | 27,525,120 / 27,525,120 |

本次 Qwen 形状下，分离和融合投影的 TC 填充量相同。Qwen 全注意力中的 Q 投影还产生输出门，线性注意力采用 QKV 加独立 z/a/b 投影。融合按 token 块释放打包输出，分离投影按各自完成时刻释放输出；`--materialize-qkv-split` 可以对打包后的显式 CUDA 重排计费。默认拆包按视图建模。scale/mask 合并在一次逐分数的 scale 与谓词操作中建模。Gated DeltaNet 使用 FP32 逐 token 递推。

```bash
export PYTHONPATH=src
python3 -m qwen_ratio_sim.cli --scope softmax --layer-index 3 --query-tokens 65 --q-block 16 --kv-block 16 --attention-impl flash --sample-ratio 256 8 1 --diagnostics /tmp/softmax.json
python3 -m qwen_ratio_sim.cli --scope qkv --layer-index 3 --qkv-layout fused --peak-grid 3 --csv /tmp/qkv.csv --diagnostics /tmp/qkv.json
python3 reports/phase1_operators.py
python3 reports/phase1_operators.py --check
python3 reports/plot_phase1.py
```

- **选择范围。** CLI 的 `--help` 列出独立 projection、Norm、RoPE、QK、Softmax 各阶段、PV、O、residual、Gated DeltaNet 和 SwiGLU 的 scope。层索引 0 是线性层，3 是全注意力层。单独测量 Q/K/V 时用 `--qkv-layout separate`。MLP 子算子的 scope 会自动包含相应计算。
- **比较算力配比。** `--sample-ratio` 可重复指定，三个数分别以矩阵 FLOP、标量操作和特殊函数结果每 tick 计量；点按同一成本预算缩放。报告在每个场景都实测 256∶8∶1、64∶32∶1、2048∶8∶1，并用 `--peak-grid 3` 补测边界和局部候选。对于无 bias 或仅拆视图的零工作算子，汇总表留空最佳配比。
- **读取结果。** `operators.csv` 包含同一参考配比的单算子延迟、Work–Span 下界、等待、占用、tile 效率、关键路径和该场景最快采样点。`sweeps.csv` 保存各点。`throughput_bottlenecks` 给出最大 allocated work / capacity 的资源池（含并列），`limiting_bounds` 指出工作量或依赖跨度中哪项决定下界。pool 的 `wait_ticks` 累加各阶段就绪后的首次派发和再派发等待，阶段可以同时排队。
- **复核细节。** `--diagnostics` 的 JSON 保存最快采样点的完整资源/阶段统计、逐次派发、分段常值的活跃槽数、理论依赖关键路径、包含等待的实际完成链。GEMM 记录 M/N/K、硬件 tile、取整后形状和原生 MMA tile 数；QK 与 PV 各按自己的 query/key 轴记录 useful/allocated 对数。逐资源的有效利用率等于平均忙碌占用率乘以 useful/allocated；分母为零时 tile 效率为空。

[占用率与延迟图](reports/phase1_occupancy.png) · [128 组单算子与实现对照](results/qwen3.8-27b/phase1/operators.csv) · [全部采样点](results/qwen3.8-27b/phase1/sweeps.csv) · [Flash Prefill 参考时间线和 tile 明细](results/qwen3.8-27b/phase1/flash_prefill.json)

## Phase 0 参数与验收

从项目目录运行以下示例。参数文件支持空行、注释和普通 CLI 选项，可复制后修改。JSON 输出中的 `settings` 记录展开后的模型尺寸、硬件参数、特殊函数映射和 Attention 实现。服务 trace 中的请求编号可用于核对合并前后的 token 与 KV 长度。[可运行配置](configs/phase0.args)

```bash
PYTHONPATH=src python3 -m qwen_ratio_sim.cli @configs/phase0.args --trace /tmp/qwen-phase0-batches.csv
```

| 参数 | 入口与计量口径 |
|---|---|
| 模型 | `--model` 接受预设名称或一个独立 JSON 对象，格式同内置模型目录中的单条记录。声明层数、Q/KV heads、head dimension、hidden/intermediate size、dtype、bias、QK-Norm 和 rotary_dim。令 KV heads 为 1 可建模 MQA。 |
| 掩码与 RoPE | `--causal` / `--non-causal` 控制 full attention。默认查 RoPE 表，`--rope-realtime` 计算角度，默认在 Q/K heads 间复用，`--no-reuse-rope-angles` 启用逐 head 计算。 |
| 工作负载 | `--query-tokens`、`--past-tokens`、`--decode-context`、`--chunk-size`、`--concurrency` 指定序列和并发。mixed 用 `--prefill-requests P --decode-requests D` 设置同时到达的请求数及比例。serving 可用 `--prompts` 输入不同长度。 |
| 算子粒度 | `--token-block` 是线性层 token 分块（同 `--linear-block`），默认块宽为 TC M。serving 先按合并策略拼接行，再对每组的 QKV、O、MLP 和 readout 分块，每块独立计 TC 填充。trace 的 `linear_block_rows`、`readout_block_rows` 记录各组的实际块长，`linear_tc_padded_rows` 记录各组所有线性块的填充行数之和。`--q-block` 和 `--kv-block` 单独控制 Attention 分块。`--include-mlp` 在单层实验计入 SwiGLU，整网请求总是计入 MLP。 |
| Full Attention kernel | `--attention-impl unfused` 采用分阶段 dense softmax。`online` 分块归并行最大值/指数和，第二遍生成概率后做一次 PV。`flash` 各块更新未归一化输出，最终逐行归一化。`--partitions N` 为 flash 增加 Split-K 和合并工作，1 表示单分区。 |
| 服务批次 | `--linear-merge all/phase/request` 分别按所有请求、Prefill/Decode 阶段、单个请求合并 QKV、O、MLP 和 readout 的 GEMM 行。`--context-bucket-size W` 按总上下文长度向上取整到 W 的倍数分桶，同桶按最长成员分配 KV 长度，0 表示各请求独立。Dense 计入填充，online/flash 跳过完全遮罩的块，DeltaNet 维护各自的递归状态。 |
| 资源预算与槽位 | `--total-budget` 对应总预算，`--hardware a100/h100/synthetic` 加载吞吐参考。`--hardware custom` 使用显式的三个 `--*-kappa`。`--*-share` 与 `--*-slots` 控制预算份额和槽数，`--tc-m/n/k` 及 `--cuda-vector`、`--sfu-vector` 控制计算粒度。 |
| 特殊函数归属 | 重复使用 `--special-unit OP=cuda` 或 `OP=sfu`。可选函数为 exp、rcp（reciprocal）、rsqrt、sin、cos、log1p。默认全部归 SFU。改派后每个有效元素算一次目的池操作并按目的池的向量宽度填充。此口径是建模假设，软件实现的指令展开成本需用实测校准。 |
| 可选共享约束 | `--issue-interval T` 限制全局派发授权间隔（tick），`--max-waves-per-dispatch` 决定每次授权的最多波数。`--resident-limit N` 限制三个池同时活跃的非零派发数。默认间隔为 0、驻留数无限。这里的驻留单位为 DES 派发任务。开启共享发射时，`--max-issue-events` 可调整每张图的 trace 规模预算，0 表示关闭预算检查。 |

相同的 64-token 全注意力算子，在 H100 参考、BF16、Q 块 16、KV 块 64、`--peak-grid 3` 下，默认映射的最快采样点为 TC ∶ CUDA ∶ SFU = 94.06 ∶ 3.17 ∶ 1。仅将 exp 改派给 CUDA 后，最快点为 161.27 ∶ 6.35 ∶ 1，SFU 有效工作量从 837888 降到 394752。该对照使用单个 full attention 算子窗口。

## 复现实验

主实验使用 Qwen3.8-27B 的文本主干、BF16 投影和 H100 吞吐参考。优化目标为固定计算预算下的最短工作负载完成时间。按 TC 矩阵 FLOP/tick、CUDA 标量算术操作/tick、SFU 特殊函数结果/tick 报告峰值比，通常将 SFU 归一为 1。举例来说，`ratio_tc = 1000` 表示每产生一个 SFU 结果的峰值时间内，TC 的峰值能力为 1000 个矩阵 FLOP。

```bash
export PYTHONPATH=src
python3 -m unittest discover -s tests -v
python3 reports/benchmark_peak_ratios.py
python3 reports/benchmark_peak_ratios.py mixed_short
python3 reports/plot_qwen38_ratios.py
```

默认运行两类层各自的 QKV 投影、Attention 核心与整条 Attention 路径，再运行 64 层混合请求。每个场景有逐点 CSV 和包含参数、工作量、最快点、1% 近优范围的 JSON。[实验数据](results/qwen3.8-27b) · [峰值算力比图](reports/qwen38_peak_ratios.png)

| 实验 | 统计窗口与默认工作负载 |
|---|---|
| `qkv` | 64-token 输入已就绪，计入 Q/K/V 投影和模型指定的 bias。支持 `--fused-qkv`。 |
| `attention` | 64-token 的 Q、K、V 已就绪，从 QK 到归一化的 attention 输出。支持 dense causal、块级 online softmax 和沿 KV 的 `--partitions N --flash-attention`。 |
| `block` | 单层，从 RMSNorm 到 attention 残差，`--include-mlp` 将终点延长到 SwiGLU 残差。 |
| `mixed` | 两组独立请求在 tick 0 就绪，共享三个池。默认 256-token Prefill、128-token 既有历史、3 个 Decode 步，展开 64 层并计末端 RMSNorm、LM head 和 argmax。默认 Decode 优先。 |
| `serving` | 每次迭代接纳已到达的请求，按 `--chunk-size` 切分剩余 prompt，每个活跃 Decode 请求推进一步。组内请求共享 QKV、O 和 MLP 的 GEMM 行维度，每个请求有独立的 Attention 及因果历史。 |

**配比搜索。** `--grid N` 生成 1/N 间距的预算网格。`--tc-edge` 补测 TC 85%–99%，余量按四等分分给 CUDA/SFU。`--refine F` 围绕已测最快点（指定权重时围绕最低 J 点）加密一个粗网格间距。`--candidates K` 按 Work–Span 下界预筛。指定 SLO、Pareto 或 J 时评估整个指定网格，保留可能满足目标的点。

**延迟约束和多目标输出。** `--max-ttft` 和 `--max-itl` 约束平均值。若全体采样点都不满足约束，命令返回非零状态，并保留各行的可行性标记。`--pareto PATH` 导出可行点中 makespan、TTFT、ITL 的非支配解。`--weights A B G` 输出最小 J 和最小 makespan 两种排名。J 为 TTFT 比值乘 A 加 ITL 比值乘 B 减吞吐比值乘 G，分母取同一负载在指定基准 shares 下的结果。固定输出 token 数时，比较 makespan 等价于比较吞吐率。`--trace` 导出最快可行点的时间线。

## 调度与工作量

- DAG 记录逻辑任务数、填充后工作量和依赖。仿真时按所选池宽派发整波和尾波，Span 使用同一波次时长。线性层的默认行块按 TC 的 M 维切分。`--linear-block` 可以研究显式的小 GEMM，`--q-block` 与 `--kv-block` 只控制 Attention 分块。
- 每个池按优先级和入队顺序为队首预留槽位。高优先级任务就绪后，正在运行的低优先级任务在对齐的波次边界让出槽位，默认量子为 8 波，通过 `--max-waves-per-dispatch` 配置。同优先级保持 FIFO。事件引擎合并连续由同一任务占用的量子，trace 记录实际占用区间，一个逻辑阶段可以对应多行。依赖在整个阶段完成后释放。
- Online softmax 对边界块按有有效 key 的行数计算有用工作，对派发的全部行计算 allocated work。Split-K 归并保留每个 partition 覆盖的行数。RoPE、QK-Norm、bias 和 MLP 可按模型配置启用。每个 head 的矩阵按 TC tile 取整。[FlashAttention-2](https://arxiv.org/abs/2307.08691)
- 多层图用零工作量 barrier 串接相邻层。独跑基线以及连续批处理中，每个同构层都从空闲资源、同一批输入就绪的状态开始，因此可以仿真代表层并乘层数。mixed 的竞争随层推进而变化，主实验展开全部层。仿真图受 12 万阶段预算约束。
- `*_busy` 为平均槽位占用率，`*_effective` 为有用工作量除以容量与窗口时长的乘积。`overlap_2plus`、`overlap_3` 统计多池同时工作的时间。`cross_token_block_operator_overlap` 统计不同 token 块上不同算子组的重叠，包含请求末端 readout。
- `mixed` 分别记录首 Decode 步、包含首步等待的平均步长，以及相邻 token 的 ITL。`itl_prefill_ticks` 是每个 ITL 窗口与实际 Prefill 派发区间并集的交长。`itl_prefill_fraction` 将这些交长之和除以 ITL 总窗口。`decode_itl_slowdown` 使用同一组历史长度的独跑 ITL 作分母。

## 服务批处理

```bash
export PYTHONPATH=src
python3 -m qwen_ratio_sim.cli --scope serving --arrival closed --prompts 32 128 --requests 8 --concurrency 2 --chunk-size 32 --flash-attention --trace results/serving_iterations.csv
python3 -m qwen_ratio_sim.cli --scope serving --arrival open --arrival-rate 1e-9 --seed 7 --prompts 32 128 --requests 8 --concurrency 2 --chunk-size 32 --flash-attention --grid 5 --weights 1 1 1
```

闭环模式在请求完成时补充请求。开环模式以 `--arrival-rate` 个请求/tick 生成泊松到达，固定 seed 保证各配比复用同一到达序列。TTFT 从实际到达起算，包含排队。每个请求生成 `--decode-steps` 个输出 token（含首 token）。活跃请求在每个迭代末同时释放本轮结果。trace 给出每轮 Prefill/Decode 请求数、合并 GEMM 行数及 readout 行数。该模式的层折叠适用于同构层与层间同步的实现。

## 模型与硬件预设

默认模型为 Qwen3.8-27B。64 层按每三个 Gated DeltaNet 层接一个 gated full attention 层排列，分别取零基索引 0 和 3 做单层实验。full attention 用 24 个 Q head、4 个 KV head，head dimension 为 256，rotary dimension 为 64。Linear 层使用 16 个 key head、48 个 value head，各为 128 维。支持的其他预设为 Qwen2.5-7B、Qwen2.5-72B 和 Qwen3-8B。[模型预设](src/qwen_ratio_sim/configs/models.json) · [官方模型配置](https://huggingface.co/Qwen/Qwen3.8-27B/raw/main/config.json)

**Kernel 假设。** Gated DeltaNet 的输入投影包含 QKV、z、a、b。其 FP32 状态按 token 递推，状态更新、读出和 causal convolution 分配到 CUDA Core，矩阵投影和 SwiGLU 线性层分配到 TC。Full attention 启用在线 softmax、Q/K norm、部分 RoPE 和输出门控。分块 Gated DeltaNet 可以将一部分 Prefill 状态计算映射到 TC，该实现需要单独搜索配比。实验只覆盖文本自回归主干，采用 greedy 输出。

**算力搜索。** `--peak-grid 3` 在吞吐比的对数坐标上粗扫并局部加密三轮。每个吞吐向量均缩放至同一预算，满足 `C_TC/κ_TC + C_CUDA/κ_CUDA + C_SFU/κ_SFU = 1`。峰值比见 `ratio_*`，预算份额见 `share_*`，占用率见 `*_busy`。1% 范围统计实际采样点中总时间小于等于最快点 1.01 倍的配比；坐标极值是边际范围，联合配比可在 CSV 中按 `near_best_makespan=True` 筛选。两种无 bias 的投影都只需 TC，解析边界解为 1∶0∶0。针对 QKV 之后的单独线性 Attention 核心，当前递推 kernel 只占用 CUDA/SFU。

下表采用 dense Tensor FLOP、FP32 标量结果数、特殊函数结果数，单位均为每 SM 每周期。Tensor FMA 计两个 FLOP。SFU 以原生倒数、rsqrt、exp2 等指令作近似。dtype 联动 TC 吞吐，TC tile 可独立覆盖。[CUDA 指令吞吐表 4](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-c-programming-guide/index.html#arithmetic-instructions) · [逐代 Tensor Core 每周期推导](https://forums.developer.nvidia.com/t/how-to-calculate-the-tensor-core-fp16-performance-of-h100/244727/2) · [H100 规格](https://www.nvidia.com/en-us/data-center/h100/)

| 预设 | dense FP16/BF16 TC | FP8 TC | CUDA | SFU | 归一化 BF16 系数 |
|---|---:|---:|---:|---:|---|
| A100 | 2048 | 无原生预设 | 64 | 16 | 128 / 4 / 1 |
| H100 | 4096 | 8192 | 128 | 16 | 256 / 8 / 1 |

从峰值换算到预算时，示例**假设参考预算三等分**，以 SFU 吞吐归一化模型时间。图中的硬件标记取各池参考峰值除以对应 κ 再归一化后的预算位置。公开峰值能提供吞吐比；真实面积或功耗密度还需各池的独立预算数据。默认槽数为 8 / 8 / 4。`--hardware synthetic` 复用旧实验的 BF16 系数 1024 / 16 / 1。[硬件配置](src/qwen_ratio_sim/configs/hardware.json)

Qwen2.5-7B 的历史基准保存在 results 根目录。Qwen3.8-27B 的活动基准位于独立模型目录。[Qwen3.8-27B 扫描结果](results/qwen3.8-27b/mixed.csv)
