# Qwen 算力配比仿真

在固定预算下扫描 Tensor Core、CUDA Core、SFU 的份额，用带依赖的离散事件仿真（DES）测量计算延迟、槽位占用和跨池并行。Phase 0–4 的计算上界采用无限存储和归一化 tick。Phase 5 的物理模式使用有限 HBM 带宽、启动与同步开销，以纳秒计时。仿真器支持 Python 3.8+，核心只用标准库。

## 如何使用“最快配比”

**峰值吞吐比可以测量；将它换成芯片预算需要独立的成本先验。** 所有结论都附带三个条件：参考设备的 TC/CUDA/SFU 预算份额、实际执行的 kernel，以及矩阵分块与存储模型。三等分是用于复现实验的历史默认。公开资料中的每 SM 峰值本身不能识别各单元的面积或功耗；下表的 10% 和 5% SFU 份额均为假设值。

在相同的 156 种 BF16 峰值比设计上，对两种完整服务负载分别重跑 DES，并在每种先验内最小化最大耗时损失。三种先验下重建的 H100 参考设备吞吐相同。这里的共用点取自同一组**峰值比**候选；Phase 4 的共用点取自另行加密的**预算网格**。

| 假设的参考设备预算 TC / CUDA / SFU | 共同最快折中点 TC ∶ CUDA ∶ SFU | 两组负载的最大耗时增幅 |
|---|---:|---:|
| 各 1/3 | 4736 ∶ 23.78 ∶ 1 | 4.40% |
| 45% / 45% / 10% | 4871 ∶ 26.91 ∶ 1 | 3.45% |
| 47.5% / 47.5% / 5% | 4096 ∶ 22.63 ∶ 1 | 3.33% |

- **价格和单位。** `--anchor-shares TC CUDA SFU` / JSON `anchor_shares` 指定参考设备的预算份额。给定参考峰值向量 P 和正份额 a，物理模型的密度为 Pᵢ/aᵢ；归一化计算模型采用同一换算并统一除以 3P_SFU。实际实验设计的份额另由 `--tc-share` 等参数设定。TC 的 FMA 计 2 FLOP；CUDA 用每元素标量指令结果计数，可收缩的一次 FFMA 计 1，独立的乘、加和归约按实际所建模的运算分别计费。实际编译出的指令序列仍需硬件计数器核对。[参考分配敏感性数据](results/qwen3.8-27b/anchor_sensitivity.csv) · [复现脚本](reports/anchor_sensitivity.py)
- **Prefill kernel。** 以下结果采用 FP32 逐 token 的 Gated DeltaNet。chunkwise/WY 路径可以把块内矩阵运算映射至 Tensor Core，因而会改变 48 个线性注意力层的 TC/CUDA 工作分配；用于该执行路径的 Prefill 配比需要按其 kernel 重新建模。[Qwen 参考实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)
- **Decode 填充。** 单请求单步投影的 M=1，按 TC M=16 发射时每个原生 tile 中最多有 1/16 的有效行。Phase 4 的短、长缓存 Decode 场景 TC 有效 tile 比例约 6.25%，Decode 较重服务约 10%。高 TC 忙碌占比包含这些填充操作。硬件设计须同时考虑实际 GEMV/打包映射与有限带宽下的结果。[逐点有效工作与占用](results/qwen3.8-27b/phase4/measured.csv) · [物理计时对照](results/qwen3.8-27b/phase5/controls.csv)

## Phase 5 硬件校准与有限 HBM

在 Qwen3.8-27B 全部 64 层上，加入权重、KV 和递归状态的 HBM 服务时间后，**小批量**混合服务负载受带宽主导，而长 prompt Prefill 仍受计算约束。默认物理配置将连续合批线性层设为 `linear_merge="all"`（混合迭代共享一次权重读取），并以 512-token Prefill 与两种服务负载联合最小化最大相对耗时损失，避免在 HBM 饱和平台上出现宽平局退化。当联合目标存在精确平局时，搜索优先按全场景最坏与平均相对耗时打破平局。

| 校准设备 | 共用候选的理论峰值 TC ∶ CUDA ∶ SFU | 模型预算份额 TC / CUDA / SFU | 512-token Prefill / Prefill 较重 / Decode 较重总时间 | 三项负载均距最快点 1% 以内的 DES 候选 |
|---|---:|---:|---:|---:|
| H100 SXM5 80 GB | 2050.59 ∶ 29.33 ∶ 1 | 65% / 27.5% / 7.5% | 27.34 / 308.81 / 350.06 ms | 3 / 201 |
| A100 SXM4 80 GB | 1152 ∶ 13.33 ∶ 1 | 67.5% / 25% / 7.5% | 64.92 / 510.85 / 574.59 ms | 3 / 146 |

小批量服务负载自身仍有很宽的带宽近优平台：H100 上 `service_decode` 的 201 个 DES 候选全部落在最快点 1% 以内（共用点 350.06 ms，三等分参考预算 350.04 ms；将 HBM 带宽减半后增至 656.94 ms）。纳入 512-token Prefill 后，共用候选在 H100 上把 512-token Prefill 从三等分参考的 43.08 ms 压到 27.34 ms（A100 从 108.14 ms 压到 64.92 ms），同时在全部 6 种负载上均保持在各自最快点的 1% 以内。若按 `linear_merge="phase"` 分开启动 Prefill/Decode 线性层，混合迭代会重复读取两遍模型权重并增加启动开销（H100 的 `service_prefill` 会从 308.81 ms 升至约 415 ms）。负载改变时要重新读取相应场景的前沿。[配比与带宽图](reports/phase5_hardware.png) · [各负载及近优点数](results/qwen3.8-27b/phase5/summary.csv) · [联合负载的共用配比](results/qwen3.8-27b/phase5/common.csv)

### 校准来源、单位和模型

- **峰值和有效吞吐。** 物理入口的一个 tick 为 1 ns。理论峰值由 SKU 的 SM 数、时钟和各类指令的每时钟结果数换算；TC 的一次 FMA 计两个 FLOP。默认 BF16 大 GEMM 有效吞吐取 H100 710 TFLOP/s、A100 271 TFLOP/s，HBM 有效带宽分别取 3042 和 1750 GB/s，读写字节均计入。CUDA/SFU 默认以原生标量和特殊指令吞吐上限作代理。默认校准沿用三等分成本先验，以便与旧实验复核。设参考设备的先验份额为 A、候选预算份额为 R，资源 i 的候选吞吐为参考设备吞吐乘以 Rᵢ/Aᵢ。在 R=A 时会复现相同的设备理论与有效吞吐。先验取值影响预算坐标与设计最优点，实测峰值只能确定吞吐比。`peak_ratio_*` 是按规格换算的设计峰值比，`capacity_*` 与 `ratio_*` 是用于计时的有效速率与比值。两组比值在 CSV 中分别保存。[参数、出处及适用条件](src/qwen_ratio_sim/configs/calibration.json) · [Kempner 单 GPU 微基准](https://handbook.eng.kempnerinstitute.harvard.edu/technical_blog/choosing_gpu_partition.html#benchmark-results) · [CUDA 原生指令吞吐表](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-c-programming-guide/index.html#arithmetic-instructions)
- **访存。** 每个线性合批组在一次逻辑 kernel 启动中从 HBM 读取对应权重一次。GQA 的 Q heads 在一个 query block 内复用对应的 K/V；写入每个新位置一次。Flash 跳过完全遮罩的 KV 块，Split-K 计入部分结果的写回与合并读取。DeltaNet 为每个请求的 FP32 状态矩阵按 chunk 计读写。另统计激活、卷积历史、Softmax 临时量与 LM head；当前统一位宽字节模型在 FP8 下亦将 LM head、norm/conv 与激活按 1 字节计且未含 block-scale 元数据。BF16 单步 Decode、4095-token 历史下，权重流约 51.25 GB，KV 读取 256 MiB 和写入 64 KiB，递归矩阵状态读写 288 MiB。假设输入权重及缓存可驻留于设备，未建模显存分页、主机卸载、跨 GPU 通信或多流并发。
- **并行与调度。** 单流按计算依赖依次执行 kernel 组，组内以计算 DES 和 HBM 流水计时；独立核组之间不做跨核或跨 token 重叠，因此小核组下共享驻留上限与纳秒级发射间隔在对照中影响极小（见 `controls.csv` 的 `no_resident_cap` 与 `no_shared_issue`）。每组耗时由计算时间、字节/带宽、启动、同步及额外发射等待构成，重叠时间为 `overlap × min(compute_ns, hbm_ns)`；默认 `overlap=1`。原生 tile 填充参与计算工作量，当前 kernel 组完成后，下一组才可使用同一 HBM 通道。共享发射间隔、逻辑驻留上限依据参考时钟和假定的 CTA 资源占用估算；8/8/4 个槽代表全片逻辑执行组。默认启动代理为 H100 2374.6 ns、A100 2260.5 ns，取自 null-kernel 主机 API 测量，H100 数据来自 PCIe 平台。相邻 kernel 的数据依赖已由顺序执行体现，默认增量同步开销为 0；每模板末端可显式计费，报告含 200 ns fence 对照。[公开启动测量表 V](https://arxiv.org/html/2504.11750v1) · [逐组字节与时间](results/qwen3.8-27b/phase5/kernel_timing.json) · [单因素对照](results/qwen3.8-27b/phase5/controls.csv)

### 独立测量对照

使用公开数据构建校准配置，本次工作环境没有可用的 CUDA 运行时。保留了未用于拟合的微基准和长上下文单请求 Decode 对照。H100 流式带宽相对独立测量低 1.52%，大矩阵 BF16 吞吐高 3.58%。在约 64K 历史下，A100 BF16 模拟 29.50 token/s，对照为 27.5（高 7.28%）；该测量未注明具体封装。H100 FP8 模拟 88.58 token/s，对照为 28.1（高 215%）。这项偏差限制了 FP8 绝对速度和细微配比差异的可信度。公开结果为 SGLang 平均 Decode 速率，模型取单个缓存步，且对 FP8 中间张量、缩放和 kernel 选择作了简化。[独立校验表](results/qwen3.8-27b/phase5/calibration_checks.csv) · [端到端误差与条件](results/qwen3.8-27b/phase5/decode_holdouts.csv) · [公开推理测量表 6、15](https://zellige.ai/research/basinkv)

```bash
export PYTHONPATH=src
python3 -m qwen_ratio_sim.cli physical
python3 -m qwen_ratio_sim.cli physical --check
python3 reports/phase5_calibration.py --check
python3 reports/plot_phase5.py
```

`--anchor-shares TC CUDA SFU` 可设三项严格为正且和为 1 的预算先验，例如 `--anchor-shares 0.60 0.36 0.04` 是可复跑的假设场景。物理实验配置中可另设 `reference` 来指定归一化目标的参考预算，`device_reference_ms` 对应真实设备速率，`reference_ms` 对应目标参考点。每个硬件模型的最优解和近优区都应连同先验一起读取。

`--device h100|a100` 可选单个设备，`--dtype` 选择设备支持的精度，`--config` 更改负载、重叠比例和搜索网格。`--overrides FILE` 接受按设备名索引的测量记录，每条含 device、dtype、source 和需要替换的物理参数，例如 bandwidth_bytes_per_ns、reference_rates、launch_ns 或 sync_ns。峰值参考、来源、实际用于计时的参数及搜索条件均保存在 manifest。共用设计按完成时间选取，Pareto 表保留各场景的延迟与吞吐权衡。[运行配置](src/qwen_ratio_sim/configs/phase5.json) · [实际校准清单](results/qwen3.8-27b/phase5/manifest.json) · [Pareto 前沿](results/qwen3.8-27b/phase5/pareto.csv)

### Phase 5 扩展：64K 长上下文、Chunkwise WY DeltaNet 与 W4A16 反量化

在保持既有 Phase 0–5 基线口径不变的前提下，仿真器新增三项物理扩展：（1）`delta_impl="chunkwise"`（默认 `delta_chunk=64`）按 FLA 分块 WY 算法将 Gated DeltaNet Prefill 块内与块间状态乘加迁至 Tensor Core，单步 Decode 自动退化为逐 token 递推；（2）`dtype="w4a16"` 计入 4-bit 权重 + Group-128 FP16 缩放因子字节（`0.515625 B/weight`），并在融合投影核内按 `BM=64` 瓦片对每权重反量化 CUDA 指令流（默认 `6 ops/weight`，支持 `0/3/6/8` 敏感性对照）与 TC MMA 做 K-loop 流水重叠，且对 `linear_block` 严格不变；（3）`flash_sram_q_block=128` 允许 64K 宏分块 DAG 保留真实 FlashAttention SRAM 瓦片的 KV 重载访存流量。

| 扩展搜索代表组 | 平台与模型 | 联合最优峰值比<br>TC ∶ CUDA ∶ SFU（行业 `TC:SIMD`） | 预算份额<br>TC / CUDA / SFU | 关键物理观察 |
|---|---|---:|---:|---|
| 逐 token vs. Chunkwise WY（512+4K） | H100 BF16 · Qwen3.8-27B | 1735∶18.67∶1 (`46.5:1`) → **1952∶6.00∶1 (`162.7:1`)** | 68.8/21.9/9.4% → **82.5/7.5/10.0%** | Chunkwise WY 将 SIMD 预算降 3×，重配 `prefill_4k` 提速 **2.15×** |
| 64K 纯稠密 FP8 / FP4 | H100 FP8 / B200 FP4* · Qwen3-8B | 64K 单优 **710∶5.6∶1** / **768∶5.9∶1**（联合 SFU 占 **25% / 40.6%**） | 56.2/18.8/25.0% · **34.4/25.0/40.6%** | 原厂 B200 FP4 在 64K 上 **TC 仅 44.8% 忙、SFU 达 72.9% 忙**，两代 GPU 双双收敛至 `Active_TC:SFU ≈ 710–768:1` |
| 64K 3:1 混合 WY FP4 | B200 FP4* · Qwen3.8-27B | **3072∶4.80∶1** (`320.0:1`) | 50.0 / 18.8 / 31.2% | 原厂 B200 TC 忙碌回升至 **82.3%**，SFU 压低至 31.2%，跨长度冲突 `worst=1.0007` |
| W4A16 软反量化（5 芯片收敛） | H100 / RTX 5090* / M5 Ultra* / M5 Max* / DGX Spark* · Qwen3.8-27B | 行业 `BF16 TC:SIMD` 统一收敛至 **11.7–14.8 ∶ 1** | H100 **46.9/46.9/6.2%**；端侧 68.8–84.4% TC | `ops=6–8` 时 B200 Decode 慢 35–46%、Prefill 慢 1.92–2.53×；M5 Max Decode CUDA 达 **85.4%**；RTX 5090 / DGX Spark 全程零掉速 |

*\*标星号平台（B200、RTX 5090、Apple M5 Ultra/Max、DGX Spark）为基于公开规格的 `survey_spec_proxy`（统一按 0.72× 持续 TC、0.85× 持续带宽估算），H100/A100 沿用实测标定配置。* [扩展配置](src/qwen_ratio_sim/configs/phase5_ext.json) · [汇总表](results/phase5_ext/summary.csv) · [共用最优](results/phase5_ext/common.csv) · [反量化敏感性](results/phase5_ext/dequant_sensitivity.csv) · [65K Holdout 桥接](results/phase5_ext/holdout_bridge.csv)

```bash
export PYTHONPATH=src
python3 -m qwen_ratio_sim.phase5_ext --workers 4
python3 -m qwen_ratio_sim.phase5_ext --check
```

## Phase 4 跨负载算力配比搜索

**采用三等分先验与逐 token DeltaNet 时，Phase 4 有限候选中的 BF16 共用峰值配比为 TC ∶ CUDA ∶ SFU ≈ 5793 ∶ 32 ∶ 1。** 它对应约 81.90%、14.48%、3.62% 的模型预算。TC 按矩阵 FLOP 计，CUDA 和 SFU 分别按标量操作和特殊函数结果计。两种负载采用相同的 64 层模型、闭环 4 请求、并发 2、连续合批和 FIFO。表中损失相对每个场景自己的最快设计计算。

| 完整 BF16 服务负载 | 场景最快峰值比 | 采用共同设计的耗时增幅 | 共同设计下的 TC / CUDA / SFU 忙碌占用 |
|---|---:|---:|---:|
| Prefill 较重，16/128-token prompt，每请求输出 3 个 token | 4871 ∶ 38.05 ∶ 1 | 4.17% | 74.2% / 31.7% / 24.7% |
| Decode 较重，1/3-token prompt，每请求输出 8 个 token | 12800 ∶ 40 ∶ 1 | 4.58% | 95.3% / 5.7% / 4.4% |

搜索也实测了 Phase 3 的两个专用最快点及共用点。同一折中点在此次更密的候选集上最大损失为 4.58%，分母采用各场景在本次候选中的最快耗时。[共同设计排序](results/qwen3.8-27b/phase4/robust.csv) · [各场景最快、加权目标及 SLO 选点](results/qwen3.8-27b/phase4/summary.csv)

### 搜索范围和指标

- 6 种负载覆盖 16/512-token Prefill、128-token 历史上生成单个 token、4095-token 历史上的连续 Decode，以及两种连续批处理混合比例。每种负载均运行 BF16、FP16、FP8 与两种计算范围，共 36 个场景。完整模型包含 SwiGLU 和末端 LM head、argmax；Attention-only 模式的终点是第 64 层的 attention 残差。该模式输出速率以处理完的对应 token 位置计量。
- 所有场景共用一组预算坐标。在 H100 参考假设下，单位预算吞吐 κ 对 BF16/FP16 取 256/8/1，对 FP8 取 512/8/1。示例将参考预算三等分，固定槽数和 tile，按精度更换 TC 峰值。相同预算在 FP8 下可得到双倍的 TC 峰值；BF16 与 FP16 在本模型中有相同计时。精度结果描述理想计算吞吐，量化、格式转换、精度质量和真实芯片面积需另行评估。[三元预算图及硬件参考位置](reports/phase4_budget.png) · [槽位占用与 tile 有效利用率](reports/phase4_utilization.png)
- 先对预算单纯形做解析粗扫，再在各目标、Pareto 边界和服务折中点附近做两轮局部加密。相同层类型在层同步点折叠。Work–Span 给出每次迭代的耗时下界；固定的闭环入批序列使请求延迟窗口也可逐段求下界，从而得到输出吞吐上界。一个设计一旦入选，所有场景都在该预算点求 DES。FP16/BF16 同形状且有效峰值相同时复用同一次计算。
- 默认目标 `J = TTFT/TTFT_ref + ITL/ITL_ref − Throughput/Throughput_ref`，基准为当前场景在三等分预算下的实测值。纯 Prefill 省去 ITL 项，缓存 Decode 省去 TTFT 项，单个 Decode 步使用从就绪到输出的 TPOT。对每个场景分别报告最快点、最低 J 点、满足绝对 SLO 的最高吞吐点及完整非支配集。示例多数延迟限值取参考延迟的 0.8 倍；BF16/FP16 的 Prefill 较重服务显式采用平均 TTFT ≤ 480 亿 tick、ITL ≤ 82 亿 tick。修订后的 BF16 指令模型使无约束最快点 **4871 ∶ 38.05 ∶ 1** 同时满足两项示例约束（TTFT 406.01 亿、ITL 75.95 亿 tick）。[Pareto 图](reports/phase4_pareto.png) · [前沿数据](results/qwen3.8-27b/phase4/pareto.csv)
- 通过补测仍可能改善 SLO、最快点、加权目标、前沿或联合折中点的候选，对实际枚举的 216 个设计验证了最优性。每个场景有 166 个 DES 设计点；其余点的乐观界已经足以排除。结论限定在这组有限候选及已配置负载，连续预算空间还可继续加密。[各轮覆盖数](results/qwen3.8-27b/phase4/rounds.csv) · [全部解析点](results/qwen3.8-27b/phase4/analytic.csv) · [DES 数据](results/qwen3.8-27b/phase4/measured.csv)

### 单因素敏感性和复现

在独立的 22 个相同预算配比上做 38 组对照，共 836 次 DES，分别改变 κ、槽数、矩阵/Attention 分块、kernel 或 Split-K。固定预算 **77% / 19% / 4%** 时，TC 的 κ 减半使 Prefill 较重服务和长上下文 Decode 的耗时分别增加 **76.80%** 和 **97.20%**；SFU 的 κ 减半则分别增加 **19.64%** 和 **0.34%**。报告同时比较重新选点后的损失、前三名重合数和 Pareto 设计集合交并比。TC M=8/32 对照让线性块宽跟随硬件 M；短 chunk 或单 token 的天然填充仍会使 tile 效应接近吞吐倍率变化。两项 64 层逐层执行对照复现层折叠计时。[逐点敏感性](results/qwen3.8-27b/phase4/sensitivity.csv) · [排名、前沿与收敛性](results/qwen3.8-27b/phase4/convergence.csv)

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

**在两种服务负载共同实测的 105 种硬件设计中，TC ∶ CUDA ∶ SFU ≈ 5793 ∶ 32 ∶ 1 的最大相对耗时损失最小，为 4.55%。** 两组都包含 Qwen3.8-27B 全部 64 层、SwiGLU、末端归一化、LM head 和 greedy argmax。采用闭环、4 个请求、并发 2、连续合批、Prefill 与 Decode 分组拼接线性层、FIFO 资源队列。目标是在相同计算预算下完成全部输出。粗扫后取各组最快点和折中点附近的候选，在两个负载上使用完全相同的采样集合。

| 服务负载 | Prompt 长度循环 | 每请求输出 / Prefill 块长 | 最快采样峰值比 | 共用 5793 ∶ 32 ∶ 1 的总耗时增幅 |
|---|---|---:|---:|---:|
| Prefill 较重 | 16、128 | 3 / 16 | 4871 ∶ 38.05 ∶ 1 | 4.17% |
| Decode 较重 | 1、3 | 8 / 2 | 13777 ∶ 45.25 ∶ 1 | 4.55% |

在折中点上，对实际有两阶段共存的迭代做同形状独跑对照。Prefill 较重场景中，Prefill 和 Decode 所经历的混合迭代时长分别为各自独跑的 1.30 倍和 2.12 倍。这里以该阶段参与的请求数加权，同一迭代中的请求统一释放输出。独立双队列实验还记录了以整请求 TTFT、Decode 步长和 ITL 计的双向干扰。[配比与策略曲线](reports/phase3_tradeoffs.png) · [统一配比排序](results/qwen3.8-27b/phase3/shared_hardware.csv) · [每个候选的实测结果](results/qwen3.8-27b/phase3/hardware.csv) · [独立请求组对照](results/qwen3.8-27b/phase3/interference.csv)

### 服务编排与资源队列

- `--scope serving --batching continuous` 在每个迭代边界接纳已到达请求。`--batching static` 待上一批全部完成后，用当时已经到达的请求组新批。两种编排都支持 `--chunk-size`、`--linear-merge all/phase/request`、开环泊松到达和闭环固定客户数。请求的上下文和 KV/DeltaNet 状态独立。默认按 tick 输入到达率，`--arrival open --arrival-qps Q --ticks-per-second F` 使用用户给定时钟换算为 Q/F 个请求每 tick。
- `--priority fifo/prefill/decode` 分别按就绪先后或指定阶段优先派发。涉及优先阶段的合并 GEMM 也可获得该优先级。`weighted` 按整批活跃的 Prefill/Decode token 数分别归一化各阶段的槽位时间；切小 GEMM 或 attention 块仍使用同一批的分母，`fair` 直接按已用槽位时间调度。共享 GEMM 的槽位时间按两阶段的实际行数分摊。迭代式 serving 有层间全批屏障，队列策略通过层内流水效率影响迭代时长，同一轮的 Decode 与 Prefill 输出均在迭代结束时释放。独立队列 `mixed` 在整个展开的 DAG 上仲裁，各请求可单独完成，适合考察“Decode 更早输出、Prefill 等待更久”的 TTFT/ITL 权衡。
- `timeslice` 在竞争的任务类别之间轮转，在完整波次边界切换。`preemptive` 可在波次中途切换并恢复剩余服务，仿真按零上下文切换开销计。可指定 `--timeslice-ticks`，默认使用 `--max-waves-per-dispatch` 定义波次数。不同资源池独立运行，可选共享发射与驻留约束仍有效。报告中的主前沿使用 6 种非抢占策略，抢占实验另有对照数据。[策略采样](results/qwen3.8-27b/phase3/policies.csv) · [各策略及总体三目标前沿](results/qwen3.8-27b/phase3/pareto.csv) · [抢占对照](results/qwen3.8-27b/phase3/preemptive.csv)

### 请求指标与复现

`--phase3-metrics` 启用请求级指标及相同硬件、调度方式和输入形状下的独跑干扰对照。`--request-report PATH` 同时输出最快可行采样点的请求时刻与资源时间线。TTFT 从到达计至首 token，Prefill latency 从入批计至首 token，二者之差是入批等待。服务 TPOT 取首 token 之后相邻完成时刻的平均间隔。独立 `mixed` 模式下，已有缓存请求从当前 Decode 步开始计时，首步等待单列。吞吐率的统一分母为完整观测窗口；请求数、处理的 prompt token 数、Decode 输出数分别给出请求、Prefill、Decode 吞吐率。服务实验中首 token 由 Prefill 产生。

服务详细报告用代表层的 `slot_intervals` 和有序实例的 `start/end` 恢复绝对时刻的槽位数；到达空闲区间和发射冷却空隙的占用为零。可从时间线积分复核平均占用、峰值、allocated work 及 useful/allocated。静态/连续×开环/闭环对照保留了逐请求 CSV 和四份完整 JSON 压缩档。[接纳策略结果](results/qwen3.8-27b/phase3/admission.csv) · [逐请求指标](results/qwen3.8-27b/phase3/requests.csv) · [连续闭环时间线](results/qwen3.8-27b/phase3/closed_continuous.json.gz)

```bash
export PYTHONPATH=src
python3 -m qwen_ratio_sim.cli --scope serving --batching continuous --priority fair --prompts 16 128 --requests 4 --concurrency 2 --chunk-size 16 --decode-steps 3 --linear-merge phase --flash-attention --max-waves-per-dispatch 64 --sample-ratio 5792.61875148 32 1 --request-report /tmp/qwen-requests.json
python3 reports/phase3_requests.py
python3 reports/phase3_requests.py --check
python3 reports/plot_phase3.py
```

## 独立请求组的峰值配比

在两组 64 层混合请求中，**TC ∶ CUDA ∶ SFU = 5160.64 ∶ 32 ∶ 1** 是共同评估过的配比中最大相对耗时损失最小的一点。与各自的最快采样点相比，256-token Prefill + 3 步 Decode 的总耗时增加 0.31%，32-token Prefill + 2 步 Decode 增加 0.36%。两组均使用 128-token Decode 历史、每组一个请求、Decode 优先。[主场景逐点数据](results/qwen3.8-27b/mixed.csv) · [短场景逐点数据](results/qwen3.8-27b/mixed_short.csv)

| 仿真范围 | 最短总时间对应的 TC ∶ CUDA ∶ SFU 峰值比 |
|---|---:|
| 单独 QKV 输入投影，两类层 | 1 ∶ 0 ∶ 0 |
| 线性 Attention 核心，64-token Prefill | 0 ∶ 27.43 ∶ 1 |
| 全 Attention 核心，64-token Prefill | 94.06 ∶ 3.17 ∶ 1 |
| 线性层 Attention 路径含投影与残差 | 2389.05 ∶ 47.03 ∶ 1 |
| 全注意力层 Attention 路径含投影与残差 | 3251 ∶ 5.88 ∶ 1 |
| 64 层含 MLP，256-token Prefill + 3 步 Decode | 5160.64 ∶ 29.63 ∶ 1 |
| 64 层含 MLP，32-token Prefill + 2 步 Decode | 4096 ∶ 27.43 ∶ 1 |

## Phase 2 跨 token 的单层流水

`--scope tokens` 模拟一次已经就绪的单层请求批次。默认使用 Qwen3.8-27B 的线性注意力层，`--layer-index 3` 选择全注意力层。每个请求的本层输入、旧 KV 或递归状态都在 tick 0 就绪。token 的完成时刻取其所在输出块完成 attention residual 的时刻；`--include-mlp` 将终点移至 MLP residual。同一块内的 token 可以同时完成。

| 单层工作负载 | 线性层 Attention 路径最快峰值比 | 全注意力层 Attention 路径最快峰值比 |
|---|---:|---:|
| 32-token Prefill | 2389 ∶ 47.03 ∶ 1 | 2787 ∶ 6.35 ∶ 1 |
| 512-token Prefill | 5574 ∶ 87.09 ∶ 1 | 4424 ∶ 7.41 ∶ 1 |
| 单步 Decode，128-token 历史 | 8848 ∶ 47.03 ∶ 1 | 16384 ∶ 14.81 ∶ 1 |

表中每个配比都在固定预算下以本层完成时间最短为目标，三项依次是 TC 矩阵 FLOP、CUDA 标量操作和 SFU 特殊函数结果每 tick。上述六组均含输入 Norm、所有投影、Attention 和残差，MLP 关闭。采用 BF16、TC/CUDA/SFU 槽数 8/8/4、`q_block=16`、`kv_block=64`、线性块宽 16 和 FIFO。DeltaNet 使用逐 token 的 FP32 状态更新，Full Attention 使用 Flash。异长合批的专门对照另启用 MLP 和 unfused Attention，以测量 KV padding。

**流水证据。** 在参考峰值比 256∶8∶1 的 32-token 全注意力层中，tick 122892 至 184332 之间，TC 正在做 token 0–15 的 Q 投影，CUDA 同时缩放 token 16–31 的 RMSNorm 输出。线性注意力层从 32 增至 512 个输入 token 时，粗粒度跨 token 算子重叠占比从 33.09% 增至 45.06%。512-token 场景若在各大算子组之间设全批屏障，总时间为原流水时间的 1.478 倍。[时间线与配比图](reports/phase2_pipeline.png)

**指标。** `cross_token_operator_overlap` 对同时在**互不相交的请求/token 集合**上执行的不同大算子组取时间并集。`cross_token_kernel_overlap` 细化到 Q 投影、softmax exp 等 kernel。两池重叠占比包含三池同时运行的窗口。`pipeline_efficiency` 是 Work–Span 下界除以 DES makespan。`operator_pipeline_speedup` 是有屏障的对照时间除以流水 DES 时间；屏障顺序为 input_norm、qkv、rope_norm、attention、output，以及启用时的 mlp，组内仍可并行。每个 kernel 的首次等待和重新派发等待按阶段累加。关键路径按数据依赖计算，完成链可追溯实际执行和等待。

**Split-K。** 在 4095-token 历史的单步 Decode 中，参考硬件将分区数从 1 增至 4，整条全注意力路径的 span 从 35,869,728 降至 35,768,352 tick，DES 总时间从 58,224,015 增至 58,233,231 tick。4 分区的显式合并操作占用 9,603 tick 的时间并集，其中部分与其他工作重叠。归并列只累计额外的分区 max、exp、加权 sum/output；各方案都需要的逐行 reciprocal 与最终缩放计入整层工作量。高槽位对照单独固定总吞吐与上下文，改变各池的逻辑槽数。TC/CUDA/SFU 均为 64 槽或均为 128 槽时，参考配置下的四分区仍比单分区略慢。在额外的并行度敏感性实验中，总峰值为 2048∶4∶1、KV 块宽 256、槽数 8/2048/512；四分区相对单分区将 Attention 核心加速 1.694 倍，含 MLP 的单层加速 1.091 倍。标量 merge_max、merge_sum 的并行上限是行数，merge_output 的上限是行数乘输出宽度。[64 组匹配对照](results/qwen3.8-27b/phase2/split_k_slots.csv)

```bash
export PYTHONPATH=src
python3 -m qwen_ratio_sim.cli --scope tokens --layer-index 3 --flash-attention --query-tokens 32 --q-block 16 --sample-ratio 256 8 1 --diagnostics /tmp/layer.json --trace /tmp/dispatch.csv
python3 -m qwen_ratio_sim.cli --scope tokens --layer-index 3 --token-request prefill:29:0 --token-request decode:1:128 --linear-merge phase --context-bucket-size 64 --peak-grid 3 --csv /tmp/ratios.csv
python3 reports/phase2_tokens.py
python3 reports/phase2_tokens.py --check
python3 reports/split_k_slots.py --check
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
| 全注意力，Flash | 2,929,896 | 670,464 |
| 全注意力层的独立 QKV，分离 / 融合 | 137,625,600 / 137,625,600 | 27,525,120 / 27,525,120 |

**CUDA 计量单位。** 每个标量乘、加、减以及 FFMA 各计一个结果。矩阵 TC 仍按每个 FMA 两个 FLOP 计量。当前 CUDA 点积采用单累加器指令模型，点积首项为 MUL，后续每项为 FFMA。宽度 `W` 的 RMSNorm 每行用 `W+1` 条指令计算平方和、均值与 epsilon，归一化和施加权重另计 `2W` 条乘法。RoPE 每个旋转输出分量用一条 MUL 和一条 FFMA。深度卷积按每通道每个 tap 一条计算，边界填充只影响 allocated work。DeltaNet 的每行 Q/K L2 归约计 `K+1` 条指令，`rsqrt` 按配置归属资源池。令 `M=B·H_v·K·V`、`C=B·H_v·V`，每步状态更新计 `3M+2C` 条（衰减、预测、差值与门控、外积更新），读出计 `M` 条。Online/Flash 的块间重缩放每个累加器一条 FFMA，Split-K 的加权点积每个有效分区一条指令。实际 warp 归约、shuffle 和编译器生成的 SASS 需要实测校准。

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

默认示例使用参考预算三等分。用 `--anchor-shares` 替换参考设备的成本先验时，归一化时间单位仍固定，使同一设备在其参考分配下保持相同容量。图中的硬件标记取各池参考峰值除以对应 κ 再归一化后的预算位置。公开峰值能提供吞吐比；真实面积或功耗密度还需各池的独立预算数据。默认槽数为 8 / 8 / 4。`--hardware synthetic` 复用旧实验的 BF16 系数 1024 / 16 / 1。[硬件配置](src/qwen_ratio_sim/configs/hardware.json)

Qwen2.5-7B 的历史基准保存在 results 根目录。Qwen3.8-27B 的活动基准位于独立模型目录。[Qwen3.8-27B 扫描结果](results/qwen3.8-27b/mixed.csv)
