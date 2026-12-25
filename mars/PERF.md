# PERF — flash-attention-mars 性能基准与平台特性优化台账

> 规范 §6A.15：记录对照口径与真实测得的绝对值（有基线则对比），并建平台特性性能优化台账。
> GPU 泛称 Mars GPU。原始数据与脚本在 [benchmarks/](benchmarks/)。

## 1. 对照口径

| 维度 | 口径 |
|---|---|
| 网格 | 与上游 `benchmarks/bench_sm90.py` 一致：`head_dim ∈ {64,128}`、`hidden=2048`（`heads=2048/d`）、`seqlen ∈ {512,1024,2048,4096,8192,16384}`、`batch=16384/seqlen`、`causal ∈ {False,True}`、fp16（部分含 bf16） |
| 计分 | `fwd TFLOPS = 4·b·s²·heads·d / t`（causal FLOPs 折半）；`fwd+bwd` 按上游 `3.5×` fwd FLOPs 计 |
| 计时 | `torch.cuda.synchronize()` 包裹 `perf_counter`；warmup 2–3 次，取 6–12 次中位/均值 |
| 环境 | Mars GPU 单卡独占（`CUDA_VISIBLE_DEVICES` 指定空闲卡），fp16，`LD_LIBRARY_PATH` 含 SDK 与 torch lib |
| 噪声 | 共享机器 ±2–5 TFLOPS（~2–4%）为正常波动；同次交替对拍结果优先 |

## 2. 当前基线绝对值（调优后默认配置）

调优后默认 = 前向 cfg1（m128n64 4w）+ per-shape table + grid `block_type=4`；反向 cfg1。

- **前向峰值**：d=128 non-causal 137.0–140.3 TFLOPS、causal 最高 **140.9 TFLOPS**；
  d=64 最高 **111.2 TFLOPS**（调优前 m64n64 默认：102.3 / 102.5 / 93.9）。
- **反向 fwdbwd**（TFLOPS）：d=128 c0 S4096 **115.4**（原 85.1，+36%）、S8192 **116.7**（原 95.1）、
  S16384 **126.0**（原 92.9）；d=64 c0 S4096 **84.9**（原 75.6）。

### 2.1 FA2 家族同机同次对比（2026-12-24，24 形状点，fp16）

本节仅对比 FA2 系实现与 torch 原生 SDPA（上游口径，warmup 3 + 10 次中位）：

| 实现 | 峰值 TFLOPS | 均值 TFLOPS | 说明 |
|---|---|---|---|
| **FA2-Mars (tuned)**（本仓） | **136.5** | **101.0** | host dispatch + grid 调优默认 |
| FA2 native（厂商预编译 wheel） | 135.9 | 96.9 | 内嵌厂商 `hcKernelScheduler` 调优层 |
| Torch native (SDPA) | 134.8 | 90.9 | `torch.nn.functional.scaled_dot_product_attention` |
| FA2 2.8.3（上游移植构建） | 98.6 | 77.5 | 同平台编译的上游 2.8.3 线 |

- 均值比：本仓 / FA2 native **1.056×**；本仓 / SDPA **1.129×**；本仓 / FA2 2.8.3 **1.293×**。
- 厂商预编译 wheel 因内嵌 host 调优层（`MHA_SOLUTION_PATH`/`hcKernelScheduler`）而达到 ~136 峰值，
  本仓通过纯 host dispatch 与 grid 布局调优在源码级追平并反超。
- 完整逐点数据与脚本：`mars/reports/FA2_FAMILY_COMPARISON.md`、`mars/benchmarks/data/fa2_family_*.jsonl`。
- 历史原始全网格报告（2026-12-22 调优前）：`mars/reports/PERFORMANCE.md`。

## 3. 平台特性性能优化台账

| 优化项 | 依托的 Mars 平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应提交 |
|---|---|---|---|---|---|---|
| 前向 dispatch config 选择（htcore 16×16×16 MMA tile 选优） | host 按 head_dim/seqlen 选预生成 kernel traits（m128n64 4w 替代 m64n64 4w） | d=128 峰值 102.3 / causal 102.5；d=64 93.9 | d=128 **140.3** / causal **140.9**；d=64 **110.8** | **+38%（d=128）/ +18%（d=64）** | `MHA_FWD_CFG=0` | `cd768b0` |
| per-shape tuning table | 按 (head_dim, seqlen, causal) 查表选 config | cfg1 统一（d=64 大 S 非最优） | d=64 非 causal S≥8192 选 cfg2（m128n128） | 2/24 形状点再提 ≤1%，其余保持最优 | 删除 `fwd_cfg_table` 特判或设 `MHA_FWD_CFG` | `6635ae6` |
| grid layout（grid 维度顺序） | `block_type` 4（grid `(b,h,m_block)`）改善 CTA 调度/L2 局部性 | block_type=5 平均 101.9 TFLOPS | block_type=4 平均 **111.2** TFLOPS；causal S1024 d128 79.3→101.9 | 均值 **+9.3%**，causal 最高 +28% | `MHA_DEBUG_FWD_GTYPE=5` | `9d249f8` |
| 反向 dispatch config 选择 | m32n128 8w（d=128）/ m16n128 4w（d=64）替代 m32n64 / m64n64 | fwdbwd d=128 S4096 85.1、S8192 95.1、S16384 92.9 | **115.4 / 116.7 / 126.0** | **+12% ~ +36%** | `MHA_BWD_CFG=0` | `bd714d7` |
| 反向 balance-grid 修复（正确性前提） | host `is_balance` 门控对齐 causal 配对 kernel 路径 | s=8192/d=128/non-causal 梯度错误，性能数字失真 | 12/12 梯度 PASS，有效吞吐恢复 | 正确性修复（性能数字变为真实有效） | 不可回退（回退即引入数值错误） | `d7058cf` |

## 4. 已探查但未采纳 / 未做项（诚实记录）

- **split-KV 前向 selector**：htcore1000 的 `flash_fwd_splitkv_kernel` 在**所有** config 下触发
  `Xnack Error/ATU Fault`（含旧默认 m64n64），属硬件/移植层已知缺口 → 已回退该 selector。
  注：hdim64 的 splitkv 仅实例化了 m64n64/m16n16。
- **grid layout 早期误判**：早期单次粗扫曾认为 gtype=5 最优，24 形状点重复测后推翻（g4 显著更优）——
  调优结论须以重复测量与多点网格为准。
- **未覆盖档位**：反向每 head_dim 仅 2 个已编译 config；htcore1500 kernel 配置未扫；
  causal d=128 S1024 单点略低于 HCFLASH 库（79.1 vs 87.1），后续可对中间档位做形状特化。
- **升级上游版本**：评估过 2.7.4.post1 / 2.8.3，Mars 实际运行的 htcore kernel 逐字节一致，无性能收益，
  维持 2.6.3 基线（见 `mars/docs/UPSTREAM-TRACK.md`）。


## 5. SDK 自带算子库基线与「基线不是上限」评估（2026-12-24 增补）

- **SDK 基线口径**：按 `mars-hpcc-github` §6A.15，以 SDK 自带注意力内核库 **HCFLASH**（`libhcFlashAttn.so`）的同口径实测为第一参照基线。
  此前同机同进程受控对拍（24 形状点，fp16）实测：HCFLASH 峰值 **143.8 TFLOPS**（d=128 causal S16384），
  本仓调优后 FA2-Mars 峰值 **140.9**、均值比 d=128 为 **1.001×**（已对齐基线）、d=64 为 **1.125×**（领先基线）。
  原始记录：`mars/benchmarks/data/fa2_vs_hcflash_controlled.txt`。
- **基线不是上限——剩余空间评估结论**：
  - 已在 host 层把本仓从 102.3 提升到 140+ 并追平 HCFLASH 基线，但**不就此视为终点**；
  - 已识别仍可提升的方向：① d=128 causal 中短序列（S1024）单点仍低于 HCFLASH（79.1 vs 87.1），可通过 causal 中档位
    的 per-shape config/grid 特化补齐；② htcore1500 分支尚未做 config 扫描；③ device kernel 层如大 BN tile 的 LDS 双缓冲、
    causal balance 更细粒度负载划分仍有理论空间（但当前 d=128 已接近该非异步架构下 ~140 的平台级带宽/计算瓶颈区间）；
  - 回退条件：任何新表项若拉低其他形状，回退到已验证的 cfg1 / block_type=4 默认。


## 6. 官方口径 fwd+bwd 指标与 2.8.3 启动优化（2026-12-25）

- **fwd+bwd（3.5×fwd，与上游 A100/H100 官方图同口径）**：FA2-Mars 峰值 **121.5 TFLOPs/s**（d=128 c0 S16384），
  d=64 峰值 88.8，causal d=128 峰值 119.7；A100/H100 官方 FA2 峰值 203 / 338。详见 `mars/reports/FA2_METRICS_AND_STARTUP.md`。
- **平台特性优化台账新增**：FA2 2.8.3 入口关闭 `torch.library.custom_op`（`FLASH_ATTN_ENABLE_CUSTOM_OPS` 默认关，
  避免首次调用懒加载 `torch._dynamo` ≈570 ms）——**首次调用 570.6 → 1.57 ms（363×）**；稳态性能不变
  （交错 A/B 1.007–1.013×），梯度 `verify_grads.py` 12/12 PASS；回退条件：设 `FLASH_ATTN_ENABLE_CUSTOM_OPS=1` 恢复
  `torch.compile` 支持（在本 torch 构建下会因 `_inductor.config.hpcc` 缺失而报导入错，故默认关闭）。

- **2.8.3 移植线调优（2026-12-25）**：将本仓 3 个 host 调优文件 + `_USE_CUSTOM_OPS` 启动守卫移植到 2.8.3 树，均值 77.5→95.8/112.7 TFLOPS（两轮）、峰值 98.6→140.5，启动 570.6→2.10 ms，12/12 PASS；与 2.6.3 调优主线等价（1.010×）。详见 `mars/reports/FA2_283_TUNING.md`。

- **同轮交错 A/B 复核（2026-12-25）**：fa2-2.8.3 调优线均值 110.9 / 103.8（两轮）> fa2 原生 108.7 / 101.2 > fa2-2.6.3 调优 102.2 / 93.7；**当前最优为 fa2-2.8.3 调优线**（1.049× / 1.058× 于原生）。详见 `mars/reports/FA2_283_TUNING.md` §4。
