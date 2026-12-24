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

### 2.1 五实现同机同次对比（24 形状点，fp16）

| 实现 | 峰值 TFLOPS | 均值 TFLOPS | 说明 |
|---|---|---|---|
| FA3-Mars (HCFLASH) | **141.1** | 100.3 | 本组合同伴仓 `flash-attn-3-mars`（SDK HCFLASH 内核） |
| **FA2-Mars (tuned)** | 137.1 | **104.0** | 本仓调优后默认 |
| Torch native SDPA | 137.2 | 100.8 | `torch.nn.functional.scaled_dot_product_attention` |
| Self-built FA3（FA3 API + 自编译 FA2 内核） | 138.1 | 100.9 | FA3 API 跑在自编译 FA2 内核上（v3.0.0 形态） |
| FA3 vendor binary | 131.5 | 78.7 | 厂商预编译 FA3 二进制（d=64 均值 61.1，回退明显） |

- 均值比（24 点）：FA2/SDPA **1.05×**（22/24 点 ≥1.0，最低 0.998）；FA2/FA3-vendor **1.44×**；
  在受控交替计时轮次中 FA2 vs SDPA 曾达 **1.14×**（24/24 全胜，+0.7~+25.1 TFLOPS）——见
  `mars/reports/FA2_VS_NATIVE_REPORT.md`。
- 与厂商 HCFLASH 库同进程受控对拍：d=128 **均值比 1.001×（已对齐）**、d=64 **1.125×（领先）**，
  峰值 140.9 vs 143.8（原始记录 `benchmarks/data/fa2_vs_hcflash_controlled.txt`）。
- 历史全网格报告（2026-12-22 调优前基线）：`mars/reports/PERFORMANCE.md`（保留作对照存档）。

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
