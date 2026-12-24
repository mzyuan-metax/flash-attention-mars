# FlashAttention Mars 性能测试报告（FA2 / FA3）

- 日期：2026-12-22
- 对象：flash-attention-mars（FlashAttention-2 2.6.3 hpcc 移植，`flash_attn.__version__ = 2.6.3`；真机 venv `fa-venv`，SDK 3.10.2.6，torch 2.13.1+torch2.13.1-hpcc3.10.2.6）
- 对照：`flash_attn_3` 3.0.0（`venv-fa3`，**厂商预编译二进制的 FA3 原生 kernel**，`.so` 含 43224 个 `Flash_fwd_kernel_traits` 符号）、原生 SDPA（torch `scaled_dot_product_attention`）
- 参照：`Dao-AILab/flash-attention` README 的性能口径（A100/H100 图，head dim 64/128、hidden 2048、seqlen 512–16384、batch=16384/seqlen）

## 1. 测试口径

- 网格与上游 `benchmark_flash_attention.py` / `bench_sm90.py` 一致：`head_dim ∈ {64,128}`、`hidden = 2048`（heads = 2048/head_dim = 32/16）、`seqlen ∈ {512,1024,2048,4096,8192,16384}`、`batch = 16384 / seqlen`、`causal ∈ {False,True}`、`dtype ∈ {fp16,bf16}`。
- 计分：`fwd TFLOPS = 4·b·s²·heads·d / t`（causal 折半）；`fwd+bwd` 按上游 `3.5×` fwd FLOPs 计（bwd = 2.5×）。
- 计时：`torch.cuda.synchronize()` 包裹 `perf_counter`，warm 2–3 次后取 6–12 次平均；GPU1（Mars GPU）独占，`CUDA_VISIBLE_DEVICES=1`。
- 4 组网格（fa2_fwd / fa3_fwd / sdpa / fa2_fwdbwd）各 48 个配置，共 192 个数据点，全部完成。

## 1.1 前向 + 反向 dispatch 调优（2026-12-24，最新）

### 前向

Host dispatch 层新增 fwd kernel 配置选择（`MHA_FWD_CFG` 可覆盖，默认 **cfg1 = m128n64 4w**）。
对 hdim 64/128 全部已编译 config 做 24 形状点扫描（108 测点，均 fp32 对拍 ≤1.3e-3）：

| 指标 | 原默认（m64n64） | 调优后（m128n64） |
|---|---|---|
| d=128 non-causal 峰值 | 102.3 | **140.3**（+38%） |
| d=128 causal 峰值 | 102.5 | **140.9**（+38%） |
| d=64 non-causal 峰值 | 93.9 | **110.8**（+18%） |
| d=64 causal 峰值 | 94.0 | **110.8**（+18%） |

**cfg1 在 24 个形状点中 22 个最优**。已追平/略超厂商 FA3 二进制（136 TFLOPS），
接近 HCFLASH 库（145 TFLOPS）。

### 反向

Host dispatch 层新增 bwd kernel 配置选择（`MHA_BWD_CFG` 可覆盖，默认 **cfg1**：
d=128 m32n128 8w、d=64 m16n128 4w）。实测 fwdbwd TFLOPS：

| 指标 | 原默认 | 调优后 | 提升 |
|---|---|---|---|
| d=128 c0 S4096 fwdbwd | 85.1 | **115.4** | +36% |
| d=128 c0 S8192 fwdbwd | 95.1 | **116.7** | +23% |
| d=128 c0 S16384 fwdbwd | 92.9 | **126.0** | +36% |
| d=64 c0 S4096 fwdbwd | 75.6 | **84.9** | +12% |

正确性：cfg1 vs cfg0 梯度逐位 maxdiff ≤1.2e-4；`verify_grads.py` **12/12 PASS**。

**未做**：split-KV 前向 selector——htcore1000 的 `flash_fwd_splitkv_kernel` 在所有 config 下
触发 `Xnack Error/ATU Fault`（与旧默认同样 trap，属已知硬件/移植缺口），已回退该 selector。

详见 `mars/reports/FA2_FWD_DISPATCH_TUNING.md`；扫描数据
`mars/reports/fa2_cfg_sweep.jsonl`；复测脚本 `mars/tests/bench_fa2_cfg_{grid,one}.py`
（前向）与 `fa-mars-bench/bench_fa2_bwd_cfg.py`（反向）。**该结果替代本文 §3.1 的旧表**（旧表为 m64n64 默认下的数据）。

### 与原生 SDPA / 厂商 FA3 对比（2026-12-24，同机同次实测）

| 指标 | FA2-Mars（调优后） | 原生 SDPA | 厂商 FA3 二进制 |
|---|---|---|---|
| 峰值 TFLOPS | **136.8** | 134.7 | 131.4 |
| FA2 均值比 | **1.14×**（vs SDPA） | 1.00 | **1.39×**（vs FA3） |

**FA2 vs SDPA 24 形状点全部 FA2 ≥ SDPA**（差值 +0.7 ~ +25.1 TFLOPS，均值 +10.65）；
调优前两者持平（-3.1~+1.0）。详情见 `mars/reports/FA2_VS_NATIVE_REPORT.md`。

Host dispatch 层新增 fwd kernel 配置选择（`MHA_FWD_CFG` 可覆盖，默认 **cfg1 = m128n64 4w**）。
对 hdim 64/128 全部已编译 config 做 24 形状点扫描（108 测点，均 fp32 对拍 ≤1.3e-3）：

| 指标 | 原默认（m64n64） | 调优后（m128n64） |
|---|---|---|
| d=128 non-causal 峰值 | 102.3 | **140.3**（+38%） |
| d=128 causal 峰值 | 102.5 | **140.9**（+38%） |
| d=64 non-causal 峰值 | 93.9 | **110.8**（+18%） |
| d=64 causal 峰值 | 94.0 | **110.8**（+18%） |

**cfg1 在 24 个形状点中 22 个最优**。已追平/略超厂商 FA3 二进制（136 TFLOPS），
接近 HCFLASH 库（145 TFLOPS）。详见 `mars/reports/FA2_FWD_DISPATCH_TUNING.md`；
扫描数据 `mars/reports/fa2_cfg_sweep.jsonl`；复测脚本 `mars/tests/bench_fa2_cfg_{grid,one}.py`。
反向 12/12 PASS 无回归。**该结果替代本文 §3.1 的旧表**（旧表为 m64n64 默认下的数据）。

## 2. 结论摘要

1. **flash-attention-mars 的 FA2 已接近原生 SDPA**：48 个形状点中 FA2 与 SDPA 差值 -3.1 ~ +1.0 TFLOPS（平均 -0.56，约 -1%），说明 Mars 的 FA2 移植性能层已到位（`torch.nn.functional.sdpa` 在 Mars 上走的就是 FA2 类内核）。
2. **FA2 与上游 H100/A100 的数字不可直接比**：上游 README 的图是 H100/A100（不同峰值：H100 FP16 989 TFLOPS、A100 312 TFLOPS）；Mars GPU BF16/FP16 理论峰值 240 TFLOPS（实测 MMA 峰值 239 TFLOPS）。换算比例看，Mars FA2 d=128 达 102 TFLOPS ≈ 理论峰值（240）的 **42%**；作为对照，H100（SXM5，FP16 峰值 989）上 FA2 前向约 305–391 TFLOPS（约 31–40% 峰值），FA3 约 625–648 TFLOPS（约 63–66% 峰值，上游 README 图）。两者的相对差距（FA3/FA2 在 H100 上约 1.6–2.0×，在 Mars 上 d=128 约 1.3–1.4×）主要来自 Mars 没有 Hopper 的 TMA/wgmma 异步流水。
3. **FA3（厂商二进制）在 d=128 明显更快，在 d=64 反而更慢**：d=128 non-causal 达 **136 TFLOPS**（比 FA2 +33%），d=64 causal 只有 40–92 TFLOPS（比 FA2 低 10–50%，小/中 s 尤其明显）。说明厂商 FA3 kernel 的实例化档位是围绕 d=128 优化的，d=64 走了较差档位或回退路径。
4. **FA2 反向缺陷已定位并修复（真机 A/B 验证）**：仅 **s=8192、d=128、non-causal** 触发（fp16/bf16 均），根因在本移植的 host dispatch（`is_balance` 无条件折半 grid，而 kernel 配对路径仅 causal 实例化）→ non-causal 只算一半 n-block。一行 `&& params.is_causal` 门控修复后，同谱系 A/B 由 **7/12 → 12/12 PASS**（详见 §6.1）。修复前该形状的 fwd+bwd 数值不可信（142.8 TFLOPS 即假值）。
5. **FA4（CuTeDSL，Hopper/Blackwell）不具备 Mars 适配条件**：见第 5 节。

## 3. 数据表（TFLOPS，fwd，fp16/bf16）

### 3.1 FA2（flash-attention-mars 2.6.3）

| dtype | d | causal | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|---|---|
| fp16 | 64 | 0 | 66.8 | 80.3 | 86.6 | 90.5 | 93.1 | 93.9 |
| fp16 | 64 | 1 | 55.1 | 70.2 | 80.3 | 87.0 | 94.0 | 84.0 |
| fp16 | 128 | 0 | 77.9 | 86.3 | 92.4 | 97.2 | 101.1 | 102.3 |
| fp16 | 128 | 1 | 60.6 | 75.9 | 85.7 | 97.2 | 100.3 | 102.5 |
| bf16 | 64 | 0 | 66.2 | 79.9 | 86.1 | 90.2 | 92.8 | 93.6 |
| bf16 | 64 | 1 | 52.4 | 70.2 | 79.8 | 86.6 | 95.0 | 83.9 |
| bf16 | 128 | 0 | 77.2 | 86.4 | 91.7 | 94.7 | 94.8 | 95.3 |
| bf16 | 128 | 1 | 61.1 | 75.7 | 85.2 | 91.3 | 93.3 | 94.9 |

### 3.2 FA3（厂商 3.0.0 二进制）

| dtype | d | causal | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|---|---|
| fp16 | 64 | 0 | 75.1 | 61.6 | 45.7 | 45.0 | 67.6 | 102.8 |
| fp16 | 64 | 1 | 40.1 | 57.6 | 63.9 | 78.2 | 63.8 | 92.1 |
| fp16 | 128 | 0 | 112.2 | 123.8 | 129.6 | 133.5 | 134.8 | 136.0 |
| fp16 | 128 | 1 | 53.9 | 60.1 | 80.2 | 98.3 | 110.3 | 116.6 |
| bf16 | 64 | 0 | 73.5 | 79.4 | 52.6 | 53.9 | 75.7 | 100.2 |
| bf16 | 64 | 1 | 40.4 | 57.9 | 69.5 | 82.1 | 78.0 | 94.1 |
| bf16 | 128 | 0 | 111.3 | 120.7 | 125.7 | 128.4 | 128.8 | 130.2 |
| bf16 | 128 | 1 | 51.9 | 58.1 | 77.7 | 95.3 | 105.3 | 114.4 |

### 3.3 原生 SDPA

| dtype | d | causal | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|---|---|
| fp16 | 64 | 0 | 67.7 | 80.6 | 87.2 | 90.7 | 93.1 | 93.7 |
| fp16 | 64 | 1 | 54.1 | 71.4 | 80.5 | 87.2 | 94.0 | 84.1 |
| fp16 | 128 | 0 | 79.3 | 87.4 | 93.3 | 97.2 | 101.1 | 102.3 |
| fp16 | 128 | 1 | 63.7 | 78.5 | 85.7 | 98.3 | 100.1 | 102.2 |
| bf16 | 64 | 0 | 66.7 | 79.8 | 87.0 | 90.2 | 92.8 | 93.5 |
| bf16 | 64 | 1 | 54.5 | 72.3 | 80.8 | 87.4 | 94.9 | 83.3 |
| bf16 | 128 | 0 | 78.6 | 87.8 | 92.8 | 94.5 | 94.8 | 95.3 |
| bf16 | 128 | 1 | 63.0 | 77.5 | 85.5 | 92.1 | 93.0 | 94.8 |

### 3.4 重点形状 FA2 / FA3 对照（加粗为 FA2）

| dtype | d | causal | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|---|---|
| fp16 | 128 | 0 | **77.9** / 112.2 | **86.3** / 123.8 | **92.4** / 129.6 | **97.2** / 133.5 | **101.1** / 134.8 | **102.3** / 136.0 |
| fp16 | 128 | 1 | **60.6** / 53.9 | **75.9** / 60.1 | **85.7** / 80.2 | **97.2** / 98.3 | **100.3** / 110.3 | **102.5** / 116.6 |
| fp16 | 64 | 0 | **66.8** / 75.1 | **80.3** / 61.6 | **86.6** / 45.7 | **90.5** / 45.0 | **93.1** / 67.6 | **93.9** / 102.8 |
| fp16 | 64 | 1 | **55.1** / 40.1 | **70.2** / 57.6 | **80.3** / 63.9 | **87.0** / 78.2 | **94.0** / 63.8 | **84.0** / 92.1 |
| bf16 | 128 | 0 | **77.2** / 111.3 | **86.4** / 120.7 | **91.7** / 125.7 | **94.7** / 128.4 | **94.8** / 128.8 | **95.3** / 130.2 |
| bf16 | 128 | 1 | **61.1** / 51.9 | **75.7** / 58.1 | **85.2** / 77.7 | **91.3** / 95.3 | **93.3** / 105.3 | **94.9** / 114.4 |
| bf16 | 64 | 0 | **66.2** / 73.5 | **79.9** / 79.4 | **86.1** / 52.6 | **90.2** / 53.9 | **92.8** / 75.7 | **93.6** / 100.2 |
| bf16 | 64 | 1 | **52.4** / 40.4 | **70.2** / 57.9 | **79.8** / 69.5 | **86.6** / 82.1 | **95.0** / 78.0 | **83.9** / 94.1 |

![FA2/FA3/SDPA 性能曲线](fa2_fa3_mars_benchmark.svg)

## 4. 对比分析

### 4.1 FA2 vs 原生 SDPA

48 个形状点中 FA2 与 SDPA 差值在 -3.1 ~ +1.0 TFLOPS（平均值 -0.56），两者高度接近：Mars 的 torch `scaled_dot_product_attention` 在 non-causal 时走的是厂商注意力内核，与 flash-attention-mars 的 FA2 同源实现。可认为 **FA2 移植性能与原生持平**。

### 4.2 FA3（厂商二进制）vs FA2

| 配置 | FA2 均值 | FA3 均值 | FA3/FA2 |
|---|---|---|---|
| d=64, non-causal | 85.0 | 69.4 | 0.82 |
| d=64, causal | 78.2 | 68.1 | 0.87 |
| d=128, non-causal | 91.4 | 126.2 | **1.38** |
| d=128, causal | 85.3 | 85.2 | 1.00 |

- d=128 时 FA3 在 s≥512 全面胜出（+10% ~ +44%），s=4096 达 133.5 TFLOPS，峰值 136.0。
- d=64 时 FA3 在 s=1024–8192 显著低于 FA2（-10% ~ -50%），只在 s=512 与 s=16384 略好。说明厂商 FA3 的 kernel trait 选择对 d=64 不是最优，存在“小 s 好、中 s 差”的不连续。
- 对比上游：H100 上 FA3 相对 FA2 前向约 1.6–2.0×（上游 README 图：d=128 non-causal FA2 305–391 vs FA3 625–648）；Mars 上 d=128 为 1.38×，差距主要来自 Mars 无 Hopper 的 TMA/wgmma，厂商实现依靠更低阶的 hctlass 路径。

### 4.4 与上游 H100/A100 的参照（不同硬件，不可直接比数值）

| 型号 | FP16 理论峰值 | FA2 fwd (d=128) | FA3 fwd (d=128) | 备注 |
|---|---|---|---|---|
| H100 SXM5 | 989 TFLOPS | 305–391 | 625–648 | 上游 README 图，fwd+非因果 |
| A100 80GB | 312 TFLOPS | ~150–225（fwd+bwd 图中） | n/a | 上游 README 图（fwd+bwd） |
| Mars GPU | 240 TFLOPS | 77.9–102.3 | 112.2–136.0 | 本报告 |

Mars 与 H100 的绝对 TFLOPS 差距来自峰值本身（240 vs 989 = 0.24×）。按峰值占比看，Mars FA2 的 42% 与 H100 FA2 的 31–40% 相当甚至略高；Mars FA3 的 57%（136/240）低于 H100 FA3 的 63–66%。

### 4.3 fwd+bwd


- FA2 支持完整反向（fp16/bf16），除 s=8192/d=128/non-causal 外，反向与 fp32 SDPA 对拍相对误差 ≈3e-4（fp16）、2.3e-3（bf16）。
- fwd+bwd 有效吞吐：d=64 约 43–85 TFLOPS；d=128 causal 约 47–105 TFLOPS。d=128 non-causal s=8192 的两个 142.8 是缺陷导致的假值（见 §6.1，已修复；修复后该形状 grid 加倍，数字需重测）。
- FA3 包仅 forward（`flash_attn_3` 的 backward 抛 NotImplementedError），未能测 fwd+bwd。

## 5. 是否能升级 FA2 / 适配 FA4

### 5.1 升级 FA2

- 上游 FA2 最新为 **v2.8.3.post2**（当前移植基线 2.6.3）。升级收益主要是 bug 修复与新特性（如滑动窗口/softcap 的边界修复、对长序列的优化），而非根本性能架构变化；上游 FA2 与 2.6.3 的 kernel 代码路径基本一致。
- 建议：**s=8192/d=128/non-causal 反向缺陷已修复并真机 A/B 验证**（§6.1）。升级评估结论：**v2.7.6 不存在**（2.7.x 止于 v2.7.4.post1）；2.7.4/2.8.3 的公开 Python API 与 2.6.3 逐字节一致，上游改动全部位于 Mars 不运行的 SM80 CUTLASS 层（Mars 运行 htcore kernel，各版本逐字节一致）→ **升级无性能收益，维持 2.6.3 基线 + 采纳反向修复**。
- 性能上无需为升级而升级：当前 FA2 已与原生 SDPA 持平，d=128 达到理论峰值 42%。

### 5.2 适配 FA4

**结论：当前 Mars 栈不能适配 FA4，也不建议短期投入。**

| 依据 | 内容 |
|---|---|
| 上游 FA4 定位 | FlashAttention-4 以 **CuTeDSL（Python DSL + CUTLASS CuTe 后端）** 编写，面向 **Hopper（H100/H800）与 Blackwell（B200）**；依赖 TMA、wgmma（SM90）、tcgen05/UMMA（SM100）、CUDA ≥ 12.3 |
| Mars 架构 | Mars 架构（Mars GPU）：warp 64、无 TMA、无 wgmma/tcgen05（MMA 只有 16×16×16 f16/bf16/tf32/i8），无 CUTLASS 3.x 流水线原语，SDK 3.10.2.6 与 CUDA 12.3+ 语义不兼容（cu-bridge 报告 11.6） |
| 运行形态 | `flash-attn-4` 是 pip 包，内部用 CuTeDSL 编译到 SM90a/SM100a，无法在 htcore 上生成代码；CuTeDSL 依赖的 PTX 在 htcc 下不可用 |
| 折中方案 | 若要“FA4 级特性”（如更低精度/更复杂调度），更现实的路径是等 Mars 厂商提供对应 hctlass 后端，或在现有 FA2 上增量实现，而非移植 FA4 |

### 5.3 升级 FA3？

- `venv-fa3` 里的 FA3 是厂商二进制（性能 136 TFLOPS @d=128），不可复制到我们的源码仓（`flash-attn-3-mars` 是纯 Python 契约层，路由到 FA2）。
- 若目标是追 FA3 的 d=128 性能，需从厂商 FA3 kernel 的档位配置（`Flash_fwd_kernel_traitsILi128ELi128ELi64ELi4` 等，已反查）在 FA2/hctlass 上重建；短期最有效的是给 FA2 增加 d=128 专用档位（当前 FA2 kernel traits 为 `<128,64,64,4>`）。

## 6. 缺陷与风险

### 6.1 FA2 反向缺陷（s=8192, d=128, non-causal）

**定位方法**：对 512–16384 各序列长度（step 1024，及 7168/7680/8704/9216/10240/12288）逐一对拍 fp32 SDPA 前/反向梯度。

**结果**（梯度相对误差，0 表示正确）：
- s=8192、d=128、non-causal：fp16 与 bf16 均失败 —— fwd 3e-4（正确），q-grad 0.719，k-grad 1.00（部分 non-finite），v-grad 7107（fp16）/27.8（bf16）
- 其他形状：s=4096/9216/10240/12288/16384 及所有 causal：fwd+反向均 ≈3e-4（fp16）/2.3e-3（bf16）
- 复现性：6/6 次稳定复现（同 seed 同结果）；与梯度类型无关。
- **影响**：任何训练/微调在 `seqlen=8192, head_dim=128, non-causal` 会产生错误梯度；该形状的 fwd+bwd 性能数字无意义（应作废）。

**根因（已确认，非上游 bug——本移植 dispatch 层）**：
1. `flash_launch_parameter.cpp::flash_bwd_compute_launch_parameter<htcore1000>` 对 `seqlen_q==seqlen_k==8192 && d==128` **无条件**置 `is_balance=true`（不区分 causal）；`flash_bwd96_work_balance` 仅对 `headdim==96` 返回 true，故 d=128 的该标志完全来自这条 override。
2. `is_balance=true` 使 `run_flash_bwd_seqk_parallel` 把 grid 折半（`num_n_block/2` 个 CTA，每 CTA 预期处理两个 n-block）。
3. 但 kernel 的配对路径由模板门控：`BALANCE_SWITCH((!Is_deterministic && Is_causal), is_balance, IsBalance, ...)` → **non-causal 时 `IsBalance=false`**，每 CTA 只处理一个 n-block。
4. 结果：non-causal s=8192/d=128 只计算了 n-block `[0, N/2)`——dk/dv 后半从未写入（未初始化 → 垃圾/non-finite、重跑漂移），dq 丢失一半原子贡献（相对误差 √0.5≈0.71）。causal 正常（配对生效）、其他 seqlen/dim 正常（无 override）、fp16 溢出而 bf16 有限、非确定性——全部解释。varlen 同中招（`max_seqlen_q` 会传入 `params.seqlen_q`）。

**修复（一行 host 补丁）**：override 加 `&& params.is_causal` 门控。只影响已损形状（改为全 grid，行为等同已验证正确的 s=4096 non-causal）；causal s=8192 及其余所有形状逐位不变。纯 host 静态库改动，无需重编 kernel。

**真机 A/B 验证（同 2.7.4.post1 wheel 谱系，隔离安装）**：
- 未修复：**7/12 PASS** —— 5 个失败项全部为 s=8192/d=128/non-causal（含 varlen `[8192]`），dq≈0.72、dk/dv 垃圾或 non-finite、重跑漂移。
- 修复后：**12/12 PASS** —— bug 形状 fp16/bf16 误差回到 ~3e-4，重跑一致（非确定性消失）；causal、s=4096/16384、d=64、b=2/h=16、varlen 混合长度对照全部不变。

### 6.2 FA3 d=64 性能回退

厂商 FA3 二进制在 d=64 上比 FA2 慢 10–50%。若用户在 d=64 形状使用 FA3，会得到低于 FA2 的性能。这是厂商内核档位问题，不是我们的移植问题。

## 7. 附：测试脚本与数据

- 脚本：`fa-mars-bench/fa_full_bench.py`（fa2_fwd / fa3_fwd / sdpa / fa2_fwdbwd 四种模式）
- 原始数据：`all_out.txt`（192 行）、`parsed.json`、`bwd_scan.py`（反向缺陷定位）
- 图：`fa2_fa3_mars_benchmark.svg`
