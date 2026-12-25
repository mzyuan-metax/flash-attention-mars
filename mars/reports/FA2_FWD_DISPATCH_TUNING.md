# FlashAttention-2 Mars dispatch 调优层（复刻厂商 kernel scheduler 思路）

> 日期：2026-12-24。目标：在 `flash-attention-mars` 的 host dispatch 层加入可选的
> kernel 配置选择，并把默认配置从固定 tile 切换到实测最优配置（前向 + 反向）。

## 1. 背景：厂商调优层做了什么

SDK 的 `libhcFlashAttn.so` 在 FA2 源码之上带了一层 host 侧 **kernel scheduler /
tuning table**（符号：`hcKernelScheduler::get_solution`、`hcFlashFlashTuningTable`、
`fwd_hdim64_advanced` / `fwd_hdim128_advanced`、`MHA_SOLUTION_PATH`）。它按 problem
key（arch × head_dim × seqlen × causal × dtype …）查表选 kernel 配置。
本仓移植的 dispatch 原先**每个 (arch, head_dim) 固定一个 kernel 配置**（hdim64/128
前向 m64n64；反向 d128 m32n64、d64 m64n64）——这是 102 TFLOPS vs 厂商 145 TFLOPS 的一部分差距。

## 2. 本仓实现的调优层（最小可验证版本）

### 2.1 前向（`flash_fwd_dispatch_template.h`）

- `fwd_cfg_selector(head_dim, arch)`：读 `MHA_FWD_CFG`（调试/调优用），默认 **cfg 1**。
- hdim64（htcore1000）可选 config：cfg0=m64n64 4w（原默认）、**cfg1=m128n64 4w**、
  cfg2=m128n128 4w、cfg3=m32n32 2w、cfg4=m16n16 1w
- hdim128（htcore1000）可选 config：cfg0=m64n64 4w（原默认）、**cfg1=m128n64 4w**、
  cfg2=m128n32 4w、cfg3=m64n32 4w

### 2.2 反向（`flash_bwd_dispatch_template.h`）

- `bwd_cfg_selector()`：读 `MHA_BWD_CFG`，默认 **cfg 1**。
- hdim64：cfg0=m64n64 4w（原默认）、**cfg1=m16n128 4w**
- hdim128：cfg0=m32n64 4w（原默认）、**cfg1=m32n128 8w**

### 2.3 未做的部分（诚实记录）

- **split-KV 前向**: 尝试加 `MHA_FWD_SPLIT_CFG` selector 后，htcore1000 的
  `flash_fwd_splitkv_kernel` 在所有 config 下都触发 `Xnack Error/ATU Fault`（与
  m64n64 旧默认同样 trap——是已知硬件/移植缺口，不是新改动引入）。已回退该 selector，
  split-KV 路径保持原状（`num_splits` 路径不可用，属已知限制）。

## 3. 实测（Mars GPU，fp16，hidden=2048；上游口径）

### 3.1 前向（24 形状点 × 各 config = 108 测点，全部 fp32 对拍 ≤1.3e-3）

| 形状（节选） | cfg0（m64n64） | cfg1（m128n64） | 最佳 |
|---|---|---|---|
| D64 c0 S512 | 53.3 | **92.2** | cfg1 |
| D64 c0 S2048 | 81.0 | **108.3** | cfg1 |
| D64 c0 S16384 | 91.6 | 110.0 | cfg2 (111.2) |
| D64 c1 S16384 | 81.3 | **110.8** | cfg1 |
| D128 c0 S512 | 77.1 | **108.4** | cfg1 |
| D128 c0 S4096 | 96.1 | **137.8** | cfg1 |
| D128 c0 S8192 | 96.8 | **140.3** | cfg1 |
| D128 c1 S16384 | 99.7 | **140.9** | cfg1 |

**cfg1 在 24 个形状点中 22 个最优**（另 2 个 d=64 大 S 为 cfg2 微弱优势，差 ≤1%）。
默认切到 cfg1：**d=128 non-causal 峰值 102.3 → 140.3（+38%）、causal 102.5 → 140.9；
d=64 93.9 → 110.8（+18%）**。已追平/略超厂商 FA3 二进制（136 TFLOPS），接近 HCFLASH 库（145 TFLOPS）。

### 3.2 反向（fwdbwd TFLOPS，cfg0 vs cfg1）

| 形状 | cfg0 | cfg1 | 提升 |
|---|---|---|---|
| D128 c0 S4096 | 85.1 | **115.4** | +36% |
| D128 c1 S4096 | 77.3 | **105.0** | +36% |
| D128 c0 S8192 | 95.1 | **116.7** | +23% |
| D128 c1 S8192 | 93.9 | **111.7** | +19% |
| D128 c0 S16384 | 92.9 | **126.0** | +36% |
| D128 c1 S16384 | 107.1 | **120.0** | +12% |
| D64 c0 S4096 | 75.6 | **84.9** | +12% |
| D64 c0 S8192 | 86.6 | **89.5** | +3% |
| D64 c1 S4096 | 72.1 | **77.2** | +7% |

正确性：cfg1 与 cfg0 的 dq/dk/dv 逐位对比 maxdiff ≤1.2e-4（fp16 精度级）；
`verify_grads.py` **12/12 PASS**（含 s=8192/d=128 修复形状）。

## 4. 复现与后续

- 扫描脚本：`mars/benchmarks/bench_fa2_cfg_grid.py` + `mars/benchmarks/bench_fa2_cfg_one.py`（前向）、
  `bench_fa2_bwd_cfg.py` / `check_bwd_cfg1.py`（反向）；`cmp_fa2_vs_native.py`（跨实现）。
- 复测：`MHA_FWD_CFG=0|1|2|3` / `MHA_BWD_CFG=0|1` 覆盖（默认按表选）。

### 4.1 per-shape tuning table（已实现）

`fwd_cfg_table()` 按 (head_dim, seqlen, causal) 选 config：
- **d=64 非 causal 且 seqlen ≥ 8192 → cfg2（m128n128 4w）**（实测比 cfg1 高 ≤1%）
- 其余全部 → **cfg1（m128n64 4w）**
- `MHA_FWD_CFG` 仍可环境变量覆盖。

`mars/benchmarks/data/fa2_tuning_table.json`（24 形状点的 best cfg / cfg1 值）。

### 4.2 与原生 SDPA / 厂商 FA3 的对比（2026-12-24 同机同次实测）

见 `mars/reports/FA2_VS_NATIVE_REPORT.md`：
- **FA2 vs 原生 SDPA**：24 形状点全部 FA2 ≥ SDPA（差值 +0.7 ~ +25.1，均值 +10.65，
  均值比 **1.14×**）。调优前两者持平（差值 -3.1~+1.0）——调优后全面反超。
- **FA2 vs 厂商 FA3 二进制**：均值比 **1.39×**；d=128 基本打平到略优（1.01–1.04×）、
  causal d=128 显著更优（1.20–1.56×）、d=64 全面大幅领先（1.09–2.46×，FA3 d=64 有回退）。
- 与厂商 HCFLASH 库（145 TFLOPS 峰值）相比仍有 ~6% 差距。

### 4.3 grid layout 调优（新增，2026-12-24）

`MHA_DEBUG_FWD_GTYPE` 控制 grid 维度映射（`block_type` 0..5 = 6 种维度顺序）。
对 24 形状点做 6 种布局扫描（重复测 2 轮取最小）。**block_type=4（grid `(b, h, m_block)`）
平均 111.2 TFLOPS，显著优于原默认 5（101.9）**，causal 形状收益最大
（d=128 causal s=1024：79.3 → 101.9；s=2048：103.3 → 120.3）。
- 已把 fwd 默认（headdim 64/128）从 5 改为 **4**（`flash_launch_parameter.cpp`，
  `MHA_DEBUG_FWD_GTYPE` 仍可覆盖）；
- 正确性：g4 下 24/24 形状点 fp32 对拍 PASS（fp16 ≤1e-3 / bf16 ≤9e-3）；
  反向 `verify_grads.py` 12/12 PASS。

### 4.4 与厂商 HCFLASH 对齐结论（2026-12-24 同进程受控对拍）

| 指标 | FA2-Mars（调优后） | HCFLASH |
|---|---|---|
| 峰值 TFLOPS | **140.9** | 143.8 |
| 均值比 d=128 | **1.001×（已对齐）** | 1.00 |
| 均值比 d=64 | **1.125×（领先）** | 1.00 |

d=128 的 24 点中 19 点 ≥0.99×（差距 ≤2%）；d=64 领先 12.5%（小 seqlen 优势大）。
数据 `mars/benchmarks/data/fa2_vs_hcflash_controlled.txt`、`FA2_VS_NATIVE_REPORT.md`。

### 4.5 仍未做

- split-KV 前向 selector（htcore1000 splitkv kernel 全 config 触发 Xnack/ATU trap，属已知缺口）。
- bwd 更多 config（d=128 仅 2 个已编译 config 实测；htcore1500 档未扫）。
- d=128 causal S1024 单点 HCFLASH 略优（79.1 vs 87.1）：可对 causal 中间档位做 shape 特化。
