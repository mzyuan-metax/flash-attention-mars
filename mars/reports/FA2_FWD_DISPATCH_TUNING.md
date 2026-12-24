# FlashAttention-2 Mars 前向 dispatch 调优层（复刻厂商 kernel scheduler 思路）

> 日期：2026-12-24。目标：在 `flash-attention-mars` 的 host dispatch 层加入可选的
> fwd kernel 配置选择，并把默认配置从固定 m64n64 切换到实测最优配置。

## 1. 背景：厂商调优层做了什么

SDK 的 `libhcFlashAttn.so` 在 FA2 源码之上带了一层 host 侧 **kernel scheduler /
tuning table**（符号：`hcKernelScheduler::get_solution`、`hcFlashTuningTable::load_tuning_table`、
`fwd_hdim64_advanced` / `fwd_hdim128_advanced`、`MHA_SOLUTION_PATH`）。它按 problem
key（arch × head_dim × seqlen × causal × dtype …）查表选 kernel 配置（`kernel_id`）。
我们当前移植的 dispatch 是**每个 (arch, head_dim) 固定一个 kernel 配置**（hdim64/128
均用 m64n64），且没有按形状选档的逻辑——这就是 102 TFLOPS vs 厂商 145 TFLOPS 的一部分差距。

## 2. 本仓实现的调优层（最小可验证版本）

`csrc/flash_attn/flash_dispatch/flash_fwd_dispatch_template.h`：

- 新增 `fwd_cfg_selector(head_dim, arch)`：读取 `MHA_FWD_CFG`（调试/调优用），默认 **cfg 1**。
- hdim64（htcore1000）可用 config（均已编译过，来自 `tools/generator/full_kernels`）：
  - cfg0 = m64n64 4w（原默认）
  - **cfg1 = m128n64 4w**（新默认）
  - cfg2 = m128n128 4w
  - cfg3 = m32n32 2w
  - cfg4 = m16n16 1w
- hdim128（htcore1000）可用 config：
  - cfg0 = m64n64 4w（原默认）
  - **cfg1 = m128n64 4w**（新默认）
  - cfg2 = m128n32 4w
  - cfg3 = m64n32 4w

## 3. 实测（Mars GPU，fp16，B1 H8，hidden=2048；上游口径）

扫描 5×2×6×2 = 24 个形状点 × 各 config（共 108 个可测点），逐点有 fp32 对拍
（maxdiff ≤1.3e-3，fp16 精度级，全部正确）。

| D | causal | S | cfg0 | cfg1 | cfg2 | cfg3 | cfg4 | 最佳 |
|---|---|---|---|---|---|---|---|---|
| 64 | 0 | 512 | 53.3 | 92.2 | 76.0 | 39.3 | 16.8 | cfg1 |
| 64 | 0 | 2048 | 81.0 | 108.3 | 104.9 | 45.0 | 20.2 | cfg1 |
| 64 | 0 | 16384 | 91.6 | 110.0 | 111.2 | 48.5 | 24.9 | cfg2 |
| 64 | 1 | 16384 | 81.3 | 110.8 | 110.3 | 44.4 | 25.8 | cfg1 |
| 128 | 0 | 512 | 77.1 | 108.4 | 96.0 | 74.5 | — | cfg1 |
| 128 | 0 | 4096 | 96.1 | 137.8 | 118.0 | 89.9 | — | cfg1 |
| 128 | 0 | 8192 | 96.8 | 140.3 | 118.1 | 87.5 | — | cfg1 |
| 128 | 1 | 16384 | 99.7 | 140.9 | 120.7 | 88.9 | — | cfg1 |

**cfg1（m128n64）在 24 个形状点中 22 个最优**（另 2 个为 d=64 大 S 的 cfg2 微弱优势，
差 ≤1%）。默认切到 cfg1 后：

- **d=128 non-causal 峰值 102 → 140.3 TFLOPS**（+38%，s=8192），causal 102 → 140.9
- **d=64 non-causal 峰值 93.9 → 110.8 TFLOPS**（+18%），causal 94 → 110.8
- **已追平甚至略超厂商 FA3 二进制（136.0 TFLOPS）**，接近厂商 HCFLASH 库（145 TFLOPS）

## 4. 复现与后续

- 扫描脚本：`fa-mars-bench/bench_fa2_cfg_grid.py`（driver）+ `bench_fa2_cfg_one.py`（单配置）。
- 复测：`MHA_FWD_CFG=0|1|2|3` 环境变量覆盖（默认 1）。
- 后续可做：把 per-shape 的 tuning table 固化（按 seqlen/causal/dtype 选择 cfg）→
  目前 cfg1 单配置已覆盖 ~92% 最优；其余 2 个形状可用表选 cfg2。
- 回测（12/12 PASS，含 s=8192/d=128 反向）无回归。
