# FA2-Mars（dispatch 调优后）vs 原生 SDPA vs 厂商 FA3 / HCFLASH

> 日期：2026-12-24。Mars GPU，fp16，上游口径（head_dim 64/128、hidden=2048、
> seqlen 512–16384、batch=16384/seqlen、causal 开/关、共 24 形状点）。

## 1. 对齐结论（同机同次，受控同进程对拍）

| 指标 | FA2-Mars（调优后） | 原生 SDPA | 厂商 FA3 二进制 | 厂商 HCFLASH 库 |
|---|---|---|---|---|
| 峰值 TFLOPS | **140.9** | 134.7 | 131.4 | **143.8** |
| 均值比（FA2/对方） | 1.00 | **1.14×** | **1.39×** | **1.06×**（d=128：**1.00×**） |

**对齐状态**：
- **vs 原生 SDPA**：24/24 形状点 FA2 ≥ SDPA（+0.7 ~ +25.1 TFLOPS，均值 +10.65，**1.14×**）。
  调优前两者持平（-3.1~+1.0）→ 调优后全面反超。
- **vs 厂商 HCFLASH 库**：**d=128 已对齐**（均值比 1.001×，24 点中 19 点 ≥0.99×，
  最高 140.9 vs 143.8）；**d=64 领先 12.5%**（小 seqlen 优势大：S512 75.6 vs 53.5）。
  全网格均值 1.063×（FA2 更快）。
- **vs 厂商 FA3 二进制**：均值 1.39×（d=128 基本打平到略优；causal d=128 与 d=64 大幅领先）。

## 2. FA2 vs HCFLASH 同进程受控对拍（24 点，交替计时）

| shape | FA2 | HCFLASH | ratio |
|---|---|---|---|
| D64 c0 S512 | 75.6 | 53.5 | 1.41× |
| D64 c0 S2048 | 100.2 | 93.2 | 1.07× |
| D64 c0 S4096 | 106.0 | 102.4 | 1.03× |
| D64 c0 S16384 | 111.2 | 109.9 | 1.01× |
| D64 c1 S16384 | 108.8 | 109.3 | 1.00× |
| D128 c0 S512 | 84.7 | 81.2 | 1.04× |
| D128 c0 S1024 | 107.2 | 104.9 | 1.02× |
| D128 c0 S4096 | 131.1 | 131.0 | 1.00× |
| D128 c0 S8192 | 137.0 | 137.3 | 1.00× |
| D128 c1 S8192 | 130.9 | 132.8 | 0.99× |
| D128 c1 S16384 | 140.9 | 143.8 | 0.98× |

（完整 24 行见 `mars/benchmarks/data/fa2_vs_hcflash_controlled.txt`。单点 ±2% 抖动；d=128 c128）
平均：d=128 **1.001×**（已对齐）；d=64 **1.125×**（领先）。

## 3. 复现

- 受控对拍脚本：`mars/benchmarks/hcflash_vs_fa2_controlled.py`（同进程交替 FA2 / HCFLASH）。
- FA2/SDPA/FA3 脚本：`mars/benchmarks/cmp_fa2_vs_native.py --impl fa2|sdpa|fa3`。
- 原始数据：`mars/benchmarks/data/cmp_fa2_native.jsonl`、`mars/benchmarks/data/cmp_fa3.jsonl`、
  `mars/benchmarks/data/fa2_vs_hcflash_controlled.txt`、`mars/benchmarks/data/gtype_sweep.jsonl`。
