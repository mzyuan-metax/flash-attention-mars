# FA2 2.8.3 移植线调优记录

> 日期：2026-12-25。Mars GPU 真卡，fp16，上游 24 形状点口径（head_dim 64/128、hidden=2048、seqlen 512–16384、batch=16384/seqlen、causal 开/关）。

## 1. 调优内容（纯 host 层，无需重编 442 个 GPU kernel）

从本仓 2.6.3 调优主线移植 3 个 host 文件到 `port-2.8.3` 源码树：

| 文件 | 调优项 |
|---|---|
| `csrc/flash_attn/flash_dispatch/flash_fwd_dispatch_template.h` | `fwd_cfg_selector` / per-shape 表（`MHA_FWD_CFG` 可覆盖），默认 cfg1=m128n64 4w，d=64 非 causal S≥8192 选 cfg2 |
| `csrc/flash_attn/flash_dispatch/flash_bwd_dispatch_template.h` | `MHA_BWD_CFG` 反向 config selector（d128 m32n128 8w / d64 m16n128） |
| `csrc/flash_attn/flash_run/flash_launch_parameter.cpp` | grid layout 默认 `block_type=4`（`MHA_DEBUG_FWD_GTYPE` 可覆盖）+ 反向 s=8192/d=128/non-causal 梯度修复 |

另在 `flash_attn/flash_attn_interface.py` 加 `_USE_CUSTOM_OPS` / `FLASH_ATTN_ENABLE_CUSTOM_OPS` 默认关闭守卫
（避免首次调用懒加载 `torch._dynamo` 造成 570.6 ms 启动延迟）。

重建：`taskset -c 0-7 nice -n 15 make kernel MHA_NUM_JOBS=6 && python setup.py bdist_wheel`；
增量只重编 host 静态库，wheel 产出 `flash_attn-2.8.3+torch2.13-cp312-cp312-linux_x86_64.whl`。

## 2. 真卡结果

| 实现 | 首次调用 | 峰值 TFLOPS | 24 点均值（轮 1） | 24 点均值（轮 2） |
|---|---|---|---|---|
| 2.8.3 调优前 | 570.6 ms（启动优化前）/ 1.57 ms（仅启动优化） | 98.6 | 77.5 | — |
| **2.8.3 调优后** | **2.10 ms** | **140.5** | **95.8** | **112.7** |
| 2.6.3 调优主线（同轮） | 2.21 ms | 141.1 | 98.0 | 111.5 |

- 相对 2.8.3 原构建：峰值 +42%、均值 **+22.1%（轮 1）**；启动延迟 **570.6 → 2.10 ms（272×）**。
- 相对 2.6.3 调优主线：轮 1 比值 0.976×、轮 2 **1.010×**（机器负载波动内等价，二者共享同一套 htcore kernel 与 host 调优策略）。
- 正确性：`verify_grads.py` **12/12 PASS**（含 s=8192/d=128/non-causal 修复验证）。
- 原始数据：`mars/benchmarks/data/g_fa2_283_tuned.jsonl`、`g_fa2_mars_same.jsonl`、`g283_t2.jsonl`、`g263_t2.jsonl`。

## 3. 结论

上游 2.8.3 相对 2.6.3 并无 device kernel 层面的性能收益；此前 2.8.3 落后完全来自
「缺少 host dispatch 调优 + `torch.library.custom_op` 包装开销」。补齐 host 调优与启动守卫后，
2.8.3 与 2.6.3 调优主线性能等价（峰值 ~140 TFLOPS）。本仓仍维持 2.6.3 作为默认基线（API 面与发布资源更简洁），
2.8.3 调优线作为对照实证保留。

> **2026-12-27 更新**：以上「维持 2.6.3 作为默认基线」为 12-25 评估时点结论。其后老板拍板：
> 默认基线切换为本线（2.8.3 调优线）并升为 `main`（8229f04）；2.6.3 调优线保留在 `2.6.3` 版本分支（a12866f）。
> tag `v2.8.3-optimized` 已由误挂的 554268a（2.6.3 树提交）修正锚定至本线头部（含文档清理提交）。本报告其余数据与结论不受影响。

## 4. 同轮交错 A/B（2026-12-25 复核：fa2-2.8.3 / fa2-2.6.3 / fa2 原生）

为消除顺序执行时的机器负载漂移，按 `283 → 263 → native → native → 263 → 283` 交错测两轮（fp16，24 形状点）：

| 实现 | 轮 1 峰值 / 均值 | 轮 2 峰值 / 均值 |
|---|---|---|
| **fa2-2.8.3（调优）** | **141.1 / 110.9** | **137.2 / 103.8** |
| fa2 原生（厂商 wheel） | 145.9 / 108.7 | 140.7 / 101.2 |
| fa2-2.6.3（调优） | 135.9 / 102.2 | 136.1 / 93.7 |

均值比（两轮）：2.8.3 / 原生 **1.049× / 1.058×**；2.8.3 / 2.6.3 **1.092× / 1.146×**。
**结论：调优后的 fa2-2.8.3 目前综合均值最优**；原生在长序列单点峰值略高（145.9）。
图表：`charts/fa2_283_vs_263_vs_native.{svg,png}`；原始数据 `mars/benchmarks/data/ab_r{1,2}_*.jsonl`。
