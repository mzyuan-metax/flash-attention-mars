# flash-attention-mars

[English](README.md)

## 1. 概述

1. **上游项目**：FlashAttention-2 是高效精确注意力算法，通过 IO 感知分块与任务划分提升训练与推理效率。
2. **本仓库**：其 Mars HTHPCC（hpcc）源码移植版——保持 FlashAttention-2 算法与公共接口，完成到 hpcc 工具链（`htcc` + `cu-bridge`）的适配。
3. **调优**：已在真实 Mars GPU 上验证的 host 侧 dispatch 与 grid 布局调优（详见第 2、3 节）。
4. **伴随子包**：四个融合算子子包（fused dense、交叉熵、dropout+layernorm、rotary embedding）可独立构建 wheel。

> 上游源：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)（BSD-3-Clause）。
> 源树自带 README 原样保留在 [README_MX.md](README_MX.md)。

### 版本

| 分支 / tag | 版本 | 状态 | 特性要点 |
|---|---|---|---|
| `main`（tag `v2.8.3-optimized`） | 2.8.3 | 支持（当前主线） | 完整源码移植、预生成 kernel、host dispatch + grid 调优、启动守卫、4 个子包 |
| `2.6.3` | 2.6.3 | 支持（版本分支） | 已优化的 2.6.3 源码移植 + host dispatch/grid 调优 |
| `2.8.3` | 2.8.3 | 支持（版本分支） | 2.8.3 源码移植基线；调优迭代在 `main` 延续 |
| `2.25.2` | 2.6.3 | 存档 | 存档源线分支（内部版本 2.6.3），不回填新调优 |

> 发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游版本，README 全文不含 SDK 版本号。

## 2. 特性

**支持**（已在 Mars GPU 真卡验证）：
- 精确注意力前向（causal / non-causal）与反向（`dq/dk/dv`），fp16 与 bf16，`head_dim ≤ 256`（64 和 128 专项调优）。
- Varlen（`cu_seqlens`）、KV-cache decode 入口、MQA/GQA、sliding window、ALiBi、softcap、deterministic 反向、dropout。
- 预生成 GPU kernel 矩阵（442 个 fwd/bwd kernel 实例化，静态库，无运行时 JIT）与 C API（`capi/`）。
- 默认启用 host dispatch 调优（前向 tile config + per-shape 表 + grid 布局；反向 tile config），提供环境变量覆盖（`MHA_FWD_CFG`、`MHA_BWD_CFG`、`MHA_DEBUG_FWD_GTYPE`）用于调优与回退。
- 四个独立 wheel 子包：`fused_dense_lib`、`xentropy_cuda_lib`、`dropout_layer_norm`、`rotary_emb`。

**不支持 / 已知限制**（完整清单与原因：[ops-coverage.md](mars/reports/ops-coverage.md)、[api-coverage.md](mars/reports/api-coverage.md)、[KNOWN-ISSUES.md](mars/docs/KNOWN-ISSUES.md)）：
- 不支持 fp8 注意力（FA2 无 fp8 kernel，运行时门控拒绝，报错文案与参照实现一致）。
- 不支持 `head_dim > 256`（上游未实现）。
- hcblasLt `DGELU_BGRAD` / `DRELU_BGRAD` epilogue 不使用（平台数值有误，改用 ATen 回退，数值对齐但失去单 kernel 融合）。
- `dropout_layer_norm` 仅预编译固定集合的 hidden 宽度。
- FA2 `num_splits` 路径的 split-KV 前向不可用（splitkv kernel 在所有 config 下触发平台 `ATU Fault`）；常规 KV-cache decode（内部 `num_splits=1`）正常可用。

## 3. 功能

核心能力：
- 训练级精确注意力（`flash_attn_func` 系列）以及 `varlen`、`with_kvcache` 入口。
- 四个融合算子子包（`csrc/` 下各自独立 `setup.py` 构建）。
- 预编译 kernel 静态库与 C API。

**测试覆盖**（只列本项目涉及的类别；逐项数据见 [AGENTS.md](AGENTS.md) 与 [ops/REPORT.md](mars/ops/REPORT.md)）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 10/14（71%） | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 8/8（100%） | [api-coverage.md](mars/reports/api-coverage.md) |

梯度回归门禁（`verify_grads.py`）：12/12 PASS；子包冒烟（`test_fa_subs.py`）：50/50 PASS。

**性能** —— FlashAttention-2 家族对比（Mars GPU，fp16，上游口径：head_dim 64/128、hidden=2048、seqlen 512–16384、causal 开/关共 24 形状点；预热 3 次 + 10 次取中位）。本段仅对比 FA2 家族实现与 torch 原生 SDPA：

| 实现 | 峰值 TFLOPS | 24 点均值 TFLOPS | 说明 |
|---|---|---|---|
| **FA2 2.8.3 调优（`main`）** | **141.1** | **110.9** | 同轮交错 A/B 均值最优 |
| FA2 原生（厂商 wheel） | 145.9 | 108.7 | 长序列单点峰值最高；2.8.3 均值快 1.049× |
| FA2 2.6.3 调优（`2.6.3` 分支） | 135.9 | 102.2 | 2.8.3 均值快 1.092× |
| Torch 原生（SDPA） | 134.8 | 90.9 | — |
| FA2 2.8.3 未调优（历史值） | 98.6 | 77.5 | host 调优前 |

要点：
1. **调优后的 2.8.3 线（`main`）目前综合均值最优**（110.9 TFLOPS，峰值 141.1），同轮交错 A/B 比厂商 wheel 高 4.9%、比 2.6.3 调优线高 9.2%。决定性能的是 host 调优而非上游版本号：未调优 2.8.3 曾是最慢（均值 77.5），补齐 host dispatch/grid 调优与默认关闭 `custom_op` 守卫后反超，首次调用 2.10 ms、12/12 PASS。
2. 完整 24 点表、逐形状数据、图表与复现脚本：[FA2_FAMILY_COMPARISON.md](mars/reports/FA2_FAMILY_COMPARISON.md)、[FA2_283_TUNING.md](mars/reports/FA2_283_TUNING.md) 与 [mars/PERF.md](mars/PERF.md)。

![FA2 前向 + 反向速度（官方同款布局）](mars/reports/charts/fa2_mars_fwd_bwd_benchmark.svg)

![FA2 2.8.3 vs 2.6.3 vs 原生](mars/reports/charts/fa2_283_vs_263_vs_native.svg)

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机环境安装并验证 flash-attention-mars，按序执行、每步报告结果、失败即止：
1. 检测运行环境：确认 Mars GPU 空闲（ht-smi）且 /opt/hpcc SDK 在位（htcc / cu-bridge / hcblas）；
2. 下载源码：git clone https://github.com/mzyuan-metax/flash-attention-mars.git；
3. 编译：先建 cu-bridge 包装目录（nvcc/gnu → cucc），再 make kernel MHA_NUM_JOBS=<并行度> && python setup.py bdist_wheel（全量 442 kernel，建议内存 ≥32GB）；
4. 安装：python -m pip install --no-index dist/flash_attn-*.whl；
5. 运行 Demo 并验证：python mars/samples/dense-fwd-bwd/run.py，随后 python mars/tests/verify_grads.py（应 12/12 PASS）。
```

## 5. 编译

```bash
bash mars/scripts/install_deps.sh        # 安装 Python 依赖（离线感知）
make kernel MHA_NUM_JOBS=8               # 全量 442 kernel（内存 ≥32GB；不足时用 MHA_NUM_JOBS=1）
python setup.py bdist_wheel              # dist/flash_attn-*.whl
python -m pip install --no-index dist/flash_attn-*.whl
```

> 需先建 cu-bridge 编译器包装目录并设置完整环境变量——见 [mars/QUICK_START.md](mars/QUICK_START.md) §1；依赖见第 8 节。

## 6. 验证

```bash
python mars/tests/verify_grads.py        # 前/反向梯度门禁 12/12
python mars/tests/test_fa_subs.py        # 四子包冒烟 50/50（需先装子包 wheel）
python mars/tests/verify_gtype4.py       # grid 布局精度对拍
python mars/tests/check_bwd_cfg1.py      # 反向默认 config 梯度抽查
```

> 详细验证条件与用法见 [mars/QUICK_START.md](mars/QUICK_START.md) §2；逐项清单见 [mars/docs/](mars/docs/)。

## 7. 运行（Demo）

```bash
python mars/samples/dense-fwd-bwd/run.py   # dense 前向 + 反向，与 fp32 参考对拍
```

> Demo 案例见 [mars/samples/](mars/samples/)；详细运行说明见 [mars/QUICK_START.md](mars/QUICK_START.md) §3。

## 8. Requirements

**硬件**：Mars GPU（至少 1 张空闲卡；全量 kernel 预编译建议系统内存 ≥32GB）。

**软件门槛**：HTHPCC SDK ≥ 3.10.2.6（最低版本约束；确切构建版本见 [AGENTS.md](AGENTS.md)）；Mars 版 PyTorch（`torch.cuda` 映射 hc_runtime，PyPI torch 不可直接替代）；gcc/g++、cmake、ninja、make。

**关键依赖**（完整精确版本见依赖文件，安装见 `mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch（Mars 构建） | 2.13 | `torch.cuda` → hc_runtime；建议隔离 venv |
| einops | — | 张量重排 |
| packaging / PyYAML | — | 构建期 |
| ninja | — | 并行构建后端（缺失时回退串行） |

依赖文件：[mars/DEPS.md](mars/DEPS.md)（C++/Python 混合项目）。

## 9. Release 情况

各版本线以对应 tag 发布，见 [Releases](../../releases) 页。最新 Release：`v2.8.3-optimized`。

1. `v2.6.3` — 首发 Release；以附件提供预编译 wheel（主包 + 4 子包 wheel）。
2. `v2.6.3-optimized` — 调优 2.6.3 线；源码形态发布（0 附件；tag 承载该线）。
3. `v2.8.3-optimized` — 当前默认基线（调优 2.8.3 线，`main`）；源码形态发布（0 附件）。最新 Release。

许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause）；如对您的研究有帮助，请引用 FlashAttention-2 原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
