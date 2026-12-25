# flash-attention-mars

[English](README.md)

## 1. 概述

FlashAttention-2 是高效精确注意力算法，通过 IO 感知分块与任务划分提升训练与推理效率。本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持 FlashAttention-2 算法与公共接口，完成到 hpcc 工具链（`htcc` + `cu-bridge`）的适配，并加入已在真实 Mars GPU 上验证的 host 侧 dispatch 与 grid 布局调优。附带四个可独立构建 wheel 的融合算子子包（fused dense、交叉熵、dropout+layernorm、rotary embedding）。

> 上游源：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)（BSD-3-Clause）。
> 源树自带 README 原样保留在 [README_MX.md](README_MX.md)。

### 版本

| 分支 / tag | 版本 | 状态 | 特性要点 |
|---|---|---|---|
| `main`（tag `v2.8.3`） | 2.8.3 | 支持（当前主线） | 完整源码移植、预生成 kernel、host dispatch + grid 调优、启动守卫、4 个子包 |
| `2.6.3` | 2.6.3 | 支持（版本分支） | 已优化的 2.6.3 源码移植 + host dispatch/grid 调优 |
| `2.25.2` | 2.6.3 | 存档 | 存档源线分支（内部版本 2.6.3），不回填新调优 |

> 发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游版本，README 不含 SDK 版本号。上游 2.8.3 移植构建已做评估（见下方对比），不作为默认分支基线。

## 2. 特性

**支持**（已在 Mars GPU 真卡验证）：
- 精确注意力前向（causal / non-causal）与反向（`dq/dk/dv`），fp16 与 bf16，`head_dim ≤ 256`（64 和 128 专项调优）。
- Varlen（`cu_seqlens`）、KV-cache decode 入口、MQA/GQA、sliding window、ALiBi、softcap、deterministic 反向、dropout。
- 预生成 GPU kernel 矩阵（442 个 fwd/bwd kernel 实例化，静态库，无运行时 JIT）与 C API（`capi/`）。
- 默认启用 host dispatch 调优（前向 tile config + per-shape 表 + grid 布局；反向 tile config），提供环境变量覆盖（`MHA_FWD_CFG`、`MHA_BWD_CFG`、`MHA_DEBUG_FWD_GTYPE`）用于调优与回退。
- 四个独立 wheel 子包：`fused_dense_lib`、`xentropy_cuda_lib`、`dropout_layer_norm`、`rotary_emb`。

**不支持 / 已知限制**（完整清单与原因：[ops-coverage.md](mars/reports/ops-coverage.md)、[api-coverage.md](mars/reports/api-coverage.md)、[KNOWN-ISSUES.md](mars/docs/KNOWN-ISSUES.md)）：
- 不支持 fp8 注意力（FA2 无 fp8 kernel，运行时门控拒绝）。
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

**性能 — FlashAttention-2 家族对比**（Mars GPU，fp16，上游口径：head_dim 64/128、hidden=2048、seqlen 512–16384、batch=16384/seqlen、causal 开/关共 24 形状点；预热 3 次 + 10 次取中位）：

本段对比对象（仅含 **FA2 家族与 torch 原生 SDPA**）：
- **FA2-Mars（本仓调优后）**：本仓 `main` 构建（2.6.3 基线 + host dispatch 与 grid 调优）。
- **FA2 2.8.3（移植构建）**：上游 2.8.3 源码在同一平台移植编译的构建。
- **FA2 原生**：厂商预编译 `flash_attn` wheel（静态内嵌厂商 kernel 调度器/调优表）。
- **Torch 原生**：Mars torch 的 `torch.nn.functional.scaled_dot_product_attention`。

| 实现 | 峰值 TFLOPS | 24 点均值 TFLOPS | 说明 |
|---|---|---|---|
| **FA2 2.8.3（`2.8.3` 分支，调优后）** | **141.1** | **110.9** | 同轮交错 A/B 均值最优 |
| FA2 原生（厂商 wheel） | 145.9 | 108.7 | 长序列单点峰值最高；2.8.3 均值快 **1.049×** |
| FA2-Mars 2.6.3（`2.6.3` 分支，调优后） | 135.9 | 102.2 | 2.8.3 均值快 **1.092×** |
| Torch 原生（SDPA） | 134.8 | 90.9 | — |
| FA2 2.8.3（未调优移植，历史值） | 98.6 | 77.5 | host 调优前 |

典型形状点（前向 TFLOPS）：

| head_dim | causal | S | FA2-Mars（调优后） | FA2 2.8.3 | FA2 原生 | Torch 原生 |
|---|---|---|---|---|---|---|
| 64 | 0 | 2048 | **99.6** | 80.2 | 91.9 | 91.3 |
| 64 | 0 | 16384 | **110.6** | 90.9 | **110.6** | 109.8 |
| 128 | 0 | 1024 | **105.0** | 75.4 | 97.5 | 85.6 |
| 128 | 0 | 8192 | **136.3** | 95.1 | 130.6 | 126.8 |
| 128 | 1 | 2048 | **101.0** | 75.4 | 100.8 | 79.1 |
| 128 | 1 | 16384 | **135.0** | 96.2 | 134.4 | 128.4 |

要点：
1. **调优后的 `2.8.3` 分支目前综合均值最优**（**110.9 TFLOPS**，峰值 141.1），同轮交错 A/B 比厂商原生均值高 **4.9%**、比本 `main` 2.6.3 线高 **9.2%**（轮 2 分别为 +5.8% / +14.6%）；厂商原生在长序列单点峰值略高（145.9），得益于内嵌的 `hcKernelScheduler`。
2. **决定性能的是 host 调优而非上游版本号**：未调优 2.8.3 曾是最慢（均值 77.5）；补齐 host dispatch/grid 调优与默认关闭 `custom_op` 守卫后反超，首次调用 **2.10 ms**、`verify_grads.py` **12/12 PASS**（[FA2_283_TUNING.md](mars/reports/FA2_283_TUNING.md)）。`main` 现跟踪调优后的 2.8.3 主线作为默认基线，`2.6.3` 分支保留已优化的 2.6.3 版本线。

完整 24 点表、数据与复现脚本：[FA2_FAMILY_COMPARISON.md](mars/reports/FA2_FAMILY_COMPARISON.md) 与 [mars/PERF.md](mars/PERF.md)。

**前向 + 反向 —— 与上游官方图同布局**（`fwd+bwd = 3.5 × forward`，与 A100/H100 官方基准图同口径）：

![FA2-Mars 前向 + 反向速度（官方同款布局）](mars/reports/charts/fa2_mars_fwd_bwd_benchmark.svg)

![FA2-Mars vs A100 / H100 前向 + 反向速度](mars/reports/charts/fa2_mars_vs_a100_h100.svg)

![FA2 2.8.3 vs 2.6.3 vs 原生](mars/reports/charts/fa2_283_vs_263_vs_native.svg)

FA2-Mars 峰值 **121.5 TFLOPs/s**（d=128 non-causal S16384，fwd+bwd），A100 80GB SXM4 为 **203**、H100 80GB SXM5 为 **338**（上游官方 FlashAttention-2 柱）；按 FP16 MMA 理论峰值归一化为 **~51% / 65% / 34%**。完整报表与原始数据见 [FA2_METRICS_AND_STARTUP.md](mars/reports/FA2_METRICS_AND_STARTUP.md)。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束：[mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机上安装并验证 flash-attention-mars。按序执行、每步报告结果、失败即止：
1. 检测环境：Mars GPU 空闲（ht-smi），HTHPCC SDK 在 /opt/hpcc（有 htcc 与 tools/cu-bridge），Python 为 Mars 构建的 torch，内存 ≥32GB。
2. 下载源码：git clone https://github.com/mzyuan-metax/flash-attention-mars.git && cd flash-attention-mars
3. 按 mars/QUICK_START.md 配置编译器包装目录（nvcc/gnu → cucc），设置 HPCC_PATH、CUCC_PATH、CUDA_HOME/CUDA_PATH、HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3。
4. 编译安装：make kernel MHA_NUM_JOBS=<按内存设定的并行度> && python setup.py bdist_wheel，然后 pip 安装 dist/ 下的 wheel（必要时先运行 bash mars/scripts/install_deps.sh）。
5. 验证与 Demo：python mars/tests/verify_grads.py（预期 12/12 PASS）以及 python mars/samples/dense-fwd-bwd/run.py（预期 PASS）。如需测试四个子包，先按 README 第 6 节构建并安装 dist-subs 中的子包 wheel 再运行 test_fa_subs.py（预期 50/50 PASS）。
```

## 5. 编译

```bash
bash mars/scripts/install_deps.sh            # Python 依赖（离线感知，可选传入 wheelhouse 目录）
export HPCC_PATH=/opt/hpcc CUCC_PATH=/opt/hpcc/tools/cu-bridge HPCC_CLANG_PATH=/opt/hpcc/htgpu_llvm/bin
export CUCC_CMAKE_ENTRY=2 CUDA_HOME=$HOME/fa-cudir CUDA_PATH=$HOME/fa-cudir HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export PATH=$CUDA_HOME/bin:$HPCC_CLANG_PATH:$HPCC_PATH/bin:$CUCC_PATH/tools:$CUCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
make kernel MHA_NUM_JOBS=<并行度>             # 预编译 GPU kernel（内存密集型，并行度按物理内存调整）
python setup.py bdist_wheel                  # 产出 dist/flash_attn-*.whl
python -m pip install --no-index dist/flash_attn-*.whl
```

> 详细步骤、编译器包装目录、仅重编 host 的增量构建与子包构建见 [mars/QUICK_START.md](mars/QUICK_START.md)；依赖见 [mars/DEPS.md](mars/DEPS.md)。

## 6. 验证

```bash
python mars/tests/verify_grads.py         # 主注意力前反向 vs fp32 参考（12 项）
python mars/tests/verify_gtype4.py        # 默认 grid 布局精度检查
python mars/samples/dense-fwd-bwd/run.py  # 带 fp32 参考对拍的 Demo

# 四子包冒烟（50 项）——需先构建并安装子包 wheel：
export MAX_JOBS=16 PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc CORE_MODULE_HPCC_VERSION=3.10.2.6
for sub in fused_dense_lib xentropy layer_norm rotary; do
  (cd csrc/$sub && python setup.py bdist_wheel -d ../../../dist-subs)
done
python -m pip install --no-index dist-subs/*.whl
python mars/tests/test_fa_subs.py
```

> FA2 2.8.3 启动优化（`FLASH_ATTN_ENABLE_CUSTOM_OPS` 默认关闭，避免懒加载 `torch._dynamo`，首次调用 570.6 → 1.57 ms，363×）：[FA2_METRICS_AND_STARTUP.md](mars/reports/FA2_METRICS_AND_STARTUP.md) §3。

> 测试条件与逐项数据：[AGENTS.md](AGENTS.md)、[mars/QUICK_START.md](mars/QUICK_START.md) 与 [mars/reports/](mars/reports/)。

## 7. 运行（Demo）

```bash
python mars/samples/dense-fwd-bwd/run.py
# 或内联快速检查：
python - <<'EOF'
import torch
from flash_attn import flash_attn_func
q = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda", requires_grad=True)
k = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda", requires_grad=True)
v = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda", requires_grad=True)
out = flash_attn_func(q, k, v, causal=True)
out.sum().backward()
print(out.shape, q.grad.shape)   # torch.Size([1, 128, 8, 64]) torch.Size([1, 128, 8, 64])
EOF
```

> Demo 案例：[mars/samples/README.md](mars/samples/README.md)；FA2 家族基准脚本：`python mars/benchmarks/bench_fa2_family.py --impl fa2_mars --out out.jsonl`（见 [mars/QUICK_START.md](mars/QUICK_START.md)）。

## 8. Requirements

**硬件**：Mars GPU；全量预生成 kernel 编译建议系统内存 ≥ 32GB。

**软件门槛**：`HTHPCC SDK ≥ 3.10.2.6`（最低版本约束；确切构建版本见 [AGENTS.md](AGENTS.md)）；Linux；Python ≥ 3.7。

**关键依赖**（精确版本见 [mars/DEPS.md](mars/DEPS.md)；安装脚本 `mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch | 2.13（Mars HTHPCC 构建） | 张量与运行时（`torch.cuda` 映射 `hc_runtime`） |
| einops / packaging / ninja / PyYAML | — | 运行与 kernel 生成/构建辅助 |
| cmake / ninja / make / gcc | — | 构建工具链 |
| hcblas / hctlass / hcruntime（SDK 组件） | 随 HTHPCC SDK | kernel 链接库（out-of-band，不经 pip） |

## 9. Release 情况

各版本以 `v<上游版本>` tag 发布，附带预编译 wheel（主包 + 4 个子包 wheel）：见 [Releases](../../releases) 页。
许可与引用：[LICENSE](LICENSE)（BSD-3-Clause）。若对您的研究有帮助，请引用原始工作：

```bibtex
@inproceedings{dao2022flashattention,
  title   {FlashAttention: Fast and Memory-Efficient Exact Attention with {IO}-Awareness},
  author  {Dao, Tri and Fu, Daniel Y. and Ermon, Stefano and Rudra, Atri and R\'{e}, Christopher},
  booktitle = NeurIPS,
  year    {2022}
}
@inproceedings{dao2023flashattention2,
  title   {FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning},
  author  {Dao, Tri},
  booktitle = ICLR,
  year    {2024}
}
```

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
