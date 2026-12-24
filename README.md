# flash-attention-mars

## 1. 概述

FlashAttention-2 是高效精确注意力实现：IO-aware、训练可用，以分块与 work partitioning
提升注意力计算效率。本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持
FlashAttention-2 算法与接口，完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）
的适配，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)（BSD-3-Clause）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.6.3 | 当前版本线：完整移植 + 442 kernel 全量编译 + 真卡功能验证 + 四子包 |
| `2.25.2` | 2.25.2 | 源线存档 |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游版本，
> README 全文不出现 SDK 版本号。

## 2. 特性

**支持**：
- 前向（causal/non-causal）与反向梯度：fp16/bf16 与参考注意力 `softmax(QKᵀ/√d)V`
  在精度内一致（真卡实测）
- 全量预生成 GPU kernel（fwd/bwd 共 442 个，head dim 最高 256）
- C API（`capi/`）
- 四个子包可独立构建 wheel（真卡冒烟 50/50 通过）：
  - `fused_dense_lib`：融合线性+激活（relu/gelu ±bias 的 fwd/wgrad/dgrad+bgrad）
  - `xentropy_cuda_lib`：融合交叉熵（loss/max_log_sum_exp/前反向）
  - `dropout_layer_norm`：Dropout + LayerNorm 融合
  - `rotary_emb`：旋转位置编码 apply_rotary（前向/反向）

**不支持 / 已知限制**（逐项清单与原因见 [mars/reports/ops-coverage.md](mars/reports/ops-coverage.md)）：
- fp8 注意力不支持：FA2 无 fp8 kernel，传入 fp8 被运行时门控拒绝（报错文案与参照实现一致）
- hcblasLt 的 `DGELU_BGRAD`/`DRELU_BGRAD` epilogue 不可用，已用 ATen 路径绕过
  （数值对齐 autograd，但该入口失去单 kernel 融合收益）
- `dropout_layer_norm` 仅预编译固定 hidden size 集合（256…8192 的若干档），
  其它宽度需新增 kernel 文件
- 四个子包不发独立仓库，属本仓库子包

## 3. 功能

核心能力：
- 训练级精确注意力算子（fwd+bwd，varlen / kvcache / MQA / GQA / sliding window /
  softcap / alibi / deterministic）
- 融合算子子包（fused dense / xentropy / dropout+layernorm / rotary）独立 wheel
- 预生成 kernel 静态库（免运行时 JIT），C API 面

**测试覆盖**（项目有什么测什么；逐项数据见 [AGENTS.md](AGENTS.md) §6/§8.3）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 10/14 | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 8/8 | [api-coverage.md](mars/reports/api-coverage.md) |

> 命令行参数 / 服务 API / Web 界面：不适用（算子库，无对应形态）。
> 不支持项与原因（硬件门控/编译器缺口/上游未实现/有意裁剪）见各清单文件。

**性能概要**（Mars GPU 真机，与原生 SDPA 及 flash_attn_3 对照）：

**总图（跨实现峰值对比）**——所有实现的峰值 TFLOPS 一张图看清：

![attn_peak_comparison](mars/reports/charts/attn_peak_comparison.svg)

1. **本包（FA2）前向 dispatch 调优后 d=128 峰值 140.9 TFLOPS**（fp16，causal）/ 137.1（non-causal），d=64 峰值 **111.2**
2. **调优前（m64n64 默认）为 102.3 / 93.9**——host dispatch 按 config + grid 布局选优，**+38%（d=128）/ +18%（d=64）**
3. **已对齐厂商 HCFLASH 库**：d=128 均值比 **1.001×**（19/24 点 ≥0.99×），d=64 **领先 12.5%**；峰值 140.9 vs 143.8
4. **反超原生 SDPA 与厂商 FA3 二进制**：vs SDPA 均值 **1.14×**（24/24 全胜）、vs FA3 **1.39×**
5. **fwd+bwd 调优后**：d=128 最高 **126.0** TFLOPS（S16384）/ d=64 **84.9**（S4096）——反向默认切选优 config（+12~36%）
6. **反向缺陷已修复**（s=8192/d=128/non-causal；未修复 7/12 → 修复后 12/12 PASS）

全网格数据：[mars/reports/PERFORMANCE.md](mars/reports/PERFORMANCE.md)；dispatch 调优详情：[mars/reports/FA2_FWD_DISPATCH_TUNING.md](mars/reports/FA2_FWD_DISPATCH_TUNING.md)。
更多图表：[五实现速度 vs 序列长度](mars/reports/charts/attn_5way_vs_seqlen.svg) ·
[五实现峰值/均值对比](mars/reports/charts/attn_5way_peak_mean.svg) ·
[前向速度 vs 序列长度](mars/reports/charts/attn_forward_vs_seqlen.svg)。
五实现完整对比报告：[FA2_FA3_5WAY_REPORT.md](mars/reports/FA2_FA3_5WAY_REPORT.md)
（FA2-Mars / Torch SDPA / FA3-Mars HCFLASH / 厂商 FA3 二进制 / 自编译 FA3）。

FA4：上游 CuTeDSL 实现仅面向 Hopper/Blackwell，Mars GPU 无可运行形态；**但 Mars 已在
`mars-hctlass-dsl` 的 `fa4/` 子包中给出 FA4 公共 API 的独立 Mars kernel 实现**
（`flash_attn_4_mars`，hctlass/cute + htcc，真卡 47/47 PASS，最佳 7.79 TFLOPS），
见 [mars-hctlass-dsl fa4](https://github.com/mzyuan-metax/mars-hctlass-dsl/tree/main/fa4)；
分析与 Rust 实证见 [FA4_STANDALONE_AND_RUST_ANALYSIS.md](mars/reports/FA4_STANDALONE_AND_RUST_ANALYSIS.md)。

## 4. 提示词

安装与运行提示词（环境检测 → 下载源码 → 编译 → 安装 → 运行 Demo），见
[mars/PROMPT.md](mars/PROMPT.md)。

> 本节不内联提示词正文；完整提示词（规范、精简）在 `mars/PROMPT.md`。

## 5. 编译

前置条件：HPCC SDK（`htcc` + `tools/cu-bridge`）、Mars 版 PyTorch（建议隔离环境）、
cmake/ninja/make；kernel 预编译为内存重型步骤，并行度须匹配物理内存；
完整环境与包装目录见 [AGENTS.md](AGENTS.md) §4。

```bash
make kernel MHA_NUM_JOBS=<并行度>   # GPU kernel 预编译（内存重型，并行度按物理内存调整）
python setup.py bdist_wheel
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 6. 验证

```bash
python mars/tests/test_fa_subs.py   # 四子包冒烟（fused_dense/xentropy/layer_norm/rotary）50/50
```

测试条件：Mars GPU 真卡；主包前向（causal/non-causal）、反向梯度与 bf16 同参考注意力
在精度内一致（fp16/bf16）；测试代码同步存于 `mars/tests/`（与根目录 `tools/` 同源，
可一键复现）；逐项测试数据在 [AGENTS.md](AGENTS.md) §6，覆盖率清单在
[mars/reports/](mars/reports/)。

## 7. 运行（Demo）

```bash
python - <<'EOF'
import torch
from flash_attn import flash_attn_func
q = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda", requires_grad=True)
k = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda", requires_grad=True)
v = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda", requires_grad=True)
out = flash_attn_func(q, k, v, causal=True)
out.sum().backward()
print(out.shape, q.grad.shape)   # [1,128,8,64]
EOF
```

- Demo 案例：上述 dense fwd+bwd；训练示例见 `examples/` 与 `training/`（上游结构保留）
- 算子性能：全网格 TFLOPS 与对照见 [mars/reports/PERFORMANCE.md](mars/reports/PERFORMANCE.md)；
  跨实现对比（原生 SDPA / hcTriton / TileLang / FA2 / FA3）见
  [CROSS_IMPL_ATTENTION_BENCH_MARS.md](mars/reports/CROSS_IMPL_ATTENTION_BENCH_MARS.md)
- 部署与环境建法见 [AGENTS.md](AGENTS.md)

## 8. Requirements

**硬件**：Mars GPU（kernel 预编译建议 ≥32GB 内存机器，见 [AGENTS.md](AGENTS.md) §4.5）。

**软件门槛**：HTHPCC SDK ≥ 3.10.2.6（最低版本约束；确切构建版本见
[AGENTS.md](AGENTS.md)）；Linux；Python ≥ 3.7；cu-bridge（随 SDK）。

**关键依赖**（完整精确版本见依赖文件，安装见 `mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch | 2.13（Mars HTHPCC 构建） | 张量与运行时（torch.cuda 映射 hc_runtime） |
| einops / packaging / ninja / PyYAML | — | 运行/构建期工具 |
| cmake / ninja / make / gcc | — | 构建工具链 |
| hcblas / hctlass / hcruntime（SDK 组件） | 随 HTHPCC SDK | kernel 链接库（out-of-band，不经 pip） |

依赖文件：[mars/DEPS.md](mars/DEPS.md)（C++/混合项目）；
安装脚本：[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)（离线感知）。

## 9. Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause）。若对您的研究有帮助，请引用原始工作：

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
