# flash-attention-mars

## 概述

FlashAttention-2 是高效精确注意力实现：IO-aware、训练可用，以分块与 work partitioning
提升注意力计算效率。本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持
FlashAttention-2 算法与接口，完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）
的适配，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)（BSD-3-Clause）。
> **Mars 版本**：`flash-attention2.6.3-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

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

**不支持 / 已知限制**：
- fp8 注意力不支持：FA2 无 fp8 kernel，传入 fp8 被运行时门控拒绝（报错文案与参照实现一致）
- hcblasLt 的 `DGELU_BGRAD`/`DRELU_BGRAD` epilogue 不可用，已用 ATen 路径绕过
  （数值对齐 autograd，但该入口失去单 kernel 融合收益）
- `dropout_layer_norm` 仅预编译固定 hidden size 集合（256…8192 的若干档），
  其它宽度需新增 kernel 文件
- 四个子包不发独立仓库，属本仓库子包

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.6.3 | 当前版本线：完整移植 + 442 kernel 全量编译 + 真卡功能验证 + 四子包 |
| `2.25.2` | 2.25.2 | 源线存档 |

## 编译

前置条件：HPCC SDK（`htcc` + `tools/cu-bridge`）、Mars 版 PyTorch（建议隔离环境）、
cmake/ninja/make；kernel 预编译为内存重型步骤，并行度须匹配物理内存；
完整环境与包装目录见 AGENTS.md。

```bash
make kernel MHA_NUM_JOBS=<并行度>   # GPU kernel 预编译（内存重型，并行度按物理内存调整）
python setup.py bdist_wheel
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python tools/test_fa_subs.py   # 四子包冒烟（fused_dense/xentropy/layer_norm/rotary）
```

测试条件：Mars GPU 真卡；主包前向（causal/non-causal）、反向梯度与 bf16 同参考注意力
在精度内一致（fp16/bf16）；逐项测试数据在 [AGENTS.md](AGENTS.md)。

性能基准（对照原生 SDPA 与 flash_attn_3）见 [docs/PERFORMANCE.md](docs/PERFORMANCE.md)。

## 运行

部署、Demo、模型与算子性能信息见 [AGENTS.md](AGENTS.md)。

## Release 情况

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