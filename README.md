# flash-attention-mars

## 概述

**FlashAttention-2**（高效精确注意力，IO-aware、训练可用）的 **Mars HTHPCC（hpcc）源码移植版**：
保持 FlashAttention-2 算法与接口，完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）
的适配，并已在真实 Mars GPU 上完成全量编译与功能验证。本分支为对应版本线存档。

> 上游源：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)（BSD-3-Clause）。
> **Mars 版本**：`flash-attention2.6.3-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 精确注意力（exact attention），IO-aware，显存与计算效率优
- fp16 / bf16、causal 与非 causal、可变长度（varlen）
- 前向 + 反向（训练可用）
- 预生成 GPU kernel（fwd / bwd 全量，静态链接入 wheel）
- Mars GPU 真卡功能测试通过（前向 / causal / 反向 / bf16，与参考注意力在精度内一致）

**不支持 / 已知限制**：
- 构建为内存重型：单个 kernel 编译单元峰值内存可达数 GB，`MHA_NUM_JOBS` 需按物理内存调整
  （完整环境变量、编译器包装目录与链接注意事项见 [AGENTS.md](AGENTS.md)）

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.6.3 | 当前版本线；见主分支 README 与 AGENTS.md |
| `2.25.2` | 2.6.3 | 版本线存档（分支名源自源线）：预生成 GPU kernel + wheel 构建；真卡功能验证 |

## 编译

前置条件：Mars HTHPCC SDK（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）与匹配栈的 torch；
完整环境变量与编译器包装目录见 [AGENTS.md](AGENTS.md)。

```bash
make kernel MHA_NUM_JOBS=<并行度>   # GPU kernel 预编译（内存重型，并行度按物理内存调整）
python setup.py bdist_wheel          # 产出 dist/flash_attn-*.whl
pip install dist/flash_attn-*.whl
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

Mars GPU 真卡功能测试通过：前向（non-causal / causal）与反向梯度同参考注意力实现在
fp16 / bf16 精度内一致。测试条件：真实 Mars GPU（多卡共享环境先确认目标卡空闲）；
测试方法与逐项数据见 [AGENTS.md](AGENTS.md)。

## 运行

```python
import torch
from flash_attn import flash_attn_func

# q, k, v: [batch, seqlen, nheads, headdim]，fp16/bf16，CUDA 设备
q = torch.randn(2, 128, 8, 64, dtype=torch.float16, device="cuda")
k = torch.randn(2, 128, 8, 64, dtype=torch.float16, device="cuda")
v = torch.randn(2, 128, 8, 64, dtype=torch.float16, device="cuda")

out = flash_attn_func(q, k, v, causal=False, dropout_p=0.0)
```

- Demo 案例：`flash_attn_func`（定长）与 `flash_attn.flash_attn_varlen_func`（可变长度）
- 模型 / 算子性能：注意力 kernel 库，无固定模型清单；实测精度数据见 [AGENTS.md](AGENTS.md)

## Release 情况

该版本线未单独打 tag，以源码 / 分支发布；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause）；若对您的研究有帮助，请引用原始工作
（bibtex 见主分支 README）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
