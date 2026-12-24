# 算子覆盖清单 — flash-attention-mars

> 覆盖类别：算子（本仓实现/预生成的 GPU kernel 与子包算子）。
> 口径：以「对外可触达的算子形态」为分母；支持 = 预生成 kernel 矩阵覆盖或子包真卡冒烟通过
> （见 [AGENTS.md](../../AGENTS.md) §6/§8.3）；不支持项含具体原因。
> 测试代码 `mars/tests/`（可复现）；逐项数据在 AGENTS.md。

**覆盖率：10/14 = 71%**（支持 10 项；不支持 4 项见清单）

## 支持清单（10，状态均为 `支持` ✅）

| 算子 | 说明 | 验证 |
|---|---|---|
| attention fwd kernel | fp16/bf16，head_dim ≤256（64/128 特化优化），causal/non-causal，MQA/GQA | 真卡 vs 参考精度内一致（fp16 ≈5e-4）；全网格性能见 mars/reports/PERFORMANCE.md |
| attention bwd kernel | dq/dk/dv 梯度（含 deterministic 路径） | 梯度矩阵真卡验证；s=8192/d=128/non-causal 缺陷已修复（A/B 12/12） |
| varlen fwd/bwd kernel | cu_seqlens 变长族 | 反向 A/B 覆盖 varlen `[8192]` 与混合长度 |
| kvcache fwd kernel | decode 面（flash_attn_with_kvcache / _dequant） | 预生成 kernel 矩阵（442 个 fwd/bwd）覆盖 |
| fused_dense_lib | relu/gelu（±bias）linear 融合：fwd / wgrad(±dbias) / dgrad+bgrad | 真卡冒烟 50/50 内（fp16 fwd ≈1.4e-3；hcblasLt epilogue 路径，版本编码适配见 AGENTS §8.2） |
| xentropy_cuda_lib | 融合交叉熵：loss / max_log_sum_exp / fwd / bwd（smoothing ∈ {0, 0.1}） | 真卡冒烟（fp32 loss ≈1.9e-6） |
| dropout_layer_norm | Dropout+LayerNorm 融合：fwd(±residual) / bwd(dx0, dgamma, dbeta)；预编译 hidden ∈ {256…8192} 14 档 | 真卡冒烟（hidden=1024；低精度按相对容差） |
| rotary_emb | apply_rotary 前向/反向（conj） | 真卡冒烟（fp32 ≈4.8e-7） |
| C API（capi/） | C 接口面 | 随主包构建产出 |
| 预生成 kernel 全集 | 442 个 fwd/bwd kernel（htcore1000/1500 双架构静态库） | 全量编译通过（KERNEL_EXIT=0）+ wheel 产出 |

## 不支持清单（4，含原因）

| 项 | 原因 |
|---|---|
| fp8 注意力 kernel | FA2 无 fp8 kernel（上游未实现）；运行时门控拒绝，报错文案与参照一致；fp8 需 htcore1600 系列硬件 |
| head_dim > 256 | 上游 FA2 未实现（kernel 预生成最高 hdim 256） |
| hcblasLt `DGELU_BGRAD`/`DRELU_BGRAD` epilogue 路径 | Mars 上该 epilogue 返回错误结果（与 autograd max\|diff\|≈2.1）→ 已用 ATen 路径绕过（数值对齐，但该入口失去单 kernel 融合收益） |
| dropout_layer_norm 预编译集合外 hidden size | 仅预编译 14 档固定宽度；其它宽度需新增 kernel 文件并登记 setup.py sources（有意裁剪） |

## 初判不支持（待深挖）与转支持记录

- **初判不支持**：无挂起项（当前不支持项均已定性到具体原因）。
- **转支持**：无（反向 s=8192/d=128/non-causal 属已支持算子的正确性缺陷，已修复并归档于
  [KNOWN-ISSUES.md](../docs/KNOWN-ISSUES.md) §1 与 [PORT-HISTORY.md](../docs/PORT-HISTORY.md)）。
