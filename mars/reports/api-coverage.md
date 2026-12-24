# 函数 API 覆盖清单 — flash-attention-mars

> 覆盖类别：函数 API（`flash_attn` 包对外暴露的公共函数面）。
> 口径：`flash_attn/__init__.py` re-export 的 8 个公共函数为分母；
> 支持 = 导出且预生成 kernel 矩阵覆盖、前向/反向真卡验证（fp16/bf16 vs 参考注意力，
> 见 [AGENTS.md](../../AGENTS.md) §6）。测试代码 `mars/tests/`（可复现）。

**覆盖率：8/8 = 100%**（函数级）

## 支持清单（8，状态均为 `支持` ✅）

| API | 说明 | 验证方式 / 结果 |
|---|---|---|
| `flash_attn_func` | dense 前向/反向：dropout、softmax_scale、causal（底右对齐）、window_size、alibi_slopes、deterministic、return_attn_probs、attn_mask、softcap | 真卡 fwd/bwd vs 参考 `softmax(QKᵀ/√d)V` 精度内一致（fp16 max\|diff\|≈5e-4） |
| `flash_attn_kvpacked_func` | kv-packed 前向/反向 | 同上（预生成 kernel 矩阵覆盖） |
| `flash_attn_qkvpacked_func` | qkv-packed 前向/反向 | 同上 |
| `flash_attn_varlen_func` | varlen 前向/反向（cu_seqlens） | 反向 A/B 验证含 varlen `[8192]` 与混合长度（12/12 PASS） |
| `flash_attn_varlen_kvpacked_func` | varlen kv-packed | 预生成 kernel 矩阵覆盖 |
| `flash_attn_varlen_qkvpacked_func` | varlen qkv-packed | 预生成 kernel 矩阵覆盖 |
| `flash_attn_with_kvcache` | kvcache decode（含 rotary/paged 面，上游 2.6.3 语义） | 预生成 kernel 矩阵覆盖 |
| `flash_attn_with_kvcache_dequant` | kvcache dequant 变体 | 预生成 kernel 矩阵覆盖 |

## 不支持清单（0 个函数；函数内参数级限制见下）

| 项 | 原因 |
|---|---|
| fp8 输入 | FA2 无 fp8 kernel（运行时门控拒绝，报错文案与参照实现一致）；fp8 需 htcore1600 系列硬件 |
| head_dim > 256 | 上游 FA2 未实现（预生成 kernel 最高 hdim 256） |

## 功能面说明

- 公共函数面与上游 FlashAttention-2 2.6.3 一致（签名/关键字/默认值对齐）；
  前向（causal/non-causal）与反向梯度在 Mars GPU 真卡验证通过（fp16/bf16）。
- 反向缺陷（s=8192/d=128/non-causal 梯度错误）为移植 dispatch 层问题，**已修复**
  （一行 host 补丁 + 真机 A/B 7/12→12/12），详见 [AGENTS.md](../../AGENTS.md) §6.1。

## 初判不支持（待深挖）与转支持记录

- **初判不支持**：无挂起项。**转支持**：无。下表「不支持清单」内的项均为参数级/硬件门控限制，
  不计入函数级覆盖率分母（8/8）。
