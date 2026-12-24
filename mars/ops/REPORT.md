# 算子测试报告 — flash-attention-mars

> 环境：Mars GPU 真卡，fp16/bf16/fp32，vs 纯 torch / fp32 SDPA 参考。测试脚本见 `../tests/`。

## 1. 主注意力算子（fwd / bwd / varlen / kvcache）

- 前向（causal/non-causal）与参考 `softmax(QKᵀ/√d)V` 精度内一致：fp16 `max|diff|` ≈ 5e-4（单点抽样
  rel err ~2.5e-4），bf16 ≈ 2e-3 量级。
- 反向梯度 `verify_grads.py` **12/12 PASS**（覆盖 s=8192/d=128/non-causal 修复形状 fp16+bf16、
  causal、s=4096/16384、d=64、b=2/h=16、varlen `[8192]` 与混合长度），相对误差 fp16 ≈3e-4、bf16 ≈2.3e-3。
- 调优后默认（fwd cfg1/table + grid 4、bwd cfg1）回归：`verify_grads.py` 12/12 PASS，
  grid g4 下 24/24 形状点 fp32 对拍 PASS。

## 2. 四个融合算子子包（`test_fa_subs.py` 50/50 PASS）

| 子包 | 覆盖 | 实测误差（max\|diff\| 或相对差） |
|---|---|---|
| `rotary_emb` | apply_rotary fwd / bwd(conj)，fp16/bf16/fp32 | fp16 ≈1.6e-3，bf16 ≈7.8e-3，fp32 ≈4.8e-7 |
| `xentropy_cuda_lib` | loss / max_log_sum_exp / bwd，smoothing 0 与 0.1 | fp32 loss ≈1.9e-6，fp16 bwd ≈2.4e-4，bf16 bwd ≈1.9e-3 |
| `dropout_layer_norm` | fwd(±residual) / bwd(dx0, dgamma, dbeta)，hidden=1024 | fp16 fwd ≈1.9e-3、dx0 ≈9.8e-4；bf16 fwd ≈1.6e-2、dx0 ≈7.9e-3 |
| `fused_dense_lib` | relu/gelu(±bias) fwd、wgrad(±dbias)、dgrad+bgrad | fp16 fwd ≈1.4e-3；wgrad 相对差 ≈2.6e-4(fp16)/2.1e-3(bf16)；dgrad ≈7.1e-4 |

限制：hcblasLt `DGELU_BGRAD`/`DRELU_BGRAD` epilogue 不可用（已用 ATen 绕过，数值对齐 autograd）；
`dropout_layer_norm` 仅预编译 14 档 hidden width。
