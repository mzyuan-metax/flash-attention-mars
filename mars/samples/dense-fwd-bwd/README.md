# dense-fwd-bwd Demo

最小可运行示例：batch=2、seqlen=1024、heads=8、head_dim=128、fp16、causal=True 的前向与反向，
并与 fp32 精确参考（显式 softmax(QKᵀ/√d)V + autograd）对拍。

## 运行

```bash
python mars/samples/dense-fwd-bwd/run.py
```

（若 `flash_attn` 未安装到当前 Python，请设置 `PYTHONPATH=<本仓根目录>` 指向源码包并使用已构建的
`flash_attn_2_cuda` 扩展；推荐直接安装 `dist/` 下的 wheel。）

## 预期输出

见 [`result.txt`](result.txt)（真机实测）：out/q.grad 形状 `(2, 1024, 8, 128)`，梯度有限，
out/dq/dk/dv 相对误差均约 `2.5e-4 ~ 3.1e-4`（< 5e-3 阈值），末行 `PASS`。
