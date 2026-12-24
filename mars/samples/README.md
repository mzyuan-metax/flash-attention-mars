# samples/ — Demo 案例总述

| 案例 | 说明 | 运行 |
|---|---|---|
| [dense-fwd-bwd/](dense-fwd-bwd/) | 最小 dense 注意力前向（causal）+ 反向梯度，与 fp32 精确参考对拍 | `python mars/samples/dense-fwd-bwd/run.py` |

前置：已安装本包 wheel（`pip install dist/flash_attn-*.whl`）并设置 `LD_LIBRARY_PATH`
（见 `../QUICK_START.md` 与 `../ENV.md`）；运行时 `CUDA_VISIBLE_DEVICES` 指定空闲卡。
