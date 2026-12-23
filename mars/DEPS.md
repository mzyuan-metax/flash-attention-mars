# flash-attention-mars 依赖清单（C++/Python 混合项目）

> 单一事实源：本文件 + `mars/scripts/install_deps.sh`。
> 上游已有依赖声明（`setup.py` install_requires / `csrc/*/setup.py`）保留在原位。
> 真机验证基线：HTHPCC SDK 3.10.2.6，torch 2.13（Mars 构建，cp312）。

## 软件栈门槛

| 组件 | 版本 | 说明 |
|---|---|---|
| HTHPCC SDK | ≥ 3.10.2.6（验证基线 3.10.2.6） | `htcc` 编译器、`cu-bridge`（`cucc`）、hcblas/hcruntime/hctlass 头与库 |
| Mars 版 PyTorch | 2.13（Mars 构建） | torch.cuda 映射 hc_runtime；PyPI torch 不可直接替代 |
| Python | ≥ 3.7（真机 cp312） | |
| gcc/g++ | — | 宿主 C++ 编译 |
| cmake / ninja / make | — | 构建编排（ninja 缺失时 layer_norm 子包回退串行，40min+ → ~6min 差异） |

## Python 依赖（pip，install_requires 对齐）

| 包 | 版本 | 说明 |
|---|---|---|
| torch | 2.13（Mars 构建） | 见上 |
| einops | — | 张量重排 |
| packaging | — | 构建期 |
| ninja | — | 并行构建后端 |
| PyYAML | — | 构建期 |

> 快速安装（与 install_deps.sh 一致）：
> `pip install torch einops packaging ninja PyYAML`
> 离线真卡机：`pip install --no-index --find-links <wheelhouse> torch einops packaging ninja PyYAML`。

## 编译资源要求

- 全量 442 kernel 预编译为内存重型步骤（单编译单元峰值数 GB）；全量编译建议 ≥32GB，
  并行度 `MHA_NUM_JOBS` 按物理内存调整（小内存机 `MHA_NUM_JOBS=1` 或子集冒烟）。
