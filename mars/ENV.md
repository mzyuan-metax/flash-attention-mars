# ENV — flash-attention-mars 离线真机环境快照

> 真卡机环境口径（SDK/toolchain/环境变量/依赖来源），供编译复现直接对照。
> **不含内网 IP、凭据、SSH 密码**。GPU 泛称 Mars GPU；架构编号 `htcore1000` 为编译目标技术口径。

## 1. 硬件 / 架构

| 项 | 值 |
|---|---|
| GPU | Mars GPU（htcore 架构，**warp = 64 lane**；主用架构编号 `htcore1000`，同 SDK 亦含 `htcore1500` kernel） |
| 卡数 | 2（单卡测试用 `CUDA_VISIBLE_DEVICES` 指定空闲卡） |
| 显存 | 64 GB HBM2e / 卡（理论带宽 1.8 TB/s） |
| 共享纪律 | 测试前 `ht-smi` 确认 Process 段无外部负载；有外部负载则排队等待；测试毕释放自身进程（禁 `pkill -f`） |

## 2. SDK / toolchain

| 项 | 路径 / 说明 |
|---|---|
| HTHPCC SDK | `/opt/hpcc`（构建基线 3.10.2.6；最低约束 `HTHPCC SDK ≥ 3.10.2.6`） |
| 编译器 | `htcc`（`/opt/hpcc/htgpu_llvm/bin`），经 cu-bridge `cucc` 调用 |
| cu-bridge | `/opt/hpcc/tools/cu-bridge`（`bin/cucc`、`tools/`、`include/`） |
| 链接库 | `hcblas` / `hctlass` / `hcruntime`（`/opt/hpcc/lib`、头在 `/opt/hpcc/include`） |
| 运行库路径 | `/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib`（torch 还需其自带 `torch/lib`） |
| 编译器包装目录 | `$HOME/fa-cudir`（`bin/nvcc`、`bin/gnu` → `cucc`；`include` → cu-bridge include） |

## 3. Python 环境

| 项 | 值 |
|---|---|
| Python | 3.12（cp312，隔离 venv，如 `~/venv-fa`） |
| torch | 2.13（Mars HTHPCC 构建；`torch.cuda` 映射 `hc_runtime`；PyPI torch 不可替代） |
| 构建工具 | cmake、ninja、make、gcc/g++、PyYAML（kernel 生成器） |

## 4. 环境变量

### 4.1 编译

```bash
export HPCC_PATH=/opt/hpcc
export CUCC_PATH=$HPCC_PATH/tools/cu-bridge
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export CUCC_CMAKE_ENTRY=2
export CUDA_HOME=$HOME/fa-cudir
export CUDA_PATH=$HOME/fa-cudir
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export PATH=$CUDA_HOME/bin:$HPCC_CLANG_PATH:$HPCC_PATH/bin:$CUCC_PATH/tools:$CUCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/htgpu_llvm/lib:/opt/hpcc/ompi/lib:${LD_LIBRARY_PATH:-}
```

### 4.2 运行 / 测试

```bash
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:<venv>/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES=<空闲卡序号>
```

## 5. 依赖来源与 wheelhouse

- Python 依赖单一事实源：[DEPS.md](DEPS.md)；安装脚本：[scripts/install_deps.sh](scripts/install_deps.sh)
  （传入本地 wheelhouse 目录即走 `--no-index --find-links` 离线安装）。
- torch 与 SDK 库为 out-of-band 组件（随环境预装），不经 PyPI 下载。
