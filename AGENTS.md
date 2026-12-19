# AGENTS.md — flash-attention-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、迁移概要，以及实机编译的关键坑。
> 本文件**不含厂商源码细节**；完整迁移规则与转换工具已固化在本地迁移技能中（见 §2、§7）。

## 1. 仓库概述

- **项目**：FlashAttention-2（高效精确注意力），内部版本 **2.6.3**（见 `flash_attn/__init__.py` 的 `__version__`）。
- **Mars 版本**：`flash-attention2.25.2-hpcc3.10.2.6`。
- **目标栈**：Mars HTHPCC（hpcc），GPU 架构 `htcore1000` / `htcore1500`。
- **迁移概要**：基于上游 FlashAttention-2（v2.6.3）源码，完成到 hpcc 栈的**边界感知命名迁移**——覆盖前缀/符号/编译器宏/运行时头目录/GPU 架构名/CUTLASS 移植库名/flash C-API 类型名等。两套栈同源同构，实质差异是命名空间前缀与对应工具链命名，因此迁移 = 系统化重命名 + 按包构建脚本对齐，**而非重写**。
- **分支**：`main`（基线）+ `2.25.2`（对应版本分支）。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

完整迁移规则（边界感知：exact / prefix / camel / blind + 不替换清单）与转换工具固化在本地迁移技能：

- **转换 CLI**：`mars-hpcc-convert` 技能——`scan`（盘点）/ `apply`（替换，支持 `--dry-run`）/ `verify`（残留核查）。
- **权威规则表**：`mars-hpcc-vllm` 技能 `references/rules.json`（exact + prefix，按数组顺序执行、长 token 在前；含边界语义与 SDK 实证条目）。
- **本包迁移案例**：`mars-hpcc-convert` 技能 `references/flash-attention-mars-case.md`（本包的迁移规则、过程、踩坑与真卡验证）。

迁移涉及的关键类别（明细见技能规则表，均经 `/opt/hpcc` SDK 实证）：编译器宏、GPU 架构名（`htcore1000/1500`）、运行时头目录、WMMA/CUTLASS 移植库名、flash C-API 类型与宏名、CUDA 复数构造名等。

## 3. 目录结构

- `csrc/` — C++/CUDA 源码：`flash_attn/`（kernel）、`hctlass/`（CUTLASS 移植）、`ft_attention/`、`fused_dense_lib/`、`common/` 等
- `flash_attn/` — Python 包
- `tools/generator/full_kernels/htcore1000|htcore1500/` — **预生成 GPU kernel**（fwd/bwd 共 **442** 个 `.cpp`）
- `capi/` — C API
- `CMakeLists.txt`、`Makefile`、`setup.py` — 构建系统

## 4. 构建指南

### 4.1 前置
- HPCC SDK：`/opt/hpcc`（`htcc` 编译器、`cu-bridge`、`hcblas`/`hcruntime`/`hctlass` 等）
- torch：`2.13.0+mars`（cp312；建议用隔离环境，如 `uv` / `venv`）
- cu-bridge：`/opt/hpcc/tools/cu-bridge`
- 构建工具：`cmake`、`ninja`、`make`、gcc/g++

### 4.2 环境变量
```bash
export HPCC_PATH=/opt/hpcc
export CUCC_PATH=$HPCC_PATH/tools/cu-bridge
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export CUCC_CMAKE_ENTRY=2                 # 启用 cu-bridge CMake 模拟服务
export CUDA_PATH=<见 4.3 的包装目录>
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3   # 关键：无 GPU 时架构探测 3 秒超时，防挂起（见 5.1）
export PATH=$CUDA_PATH/bin:$HPCC_CLANG_PATH:$HPCC_PATH/bin:$CUCC_PATH/tools:$CUCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
```

### 4.3 编译器包装目录（关键坑，见 5.2）
SDK 的 `cu-bridge/bin/gnu` 缺 `gnu_wrapper`、`bin/nvcc` 不存在（cu-bridge 真实命令是 `cucc`）。
需让 `nvcc`/`gnu` 指向 `cucc`。用包装目录（如 `fa-cudir/`）：
```
fa-cudir/
  bin/nvcc   # exec /opt/hpcc/tools/cu-bridge/bin/cucc "$@"
  bin/gnu    # exec /opt/hpcc/tools/cu-bridge/bin/cucc "$@"
  include    # -> cu-bridge 头（含 __macro_htcc.h、cuda_fp16.h 等）
```
然后 `export CUDA_PATH=<fa-cudir 绝对路径>`。真实编译链：`nvcc/gnu → cucc → htcc`。

### 4.4 构建步骤
```bash
# 1) GPU kernel 预编译（重，见 4.5 内存提示）
make kernel MHA_NUM_JOBS=<并行度>
#    产物：build_kernel/libhcFlashAttnKernelHtcore1000Static.a
#          build_kernel/libhcFlashAttnKernelHtcore1500Static.a
#          build_kernel/libhcFlashAttnHostStatic.a

# 2) Python 扩展 + wheel（编宿主 .cpp 并链接上述 .a + torch）
python setup.py bdist_wheel
```

### 4.5 内存/资源提示（实机踩坑）
- 全量 kernel = **442 个重型 CUTLASS kernel**（hdim 最高 256），**单个编译单元峰值可达数 GB 内存**。
- **小内存机器无法并行编全量**：并行度 ≥3 即可能内存颠簸（swap thrash、进程卡 `D` 态、最终 OOM）。
- 低内存机器对策：降并行 `MHA_NUM_JOBS=1`（串行，慢但不爆）；或编子集冒烟 `make kernel HDIM=64 DTYPE=fp16 MHA_NUM_JOBS=2`。
- **全量编译请在 ≥32GB（推荐大内存真卡机）上进行**；并行度务必匹配物理内存。

## 5. 已知问题与规避（实机编译总结）

1. **htcc 无 GPU 挂起**：htcc 编译时探测 native 架构，无 GPU 且 `HTCC_TOOLCHAIN_PROGRAM_TIMEOUT<=0`（无限）会挂起。
   → 规避：`export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3`。
2. **mock nvcc**：`~/cu-bridge/CUDA_DIR/bin/nvcc` 是 mock（仅过 cmake 探测，不真编译）。
   → 真实编译走 `cucc→htcc`；用 4.3 的包装器让 `nvcc`/`gnu` 指向 `cucc`。
3. **lib_dir / libhcblas 路径**：`setup.py` 里 `lib_dir = Path(CUDA_HOME).parent.parent / "lib"`，随 `CUDA_HOME` 目录层级解析（可能是 `$HOME/lib` 或 `/home/lib`）。
   → 规避：让解析到的目录指向 `/opt/hpcc/lib`（如 `ln -s /opt/hpcc/lib $HOME/lib`），使 `libhcblas.so` 可达。
4. **GPU 架构名**：统一为 htcc 合法的 `htcore1000/1500`（`--offload-arch`、架构宏、`full_kernels/` 目录、CMake target 名一致转换）。
5. **内存颠簸**：见 4.5。

## 6. 验证状态（真卡已完成）

- ✅ 迁移 `verify` 全绿：源栈命名残留均为 0。
- ✅ 宿主 C++ 编译通过（`csrc/flash_attn/flash_api/*.cpp` → `.o`，经 `gnu→cucc→htcc`）。
- ✅ **全量 442 kernel 编译通过**（大内存真卡机，`htcore1000` + `htcore1500`，`KERNEL_EXIT=0`）。
- ✅ **`setup.py bdist_wheel` 产出 wheel**（`WHEEL_EXIT=0`，含 `flash_attn_2_cuda` 扩展）。
- ✅ **真卡功能测试通过**：Mars GPU 上前向（non-causal/causal）、反向梯度、bf16 与参考注意力 `softmax(QKᵀ/√d)V` 在精度内一致（fp16 `max|diff|≈5e-4`）。

## 7. 相关技能

- `mars-hpcc-convert`：边界感知迁移 CLI（scan/apply/verify）+ 本包迁移案例（`references/flash-attention-mars-case.md`）。
- `mars-hpcc-vllm`：权威规则表（`references/rules.json`）与迁移管线。
- `mars-hpcc-offline-build`：离线真卡机 venv 编译运行 runbook（本包真卡构建/测试遵循该技能）。