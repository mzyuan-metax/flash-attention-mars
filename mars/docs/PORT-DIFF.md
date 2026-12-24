# PORT-DIFF — flash-attention-mars 相对上游差异清单

> 上游基线：Dao-AILab/flash-attention（FlashAttention-2，2.6.3 基线）。
> 迁移性质：两栈同源同构，核心为**边界感知命名迁移 + 构建链适配 + 少量 host/子包语义修复与调优**，
> 非 kernel 算法重写。GPU 泛称 Mars GPU。

## 1. 命名与构建系统适配

| 类别 | 改动 |
|---|---|
| 符号命名空间 | 前缀与宏按边界感知规则映射到 hpcc 口径（`cuda*`/`CUDA_*`→`hc*`/`HPCC_*` 等），构建工具链名对齐 `htcc` / `cu-bridge` |
| GPU 架构名 | 编译架构参数、架构宏、`full_kernels/` 目录名、CMake target 统一为 `htcore1000` / `htcore1500` |
| CUTLASS 移植层 | `csrc/hctlass/` 命名迁移（含移动平均回调类名等子串清理与同步配置项） |
| 预生成 kernel | `tools/generator/` 生成 `htcore1000`/`htcore1500` fwd/bwd 共 442 个 `.cpp`（`full_kernels` 与 `run_flash_template`）；`Makefile` 提供 `make kernel` 预编译出 3 个静态库 |
| 构建链 | `CMakeLists.txt` / `setup.py` 经 cu-bridge `cucc` 编译、链接 `hcFlashAttn*Static` 与 hcblas 等 SDK 库；包装目录 `fa-cudir` 使 `nvcc`/`gnu` → `cucc` |

## 2. host dispatch 调优与修复（相对上游源码增量）

| 文件 | 改动 | 影响范围 |
|---|---|---|
| `csrc/flash_attn/flash_dispatch/flash_fwd_dispatch_template.h` | 新增 `fwd_cfg_selector`（`MHA_FWD_CFG`）与 `fwd_cfg_table`（默认 cfg1=m128n64；d64 非 causal S≥8192 选 cfg2=m128n128），htcore1000 hdim64/128 switch 按 config 分支 | 仅前向 host 配置选择；`MHA_FWD_CFG=0` 回旧 m64n64 |
| `csrc/flash_attn/flash_dispatch/flash_bwd_dispatch_template.h` | 新增 `bwd_cfg_selector`（`MHA_BWD_CFG`），默认 cfg1（d=128 m32n128 8w、d=64 m16n128）；htcore1500 分支未改 | 仅反向 host 配置选择；`MHA_BWD_CFG=0` 回旧默认 |
| `csrc/flash_attn/flash_run/flash_launch_parameter.cpp` | ① bwd `is_balance` override 加 `&& params.is_causal`（修复 s=8192/d=128 non-causal 漏算）；② `flash_fwd_compute_launch_parameter` 对 headdim 64/128 的默认 `block_type==5` 改 4 | ①仅修已损形状（其余逐位不变）；②仅改 grid 维度映射（数值等价） |

## 3. 四子包适配（`csrc/`）

| 子包 | 改动 |
|---|---|
| `fused_dense_lib` | ① `CUBLAS_VERSION >= 11600` 改为 `#if defined(CUBLAS_VERSION)`（hcBLAS 版本编码 MAJOR*10+MINOR 不兼容 cuBLAS 编码，原判断会把 cublasLt 路径预处理掉）；② `bias_act_linear_dgrad_bgrad` 改 ATen 路径并修正 `pre_act` 形状检查与位掩码行主序布局 |
| `xentropy` / `layer_norm`（dropout_layer_norm）/ `rotary` | 零源码语义改动，仅命名迁移与构建链适配（layer_norm 预编译 14 档 hidden width） |

## 4. 裁剪 / 未引入内容

- 上游 Hopper SM90 CUTLASS kernel 不在 Mars 编译（平台使用预生成 `htcore` kernel 与 `hctlass`）。
- 未引入 CI / `.github` 等治理配置；`mars/` 为本项目新增的移植文档、测试、报告与基准目录。
