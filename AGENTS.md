# AGENTS.md — flash-attention-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、迁移概要，以及实机编译的关键坑。
> 本文件**不含厂商源码细节**；完整迁移规则与转换工具已固化在本地迁移技能中（见 §2、§7）。

## 1. 仓库概述

- **项目**：FlashAttention-2（高效精确注意力），内部版本 **2.8.3**（见 `flash_attn/__init__.py` 的 `__version__`）。
- **Mars 版本**：`flash-attention2.8.3-hpcc3.10.2.6`。
- **目标栈**：Mars HTHPCC（hpcc），GPU 架构 `htcore1000` / `htcore1500`。
- **迁移概要**：基于上游 FlashAttention-2（v2.8.3）源码，完成到 hpcc 栈的**边界感知命名迁移**——覆盖前缀/符号/编译器宏/运行时头目录/GPU 架构名/CUTLASS 移植库名/flash C-API 类型名等。两套栈同源同构，实质差异是命名空间前缀与对应工具链命名，因此迁移 = 系统化重命名 + 按包构建脚本对齐，**而非重写**。
- **分支**：`main`（2.8.3 当前默认基线，完整源码移植 + host 调优 + 启动优化）+ `2.6.3` / `2.8.3`（版本分支）+ `2.25.2`（历史分支）。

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
- `README.md` — 英文主入口（`## 1.` 上方 `[中文版](README_CN.md)`）；`README_CN.md` — 中文十节版（顶部 `[English](README.md)`），两版同口径；`README_MX.md` — 源树自带 README 原样保留
- `mars/` — 移植新增统一目录（规范 §6A 17 条）：
  - `README.md`（目录总说明与维护技能）/ `QUICK_START.md`（详细编译/验证/运行）/ `ENV.md`（真机环境快照）
  - `PERF.md`（性能基准与平台特性优化台账）/ `benchmarks/`（基准脚本 + `data/` + `cross_raw/` 原始数据）
   - `PROMPT.md`（完整提示词）/ `DEPS.md`（依赖单一事实源，替代 requirements.txt）
  - `docs/`（`README.md` 索引、`PORT-HISTORY.md`、`KNOWN-ISSUES.md`、`PORT-DIFF.md`、`UPSTREAM-TRACK.md`）
  - `reports/`（覆盖率清单 `ops-coverage.md`/`api-coverage.md` + 专项测试/对比报告 + `charts/` SVG/PNG）
  - `ops/`（算子测试报告与清单入口）/ `samples/`（Demo 案例：`dense-fwd-bwd/` 含入口、结果、README）
  - `tests/`（可复现测试代码）/ `scripts/install_deps.sh`（离线感知依赖安装）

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

> 性能缺陷（FA2 反向 s=8192/d=128/non-causal 梯度错误）**已修复**（一行 host dispatch 补丁，见 §6.1）；
> 修复只影响该已损形状，其余形状逐位不变。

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

### 6.0 测试覆盖明细与报告索引

- **覆盖率清单**：算子 10/14（71%）见 `mars/reports/ops-coverage.md`，函数 API 8/8（100%）见
  `mars/reports/api-coverage.md`（四态：支持/不支持含原因，无「初判不支持」挂起项）。
- **可复现测试代码**：`mars/tests/`（`verify_grads.py` 12 项梯度门禁、`test_fa_subs.py` 50 项子包冒烟、
  `verify_gtype4.py`、`check_bwd_cfg1.py`、`spot_bench.py`）。
- **专项报告**：`mars/reports/FA2_FWD_DISPATCH_TUNING.md`（dispatch+grid 调优全过程）、
  `FA2_METRICS_AND_STARTUP.md`（官方同款 fwd+bwd 统计图、FA2-Mars vs A100/H100 三方对比、FA2 2.8.3 启动优化 570.6→1.57 ms）、`FA2_283_TUNING.md`（本 2.8.3 主线 host 调优与启动优化：77.5→110.9/103.8 TFLOPS 均值、141.1 峰值、首次调用 2.10 ms、12/12 PASS，当前综合均值最优）、`FA2_FAMILY_COMPARISON.md`（FA2 家族对比：本仓 2.6.3 调优 / 2.8.3 移植 / 厂商原生 wheel / torch SDPA，图表 `charts/fa2_family_*`）、`FA2_VS_NATIVE_REPORT.md`、
  `PERFORMANCE.md`（2026-12-22 原始全网格报告）、`CROSS_IMPL_ATTENTION_BENCH_MARS.md`。
- **台账与快速上手**：`mars/PERF.md`（优化台账与回退条件）、`mars/QUICK_START.md`、`mars/ENV.md`、
  `mars/docs/`（PORT-HISTORY / KNOWN-ISSUES / PORT-DIFF / UPSTREAM-TRACK）。

## 6.1 性能基准（2026-12-22 起，调优后最新基线见 `mars/PERF.md`）

全网格同上游 `bench_sm90.py` 口径：head_dim 64/128、hidden 2048（heads=2048/d）、seqlen 512–16384、batch=16384/seqlen、causal 开/关、fp16/bf16；fwd TFLOPS = 4·b·s²·heads·d / t（causal 折半），fwd+bwd = 3.5×fwd。

- **FA2 前向与原生 SDPA 持平**：48 个形状点差值 -3.1 ~ +1.0 TFLOPS（均值 -0.56）。
- **FA2 峰值（m64n64 旧默认）**：d=128 non-causal 102.3 TFLOPS（fp16，s=16384）、causal 102.5；d=64 93.9。fp16 与 bf16 差异 <3%。
- **前向 dispatch 调优（2026-12-24，新默认 cfg1 = m128n64 4w）**：host dispatch 新增 `fwd_cfg_selector`（`MHA_FWD_CFG` 可覆盖），对 hdim64/128 全部已编译 config 做 24 形状点扫描（108 测点，fp32 对拍 ≤1.3e-3 全通过）：**d=128 non-causal 峰值 102.3 → 140.3（+38%）、causal 102.5 → 140.9；d=64 93.9 → 110.8（+18%）**。cfg1 在 24 个形状点中 22 个最优。已追平/略超厂商 FA3 二进制（136），接近 HCFLASH 库（145）。反向 12/12 PASS 无回归。详见 `mars/reports/FA2_FWD_DISPATCH_TUNING.md`，数据 `mars/benchmarks/data/fa2_cfg_sweep.jsonl`。
- **FA3（厂商预编译二进制 `flash_attn_3_cuda.so`）**：d=128 non-causal 136.0 TFLOPS（+33% vs FA2）；d=64 显著更慢（40–102，比 FA2 低 10–50%），其 kernel trait 选择对 d=64 非最优。
- **fwd+bwd**：d=64 约 43–85 TFLOPS；d=128 causal 约 47–105 TFLOPS。
- **grid layout 调优（2026-12-24，默认 block_type=4）**：`MHA_DEBUG_FWD_GTYPE` 0..5 扫描 24 形状点，**block_type=4 平均 111.2 TFLOPS vs 原默认 5 的 101.9**（causal 收益最大：d=128 c1 S1024 79.3→101.9、S2048 103.3→120.3）。fwd 默认（hdim 64/128）已改 4；g4 下 24/24 对拍 PASS，反向 12/12 PASS。
- **与厂商 HCFLASH 对齐（同进程受控对拍，24 点）**：d=128 **均值比 1.001×（已对齐）**、d=64 **1.125×（领先）**；峰值 140.9 vs 143.8。vs 原生 SDPA 均值 1.14×（24/24 全胜）；vs 厂商 FA3 二进制 1.39×。详见 `mars/reports/FA2_VS_NATIVE_REPORT.md`、`mars/benchmarks/data/fa2_vs_hcflash_controlled.txt`。
- **反向 dispatch 调优（2026-12-24，默认 cfg1）**：`MHA_BWD_CFG` 可选；d=128 默认改为 m32n128 8w（原 m32n64）、d=64 改为 m16n128（原 m64n64）。fwdbwd 实测提升：d=128 c0 S4096 85.1→115.4（+36%）、S8192 95.1→116.7、S16384 92.9→126.0；d=64 c0 S4096 75.6→84.9（+12%）。梯度 vs cfg0 逐位 ≤1.2e-4，`verify_grads.py` 12/12 PASS。split-KV 前向 selector 未做（htcore1000 splitkv kernel 全 config 触发 Xnack/ATU trap，属已知缺口，已回退）。
- **缺陷（已定位并修复）**：FA2 反向在 **s=8192、d=128、non-causal** 下梯度错误（fp16/bf16 均：q 误差 0.72、k/v 误差 ~1.0，部分 non-finite），6 次稳定复现；其余形状（4096–16384、causal）反向误差 ≈3e-4（fp16）/2.3e-3（bf16）。该形状的 fwd+bwd 性能数字无效。
- **根因（Mars 移植 dispatch 层，非上游 bug）**：`flash_launch_parameter.cpp::flash_bwd_compute_launch_parameter<htcore1000>` 对 `seqlen_q==seqlen_k==8192 && d==128` **无条件**置 `is_balance=true`（不区分 causal），随后 `run_flash_bwd_seqk_parallel` 把 grid 折半（`num_n_block/2` 个 CTA）；但 kernel 的 paired-n-block 路径由模板 `BALANCE_SWITCH((!Is_deterministic && Is_causal), ...)` 门控——**non-causal 时 `IsBalance=false`，每 CTA 只处理一个 n-block**，于是 n-block 后半段 `[N/2, N)` 从未被计算：dk/dv 后半未写入（未初始化 → 垃圾/non-finite），dq 丢失一半原子贡献（相对误差 √0.5≈0.71）。causal 正常（配对生效）、其他 seqlen/dim 正常（无 override）、fp16 溢出而 bf16 保持有限、非确定性——全部得到解释。`flash_bwd96_work_balance` 仅对 `headdim==96` 返回 true，故 d=128 的 `is_balance=true` 完全来自该 override。
- **修复（一行 host 补丁，`csrc/flash_attn/flash_run/flash_launch_parameter.cpp`）**：给 override 加 `&& params.is_causal` 门控（balance 配对是 causal 的负载均衡优化；non-causal 的 n-block 本就均匀）。**只影响已损的 non-causal s=8192/d=128 形状**（改为全 grid，行为等同已验证正确的 s=4096 non-causal）；causal s=8192 及其余所有形状逐位不变。纯 host 静态库改动，**无需重编 kernel**。
- **验证状态：真机 A/B 通过。** 同一 2.7.4.post1 wheel 谱系的未修复构建为 **7/12 PASS**，5 个失败项全部属于 s=8192/d=128/non-causal（含 varlen `[8192]`）；应用修复并只重编 host dispatch 后为 **12/12 PASS**。覆盖 bug 形状 fp16+bf16、causal、s=4096/16384、d=64、b=2/h=16、varlen `[8192]` 与混合长度；修复后的失败形状重跑结果一致，非确定性消失。
- 完整数据与分析：`mars/reports/PERFORMANCE.md`（含与上游 H100/A100 的口径对照）、
  `mars/reports/charts/fa2_fa3_mars_benchmark.svg`；跨实现分析图表（SVG）见
  `mars/reports/charts/`（attn_forward_vs_seqlen / attn_peak_comparison /
  fa3_versions_comparison，生成脚本在维护工作区；本仓原始数据源 `mars/benchmarks/data/cross_parsed.json`）。

## 7. 相关技能

- `mars-hpcc-convert`：边界感知迁移 CLI（scan/apply/verify）+ 本包迁移案例（`references/flash-attention-mars-case.md`）。
- `mars-hpcc-vllm`：权威规则表（`references/rules.json`）与迁移管线。
- `mars-hpcc-offline-build`：离线真卡机 venv 编译运行 runbook（本包真卡构建/测试遵循该技能）。

## 8. 四子包独立 wheel（csrc/fused_dense_lib、csrc/xentropy、csrc/layer_norm、csrc/rotary）

`csrc/` 下四个子包各自带独立 `setup.py`，可单独构建为 wheel（纯源码构建，不依赖主包 `make kernel` 步骤）：

| 子包目录 | wheel（真机产物，cp312） | 版本来源 |
| --- | --- | --- |
| `csrc/fused_dense_lib` | `fused_dense_lib-2.8.3+mars3.10.2.6torch2.13` | 读 `flash_attn/__init__.py`（2.8.3） |
| `csrc/xentropy` | `xentropy_cuda_lib-0.1+mars3.10.2.6torch2.13` | 硬编码 0.1 |
| `csrc/layer_norm` | `dropout_layer_norm-0.1+mars3.10.2.6torch2.13` | 硬编码 0.1 |
| `csrc/rotary` | `rotary_emb-0.1+mars3.10.2.6torch2.13` | 硬编码 0.1 |

### 8.1 构建（cu-bridge 环境）

```bash
export CUDA_HOME=$HOME/fa-cudir HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export MAX_JOBS=16
export PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc
export CORE_MODULE_HPCC_VERSION=3.10.2.6   # 产出版本后缀 +mars<SDK 版本>
cd csrc/<子包> && python setup.py bdist_wheel -d <输出目录>
```

注意：

- 需整棵树就位：`fused_dense_lib/setup.py` 读 `../../flash_attn/__init__.py` 取版本号。
- 四子包均为纯源码构建，无预编轮子下载步骤（无 FORCE_BUILD 类开关）；nvcc 专属 flag（`-gencode`/`--threads`/`--expt-relaxed-constexpr`/`--use_fast_math` 等）由 cu-bridge 包装器翻译，无需改动。
- PATH 中无 `ninja` 时 torch 回退串行 distutils 后端——`layer_norm` 有 57 个编译单元，差异显著（串行 ~40min+，ninja 并行 ~6min）；可从 ninja 轮子解出二进制置于 PATH 前。

### 8.2 Mars 栈适配（仅 fused_dense_lib 需要改动）

1. **hcBLAS 版本编码**：`hcblas.h` 的 `HCBLAS_VERSION = MAJOR*10+MINOR`（如 10），与 cuBLAS 的 `MAJOR*10000+…` 编码不可比；原 `#if CUBLAS_VERSION >= 11600` 会把整个 cublasLt 融合路径预处理掉，导致 `linear_act_forward` 恒失败。→ 改为 `#if defined(CUBLAS_VERSION)`（hcblasLt epilogue API 由 cu-bridge 提供，RELU/GELU(±BIAS/AUX) epilogue 实测可用）。
2. **`bias_act_linear_dgrad_bgrad`**：hcblasLt 的 `DGELU_BGRAD`/`DRELU_BGRAD` epilogue 在 Mars GPU 上返回错误结果（实测与 autograd max|diff|≈2.1，与形状无关）。→ 改为 ATen 实现：逐元素 `act'(pre_act)` → `at::mm(dz, weight)` → `dz.sum(0)`；relu 的 pre_act 位掩码布局实测为行主序 [B, out_features]、字节内 LSB-first。同时修正 pre_act 形状检查（上游误写 `in_features`，实际形状为 `[B, out_features]` / `[B, out_features/8]`），返回的 `d_bias` 形状为 `[out_features]`。
3. GELU epilogue 与 torch `F.gelu(..., approximate="tanh")` 一致（实测吻合）。

### 8.3 真卡冒烟验证（Mars GPU，fp16/bf16 vs torch 参考）

测试脚本 `tools/test_fa_subs.py`（`python test_fa_subs.py [子包 ...]`，缺省跑全部），50/50 全通过：

- **rotary_emb**：`apply_rotary` fwd/bwd(conj)：fp16 max|diff|≈1.6e-3，bf16≈7.8e-3，fp32≈4.8e-7。
- **xentropy_cuda_lib**：fwd(loss)/max_log_sum_exp/bwd，smoothing∈{0, 0.1}：fp32 loss diff≈1.9e-6，fp16 bwd diff≈2.4e-4，bf16 bwd diff≈1.9e-3。
- **dropout_layer_norm**：hidden=1024，fwd(±residual)/bwd(dx0, dgamma, dbeta)：fp16 fwd diff≈1.9e-3、dx0 diff≈9.8e-4；bf16 fwd diff≈1.6e-2、dx0 diff≈7.9e-3（dgamma/dbeta 为行方向和，按相对容差比对，差异与低精度舍入一致）。
- **fused_dense_lib**：relu/gelu(±bias) fwd、wgrad(±dbias)、dgrad+bgrad：fp16 fwd diff≈1.4e-3，wgrad 相对差≈2.6e-4(fp16)/2.1e-3(bf16，≈1 ulp)，dgrad diff≈7.1e-4。

### 8.4 已知限制

- hcblasLt 的 `DGELU_BGRAD`/`DRELU_BGRAD` epilogue 不可用（见 8.2.2，已用 ATen 路径绕过；该入口失去单 kernel 融合收益，数值已对齐 autograd）。
- `dropout_layer_norm` 仅预编译 hidden size ∈ {256, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 7168, 8192}，其它宽度需新增 kernel 文件并登记到 `setup.py` sources。
- 这 4 个子包不发独立仓库，属本仓库子包；wheel 版本线：fused_dense_lib 2.6.3，其余三个 0.1（均带 `+mars<SDK 版本>torch<主版本>` 后缀）。
- fp8 注意力需 htcore1600 系列硬件（htcore1000 不支持；FA2 无 fp8 kernel——传入 fp8 会被运行时门控拒绝，报错文案与参照实现一致）。

## 9. 已知限制 / 边界（调用方须知）

- **fp8 注意力不支持**（FA2 无 fp8 kernel；运行时报错门控）。fp8 需 htcore1600 系硬件。
- **head_dim > 256 不支持**（上游未实现）；kernel 预生成最大 head_dim 为 256。
- **split-KV 前向（FA2 `num_splits` 路径）当前不可用**：htcore1000 的 `flash_fwd_splitkv_kernel`
  在所有已编译 config 下触发 `Xnack Error/ATU Fault`，属平台 kernel 缺口（详见
  `mars/docs/KNOWN-ISSUES.md` §2）。kvcache 常规 decode（内部 num_splits=1）路径可用；
  需 split-KV 请用 `flash-attn-3-mars`（其 HCFLASH kvcache split-KV 已验证正常）。
- **FA2 前向 tuning 仅针对 htcore1000 的 hdim64/128 扫描调优**；htcore1500 与其他 head_dim 走原默认分支。
- **厂商预编译 FA3 二进制与本仓的关系**：仅作性能参照（本仓不依赖它）。本组合同伴仓
  `flash-attn-3-mars` 用 SDK HCFLASH 原生内核实现 FA3 公共 API。

### 审计与 runner 复现记录（AGENTS.md 承载，不写入 README）

| 日期 | 场景 | 结论 | 说明与处理 |
|---|---|---|---|
| 2026-12-24 | 推送前全树审计（`audit.sh` 含 README_CN.md） | PASS | 禁串/CI/运维/X 型号/README GPU 与 SDK 版本号检查均通过 |
| 2026-12-24 | 中英双版 README 整理 | 完成 | `README.md`（英文默认，`## 1.` 上方 `[中文版](README_CN.md)`）+ `README_CN.md`（顶部 `[English](README.md)`），两版十节同口径 |
| 2027-01-01 | 推送前全树审计（README 序号化与 Release 节对齐分支） | PASS | 禁串/CI/运维/X 型号/README GPU 与 SDK 版本号检查均通过；概述大段已序号化，Release 节按真实 tag 拓扑重写 |

- **Runner 真机复现记录（2026-12-24，Mars GPU，fa-venv）**：
  - `mars/tests/verify_grads.py`：rc=0，`12/12 PASS`；
  - `mars/tests/test_fa_subs.py`：须先安装四个子包 wheel（在 `fa-subs-pkgs` 隔离目录安装后 `PYTHONPATH` 运行），rc=0，`50 checks, 0 failed`；未装子包扩展时 rc=1（已在 README §6 写明前置安装步骤）；
  - `mars/samples/dense-fwd-bwd/run.py`：真机 PASS。

- **2026-12-25 指标与启动优化补充**：`mars/reports/FA2_METRICS_AND_STARTUP.md` + 图表 `fa2_mars_fwd_bwd_benchmark.{svg,png}` / `fa2_mars_vs_a100_h100.{svg,png}` / `fa2_283_startup_opt.{svg,png}`；
  2.8.3 首次调用 570.6 ms（custom_op 触发 `torch._dynamo` 懒加载）→ 关闭 custom_op 后 1.57 ms（363×），`verify_grads.py` 12/12 PASS，交错 A/B 稳态均值比 1.007–1.013×；
  补丁形态见本地 `fa2-upgrade-work/port-2.8.3/flash_attn/flash_attn_interface.py` 的 `_USE_CUSTOM_OPS` / `FLASH_ATTN_ENABLE_CUSTOM_OPS` 守卫。
- **2026-12-25 本线（2.8.3）调优**：移植 3 个 host 文件（`flash_fwd_dispatch_template.h` / `flash_bwd_dispatch_template.h` / `flash_launch_parameter.cpp`）+ `_USE_CUSTOM_OPS` 守卫到 `port-2.8.3`，增量 `make kernel && setup.py bdist_wheel`；验证 12/12 PASS、首次调用 2.10 ms、同轮交错 A/B 综合均值最优（1.049× / 1.058× 于厂商原生，1.092× / 1.146× 于 2.6.3 调优线）。详见 `mars/reports/FA2_283_TUNING.md`。
- **2026-12-25 同轮交错 A/B 复核**：按 `283→263→native→native→263→283` 两轮，调优后 **fa2-2.8.3 均值最优**（110.9 / 103.8 TFLOPS），为厂商原生的 1.049× / 1.058×、2.6.3 调优线的 1.092× / 1.146×；图表 `mars/reports/charts/fa2_283_vs_263_vs_native.{svg,png}`。详见 `mars/reports/FA2_283_TUNING.md` §4。
- **迁移完整性**：本分支为完整源码移植（442 个预生成 fwd/bwd kernel + `csrc/` 全量源码 + `tools/generator/` + `capi/` + 4 个 fa-subs 子包），与 2.6.3 线共用同一套 htcore device kernel，额外含 `_USE_CUSTOM_OPS` / `FLASH_ATTN_ENABLE_CUSTOM_OPS` 启动守卫。
