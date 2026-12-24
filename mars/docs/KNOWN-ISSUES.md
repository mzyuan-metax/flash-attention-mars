# KNOWN-ISSUES — flash-attention-mars 已知问题与规避

> 与「不支持项」（能力缺口，见 `../reports/ops-coverage.md` 与根 README §2）分开。
> 状态：待深挖 / 已规避 / 已修复（转支持）。GPU 泛称 Mars GPU。

### 1. 反向 s=8192/d=128/non-causal 梯度错误【已修复】
- **现象**：fp16/bf16 均出现 dq 误差 ~0.72、dk/dv 垃圾或 non-finite；fwd 正常，其余形状正常。
- **根因**：`csrc/flash_attn/flash_run/flash_launch_parameter.cpp` 对 s=8192/d=128 **无条件**
  置 `is_balance=true` 使 grid 折半，但 kernel 配对路径仅在 causal 时实例化（`IsBalance=false`），
  导致 n-block 后半段 `[N/2, N)` 未计算。属本移植 dispatch 层缺陷，**非上游 bug**。
- **规避/修复**：override 加 `&& params.is_causal` 门控（commit `d7058cf`，纯 host 改动）。
- **影响版本**：修复前构建。**是否上游缺陷**：否。**状态**：已修复（7/12 → 12/12 PASS）。

### 2. split-KV 前向 kernel 触发 Xnack/ATU trap【已规避（不用该路径）】
- **现象**：`flash_fwd_splitkv_kernel` 在 htcore1000 上以任意已编译 config（含 m64n64 默认）运行均触发
  `Xnack Error/ATU Fault (0x8)`，报 illegal memory access。
- **根因**：kernel/平台层缺陷（SDK HCFLASH 库的 splitkv 在 kvcache 路径无此 trap，可作对照）。
- **规避**：常规 FA2 `flash_attn_func` 不使用 split-KV（内部 num_splits=1）；`num_splits` 调度面
  当前不可用；不要为 split-KV 增加新 dispatch selector（已回退）。需要 split-KV 时用
  `flash-attn-3-mars`（kvcache 路径已验证正常）。
- **影响版本**：全部。**是否上游缺陷**：平台 kernel 层。**状态**：待深挖（selector 已规避/回退）。

### 3. hcblasLt `DGELU_BGRAD` / `DRELU_BGRAD` epilogue 数值错误【已规避】
- **现象**：`bias_act_linear_dgrad_bgrad` 走 hcblasLt 融合 epilogue 时与 autograd 差 ~2.1。
- **根因**：SDK hcblasLt 该 epilogue 在平台数值实现有误（另 pre_act 形状校验上游误写 `in_features`）。
- **规避**：改为 ATen 实现（`act'(pre_act)` → `mm` → `sum(0)`）并修正 pre_act 形状检查；
  数值已对齐，但该入口失去单 kernel 融合收益。
- **影响版本**：子包 `fused_dense_lib`。**是否上游缺陷**：SDK 库。**状态**：已规避。

### 4. htcc 无 GPU 时架构探测挂起【已规避】
- **现象**：无 GPU 环境下 `htcc` 探测 native 架构无限挂起。
- **规避**：`export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3`。**是否上游缺陷**：工具链行为。**状态**：已规避。

### 5. cu-bridge 缺 `nvcc` / `gnu` 包装器【已规避】
- **现象**：`cu-bridge/bin/nvcc` 不存在或为 mock，`bin/gnu` 缺 `gnu_wrapper`。
- **规避**：用 `$HOME/fa-cudir/bin/{nvcc,gnu}` 脚本包装指向 `cucc`（见 `../QUICK_START.md` §1.1）。
- **状态**：已规避。

### 6. `lib_dir` 解析导致 `libhcblas.so` 链接失败【已规避】
- **现象**：`setup.py` 用 `Path(CUDA_HOME).parent.parent / "lib"` 推导库目录。
- **规避**：确保推导出的 `lib` 指向 `/opt/hpcc/lib`（如 `ln -s /opt/hpcc/lib $HOME/lib`）。
- **状态**：已规避。

### 7. 全量 kernel 编译内存颠簸 / OOM【已规避】
- **现象**：并行度 ≥3 时单 TU 数 GB 峰值导致 swap thrash、进程 D 态。
- **规避**：`MHA_NUM_JOBS=1` 或匹配内存的并行度；全量编译用 ≥32GB（推荐更多）机器。
- **状态**：已规避。
