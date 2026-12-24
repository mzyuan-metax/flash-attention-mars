# QUICK_START — flash-attention-mars 编译 / 验证 / 运行（详细）

> 根 `README.md` 的 Build / Verification / Run 三节只保留可直接复制的代码块；
> 完整环境、步骤、注意事项与排错方法见本文。环境快照见 [ENV.md](ENV.md)，
> 约束与踩坑见 [AGENTS.md](../AGENTS.md)，性能数据见 [PERF.md](PERF.md)。

## 0. 前置

- **硬件**：Mars GPU（至少 1 张空闲卡；测试前 `ht-smi` 查看 Process 段确认无外部负载，
  共享机器严禁抢卡，测试后释放自身进程）。
- **软件**：HTHPCC SDK（`/opt/hpcc`，含 `htcc`、`tools/cu-bridge`、`hcblas`/`hctlass`/`hcruntime`）、
  Mars 版 PyTorch（隔离 venv，如 `~/venv-fa`）、cmake / ninja / make / gcc。
- **内存**：全量 442 个 CUTLASS kernel 预编译为内存重型步骤，单编译单元峰值可达数 GB；
  全量编译建议物理内存 ≥ 32GB。

## 1. 编译

### 1.1 编译器包装目录（关键坑）

SDK 的 `cu-bridge/bin/gnu` 缺 `gnu_wrapper`、`bin/nvcc` 不存在（cu-bridge 真实命令是 `cucc`）。
创建包装目录 `$HOME/fa-cudir`：

```bash
mkdir -p $HOME/fa-cudir/bin
cat > $HOME/fa-cudir/bin/nvcc <<'SH'
#!/usr/bin/env bash
exec /opt/hpcc/tools/cu-bridge/bin/cucc "$@"
SH
cp $HOME/fa-cudir/bin/nvcc $HOME/fa-cudir/bin/gnu
chmod +x $HOME/fa-cudir/bin/nvcc $HOME/fa-cudir/bin/gnu
ln -sfn /opt/hpcc/tools/cu-bridge/include $HOME/fa-cudir/include
```

`setup.py` 中 `lib_dir = Path(CUDA_HOME).parent.parent / "lib"`，确保其解析目录指向
`/opt/hpcc/lib`（例如 `ln -sfn /opt/hpcc/lib $HOME/lib`），使 `libhcblas.so` 可被链接。

### 1.2 环境变量

```bash
export HPCC_PATH=/opt/hpcc
export CUCC_PATH=$HPCC_PATH/tools/cu-bridge
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export CUCC_CMAKE_ENTRY=2
export CUDA_HOME=$HOME/fa-cudir
export CUDA_PATH=$HOME/fa-cudir
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export PATH=$CUDA_HOME/bin:$HPCC_CLANG_PATH:$HPCC_PATH/bin:$CUCC_PATH/tools:$CUCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:${LD_LIBRARY_PATH:-}
```

### 1.3 主包构建

```bash
bash mars/scripts/install_deps.sh [wheelhouse目录]   # 安装 Python 依赖（离线感知）
make kernel MHA_NUM_JOBS=<并行度>                     # 全量 442 kernel；内存不足时用 MHA_NUM_JOBS=1
# 冒烟子集：make kernel HDIM=64 DTYPE=fp16 MHA_NUM_JOBS=2
python setup.py bdist_wheel                           # 产出 dist/flash_attn-*.whl
python -m pip install --no-index dist/flash_attn-*.whl
```

**只改 host dispatch（调优迭代最快路径）**：在已有 `build_kernel/` 产物上，仅重编 host
静态库并重打扩展即可（约 2 分钟，无需重编 442 kernel）：

```bash
cd build_kernel && make -j8 hcFlashAttnHostStatic && cd ..
python setup.py bdist_wheel
```

### 1.4 四个子包独立 wheel

`csrc/fused_dense_lib`、`csrc/xentropy`、`csrc/layer_norm`、`csrc/rotary` 各自带 `setup.py`，
纯源码构建（不依赖 `make kernel`）：

```bash
export MAX_JOBS=16 PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc CORE_MODULE_HPCC_VERSION=3.10.2.6
for sub in fused_dense_lib xentropy layer_norm rotary; do
  (cd csrc/$sub && python setup.py bdist_wheel -d ../../../dist-subs)
done
```

注意 PATH 中需有 `ninja`（缺失时 `layer_norm` 57 个编译单元回退串行，耗时 40min+ 对比并行 ~6min）。

## 2. 验证

在隔离 venv（已安装主包 wheel）中运行：

```bash
python mars/tests/verify_grads.py                  # 前/反向梯度对拍 12 项（含 s=8192/d=128 修复形状与 varlen）
python mars/tests/test_fa_subs.py                  # 四子包冒烟 50/50
python mars/tests/verify_gtype4.py                 # grid 布局下精度对拍
python mars/tests/check_bwd_cfg1.py                # 反向默认 config 梯度精度抽查
```

- 迁移源码命名残留可用 `mars-hpcc-convert` 的 `verify` 子命令复核（应为 0 残留）。
- 子集冒烟只编译了部分 kernel 时，`verify_grads.py` 中未编译的形状会报 kernel 缺失，
  需使用全量编译的 wheel 跑完整门禁。

## 3. 运行（Demo 与基准）

- 最小示例：`mars/samples/dense-fwd-bwd/run.py`（dense fwd + bwd，fp32 参考对拍）。
- 性能快速抽查：`python mars/tests/spot_bench.py`。
- 全网格与多实现对比：见 [benchmarks/README.md](benchmarks/README.md)。

## 4. 常见排错

| 现象 | 原因 | 处理 |
|---|---|---|
| `htcc` 编译卡死 | 无 GPU 时架构探测超时默认为无限 | 设 `HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3` |
| cmake 报 `nvcc` 不存在或仅通过探测 | cu-bridge `nvcc` 为 mock | 用 §1.1 包装目录使 `nvcc/gnu` 指向 `cucc` |
| 链接缺 `libhcblas.so` | `lib_dir` 随 `CUDA_HOME` 层级解析偏了 | 将解析到的 `lib` 软链到 `/opt/hpcc/lib` |
| kernel 编译 OOM / swap thrash | 并行度过高、单 TU 数 GB | 降 `MHA_NUM_JOBS=1` 或换大内存机器 |
| 反向 s=8192/d=128/non-causal 梯度错 | 旧构建缺 causal 门控补丁 | 确认已含 `flash_launch_parameter.cpp` 修复（本仓 main 已含） |
