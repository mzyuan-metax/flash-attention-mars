# flash-attention-mars 安装与运行提示词

> 结构化提示词：环境检测 → 下载源码 → 编译 → 安装 → 运行 Demo。
> 仓库维护约定与真机细节见 [AGENTS.md](../../AGENTS.md)。

## 1. 环境检测

```bash
python3 --version                       # 需 ≥ 3.7
which htcc cmake ninja make             # HTHPCC 工具链 + 构建工具
ls /opt/hpcc/bin/cucc /opt/hpcc/tools/cu-bridge   # SDK 与 cu-bridge 编译链
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
free -g                                 # kernel 预编译为内存重型步骤，确认物理内存
```

## 2. 下载源码

```bash
git clone https://github.com/mzyuan-metax/flash-attention-mars.git
cd flash-attention-mars
```

## 3. 编译

```bash
# GPU kernel 预编译（内存重型；并行度按物理内存调整）
make kernel MHA_NUM_JOBS=<并行度>
# Python 扩展 + wheel
python3 setup.py bdist_wheel
```

完整环境变量（CUDA_HOME/HPCC_PATH/PATH/LD_LIBRARY_PATH 等）与实机注意事项见
[AGENTS.md](../../AGENTS.md) §4。

## 4. 安装

```bash
bash mars/scripts/install_deps.sh        # Python 依赖（离线感知：优先本地 wheelhouse）
python3 -m pip install --no-index dist/flash_attn-*.whl
```

## 5. 运行 Demo

```bash
python3 mars/tests/test_fa_subs.py       # 四子包冒烟（fused_dense/xentropy/layer_norm/rotary）50/50
python3 - <<'EOF'
import torch
from flash_attn import flash_attn_func
q = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda", requires_grad=True)
k = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda", requires_grad=True)
v = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda", requires_grad=True)
out = flash_attn_func(q, k, v, causal=True)
out.sum().backward()
print(out.shape, q.grad.shape)   # [1,128,8,64]
EOF
```

测试条件：Mars GPU 真卡 + HTHPCC SDK（htcc/cu-bridge 编译链）。
