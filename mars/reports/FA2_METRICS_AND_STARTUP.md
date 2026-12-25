# FA2-Mars 官方口径指标与 2.8.3 启动优化

> 日期：2026-12-25。Mars GPU 真卡，fp16，上游 `bench_sm90.py` 口径。
> 前向+反向 FLOPs 按上游官方图约定：`fwd+bwd = 3.5 × forward`（bwd = 2.5×），与
> `flash2_a100_fwd_bwd_benchmark.png` / `flash2_h100_fwd_bwd_benchmark.png` 完全同口径。

## 1. FA2-Mars 官方风格统计图（fwd+bwd）

![FA2-Mars official-style forward+backward chart](charts/fa2_mars_fwd_bwd_benchmark.svg)

4 panel（d64/d128 × causal 0/1）× 6 个 seqlen（512–16384，batch=16384/seqlen），
与 Pytorch SDPA / FA2 native（厂商预编译 wheel）同场次对比。
FA2-Mars 峰值 **121.5 TFLOPS**（d=128 c0 S16384）、causal **119.7**、d=64 峰值 **88.8**。
数据：`mars/benchmarks/data/fa2_mars_fwdbwd.jsonl`、`fwdbwd_sdpa.jsonl`、`fwdbwd_fa2_native.jsonl`；
脚本：`mars/benchmarks/bench_fa2_fwdbwd.py`、`bench_fwdbwd_any.py`。

## 2. FA2-Mars vs A100 / H100 官方 FA2 对比图

![FA2-Mars vs A100 / H100](charts/fa2_mars_vs_a100_h100.svg)

A100 / H100 数字逐点取自上游官方图（`assets/flash2_a100_fwd_bwd_benchmark.png`、
`flash2_h100_fwd_bwd_benchmark.png`）的 FlashAttention-2（紫色柱）系列，转写表见
`mars/benchmarks/data/official_data.py`（来源 GitHub 上游公开图片）。

| 组 | 24 点峰值 TFLOPs/s | 相对 Mars | 说明 |
|---|---|---|---|
| H100 80GB SXM5（官方 FA2） | 338 | 2.78× | FP16 峰值 989 TFLOPS，异步 TMA/wgmma |
| A100 80GB SXM4（官方 FA2） | 203 | 1.67× | FP16 峰值 312 TFLOPS |
| **FA2-Mars（本仓调优后）** | **121.5** | 1.00× | 平台 MMA 循环峰值 239 TFLOPS（约 51%） |

- 按理论峰值归一化：FA2-Mars ≈ **51%** / A100 ≈ **65%** / H100 ≈ **34%**；受限于 Mars 无 Hopper
  TMA/wgmma 异步流水，绝对吞吐与 A100/H100 的差距主要在硬件代际，非算法层。
- 本仓调优前峰值 ~102 TFLOPS（前向），经 host dispatch + grid 调优后对齐厂商 HCFLASH 库（140+ 前向）。

## 3. FA2 2.8.3 启动性能优化

![FA2 2.8.3 startup optimization](charts/fa2_283_startup_opt.svg)

### 3.1 问题定位

FA2 2.8.3 移植入口以 `torch.__version__ >= "2.4.0"` 为条件启用 `torch.library.custom_op`
与 `register_fake`（用于 `torch.compile` 支持）。Mars torch 构建中，`custom_op` 首次调用会
懒加载整个 `torch._dynamo` → `torch._inductor.config`，而后者在该构建下缺少 `hpcc` 导出，
导致首次注意力调用耗时 **570.6 ms**（`dynamo preloaded: False → True` 实测确认）。

### 3.2 优化方案

在 `flash_attn/flash_attn_interface.py` 中把 5 处 `torch.__version__ >= "2.4.0"` 守卫统一改为
`_USE_CUSTOM_OPS = (torch.__version__ >= "2.4.0") and os.getenv("FLASH_ATTN_ENABLE_CUSTOM_OPS", "") in ("1","TRUE","true")`：
默认关闭 custom_op，`_wrapped_flash_attn_*` 回退到裸函数直调；需要 `torch.compile` 时设
`FLASH_ATTN_ENABLE_CUSTOM_OPS=1` 显式开启。该补丁已存在于本地 2.8.3 移植源码树
（`fa2-upgrade-work/port-2.8.3/flash_attn/flash_attn_interface.py`），本次同步到远端 py283 安装并验证。

### 3.3 实测结果（Mars GPU，独立冷进程）

| 构建 | 首次调用（ms） | 稳态调用（ms） | 梯度门禁 |
|---|---|---|---|
| FA2 2.8.3（优化前） | **570.6** | 0.043 | 12/12 PASS |
| **FA2 2.8.3（优化后）** | **1.57** | 0.071（噪声内） | **12/12 PASS** |
| FA2-Mars（2.6.3 调优主线） | 2.21 | 0.087 | 12/12 PASS |
| FA2 native（厂商 wheel） | 2.00 | 0.062 | 12/12 PASS |

- 首次调用 **570.6 → 1.57 ms（363×）**；`import torch` ≈2.1–2.2 s 为共同开销（torch 预载 flash_attn，
  故 `fa_import_ms=0.0`）。交错 A/B 两轮 24 形状点稳态前向均值比 **1.007× / 1.013×**（无回退）。
- 复现脚本：`mars/benchmarks/bench_startup2.py`（`python bench_startup2.py <impl> cold`）。

## 4. 复现

- `python mars/benchmarks/bench_fa2_fwdbwd.py <out.jsonl>`（fa-venv，需本仓调优的 flash_attn 已安装）
- `python mars/benchmarks/bench_fwdbwd_any.py sdpa|fa2_native <out.jsonl>`
- `python mars/benchmarks/gen_charts.py`（由 jsonl + official_data.py 生成全部图表）
