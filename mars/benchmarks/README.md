# benchmarks/ — 性能基准脚本与原始数据

> 所有脚本在 Mars GPU 真机上运行。运行前设置 `LD_LIBRARY_PATH`（见 `../ENV.md` §4.2）并
> 用 `CUDA_VISIBLE_DEVICES` 指定空闲卡（先 `ht-smi` 确认无外部负载）。

## 脚本清单

| 脚本 | 用途 | 典型用法 |
|---|---|---|
| `fa_full_bench.py` | FA2/SDPA 全网格（fp16/bf16 × fwd/fwdbwd，48 点/模式） | `python mars/benchmarks/fa_full_bench.py fa2_fwd` |
| `fa3_mars_bench.py` | FA3 API 全网格前向 | `python mars/benchmarks/fa3_mars_bench.py` |
| `bench4_impls.py` | 五实现 24 点对比（`--impl fa2\|sdpa\|fa3hc\|fa3vendor`） | `python mars/benchmarks/bench4_impls.py --impl fa2 --out out.jsonl` |
| `cmp_fa2_vs_native.py` | FA2 / SDPA / FA3 24 点对比 | `python mars/benchmarks/cmp_fa2_vs_native.py --impl fa2 --out out.jsonl` |
| `bench_fa2_cfg_grid.py` + `bench_fa2_cfg_one.py` | `MHA_FWD_CFG` 前向 config 网格扫描（驱动按 cfg 起子进程） | `python mars/benchmarks/bench_fa2_cfg_grid.py` |
| `bench_fa2_bwd_cfg.py` | `MHA_BWD_CFG` 反向 fwdbwd 对比（按环境变量跑两次） | `MHA_BWD_CFG=0 python mars/benchmarks/bench_fa2_bwd_cfg.py` |
| `hcflash_vs_fa2_controlled.py` | 同进程交替 FA2 vs HCFLASH 受控对拍 | 在同时装了 `flash_attn` 与 `flash_attn_3` 的 venv 中运行 |
| `hcflash_vs_fa2_outliers.py` | 边界形状多轮复测 | 同上 |
| `sweep_gtype2.py` | grid layout（`MHA_DEBUG_FWD_GTYPE`）扫描 | `MHA_DEBUG_FWD_GTYPE=4 python mars/benchmarks/sweep_gtype2.py` |
| `cross_impl_bench.py` | 7 实现跨栈对比（native/triton/tilelang/fa2/fa3 等） | `python mars/benchmarks/cross_impl_bench.py native` |

## 环境变量约定

- `FA2_SRC`：本仓源码目录（用于从源码树 import `flash_attn`，可选；不设则用已安装包）。
- `TILELANG_SRC`：tilelang 示例目录（仅 `cross_impl_bench.py` 的 tilelang 分支用）。
- `MHA_FWD_CFG`（默认 table 选 cfg1/cfg2）、`MHA_BWD_CFG`（默认 1）、
  `MHA_DEBUG_FWD_GTYPE`（默认 4，hdim 64/128）——调优开关，运行期读取。

## 原始数据与报告对应

| 数据文件 | 对应报告 |
|---|---|
| `data/fa2_cfg_sweep.jsonl`（108 点）、`data/fa2_tuning_table.json` | `../reports/FA2_FWD_DISPATCH_TUNING.md` |
| `data/gtype_sweep.jsonl` | `../reports/FA2_FWD_DISPATCH_TUNING.md` §4.3（grid 布局） |
| `data/cmp_fa2_native.jsonl`、`data/cmp_fa3.jsonl` | `../reports/FA2_VS_NATIVE_REPORT.md` |
| `data/fa2_vs_hcflash_controlled.txt` | `../reports/FA2_VS_NATIVE_REPORT.md`（受控对拍） |
| `data/bench4_impls.jsonl`、`data/b4_fa3self.jsonl` | `../reports/FA2_FA3_5WAY_REPORT.md` |
| `cross_raw/*.log`、`data/cross_parsed.json` | `../reports/CROSS_IMPL_ATTENTION_BENCH_MARS.md` |
| `data/hcflash_bench.out`、`data/bench_310.out`、`data/fa3_mars_parsed.json` | HCFLASH / v3.1.0 / FA3 全网格原始输出 |
