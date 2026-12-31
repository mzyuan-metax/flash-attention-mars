# flash-attention-mars

[中文版](README_CN.md)

## 1. Overview

1. **Upstream project**: FlashAttention-2 is a fast, memory-efficient exact attention algorithm that uses IO-aware tiling and work partitioning for both training and inference.
2. **This repository**: its Mars HTHPCC (hpcc) source port — preserves the FlashAttention-2 algorithms and public API, and adapts the build and naming to the hpcc toolchain (`htcc` + `cu-bridge`).
3. **Tuning**: host-side dispatch and grid tuning, validated on real Mars GPUs (details in sections 2–3).
4. **Companion packages**: four fused-operator sub-packages (fused dense, cross-entropy, dropout+layernorm, rotary embedding) build into standalone wheels.

> Upstream: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) (BSD-3-Clause).
> The source tree's original README is preserved verbatim at [README_MX.md](README_MX.md).

### Version

| Branch / tag | Version | Status | Notes |
|---|---|---|---|
| `main` (tag `v2.8.3-optimized`) | 2.8.3 | Supported (active) | Full source port, pre-generated kernels, host dispatch + grid tuning, startup guard, 4 sub-packages |
| `2.6.3` | 2.6.3 | Supported (version branch) | Optimized 2.6.3 source port + host dispatch/grid tuning |
| `2.8.3` | 2.8.3 | Supported (version branch) | 2.8.3 source-port baseline; tuning iterations continue on `main` |
| `2.25.2` | 2.6.3 | Archive | Archived source-line branch (internal version 2.6.3), not updated with new tuning |

> Release identifiers (including the SDK version) live in [AGENTS.md](AGENTS.md) and tags; this section records upstream versions only and this README carries no SDK version number.

## 2. Features

**Supported** (verified on Mars GPU):
- Exact attention forward (causal / non-causal) and backward (`dq/dk/dv`), fp16 and bf16, `head_dim ≤ 256` (64 and 128 specially tuned).
- Varlen (`cu_seqlens`), KV-cache decode entry points, MQA/GQA, sliding window, ALiBi, softcap, deterministic backward, dropout.
- Pre-generated GPU kernel matrix (442 fwd/bwd kernel instantiations, static libraries, no runtime JIT) and C API (`capi/`).
- Host-side dispatch tuning enabled by default (fwd tile config + per-shape table + grid layout; bwd tile config), with env overrides (`MHA_FWD_CFG`, `MHA_BWD_CFG`, `MHA_DEBUG_FWD_GTYPE`) for tuning and rollback.
- Four standalone sub-package wheels: `fused_dense_lib`, `xentropy_cuda_lib`, `dropout_layer_norm`, `rotary_emb`.

**Unsupported / known limitations** (full lists and reasons: [ops-coverage.md](mars/reports/ops-coverage.md), [api-coverage.md](mars/reports/api-coverage.md), [KNOWN-ISSUES.md](mars/docs/KNOWN-ISSUES.md)):
- FP8 attention is not supported (FA2 has no fp8 kernel; gated at runtime with a matching error message).
- `head_dim > 256` is not implemented upstream.
- hcblasLt `DGELU_BGRAD` / `DRELU_BGRAD` epilogues are not used (wrong results on this platform; an ATen fallback is used instead, numerically aligned but without single-kernel fusion).
- `dropout_layer_norm` pre-builds a fixed set of hidden widths only.
- Split-KV forward on the FA2 `num_splits` path is not usable (the `splitkv` kernel triggers a platform `ATU Fault` in all configs). Standard KV-cache decode (`num_splits=1` internally) works.

## 3. Functionality

Core capabilities:
- Training-grade exact attention (`flash_attn_func` family) plus `varlen` and `with_kvcache` entry points.
- Four fused-operator sub-packages with standalone `setup.py` builds under `csrc/`.
- Pre-compiled kernel static libraries and C API.

**Test coverage** (only categories applicable to this operator library are listed; per-item data in [AGENTS.md](AGENTS.md) and [ops/REPORT.md](mars/ops/REPORT.md)):

| Category | Coverage | List |
|---|---|---|
| Operators | 10/14 (71%) | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function APIs | 8/8 (100%) | [api-coverage.md](mars/reports/api-coverage.md) |

Gradient regression gate (`verify_grads.py`): 12/12 PASS; sub-package smoke suite (`test_fa_subs.py`): 50/50 PASS.

**Performance** — FlashAttention-2 family comparison (Mars GPU, fp16, upstream grid: head_dim 64/128, hidden=2048, seqlen 512–16384, causal on/off — 24 shapes; warmup 3 + median of 10). This section compares FA2-family implementations and torch native SDPA only:

| Implementation | Peak TFLOPS | Mean TFLOPS (24 shapes) | Note |
|---|---|---|---|
| **FA2 2.8.3 tuned (`main`)** | **141.1** | **110.9** | Best overall mean (interleaved same-round A/B) |
| FA2 native (vendor wheel) | 145.9 | 108.7 | Highest single-point peak on long sequences; 2.8.3 is 1.049× faster on mean |
| FA2 2.6.3 tuned (`2.6.3` branch) | 135.9 | 102.2 | 2.8.3 is 1.092× faster on mean |
| Torch native (SDPA) | 134.8 | 90.9 | — |
| FA2 2.8.3 untuned (historical) | 98.6 | 77.5 | Before host dispatch/grid tuning |

Key points:
1. **The tuned 2.8.3 line (`main`) currently has the best overall mean** (110.9 TFLOPS, peak 141.1) in interleaved same-round A/B — +4.9% over the vendor wheel and +9.2% over the 2.6.3 tuned line. Host tuning is the decisive factor, not the upstream version number alone: untuned 2.8.3 was the slowest (77.5 mean); porting the host dispatch/grid tuning plus the default-off `custom_op` guard closes the gap, with a 2.10 ms first call and 12/12 PASS.
2. Full 24-shape tables, per-shape data, charts and reproduction scripts: [FA2_FAMILY_COMPARISON.md](mars/reports/FA2_FAMILY_COMPARISON.md), [FA2_283_TUNING.md](mars/reports/FA2_283_TUNING.md) and [mars/PERF.md](mars/PERF.md).

![FA2 forward + backward speed (official layout)](mars/reports/charts/fa2_mars_fwd_bwd_benchmark.svg)

![FA2 2.8.3 vs 2.6.3 vs native](mars/reports/charts/fa2_283_vs_263_vs_native.svg)

## 4. Prompt

Copy the prompt below to an AI agent (full version and constraints: [mars/PROMPT.md](mars/PROMPT.md)):

```text
在 Mars HTHPCC 真机环境安装并验证 flash-attention-mars，按序执行、每步报告结果、失败即止：
1. 检测运行环境：确认 Mars GPU 空闲（ht-smi）且 /opt/hpcc SDK 在位（htcc / cu-bridge / hcblas）；
2. 下载源码：git clone https://github.com/mzyuan-metax/flash-attention-mars.git；
3. 编译：先建 cu-bridge 包装目录（nvcc/gnu → cucc），再 make kernel MHA_NUM_JOBS=<并行度> && python setup.py bdist_wheel（全量 442 kernel，建议内存 ≥32GB）；
4. 安装：python -m pip install --no-index dist/flash_attn-*.whl；
5. 运行 Demo 并验证：python mars/samples/dense-fwd-bwd/run.py，随后 python mars/tests/verify_grads.py（应 12/12 PASS）。
```

## 5. Build

```bash
bash mars/scripts/install_deps.sh        # Python dependencies (offline-aware)
make kernel MHA_NUM_JOBS=8               # all 442 kernels (≥32GB RAM; use MHA_NUM_JOBS=1 on small memory)
python setup.py bdist_wheel              # dist/flash_attn-*.whl
python -m pip install --no-index dist/flash_attn-*.whl
```

> A cu-bridge compiler-wrapper directory and the full environment variables are required — see [mars/QUICK_START.md](mars/QUICK_START.md) §1; dependencies in section 8.

## 6. Verification

```bash
python mars/tests/verify_grads.py        # fwd/bwd gradient gate, 12/12
python mars/tests/test_fa_subs.py        # 4 sub-package smoke, 50/50 (install sub-package wheels first)
python mars/tests/verify_gtype4.py       # grid-layout accuracy parity
python mars/tests/check_bwd_cfg1.py      # bwd default-config gradient spot check
```

> Detailed conditions and usage: [mars/QUICK_START.md](mars/QUICK_START.md) §2; per-item lists in [mars/docs/](mars/docs/).

## 7. Run (Demo)

```bash
python mars/samples/dense-fwd-bwd/run.py   # dense fwd + bwd, checked against an fp32 reference
```

> Demo cases: [mars/samples/](mars/samples/); detailed run notes: [mars/QUICK_START.md](mars/QUICK_START.md) §3.

## 8. Requirements

**Hardware**: Mars GPU (≥1 idle card; ≥32GB system RAM recommended for the full kernel pre-compile).

**Software**: HTHPCC SDK ≥ 3.10.2.6 (minimum constraint; the exact build version is recorded in [AGENTS.md](AGENTS.md)); Mars-build PyTorch (`torch.cuda` maps to hc_runtime — PyPI torch is not a drop-in); gcc/g++, cmake, ninja, make.

**Key dependencies** (exact versions in the dependency file; install via `mars/scripts/install_deps.sh`):

| Dependency | Version | Notes |
|---|---|---|
| torch (Mars build) | 2.13 | `torch.cuda` → hc_runtime; isolated venv recommended |
| einops | — | tensor reshaping |
| packaging / PyYAML | — | build-time |
| ninja | — | parallel build backend (serial fallback if absent) |

Dependency file: [mars/DEPS.md](mars/DEPS.md) (C++/Python hybrid project).

## 9. Release Status

Each version line is published under its tag; see the [Releases](../../releases) page. Latest release: `v2.8.3-optimized`.

1. `v2.6.3` — initial release; ships prebuilt wheels as attachments (main package + 4 sub-package wheels).
2. `v2.6.3-optimized` — tuned 2.6.3 line; published in source form (0 attachments; the tag carries the line).
3. `v2.8.3-optimized` — current default baseline (tuned 2.8.3 line, `main`); published in source form (0 attachments). Latest release.

License and citation: see [LICENSE](LICENSE) (BSD-3-Clause); if this work helps your research, please cite the original FlashAttention-2 publication.

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
