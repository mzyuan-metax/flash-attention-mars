# flash-attention-mars

[中文版](README_CN.md)

## 1. Overview

FlashAttention-2 is a fast, memory-efficient exact attention algorithm that uses IO-aware tiling and work partitioning for both training and inference. This repository is its Mars HTHPCC (hpcc) source port: it preserves the FlashAttention-2 algorithms and public API, adapts the build and naming to the hpcc toolchain (`htcc` + `cu-bridge`), and adds host-side dispatch and grid tuning validated on real Mars GPUs. Four companion fused-operator packages (fused dense, cross-entropy, dropout+layernorm, rotary embedding) are included and build into standalone wheels.

> Upstream: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) (BSD-3-Clause).
> The source tree's original README is preserved verbatim at [README_MX.md](README_MX.md).

### Version

| Branch / tag | Version | Status | Notes |
|---|---|---|---|
| `main` (tag `v2.8.3`) | 2.8.3 | Supported (active) | Full source port, pre-generated kernels, host dispatch + grid tuning, startup guard, 4 sub-packages |
| `2.6.3` | 2.6.3 | Supported (version branch) | Optimized 2.6.3 source port + host dispatch/grid tuning |
| `2.25.2` | 2.6.3 | Archive | Archived source-line branch (internal version 2.6.3), not updated with new tuning |

> Release identifiers (including the SDK version) live in [AGENTS.md](AGENTS.md) and tags; this section records upstream versions only and this README carries no SDK version number. An upstream 2.8.3 port build was also evaluated (see the 2.8.3 comparison below) and is not the default branch baseline.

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
- Fused operator sub-packages with standalone `setup.py` builds under `csrc/`.
- Pre-compiled kernel static libraries and C API.

**Test coverage** (only categories applicable to this operator library are listed; per-item data in [AGENTS.md](AGENTS.md) and [ops/REPORT.md](mars/ops/REPORT.md)):

| Category | Coverage | List |
|---|---|---|
| Operators | 10/14 (71%) | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function APIs | 8/8 (100%) | [api-coverage.md](mars/reports/api-coverage.md) |

Gradient regression gate (`verify_grads.py`): 12/12 PASS; sub-package smoke suite (`test_fa_subs.py`): 50/50 PASS.

**Performance — FlashAttention-2 family comparison** (Mars GPU, fp16, upstream grid: head_dim 64/128, hidden=2048, seqlen 512–16384, batch=16384/seqlen, causal on/off — 24 shapes; warmup 3 + median of 10):

Compared objects (this section compares **FA2-family implementations and torch native SDPA only**):
- **FA2-Mars (tuned)** — this repository's `main` build (2.6.3 baseline + host dispatch and grid tuning).
- **FA2 2.8.3 (port build)** — upstream 2.8.3 source ported and compiled on the same platform.
- **FA2 native** — vendor prebuilt `flash_attn` wheel (statically embeds the vendor kernel scheduler / tuning table).
- **Torch native** — `torch.nn.functional.scaled_dot_product_attention` in the Mars torch build.

| Implementation | Peak TFLOPS | Mean TFLOPS (24 shapes) | Note |
|---|---|---|---|
| **FA2 2.8.3 (version branch, tuned)** | **141.1** | **110.9** | Best overall mean (interleaved same-round A/B) |
| FA2 native (vendor wheel) | 145.9 | 108.7 | Highest peak on long sequences; 2.8.3 is 1.049× faster on mean |
| FA2-Mars 2.6.3 (this `main` line, tuned) | 135.9 | 102.2 | 2.8.3 is 1.092× faster on mean |
| Torch native (SDPA) | 134.8 | 90.9 | — |
| FA2 2.8.3 (untuned port, historical) | 98.6 | 77.5 | Before host dispatch/grid tuning |

Selected shape points (forward TFLOPS):

| head_dim | causal | S | FA2-Mars (tuned) | FA2 2.8.3 | FA2 native | Torch native |
|---|---|---|---|---|---|---|
| 64 | 0 | 2048 | **99.6** | 80.2 | 91.9 | 91.3 |
| 64 | 0 | 16384 | **110.6** | 90.9 | **110.6** | 109.8 |
| 128 | 0 | 1024 | **105.0** | 75.4 | 97.5 | 85.6 |
| 128 | 0 | 8192 | **136.3** | 95.1 | 130.6 | 126.8 |
| 128 | 1 | 2048 | **101.0** | 75.4 | 100.8 | 79.1 |
| 128 | 1 | 16384 | **135.0** | 96.2 | 134.4 | 128.4 |

Why this matters:
1. **The tuned `2.8.3` branch currently has the best overall mean** (**110.9 TFLOPS**, peak 141.1) in interleaved same-round A/B — **+4.9% over FA2 native** and **+9.2% over this `main` 2.6.3 line** (round 2: +5.8% / +14.6%). FA2 native still has a slightly higher single-point peak (145.9 on long sequences) thanks to its embedded vendor `hcKernelScheduler`.
2. **Host tuning is the decisive factor, not upstream version alone**: untuned 2.8.3 was the slowest (77.5 mean). Porting our host dispatch/grid tuning + default-off `custom_op` guard closes the gap and pushes 2.8.3 ahead, with **2.10 ms first call** and **12/12 PASS** ([FA2_283_TUNING.md](mars/reports/FA2_283_TUNING.md)). `main` now tracks the tuned 2.8.3 line as the default baseline; `2.6.3` remains available as the optimized 2.6.3 version branch.

Full 24-shape table, per-shape data and reproduction script: [FA2_FAMILY_COMPARISON.md](mars/reports/FA2_FAMILY_COMPARISON.md) and [mars/PERF.md](mars/PERF.md).

**Forward + backward — official upstream chart layout** (`fwd+bwd = 3.5 × forward`, upstream `bench_sm90.py` convention):

![FA2-Mars forward + backward speed (official layout)](mars/reports/charts/fa2_mars_fwd_bwd_benchmark.svg)

![FA2 2.8.3 vs 2.6.3 vs native](mars/reports/charts/fa2_283_vs_263_vs_native.svg)

