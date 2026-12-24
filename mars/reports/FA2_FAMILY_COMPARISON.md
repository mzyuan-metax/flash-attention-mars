# FA2 on Mars GPU — Performance Comparison Report (FA2 family only)

> Date: 2026-12-24. Measured on an idle Mars GPU, fp16, upstream `bench_sm90` grid:
> `head_dim` ∈ {64,128}, hidden=2048 (`heads=2048/d`), `seqlen` ∈ {512,1024,2048,4096,8192,16384},
> `batch=16384/seqlen`, causal on/off (24 shapes). Warmup 3 + median of 10 runs per point.
> Forward TFLOPS = `4·b·s²·heads·d / t` (causal FLOPs halved).
> **Scope**: this report covers the **FA2 family and torch native SDPA only**.

## Implementations compared

| Label | Package / binary | Notes |
|---|---|---|
| FA2-Mars (this repo, tuned) | This repository (`flash-attention-mars`, 2.6.3 baseline) | Host dispatch tuning defaults: forward config m128n64 4w (+ per-shape m128n128 at d=64 long S), grid layout `block_type=4`, bwd cfg1 |
| FA2 2.8.3 (port build) | Upstream 2.8.3 source ported & built on the same platform (py283 build) | Same `flash_attn_2_cuda` port architecture; no host tuning overrides applied beyond its stock dispatch |
| FA2 native (vendor wheel) | Prebuilt vendor `flash_attn` 2.6.3 wheel (`+mars...torch2.13`) | Statically embeds the vendor tuning/scheduler layer (`hcKernelScheduler` symbols present); peak ~136 TFLOPS |
| Torch native (SDPA) | `torch.nn.functional.scaled_dot_product_attention` in the Mars torch build | Framework built-in SDPA |

## Summary

| Implementation | Peak TFLOPS | Mean TFLOPS (24 shapes) | Mean ratio vs FA2-Mars |
|---|---|---|---|
| **FA2-Mars (this repo, tuned)** | **136.5** | **101.0** | 1.000× |
| FA2 native (vendor wheel) | 135.9 | 96.9 | FA2-Mars / native = **1.056×** |
| Torch native (SDPA) | 134.8 | 90.9 | FA2-Mars / SDPA = **1.129×** |
| FA2 2.8.3 (port build) | 98.6 | 77.5 | FA2-Mars / 2.8.3 port = **1.293×** |

Key findings:
1. **This repository outperforms the vendor native FA2 wheel (mean 1.056×) and torch native SDPA (mean 1.129×)**
   in this same-run comparison. Peak throughput reaches 136.5 TFLOPS vs 135.9 native and 134.8 SDPA.
2. **Why vendor native is fast (~136 TFLOPS) while an untuned source port starts at ~102**: the vendor
   `flash_attn_2_cuda` binary contains the vendor host `hcKernelScheduler` / tuning table
   (`MHA_SOLUTION_PATH`), whereas our stock source port fixed each `(arch, head_dim)` to m64n64.
   Adding host dispatch config selection and tuned grid layout closes that gap without recompiling device kernels.
3. **Upstream 2.8.3 has no performance gain on Mars**: its Mars-executed device kernels are unchanged relative
   to the 2.6.3 line, and its forward timing here (mean 77.5 TFLOPS) also reflects upstream 2.8.3's
   `torch.library.custom_op` wrapper overhead plus dispatch defaults. We keep the 2.6.3 baseline with our host fixes/tuning.
4. Backward correctness gate `verify_grads.py`: **12/12 PASS** (including s=8192/d=128 non-causal fix).

## Per-shape results (TFLOPS, fp16)

| head_dim | causal | S | FA2-Mars (this repo, tuned) | FA2 2.8.3 (port build) | FA2 native (vendor wheel) | Torch native (SDPA) |
|---|---|---|---|---|---|---|
| 64 | 0 | 512 | 75.1 | 55.8 | 67.1 | 72.3 |
| 64 | 0 | 1024 | 89.9 | 70.9 | 83.8 | 77.6 |
| 64 | 0 | 2048 | 99.6 | 80.2 | 91.9 | 91.3 |
| 64 | 0 | 4096 | 105.6 | 84.6 | 99.8 | 98.3 |
| 64 | 0 | 8192 | 105.5 | 88.2 | 105.3 | 104.0 |
| 64 | 0 | 16384 | 110.6 | 90.9 | 110.6 | 109.8 |
| 64 | 1 | 512 | 48.0 | 45.9 | 47.4 | 37.4 |
| 64 | 1 | 1024 | 68.5 | 57.3 | 60.6 | 54.6 |
| 64 | 1 | 2048 | 86.1 | 71.4 | 84.5 | 73.0 |
| 64 | 1 | 4096 | 97.6 | 80.7 | 97.6 | 89.5 |
| 64 | 1 | 8192 | 105.4 | 90.1 | 101.4 | 97.5 |
| 64 | 1 | 16384 | 105.9 | 77.0 | 104.1 | 103.6 |
| 128 | 0 | 512 | 82.9 | 60.8 | 81.2 | 57.9 |
| 128 | 0 | 1024 | 105.0 | 75.4 | 97.5 | 85.6 |
| 128 | 0 | 2048 | 120.9 | 85.3 | 116.5 | 103.8 |
| 128 | 0 | 4096 | 129.7 | 91.8 | 129.9 | 120.5 |
| 128 | 0 | 8192 | 136.3 | 95.1 | 130.6 | 126.8 |
| 128 | 0 | 16384 | 136.5 | 98.6 | 135.9 | 134.8 |
| 128 | 1 | 512 | 51.9 | 43.3 | 36.4 | 50.8 |
| 128 | 1 | 1024 | 77.0 | 60.6 | 75.2 | 62.6 |
| 128 | 1 | 2048 | 101.0 | 75.4 | 100.8 | 79.1 |
| 128 | 1 | 4096 | 118.9 | 89.2 | 111.4 | 102.5 |
| 128 | 1 | 8192 | 130.2 | 95.4 | 121.3 | 119.7 |
| 128 | 1 | 16384 | 135.0 | 96.2 | 134.4 | 128.4 |

## Reproduction and raw data

- Benchmark script: `mars/benchmarks/bench_fa2_family.py` (run with the target `flash_attn` package on `PYTHONPATH`).
- Raw results: `mars/benchmarks/data/fa2_family_*.jsonl`.
- Charts: `mars/reports/charts/fa2_family_vs_seqlen.{svg,png}`, `mars/reports/charts/fa2_family_peak_mean.{svg,png}`.
