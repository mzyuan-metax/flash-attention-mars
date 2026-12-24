# flash-attention-mars

## 1. Overview

FlashAttention-2 is a fast, memory-efficient exact attention algorithm that uses IO-aware tiling and work partitioning for both training and inference. This repository is its Mars HTHPCC (hpcc) source port: it preserves the FlashAttention-2 algorithms and public API, adapts the build and naming to the hpcc toolchain (`htcc` + `cu-bridge`), and adds host-side dispatch tuning validated on real Mars GPUs. Four companion fused-operator packages (fused dense, cross-entropy, dropout+layernorm, rotary embedding) are included and build into standalone wheels.

> Upstream: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) (BSD-3-Clause).
> The source tree's original README is preserved verbatim at [README_MX.md](README_MX.md).

### Version

| Branch / tag | Version | Status | Notes |
|---|---|---|---|
| `main` (tag `v2.6.3`) | 2.6.3 | Supported (active) | Full source port, pre-generated kernels, host dispatch tuning (fwd/bwd + grid layout), 4 sub-packages |
| `2.25.2` | 2.6.3 | Archive | Archived source-line branch (internal version 2.6.3), not updated with new tuning |

> Release identifiers (including the SDK version) live in [AGENTS.md](AGENTS.md) and tags; this section records upstream versions only and this README carries no SDK version number.

## 2. Features

**Supported** (verified on Mars GPU):
- Exact attention forward (causal / non-causal, bottom-right alignment) and backward (`dq/dk/dv`), fp16 and bf16, `head_dim ≤ 256` (64 and 128 specially tuned).
- Varlen (`cu_seqlens`), KV-cache decode entry points, MQA/GQA, sliding window, ALiBi, softcap, deterministic backward, dropout.
- Pre-generated GPU kernel matrix (442 fwd/bwd kernel instantiations, static libraries, no runtime JIT) and C API (`capi/`).
- Host-side dispatch tuning enabled by default (fwd tile config + per-shape table + grid layout; bwd tile config), with env overrides for tuning/rollback.
- Four standalone sub-package wheels: `fused_dense_lib`, `xentropy_cuda_lib`, `dropout_layer_norm`, `rotary_emb`.

**Unsupported / known limitations** (full lists and reasons: [ops-coverage.md](mars/reports/ops-coverage.md), [api-coverage.md](mars/reports/api-coverage.md), [KNOWN-ISSUES.md](mars/docs/KNOWN-ISSUES.md)):
- FP8 attention is not supported (FA2 has no fp8 kernel; gated at runtime with a matching error message).
- `head_dim > 256` is not implemented upstream.
- hcblasLt `DGELU_BGRAD` / `DRELU_BGRAD` epilogues are not used (wrong results on this platform; an ATen fallback is used instead, numerically aligned but without single-kernel fusion).
- `dropout_layer_norm` pre-builds a fixed set of hidden widths only.
- Split-KV forward (`num_splits` on the FA2 path) hits a platform kernel fault (`Xnack Error/ATU Fault`); the split-KV selector experiment was rolled back. For split-KV decoding use `flash-attn-3-mars` (its kvcache split-KV path works).

## 3. Functionality

Core capabilities:
- Training-grade exact attention (`flash_attn_func` family) plus `varlen` and `with_kvcache` entry points.
- Fused operator sub-packages with standalone `setup.py` builds under `csrc/`.
- Pre-compiled kernel static libraries and C API.

**Test coverage** (only categories applicable to this operator library are listed; per-item data and conditions in [AGENTS.md](AGENTS.md) and [ops/REPORT.md](mars/ops/REPORT.md)):

| Category | Coverage | List |
|---|---|---|
| Operators | 10/14 (71%) | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function APIs | 8/8 (100%) | [api-coverage.md](mars/reports/api-coverage.md) |

Gradient regression gate (`verify_grads.py`): 12/12 PASS; sub-package smoke suite (`test_fa_subs.py`): 50/50 PASS.

**Performance summary** (Mars GPU, fp16, upstream `bench_sm90` grid, 24 shape points; details in [mars/PERF.md](mars/PERF.md)):
- After dispatch and grid tuning, FA2-Mars peaks at **~141 TFLOPS** for head_dim 128 (102.3 before tuning, **+38%**) and **~111 TFLOPS** for head_dim 64 (**+18%**); forward+backward improves by **+12% to +36%**.
- Head-to-head with the vendor HCFLASH library in the same process: head_dim 128 mean ratio **1.001×** (aligned), head_dim 64 **1.125×** (faster).
- Five-way comparison (FA2-Mars / Torch SDPA / FA3-Mars HCFLASH / FA3 vendor binary / self-built FA3) and charts: [FA2_FA3_5WAY_REPORT.md](mars/reports/FA2_FA3_5WAY_REPORT.md).

![Five implementations: forward speed vs sequence length](mars/reports/charts/attn_5way_vs_seqlen.svg)

Additional studies: cross-implementation attention benchmarks ([CROSS_IMPL_ATTENTION_BENCH_MARS.md](mars/reports/CROSS_IMPL_ATTENTION_BENCH_MARS.md)) and FA4 / Rust analysis ([FA4_STANDALONE_AND_RUST_ANALYSIS.md](mars/reports/FA4_STANDALONE_AND_RUST_ANALYSIS.md)). FlashAttention-4's upstream CuTeDSL code targets Hopper/Blackwell only; an independent Mars kernel implementation of the FA4 API lives in [flash-attn-4-mars](https://github.com/mzyuan-metax/flash-attn-4-mars).

## 4. Prompt

Copy the prompt below to an AI agent (full version and constraints: [mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and verify flash-attention-mars on a Mars HTHPCC machine. Run steps in order, report each result, and stop on failure:
1. Check the environment: Mars GPU idle (`ht-smi`), HTHPCC SDK at /opt/hpcc (htcc and tools/cu-bridge present), Python with the Mars torch build, >=32 GB RAM for full kernel build.
2. Get the source: git clone https://github.com/mzyuan-metax/flash-attention-mars.git && cd flash-attention-mars
3. Configure the compiler wrapper as described in mars/QUICK_START.md (nvcc/gnu -> cucc) and set HPCC_PATH, CUCC_PATH, CUDA_HOME/CUDA_PATH, HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3.
4. Build and install: make kernel MHA_NUM_JOBS=<parallelism matched to RAM> && python setup.py bdist_wheel, then pip install the wheel from dist/ (plus bash mars/scripts/install_deps.sh if needed).
5. Verify and run the demo: python mars/tests/verify_grads.py (expect 12/12 PASS), python mars/tests/test_fa_subs.py (expect 50/50 PASS), and python mars/samples/dense-fwd-bwd/run.py (expect PASS).
```

## 5. Build

```bash
bash mars/scripts/install_deps.sh            # Python deps (offline-aware; pass a wheelhouse dir optionally)
export HPCC_PATH=/opt/hpcc CUCC_PATH=/opt/hpcc/tools/cu-bridge HPCC_CLANG_PATH=/opt/hpcc/htgpu_llvm/bin
export CUCC_CMAKE_ENTRY=2 CUDA_HOME=$HOME/fa-cudir CUDA_PATH=$HOME/fa-cudir HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export PATH=$CUDA_HOME/bin:$HPCC_CLANG_PATH:$HPCC_PATH/bin:$CUCC_PATH/tools:$CUCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
make kernel MHA_NUM_JOBS=<parallelism>       # pre-build GPU kernels (memory-heavy; match RAM)
python setup.py bdist_wheel                  # produces dist/flash_attn-*.whl
python -m pip install --no-index dist/flash_attn-*.whl
```

> Details, compiler wrapper setup, incremental host-only rebuilds and sub-package builds: [mars/QUICK_START.md](mars/QUICK_START.md); dependencies: [mars/DEPS.md](mars/DEPS.md).

## 6. Verification

```bash
python mars/tests/verify_grads.py         # main attention fwd+bwd vs fp32 reference (12 cases)
python mars/tests/test_fa_subs.py         # 4 sub-package smoke tests (50 checks)
python mars/tests/verify_gtype4.py        # precision check under default grid layout
python mars/samples/dense-fwd-bwd/run.py  # runnable demo with fp32 reference check
```

> Test conditions and per-item results: [AGENTS.md](AGENTS.md), [mars/QUICK_START.md](mars/QUICK_START.md), and [mars/reports/](mars/reports/).

## 7. Run (Demo)

```bash
python mars/samples/dense-fwd-bwd/run.py
# Or a quick inline check:
python - <<'EOF'
import torch
from flash_attn import flash_attn_func
q = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda", requires_grad=True)
k = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda", requires_grad=True)
v = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda", requires_grad=True)
out = flash_attn_func(q, k, v, causal=True)
out.sum().backward()
print(out.shape, q.grad.shape)   # torch.Size([1, 128, 8, 64]) torch.Size([1, 128, 8, 64])
EOF
```

> Demo cases: [mars/samples/README.md](mars/samples/README.md); benchmarks: [mars/benchmarks/README.md](mars/benchmarks/README.md); runtime notes: [mars/QUICK_START.md](mars/QUICK_START.md).

## 8. Requirements

**Hardware**: Mars GPU; ≥ 32 GB system RAM recommended for full pre-generated kernel compilation.

**Software threshold**: `HTHPCC SDK ≥ 3.10.2.6` (minimum version constraint; exact build version in [AGENTS.md](AGENTS.md)); Linux; Python ≥ 3.7.

**Key dependencies** (exact pinned versions in [mars/DEPS.md](mars/DEPS.md); installer script `mars/scripts/install_deps.sh`):

| Dependency | Version | Notes |
|---|---|---|
| torch | 2.13 (Mars HTHPCC build) | Tensor and runtime (`torch.cuda` maps to `hc_runtime`) |
| einops / packaging / ninja / PyYAML | — | Runtime and kernel-generator/build helpers |
| cmake / ninja / make / gcc | — | Build toolchain |
| hcblas / hctlass / hcruntime (SDK components) | With HTHPCC SDK | Kernel link libraries (out-of-band, not via pip) |

## 9. Releases

Releases are tagged `v<upstream-version>` with pre-built wheels attached (main package + 4 sub-package wheels): see the [Releases](../../releases) page.
License and citation: [LICENSE](LICENSE) (BSD-3-Clause). If you find this work useful, please cite the original papers:

```bibtex
@inproceedings{dao2022flashattention,
  title   {FlashAttention: Fast and Memory-Efficient Exact Attention with {IO}-Awareness},
  author  {Dao, Tri and Fu, Daniel Y. and Ermon, Stefano and Rudra, Atri and R\'{e}, Christopher},
  booktitle = NeurIPS,
  year    {2022}
}
@inproceedings{dao2023flashattention2,
  title   {FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning},
  author  {Dao, Tri},
  booktitle = ICLR,
  year    {2024}
}
```

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
