"""Sweep FA2-Mars backward configs (MHA_BWD_CFG) on a small shape set."""
import math, os, statistics, sys, time
import torch
sys.path.insert(0, os.environ.get("FA2_SRC", "/home/test/fa-build/flash-attn"))
from flash_attn import flash_attn_func

def bench(fn, warmup=1, iters=4):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter(); fn(); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)

CFG = os.environ.get("MHA_BWD_CFG", "0")
torch.manual_seed(0)
for D, S, B in [(64, 4096, 4), (64, 8192, 2), (128, 4096, 4), (128, 8192, 2), (128, 16384, 1)]:
    H = 2048 // D
    for causal in (False, True):
        q = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16, requires_grad=True)
        k = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16, requires_grad=True)
        v = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16, requires_grad=True)
        def run():
            o = flash_attn_func(q, k, v, causal=causal)
            o.sum().backward()
        t = bench(run)
        # fwd+bwd FLOPs (3.5x fwd)
        fl = 3.5 * (2.0 if causal else 4.0) * B * H * S * S * D
        print(f"cfg={CFG} D{D} causal={int(causal)} S{S}: {fl/t/1e12:.1f} TFLOPS fwdbwd", flush=True)
        q.grad = k.grad = v.grad = None
        del q, k, v; torch.cuda.empty_cache()
