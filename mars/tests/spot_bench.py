"""Small perf spot-check matching fa_full_bench.py methodology.
Grid subset: d=128, non-causal, fp16, (b,s) = (16384/s, s) for s in {4096, 8192}.
fwd TFLOPS = 4*b*s^2*heads*d / t ; fwd+bwd reported at 3.5x fwd FLOPs.
Usage: python spot_bench.py
"""
import math, time
import torch
from flash_attn import flash_attn_func
import flash_attn

def bench(fn, iters=10, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3

print(f"flash_attn {flash_attn.__version__} @ {flash_attn.__file__}", flush=True)
torch.manual_seed(0)
d = 128
heads = 2048 // d
dt = torch.float16
for b, s in ((4, 4096), (2, 8192)):
    q = torch.randn(b, s, heads, d, device="cuda", dtype=dt)
    k = torch.randn(b, s, heads, d, device="cuda", dtype=dt)
    v = torch.randn(b, s, heads, d, device="cuda", dtype=dt)
    flash_attn_func(q, k, v, causal=False); torch.cuda.synchronize()
    it = 6 if (s >= 8192 or b*s*s*heads*d > 1e12) else 12
    ms = bench(lambda: flash_attn_func(q, k, v, causal=False), it, 2)
    fl = 4*b*s*s*heads*d
    print(f"fwd     b={b} s={s} d={d} non-causal fp16: ms={ms:.3f} TF={fl/ms/1e9:.1f}", flush=True)
    q.requires_grad_(True); k.requires_grad_(True); v.requires_grad_(True)
    def fwdbwd():
        o = flash_attn_func(q, k, v, causal=False)
        o.sum().backward()
    fwdbwd(); torch.cuda.synchronize()
    ms2 = bench(fwdbwd, max(3, it//2), 2)
    print(f"fwdbwd  b={b} s={s} d={d} non-causal fp16: ms={ms2:.3f} TF={int(3.5*fl)/ms2/1e9:.1f}", flush=True)
    del q, k, v
    torch.cuda.empty_cache()