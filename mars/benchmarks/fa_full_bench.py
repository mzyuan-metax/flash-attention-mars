"""Mars attention perf benchmark, upstream-compatible grid:
   headdim 64/128, hidden 2048 (heads=2048/d), seqlen 512..16384, batch=16384/seqlen,
   causal on/off, fp16/bf16; fwd TFLOPS = 4*b*s^2*heads*d (2 for causal).
   fa2_fwdbwd measures fwd+bwd (3.5*f, as upstream benchmark).
"""
import math, time, sys
import torch

def bench(fn, iters=10, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3

which = sys.argv[1]
shapes = [(32,512),(16,1024),(8,2048),(4,4096),(2,8192),(1,16384)]
dims = [64, 128]
dts = [torch.float16, torch.bfloat16]

if which.startswith("fa2"):
    from flash_attn import flash_attn_func
elif which == "fa3_fwd":
    from flash_attn_3 import flash_attn_func
elif which == "fa3_fwdbwd":
    from flash_attn_3 import flash_attn_func
else:
    from torch.nn.functional import scaled_dot_product_attention as sdpa

def run_fwd(q, k, v, causal):
    if which == "sdpa":
        return sdpa(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2),
                    is_causal=causal).transpose(1,2)
    return flash_attn_func(q, k, v, causal=causal)

torch.manual_seed(0)
print(f"=== {which} ===", flush=True)
for dt in dts:
    for d in dims:
        heads = 2048 // d
        for causal in (False, True):
            for b, s in shapes:
                try:
                    q = torch.randn(b, s, heads, d, device="cuda", dtype=dt)
                    k = torch.randn(b, s, heads, d, device="cuda", dtype=dt)
                    v = torch.randn(b, s, heads, d, device="cuda", dtype=dt)
                    run_fwd(q, k, v, causal); torch.cuda.synchronize()
                    it = 6 if (s >= 8192 or b*s*s*heads*d > 1e12) else 12
                    if which.endswith("fwdbwd"):
                        q.requires_grad_(True); k.requires_grad_(True); v.requires_grad_(True)
                        def fwdbwd():
                            o = flash_attn_func(q, k, v, causal=causal)
                            o.sum().backward()
                        fwdbwd(); torch.cuda.synchronize()
                        ms = bench(fwdbwd, max(3, it//2), 2)
                    else:
                        ms = bench(lambda: run_fwd(q, k, v, causal), it, 2)
                    fl = 4*b*s*s*heads*d//(2 if causal else 1)
                    if which.endswith("fwdbwd"):
                        fl = int(3.5 * fl)
                    print(f"dt={str(dt).split('.')[-1]} d={d} causal={int(causal)} b={b} s={s} ms={ms:.3f} TF={fl/ms/1e9:.1f}", flush=True)
                    del q, k, v
                    torch.cuda.empty_cache()
                except Exception as e:
                    print(f"dt={str(dt).split('.')[-1]} d={d} causal={int(causal)} b={b} s={s} FAIL {type(e).__name__}: {str(e)[:80]}", flush=True)
