"""FA2-Mars forward+backward full grid matching upstream bench_sm90.py / official A100 H100 charts.
Grid: D in {64,128}, hidden=2048 (heads=2048/D), S in {512,1024,2048,4096,8192,16384},
B = 16384//S, causal in {False,True}, fp16.
FLOPs: fwd = 4*b*s^2*heads*d (causal halved); fwd+bwd = 3.5*fwd (bwd = 2.5*fwd).
"""
import json, math, os, statistics, sys, time
import torch
from flash_attn import flash_attn_func

def bench(fn, warmup=3, iters=10):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter(); fn(); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)

torch.manual_seed(0)
rows = []
for D in (64, 128):
    H = 2048 // D
    for S, B in [(512,32),(1024,16),(2048,8),(4096,4),(8192,2),(16384,1)]:
        for causal in (False, True):
            q = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16, requires_grad=True)
            k = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16, requires_grad=True)
            v = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16, requires_grad=True)
            def run():
                o = flash_attn_func(q, k, v, softmax_scale=1.0/math.sqrt(D), causal=causal)
                o.sum().backward()
            t = bench(run)
            f_fwd = (2.0 if causal else 4.0) * B * H * S * S * D
            tf_fwd = f_fwd / t / 1e12
            tf_fwdbwd = 3.5 * tf_fwd
            rows.append({"D": D, "causal": int(causal), "S": S, "B": B,
                         "fwd": round(tf_fwd, 1), "fwdbwd": round(tf_fwdbwd, 1)})
            print(f"D{D} c{int(causal)} S{S}: fwd={tf_fwd:.1f} fwdbwd={tf_fwdbwd:.1f} TFLOPS", flush=True)
            q.grad = k.grad = v.grad = None
            del q, k, v; torch.cuda.empty_cache()
out = sys.argv[1] if len(sys.argv) > 1 else "/home/test/fa2_mars_fwdbwd.jsonl"
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print("WROTE", out, len(rows), flush=True)
