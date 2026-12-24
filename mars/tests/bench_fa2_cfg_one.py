"""Measure one FA2 config across the upstream-compatible grid (D64 or D128)."""
import argparse, json, math, os, statistics, sys, time
import torch
sys.path.insert(0, os.environ.get("FA2_SRC", "/home/test/fa-build/flash-attn"))
from flash_attn import flash_attn_func

def bench(fn, warmup=2, iters=6):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter(); fn(); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--cfg", type=int, default=0)
    a = ap.parse_args()
    D = a.D; H = 2048 // D
    torch.manual_seed(0)
    for S, B in [(512, 32), (1024, 16), (2048, 8), (4096, 4), (8192, 2), (16384, 1)]:
        for causal in (False, True):
            q = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16)
            k = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16)
            v = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16)
            scale = 1.0 / math.sqrt(D)
            t = bench(lambda: flash_attn_func(q, k, v, softmax_scale=scale, causal=causal))
            flops = (2.0 if causal else 4.0) * B * H * S * S * D
            tf = flops / t / 1e12
            # cheap correctness spot-check on first 128 rows
            o = flash_attn_func(q, k, v, softmax_scale=scale, causal=causal)
            qq = q[:, :min(128, S)].float()
            s = torch.einsum("bqhd,bkhd->bhqk", qq, k.float()) * scale
            if causal:
                qi = torch.arange(min(128, S), device="cuda")[:, None]
                ki = torch.arange(S, device="cuda")[None, :]
                s = s.masked_fill(ki > qi, float("-inf"))
            ref = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s, dim=-1), v.float())
            md = (o[:, :min(128, S)].float() - ref).abs().max().item()
            print(json.dumps({"cfg": a.cfg, "D": D, "causal": int(causal), "S": S,
                              "tf": round(tf, 2), "maxdiff": round(md, 6)}), flush=True)
            del q, k, v, o; torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
