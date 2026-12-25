"""Startup latency breakdown for FA2 builds (separate process per run).
Usage: python bench_startup2.py <impl> [mode]
  mode = cold (default): import torch -> flash_attn -> first call
         warm: import torch -> flash_attn -> first call on already-initialized GPU
"""
import json, sys, time
t0 = time.perf_counter()
import torch
t1 = time.perf_counter()
import flash_attn
import flash_attn_2_cuda
t2 = time.perf_counter()
from flash_attn import flash_attn_func
q = torch.randn(1, 512, 8, 64, device="cuda", dtype=torch.float16)
t3 = time.perf_counter()
o = flash_attn_func(q, q, q, causal=True)
torch.cuda.synchronize()
t4 = time.perf_counter()
# steady state call
torch.cuda.synchronize(); t5 = time.perf_counter()
for _ in range(20):
    o = flash_attn_func(q, q, q, causal=True)
torch.cuda.synchronize()
t6 = time.perf_counter()
res = {
 "impl": sys.argv[1],
 "mode": sys.argv[2] if len(sys.argv)>2 else "cold",
 "fa_version": flash_attn.__version__,
 "torch_import_ms": round((t1-t0)*1000, 2),
 "fa_import_ms": round((t2-t1)*1000, 2),
 "tensor_alloc_ms": round((t3-t2)*1000, 2),
 "first_call_ms": round((t4-t3)*1000, 2),
 "steady_call_ms": round((t6-t5)/20*1000, 3),
 "total_startup_ms": round((t4-t0)*1000, 2),
}
print("RESULT", json.dumps(res), flush=True)
with open(f"/home/test/startup2_{sys.argv[1]}.json", "w") as f: json.dump(res, f)
