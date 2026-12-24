"""Careful repeated grid-layout (block_type) sweep on tuned default cfg."""
import math, os, statistics, sys, time, torch
sys.path.insert(0, "/home/test/fa-build/flash-attn")
from flash_attn import flash_attn_func

def bench(fn, w=2, it=8):
    for _ in range(w): fn()
    torch.cuda.synchronize(); ts=[]
    for _ in range(it):
        t0=time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter()-t0)
    return statistics.median(ts)

g = os.environ.get("MHA_DEBUG_FWD_GTYPE","5")
torch.manual_seed(0)
for D,S,B,causal in [(128,512,32,False),(128,4096,4,False),(128,8192,2,True),(64,512,32,False),(64,4096,4,False),(128,1024,16,True)]:
    H=2048//D
    q=torch.randn(B,S,H,D,device="cuda",dtype=torch.float16)
    k=torch.randn_like(q); v=torch.randn_like(q)
    reps=[]
    for _ in range(3):
        reps.append(bench(lambda: flash_attn_func(q,k,v,softmax_scale=1.0/math.sqrt(D),causal=causal)))
    t=statistics.median(reps)
    fl=(2.0 if causal else 4.0)*B*H*S*S*D
    print(f"gtype={g} D{D} c{int(causal)} S{S}: {fl/t/1e12:.1f} TFLOPS", flush=True)
    del q,k,v; torch.cuda.empty_cache()
