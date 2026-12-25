"""fwd+bwd full grid for whichever flash_attn is on PYTHONPATH, or torch SDPA."""
import json, math, statistics, sys, time
import torch
impl = sys.argv[1]; out = sys.argv[2]
if impl == 'sdpa':
    from torch.nn.functional import scaled_dot_product_attention as sdpa
    def fwd(q,k,v,c,sc): return sdpa(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),is_causal=c,scale=sc).transpose(1,2)
else:
    from flash_attn import flash_attn_func
    def fwd(q,k,v,c,sc): return flash_attn_func(q,k,v,softmax_scale=sc,causal=c)
def bench(fn, w=3, it=10):
    for _ in range(w): fn()
    torch.cuda.synchronize(); ts=[]
    for _ in range(it):
        t0=time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter()-t0)
    return statistics.median(ts)
torch.manual_seed(0); rows=[]
for D in (64,128):
    H=2048//D
    for S,B in [(512,32),(1024,16),(2048,8),(4096,4),(8192,2),(16384,1)]:
        for c in (False,True):
            q=torch.randn(B,S,H,D,device="cuda",dtype=torch.float16,requires_grad=True)
            k=torch.randn(B,S,H,D,device="cuda",dtype=torch.float16,requires_grad=True)
            v=torch.randn(B,S,H,D,device="cuda",dtype=torch.float16,requires_grad=True)
            def run():
                o=fwd(q,k,v,c,1.0/math.sqrt(D)); o.sum().backward()
            t=bench(run)
            ff=(2.0 if c else 4.0)*B*H*S*S*D
            tf=3.5*ff/t/1e12
            rows.append({"impl":impl,"D":D,"causal":int(c),"S":S,"fwdbwd":round(tf,1)})
            print(f"{impl} D{D} c{int(c)} S{S}: {tf:.1f} TFLOPS", flush=True)
            q.grad=k.grad=v.grad=None; del q,k,v; torch.cuda.empty_cache()
with open(out,"w") as f:
    for r in rows: f.write(json.dumps(r)+"\n")
print("WROTE",out,len(rows),flush=True)
