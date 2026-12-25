import os
"""Correctness check for grid layout gtype (pure grid mapping change)."""
import math, os, sys, torch
sys.path.insert(0, os.environ.get("FA2_SRC", ""))
from flash_attn import flash_attn_func
torch.manual_seed(0)
g=os.environ.get("MHA_DEBUG_FWD_GTYPE","5")
for dt in (torch.float16, torch.bfloat16):
    for D in (64,128):
        H=2048//D
        for S,B in [(512,2),(1024,2),(2048,2)]:
            for causal in (False,True):
                q=torch.randn(B,S,H,D,device="cuda",dtype=dt)
                k=torch.randn_like(q); v=torch.randn_like(q)
                o=flash_attn_func(q,k,v,softmax_scale=1.0/math.sqrt(D),causal=causal)
                qq=q[:,:min(128,S)].float()
                s=torch.einsum("bqhd,bkhd->bhqk",qq,k.float())*(1.0/math.sqrt(D))
                if causal:
                    qi=torch.arange(min(128,S),device="cuda")[:,None]; ki=torch.arange(S,device="cuda")[None,:]
                    s=s.masked_fill(ki>qi,float("-inf"))
                ref=torch.einsum("bhqk,bkhd->bqhd",torch.softmax(s,dim=-1),v.float())
                md=(o[:,:min(128,S)].float()-ref).abs().max().item()
                tol = 2e-2 if dt==torch.bfloat16 else 5e-3
                print(f"g{g} {str(dt).split('.')[-1]} D{D} c{int(causal)} S{S}: maxdiff={md:.2e} {'PASS' if md<=tol else 'FAIL'}", flush=True)
                del q,k,v,o; torch.cuda.empty_cache()
