import math, os, sys, torch
sys.path.insert(0, os.environ.get("FA2_SRC", "/home/test/fa-build/flash-attn"))
from flash_attn import flash_attn_func
torch.manual_seed(0)
for D, S, B in [(64, 1024, 2), (128, 1024, 2), (128, 4096, 2), (64, 4096, 2)]:
    H = 2048 // D
    for causal in (False, True):
        q = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16, requires_grad=True)
        k = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16, requires_grad=True)
        v = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16, requires_grad=True)
        o = flash_attn_func(q, k, v, causal=causal)
        g = torch.randn_like(o)
        o.backward(g)
        # fp64 reference on a slice? use fp32 full for small S
        qf = q.detach().float().requires_grad_(True)
        kf = k.detach().float().requires_grad_(True)
        vf = v.detach().float().requires_grad_(True)
        s = torch.einsum("bqhd,bkhd->bhqk", qf, kf) * (1.0 / math.sqrt(D))
        if causal:
            qi = torch.arange(S, device="cuda")[:, None]; ki = torch.arange(S, device="cuda")[None, :]
            s = s.masked_fill(ki > qi, float("-inf"))
        ref = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s, dim=-1), vf)
        ref.backward(g.float())
        dq = (q.grad.float() - qf.grad).abs().max().item() / max(1e-9, qf.grad.abs().max().item())
        dk = (k.grad.float() - kf.grad).abs().max().item() / max(1e-9, kf.grad.abs().max().item())
        dv = (v.grad.float() - vf.grad).abs().max().item() / max(1e-9, vf.grad.abs().max().item())
        print(f"cfg={os.environ.get('MHA_BWD_CFG','0')} D{D} causal={int(causal)} S{S}: dq_rel={dq:.2e} dk_rel={dk:.2e} dv_rel={dv:.2e}", flush=True)
        del q,k,v,qf,kf,vf,s,ref,o,g; torch.cuda.empty_cache()
