"""Gradient correctness gate: fwd+bwd vs fp32 SDPA reference at key shapes.
Usage: python verify_grads.py [--quick]
Prints one line per case: PASS/FAIL with rel errors. Exit 0 iff all pass.
"""
import sys, math
import torch
import flash_attn
from flash_attn import flash_attn_func

QUICK = "--quick" in sys.argv

def rel(a, b):
    an, bn = a.float().norm().item(), b.float().norm().item()
    if not (math.isfinite(an) and math.isfinite(bn)):
        return 9.99
    return ((a.float() - b.float()).norm() / max(bn, 1e-30)).item()

def case(b, s, h, d, causal, dt, tol):
    torch.manual_seed(0)
    q = torch.randn(b, s, h, d, device="cuda", dtype=dt, requires_grad=True)
    k = torch.randn(b, s, h, d, device="cuda", dtype=dt, requires_grad=True)
    v = torch.randn(b, s, h, d, device="cuda", dtype=dt, requires_grad=True)
    o = flash_attn_func(q, k, v, causal=causal)
    g = torch.randn_like(o)
    o.backward(g)
    torch.cuda.synchronize()
    qr = q.detach().float().requires_grad_(True)
    kr = k.detach().float().requires_grad_(True)
    vr = v.detach().float().requires_grad_(True)
    oref = torch.nn.functional.scaled_dot_product_attention(
        qr.transpose(1, 2), kr.transpose(1, 2), vr.transpose(1, 2), is_causal=causal
    ).transpose(1, 2)
    oref.backward(g.float())
    e_o, e_q, e_k, e_v = rel(o, oref), rel(q.grad, qr.grad), rel(k.grad, kr.grad), rel(v.grad, vr.grad)
    fin = all(torch.isfinite(t).all().item() for t in (q.grad, k.grad, v.grad))
    ok = fin and e_o < tol and e_q < tol and e_k < tol and e_v < tol
    print(f"{'PASS' if ok else 'FAIL'} b={b} s={s} h={h} d={d} causal={int(causal)} "
          f"{str(dt).split('.')[-1]}: o={e_o:.2e} dq={e_q:.2e} dk={e_k:.2e} dv={e_v:.2e} finite={fin}",
          flush=True)
    torch.cuda.empty_cache()
    return ok

def case_varlen(b, h, d, seqlens, causal, dt, tol):
    """Varlen fwd+bwd vs fp32 SDPA per-segment reference."""
    from flash_attn import flash_attn_varlen_func
    torch.manual_seed(0)
    total = sum(seqlens)
    q = torch.randn(total, h, d, device="cuda", dtype=dt, requires_grad=True)
    k = torch.randn(total, h, d, device="cuda", dtype=dt, requires_grad=True)
    v = torch.randn(total, h, d, device="cuda", dtype=dt, requires_grad=True)
    cu = torch.tensor([0] + list(torch.tensor(seqlens).cumsum(0)), device="cuda", dtype=torch.int32)
    max_s = max(seqlens)
    o = flash_attn_varlen_func(q, k, v, cu, cu, max_s, max_s, causal=causal)
    g = torch.randn_like(o)
    o.backward(g)
    torch.cuda.synchronize()
    # reference per segment
    dq = torch.zeros_like(q, dtype=torch.float32)
    dk = torch.zeros_like(k, dtype=torch.float32)
    dv = torch.zeros_like(v, dtype=torch.float32)
    do = 0
    for s in seqlens:
        qr = q[do:do+s].detach().float().requires_grad_(True)
        kr = k[do:do+s].detach().float().requires_grad_(True)
        vr = v[do:do+s].detach().float().requires_grad_(True)
        oref = torch.nn.functional.scaled_dot_product_attention(
            qr.transpose(0, 1), kr.transpose(0, 1), vr.transpose(0, 1), is_causal=causal
        ).transpose(0, 1)
        oref.backward(g[do:do+s].float())
        dq[do:do+s] = qr.grad; dk[do:do+s] = kr.grad; dv[do:do+s] = vr.grad
        do += s
    e_q, e_k, e_v = rel(q.grad, dq), rel(k.grad, dk), rel(v.grad, dv)
    fin = all(torch.isfinite(t).all().item() for t in (q.grad, k.grad, v.grad))
    ok = fin and e_q < tol and e_k < tol and e_v < tol
    print(f"{'PASS' if ok else 'FAIL'} varlen b={b} h={h} d={d} seqlens={seqlens} causal={int(causal)} "
          f"{str(dt).split('.')[-1]}: dq={e_q:.2e} dk={e_k:.2e} dv={e_v:.2e} finite={fin}", flush=True)
    torch.cuda.empty_cache()
    return ok

def main():
    print(f"flash_attn {flash_attn.__version__} @ {flash_attn.__file__}", flush=True)
    tol16, tolbf = 5e-3, 1e-2
    results = []
    # varlen shim coverage (bug shape as one 8192 segment + mixed segments)
    results.append(case_varlen(1, 1, 128, [8192], False, torch.float16, tol16))
    results.append(case_varlen(2, 4, 64, [512, 1024], False, torch.float16, tol16))
    # The known-bug shape + controls
    results.append(case(1, 8192, 1, 128, False, torch.float16, tol16))
    results.append(case(1, 8192, 1, 128, False, torch.bfloat16, tolbf))
    results.append(case(1, 8192, 1, 128, True, torch.float16, tol16))
    results.append(case(1, 4096, 1, 128, False, torch.float16, tol16))
    results.append(case(1, 16384, 1, 128, False, torch.float16, tol16))
    results.append(case(1, 8192, 1, 64, False, torch.float16, tol16))
    results.append(case(2, 8192, 16, 128, False, torch.float16, tol16))
    if not QUICK:
        results.append(case(1, 8192, 1, 128, False, torch.float16, tol16))  # determinism spot
        results.append(case(1, 512, 4, 64, False, torch.float16, tol16))
        results.append(case(1, 1024, 8, 128, True, torch.bfloat16, tolbf))
    n_ok = sum(results)
    print(f"RESULT: {n_ok}/{len(results)} PASS", flush=True)
    sys.exit(0 if n_ok == len(results) else 1)

if __name__ == "__main__":
    main()