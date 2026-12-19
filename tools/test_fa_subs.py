# Smoke tests for the 4 standalone sub-package wheels of flash-attention-mars:
#   fused_dense_lib / xentropy_cuda_lib / dropout_layer_norm / rotary_emb
# Each test compares the fused CUDA op against a pure-torch reference on a Mars X201 GPU.
import sys
import torch
import torch.nn.functional as F

torch.manual_seed(0)
DEV = "cuda"
RESULTS = []


def report(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def maxdiff(a, b):
    return (a.float() - b.float()).abs().max().item()


# ---------------------------------------------------------------- rotary_emb
def test_rotary():
    import rotary_emb
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        B, S, H, D = 2, 16, 4, 64
        x = torch.randn(B, S, H, D, dtype=dtype, device=DEV)
        x1, x2 = x.chunk(2, dim=-1)
        t = torch.arange(S, device=DEV, dtype=torch.float32)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, D, 2, device=DEV, dtype=torch.float32) / D))
        freqs = torch.outer(t, inv_freq)
        cos = torch.cos(freqs).to(dtype).unsqueeze(1).contiguous()  # [S, 1, D/2]
        sin = torch.sin(freqs).to(dtype).unsqueeze(1).contiguous()
        x1c, x2c = x1.contiguous(), x2.contiguous()
        # forward (conj=False)
        o1 = torch.empty_like(x1c); o2 = torch.empty_like(x2c)
        rotary_emb.apply_rotary(x1c, x2c, cos, sin, o1, o2, False)
        r1 = x1.float() * cos.float() - x2.float() * sin.float()
        r2 = x1.float() * sin.float() + x2.float() * cos.float()
        d1, d2 = maxdiff(o1, r1), maxdiff(o2, r2)
        ok = d1 < 2e-2 and d2 < 2e-2
        report(f"rotary fwd {dtype}", ok, f"max|diff|={max(d1, d2):.2e}")
        # backward (conj=True)
        b1 = torch.empty_like(x1c); b2 = torch.empty_like(x2c)
        rotary_emb.apply_rotary(x1c, x2c, cos, sin, b1, b2, True)
        s1 = x1.float() * cos.float() + x2.float() * sin.float()
        s2 = -x1.float() * sin.float() + x2.float() * cos.float()
        d3, d4 = maxdiff(b1, s1), maxdiff(b2, s2)
        ok = d3 < 2e-2 and d4 < 2e-2
        report(f"rotary bwd(conj) {dtype}", ok, f"max|diff|={max(d3, d4):.2e}")


# ---------------------------------------------------------------- xentropy
def test_xentropy():
    import xentropy_cuda_lib as xe
    N, C = 64, 512
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        logits = (torch.randn(N, C, dtype=dtype, device=DEV) * 2.0).contiguous()
        labels = torch.randint(0, C, (N,), device=DEV)
        for smoothing in (0.0, 0.1):
            loss, mlse = xe.forward(logits, labels, smoothing)
            ref = F.cross_entropy(logits.float(), labels, label_smoothing=smoothing,
                                  reduction="none")
            dl = maxdiff(loss, ref)
            tol = 1e-4 if dtype == torch.float32 else 5e-2
            report(f"xentropy fwd {dtype} s={smoothing}", dl < tol, f"max|diff|={dl:.2e}")
            dmlse = maxdiff(mlse, torch.logsumexp(logits.float(), dim=1))
            report(f"xentropy max_log_sum_exp {dtype} s={smoothing}", dmlse < tol,
                   f"max|diff|={dmlse:.2e}")
            # backward: grad of sum_i loss_i wrt logits
            grad = xe.backward(torch.ones_like(loss), logits, mlse, labels, smoothing, False)
            lr = logits.float().detach().requires_grad_(True)
            ref_loss = F.cross_entropy(lr, labels, label_smoothing=smoothing,
                                       reduction="sum")
            ref_grad, = torch.autograd.grad(ref_loss, lr)
            dg = maxdiff(grad, ref_grad)
            gtol = 1e-3 if dtype == torch.float32 else 1e-1
            report(f"xentropy bwd {dtype} s={smoothing}", dg < gtol, f"max|diff|={dg:.2e}")


# ---------------------------------------------------------- dropout_layer_norm
def test_layer_norm():
    import dropout_layer_norm as dln
    rows, cols = 256, 1024  # hidden must be one of the compiled widths
    for dtype in (torch.float16, torch.bfloat16):
        x0 = torch.randn(rows, cols, dtype=dtype, device=DEV)
        residual = torch.randn(rows, cols, dtype=dtype, device=DEV)
        gamma = (torch.randn(cols, dtype=dtype, device=DEV) * 0.1 + 1.0)
        beta = torch.randn(cols, dtype=dtype, device=DEV) * 0.1
        eps = 1e-5
        # dropout_p = 0 -> deterministic; has residual
        z, x, dmask, mu, rsigma = dln.dropout_add_ln_fwd(
            x0, residual, gamma, beta, None, None, None, None,
            0.0, eps, 1.0, 0, None)
        xin = (x0.float() + residual.float())
        ref = F.layer_norm(xin, (cols,), gamma.float(), beta.float(), eps)
        dz_ = maxdiff(z, ref)
        report(f"layer_norm fwd+residual {dtype}", dz_ < 5e-2, f"max|diff|={dz_:.2e}")
        # no residual
        z2, x2_, dmask2, mu2, rsigma2 = dln.dropout_add_ln_fwd(
            x0, None, gamma, beta, None, None, None, None,
            0.0, eps, 0.0, 0, None)
        ref2 = F.layer_norm(x0.float(), (cols,), gamma.float(), beta.float(), eps)
        dz2 = maxdiff(z2, ref2)
        report(f"layer_norm fwd no-residual {dtype}", dz2 < 5e-2, f"max|diff|={dz2:.2e}")
        # backward: compare dx0 / dgamma0 / dbeta0 against autograd.
        # dropout_add_ln_bwd returns {dx0, dresidual, dgamma, dbeta,
        # dgamma_part, dbeta_part}; rowscale_const=1.0 / x0_numrows=0
        # match the production call in flash_attn/ops/layer_norm.py.
        dz = torch.randn(rows, cols, dtype=dtype, device=DEV)
        out = dln.dropout_add_ln_bwd(
            dz, None, x, x0, None, mu, rsigma, gamma,
            None, None, None, None, 0.0, 1.0, 0, True)
        dx0, dresidual, dgamma0, dbeta0 = out[0], out[1], out[2], out[3]
        xa = x0.float().detach().requires_grad_(True)
        ra = residual.float().detach().requires_grad_(True)
        ga = gamma.float().detach().requires_grad_(True)
        ba = beta.float().detach().requires_grad_(True)
        zz = F.layer_norm(xa + ra, (cols,), ga, ba, eps)
        grads = torch.autograd.grad((zz * dz.float()).sum(), (xa, ga, ba))
        report(f"layer_norm bwd dx0 {dtype}", maxdiff(dx0, grads[0]) < 5e-2,
               f"max|diff|={maxdiff(dx0, grads[0]):.2e}")
        report(f"layer_norm bwd dresidual==dx0 {dtype}", maxdiff(dresidual, dx0) < 1e-6,
               f"max|diff|={maxdiff(dresidual, dx0):.2e}")
        # dgamma/dbeta are sums over `rows` elements: use a relative
        # tolerance (bf16 partial-sum rounding is ~1 ulp of the result
        # magnitude, which is O(10-100) here)
        dg_tol = 1e-2 * grads[1].abs().max().item()
        db_tol = 1e-2 * grads[2].abs().max().item()
        report(f"layer_norm bwd dgamma0 {dtype}", maxdiff(dgamma0, grads[1]) < dg_tol,
               f"max|diff|={maxdiff(dgamma0, grads[1]):.2e} (tol {dg_tol:.2e})")
        report(f"layer_norm bwd dbeta0 {dtype}", maxdiff(dbeta0, grads[2]) < db_tol,
               f"max|diff|={maxdiff(dbeta0, grads[2]):.2e}")


# ------------------------------------------------------------ fused_dense_lib
def test_fused_dense():
    import fused_dense_lib as fd
    B, IN, OUT = 128, 512, 1024
    for dtype in (torch.float16, torch.bfloat16):
        x = torch.randn(B, IN, dtype=dtype, device=DEV)
        w = (torch.randn(OUT, IN, dtype=dtype, device=DEV) * 0.02)
        b = torch.randn(OUT, dtype=dtype, device=DEV) * 0.1
        # relu forward (bias=None variant)
        out, = fd.linear_act_forward(x, w, None, False, False, 0)
        ref = F.relu(F.linear(x.float(), w.float(), None))
        report(f"fused_dense relu fwd {dtype}", maxdiff(out, ref) < 5e-2,
               f"max|diff|={maxdiff(out, ref):.2e}")
        # bias + relu
        outb, = fd.linear_act_forward(x, w, b, False, False, 0)
        refb = F.relu(F.linear(x.float(), w.float(), b.float()))
        report(f"fused_dense relu+bias fwd {dtype}", maxdiff(outb, refb) < 5e-2,
               f"max|diff|={maxdiff(outb, refb):.2e}")
        # bias + gelu (cublasLt GELU epilogue == tanh approximation)
        outg, pre = fd.linear_act_forward(x, w, b, True, True, 0)
        refg = F.gelu(F.linear(x.float(), w.float(), b.float()), approximate="tanh")
        report(f"fused_dense gelu+bias fwd {dtype}", maxdiff(outg, refg) < 5e-2,
               f"max|diff|={maxdiff(outg, refg):.2e}")
        # wgrad: d_weight = d_output^T @ input, d_bias = colsum
        d_out = torch.randn(B, OUT, dtype=dtype, device=DEV)
        d_weight, d_bias = fd.linear_bias_wgrad(x, d_out, True)
        ref_dw = d_out.float().T @ x.float()
        ref_db = d_out.float().sum(0)
        # relative tolerance: bf16 has ~2^-8 mantissa, so ~1 ulp of the
        # result magnitude (~60 here) is expected rounding, not an error
        dw_tol = 5e-3 * ref_dw.abs().max().item()
        report(f"fused_dense wgrad {dtype}", maxdiff(d_weight, ref_dw) < dw_tol,
               f"max|diff|={maxdiff(d_weight, ref_dw):.2e} (tol {dw_tol:.2e})")
        report(f"fused_dense wgrad dbias {dtype}", maxdiff(d_bias, ref_db) < dw_tol,
               f"max|diff|={maxdiff(d_bias, ref_db):.2e}")
        # dgrad+bgrad using saved pre-activation (gelu path)
        di, db = fd.bias_act_linear_dgrad_bgrad(w, d_out, pre, True, 0)
        # autograd reference for out = gelu(x@w.T + b)
        xa = x.float().detach().requires_grad_(True)
        wa = w.float().detach().requires_grad_(True)
        ba = b.float().detach().requires_grad_(True)
        zo = F.gelu(F.linear(xa, wa, ba), approximate="tanh")
        grads = torch.autograd.grad((zo * d_out.float()).sum(), (xa, wa, ba))
        report(f"fused_dense dgrad {dtype}", maxdiff(di, grads[0]) < 1e-1,
               f"max|diff|={maxdiff(di, grads[0]):.2e}")
        report(f"fused_dense dbias(gelu bwd) {dtype}", maxdiff(db, grads[2]) < 1e-1,
               f"max|diff|={maxdiff(db, grads[2]):.2e}")


TESTS = {
    "rotary_emb": test_rotary,
    "xentropy_cuda_lib": test_xentropy,
    "dropout_layer_norm": test_layer_norm,
    "fused_dense_lib": test_fused_dense,
}

if __name__ == "__main__":
    only = sys.argv[1:] if len(sys.argv) > 1 else list(TESTS)
    failed = 0
    for name in only:
        try:
            TESTS[name]()
        except Exception as e:
            import traceback; traceback.print_exc()
            report(f"{name} (exception)", False, str(e))
    for name, ok, detail in RESULTS:
        if not ok:
            failed += 1
    print(f"\nTOTAL: {len(RESULTS)} checks, {failed} failed")
    sys.exit(1 if failed else 0)