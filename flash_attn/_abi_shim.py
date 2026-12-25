"""ABI shim: upstream flash_attn_2_cuda (2.7.x/2.8.x) call surface on top of the
Mars host extension.

The Mars host extension (flash_attn_2_cuda built from the flash-attention-mars
tree) exposes a superset C ABI:
  - mha_fwd / mha_varlen_fwd take extra `attn_mask` / `s_aux` / `return_max_logit`
    arguments and return extra tensors (padded q/k/v, out_padded, max_logit, ...).
  - mha_bwd takes an extra `attn_mask` argument.
  - mha_fwd_kvcache takes an extra `s_aux` argument.
This module adapts the upstream Python call surface (positional args, in the
order used by upstream flash_attn_interface.py) to the Mars host ABI.

Upstream fwd/varlen_fwd return contract: (out, softmax_lse, S_dmask, rng_state).
Mars host returns:
  fwd:       (out, q_padded, k_padded, v_padded, out_padded, softmax_lse, p, rng_state, attn_mask_padded, max_logit)
  varlen_fwd:(out, q_padded, k_padded, v_padded, out_padded, softmax_lse, p, rng_state, max_logit)
"""

import flash_attn_2_cuda as _real


def fwd(q, k, v, out, alibi_slopes, dropout_p, softmax_scale, causal,
        window_size_left, window_size_right, softcap, return_softmax, generator):
    ret = _real.fwd(q, k, v, out, alibi_slopes, None, dropout_p, softmax_scale,
                    causal, window_size_left, window_size_right, softcap,
                    return_softmax, generator, None, False)
    return ret[0], ret[5], ret[6], ret[7]


def varlen_fwd(q, k, v, out, cu_seqlens_q, cu_seqlens_k, seqused_k, leftpad_k,
               block_table, alibi_slopes, max_seqlen_q, max_seqlen_k, dropout_p,
               softmax_scale, zero_tensors, causal, window_size_left,
               window_size_right, softcap, return_softmax, generator):
    ret = _real.varlen_fwd(q, k, v, out, cu_seqlens_q, cu_seqlens_k, seqused_k,
                           leftpad_k, block_table, alibi_slopes, max_seqlen_q,
                           max_seqlen_k, dropout_p, softmax_scale, zero_tensors,
                           causal, window_size_left, window_size_right, softcap,
                           return_softmax, generator, None, False)
    return ret[0], ret[5], ret[6], ret[7]


def bwd(dout, q, k, v, out, softmax_lse, dq, dk, dv, alibi_slopes, dropout_p,
        softmax_scale, causal, window_size_left, window_size_right, softcap,
        deterministic, generator, rng_state):
    return _real.bwd(dout, q, k, v, out, softmax_lse, dq, dk, dv, alibi_slopes,
                     None, dropout_p, softmax_scale, causal, window_size_left,
                     window_size_right, softcap, deterministic, generator,
                     rng_state)


def varlen_bwd(dout, q, k, v, out, softmax_lse, dq, dk, dv, cu_seqlens_q,
               cu_seqlens_k, alibi_slopes, max_seqlen_q, max_seqlen_k, dropout_p,
               softmax_scale, zero_tensors, causal, window_size_left,
               window_size_right, softcap, deterministic, generator, rng_state):
    return _real.varlen_bwd(dout, q, k, v, out, softmax_lse, dq, dk, dv,
                            cu_seqlens_q, cu_seqlens_k, alibi_slopes, max_seqlen_q,
                            max_seqlen_k, dropout_p, softmax_scale, zero_tensors,
                            causal, window_size_left, window_size_right, softcap,
                            deterministic, generator, rng_state)


def fwd_kvcache(q, k_cache, v_cache, k, v, cache_seqlens, rotary_cos, rotary_sin,
                cache_batch_idx, cache_leftpad, block_table, alibi_slopes, out,
                softmax_scale, causal, window_size_left, window_size_right,
                softcap, rotary_interleaved, num_splits):
    return _real.fwd_kvcache(q, k_cache, v_cache, k, v, cache_seqlens, rotary_cos,
                             rotary_sin, cache_batch_idx, cache_leftpad,
                             block_table, alibi_slopes, out, softmax_scale, causal,
                             window_size_left, window_size_right, softcap,
                             rotary_interleaved, num_splits, None)