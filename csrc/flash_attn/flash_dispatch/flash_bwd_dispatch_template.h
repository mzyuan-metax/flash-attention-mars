#pragma once

#include <cuda.h>
#include <set>
#include <iostream>
#include <cstdlib>
#include "flash_parameter.h"
#include "static_switch.h"

using namespace hcFlashAttn;

namespace Htcore1000 {

template<
    int kHeadDim,
    int kBlockM,
    int kBlockN,
    int kNWarps,
    int AtomLayoutMSdP,
    int AtomLayoutNdKV,
    int AtomLayoutMdQ,
    bool Is_V_in_regs,
    bool Is_K_in_regs,
    bool No_double_buffer,
    typename elem_type,
    int kHeadDimV = kHeadDim
>
void run_flash_bwd_template(Flash_bwd_params &params, hcFlashAttn::Flash_launch_params& launch_params, cudaStream_t stream);

}

namespace Htcore1500 {

template<
    int kHeadDim,
    int kBlockM,
    int kBlockN,
    int kNWarps,
    int AtomLayoutMSdP,
    int AtomLayoutNdKV,
    int AtomLayoutMdQ,
    bool Is_V_in_regs,
    bool Is_K_in_regs,
    bool No_double_buffer,
    typename elem_type,
    int kHeadDimV = kHeadDim
>
void run_flash_bwd_template(Flash_bwd_params &params, hcFlashAttn::Flash_launch_params& launch_params, cudaStream_t stream);

}

enum class FlashBwdKernels {
    kBwdKernel_hdim128_32x64_256,
    kBwdKernel_hdim128_32x128_512,
    kBwdKernel_hdim96_32x64_256,
    kBwdKernel_hdim96_16x64_128,
};

__inline__ FlashBwdKernels flash_bwd_kernel_select_hdim128(const Flash_bwd_params &params) {
    if ((params.seqlen_k == 4096 && params.b == 2 && params.h_k == 56 && params.is_causal && !params.deterministic) ||          // deepseek
        ((params.seqlen_k == 8192 || params.seqlen_k == 4096) && params.b == 1 && params.is_causal && params.deterministic) ||  // gpt moe 567B or 70B
        (params.seqlen_k == 2623 && params.is_causal && params.deterministic) ||
        (params.seqlen_k == 8192 && params.seqlen_q == 8192) ||      // C500-28741
        (params.seqlen_k == 32768)) {
        return FlashBwdKernels::kBwdKernel_hdim128_32x128_512;
    } else {
        return FlashBwdKernels::kBwdKernel_hdim128_32x64_256;
    }
}

// ---- backward config selector (tuning layer) ----------------------------
// MHA_BWD_CFG overrides the per-(arch, head_dim) default backward kernel
// config for benchmarking / tuning. Valid cfg values are the switch branches
// in run_mha_bwd_dispatch<...>.
inline int bwd_cfg_selector() {
    const char* v = std::getenv("MHA_BWD_CFG");
    if (v != nullptr && v[0] != '\0') return atoi(v);
    // Tuned default (Mars GPU sweep, head_dim 64/128): cfg 1 = m32n128 8-warp
    // for d=128 (m16n128 for d=64) beats the historical m32n64 / m64n64 default
    // (fwdbwd up to +36%). See mars/reports/PERFORMANCE.md.
    return 1;
}

__inline__ FlashBwdKernels flash_bwd_kernel_select_hdim96(const Flash_bwd_params &params) {
    // when seqlen_q = 64 and seqlen_k in this set, use 16x64 can get better perf in scy case
    std::set<int> seqlen_k_set{235, 299, 363, 427, 555, 619, 683, 747, 811, 875, 939, 1195, 1323, 1643};
    if (params.seqlen_q == 64 && seqlen_k_set.count(params.seqlen_k) > 0) {
        return FlashBwdKernels::kBwdKernel_hdim96_16x64_128;
    } else {
        return FlashBwdKernels::kBwdKernel_hdim96_32x64_256;
    }
}


template<int Headdim, Arch arch>
inline void run_mha_bwd_dispatch(Flash_bwd_params &params, cudaStream_t stream);

template<>
inline void run_mha_bwd_dispatch<0, Arch::htcore1000>(Flash_bwd_params &params, cudaStream_t stream){
    std::cerr << "Error: HDIM of bwd is set to 0. Ensure that this configuration is only used in a development environment." << std::endl;
    return;
}

template<>
inline void run_mha_bwd_dispatch<0, Arch::htcore1500>(Flash_bwd_params &params, cudaStream_t stream){
    std::cerr << "Error: HDIM of bwd is set to 0. Ensure that this configuration is only used in a development environment." << std::endl;
    return;
}


#if CHECK_HDIM(32)
template<>
inline void run_mha_bwd_dispatch<32, Arch::htcore1000>(Flash_bwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 32;
    hcFlashAttn::Flash_launch_params launch_params;
    launch_params.performance_mode = false;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1000::run_flash_bwd_template<Headdim, 32, 128, 4, 2, 2, 2, true, true, true, elem_type>(params, launch_params,stream);
    });
}

template<>
inline void run_mha_bwd_dispatch<32, Arch::htcore1500>(Flash_bwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 32;
    hcFlashAttn::Flash_launch_params launch_params;
    launch_params.performance_mode = false;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1500::run_flash_bwd_template<Headdim, 32, 128, 4, 2, 2, 2, true, true, true, elem_type>(params, launch_params,stream);
    });
}

#endif

#if CHECK_HDIM(64)
template<>
inline void run_mha_bwd_dispatch<64, Arch::htcore1000>(Flash_bwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 64;
    hcFlashAttn::Flash_launch_params launch_params;
    launch_params.performance_mode = false;
    const int cfg = bwd_cfg_selector();
    FP16_SWITCH(!params.is_bf16, [&] {
        switch (cfg) {
        case 1:
            Htcore1000::run_flash_bwd_template<Headdim, 16, 128, 4, 1, 1, 1, true, true, true, elem_type>(params, launch_params, stream);
            break;
        default:
            Htcore1000::run_flash_bwd_template<Headdim, 64, 64, 4, 4, 1, 4, true, true, true, elem_type>(params, launch_params, stream);
            break;
        }
    });
}

template<>
inline void run_mha_bwd_dispatch<64, Arch::htcore1500>(Flash_bwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 64;
    hcFlashAttn::Flash_launch_params launch_params;
    launch_params.performance_mode = false;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1500::run_flash_bwd_template<Headdim, 64, 64, 4, 4, 1, 4, true, true, true, elem_type>(params, launch_params, stream);
    });
}

#endif

#if CHECK_HDIM(96)
template<>
inline void run_mha_bwd_dispatch<96, Arch::htcore1000>(Flash_bwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 96;
    hcFlashAttn::Flash_launch_params launch_params;
    launch_params.performance_mode = false;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1000::run_flash_bwd_template<Headdim, 32, 64, 4, 2, 2, 2, true, true, true, elem_type>(params, launch_params, stream);
    });
}

template<>
inline void run_mha_bwd_dispatch<96, Arch::htcore1500>(Flash_bwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 96;
    hcFlashAttn::Flash_launch_params launch_params;
    launch_params.performance_mode = false;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1500::run_flash_bwd_template<Headdim, 32, 64, 4, 2, 2, 2, true, true, true, elem_type>(params, launch_params, stream);
    });
}

#endif

#if CHECK_HDIM(128)
template<>
inline void run_mha_bwd_dispatch<128, Arch::htcore1000>(Flash_bwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 128;
    hcFlashAttn::Flash_launch_params launch_params;
    launch_params.performance_mode = false;
    const int cfg = bwd_cfg_selector();
#ifdef __USE_128_32x32
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1000::run_flash_bwd_template<Headdim, 32, 32, 2, 2, 2, 2, true, true, true, elem_type>(params, launch_params, stream);
    });
#else
    FP16_SWITCH(!params.is_bf16, [&] {
        switch (cfg) {
        case 1:
            Htcore1000::run_flash_bwd_template<Headdim, 32, 128, 8, 2, 4, 2, true, true, true, elem_type>(params, launch_params, stream);
            break;
        default:
            Htcore1000::run_flash_bwd_template<Headdim, 32, 64, 4, 2, 2, 2, true, false, true, elem_type>(params, launch_params, stream);
            break;
        }
    });
#endif
}

template <>
inline void run_mha_bwd_dispatch<128, Arch::htcore1500>(Flash_bwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 128;
    hcFlashAttn::Flash_launch_params launch_params;
    launch_params.performance_mode = false;
    FP16_SWITCH(!params.is_bf16, [&] {
        // Htcore1500::run_flash_bwd_template<Headdim, 64, 128, 8, 1, 2, 1,  true, true, false, elem_type>(
        //     params, launch_params, stream); // private mem
        Htcore1500::run_flash_bwd_template<Headdim, 32, 64, 4, 2, 2, 1, true, true, false, elem_type>(
            params, launch_params, stream);
    });
}
#endif



#if CHECK_HDIM(160)
template<>
inline void run_mha_bwd_dispatch<160, Arch::htcore1000>(Flash_bwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 160;
    hcFlashAttn::Flash_launch_params launch_params;
    launch_params.performance_mode = false;
    // [0619] in hpcc, only 32x32 tile support hdim%32 == 0 for now
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1000::run_flash_bwd_template<Headdim, 32, 32, 2, 2, 2, 2, true, true, true, elem_type>(params, launch_params, stream);
    });
}

template<>
inline void run_mha_bwd_dispatch<160, Arch::htcore1500>(Flash_bwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 160;
    hcFlashAttn::Flash_launch_params launch_params;
    launch_params.performance_mode = false;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1500::run_flash_bwd_template<Headdim, 32, 32, 2, 2, 2, 2, true, true, true, elem_type>(params, launch_params, stream);
    });
}

#endif

#if CHECK_HDIM(192)
template<>
inline void run_mha_bwd_dispatch<192, Arch::htcore1000>(Flash_bwd_params &params, cudaStream_t stream) {
    constexpr static int HeaddimQ = 192;
    hcFlashAttn::Flash_launch_params launch_params;
    launch_params.performance_mode = false;
    FP16_SWITCH(!params.is_bf16, [&] {
        if (params.d_value_rounded == 128) { // only for hdim_q = 192 and hdim_v = 128
            constexpr static int HeaddimV = 128;
            Htcore1000::run_flash_bwd_template<HeaddimQ, 32, 64, 8, 2, 2, 2, true, true, true, elem_type, HeaddimV>(params, launch_params, stream);
        } else {
            Htcore1000::run_flash_bwd_template<HeaddimQ, 32, 32, 4, 2, 1, 2, true, true, true, elem_type>(params, launch_params, stream);
        }
    });
}

template<>
inline void run_mha_bwd_dispatch<192, Arch::htcore1500>(Flash_bwd_params &params, cudaStream_t stream) {
    constexpr static int HeaddimQ = 192;
    hcFlashAttn::Flash_launch_params launch_params;
    launch_params.performance_mode = false;
    FP16_SWITCH(!params.is_bf16, [&] {
        if (params.d_value_rounded == 128) { // only for hdim_q = 192 and hdim_v = 128
            constexpr static int HeaddimV = 128;
            // Htcore1500::run_flash_bwd_template<HeaddimQ, 32, 64, 8, 2, 2, 2, true, true, true, elem_type, HeaddimV>(params, launch_params, stream);//49
            Htcore1500::run_flash_bwd_template<HeaddimQ, 32, 64, 4, 1, 2, 1, true, true, false, elem_type, HeaddimV>(params, launch_params, stream);//66
            // Htcore1500::run_flash_bwd_template<HeaddimQ, 64, 64, 8, 2, 4, 2, true, true, false, elem_type, HeaddimV>(params, launch_params, stream);
        } else {
            // Htcore1500::run_flash_bwd_template<HeaddimQ, 32, 64, 8, 2, 2, 2, true, true, true, elem_type>(params, launch_params, stream);//43
            // Htcore1500::run_flash_bwd_template<HeaddimQ, 64, 64, 8, 2, 2, 2, true, true, false, elem_type>(params, launch_params, stream);//46
            Htcore1500::run_flash_bwd_template<HeaddimQ, 64, 64, 8, 2, 4, 2, true, true, false, elem_type>(params, launch_params, stream);//52
            // Htcore1500::run_flash_bwd_template<HeaddimQ, 32, 32, 4, 2, 2, 2, true, true, false, elem_type>(params, launch_params, stream);//47
        }
    });
}

#endif


#if CHECK_HDIM(256)
template<>
inline void run_mha_bwd_dispatch<256, Arch::htcore1000>(Flash_bwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 256;
    hcFlashAttn::Flash_launch_params launch_params;
    launch_params.performance_mode = false;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1000::run_flash_bwd_template<Headdim, 32, 32, 8, 2, 2, 2, true, true, true, elem_type>(params, launch_params, stream);
    });
}

template<>
inline void run_mha_bwd_dispatch<256, Arch::htcore1500>(Flash_bwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 256;
    hcFlashAttn::Flash_launch_params launch_params;
    launch_params.performance_mode = false;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1500::run_flash_bwd_template<Headdim, 32, 32, 4, 2, 2, 2, true, true, false, elem_type>(params, launch_params, stream);//30,pm12(C500 27)
        // Htcore1500::run_flash_bwd_template<Headdim, 32, 32, 8, 2, 2, 2, true, true, false, elem_type>(params, launch_params, stream);//
    });
}

#endif

#if CHECK_HDIM(512)
template<>
inline void run_mha_bwd_dispatch<512, Arch::htcore1000>(Flash_bwd_params &params, cudaStream_t stream) {
    std::cerr << "HDIM is set to 0. Not support bwd of headdim 512." << std::endl;
    return;
}

template<>
inline void run_mha_bwd_dispatch<512, Arch::htcore1500>(Flash_bwd_params &params, cudaStream_t stream) {
    std::cerr << "Htcore1500 currently does not support headdim 512." << std::endl;
    return;
}

#endif
