/******************************************************************************
 * Copyright (c) 2023, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cuda.h>
#include <iostream>
#include <cstdlib>
#include "flash_parameter.h"
#include "../utils/static_switch.h"
#define HDIM_ALL

using namespace hcFlashAttn;

namespace Htcore1000 {

template<
    int kHeadDim,
    int kBlockM,
    int kBlockN,
    int kNWarps,
    bool Is_Q_in_regs,
    bool Share_Q_K_smem,
    typename elem_type,
    int kHeadDimV = kHeadDim
>
void run_flash_fwd_template(Flash_fwd_params &params, hcFlashAttn::Flash_launch_params& launch_params, cudaStream_t stream);

template<
    int kHeadDim,
    int kBlockM,
    int kBlockN,
    int kNWarps,
    bool Is_Q_in_regs,
    bool Share_Q_K_smem,
    typename elem_type,
    int kHeadDimV = kHeadDim
>
void run_flash_splitkv_fwd_template(Flash_fwd_params &params, hcFlashAttn::Flash_launch_params& launch_params, cudaStream_t stream);

}

namespace Htcore1500 {

template<
    int kHeadDim,
    int kBlockM,
    int kBlockN,
    int kNWarps,
    bool Is_Q_in_regs,
    bool Share_Q_K_smem,
    typename elem_type,
    int kHeadDimV = kHeadDim
>
void run_flash_fwd_template(Flash_fwd_params &params, hcFlashAttn::Flash_launch_params& launch_params, cudaStream_t stream);

template<
    int kHeadDim,
    int kBlockM,
    int kBlockN,
    int kNWarps,
    bool Is_Q_in_regs,
    bool Share_Q_K_smem,
    typename elem_type,
    int kHeadDimV = kHeadDim
>
void run_flash_splitkv_fwd_template(Flash_fwd_params &params, hcFlashAttn::Flash_launch_params& launch_params, cudaStream_t stream);

}

namespace hcFlashAttn {
inline int fwd_cfg_selector(int /*headdim*/, Arch /*arch*/) {
    const char* v = std::getenv("MHA_FWD_CFG");
    if (v != nullptr && v[0] != '\0') return atoi(v);
    // Tuned default (Mars GPU sweep, head_dim 64/128): cfg 1 = tile m128n64
    // 4-warp beats the previous m64n64 default on every measured shape
    // (up to +42% at d=128). See mars/reports/PERFORMANCE.md.
    return 1;
}


    template<int Headdim, Arch arch>
    inline void run_mha_fwd_splitkv_dispatch(Flash_fwd_params &params, const cudaStream_t stream) {
        if constexpr (Headdim == 0) {
            std::cerr << "Error: HDIM of fwd is set to 0. Ensure that this configuration is only used in a development environment." << std::endl;
            return;
        }
        Flash_launch_params launch_params;

        constexpr static int kBlockM = 64;  // Fixed for all head dimensions
        constexpr static int kBlockN = 64;
        FP16_SWITCH(!params.is_bf16, [&] {
            launch_params.block_type = 2;
            if constexpr (arch == Arch::htcore1000) {
                Htcore1000::run_flash_splitkv_fwd_template<Headdim, kBlockM, kBlockN, 4, true, true, elem_type>(params, launch_params, stream);
            }
        });
    }

    #if CHECK_HDIM(32)
    template<>
    inline void run_mha_fwd_splitkv_dispatch<32, Arch::htcore1000>(Flash_fwd_params &params, const cudaStream_t stream) {
        Flash_launch_params launch_params;
        constexpr static int Headdim = 32;

        constexpr static int kBlockM = 64;
        constexpr static int kBlockN = 64;
        FP16_SWITCH(!params.is_bf16, [&] {
            launch_params.block_type = 2;
            Htcore1000::run_flash_splitkv_fwd_template<Headdim, kBlockM, kBlockN, 4, true, true, elem_type>(params, launch_params, stream);
        });
    }

    template<>
    inline void run_mha_fwd_splitkv_dispatch<32, Arch::htcore1500>(Flash_fwd_params &params, const cudaStream_t stream) {
        Flash_launch_params launch_params;
        constexpr static int Headdim = 32;

        constexpr static int kBlockM = 64;
        constexpr static int kBlockN = 64;
        FP16_SWITCH(!params.is_bf16, [&] {
            launch_params.block_type = 2;
            Htcore1500::run_flash_splitkv_fwd_template<Headdim, kBlockM, kBlockN, 4, true, true, elem_type>(params, launch_params, stream);
        });
    }
    #endif

    #if CHECK_HDIM(64)
    template<>
    inline void run_mha_fwd_splitkv_dispatch<64, Arch::htcore1000>(Flash_fwd_params &params, const cudaStream_t stream) {
        Flash_launch_params launch_params;
        constexpr static int Headdim = 64;

        constexpr static int kBlockM = 64;
        constexpr static int kBlockN = 64;
        FP16_SWITCH(!params.is_bf16, [&] {
            launch_params.block_type = 2;
            Htcore1000::run_flash_splitkv_fwd_template<Headdim, kBlockM, kBlockN, 4, true, true, elem_type>(params, launch_params, stream);
        });
    }

    template<>
    inline void run_mha_fwd_splitkv_dispatch<64, Arch::htcore1500>(Flash_fwd_params &params, const cudaStream_t stream) {
        Flash_launch_params launch_params;
        constexpr static int Headdim = 64;

        constexpr static int kBlockM = 128;
        constexpr static int kBlockN = 64;
        FP16_SWITCH(!params.is_bf16, [&] {
            launch_params.block_type = 2;
            Htcore1500::run_flash_splitkv_fwd_template<Headdim, kBlockM, kBlockN, 4, false, false, elem_type>(params, launch_params, stream);
        });
    }
    #endif

    #if CHECK_HDIM(96)
    template<>
    inline void run_mha_fwd_splitkv_dispatch<96, Arch::htcore1000>(Flash_fwd_params &params, const cudaStream_t stream) {
        Flash_launch_params launch_params;
        constexpr static int Headdim = 96;

        constexpr static int kBlockM = 64;
        constexpr static int kBlockN = 64;
        FP16_SWITCH(!params.is_bf16, [&] {
            launch_params.block_type = 2;
            Htcore1000::run_flash_splitkv_fwd_template<Headdim, kBlockM, kBlockN, 4, true, true, elem_type>(params, launch_params, stream);
        });
    }

    template<>
    inline void run_mha_fwd_splitkv_dispatch<96, Arch::htcore1500>(Flash_fwd_params &params, const cudaStream_t stream) {
        Flash_launch_params launch_params;
        constexpr static int Headdim = 96;

        constexpr static int kBlockM = 64;
        constexpr static int kBlockN = 64;
        FP16_SWITCH(!params.is_bf16, [&] {
            launch_params.block_type = 2;
            Htcore1500::run_flash_splitkv_fwd_template<Headdim, kBlockM, kBlockN, 4, true, true, elem_type>(params, launch_params, stream);
        });
    }
    #endif

    #if CHECK_HDIM(128)
    template<>
    inline void run_mha_fwd_splitkv_dispatch<128, Arch::htcore1000>(Flash_fwd_params &params, const cudaStream_t stream) {
        Flash_launch_params launch_params;
        constexpr static int Headdim = 128;

        constexpr static int kBlockM = 64;
        constexpr static int kBlockN = 64;
        FP16_SWITCH(!params.is_bf16, [&] {
            launch_params.block_type = 2;
            Htcore1000::run_flash_splitkv_fwd_template<Headdim, kBlockM, kBlockN, 4, true, true, elem_type>(params, launch_params, stream);
        });
    }

    template<>
    inline void run_mha_fwd_splitkv_dispatch<128, Arch::htcore1500>(Flash_fwd_params &params, const cudaStream_t stream) {
        Flash_launch_params launch_params;
        constexpr static int Headdim = 128;

        if (params.seqlen_q <= 32) {
            FP16_SWITCH(!params.is_bf16, [&] {
                launch_params.block_type = 2;
                Htcore1500::run_flash_splitkv_fwd_template<Headdim, 16, 32, 1, true, true, elem_type>(params, launch_params, stream);
            });
        } else {
            FP16_SWITCH(!params.is_bf16, [&] {
                launch_params.block_type = 2;
                Htcore1500::run_flash_splitkv_fwd_template<Headdim, 128, 64, 4, true, true, elem_type>(params, launch_params, stream);
            });
        }
    }
    #endif

    #if CHECK_HDIM(160)
    template<>
    inline void run_mha_fwd_splitkv_dispatch<160, Arch::htcore1000>(Flash_fwd_params &params, const cudaStream_t stream) {
        Flash_launch_params launch_params;
        constexpr static int Headdim = 160;

        constexpr static int kBlockM = 64;
        constexpr static int kBlockN = 64;
        FP16_SWITCH(!params.is_bf16, [&] {
            launch_params.block_type = 2;
            Htcore1000::run_flash_splitkv_fwd_template<Headdim, kBlockM, kBlockN, 4, true, true, elem_type>(params, launch_params, stream);
        });
    }

    template<>
    inline void run_mha_fwd_splitkv_dispatch<160, Arch::htcore1500>(Flash_fwd_params &params, const cudaStream_t stream) {
        Flash_launch_params launch_params;
        constexpr static int Headdim = 160;

        constexpr static int kBlockM = 64;
        constexpr static int kBlockN = 64;
        FP16_SWITCH(!params.is_bf16, [&] {
            launch_params.block_type = 2;
            Htcore1500::run_flash_splitkv_fwd_template<Headdim, kBlockM, kBlockN, 4, true, true, elem_type>(params, launch_params, stream);
        });
    }
    #endif

    #if CHECK_HDIM(192)
    template<>
    inline void run_mha_fwd_splitkv_dispatch<192, Arch::htcore1000>(Flash_fwd_params &params, const cudaStream_t stream) {
        Flash_launch_params launch_params;
        constexpr static int Headdim = 192;

        constexpr static int kBlockM = 64;
        constexpr static int kBlockN = 64;
        FP16_SWITCH(!params.is_bf16, [&] {
                launch_params.block_type = 2;
                Htcore1000::run_flash_splitkv_fwd_template<Headdim, kBlockM, kBlockN, 4, true, true, elem_type>(params, launch_params, stream);
        });
    }

    template<>
    inline void run_mha_fwd_splitkv_dispatch<192, Arch::htcore1500>(Flash_fwd_params &params, const cudaStream_t stream) {
        Flash_launch_params launch_params;
        constexpr static int Headdim = 192;

        constexpr static int kBlockM = 128;
        constexpr static int kBlockN = 64;
        FP16_SWITCH(!params.is_bf16, [&] {
            launch_params.block_type = 2;
            Htcore1500::run_flash_splitkv_fwd_template<Headdim, kBlockM, kBlockN, 4, false, false, elem_type>(params, launch_params, stream);
        });
    }
    #endif

    #if CHECK_HDIM(256)
    template<>
    inline void run_mha_fwd_splitkv_dispatch<256, Arch::htcore1000>(Flash_fwd_params &params, const cudaStream_t stream) {
        Flash_launch_params launch_params;
        constexpr static int Headdim = 256;

        constexpr static int kBlockM = 64;
        constexpr static int kBlockN = 64;
        FP16_SWITCH(!params.is_bf16, [&] {
            launch_params.block_type = 2;
            Htcore1000::run_flash_splitkv_fwd_template<Headdim, kBlockM, kBlockN, 4, true, true, elem_type>(params, launch_params, stream);
        });
    }

    template<>
    inline void run_mha_fwd_splitkv_dispatch<256, Arch::htcore1500>(Flash_fwd_params &params, const cudaStream_t stream) {
        Flash_launch_params launch_params;
        constexpr static int Headdim = 256;

        constexpr static int kBlockM = 128;
        constexpr static int kBlockN = 64;
        FP16_SWITCH(!params.is_bf16, [&] {
            launch_params.block_type = 2;
            Htcore1500::run_flash_splitkv_fwd_template<Headdim, kBlockM, kBlockN, 4, false, false, elem_type>(params, launch_params, stream);
        });
    }
    #endif

    #if CHECK_HDIM(512)
    template<>
    inline void run_mha_fwd_splitkv_dispatch<512, Arch::htcore1000>(Flash_fwd_params &params, const cudaStream_t stream) {
        Flash_launch_params launch_params;
        constexpr static int Headdim = 512;

        constexpr static int kBlockM = 32;
        constexpr static int kBlockN = 32;
        FP16_SWITCH(!params.is_bf16, [&] {
            launch_params.block_type = 2;
            Htcore1000::run_flash_splitkv_fwd_template<Headdim, kBlockM, kBlockN, 2, true, true, elem_type>(params, launch_params, stream);
        });
    }

    template<>
    inline void run_mha_fwd_splitkv_dispatch<512, Arch::htcore1500>(Flash_fwd_params &params, cudaStream_t stream) {
        std::cerr << "Htcore1500 splitkv currently does not support headdim 512." << std::endl;
        return;
    }
    #endif

} // namespace hcFlashAttn end



template<int Headdim, Arch arch>
inline void run_mha_fwd_dispatch(Flash_fwd_params &params, cudaStream_t stream);

// ---- forward config selector (tuning layer) -------------------------------
// Each (arch, head_dim) dispatches to one compiled kernel config by default;
// MHA_FWD_CFG=<n> overrides for benchmarking / tuning. Valid values per config
// are listed in the switch branches of run_mha_fwd_dispatch.
template<>
inline void run_mha_fwd_dispatch<0, Arch::htcore1000>(Flash_fwd_params &params, cudaStream_t stream){
    std::cerr << "Error: HDIM of fwd is set to 0. Ensure that this configuration is only used in a development environment." << std::endl;
    return;
}

template<>
inline void run_mha_fwd_dispatch<0, Arch::htcore1500>(Flash_fwd_params &params, cudaStream_t stream){
    std::cerr << "Error: HDIM of fwd is set to 0. Ensure that this configuration is only used in a development environment." << std::endl;
    return;
}

#if CHECK_HDIM(32)
template<>
inline void run_mha_fwd_dispatch<32, Arch::htcore1000>(Flash_fwd_params &params, cudaStream_t stream){
    constexpr static int Headdim = 32;
    Flash_launch_params launch_params;
    launch_params.rowblock_parallel = 0;
    launch_params.block_type = 5;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1000::run_flash_fwd_template<Headdim, 128, 128, 4, true, true, elem_type>(params, launch_params, stream);
    });
}

template<>
inline void run_mha_fwd_dispatch<32, Arch::htcore1500>(Flash_fwd_params &params, cudaStream_t stream){
    constexpr static int Headdim = 32;
    Flash_launch_params launch_params;
    launch_params.rowblock_parallel = 0;
    launch_params.block_type = 5;
    if (params.p_dropout < 1.0f) {
        FP16_SWITCH(!params.is_bf16, [&] {
            Htcore1500::run_flash_fwd_template<Headdim, 128, 64, 4, true, true, elem_type>(params, launch_params, stream);
        });
    } else {
        FP16_SWITCH(!params.is_bf16, [&] {
            Htcore1500::run_flash_fwd_template<Headdim, 128, 128, 4, true, true, elem_type>(params, launch_params, stream);
        });
    }

}

#endif

#if CHECK_HDIM(64)
template<>
inline void run_mha_fwd_dispatch<64, Arch::htcore1000>(Flash_fwd_params &params, cudaStream_t stream){
    constexpr static int Headdim = 64;
    Flash_launch_params launch_params;
    launch_params.rowblock_parallel = 0;
    launch_params.block_type = 5;
    const int cfg = fwd_cfg_selector(64, Arch::htcore1000);
    FP16_SWITCH(!params.is_bf16, [&] {
        switch (cfg) {
        case 1:
            Htcore1000::run_flash_fwd_template<Headdim, 128, 64, 4, true, true, elem_type>(params, launch_params, stream);
            break;
        case 2:
            Htcore1000::run_flash_fwd_template<Headdim, 128, 128, 4, true, true, elem_type>(params, launch_params, stream);
            break;
        case 3:
            Htcore1000::run_flash_fwd_template<Headdim, 32, 32, 2, true, true, elem_type>(params, launch_params, stream);
            break;
        case 4:
            Htcore1000::run_flash_fwd_template<Headdim, 16, 16, 1, true, true, elem_type>(params, launch_params, stream);
            break;
        default:
            Htcore1000::run_flash_fwd_template<Headdim, 64, 64, 4, true, true, elem_type>(params, launch_params, stream);
            break;
        }
    });
}

template<>
inline void run_mha_fwd_dispatch<64, Arch::htcore1500>(Flash_fwd_params &params, cudaStream_t stream){
    constexpr static int Headdim = 64;
    Flash_launch_params launch_params;
    launch_params.rowblock_parallel = 0;
    launch_params.block_type = 5;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1500::run_flash_fwd_template<Headdim, 128, 64, 4, false, false, elem_type>(params, launch_params, stream);
    });
}

#endif

#if CHECK_HDIM(96)
template<>
inline void run_mha_fwd_dispatch<96, Arch::htcore1000>(Flash_fwd_params &params, cudaStream_t stream){
    constexpr static int Headdim = 96;
    Flash_launch_params launch_params;
    launch_params.rowblock_parallel = 0;
    launch_params.block_type = 5;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1000::run_flash_fwd_template<Headdim, 128, 64, 4, true, true, elem_type>(params, launch_params, stream);
    });
}

template<>
inline void run_mha_fwd_dispatch<96, Arch::htcore1500>(Flash_fwd_params &params, cudaStream_t stream){
    constexpr static int Headdim = 96;
    Flash_launch_params launch_params;
    launch_params.rowblock_parallel = 0;
    launch_params.block_type = 5;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1500::run_flash_fwd_template<Headdim, 128, 64, 4, true, true, elem_type>(params, launch_params, stream);
    });
}

#endif

#if CHECK_HDIM(128)
template<>
inline void run_mha_fwd_dispatch<128, Arch::htcore1000>(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 128;
    Flash_launch_params launch_params;
    launch_params.rowblock_parallel = 0;
    launch_params.block_type = 5;
    const int cfg = fwd_cfg_selector(128, Arch::htcore1000);
    FP16_SWITCH(!params.is_bf16, [&] {
        switch (cfg) {
        case 1:
            Htcore1000::run_flash_fwd_template<Headdim, 128, 64, 4, true, true, elem_type>(params, launch_params, stream);
            break;
        case 2:
            Htcore1000::run_flash_fwd_template<Headdim, 128, 32, 4, true, true, elem_type>(params, launch_params, stream);
            break;
        case 3:
            Htcore1000::run_flash_fwd_template<Headdim, 64, 32, 4, true, true, elem_type>(params, launch_params, stream);
            break;
        default:
            Htcore1000::run_flash_fwd_template<Headdim, 64, 64, 4, true, true, elem_type>(params, launch_params, stream);
            break;
        }
    });
}

template<>
inline void run_mha_fwd_dispatch<128, Arch::htcore1500>(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 128;
    Flash_launch_params launch_params;
    launch_params.rowblock_parallel = 0;
    launch_params.block_type = 5;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1500::run_flash_fwd_template<Headdim, 128, 64, 4, true, true, elem_type>(params, launch_params, stream);
    });
}
#endif

#if CHECK_HDIM(160)
template<>
inline void run_mha_fwd_dispatch<160, Arch::htcore1000>(Flash_fwd_params &params, cudaStream_t stream){
    constexpr static int Headdim = 160;
    Flash_launch_params launch_params;
    launch_params.rowblock_parallel = 0;
    launch_params.block_type = 5;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1000::run_flash_fwd_template<Headdim, 64, 32, 4, true, true, elem_type>(params, launch_params, stream);
    });
}

template<>
inline void run_mha_fwd_dispatch<160, Arch::htcore1500>(Flash_fwd_params &params, cudaStream_t stream){
    constexpr static int Headdim = 160;
    Flash_launch_params launch_params;
    launch_params.rowblock_parallel = 0;
    launch_params.block_type = 5;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1500::run_flash_fwd_template<Headdim, 128, 64, 4, true, true, elem_type>(params, launch_params, stream);
    });
}

#endif

#if CHECK_HDIM(192)
template<>
inline void run_mha_fwd_dispatch<192, Arch::htcore1000>(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 192;
    Flash_launch_params launch_params;
    launch_params.rowblock_parallel = 0;
    launch_params.block_type = 5;
    FP16_SWITCH(!params.is_bf16, [&] {
        if(params.d_value_rounded == 128) { // only for hdim_q = 192 and hdim_v = 128
            // available traits: [64,64,4], [64,32,4], [128,64,4], [128,64,8]
            Htcore1000::run_flash_fwd_template<Headdim, 128, 64, 8, true, true, elem_type, 128>(params, launch_params, stream);
        } else {
            Htcore1000::run_flash_fwd_template<Headdim, 64, 64, 4, true, true, elem_type>(params, launch_params, stream);
        }
    });
}

template<>
inline void run_mha_fwd_dispatch<192, Arch::htcore1500>(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 192;
    Flash_launch_params launch_params;
    launch_params.rowblock_parallel = 0;
    launch_params.block_type = 5;
    FP16_SWITCH(!params.is_bf16, [&] {
        if(params.d_value_rounded == 128) { // only for hdim_q = 192 and hdim_v = 128
            Htcore1500::run_flash_fwd_template<Headdim, 128, 64, 8, true, true, elem_type, 128>(params, launch_params, stream);
        } else {
            Htcore1500::run_flash_fwd_template<Headdim, 128, 64, 4, false, false, elem_type>(params, launch_params, stream);
        }
    });
}

#endif

#if CHECK_HDIM(256)
template<>
inline void run_mha_fwd_dispatch<256, Arch::htcore1000>(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 256;
    Flash_launch_params launch_params;
    launch_params.rowblock_parallel = 0;
    launch_params.block_type = 5;
    FP16_SWITCH(!params.is_bf16, [&] {
        bool is_dropout = params.p_dropout < 1.f;
        if (!is_dropout) {
            Htcore1000::run_flash_fwd_template<Headdim, 64, 32, 4, true, true, elem_type>(params, launch_params, stream);
        }
        else {
            Htcore1000::run_flash_fwd_template<Headdim, 64, 64, 4, true, true, elem_type>(params, launch_params, stream);
        }
    });
}

template<>
inline void run_mha_fwd_dispatch<256, Arch::htcore1500>(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 256;
    Flash_launch_params launch_params;
    launch_params.rowblock_parallel = 0;
    launch_params.block_type = 5;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1500::run_flash_fwd_template<Headdim, 128, 64, 4, false, false, elem_type>(params, launch_params, stream);
    });
}

#endif

#if CHECK_HDIM(512)
template<>
inline void run_mha_fwd_dispatch<512, Arch::htcore1000>(Flash_fwd_params &params, cudaStream_t stream) {
    constexpr static int Headdim = 512;
    Flash_launch_params launch_params;
    launch_params.rowblock_parallel = 0;
    launch_params.block_type = 5;
    FP16_SWITCH(!params.is_bf16, [&] {
        Htcore1000::run_flash_fwd_template<Headdim, 64, 32, 8, true, true, elem_type>(params, launch_params, stream);
    });
}

template<>
inline void run_mha_fwd_dispatch<512, Arch::htcore1500>(Flash_fwd_params &params, cudaStream_t stream) {
    std::cerr << "Htcore1500 currently does not support headdim 512." << std::endl;
    return;
}

#endif
