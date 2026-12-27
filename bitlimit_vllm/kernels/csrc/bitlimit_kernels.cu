// =============================================================================
// BitLimit Pure-CUDA Inference Kernels
// =============================================================================
#include "bitlimit_kernels.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace bitlimit {

// =============================================================================
// Device Decode Helper & Compact Mode Table
// =============================================================================
__device__ __forceinline__ uint32_t hash_u32_exact(uint32_t y) {
    y = y * 0x9E3779B1u + 0x85EBCA6Bu;
    y ^= (y >> 16);
    y *= 0x7FEB352Du;
    y ^= (y >> 15);
    y *= 0x846CA68Bu;
    y ^= (y >> 16);
    return y;
}

struct ModeParam {
    uint8_t is_v1;
    uint8_t L;
    uint8_t ke;
    uint8_t ko;
    uint8_t u32;
    uint8_t sh_e;
    uint8_t sh_o;
    uint8_t ke_plus_ko;
    uint16_t lut_off;
    uint16_t bits_per_tx;
    uint32_t mask_L;
    uint32_t mask_s_even;
    uint32_t mask_s_odd;
    uint32_t mask_inp_e;
    uint32_t mask_inp_o;
    uint32_t b_mask_e;
    uint32_t b_mask_o;
    uint8_t stride_sh_e;
    uint8_t stride_sh_o;
    uint16_t stride_m1_e;
    uint16_t stride_m1_o;
};

#define MAKE_V2_MODE(L_, KE_, KO_, U32_, LOFF_) { \
    0, (L_), (KE_), (KO_), (U32_), (uint8_t)(32 - (KE_)), (uint8_t)(32 - (KO_)), (uint8_t)((KE_) + (KO_)), \
    (LOFF_), (uint16_t)(16 * ((KE_) + (KO_))), \
    (1u << (L_)) - 1u, (1u << ((L_) - (KE_))) - 1u, (1u << ((L_) - (KO_))) - 1u, \
    (1u << (KE_)) - 1u, (1u << (KO_)) - 1u, \
    ((KE_) >= 2 ? ((1u << ((KE_) - 2)) - 1u) : 0u), \
    ((KO_) >= 2 ? ((1u << ((KO_) - 2)) - 1u) : 0u), \
    (uint8_t)((KE_) >= 2 ? (10 - (KE_)) : 8), \
    (uint8_t)((KO_) >= 2 ? (10 - (KO_)) : 8), \
    (uint16_t)((KE_) >= 2 ? ((256u >> ((KE_) - 2)) - 1u) : 255u), \
    (uint16_t)((KO_) >= 2 ? ((256u >> ((KO_) - 2)) - 1u) : 255u) \
}

#define MAKE_V1_MODE(L_, KE_, KO_, U32_, LOFF_) { \
    1, (L_), (KE_), (KO_), (U32_), (uint8_t)(32 - (KE_)), (uint8_t)(32 - (KO_)), (uint8_t)((KE_) + (KO_)), \
    (LOFF_), (uint16_t)(32 * ((KE_) + (KO_))), \
    (1u << (L_)) - 1u, (1u << ((L_) - (KE_))) - 1u, (1u << ((L_) - (KO_))) - 1u, \
    (1u << (KE_)) - 1u, (1u << (KO_)) - 1u, \
    (1u << ((KE_) - 1)) - 1u, \
    (1u << ((KO_) - 1)) - 1u, \
    (uint8_t)(9 - (KE_)), \
    (uint8_t)(9 - (KO_)), \
    (uint16_t)((256u >> ((KE_) - 1)) - 1u), \
    (uint16_t)((256u >> ((KO_) - 1)) - 1u) \
}

__device__ __constant__ ModeParam c_modes[16] = {
    MAKE_V2_MODE(16, 1, 2, 12,    0), // 0:  0.75
    MAKE_V2_MODE(16, 2, 2, 16,  512), // 1:  1.00
    MAKE_V2_MODE(16, 2, 3, 20, 1024), // 2:  1.25
    MAKE_V2_MODE(17, 3, 3, 24, 1536), // 3:  1.50
    MAKE_V2_MODE(17, 3, 4, 28, 2048), // 4:  1.75
    MAKE_V2_MODE(18, 4, 4, 32, 2560), // 5:  2.00
    MAKE_V2_MODE(18, 4, 5, 36, 3072), // 6:  2.25
    MAKE_V2_MODE(19, 5, 5, 40, 3584), // 7:  2.50
    MAKE_V2_MODE(19, 5, 6, 44, 4096), // 8:  2.75
    MAKE_V1_MODE(17, 3, 3, 48, 4608), // 9:  3.00
    MAKE_V1_MODE(17, 3, 4, 56, 4864), // 10: 3.50
    MAKE_V1_MODE(18, 4, 4, 64, 5120), // 11: 4.00
    MAKE_V1_MODE(19, 5, 5, 80, 5376), // 12: 5.00
    MAKE_V2_MODE(16, 1, 1,  8, 5632), // 13: 0.50
    MAKE_V1_MODE(18, 4, 5, 72, 6144), // 14: 4.50
    MAKE_V1_MODE(20, 6, 6, 96, 6400), // 15: 6.00
};

__device__ __forceinline__ uint32_t extract_msb_bits_coalesced(
    const uint32_t* __restrict__ bs_tile,
    int lane,
    int bit_off,
    int nbits
) {
    if (bit_off + nbits <= 0) return 0u;
    int valid_start = (bit_off < 0) ? 0 : bit_off;
    int actual_bits = (bit_off < 0) ? (bit_off + nbits) : nbits;
    int w = valid_start >> 5;
    int b = valid_start & 31;
    uint32_t hi = __ldg(bs_tile + w * 32 + lane);
    uint32_t lo = (b + actual_bits > 32) ? __ldg(bs_tile + (w + 1) * 32 + lane) : 0u;
    uint32_t aligned = __funnelshift_l(lo, hi, b);
    return aligned >> (32 - actual_bits);
}

__device__ __forceinline__ void decode_v2_fast(
    uint32_t s,
    uint32_t inp,
    int k,
    uint32_t b_mask,
    uint32_t stride_sh,
    uint32_t stride_m1,
    const uint32_t* __restrict__ lut_u32,
    float& c0,
    float& c1
) {
    const uint32_t hs = hash_u32_exact(s);
    uint32_t q_bits, lut_idx;
    if (k == 1) {
        q_bits = (hs & 3u) ^ (inp * 3u);
        lut_idx = hash_u32_exact(s ^ (inp * 0x9E3779B1u)) & 255u;
    } else {
        q_bits = (inp & 3u) ^ (hs & 3u);
        const uint32_t b_idx = (inp >> 2) ^ ((hs >> 2) & b_mask);
        const uint32_t h_off = hash_u32_exact(s ^ (q_bits * 0x9E3779B1u) ^ (b_idx * 0x85EBCA6Bu));
        lut_idx = (b_idx << stride_sh) | (h_off & stride_m1);
    }
    const uint32_t pair = lut_u32[lut_idx];
    const __half2 h2 = *reinterpret_cast<const __half2*>(&pair);
    const float2 f2 = __half22float2(h2);
    c0 = (q_bits & 1u) ? -f2.x : f2.x;
    c1 = (q_bits & 2u) ? -f2.y : f2.y;
}

__device__ __forceinline__ float decode_v1_fast(
    uint32_t s,
    uint32_t inp,
    uint32_t b_mask,
    uint32_t stride_sh,
    uint32_t stride_m1,
    const __half* __restrict__ lut_f16
) {
    const uint32_t hs = hash_u32_exact(s);
    const uint32_t q_bit = (inp & 1u) ^ (hs & 1u);
    const uint32_t b_idx = (inp >> 1) ^ ((hs >> 1) & b_mask);
    const uint32_t h_off = hash_u32_exact(s ^ (q_bit * 0x9E3779B1u) ^ (b_idx * 0x85EBCA6Bu));
    const uint32_t lut_idx = (b_idx << stride_sh) | (h_off & stride_m1);
    const float v = __half2float(lut_f16[lut_idx]);
    return q_bit ? -v : v;
}

// =============================================================================
// Device Inline Helper: 1-Warp Register-Only H_512 Butterfly (ZERO smem/sync!)
// =============================================================================
__device__ __forceinline__ void warp_h512_inplace(float v[16], int lane) {
    #pragma unroll
    for (int r = 0; r < 16; r += 2) {
        float a = v[r], b = v[r + 1];
        v[r] = a + b; v[r + 1] = a - b;
    }
    #pragma unroll
    for (int r = 0; r < 16; r += 4) {
        float a0 = v[r], b0 = v[r + 2], a1 = v[r + 1], b1 = v[r + 3];
        v[r] = a0 + b0; v[r + 2] = a0 - b0;
        v[r + 1] = a1 + b1; v[r + 3] = a1 - b1;
    }
    #pragma unroll
    for (int r = 0; r < 16; r += 8) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float a = v[r + k], b = v[r + k + 4];
            v[r + k] = a + b; v[r + k + 4] = a - b;
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float a = v[k], b = v[k + 8];
        v[k] = a + b; v[k + 8] = a - b;
    }
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float peer = __shfl_xor_sync(0xffffffffu, v[r], mask);
            v[r] = hi ? (peer - v[r]) : (v[r] + peer);
        }
    }
}

__device__ __forceinline__ void store_16_h512_vec(
    const float v[16],
    float scale,
    void* out_base,
    int lane,
    bool out_bf16
) {
    if (out_bf16) {
        uint32_t pk[8];
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            __nv_bfloat162 bf2 = __floats2bfloat162_rn(v[g * 2] * scale, v[g * 2 + 1] * scale);
            pk[g] = *reinterpret_cast<const uint32_t*>(&bf2);
        }
        uint4* dst = reinterpret_cast<uint4*>(out_base) + lane * 2;
        dst[0] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        dst[1] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
    } else {
        float4* dst = reinterpret_cast<float4*>(out_base) + lane * 4;
        dst[0] = make_float4(v[0] * scale,  v[1] * scale,  v[2] * scale,  v[3] * scale);
        dst[1] = make_float4(v[4] * scale,  v[5] * scale,  v[6] * scale,  v[7] * scale);
        dst[2] = make_float4(v[8] * scale,  v[9] * scale,  v[10] * scale, v[11] * scale);
        dst[3] = make_float4(v[12] * scale, v[13] * scale, v[14] * scale, v[15] * scale);
    }
}

// =============================================================================
// Kernel 1: 1-Warp Register-Only Online Input Transform (x * s_r -> H_512)
// =============================================================================
template <bool OUT_BF16>
__global__ void bl_moe_h512_fast_kernel(
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ s_r,
    void* __restrict__ X_rot_out,
    const int B,
    const int K,
    const int nk
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= B * nk) return;
    const int lane = threadIdx.x & 31;
    const int b = warp_id / nk;
    const int blk = warp_id - b * nk;
    const int base = blk * 512;

    const uint4* xv = reinterpret_cast<const uint4*>(X + (size_t)b * K + base) + lane * 2;
    const float4* sv = reinterpret_cast<const float4*>(s_r + base) + lane * 4;
    uint4 x0 = __ldg(xv + 0);
    uint4 x1 = __ldg(xv + 1);
    float4 s0 = __ldg(sv + 0);
    float4 s1 = __ldg(sv + 1);
    float4 s2 = __ldg(sv + 2);
    float4 s3 = __ldg(sv + 3);

    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

    float v[16];
    float2 f;
    f = __bfloat1622float2(xb0[0]); v[0]  = f.x * s0.x; v[1]  = f.y * s0.y;
    f = __bfloat1622float2(xb0[1]); v[2]  = f.x * s0.z; v[3]  = f.y * s0.w;
    f = __bfloat1622float2(xb0[2]); v[4]  = f.x * s1.x; v[5]  = f.y * s1.y;
    f = __bfloat1622float2(xb0[3]); v[6]  = f.x * s1.z; v[7]  = f.y * s1.w;
    f = __bfloat1622float2(xb1[0]); v[8]  = f.x * s2.x; v[9]  = f.y * s2.y;
    f = __bfloat1622float2(xb1[1]); v[10] = f.x * s2.z; v[11] = f.y * s2.w;
    f = __bfloat1622float2(xb1[2]); v[12] = f.x * s3.x; v[13] = f.y * s3.y;
    f = __bfloat1622float2(xb1[3]); v[14] = f.x * s3.z; v[15] = f.y * s3.w;

    warp_h512_inplace(v, lane);

    constexpr float INV_SQRT_512 = 0.044194173824159216f;
    size_t out_off = (size_t)b * K + base;
    if constexpr (OUT_BF16) {
        store_16_h512_vec(v, INV_SQRT_512, reinterpret_cast<__nv_bfloat16*>(X_rot_out) + out_off, lane, true);
    } else {
        store_16_h512_vec(v, INV_SQRT_512, reinterpret_cast<float*>(X_rot_out) + out_off, lane, false);
    }
}

// =============================================================================
// Kernel 2: Fused SwiGLU + Block-512 Transform
// =============================================================================
template <bool OUT_BF16>
__global__ void bl_moe_fused_swiglu_h512_kernel(
    const __nv_bfloat16* __restrict__ gu_out,
    const float* __restrict__ dn_s_r,
    void* __restrict__ mid_rot_out,
    const int num_slots
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= num_slots) return;
    const int lane = threadIdx.x & 31;

    const __nv_bfloat16* row = gu_out + (size_t)warp_id * 1024;
    const uint4* gv = reinterpret_cast<const uint4*>(row) + lane * 2;
    const uint4* uv = reinterpret_cast<const uint4*>(row + 512) + lane * 2;
    const float4* sv = reinterpret_cast<const float4*>(dn_s_r) + lane * 4;

    uint4 g0 = __ldg(gv + 0), g1 = __ldg(gv + 1);
    uint4 u0 = __ldg(uv + 0), u1 = __ldg(uv + 1);
    float4 s0 = __ldg(sv + 0), s1 = __ldg(sv + 1), s2 = __ldg(sv + 2), s3 = __ldg(sv + 3);

    const __nv_bfloat162* gb0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const __nv_bfloat162* gb1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
    const __nv_bfloat162* ub0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* ub1 = reinterpret_cast<const __nv_bfloat162*>(&u1);

    auto swiglu_bf16 = [](float g, float u) -> float {
        float m = (g / (1.0f + expf(-g))) * u;
        return __bfloat162float(__float2bfloat16(m));
    };

    float v[16];
    float2 gf, uf;
    gf = __bfloat1622float2(gb0[0]); uf = __bfloat1622float2(ub0[0]); v[0]  = swiglu_bf16(gf.x, uf.x) * s0.x; v[1]  = swiglu_bf16(gf.y, uf.y) * s0.y;
    gf = __bfloat1622float2(gb0[1]); uf = __bfloat1622float2(ub0[1]); v[2]  = swiglu_bf16(gf.x, uf.x) * s0.z; v[3]  = swiglu_bf16(gf.y, uf.y) * s0.w;
    gf = __bfloat1622float2(gb0[2]); uf = __bfloat1622float2(ub0[2]); v[4]  = swiglu_bf16(gf.x, uf.x) * s1.x; v[5]  = swiglu_bf16(gf.y, uf.y) * s1.y;
    gf = __bfloat1622float2(gb0[3]); uf = __bfloat1622float2(ub0[3]); v[6]  = swiglu_bf16(gf.x, uf.x) * s1.z; v[7]  = swiglu_bf16(gf.y, uf.y) * s1.w;
    gf = __bfloat1622float2(gb1[0]); uf = __bfloat1622float2(ub1[0]); v[8]  = swiglu_bf16(gf.x, uf.x) * s2.x; v[9]  = swiglu_bf16(gf.y, uf.y) * s2.y;
    gf = __bfloat1622float2(gb1[1]); uf = __bfloat1622float2(ub1[1]); v[10] = swiglu_bf16(gf.x, uf.x) * s2.z; v[11] = swiglu_bf16(gf.y, uf.y) * s2.w;
    gf = __bfloat1622float2(gb1[2]); uf = __bfloat1622float2(ub1[2]); v[12] = swiglu_bf16(gf.x, uf.x) * s3.x; v[13] = swiglu_bf16(gf.y, uf.y) * s3.y;
    gf = __bfloat1622float2(gb1[3]); uf = __bfloat1622float2(ub1[3]); v[14] = swiglu_bf16(gf.x, uf.x) * s3.z; v[15] = swiglu_bf16(gf.y, uf.y) * s3.w;

    warp_h512_inplace(v, lane);

    constexpr float INV_SQRT_512 = 0.044194173824159216f;
    size_t out_off = (size_t)warp_id * 512;
    if constexpr (OUT_BF16) {
        store_16_h512_vec(v, INV_SQRT_512, reinterpret_cast<__nv_bfloat16*>(mid_rot_out) + out_off, lane, true);
    } else {
        store_16_h512_vec(v, INV_SQRT_512, reinterpret_cast<float*>(mid_rot_out) + out_off, lane, false);
    }
}

// =============================================================================
// Kernel 3: Vectorized 128-bit Top-K Weighted Reduction (TP/EP Safe!)
// =============================================================================
__global__ void bl_moe_weighted_reduce_kernel(
    const __nv_bfloat16* __restrict__ dn_out,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    __nv_bfloat16* __restrict__ Y_out,
    const int H,
    const int top_k,
    const int global_num_experts,
    const int local_num_experts
) {
    const int t = blockIdx.x;
    const int col8 = blockIdx.y * blockDim.x + threadIdx.x;
    if (col8 * 8 >= H) return;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int base_slot = t * top_k;
    const int H8 = H >> 3;

    for (int k = 0; k < top_k; ++k) {
        const int slot = base_slot + k;
        if (topk_ids != nullptr) {
            const int g_e = topk_ids[slot];
            const int le = (g_e >= 0 && g_e < global_num_experts)
                         ? (expert_map ? expert_map[g_e] : g_e)
                         : -1;
            if (le < 0 || le >= local_num_experts) continue;
        }
        const float w = topk_weights[slot];
        const uint4 d4 = __ldg(reinterpret_cast<const uint4*>(dn_out) + (size_t)slot * H8 + col8);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&d4);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float2 f = __bfloat1622float2(b2[u]);
            acc[u * 2 + 0] = fmaf(f.x, w, acc[u * 2 + 0]);
            acc[u * 2 + 1] = fmaf(f.y, w, acc[u * 2 + 1]);
        }
    }

    uint32_t pk[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        __nv_bfloat162 bf2 = __floats2bfloat162_rn(acc[u * 2 + 0], acc[u * 2 + 1]);
        pk[u] = *reinterpret_cast<const uint32_t*>(&bf2);
    }
    reinterpret_cast<uint4*>(Y_out)[(size_t)t * H8 + col8] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
}

// =============================================================================
// Unified Warp-Uniform Compressed Tile GEMM-V Body
// =============================================================================
template <int M_BATCH>
__device__ __forceinline__ void tile_gemmv_uniform_body(
    const ModeParam& mp,
    const uint32_t* __restrict__ bs_tile,
    const float* __restrict__ s_xrot,
    const __half* __restrict__ s_lut,
    int lane,
    int w_tx,
    float acc[M_BATCH]
) {
    const int ke = mp.ke;
    const int ko = mp.ko;
    const int u32_w = mp.u32;
    const int sh_e = mp.sh_e;
    const int sh_o = mp.sh_o;
    const int ke_plus_ko = mp.ke_plus_ko;
    const uint32_t mask_se = mp.mask_s_even;
    const uint32_t mask_so = mp.mask_s_odd;
    const uint32_t b_me = mp.b_mask_e;
    const uint32_t b_mo = mp.b_mask_o;
    const uint32_t ssh_e = mp.stride_sh_e;
    const uint32_t ssh_o = mp.stride_sh_o;
    const uint32_t sm1_e = mp.stride_m1_e;
    const uint32_t sm1_o = mp.stride_m1_o;

    const int start_bit = w_tx * (int)mp.bits_per_tx;
    uint32_t state = (w_tx == 0) ? 0u : extract_msb_bits_coalesced(bs_tile, lane, start_bit - ((int)mp.L - ke), (int)mp.L - ke);
    int w_idx = start_bit >> 5;
    int bit_in_w = start_bit & 31;
    uint32_t w0 = __ldg(bs_tile + w_idx * 32 + lane);
    uint32_t w1 = (w_idx + 1 < u32_w) ? __ldg(bs_tile + (w_idx + 1) * 32 + lane) : 0u;
    uint32_t b_hi = __funnelshift_l(w1, w0, bit_in_w);
    uint32_t b_lo = (bit_in_w == 0) ? w1 : (w1 << bit_in_w);
    int bits_left = 64 - bit_in_w;
    w_idx += 2;

    int col = 511 - w_tx * 64;

    if (!mp.is_v1) {
        const uint32_t* lut_u32 = reinterpret_cast<const uint32_t*>(s_lut);
        #pragma unroll 4
        for (int p = 0; p < 16; ++p) {
            if (bits_left < 32) {
                uint32_t nw = (w_idx < u32_w) ? __ldg(bs_tile + w_idx * 32 + lane) : 0u;
                b_hi |= (nw >> bits_left);
                b_lo = (nw << (32 - bits_left));
                bits_left += 32;
                w_idx++;
            }
            uint32_t inp_e = b_hi >> sh_e;
            b_hi = __funnelshift_l(b_lo, b_hi, ke);
            b_lo <<= ke;
            float c0, c1;
            decode_v2_fast(state, inp_e, ke, b_me, ssh_e, sm1_e, lut_u32, c0, c1);
            state = ((state << ke) | inp_e) & mask_so;

            uint32_t inp_o = b_hi >> sh_o;
            b_hi = __funnelshift_l(b_lo, b_hi, ko);
            b_lo <<= ko;
            bits_left -= ke_plus_ko;
            float c2, c3;
            decode_v2_fast(state, inp_o, ko, b_mo, ssh_o, sm1_o, lut_u32, c2, c3);
            state = ((state << ko) | inp_o) & mask_se;

            #pragma unroll
            for (int b = 0; b < M_BATCH; ++b) {
                const float* xb = s_xrot + b * 512;
                acc[b] = fmaf(c0, xb[col], fmaf(c1, xb[col - 1], fmaf(c2, xb[col - 2], fmaf(c3, xb[col - 3], acc[b]))));
            }
            col -= 4;
        }
    } else {
        #pragma unroll 4
        for (int p = 0; p < 32; ++p) {
            if (bits_left < 32) {
                uint32_t nw = (w_idx < u32_w) ? __ldg(bs_tile + w_idx * 32 + lane) : 0u;
                b_hi |= (nw >> bits_left);
                b_lo = (nw << (32 - bits_left));
                bits_left += 32;
                w_idx++;
            }
            uint32_t inp_e = b_hi >> sh_e;
            b_hi = __funnelshift_l(b_lo, b_hi, ke);
            b_lo <<= ke;
            float c0 = decode_v1_fast(state, inp_e, b_me, ssh_e, sm1_e, s_lut);
            state = ((state << ke) | inp_e) & mask_so;

            uint32_t inp_o = b_hi >> sh_o;
            b_hi = __funnelshift_l(b_lo, b_hi, ko);
            b_lo <<= ko;
            bits_left -= ke_plus_ko;
            float c1 = decode_v1_fast(state, inp_o, b_mo, ssh_o, sm1_o, s_lut);
            state = ((state << ko) | inp_o) & mask_se;

            #pragma unroll
            for (int b = 0; b < M_BATCH; ++b) {
                const float* xb = s_xrot + b * 512;
                acc[b] = fmaf(c0, xb[col], fmaf(c1, xb[col - 1], acc[b]));
            }
            col -= 2;
        }
    }
}

// =============================================================================
// Kernel 4: Ultra-Low-Latency Single-Token Routed MoE GEMV (prev_mid LUT cache)
// =============================================================================
template <bool X_PER_SLOT>
__global__ __launch_bounds__(256, 4) void bl_moe_gemv_routed_kernel(
    const float* __restrict__ X_rot,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    const uint32_t* __restrict__ bitstream_u32,
    const int32_t* __restrict__ tile_u32_off,
    const uint8_t* __restrict__ tile_mode_id,
    const __half* __restrict__ tile_scales,
    const __half* __restrict__ lut_slab,
    const float* __restrict__ s_l,
    const float* __restrict__ u_out_exp,
    __nv_bfloat16* __restrict__ Y_out,
    const int M,
    const int K,
    const int ns_exp,
    const int nk_exp,
    const int top_k,
    const int global_num_experts,
    const int local_num_experts
) {
    const int slot = blockIdx.x;
    const int strip = blockIdx.y;
    const int tid = threadIdx.x;
    const int w_tx = tid >> 5;
    const int lane = tid & 31;

    const int g_e = (int)topk_ids[slot];
    const int e = (g_e >= 0 && g_e < global_num_experts)
                ? (expert_map ? expert_map[g_e] : g_e)
                : -1;
    if (e < 0 || e >= local_num_experts) {
        if (w_tx == 0) {
            Y_out[(size_t)slot * M + strip * 32 + lane] = __float2bfloat16(0.0f);
        }
        return;
    }
    const int x_idx = X_PER_SLOT ? slot : (slot / top_k);

    __shared__ __half s_lut[512];
    __shared__ float s_xrot[512];
    __shared__ float s_red[8][32];

    float total_acc = 0.0f;
    const int base_tidx = (e * ns_exp + strip) * nk_exp;
    int prev_mid = -1;

    for (int j = 0; j < nk_exp; ++j) {
        const int tidx = base_tidx + j;
        const int mid = (int)tile_mode_id[tidx];
        if (mid == 255) continue;

        const ModeParam mp = c_modes[mid];
        if (mid != prev_mid) {
            const int lut_cnt = mp.is_v1 ? 256 : 512;
            const __half* lut_g = lut_slab + mp.lut_off;
            if (lut_cnt == 512) {
                reinterpret_cast<uint32_t*>(s_lut)[tid] = __ldg(reinterpret_cast<const uint32_t*>(lut_g) + tid);
            } else if (tid < 128) {
                reinterpret_cast<uint32_t*>(s_lut)[tid] = __ldg(reinterpret_cast<const uint32_t*>(lut_g) + tid);
            }
            prev_mid = mid;
        }

        if (tid < 128) {
            const float4* xr4 = reinterpret_cast<const float4*>(X_rot + (size_t)x_idx * K + j * 512);
            reinterpret_cast<float4*>(s_xrot)[tid] = __ldg(xr4 + tid);
        }
        __syncthreads();

        const uint32_t* bs_tile = bitstream_u32 + (int64_t)tile_u32_off[tidx];
        float acc[1] = {0.0f};
        tile_gemmv_uniform_body<1>(mp, bs_tile, s_xrot, s_lut, lane, w_tx, acc);

        s_red[w_tx][lane] = acc[0];
        __syncthreads();
        if (w_tx == 0) {
            float s = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane]
                    + s_red[4][lane] + s_red[5][lane] + s_red[6][lane] + s_red[7][lane];
            total_acc += s * __half2float(tile_scales[tidx]);
        }
        if (j + 1 < nk_exp) __syncthreads();
    }

    if (w_tx == 0) {
        float v = total_acc;
        #pragma unroll
        for (int delta = 1; delta < 32; delta <<= 1) {
            float other = __shfl_xor_sync(0xFFFFFFFFu, v, delta);
            v = (lane & delta) ? (other - v) : (v + other);
        }
        const int row_ord = strip * 32 + lane;
        float mult = 0.1767766952966369f * s_l[row_ord];
        if (u_out_exp != nullptr) mult *= u_out_exp[(size_t)e * M + row_ord];
        Y_out[(size_t)slot * M + row_ord] = __float2bfloat16(v * mult);
    }
}

// Kernel 4b: Dual-Warp-Group T=1 Routed MoE GEMV (512 threads = 2x parallel j-tiles -> 100% SM saturation!)
template <bool X_PER_SLOT>
__global__ __launch_bounds__(512, 2) void bl_moe_gemv_routed_dual_kernel(
    const float* __restrict__ X_rot,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    const uint32_t* __restrict__ bitstream_u32,
    const int32_t* __restrict__ tile_u32_off,
    const uint8_t* __restrict__ tile_mode_id,
    const __half* __restrict__ tile_scales,
    const __half* __restrict__ lut_slab,
    const float* __restrict__ s_l,
    const float* __restrict__ u_out_exp,
    __nv_bfloat16* __restrict__ Y_out,
    const int M,
    const int K,
    const int ns_exp,
    const int nk_exp,
    const int top_k,
    const int global_num_experts,
    const int local_num_experts
) {
    const int slot = blockIdx.x;
    const int strip = blockIdx.y;
    const int tid = threadIdx.x;
    const int grp = tid >> 8;       // 0 or 1
    const int ltid = tid & 255;
    const int w_tx = ltid >> 5;     // 0..7
    const int lane = ltid & 31;

    const int g_e = (int)topk_ids[slot];
    const int e = (g_e >= 0 && g_e < global_num_experts)
                ? (expert_map ? expert_map[g_e] : g_e)
                : -1;
    if (e < 0 || e >= local_num_experts) {
        if (tid < 32) {
            Y_out[(size_t)slot * M + strip * 32 + lane] = __float2bfloat16(0.0f);
        }
        return;
    }
    const int x_idx = X_PER_SLOT ? slot : (slot / top_k);
    const int half_nk = nk_exp >> 1;

    __shared__ __half s_lut[2][512];
    __shared__ float s_xrot[2][512];
    __shared__ float s_red[2][8][32];
    __shared__ float s_grp_sum[2][32];

    float total_acc = 0.0f;
    const int base_tidx = (e * ns_exp + strip) * nk_exp;
    int prev_mid = -1;

    for (int js = 0; js < half_nk; ++js) {
        const int j = grp * half_nk + js;
        const int tidx = base_tidx + j;
        const int mid = (int)tile_mode_id[tidx];
        const bool active = (mid != 255);

        ModeParam mp;
        if (active) {
            mp = c_modes[mid];
            if (mid != prev_mid) {
                const int lut_cnt = mp.is_v1 ? 256 : 512;
                const __half* lut_g = lut_slab + mp.lut_off;
                if (lut_cnt == 512) {
                    reinterpret_cast<uint32_t*>(s_lut[grp])[ltid] = __ldg(reinterpret_cast<const uint32_t*>(lut_g) + ltid);
                } else if (ltid < 128) {
                    reinterpret_cast<uint32_t*>(s_lut[grp])[ltid] = __ldg(reinterpret_cast<const uint32_t*>(lut_g) + ltid);
                }
                prev_mid = mid;
            }
            if (ltid < 128) {
                const float4* xr4 = reinterpret_cast<const float4*>(X_rot + (size_t)x_idx * K + j * 512);
                reinterpret_cast<float4*>(s_xrot[grp])[ltid] = __ldg(xr4 + ltid);
            }
        }
        __syncthreads();

        float acc[1] = {0.0f};
        if (active) {
            const uint32_t* bs_tile = bitstream_u32 + (int64_t)tile_u32_off[tidx];
            tile_gemmv_uniform_body<1>(mp, bs_tile, s_xrot[grp], s_lut[grp], lane, w_tx, acc);
        }
        s_red[grp][w_tx][lane] = acc[0];
        __syncthreads();
        if (w_tx == 0 && active) {
            float s = s_red[grp][0][lane] + s_red[grp][1][lane] + s_red[grp][2][lane] + s_red[grp][3][lane]
                    + s_red[grp][4][lane] + s_red[grp][5][lane] + s_red[grp][6][lane] + s_red[grp][7][lane];
            total_acc += s * __half2float(tile_scales[tidx]);
        }
        if (js + 1 < half_nk) __syncthreads();
    }

    if (w_tx == 0) {
        s_grp_sum[grp][lane] = total_acc;
    }
    __syncthreads();

    if (grp == 0 && w_tx == 0) {
        float v = s_grp_sum[0][lane] + s_grp_sum[1][lane];
        #pragma unroll
        for (int delta = 1; delta < 32; delta <<= 1) {
            float other = __shfl_xor_sync(0xFFFFFFFFu, v, delta);
            v = (lane & delta) ? (other - v) : (v + other);
        }
        const int row_ord = strip * 32 + lane;
        float mult = 0.1767766952966369f * s_l[row_ord];
        if (u_out_exp != nullptr) mult *= u_out_exp[(size_t)e * M + row_ord];
        Y_out[(size_t)slot * M + row_ord] = __float2bfloat16(v * mult);
    }
}

// =============================================================================
// Kernel 5a/5b: Zero-Sync Expert Bucketing + Multi-Token Grouped GEMM-V (M_TILE=4)
// =============================================================================
__device__ __forceinline__ int warp_scan_incl(int v, int lane) {
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, v, d);
        if (lane >= d) v += n;
    }
    return v;
}

__global__ void bl_moe_build_groups_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ group_expert,
    int32_t* __restrict__ group_slots,
    uint8_t* __restrict__ group_len,
    const int num_slots,
    const int global_num_experts,
    const int local_num_experts
) {
    const int tid = threadIdx.x;
    const int nthr = blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = nthr >> 5;

    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_goff[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_sorted[2048];
    __shared__ int32_t s_wtot_s[16];
    __shared__ int32_t s_wtot_g[16];
    __shared__ int32_t s_total_groups;

    if (tid < 512) {
        s_cnt[tid] = 0;
        s_cur[tid] = 0;
    }
    __syncthreads();

    for (int slot = tid; slot < num_slots; slot += nthr) {
        const int g_e = topk_ids[slot];
        const int le = (g_e >= 0 && g_e < global_num_experts)
                     ? (expert_map ? expert_map[g_e] : g_e)
                     : -1;
        if (le >= 0 && le < local_num_experts) {
            atomicAdd(&s_cnt[le], 1);
        }
    }
    __syncthreads();

    const int my_cnt = (tid < local_num_experts) ? s_cnt[tid] : 0;
    const int my_ng  = (my_cnt + 3) >> 2;

    int s_incl = warp_scan_incl(my_cnt, lane);
    int g_incl = warp_scan_incl(my_ng, lane);
    if (lane == 31) {
        s_wtot_s[warp] = s_incl;
        s_wtot_g[warp] = g_incl;
    }
    __syncthreads();

    if (warp == 0) {
        int ws = (lane < nwarps) ? s_wtot_s[lane] : 0;
        int wg = (lane < nwarps) ? s_wtot_g[lane] : 0;
        int ws_in = warp_scan_incl(ws, lane);
        int wg_in = warp_scan_incl(wg, lane);
        if (lane < nwarps) {
            s_wtot_s[lane] = ws_in - ws;
            s_wtot_g[lane] = wg_in - wg;
        }
        if (lane == nwarps - 1) {
            s_total_groups = wg_in;
        }
    }
    __syncthreads();

    if (tid < local_num_experts) {
        s_off[tid]  = s_wtot_s[warp] + s_incl - my_cnt;
        s_goff[tid] = s_wtot_g[warp] + g_incl - my_ng;
    }
    __syncthreads();

    for (int slot = tid; slot < num_slots; slot += nthr) {
        const int g_e = topk_ids[slot];
        const int le = (g_e >= 0 && g_e < global_num_experts)
                     ? (expert_map ? expert_map[g_e] : g_e)
                     : -1;
        if (le >= 0 && le < local_num_experts) {
            int pos = atomicAdd(&s_cur[le], 1);
            s_sorted[s_off[le] + pos] = slot;
        }
    }
    __syncthreads();

    const int tot_g = s_total_groups;
    for (int g = tot_g + tid; g < num_slots; g += nthr) {
        group_expert[g] = -1;
        group_len[g] = 0;
    }
    if (tid < local_num_experts && my_cnt > 0) {
        const int g0 = s_goff[tid];
        const int s0 = s_off[tid];
        for (int k = 0; k < my_ng; ++k) {
            const int g = g0 + k;
            const int rem = my_cnt - k * 4;
            const int len = (rem > 4) ? 4 : rem;
            group_expert[g] = tid;
            group_len[g] = (uint8_t)len;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                group_slots[g * 4 + b] = (b < len) ? s_sorted[s0 + k * 4 + b] : -1;
            }
        }
    }
}

template <bool X_PER_SLOT>
__global__ __launch_bounds__(256, 3) void bl_moe_grouped_gemmv_kernel(
    const float* __restrict__ X_rot,
    const int32_t* __restrict__ group_expert,
    const int32_t* __restrict__ group_slots,
    const uint8_t* __restrict__ group_len,
    const uint32_t* __restrict__ bitstream_u32,
    const int32_t* __restrict__ tile_u32_off,
    const uint8_t* __restrict__ tile_mode_id,
    const __half* __restrict__ tile_scales,
    const __half* __restrict__ lut_slab,
    const float* __restrict__ s_l,
    const float* __restrict__ u_out_exp,
    __nv_bfloat16* __restrict__ Y_out,
    const int M,
    const int K,
    const int ns_exp,
    const int nk_exp,
    const int top_k
) {
    const int g = blockIdx.x;
    const int e = (int)group_expert[g];
    if (e < 0) return;

    const int strip = blockIdx.y;
    const int tid = threadIdx.x;
    const int w_tx = tid >> 5;
    const int lane = tid & 31;
    const int glen = (int)group_len[g];

    int slots[4];
    int x_ids[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        int sl = (b < glen) ? group_slots[g * 4 + b] : 0;
        slots[b] = sl;
        x_ids[b] = X_PER_SLOT ? sl : (sl / top_k);
    }

    __shared__ __half s_lut[512];
    __shared__ float s_xrot[4 * 512];
    __shared__ float s_red[4][8][32];

    float total_acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int base_tidx = (e * ns_exp + strip) * nk_exp;
    int prev_mid = -1;

    for (int j = 0; j < nk_exp; ++j) {
        const int tidx = base_tidx + j;
        const int mid = (int)tile_mode_id[tidx];
        if (mid == 255) continue;

        const ModeParam mp = c_modes[mid];
        if (mid != prev_mid) {
            const int lut_cnt = mp.is_v1 ? 256 : 512;
            const __half* lut_g = lut_slab + mp.lut_off;
            if (lut_cnt == 512) {
                reinterpret_cast<uint32_t*>(s_lut)[tid] = __ldg(reinterpret_cast<const uint32_t*>(lut_g) + tid);
            } else if (tid < 128) {
                reinterpret_cast<uint32_t*>(s_lut)[tid] = __ldg(reinterpret_cast<const uint32_t*>(lut_g) + tid);
            }
            prev_mid = mid;
        }

        if (tid < 128) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < glen) {
                    const float4* xr4 = reinterpret_cast<const float4*>(X_rot + (size_t)x_ids[b] * K + j * 512);
                    reinterpret_cast<float4*>(s_xrot + b * 512)[tid] = __ldg(xr4 + tid);
                }
            }
        }
        __syncthreads();

        const uint32_t* bs_tile = bitstream_u32 + (int64_t)tile_u32_off[tidx];
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        switch (glen) {
            case 1: tile_gemmv_uniform_body<1>(mp, bs_tile, s_xrot, s_lut, lane, w_tx, acc); break;
            case 2: tile_gemmv_uniform_body<2>(mp, bs_tile, s_xrot, s_lut, lane, w_tx, acc); break;
            case 3: tile_gemmv_uniform_body<3>(mp, bs_tile, s_xrot, s_lut, lane, w_tx, acc); break;
            case 4: tile_gemmv_uniform_body<4>(mp, bs_tile, s_xrot, s_lut, lane, w_tx, acc); break;
        }

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < glen) s_red[b][w_tx][lane] = acc[b];
        }
        __syncthreads();
        if (w_tx == 0) {
            const float ts = __half2float(tile_scales[tidx]);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < glen) {
                    float s = s_red[b][0][lane] + s_red[b][1][lane] + s_red[b][2][lane] + s_red[b][3][lane]
                            + s_red[b][4][lane] + s_red[b][5][lane] + s_red[b][6][lane] + s_red[b][7][lane];
                    total_acc[b] += s * ts;
                }
            }
        }
        if (j + 1 < nk_exp) __syncthreads();
    }

    if (w_tx == 0) {
        const int row_ord = strip * 32 + lane;
        float mult = 0.1767766952966369f * s_l[row_ord];
        if (u_out_exp != nullptr) mult *= u_out_exp[(size_t)e * M + row_ord];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < glen) {
                float v = total_acc[b];
                #pragma unroll
                for (int delta = 1; delta < 32; delta <<= 1) {
                    float other = __shfl_xor_sync(0xFFFFFFFFu, v, delta);
                    v = (lane & delta) ? (other - v) : (v + other);
                }
                Y_out[(size_t)slots[b] * M + row_ord] = __float2bfloat16(v * mult);
            }
        }
    }
}

// =============================================================================
// Kernel 6: Active-Expert Marking + Vectorized BF16 Dequant
// =============================================================================
__global__ void bl_moe_mark_active_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    uint8_t* __restrict__ active_mask,
    const int num_slots,
    const int global_num_experts,
    const int local_num_experts
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int slot = tid; slot < num_slots; slot += stride) {
        const int g_e = topk_ids[slot];
        const int le = (g_e >= 0 && g_e < global_num_experts)
                     ? (expert_map ? expert_map[g_e] : g_e)
                     : -1;
        if (le >= 0 && le < local_num_experts) {
            active_mask[le] = 1;
        }
    }
}

__device__ __forceinline__ void dequant_bf16_uniform_body(
    const ModeParam& mp,
    const uint32_t* __restrict__ bs_tile,
    const __half* __restrict__ s_lut,
    uint16_t* __restrict__ s_chunk,
    int lane,
    int w_tx,
    float row_mult,
    const int32_t* __restrict__ s_out_rows,
    int row_base,
    int col_base,
    int K,
    uint16_t* __restrict__ W_expert
) {
    const int ke = mp.ke;
    const int ko = mp.ko;
    const int u32_w = mp.u32;
    const int sh_e = mp.sh_e;
    const int sh_o = mp.sh_o;
    const int ke_plus_ko = mp.ke_plus_ko;
    const uint32_t mask_se = mp.mask_s_even;
    const uint32_t mask_so = mp.mask_s_odd;
    const uint32_t b_me = mp.b_mask_e;
    const uint32_t b_mo = mp.b_mask_o;
    const uint32_t ssh_e = mp.stride_sh_e;
    const uint32_t ssh_o = mp.stride_sh_o;
    const uint32_t sm1_e = mp.stride_m1_e;
    const uint32_t sm1_o = mp.stride_m1_o;

    uint16_t* my_slab = s_chunk + w_tx * (32 * 16);

    auto h32_store = [&](float v, int sub_c) {
        #pragma unroll
        for (int delta = 1; delta < 32; delta <<= 1) {
            float other = __shfl_xor_sync(0xFFFFFFFFu, v, delta);
            v = (lane & delta) ? (other - v) : (v + other);
        }
        v *= row_mult;
        __nv_bfloat16 bf = __float2bfloat16(v);
        my_slab[lane * 16 + sub_c] = *reinterpret_cast<uint16_t*>(&bf);
    };

    auto flush_16cols_vec = [&](int col_lo) {
        __syncwarp();
        const int r_off = lane >> 1;
        const int half_r = lane & 1;
        const uint4* slab_v4 = reinterpret_cast<const uint4*>(my_slab);
        #pragma unroll
        for (int r_base = 0; r_base < 32; r_base += 16) {
            const int r = r_base + r_off;
            const int orow = (s_out_rows != nullptr) ? s_out_rows[r] : (row_base + r);
            uint4 v4 = slab_v4[r * 2 + half_r];
            *reinterpret_cast<uint4*>(W_expert + (size_t)orow * K + col_lo + half_r * 8) = v4;
        }
        __syncwarp();
    };

    const int start_bit = w_tx * (int)mp.bits_per_tx;
    uint32_t state = (w_tx == 0) ? 0u : extract_msb_bits_coalesced(bs_tile, lane, start_bit - ((int)mp.L - ke), (int)mp.L - ke);
    int w_idx = start_bit >> 5;
    int bit_in_w = start_bit & 31;
    uint32_t w0 = __ldg(bs_tile + w_idx * 32 + lane);
    uint32_t w1 = (w_idx + 1 < u32_w) ? __ldg(bs_tile + (w_idx + 1) * 32 + lane) : 0u;
    uint32_t b_hi = __funnelshift_l(w1, w0, bit_in_w);
    uint32_t b_lo = (bit_in_w == 0) ? w1 : (w1 << bit_in_w);
    int bits_left = 64 - bit_in_w;
    w_idx += 2;

    if (!mp.is_v1) {
        const uint32_t* lut_u32 = reinterpret_cast<const uint32_t*>(s_lut);
        for (int sub = 0; sub < 4; ++sub) {
            int col_lo = col_base + (512 - w_tx * 64 - (sub + 1) * 16);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (bits_left < 32) {
                    uint32_t nw = (w_idx < u32_w) ? __ldg(bs_tile + w_idx * 32 + lane) : 0u;
                    b_hi |= (nw >> bits_left);
                    b_lo = (nw << (32 - bits_left));
                    bits_left += 32; w_idx++;
                }
                uint32_t inp_e = b_hi >> sh_e;
                b_hi = __funnelshift_l(b_lo, b_hi, ke);
                b_lo <<= ke;
                float c0, c1;
                decode_v2_fast(state, inp_e, ke, b_me, ssh_e, sm1_e, lut_u32, c0, c1);
                state = ((state << ke) | inp_e) & mask_so;

                uint32_t inp_o = b_hi >> sh_o;
                b_hi = __funnelshift_l(b_lo, b_hi, ko);
                b_lo <<= ko;
                bits_left -= ke_plus_ko;
                float c2, c3;
                decode_v2_fast(state, inp_o, ko, b_mo, ssh_o, sm1_o, lut_u32, c2, c3);
                state = ((state << ko) | inp_o) & mask_se;

                int sc = 15 - p * 4;
                h32_store(c0, sc);
                h32_store(c1, sc - 1);
                h32_store(c2, sc - 2);
                h32_store(c3, sc - 3);
            }
            flush_16cols_vec(col_lo);
        }
    } else {
        for (int sub = 0; sub < 4; ++sub) {
            int col_lo = col_base + (512 - w_tx * 64 - (sub + 1) * 16);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                if (bits_left < 32) {
                    uint32_t nw = (w_idx < u32_w) ? __ldg(bs_tile + w_idx * 32 + lane) : 0u;
                    b_hi |= (nw >> bits_left);
                    b_lo = (nw << (32 - bits_left));
                    bits_left += 32; w_idx++;
                }
                uint32_t inp_e = b_hi >> sh_e;
                b_hi = __funnelshift_l(b_lo, b_hi, ke);
                b_lo <<= ke;
                float c0 = decode_v1_fast(state, inp_e, b_me, ssh_e, sm1_e, s_lut);
                state = ((state << ke) | inp_e) & mask_so;

                uint32_t inp_o = b_hi >> sh_o;
                b_hi = __funnelshift_l(b_lo, b_hi, ko);
                b_lo <<= ko;
                bits_left -= ke_plus_ko;
                float c1 = decode_v1_fast(state, inp_o, b_mo, ssh_o, sm1_o, s_lut);
                state = ((state << ko) | inp_o) & mask_se;

                int sc = 15 - p * 2;
                h32_store(c0, sc);
                h32_store(c1, sc - 1);
            }
            flush_16cols_vec(col_lo);
        }
    }
}

__global__ __launch_bounds__(256, 3) void bl_moe_dequant_chunk_bf16_kernel(
    const uint8_t* __restrict__ active_mask,
    const int32_t* __restrict__ active_experts,
    const uint32_t* __restrict__ bitstream_u32,
    const int32_t* __restrict__ tile_u32_off,
    const uint8_t* __restrict__ tile_mode_id,
    const __half* __restrict__ tile_scales,
    const __half* __restrict__ lut_slab,
    const float* __restrict__ s_l,
    const float* __restrict__ u_out_exp,
    uint16_t* __restrict__ W_out,
    const int e_start,
    const int local_num_experts,
    const int M,
    const int K,
    const int ns_exp,
    const int nk_exp
) {
    const int a = blockIdx.x / ns_exp;
    const int strip = blockIdx.x - a * ns_exp;
    const int j = blockIdx.y;
    const int tid = threadIdx.x;
    const int w_tx = tid >> 5;
    const int lane = tid & 31;

    int e;
    if (active_experts != nullptr) {
        e = (int)active_experts[a];
    } else {
        e = e_start + a;
        if (e >= local_num_experts) return;
        if (active_mask != nullptr && active_mask[e] == 0) return;
    }

    const int tidx = (e * ns_exp + strip) * nk_exp + j;
    const int mid = (int)tile_mode_id[tidx];
    uint16_t* W_expert = W_out + (size_t)a * (size_t)M * K;
    const int row_base = strip * 32;
    const int col_base = j * 512;

    if (mid == 255) {
        const int r_in4 = tid >> 6;
        const int c_u4  = tid & 63;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int r0 = 0; r0 < 32; r0 += 4) {
            uint4* dst = reinterpret_cast<uint4*>(W_expert + (size_t)(row_base + r0 + r_in4) * K + col_base);
            dst[c_u4] = z4;
        }
        return;
    }

    const ModeParam mp = c_modes[mid];
    __shared__ __half s_lut[512];
    __shared__ uint16_t s_chunk[8 * 32 * 16];

    const int lut_cnt = mp.is_v1 ? 256 : 512;
    const __half* lut_g = lut_slab + mp.lut_off;
    if (lut_cnt == 512) {
        reinterpret_cast<uint32_t*>(s_lut)[tid] = __ldg(reinterpret_cast<const uint32_t*>(lut_g) + tid);
    } else if (tid < 128) {
        reinterpret_cast<uint32_t*>(s_lut)[tid] = __ldg(reinterpret_cast<const uint32_t*>(lut_g) + tid);
    }
    __syncthreads();

    const float ts = __half2float(tile_scales[tidx]);
    const int row_ord = row_base + lane;
    float row_mult = ts * 0.1767766952966369f * s_l[row_ord];
    if (u_out_exp != nullptr) row_mult *= u_out_exp[(size_t)e * M + row_ord];
    const uint32_t* bs_tile = bitstream_u32 + (int64_t)tile_u32_off[tidx];

    dequant_bf16_uniform_body(mp, bs_tile, s_lut, s_chunk, lane, w_tx, row_mult, nullptr, row_base, col_base, K, W_expert);
}

// =============================================================================
// Kernel 7: Compressed Dense Linear Kernels
// =============================================================================
template <bool OUT_BF16>
__global__ void bl_dense_h512_fast_kernel(
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ in_sc,
    const int32_t* __restrict__ col_perm,
    const float* __restrict__ s_r,
    void* __restrict__ X_rot_out,
    const int B,
    const int K,
    const int nk
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= B * nk) return;
    const int lane = threadIdx.x & 31;
    const int b = warp_id / nk;
    const int blk = warp_id - b * nk;
    const int base = blk * 512;
    const int lane_base = base + lane * 16;
    const __nv_bfloat16* x_row = X + (size_t)b * K;

    float v[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int idx = lane_base + r;
        const int src = __ldg(col_perm + idx);
        float val = __bfloat162float(__ldg(x_row + src));
        if (in_sc != nullptr) val *= __ldg(in_sc + src);
        v[r] = val * __ldg(s_r + idx);
    }

    warp_h512_inplace(v, lane);

    constexpr float INV_SQRT_512 = 0.044194173824159216f;
    size_t out_off = (size_t)b * K + base;
    if constexpr (OUT_BF16) {
        store_16_h512_vec(v, INV_SQRT_512, reinterpret_cast<__nv_bfloat16*>(X_rot_out) + out_off, lane, true);
    } else {
        store_16_h512_vec(v, INV_SQRT_512, reinterpret_cast<float*>(X_rot_out) + out_off, lane, false);
    }
}

__global__ void bl_dense_aux_xb_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ B_col,
    float* __restrict__ Z_out,
    const int K,
    const int r
) {
    const int b = blockIdx.x;
    const int j = blockIdx.y;
    const int tid = threadIdx.x;
    const __nv_bfloat16* x_row = X + (size_t)b * K;
    const __nv_bfloat16* b_row = B_col + (size_t)j * K;

    float sum = 0.0f;
    const int K8 = K >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x_row);
    const uint4* bv = reinterpret_cast<const uint4*>(b_row);
    for (int i = tid; i < K8; i += 256) {
        uint4 x4 = __ldg(xv + i);
        uint4 b4 = __ldg(bv + i);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b4);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float2 xf = __bfloat1622float2(x2[u]);
            float2 bf = __bfloat1622float2(b2[u]);
            sum = fmaf(xf.x, bf.x, fmaf(xf.y, bf.y, sum));
        }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, d);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        Z_out[b * r + j] = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
    }
}

template <int M_BATCH>
__global__ __launch_bounds__(256, 3) void bl_dense_gemv_splitk_kernel(
    const float* __restrict__ X_rot,
    const uint32_t* __restrict__ bitstream_u32,
    const int32_t* __restrict__ tile_u32_off,
    const uint8_t* __restrict__ tile_mode_id,
    const __half* __restrict__ tile_scales,
    const __half* __restrict__ lut_slab,
    float* __restrict__ Y_rot_acc,
    const int M,
    const int K,
    const int nk
) {
    const int strip = blockIdx.x;
    const int j = blockIdx.y;
    const int tid = threadIdx.x;
    const int w_tx = tid >> 5;
    const int lane = tid & 31;

    const int tidx = strip * nk + j;
    const int mid = (int)tile_mode_id[tidx];
    if (mid == 255) return;

    const ModeParam mp = c_modes[mid];
    __shared__ __half s_lut[512];
    __shared__ float s_xrot[M_BATCH * 512];
    __shared__ float s_red[8][32];

    const int lut_cnt = mp.is_v1 ? 256 : 512;
    const __half* lut_g = lut_slab + mp.lut_off;
    if (lut_cnt == 512) {
        reinterpret_cast<uint32_t*>(s_lut)[tid] = __ldg(reinterpret_cast<const uint32_t*>(lut_g) + tid);
    } else if (tid < 128) {
        reinterpret_cast<uint32_t*>(s_lut)[tid] = __ldg(reinterpret_cast<const uint32_t*>(lut_g) + tid);
    }

    const int col_base = j * 512;
    if (tid < 128) {
        #pragma unroll
        for (int b = 0; b < M_BATCH; ++b) {
            const float4* xr4 = reinterpret_cast<const float4*>(X_rot + (size_t)b * K + col_base);
            reinterpret_cast<float4*>(s_xrot + b * 512)[tid] = __ldg(xr4 + tid);
        }
    }
    __syncthreads();

    float acc[M_BATCH];
    #pragma unroll
    for (int b = 0; b < M_BATCH; ++b) acc[b] = 0.0f;

    const uint32_t* bs_tile = bitstream_u32 + (int64_t)tile_u32_off[tidx];
    tile_gemmv_uniform_body<M_BATCH>(mp, bs_tile, s_xrot, s_lut, lane, w_tx, acc);

    const float ts = __half2float(tile_scales[tidx]);
    const int row_ord = strip * 32 + lane;
    #pragma unroll
    for (int b = 0; b < M_BATCH; ++b) {
        s_red[w_tx][lane] = acc[b];
        __syncthreads();
        if (w_tx == 0) {
            float s = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane]
                    + s_red[4][lane] + s_red[5][lane] + s_red[6][lane] + s_red[7][lane];
            atomicAdd(Y_rot_acc + (size_t)b * M + row_ord, s * ts);
        }
        if (b + 1 < M_BATCH) __syncthreads();
    }
}

__global__ void bl_dense_h32_epilogue_kernel(
    float* __restrict__ Y_rot_acc,
    const float* __restrict__ s_l,
    const float* __restrict__ out_sc,
    const int32_t* __restrict__ row_perm,
    const float* __restrict__ Z_aux,
    const __nv_bfloat16* __restrict__ A_perm,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y_out,
    const int M,
    const int y_stride,
    const int y_col_off,
    const int r
) {
    const int strip = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;
    const int row_ord = strip * 32 + lane;
    const size_t idx = (size_t)b * M + row_ord;
    float v = Y_rot_acc[idx];
    Y_rot_acc[idx] = 0.0f;
    #pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, v, delta);
        v = (lane & delta) ? (other - v) : (v + other);
    }
    v *= 0.1767766952966369f * s_l[row_ord] * ((out_sc != nullptr) ? out_sc[row_ord] : 1.0f);

    if (Z_aux != nullptr && r > 0) {
        const float* zb = Z_aux + b * r;
        #pragma unroll 8
        for (int j = 0; j < r; ++j) {
            v = fmaf(zb[j], __bfloat162float(__ldg(A_perm + (size_t)j * M + row_ord)), v);
        }
    }
    const int out_r = row_perm[row_ord];
    if (bias != nullptr) v += __bfloat162float(bias[out_r]);
    Y_out[(size_t)b * y_stride + y_col_off + out_r] = __float2bfloat16(v);
}

__global__ __launch_bounds__(256, 3) void bl_dense_dequant_bf16_kernel(
    const uint32_t* __restrict__ bitstream_u32,
    const int32_t* __restrict__ tile_u32_off,
    const uint8_t* __restrict__ tile_mode_id,
    const __half* __restrict__ tile_scales,
    const __half* __restrict__ lut_slab,
    const float* __restrict__ s_l,
    const float* __restrict__ out_sc,
    const int32_t* __restrict__ row_perm,
    uint16_t* __restrict__ W_out,
    const int M,
    const int K,
    const int nk
) {
    const int strip = blockIdx.x;
    const int j = blockIdx.y;
    const int tid = threadIdx.x;
    const int w_tx = tid >> 5;
    const int lane = tid & 31;

    const int tidx = strip * nk + j;
    const int mid = (int)tile_mode_id[tidx];
    const int col_base = j * 512;

    __shared__ int32_t s_out_rows[32];
    if (tid < 32) s_out_rows[tid] = row_perm[strip * 32 + tid];

    if (mid == 255) {
        __syncthreads();
        const int r_in4 = tid >> 6;
        const int c_u4  = tid & 63;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int r0 = 0; r0 < 32; r0 += 4) {
            int orow = s_out_rows[r0 + r_in4];
            uint4* dst = reinterpret_cast<uint4*>(W_out + (size_t)orow * K + col_base);
            dst[c_u4] = z4;
        }
        return;
    }

    const ModeParam mp = c_modes[mid];
    __shared__ __half s_lut[512];
    __shared__ uint16_t s_chunk[8 * 32 * 16];

    const int lut_cnt = mp.is_v1 ? 256 : 512;
    const __half* lut_g = lut_slab + mp.lut_off;
    if (lut_cnt == 512) {
        reinterpret_cast<uint32_t*>(s_lut)[tid] = __ldg(reinterpret_cast<const uint32_t*>(lut_g) + tid);
    } else if (tid < 128) {
        reinterpret_cast<uint32_t*>(s_lut)[tid] = __ldg(reinterpret_cast<const uint32_t*>(lut_g) + tid);
    }
    __syncthreads();

    const float ts = __half2float(tile_scales[tidx]);
    const int row_ord = strip * 32 + lane;
    const float row_mult = ts * 0.1767766952966369f * s_l[row_ord] * ((out_sc != nullptr) ? out_sc[row_ord] : 1.0f);
    const uint32_t* bs_tile = bitstream_u32 + (int64_t)tile_u32_off[tidx];

    dequant_bf16_uniform_body(mp, bs_tile, s_lut, s_chunk, lane, w_tx, row_mult, s_out_rows, 0, col_base, K, W_out);
}

// =============================================================================
// Pure-CUDA C++ Launch Entry Points
// =============================================================================
void launch_moe_h512_raw(
    const void* X_bf16, const float* s_r, void* X_rot_out,
    int B, int K, bool out_bf16, cudaStream_t stream
) {
    if (B <= 0) return;
    int nk = K / 512;
    int blocks = (B * nk + 3) / 4;
    if (out_bf16) {
        bl_moe_h512_fast_kernel<true><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X_bf16), s_r, X_rot_out, B, K, nk
        );
    } else {
        bl_moe_h512_fast_kernel<false><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X_bf16), s_r, X_rot_out, B, K, nk
        );
    }
}

void launch_moe_fused_swiglu_h512_raw(
    const void* gu_out_bf16, const float* dn_s_r, void* mid_rot_out,
    int num_slots, bool out_bf16, cudaStream_t stream
) {
    if (num_slots <= 0) return;
    int blocks = (num_slots + 3) / 4;
    if (out_bf16) {
        bl_moe_fused_swiglu_h512_kernel<true><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu_out_bf16), dn_s_r,
            mid_rot_out, num_slots
        );
    } else {
        bl_moe_fused_swiglu_h512_kernel<false><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu_out_bf16), dn_s_r,
            mid_rot_out, num_slots
        );
    }
}

void launch_moe_weighted_reduce_raw(
    const void* dn_out_bf16, const float* topk_weights_f32,
    const int32_t* topk_ids, const int32_t* expert_map,
    void* Y_out_bf16,
    int T, int H, int top_k, int global_num_experts, int local_num_experts,
    cudaStream_t stream
) {
    if (T <= 0) return;
    int threads = 256;
    int blocks_y = ((H / 8) + threads - 1) / threads;
    bl_moe_weighted_reduce_kernel<<<dim3(T, blocks_y), threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(dn_out_bf16),
        topk_weights_f32, topk_ids, expert_map,
        reinterpret_cast<__nv_bfloat16*>(Y_out_bf16),
        H, top_k, global_num_experts, local_num_experts
    );
}

void launch_moe_gemv_routed_raw(
    const float* X_rot_f32, const int32_t* topk_ids, const int32_t* expert_map,
    const uint32_t* bs_u32, const int32_t* tile_off, const uint8_t* tile_mid,
    const void* tile_sc_f16, const void* lut_f16, const float* s_l, const float* u_out,
    void* Y_out_bf16,
    int num_slots, int M, int K, int top_k, int global_num_experts, int local_num_experts,
    bool x_per_slot, cudaStream_t stream
) {
    if (num_slots <= 0) return;
    int ns_exp = M / 32, nk_exp = K / 512;
    if (num_slots <= 16 && nk_exp >= 2 && (nk_exp & 1) == 0) {
        if (x_per_slot) {
            bl_moe_gemv_routed_dual_kernel<true><<<dim3(num_slots, ns_exp), 512, 0, stream>>>(
                X_rot_f32, topk_ids, expert_map, bs_u32, tile_off, tile_mid,
                reinterpret_cast<const __half*>(tile_sc_f16),
                reinterpret_cast<const __half*>(lut_f16),
                s_l, u_out, reinterpret_cast<__nv_bfloat16*>(Y_out_bf16),
                M, K, ns_exp, nk_exp, top_k, global_num_experts, local_num_experts
            );
        } else {
            bl_moe_gemv_routed_dual_kernel<false><<<dim3(num_slots, ns_exp), 512, 0, stream>>>(
                X_rot_f32, topk_ids, expert_map, bs_u32, tile_off, tile_mid,
                reinterpret_cast<const __half*>(tile_sc_f16),
                reinterpret_cast<const __half*>(lut_f16),
                s_l, u_out, reinterpret_cast<__nv_bfloat16*>(Y_out_bf16),
                M, K, ns_exp, nk_exp, top_k, global_num_experts, local_num_experts
            );
        }
    } else if (x_per_slot) {
        bl_moe_gemv_routed_kernel<true><<<dim3(num_slots, ns_exp), 256, 0, stream>>>(
            X_rot_f32, topk_ids, expert_map, bs_u32, tile_off, tile_mid,
            reinterpret_cast<const __half*>(tile_sc_f16),
            reinterpret_cast<const __half*>(lut_f16),
            s_l, u_out, reinterpret_cast<__nv_bfloat16*>(Y_out_bf16),
            M, K, ns_exp, nk_exp, top_k, global_num_experts, local_num_experts
        );
    } else {
        bl_moe_gemv_routed_kernel<false><<<dim3(num_slots, ns_exp), 256, 0, stream>>>(
            X_rot_f32, topk_ids, expert_map, bs_u32, tile_off, tile_mid,
            reinterpret_cast<const __half*>(tile_sc_f16),
            reinterpret_cast<const __half*>(lut_f16),
            s_l, u_out, reinterpret_cast<__nv_bfloat16*>(Y_out_bf16),
            M, K, ns_exp, nk_exp, top_k, global_num_experts, local_num_experts
        );
    }
}

void launch_moe_build_groups_raw(
    const int32_t* topk_ids, const int32_t* expert_map,
    int32_t* group_expert, int32_t* group_slots, uint8_t* group_len,
    int num_slots, int global_num_experts, int local_num_experts,
    cudaStream_t stream
) {
    if (num_slots <= 0) return;
    int threads = (local_num_experts <= 256) ? 256 : 512;
    bl_moe_build_groups_kernel<<<1, threads, 0, stream>>>(
        topk_ids, expert_map, group_expert, group_slots, group_len,
        num_slots, global_num_experts, local_num_experts
    );
}

void launch_moe_grouped_gemmv_raw(
    const float* X_rot_f32,
    const int32_t* group_expert, const int32_t* group_slots, const uint8_t* group_len,
    const uint32_t* bs_u32, const int32_t* tile_off, const uint8_t* tile_mid,
    const void* tile_sc_f16, const void* lut_f16, const float* s_l, const float* u_out,
    void* Y_out_bf16,
    int max_groups, int M, int K, int top_k, bool x_per_slot,
    cudaStream_t stream
) {
    if (max_groups <= 0) return;
    int ns_exp = M / 32, nk_exp = K / 512;
    if (x_per_slot) {
        bl_moe_grouped_gemmv_kernel<true><<<dim3(max_groups, ns_exp), 256, 0, stream>>>(
            X_rot_f32, group_expert, group_slots, group_len,
            bs_u32, tile_off, tile_mid,
            reinterpret_cast<const __half*>(tile_sc_f16),
            reinterpret_cast<const __half*>(lut_f16),
            s_l, u_out, reinterpret_cast<__nv_bfloat16*>(Y_out_bf16),
            M, K, ns_exp, nk_exp, top_k
        );
    } else {
        bl_moe_grouped_gemmv_kernel<false><<<dim3(max_groups, ns_exp), 256, 0, stream>>>(
            X_rot_f32, group_expert, group_slots, group_len,
            bs_u32, tile_off, tile_mid,
            reinterpret_cast<const __half*>(tile_sc_f16),
            reinterpret_cast<const __half*>(lut_f16),
            s_l, u_out, reinterpret_cast<__nv_bfloat16*>(Y_out_bf16),
            M, K, ns_exp, nk_exp, top_k
        );
    }
}

void launch_moe_mark_active_raw(
    const int32_t* topk_ids, const int32_t* expert_map,
    uint8_t* active_mask_u8,
    int num_slots, int global_num_experts, int local_num_experts,
    cudaStream_t stream
) {
    cudaMemsetAsync(active_mask_u8, 0, (size_t)local_num_experts, stream);
    if (num_slots <= 0) return;
    int blocks = (num_slots + 255) / 256;
    if (blocks > 32) blocks = 32;
    bl_moe_mark_active_kernel<<<blocks, 256, 0, stream>>>(
        topk_ids, expert_map, active_mask_u8, num_slots, global_num_experts, local_num_experts
    );
}

void launch_moe_dequant_chunk_bf16_raw(
    const uint8_t* active_mask_u8, const int32_t* active_experts,
    int e_start, int chunk_len, int local_num_experts,
    const uint32_t* bs_u32, const int32_t* tile_off, const uint8_t* tile_mid,
    const void* tile_sc_f16, const void* lut_f16, const float* s_l, const float* u_out,
    void* W_out_bf16,
    int M, int K, cudaStream_t stream
) {
    if (chunk_len <= 0) return;
    int ns_exp = M / 32, nk_exp = K / 512;
    bl_moe_dequant_chunk_bf16_kernel<<<dim3(chunk_len * ns_exp, nk_exp), 256, 0, stream>>>(
        active_mask_u8, active_experts, bs_u32, tile_off, tile_mid,
        reinterpret_cast<const __half*>(tile_sc_f16),
        reinterpret_cast<const __half*>(lut_f16),
        s_l, u_out, reinterpret_cast<uint16_t*>(W_out_bf16),
        e_start, local_num_experts, M, K, ns_exp, nk_exp
    );
}

void launch_dense_h512_input_raw(
    const void* X_bf16, const float* in_sc, const int32_t* col_perm,
    const float* s_r, void* X_rot_out,
    int B, int K, bool out_bf16, cudaStream_t stream
) {
    if (B <= 0) return;
    int nk = K / 512;
    int blocks = (B * nk + 3) / 4;
    if (out_bf16) {
        bl_dense_h512_fast_kernel<true><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X_bf16), in_sc, col_perm, s_r, X_rot_out, B, K, nk
        );
    } else {
        bl_dense_h512_fast_kernel<false><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X_bf16), in_sc, col_perm, s_r, X_rot_out, B, K, nk
        );
    }
}

void launch_dense_gemv_fused_raw(
    const void* X_bf16, const float* X_rot_f32,
    const uint32_t* bs_u32, const int32_t* tile_off, const uint8_t* tile_mid,
    const void* tile_sc_f16, const void* lut_f16,
    const float* s_l, const float* out_sc, const int32_t* row_perm,
    const void* aux_b_bf16, const void* aux_a_perm_bf16, const void* bias_bf16,
    float* z_aux_f32, float* y_rot_f32, void* y_out_bf16,
    int B, int M, int K, int y_stride, int y_col_off, int r,
    cudaStream_t stream
) {
    if (B <= 0) return;
    int ns = M / 32, nk = K / 512;
    if (r > 0 && aux_b_bf16 != nullptr) {
        bl_dense_aux_xb_kernel<<<dim3(B, r), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(X_bf16),
            reinterpret_cast<const __nv_bfloat16*>(aux_b_bf16),
            z_aux_f32, K, r
        );
    }
    const __half* ts_p = reinterpret_cast<const __half*>(tile_sc_f16);
    const __half* lut_p = reinterpret_cast<const __half*>(lut_f16);
    dim3 grid(ns, nk);
    #define DISPATCH_DENSE_GEMV(BB) \
        case BB: bl_dense_gemv_splitk_kernel<BB><<<grid, 256, 0, stream>>>(X_rot_f32, bs_u32, tile_off, tile_mid, ts_p, lut_p, y_rot_f32, M, K, nk); break;
    switch (B) {
        DISPATCH_DENSE_GEMV(1)
        DISPATCH_DENSE_GEMV(2)
        DISPATCH_DENSE_GEMV(3)
        DISPATCH_DENSE_GEMV(4)
        DISPATCH_DENSE_GEMV(5)
        DISPATCH_DENSE_GEMV(6)
        DISPATCH_DENSE_GEMV(7)
        DISPATCH_DENSE_GEMV(8)
    }
    #undef DISPATCH_DENSE_GEMV

    bl_dense_h32_epilogue_kernel<<<dim3(ns, B), 32, 0, stream>>>(
        y_rot_f32, s_l, out_sc, row_perm,
        (r > 0) ? z_aux_f32 : nullptr,
        reinterpret_cast<const __nv_bfloat16*>(aux_a_perm_bf16),
        reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
        reinterpret_cast<__nv_bfloat16*>(y_out_bf16),
        M, y_stride, y_col_off, r
    );
}

void launch_dense_dequant_bf16_raw(
    const uint32_t* bs_u32, const int32_t* tile_off, const uint8_t* tile_mid,
    const void* tile_sc_f16, const void* lut_f16,
    const float* s_l, const float* out_sc, const int32_t* row_perm,
    void* W_out_bf16,
    int M, int K, cudaStream_t stream
) {
    int ns = M / 32, nk = K / 512;
    bl_dense_dequant_bf16_kernel<<<dim3(ns, nk), 256, 0, stream>>>(
        bs_u32, tile_off, tile_mid,
        reinterpret_cast<const __half*>(tile_sc_f16),
        reinterpret_cast<const __half*>(lut_f16),
        s_l, out_sc, row_perm,
        reinterpret_cast<uint16_t*>(W_out_bf16),
        M, K, nk
    );
}

} // namespace bitlimit
