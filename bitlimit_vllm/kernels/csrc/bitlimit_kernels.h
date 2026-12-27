#pragma once
// Pure C/CUDA ABI header for BitLimit inference kernels.

#include <cuda_runtime.h>
#include <cstdint>

namespace bitlimit {

void launch_moe_h512_raw(
    const void* X_bf16, const float* s_r, void* X_rot_out,
    int B, int K, bool out_bf16, cudaStream_t stream
);

void launch_moe_fused_swiglu_h512_raw(
    const void* gu_out_bf16, const float* dn_s_r, void* mid_rot_out,
    int num_slots, bool out_bf16, cudaStream_t stream
);

void launch_moe_weighted_reduce_raw(
    const void* dn_out_bf16, const float* topk_weights_f32,
    const int32_t* topk_ids, const int32_t* expert_map,
    void* Y_out_bf16,
    int T, int H, int top_k, int global_num_experts, int local_num_experts,
    cudaStream_t stream
);

void launch_moe_gemv_routed_raw(
    const float* X_rot_f32, const int32_t* topk_ids, const int32_t* expert_map,
    const uint32_t* bs_u32, const int32_t* tile_off, const uint8_t* tile_mid,
    const void* tile_sc_f16, const void* lut_f16, const float* s_l, const float* u_out,
    void* Y_out_bf16,
    int num_slots, int M, int K, int top_k, int global_num_experts, int local_num_experts,
    bool x_per_slot, cudaStream_t stream
);

void launch_moe_build_groups_raw(
    const int32_t* topk_ids, const int32_t* expert_map,
    int32_t* group_expert, int32_t* group_slots, uint8_t* group_len,
    int num_slots, int global_num_experts, int local_num_experts,
    cudaStream_t stream
);

void launch_moe_grouped_gemmv_raw(
    const float* X_rot_f32,
    const int32_t* group_expert, const int32_t* group_slots, const uint8_t* group_len,
    const uint32_t* bs_u32, const int32_t* tile_off, const uint8_t* tile_mid,
    const void* tile_sc_f16, const void* lut_f16, const float* s_l, const float* u_out,
    void* Y_out_bf16,
    int max_groups, int M, int K, int top_k, bool x_per_slot,
    cudaStream_t stream
);

void launch_moe_mark_active_raw(
    const int32_t* topk_ids, const int32_t* expert_map,
    uint8_t* active_mask_u8,
    int num_slots, int global_num_experts, int local_num_experts,
    cudaStream_t stream
);

void launch_moe_dequant_chunk_bf16_raw(
    const uint8_t* active_mask_u8, const int32_t* active_experts,
    int e_start, int chunk_len, int local_num_experts,
    const uint32_t* bs_u32, const int32_t* tile_off, const uint8_t* tile_mid,
    const void* tile_sc_f16, const void* lut_f16, const float* s_l, const float* u_out,
    void* W_out_bf16,
    int M, int K, cudaStream_t stream
);

void launch_dense_h512_input_raw(
    const void* X_bf16, const float* in_sc, const int32_t* col_perm,
    const float* s_r, void* X_rot_out,
    int B, int K, bool out_bf16, cudaStream_t stream
);

void launch_dense_gemv_fused_raw(
    const void* X_bf16, const float* X_rot_f32,
    const uint32_t* bs_u32, const int32_t* tile_off, const uint8_t* tile_mid,
    const void* tile_sc_f16, const void* lut_f16,
    const float* s_l, const float* out_sc, const int32_t* row_perm,
    const void* aux_b_bf16, const void* aux_a_perm_bf16, const void* bias_bf16,
    float* z_aux_f32, float* y_rot_f32, void* y_out_bf16,
    int B, int M, int K, int y_stride, int y_col_off, int r,
    cudaStream_t stream
);

void launch_dense_dequant_bf16_raw(
    const uint32_t* bs_u32, const int32_t* tile_off, const uint8_t* tile_mid,
    const void* tile_sc_f16, const void* lut_f16,
    const float* s_l, const float* out_sc, const int32_t* row_perm,
    void* W_out_bf16,
    int M, int K, cudaStream_t stream
);

} // namespace bitlimit
