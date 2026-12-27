// PyTorch / pybind11 host bindings for BitLimit inference kernels.

#include "bitlimit_kernels.h"

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

static void launch_moe_h512(
    torch::Tensor X, torch::Tensor s_r, torch::Tensor out_buf, bool out_bf16
) {
    bitlimit::launch_moe_h512_raw(
        X.data_ptr(), s_r.data_ptr<float>(), out_buf.data_ptr(),
        (int)X.size(0), (int)X.size(1), out_bf16, at::cuda::getCurrentCUDAStream()
    );
}

static void launch_moe_fused_swiglu_h512(
    torch::Tensor gu_out, torch::Tensor dn_s_r, torch::Tensor mid_rot_out, bool out_bf16
) {
    bitlimit::launch_moe_fused_swiglu_h512_raw(
        gu_out.data_ptr(), dn_s_r.data_ptr<float>(), mid_rot_out.data_ptr(),
        (int)gu_out.size(0), out_bf16, at::cuda::getCurrentCUDAStream()
    );
}

static void launch_moe_weighted_reduce(
    torch::Tensor dn_out, torch::Tensor topk_weights_f32,
    c10::optional<torch::Tensor> topk_ids_opt,
    c10::optional<torch::Tensor> expert_map_opt,
    torch::Tensor Y_out,
    int T, int H, int top_k, int global_num_experts, int local_num_experts
) {
    const int32_t* tids = (topk_ids_opt.has_value() && topk_ids_opt->numel() > 0) ? topk_ids_opt->data_ptr<int32_t>() : nullptr;
    const int32_t* emap = (expert_map_opt.has_value() && expert_map_opt->numel() > 0) ? expert_map_opt->data_ptr<int32_t>() : nullptr;
    bitlimit::launch_moe_weighted_reduce_raw(
        dn_out.data_ptr(), topk_weights_f32.data_ptr<float>(),
        tids, emap, Y_out.data_ptr(),
        T, H, top_k, global_num_experts, local_num_experts, at::cuda::getCurrentCUDAStream()
    );
}

static void launch_moe_gemv_routed(
    torch::Tensor X_rot, torch::Tensor topk_ids_i32,
    c10::optional<torch::Tensor> expert_map_opt,
    torch::Tensor bs, torch::Tensor off, torch::Tensor mid,
    torch::Tensor ts, torch::Tensor lut, torch::Tensor s_l,
    c10::optional<torch::Tensor> u_out_opt,
    torch::Tensor Y_out,
    int M, int K, int top_k, int global_num_experts, int local_num_experts, bool x_per_slot
) {
    TORCH_CHECK(lut.dtype() == torch::kFloat16, "BitLimit LUT must be float16, got ", lut.dtype());
    const int32_t* emap = (expert_map_opt.has_value() && expert_map_opt->numel() > 0) ? expert_map_opt->data_ptr<int32_t>() : nullptr;
    const float* uout = (u_out_opt.has_value() && u_out_opt->numel() > 0) ? u_out_opt->data_ptr<float>() : nullptr;
    bitlimit::launch_moe_gemv_routed_raw(
        X_rot.data_ptr<float>(), topk_ids_i32.data_ptr<int32_t>(), emap,
        reinterpret_cast<const uint32_t*>(bs.data_ptr<int32_t>()),
        off.data_ptr<int32_t>(), mid.data_ptr<uint8_t>(),
        ts.data_ptr(), lut.data_ptr(), s_l.data_ptr<float>(), uout,
        Y_out.data_ptr(),
        (int)topk_ids_i32.numel(), M, K, top_k, global_num_experts, local_num_experts,
        x_per_slot, at::cuda::getCurrentCUDAStream()
    );
}

static void launch_moe_build_groups(
    torch::Tensor topk_ids_i32,
    c10::optional<torch::Tensor> expert_map_opt,
    torch::Tensor group_expert, torch::Tensor group_slots, torch::Tensor group_len,
    int global_num_experts, int local_num_experts
) {
    int num_slots = (int)topk_ids_i32.numel();
    TORCH_CHECK(num_slots <= 2048 && local_num_experts <= 512, "Grouped decode supports <=2048 slots and <=512 local experts");
    const int32_t* emap = (expert_map_opt.has_value() && expert_map_opt->numel() > 0) ? expert_map_opt->data_ptr<int32_t>() : nullptr;
    bitlimit::launch_moe_build_groups_raw(
        topk_ids_i32.data_ptr<int32_t>(), emap,
        group_expert.data_ptr<int32_t>(), group_slots.data_ptr<int32_t>(), group_len.data_ptr<uint8_t>(),
        num_slots, global_num_experts, local_num_experts, at::cuda::getCurrentCUDAStream()
    );
}

static void launch_moe_grouped_gemmv(
    torch::Tensor X_rot,
    torch::Tensor group_expert, torch::Tensor group_slots, torch::Tensor group_len,
    torch::Tensor bs, torch::Tensor off, torch::Tensor mid,
    torch::Tensor ts, torch::Tensor lut, torch::Tensor s_l,
    c10::optional<torch::Tensor> u_out_opt,
    torch::Tensor Y_out,
    int M, int K, int top_k, bool x_per_slot
) {
    TORCH_CHECK(lut.dtype() == torch::kFloat16, "BitLimit LUT must be float16, got ", lut.dtype());
    const float* uout = (u_out_opt.has_value() && u_out_opt->numel() > 0) ? u_out_opt->data_ptr<float>() : nullptr;
    bitlimit::launch_moe_grouped_gemmv_raw(
        X_rot.data_ptr<float>(),
        group_expert.data_ptr<int32_t>(), group_slots.data_ptr<int32_t>(), group_len.data_ptr<uint8_t>(),
        reinterpret_cast<const uint32_t*>(bs.data_ptr<int32_t>()),
        off.data_ptr<int32_t>(), mid.data_ptr<uint8_t>(),
        ts.data_ptr(), lut.data_ptr(), s_l.data_ptr<float>(), uout,
        Y_out.data_ptr(),
        (int)group_expert.numel(), M, K, top_k, x_per_slot, at::cuda::getCurrentCUDAStream()
    );
}

static void launch_moe_mark_active(
    torch::Tensor topk_ids_i32,
    c10::optional<torch::Tensor> expert_map_opt,
    torch::Tensor active_mask_u8,
    int global_num_experts, int local_num_experts
) {
    const int32_t* emap = (expert_map_opt.has_value() && expert_map_opt->numel() > 0) ? expert_map_opt->data_ptr<int32_t>() : nullptr;
    bitlimit::launch_moe_mark_active_raw(
        topk_ids_i32.data_ptr<int32_t>(), emap, active_mask_u8.data_ptr<uint8_t>(),
        (int)topk_ids_i32.numel(), global_num_experts, local_num_experts, at::cuda::getCurrentCUDAStream()
    );
}

static void launch_moe_dequant_chunk_bf16(
    c10::optional<torch::Tensor> active_mask_opt,
    int e_start, int chunk_len, int local_num_experts,
    torch::Tensor bs, torch::Tensor off, torch::Tensor mid,
    torch::Tensor ts, torch::Tensor lut, torch::Tensor s_l,
    c10::optional<torch::Tensor> u_out_opt,
    torch::Tensor W_out, int M, int K
) {
    TORCH_CHECK(lut.dtype() == torch::kFloat16, "BitLimit LUT must be float16, got ", lut.dtype());
    const uint8_t* amask = (active_mask_opt.has_value() && active_mask_opt->numel() > 0) ? active_mask_opt->data_ptr<uint8_t>() : nullptr;
    const float* uout = (u_out_opt.has_value() && u_out_opt->numel() > 0) ? u_out_opt->data_ptr<float>() : nullptr;
    bitlimit::launch_moe_dequant_chunk_bf16_raw(
        amask, nullptr, e_start, chunk_len, local_num_experts,
        reinterpret_cast<const uint32_t*>(bs.data_ptr<int32_t>()),
        off.data_ptr<int32_t>(), mid.data_ptr<uint8_t>(),
        ts.data_ptr(), lut.data_ptr(), s_l.data_ptr<float>(), uout,
        W_out.data_ptr(), M, K, at::cuda::getCurrentCUDAStream()
    );
}

static void launch_moe_dequant_active_bf16(
    torch::Tensor active_experts_i32,
    torch::Tensor bs, torch::Tensor off, torch::Tensor mid,
    torch::Tensor ts, torch::Tensor lut, torch::Tensor s_l,
    torch::Tensor W_out, int M, int K,
    c10::optional<torch::Tensor> u_out_opt = c10::nullopt
) {
    TORCH_CHECK(lut.dtype() == torch::kFloat16, "BitLimit LUT must be float16, got ", lut.dtype());
    const float* uout = (u_out_opt.has_value() && u_out_opt->numel() > 0) ? u_out_opt->data_ptr<float>() : nullptr;
    bitlimit::launch_moe_dequant_chunk_bf16_raw(
        nullptr, active_experts_i32.data_ptr<int32_t>(), 0, (int)active_experts_i32.numel(), 0,
        reinterpret_cast<const uint32_t*>(bs.data_ptr<int32_t>()),
        off.data_ptr<int32_t>(), mid.data_ptr<uint8_t>(),
        ts.data_ptr(), lut.data_ptr(), s_l.data_ptr<float>(), uout,
        W_out.data_ptr(), M, K, at::cuda::getCurrentCUDAStream()
    );
}

static void launch_dense_h512_input(
    torch::Tensor X, c10::optional<torch::Tensor> in_sc, torch::Tensor col_perm,
    torch::Tensor s_r, torch::Tensor out_buf, bool out_bf16
) {
    const float* isc = (in_sc.has_value() && in_sc->numel() > 0) ? in_sc->data_ptr<float>() : nullptr;
    bitlimit::launch_dense_h512_input_raw(
        X.data_ptr(), isc, col_perm.data_ptr<int32_t>(), s_r.data_ptr<float>(), out_buf.data_ptr(),
        (int)X.size(0), (int)X.size(1), out_bf16, at::cuda::getCurrentCUDAStream()
    );
}

static void launch_dense_gemv_fused(
    torch::Tensor X_bf16, torch::Tensor X_rot_f32,
    torch::Tensor bs, torch::Tensor off, torch::Tensor mid,
    torch::Tensor ts, torch::Tensor lut,
    torch::Tensor s_l, c10::optional<torch::Tensor> out_sc, torch::Tensor row_perm,
    c10::optional<torch::Tensor> aux_b_col, c10::optional<torch::Tensor> aux_a_perm,
    c10::optional<torch::Tensor> bias,
    torch::Tensor z_aux_buf, torch::Tensor y_rot_buf, torch::Tensor y_out,
    int M, int y_stride, int y_col_off
) {
    int B = (int)X_rot_f32.size(0), K = (int)X_rot_f32.size(1);
    TORCH_CHECK(B >= 1 && B <= 8, "launch_dense_gemv_fused supports B in 1..8, got ", B);
    TORCH_CHECK(lut.dtype() == torch::kFloat16, "BitLimit LUT must be float16, got ", lut.dtype());
    int r = (aux_b_col.has_value() && aux_b_col->numel() > 0) ? (int)aux_b_col->size(0) : 0;
    const float* osc = (out_sc.has_value() && out_sc->numel() > 0) ? out_sc->data_ptr<float>() : nullptr;
    const void* b_p = (r > 0) ? aux_b_col->data_ptr() : nullptr;
    const void* a_p = (r > 0 && aux_a_perm.has_value()) ? aux_a_perm->data_ptr() : nullptr;
    const void* bias_p = (bias.has_value() && bias->numel() > 0) ? bias->data_ptr() : nullptr;
    bitlimit::launch_dense_gemv_fused_raw(
        X_bf16.data_ptr(), X_rot_f32.data_ptr<float>(),
        reinterpret_cast<const uint32_t*>(bs.data_ptr<int32_t>()),
        off.data_ptr<int32_t>(), mid.data_ptr<uint8_t>(),
        ts.data_ptr(), lut.data_ptr(),
        s_l.data_ptr<float>(), osc, row_perm.data_ptr<int32_t>(),
        b_p, a_p, bias_p,
        z_aux_buf.data_ptr<float>(), y_rot_buf.data_ptr<float>(), y_out.data_ptr(),
        B, M, K, y_stride, y_col_off, r, at::cuda::getCurrentCUDAStream()
    );
}

static void launch_dense_dequant_bf16(
    torch::Tensor bs, torch::Tensor off, torch::Tensor mid,
    torch::Tensor ts, torch::Tensor lut,
    torch::Tensor s_l, c10::optional<torch::Tensor> out_sc, torch::Tensor row_perm,
    torch::Tensor W_out, int M, int K
) {
    TORCH_CHECK(lut.dtype() == torch::kFloat16, "BitLimit LUT must be float16, got ", lut.dtype());
    const float* osc = (out_sc.has_value() && out_sc->numel() > 0) ? out_sc->data_ptr<float>() : nullptr;
    bitlimit::launch_dense_dequant_bf16_raw(
        reinterpret_cast<const uint32_t*>(bs.data_ptr<int32_t>()),
        off.data_ptr<int32_t>(), mid.data_ptr<uint8_t>(),
        ts.data_ptr(), lut.data_ptr(),
        s_l.data_ptr<float>(), osc, row_perm.data_ptr<int32_t>(),
        W_out.data_ptr(), M, K, at::cuda::getCurrentCUDAStream()
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_moe_h512", &launch_moe_h512, "Register-only block-512 input transform");
    m.def("launch_moe_fused_swiglu_h512", &launch_moe_fused_swiglu_h512, "Fused SwiGLU + block-512 transform");
    m.def("launch_moe_weighted_reduce", &launch_moe_weighted_reduce, "Vectorized Top-K weighted reduction");
    m.def("launch_moe_gemv_routed", &launch_moe_gemv_routed, "Single-token routed MoE GEMV");
    m.def("launch_moe_build_groups", &launch_moe_build_groups, "GPU expert bucketing (M_TILE=4)");
    m.def("launch_moe_grouped_gemmv", &launch_moe_grouped_gemmv, "Grouped multi-token MoE GEMM-V");
    m.def("launch_moe_mark_active", &launch_moe_mark_active, "Active expert bitmask builder");
    m.def("launch_moe_dequant_chunk_bf16", &launch_moe_dequant_chunk_bf16, "Active-skip chunked BF16 dequant");
    m.def(
        "launch_moe_dequant_active_bf16",
        &launch_moe_dequant_active_bf16,
        "Active-expert BF16 dequant",
        py::arg("active_experts_i32"), py::arg("bs"), py::arg("off"), py::arg("mid"),
        py::arg("ts"), py::arg("lut"), py::arg("s_l"), py::arg("W_out"),
        py::arg("M"), py::arg("K"), py::arg("u_out_opt") = c10::nullopt
    );
    m.def("launch_dense_h512_input", &launch_dense_h512_input, "Dense input permute + block-512 transform");
    m.def("launch_dense_gemv_fused", &launch_dense_gemv_fused, "Fused Split-K dense GEMV (B=1..8)");
    m.def("launch_dense_dequant_bf16", &launch_dense_dequant_bf16, "Dense BF16 tile dequantization");
}
