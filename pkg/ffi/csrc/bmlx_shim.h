#ifndef BMLX_SHIM_H
#define BMLX_SHIM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// DType enum matching mlx_dtype
enum {
    BMLX_BOOL      = 0,
    BMLX_UINT8     = 1,
    BMLX_UINT16    = 2,
    BMLX_UINT32    = 3,
    BMLX_UINT64    = 4,
    BMLX_INT8      = 5,
    BMLX_INT16     = 6,
    BMLX_INT32     = 7,
    BMLX_INT64     = 8,
    BMLX_FLOAT16   = 9,
    BMLX_FLOAT32   = 10,
    BMLX_FLOAT64   = 11,
    BMLX_BFLOAT16  = 12,
    BMLX_COMPLEX64 = 13,
};

// Lifecycle & error state
int32_t  bmlx_init(void);
uint64_t bmlx_last_error_copy(uint8_t* dst, uint64_t cap);
void     bmlx_clear_error(void);

// Memory & Metal stats
int32_t  bmlx_metal_available(void);
uint64_t bmlx_get_active_memory(void);
uint64_t bmlx_get_peak_memory(void);
uint64_t bmlx_get_cache_memory(void);
int32_t  bmlx_reset_peak_memory(void);
int32_t  bmlx_clear_cache(void);
int32_t  bmlx_set_wired_limit(uint64_t limit_bytes);
int32_t  bmlx_set_cache_limit(uint64_t limit_bytes);
int32_t  bmlx_set_memory_limit(uint64_t limit_bytes);
int32_t  bmlx_synchronize(void);

// Tensor handle lifecycle (0 = null/error)
uint64_t bmlx_array_retain(uint64_t h);
void     bmlx_array_free(uint64_t h);
uint64_t bmlx_array_ndim(uint64_t h);
int32_t  bmlx_array_dim(uint64_t h, int32_t axis);
int32_t  bmlx_array_dtype(uint64_t h);
uint64_t bmlx_array_size(uint64_t h);
uint64_t bmlx_array_nbytes(uint64_t h);

// Constructors & host transfers
uint64_t bmlx_scalar_f32(float val);
uint64_t bmlx_scalar_i32(int32_t val);
uint64_t bmlx_scalar_bf16_from_f32(float val);
uint64_t bmlx_from_f32(const float* data, const int32_t* shape, uint64_t ndim);
uint64_t bmlx_from_i32(const int32_t* data, const int32_t* shape, uint64_t ndim);
uint64_t bmlx_from_u32(const uint32_t* data, const int32_t* shape, uint64_t ndim);
uint64_t bmlx_from_u16_bf16(const uint16_t* data, const int32_t* shape, uint64_t ndim);
uint64_t bmlx_zeros(const int32_t* shape, uint64_t ndim, int32_t dtype);
uint64_t bmlx_ones(const int32_t* shape, uint64_t ndim, int32_t dtype);
uint64_t bmlx_arange_i32(int32_t start, int32_t stop, int32_t step);

int32_t  bmlx_eval_batch(const uint64_t* handles, uint64_t count);
int32_t  bmlx_async_eval_batch(const uint64_t* handles, uint64_t count);
int32_t  bmlx_item_i32(uint64_t h, int32_t* out_val);
int32_t  bmlx_item_f32(uint64_t h, float* out_val);
int32_t  bmlx_copy_f32(uint64_t h, float* dst, uint64_t count);
int32_t  bmlx_copy_i32(uint64_t h, int32_t* dst, uint64_t count);
int32_t  bmlx_copy_i64(uint64_t h, int64_t* dst, uint64_t count);

// Safetensors I/O
uint64_t bmlx_load_safetensors(const char* path);
uint64_t bmlx_map_get(uint64_t map_h, const char* key);
void     bmlx_map_free(uint64_t map_h);

// Core math & neural ops
uint64_t bmlx_astype(uint64_t a, int32_t dtype);
uint64_t bmlx_contiguous(uint64_t a);
uint64_t bmlx_reshape(uint64_t a, const int32_t* shape, uint64_t ndim);
uint64_t bmlx_transpose(uint64_t a, const int32_t* axes, uint64_t ndim);
uint64_t bmlx_tile(uint64_t a, const int32_t* reps, uint64_t ndim);
uint64_t bmlx_expand_dims(uint64_t a, int32_t axis);
uint64_t bmlx_squeeze_axis(uint64_t a, int32_t axis);
uint64_t bmlx_repeat_axis(uint64_t a, int32_t repeats, int32_t axis);
uint64_t bmlx_slice(uint64_t a, const int32_t* start, const int32_t* stop, const int32_t* strides, uint64_t ndim);
uint64_t bmlx_slice_update(uint64_t src, uint64_t upd, const int32_t* start, const int32_t* stop, const int32_t* strides, uint64_t ndim);
uint64_t bmlx_concat_axis(const uint64_t* handles, uint64_t count, int32_t axis);
uint64_t bmlx_take_axis(uint64_t a, uint64_t indices, int32_t axis);
uint64_t bmlx_take_along_axis(uint64_t a, uint64_t indices, int32_t axis);
uint64_t bmlx_put_along_axis(uint64_t a, uint64_t indices, uint64_t values, int32_t axis);

uint64_t bmlx_add(uint64_t a, uint64_t b);
uint64_t bmlx_sub(uint64_t a, uint64_t b);
uint64_t bmlx_mul(uint64_t a, uint64_t b);
uint64_t bmlx_div(uint64_t a, uint64_t b);
uint64_t bmlx_mul_scalar_f32(uint64_t a, float s);
uint64_t bmlx_add_scalar_f32(uint64_t a, float s);
uint64_t bmlx_maximum(uint64_t a, uint64_t b);
uint64_t bmlx_maximum_scalar_f32(uint64_t a, float s);
uint64_t bmlx_abs(uint64_t a);
uint64_t bmlx_sign(uint64_t a);
uint64_t bmlx_sqrt(uint64_t a);
uint64_t bmlx_rsqrt(uint64_t a);
uint64_t bmlx_exp(uint64_t a);
uint64_t bmlx_log1p(uint64_t a);
uint64_t bmlx_sigmoid(uint64_t a);
uint64_t bmlx_silu(uint64_t a);
uint64_t bmlx_softplus(uint64_t a);
uint64_t bmlx_where(uint64_t cond, uint64_t x, uint64_t y);
uint64_t bmlx_less(uint64_t a, uint64_t b);
uint64_t bmlx_greater_equal(uint64_t a, uint64_t b);
uint64_t bmlx_logical_and(uint64_t a, uint64_t b);
uint64_t bmlx_logical_or(uint64_t a, uint64_t b);

uint64_t bmlx_sum_axis(uint64_t a, int32_t axis, int32_t keepdims);
uint64_t bmlx_mean_axis(uint64_t a, int32_t axis, int32_t keepdims);
uint64_t bmlx_softmax_axis(uint64_t a, int32_t axis, int32_t precise);
uint64_t bmlx_argpartition_axis(uint64_t a, int32_t kth, int32_t axis);
uint64_t bmlx_argmax_axis(uint64_t a, int32_t axis, int32_t keepdims);

uint64_t bmlx_matmul(uint64_t a, uint64_t b);
uint64_t bmlx_qmm(uint64_t x, uint64_t w, uint64_t scales, uint64_t biases, int32_t group_size, int32_t bits);
uint64_t bmlx_gather_qmm(uint64_t x, uint64_t w, uint64_t scales, uint64_t biases, uint64_t rhs_indices, int32_t group_size, int32_t bits, int32_t sorted_indices);
uint64_t bmlx_dequantize(uint64_t w, uint64_t scales, uint64_t biases, int32_t group_size, int32_t bits, int32_t dtype);
uint64_t bmlx_conv1d(uint64_t input, uint64_t weight, int32_t stride, int32_t padding, int32_t dilation, int32_t groups);

// Fast Metal kernels built into MLX
uint64_t bmlx_fast_rms_norm(uint64_t x, uint64_t weight_or_0, float eps);
uint64_t bmlx_fast_rope(uint64_t x, int32_t dims, int32_t traditional, float base, float scale, int32_t offset);
uint64_t bmlx_fast_rope_dynamic(uint64_t x, int32_t dims, int32_t traditional, float base, float scale, uint64_t offset_arr);
uint64_t bmlx_fast_sdpa(uint64_t q, uint64_t k, uint64_t v, float scale, const char* mask_mode, uint64_t mask_arr_or_0);
int32_t  bmlx_fast_gated_delta_update(
    uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta,
    uint64_t state_or_0, uint64_t mask_or_0,
    uint64_t* out_y, uint64_t* out_state
);

// Fast Qwen4 PLE sharded mmap gather (zero GPU sync, zero extra GPU RAM)
uint64_t bmlx_ple_open(const char* model_dir, uint32_t layer_idx, uint32_t num_shards, uint32_t dims);
void     bmlx_ple_close(uint64_t ple_h);
uint64_t bmlx_ple_gather(uint64_t ple_h, const int64_t* flat_indices, uint64_t count, int32_t out_dtype);

// Custom fused Metal kernels & helpers for Qwen4 hot paths
uint64_t bmlx_qwen4_depthwise_conv1d(uint64_t x, uint64_t weight, int32_t dilation);
uint64_t bmlx_qwen4_gdn_decay(uint64_t a_log, uint64_t a, uint64_t dt_bias);
uint64_t bmlx_qwen4_l2_norm_qk(uint64_t x, float scale);
uint64_t bmlx_qwen4_grouped_rmsnorm(uint64_t x, uint64_t scale_f32, int32_t groups, int32_t group_size, float eps);
uint64_t bmlx_qwen4_rmsnorm_1plus(uint64_t x, uint64_t scale_f32, float eps);
uint64_t bmlx_qwen4_hc_down_silu(uint64_t down_out, int32_t hc_count, int32_t lowrank);
uint64_t bmlx_qwen4_hc_mix_mean(uint64_t mix_up, uint64_t normed, int32_t hc_count, int32_t hidden_size);
uint64_t bmlx_qwen4_hc_inject_fused(uint64_t hyper_in, uint64_t branch, uint64_t down_inj_out, int32_t lowrank, int32_t hc_count, int32_t hidden_size);
uint64_t bmlx_qwen4_hc_inject_raw(uint64_t hyper_in, uint64_t branch, uint64_t raw_block_inj, int32_t hc_count, int32_t hidden_size);
uint64_t bmlx_qwen4_rmsnorm_gated_offset(uint64_t y, uint64_t fused_qkvzba, uint64_t weight, int32_t z_offset, int32_t fused_stride);
uint64_t bmlx_qwen4_rmsnorm_gated(uint64_t y, uint64_t z, uint64_t weight, float eps);
uint64_t bmlx_qwen4_hc_inject(uint64_t hyper_in, uint64_t branch, uint64_t inj_weights);
int32_t  bmlx_qwen4_gdn_fused_prep(
    uint64_t fused_qkvzba, uint64_t conv_st_or_0, uint64_t conv_weight,
    uint64_t a_log, uint64_t dt_bias,
    int32_t num_k_heads, int32_t num_v_heads, int32_t head_dim, int32_t conv_kernel,
    uint64_t* out_new_conv, uint64_t* out_q, uint64_t* out_k, uint64_t* out_v,
    uint64_t* out_g, uint64_t* out_beta
);
int32_t  bmlx_qwen4_moe_router_topk(uint64_t router_logits, uint64_t* out_inds, uint64_t* out_scores);
uint64_t bmlx_qwen4_swiglu_fused(uint64_t gate_up_concat);
uint64_t bmlx_qwen4_moe_full(
    uint64_t x, uint64_t inds, uint64_t scores,
    uint64_t gw, uint64_t gs, uint64_t gb, int32_t g_gs, int32_t g_bits,
    uint64_t uw, uint64_t us, uint64_t ub, int32_t u_gs, int32_t u_bits,
    uint64_t dw, uint64_t ds, uint64_t db, int32_t d_gs, int32_t d_bits,
    uint64_t sh_y, uint64_t sh_gate_raw
);
uint64_t bmlx_qwen4_moe_full_gu(
    uint64_t x, uint64_t inds, uint64_t scores,
    uint64_t guw, uint64_t gus, uint64_t gub, int32_t gu_gs, int32_t gu_bits,
    uint64_t dw, uint64_t ds, uint64_t db, int32_t d_gs, int32_t d_bits,
    uint64_t sh_y, uint64_t sh_gate_raw
);
uint64_t bmlx_qwen4_qsa_gate_out(uint64_t attn_out, uint64_t fused_qkv, int32_t num_heads, int32_t head_dim, int32_t fused_stride);
int32_t  bmlx_qwen4_hc_inject_and_norm(uint64_t hyper_in, uint64_t branch, uint64_t down_inj_out, uint64_t next_scale, int32_t lowrank, int32_t hc_count, int32_t hidden_size, uint64_t* out_h, uint64_t* out_norm);
uint64_t bmlx_qwen4_hc_up_mix_q8(uint64_t down_inj_out, uint64_t w, uint64_t s, uint64_t b, uint64_t normed, int32_t hc_count, int32_t hidden_size);
int32_t  bmlx_qwen4_qsa_qkv_prep(uint64_t fused, uint64_t q_scale, uint64_t k_scale, int32_t past_len, uint64_t* out_q, uint64_t* out_k, uint64_t* out_v, uint64_t* out_ik);
int32_t  bmlx_qwen4_gdn_verify_update(uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta, uint64_t state, uint64_t* out_y, uint64_t* out_all_states);
uint64_t bmlx_dflash2_conv_prep(uint64_t hidden, uint64_t dyn, uint64_t base);
uint64_t bmlx_dflash2_conv_finish_add(uint64_t residual, uint64_t hidden, uint64_t dyn, uint64_t base);
uint64_t bmlx_dflash2_candidate_select(uint64_t h_out, uint64_t logits, int32_t anchor_id, uint64_t h_proj_t, uint64_t pred_cb, uint64_t succ_cb, int32_t top_k);
int32_t  bmlx_dflash2_qkv_prep(uint64_t qkv, uint64_t q_norm, uint64_t k_norm, int32_t offset, uint64_t* out_q, uint64_t* out_k, uint64_t* out_v);
uint64_t bmlx_dflash2_sliding_mask(int32_t L, int32_t total_len, int32_t window_size);
uint64_t bmlx_qwen4_qsa_mask(uint64_t index_q, uint64_t raw_index_k, uint64_t k_norm_scale, int32_t past_len, int32_t compress_ratio, int32_t block_topk, int32_t rotary_dims, float rope_base);
uint64_t bmlx_qwen4_switch_moe(uint64_t x, uint64_t inds, uint64_t scores, uint64_t gw, uint64_t gs, uint64_t gb, int32_t g_gs, int32_t g_bits, uint64_t uw, uint64_t us, uint64_t ub, int32_t u_gs, int32_t u_bits, uint64_t dw, uint64_t ds, uint64_t db, int32_t d_gs, int32_t d_bits);
uint64_t bmlx_sample_top_p(uint64_t logits_1d, float temperature, float top_p, float min_p, uint64_t seed);

// v3 Mega-Optimization Kernels (SG8/MMA QMM, 2-launch Fused MoE w/ 1-expert views, Cached Sparse QSA, 2-launch HC, DFlash2 Q8 & Ctx-KV)
uint64_t bmlx_qmm_v3(uint64_t x, uint64_t w, uint64_t scales, uint64_t biases, int32_t group_size, int32_t bits);
uint64_t bmlx_qwen4_moe_v3_fused(
    uint64_t x, uint64_t router_w_orig,
    uint64_t sw_gu_w_v1, uint64_t sw_gu_s_v1, uint64_t sw_gu_b_v1,
    uint64_t sw_dn_w_v1, uint64_t sw_dn_s_v1, uint64_t sw_dn_b_v1,
    uint64_t sh_gu_w, uint64_t sh_gu_s, uint64_t sh_gu_b,
    uint64_t sh_dn_w, uint64_t sh_dn_s, uint64_t sh_dn_b,
    uint64_t sh_gt_w, uint64_t sh_gt_s, uint64_t sh_gt_b
);
uint64_t bmlx_qwen4_qsa_pool_blocks(
    uint64_t raw_index_k, uint64_t k_norm_scale,
    int32_t prev_blocks, int32_t new_blocks, int32_t compress_ratio,
    int32_t rotary_dims, float rope_base
);
uint64_t bmlx_qwen4_qsa_sparse_sdpa(
    uint64_t q_rot, uint64_t k_act, uint64_t v_act,
    uint64_t fused_qkv, uint64_t idx_q_norm_scale, uint64_t pooled_k_act,
    int32_t past_len, int32_t key_len, int32_t compress_ratio, int32_t block_topk,
    int32_t rotary_dims, float rope_base, float attn_scale
);
int32_t bmlx_quantize_qlinear(
    uint64_t w_bf16, int32_t group_size, int32_t bits,
    uint64_t* out_w, uint64_t* out_s, uint64_t* out_b
);
int32_t bmlx_dflash2_ctx_kv_prep_all5(
    uint64_t all_ctx_kv,
    uint64_t kn0, uint64_t kn1, uint64_t kn2, uint64_t kn3, uint64_t kn4,
    int32_t off0, int32_t off1, int32_t off2, int32_t off3, int32_t off4,
    uint64_t* out_k0, uint64_t* out_v0,
    uint64_t* out_k1, uint64_t* out_v1,
    uint64_t* out_k2, uint64_t* out_v2,
    uint64_t* out_k3, uint64_t* out_v3,
    uint64_t* out_k4, uint64_t* out_v4
);
int32_t bmlx_qwen4_hc_fused_v3(
    uint64_t hyper_in, uint64_t branch_or_0, uint64_t prev_inj_or_0,
    uint64_t norm_scale, uint64_t down_inj_w, uint64_t down_inj_s, uint64_t down_inj_b,
    uint64_t up_w, uint64_t up_s, uint64_t up_b,
    int32_t has_combine,
    uint64_t* out_h_or_0, uint64_t* out_mixed, uint64_t* out_inj_or_0
);
void bmlx_v3_prewarm(void);

#ifdef __cplusplus
}
#endif

#endif
