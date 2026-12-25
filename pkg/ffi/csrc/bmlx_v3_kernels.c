#include "bmlx_shim.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "mlx/c/mlx.h"

extern mlx_stream bmlx_gpu_stream(void);

static inline mlx_array to_arr(uint64_t h) {
    mlx_array a;
    a.ctx = (void*)(uintptr_t)h;
    return a;
}

static inline uint64_t from_arr(mlx_array a) {
    return (uint64_t)(uintptr_t)a.ctx;
}

// ============================================================================
// Global Metal Kernels (compiled once lazily, parameterized without S-recomp)
// ============================================================================

static mlx_fast_metal_kernel g_sg8_q6_k = {NULL};
static mlx_fast_metal_kernel g_sg8_q4_k = {NULL};
static mlx_fast_metal_kernel g_mma_q8_k = {NULL};
static mlx_fast_metal_kernel g_router_gemv_k = {NULL};
static mlx_fast_metal_kernel g_router_topk_v3_k = {NULL};
static mlx_fast_metal_kernel g_moe_pair_sort_k = {NULL};
static mlx_fast_metal_kernel g_moe_gu_v3_k = {NULL};
static mlx_fast_metal_kernel g_moe_gu_v3_sorted_k = {NULL};
static mlx_fast_metal_kernel g_moe_dn_v3_k = {NULL};
static mlx_fast_metal_kernel g_hc_ndn_v3_k = {NULL};
static mlx_fast_metal_kernel g_hc_ndnw_v3_k = {NULL};
static mlx_fast_metal_kernel g_hc_u2_v3_k = {NULL};
static mlx_fast_metal_kernel g_qsa_idxq_prep_k = {NULL};
static mlx_fast_metal_kernel g_qsa_radix_tok_k = {NULL};
static mlx_fast_metal_kernel g_qsa_radix_mask_k = {NULL};
static mlx_fast_metal_kernel g_df2_ctx_kv5_k = {NULL};

static void ensure_v3_kernels(void) {
    if (g_sg8_q6_k.ctx != NULL) return;

    // ------------------------------------------------------------------------
    // 1. SG8 6-bit g64 simdgroup-matrix QMM for M in 4..8 (e.g. lm_head!)
    //    Uses exact BF16 (128 + q) = 0x4300 | q trick in hardware 8x8 MMA!
    // ------------------------------------------------------------------------
    {
        static const char* src =
            "uint tid = thread_position_in_threadgroup.x;\n"
            "uint sg = tid >> 5;\n"
            "uint lane = tid & 31;\n"
            "uint qid = lane >> 2;\n"
            "uint fm = (qid & 4) | ((lane >> 1) & 3);\n"
            "uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);\n"
            "int M = params[0];\n"
            "int K = params[1];\n"
            "int N = params[2];\n"
            "int GROUPS = K >> 6;\n"
            "int PER = GROUPS / NSG;\n"
            "constexpr int WB = 48;\n"
            "long ROW_BYTES = (long(K) * 6) >> 3;\n"
            "int g_begin = int(sg) * PER;\n"
            "int nbase = int(threadgroup_position_in_grid.y) * (8 * CT);\n"
            "bool r0 = int(fn) < M;\n"
            "bool r1 = int(fn) + 1 < M;\n"
            "uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;\n"
            "const device bfloat16_t* x0 = x + min(int(fn), M - 1) * K + kx;\n"
            "const device bfloat16_t* x1 = x + min(int(fn) + 1, M - 1) * K + kx;\n"
            "float2 out0[CT];\n"
            "for (int c = 0; c < CT; ++c) out0[c] = float2(0.0f);\n"
            "for (int g = g_begin; g < g_begin + PER; ++g) {\n"
            "  simdgroup_matrix<float, 8, 8> acc0[CT];\n"
            "  for (int c = 0; c < CT; ++c) acc0[c] = simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "  float2 xsum = float2(0.0f);\n"
            "  for (int qd = 0; qd < 2; ++qd) {\n"
            "    int kq = g * 64 + qd * 32;\n"
            "    bfloat16_t xa[4], xb[4];\n"
            "    vec<bfloat16_t, 4> va = *((const device vec<bfloat16_t, 4>*)(x0 + kq));\n"
            "    vec<bfloat16_t, 4> vb = *((const device vec<bfloat16_t, 4>*)(x1 + kq));\n"
            "    for (int j = 0; j < 4; ++j) {\n"
            "      xa[j] = va[j]; xb[j] = vb[j];\n"
            "      xsum += float2(float(xa[j]), float(xb[j]));\n"
            "    }\n"
            "    for (int c = 0; c < CT; ++c) {\n"
            "      int n = nbase + c * 8 + int(fm);\n"
            "      const device uchar* wg = (const device uchar*)w_q + long(n) * ROW_BYTES + long(g) * WB;\n"
            "      const device uint* wp = (const device uint*)(wg + qd * 24);\n"
            "      uint at = (fn >> 1) * 6;\n"
            "      ulong v = ulong(wp[at >> 2]) | (ulong(wp[(at >> 2) + 1]) << 32);\n"
            "      v >>= (at & 3u) * 8;\n"
            "      uint w0 = uint(v);\n"
            "      uint w1 = uint(v >> 24);\n"
            "      for (int j = 0; j < 4; ++j) {\n"
            "        simdgroup_matrix<bfloat16_t, 8, 8> a, b;\n"
            "        uint pair = (((w0 >> (6 * j)) & 0x3Fu) | (((w1 >> (6 * j)) & 0x3Fu) << 16)) | 0x43004300u;\n"
            "        a.thread_elements()[0] = as_type<bfloat16_t>(ushort(pair));\n"
            "        a.thread_elements()[1] = as_type<bfloat16_t>(ushort(pair >> 16));\n"
            "        b.thread_elements()[0] = xa[j];\n"
            "        b.thread_elements()[1] = xb[j];\n"
            "        simdgroup_multiply_accumulate(acc0[c], a, b, acc0[c]);\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "  xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));\n"
            "  xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));\n"
            "  xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));\n"
            "  for (int c = 0; c < CT; ++c) {\n"
            "    long n = nbase + c * 8 + int(fm);\n"
            "    float s = float(scales[n * GROUPS + g]);\n"
            "    float bi = float(biases[n * GROUPS + g]);\n"
            "    float2 a2 = float2(acc0[c].thread_elements()[0], acc0[c].thread_elements()[1]);\n"
            "    out0[c] += s * a2 + (bi - 128.0f * s) * xsum;\n"
            "  }\n"
            "}\n"
            "threadgroup float2 part[NSG * CT * 32];\n"
            "for (int c = 0; c < CT; ++c) part[(c * NSG + sg) * 32 + lane] = out0[c];\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (sg == 0) {\n"
            "  for (int c = 0; c < CT; ++c) {\n"
            "    int n = nbase + c * 8 + int(fm);\n"
            "    float2 t = float2(0.0f);\n"
            "    for (int i = 0; i < NSG; ++i) t += part[(c * NSG + i) * 32 + lane];\n"
            "    if (r0) y[long(fn) * N + n] = bfloat16_t(t.x);\n"
            "    if (r1) y[long(fn + 1) * N + n] = bfloat16_t(t.y);\n"
            "  }\n"
            "}\n";
        const char* ins[5] = {"x", "w_q", "scales", "biases", "params"};
        const char* outs[1] = {"y"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 5);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_sg8_q6_k = mlx_fast_metal_kernel_new("bmlx_sg8_q6_g64", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }

    // ------------------------------------------------------------------------
    // 1b. SG8 4-bit g64 simdgroup-matrix QMM for M in 4..8 (Q4 DFlash2 drafter!)
    //     Uses exact BF16 (128 + q) = 0x4300 | q in registers (ZERO TG dequant!)
    // ------------------------------------------------------------------------
    {
        static const char* src =
            "uint tid = thread_position_in_threadgroup.x;\n"
            "uint sg = tid >> 5;\n"
            "uint lane = tid & 31;\n"
            "uint qid = lane >> 2;\n"
            "uint fm = (qid & 4) | ((lane >> 1) & 3);\n"
            "uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);\n"
            "int M = params[0];\n"
            "int K = params[1];\n"
            "int N = params[2];\n"
            "int GROUPS = K >> 6;\n"
            "int PER = GROUPS / NSG;\n"
            "constexpr int WB = 32;\n"
            "long ROW_BYTES = long(K) >> 1;\n"
            "int g_begin = int(sg) * PER;\n"
            "int nbase = int(threadgroup_position_in_grid.y) * (8 * CT);\n"
            "bool r0 = int(fn) < M;\n"
            "bool r1 = int(fn) + 1 < M;\n"
            "uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;\n"
            "const device bfloat16_t* x0 = x + min(int(fn), M - 1) * K + kx;\n"
            "const device bfloat16_t* x1 = x + min(int(fn) + 1, M - 1) * K + kx;\n"
            "float2 out0[CT];\n"
            "for (int c = 0; c < CT; ++c) out0[c] = float2(0.0f);\n"
            "for (int g = g_begin; g < g_begin + PER; ++g) {\n"
            "  simdgroup_matrix<float, 8, 8> acc0[CT];\n"
            "  for (int c = 0; c < CT; ++c) acc0[c] = simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "  float2 xsum = float2(0.0f);\n"
            "  for (int qd = 0; qd < 2; ++qd) {\n"
            "    int kq = g * 64 + qd * 32;\n"
            "    bfloat16_t xa[4], xb[4];\n"
            "    vec<bfloat16_t, 4> va = *((const device vec<bfloat16_t, 4>*)(x0 + kq));\n"
            "    vec<bfloat16_t, 4> vb = *((const device vec<bfloat16_t, 4>*)(x1 + kq));\n"
            "    for (int j = 0; j < 4; ++j) {\n"
            "      xa[j] = va[j]; xb[j] = vb[j];\n"
            "      xsum += float2(float(xa[j]), float(xb[j]));\n"
            "    }\n"
            "    for (int c = 0; c < CT; ++c) {\n"
            "      int n = nbase + c * 8 + int(fm);\n"
            "      const device uchar* wg = (const device uchar*)w_q + long(n) * ROW_BYTES + long(g) * WB;\n"
            "      uint w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];\n"
            "      for (int j = 0; j < 4; ++j) {\n"
            "        simdgroup_matrix<bfloat16_t, 8, 8> a, b;\n"
            "        uint pair = ((w0 >> (4 * j)) & 0x000F000Fu) | 0x43004300u;\n"
            "        a.thread_elements()[0] = as_type<bfloat16_t>(ushort(pair));\n"
            "        a.thread_elements()[1] = as_type<bfloat16_t>(ushort(pair >> 16));\n"
            "        b.thread_elements()[0] = xa[j];\n"
            "        b.thread_elements()[1] = xb[j];\n"
            "        simdgroup_multiply_accumulate(acc0[c], a, b, acc0[c]);\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "  xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));\n"
            "  xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));\n"
            "  xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));\n"
            "  for (int c = 0; c < CT; ++c) {\n"
            "    long n = nbase + c * 8 + int(fm);\n"
            "    float s = float(scales[n * GROUPS + g]);\n"
            "    float bi = float(biases[n * GROUPS + g]);\n"
            "    float2 a2 = float2(acc0[c].thread_elements()[0], acc0[c].thread_elements()[1]);\n"
            "    out0[c] += s * a2 + (bi - 128.0f * s) * xsum;\n"
            "  }\n"
            "}\n"
            "threadgroup float2 part[NSG * CT * 32];\n"
            "for (int c = 0; c < CT; ++c) part[(c * NSG + sg) * 32 + lane] = out0[c];\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (sg == 0) {\n"
            "  for (int c = 0; c < CT; ++c) {\n"
            "    int n = nbase + c * 8 + int(fm);\n"
            "    float2 t = float2(0.0f);\n"
            "    for (int i = 0; i < NSG; ++i) t += part[(c * NSG + i) * 32 + lane];\n"
            "    if (r0) y[long(fn) * N + n] = bfloat16_t(t.x);\n"
            "    if (r1) y[long(fn + 1) * N + n] = bfloat16_t(t.y);\n"
            "  }\n"
            "}\n";
        const char* ins[5] = {"x", "w_q", "scales", "biases", "params"};
        const char* outs[1] = {"y"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 5);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_sg8_q4_k = mlx_fast_metal_kernel_new("bmlx_sg8_q4_g64", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }

    // ------------------------------------------------------------------------
    // 2. MMA-8row 8-bit g64 simdgroup-matrix QMM for M in 4..8 (GDN / QSA!)
    //    Reads each 8-bit weight ONCE for all M <= 8 rows!
    //    NSG=4 K-splits, BN=16 cols/TG, BK=32 per step -> 1 KB TG tile/sg.
    // ------------------------------------------------------------------------
    {
        static const char* src =
            "constexpr int NSG = 4;\n"
            "constexpr int BN = 16;\n"
            "constexpr int BK = 32;\n"
            "uint tid = thread_position_in_threadgroup.x;\n"
            "uint sg = tid >> 5;\n"
            "uint lane = tid & 31;\n"
            "int M = params[0];\n"
            "int K = params[1];\n"
            "int N = params[2];\n"
            "int n0 = int(threadgroup_position_in_grid.y) * BN;\n"
            "int GROUPS = K >> 6;\n"
            "int k_per_sg = (K / NSG);\n"
            "int k_start = int(sg) * k_per_sg;\n"
            "int k_end = k_start + k_per_sg;\n"
            "threadgroup bfloat16_t B_tile[NSG][BK * BN];\n"
            "threadgroup bfloat16_t A_tile[NSG][8 * BK];\n"
            "simdgroup_matrix<float, 8, 8> accL(0.0f), accR(0.0f);\n"
            "int dq_n = int(lane >> 1);\n"
            "int dq_k_half = int(lane & 1);\n"
            "int n_glob = n0 + dq_n;\n"
            "for (int k0 = k_start; k0 < k_end; k0 += BK) {\n"
            "  // Load A_tile[sg] [8, 32] (rows clamped to M-1)\n"
            "  for (int e = int(lane); e < 8 * 8; e += 32) {\n"
            "    int r = e >> 3;\n"
            "    int c4 = (e & 7) << 2;\n"
            "    int rr = min(r, M - 1);\n"
            "    vec<bfloat16_t, 4> xv = *((const device vec<bfloat16_t, 4>*)(x + long(rr) * K + k0 + c4));\n"
            "    *((threadgroup vec<bfloat16_t, 4>*)(A_tile[sg] + r * BK + c4)) = xv;\n"
            "  }\n"
            "  // Dequantize 16x32 8-bit weights into B_tile[sg][k_local * 16 + n_local]\n"
            "  int g = k0 >> 6;\n"
            "  float s = float(scales[long(n_glob) * GROUPS + g]);\n"
            "  float bi = float(biases[long(n_glob) * GROUPS + g]);\n"
            "  const device uint* wp = (const device uint*)((const device uchar*)w_q + long(n_glob) * K + k0 + dq_k_half * 16);\n"
            "  for (int p = 0; p < 4; ++p) {\n"
            "    uint wv = wp[p];\n"
            "    int kl = dq_k_half * 16 + p * 4;\n"
            "    B_tile[sg][(kl + 0) * BN + dq_n] = bfloat16_t(float(wv & 0xFFu) * s + bi);\n"
            "    B_tile[sg][(kl + 1) * BN + dq_n] = bfloat16_t(float((wv >> 8) & 0xFFu) * s + bi);\n"
            "    B_tile[sg][(kl + 2) * BN + dq_n] = bfloat16_t(float((wv >> 16) & 0xFFu) * s + bi);\n"
            "    B_tile[sg][(kl + 3) * BN + dq_n] = bfloat16_t(float((wv >> 24) & 0xFFu) * s + bi);\n"
            "  }\n"
            "  simdgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  for (int ks = 0; ks < 4; ++ks) {\n"
            "    simdgroup_matrix<bfloat16_t, 8, 8> aM, bL, bR;\n"
            "    simdgroup_load(aM, A_tile[sg] + ks * 8, BK);\n"
            "    simdgroup_load(bL, B_tile[sg] + ks * 8 * BN, BN);\n"
            "    simdgroup_load(bR, B_tile[sg] + ks * 8 * BN + 8, BN);\n"
            "    simdgroup_multiply_accumulate(accL, aM, bL, accL);\n"
            "    simdgroup_multiply_accumulate(accR, aM, bR, accR);\n"
            "  }\n"
            "  simdgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            "threadgroup float partials[NSG][8 * BN];\n"
            "simdgroup_store(accL, partials[sg], BN);\n"
            "simdgroup_store(accR, partials[sg] + 8, BN);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "for (int off = int(tid); off < 8 * BN; off += NSG * 32) {\n"
            "  int r = off >> 4;\n"
            "  if (r < M) {\n"
            "    int c = off & 15;\n"
            "    float sum = partials[0][off] + partials[1][off] + partials[2][off] + partials[3][off];\n"
            "    y[long(r) * N + n0 + c] = bfloat16_t(sum);\n"
            "  }\n"
            "}\n";
        const char* ins[5] = {"x", "w_q", "scales", "biases", "params"};
        const char* outs[1] = {"y"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 5);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_mma_q8_k = mlx_fast_metal_kernel_new("bmlx_mma_q8_g64", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }

    // ------------------------------------------------------------------------
    // 3. Spread BF16 Router GEMV [S, 2048] x [256, 2048]^T -> [S, 256]
    //    1 simdgroup per (expert, row), rows adjacent for L2 reuse!
    // ------------------------------------------------------------------------
    {
        static const char* src =
            "uint lid = thread_index_in_simdgroup;\n"
            "uint tg_y = threadgroup_position_in_grid.y;\n"
            "int S = s_arr[0];\n"
            "int row = int(tg_y) % S;\n"
            "int exp = int(tg_y) / S;\n"
            "const device bfloat16_t* xp = x + long(row) * 2048;\n"
            "const device bfloat16_t* wp = w + long(exp) * 2048;\n"
            "float acc = 0.0f;\n"
            "for (int k = int(lid) * 4; k < 2048; k += 128) {\n"
            "  vec<bfloat16_t, 4> xv = *((const device vec<bfloat16_t, 4>*)(xp + k));\n"
            "  vec<bfloat16_t, 4> wv = *((const device vec<bfloat16_t, 4>*)(wp + k));\n"
            "  acc += float(xv[0]) * float(wv[0]) + float(xv[1]) * float(wv[1])\n"
            "       + float(xv[2]) * float(wv[2]) + float(xv[3]) * float(wv[3]);\n"
            "}\n"
            "acc = simd_sum(acc);\n"
            "if (lid == 0) out[long(row) * 256 + exp] = bfloat16_t(acc);\n";
        const char* ins[3] = {"x", "w", "s_arr"};
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 3);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_router_gemv_k = mlx_fast_metal_kernel_new("bmlx_moe_router_gemv", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }

    // ------------------------------------------------------------------------
    // 4. Router Softmax + Top-8 (256 experts, 1 simdgroup/row, tie -> highest idx)
    // ------------------------------------------------------------------------
    {
        static const char* src =
            "uint row = threadgroup_position_in_grid.x;\n"
            "uint lid = thread_index_in_simdgroup;\n"
            "auto lp = logits + long(row) * 256;\n"
            "float vals[8];\n"
            "float mx = -3.402823466e38f;\n"
            "for (int e = 0; e < 8; ++e) {\n"
            "  float v = float(lp[lid * 8 + e]);\n"
            "  vals[e] = v;\n"
            "  mx = max(mx, v);\n"
            "}\n"
            "mx = simd_max(mx);\n"
            "float sm = 0.0f;\n"
            "for (int e = 0; e < 8; ++e) {\n"
            "  vals[e] = metal::exp(vals[e] - mx);\n"
            "  sm += vals[e];\n"
            "}\n"
            "float inv = 1.0f / simd_sum(sm);\n"
            "for (int e = 0; e < 8; ++e) vals[e] = float(bfloat16_t(vals[e] * inv));\n"
            "int top_i[8]; float top_v[8];\n"
            "float wsum = 0.0f;\n"
            "for (int k = 0; k < 8; ++k) {\n"
            "  float bm = -1.0f; int bi = -1; int be = -1;\n"
            "  for (int e = 0; e < 8; ++e) {\n"
            "    if (vals[e] >= bm) { bm = vals[e]; bi = int(lid * 8 + e); be = e; }\n"
            "  }\n"
            "  float gmax = simd_max(bm);\n"
            "  int cand = (bm == gmax && be >= 0) ? bi : -1;\n"
            "  int win = simd_max(cand);\n"
            "  if (be >= 0 && bi == win) vals[be] = -2.0f;\n"
            "  top_i[k] = win;\n"
            "  top_v[k] = gmax;\n"
            "  wsum += gmax;\n"
            "}\n"
            "if (lid < 8) {\n"
            "  out_inds[long(row) * 8 + lid] = top_i[lid];\n"
            "  out_scores[long(row) * 8 + lid] = bfloat16_t(top_v[lid] / wsum);\n"
            "}\n";
        const char* ins[1] = {"logits"};
        const char* outs[2] = {"out_inds", "out_scores"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 1);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 2);
        g_router_topk_v3_k = mlx_fast_metal_kernel_new("bmlx_moe_router_topk_v3", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }

    // ------------------------------------------------------------------------
    // 5. Fused MoE Gate+Up+SwiGLU + Shared Expert Gate+Up+SwiGLU + Shared Gate
    //    Binds 1-expert view (1.05 MB -> ZERO 50 MB forced CB commits!)
    //    K=2048, NI=512, NS=512, TOPK=8, routed=4-bit g64, shared/gate=8-bit g64
    //    Grid: (64, 1153 * S, 1), TG: (64, 1, 1) -> NSG=2, RPS=2 (ROWS=4)
    //    Output y: [S, 4609] BF16
    // ------------------------------------------------------------------------
    {
        static const char* hdr =
            "using namespace metal;\n"
            "inline float bmlx_qdot4_16(const device uint* wp, thread const float* xv, float s, float bi, float xsum) {\n"
            "  uint w0 = wp[0]; uint w1 = wp[1];\n"
            "  float acc = 0.0f;\n"
            "  acc += xv[0] * float(w0 & 0xFu);\n"
            "  acc += xv[1] * float(w0 & 0xF0u);\n"
            "  acc += xv[2] * float(w0 & 0xF00u);\n"
            "  acc += xv[3] * float(w0 & 0xF000u);\n"
            "  w0 >>= 16;\n"
            "  acc += xv[4] * float(w0 & 0xFu);\n"
            "  acc += xv[5] * float(w0 & 0xF0u);\n"
            "  acc += xv[6] * float(w0 & 0xF00u);\n"
            "  acc += xv[7] * float(w0 & 0xF000u);\n"
            "  acc += xv[8] * float(w1 & 0xFu);\n"
            "  acc += xv[9] * float(w1 & 0xF0u);\n"
            "  acc += xv[10] * float(w1 & 0xF00u);\n"
            "  acc += xv[11] * float(w1 & 0xF000u);\n"
            "  w1 >>= 16;\n"
            "  acc += xv[12] * float(w1 & 0xFu);\n"
            "  acc += xv[13] * float(w1 & 0xF0u);\n"
            "  acc += xv[14] * float(w1 & 0xF00u);\n"
            "  acc += xv[15] * float(w1 & 0xF000u);\n"
            "  return s * acc + bi * xsum;\n"
            "}\n"
            "inline float bmlx_load4_16(const device bfloat16_t* xp, thread float* xv) {\n"
            "  float sum = 0.0f;\n"
            "  for (int i = 0; i < 16; i += 4) {\n"
            "    vec<bfloat16_t, 4> v = *((const device vec<bfloat16_t, 4>*)(xp + i));\n"
            "    float a = float(v[0]), b = float(v[1]), c = float(v[2]), d = float(v[3]);\n"
            "    sum += a + b + c + d;\n"
            "    xv[i + 0] = a;\n"
            "    xv[i + 1] = b * (1.0f / 16.0f);\n"
            "    xv[i + 2] = c * (1.0f / 256.0f);\n"
            "    xv[i + 3] = d * (1.0f / 4096.0f);\n"
            "  }\n"
            "  return sum;\n"
            "}\n"
            "inline float bmlx_qdot8_8(const device uchar* wp, thread const float* xv, float s, float bi, float xsum) {\n"
            "  const device uint* p = (const device uint*)wp;\n"
            "  uint w0 = p[0]; uint w1 = p[1];\n"
            "  float acc = xv[0] * float(w0 & 0xFFu) + xv[1] * float((w0 >> 8) & 0xFFu)\n"
            "            + xv[2] * float((w0 >> 16) & 0xFFu) + xv[3] * float((w0 >> 24) & 0xFFu)\n"
            "            + xv[4] * float(w1 & 0xFFu) + xv[5] * float((w1 >> 8) & 0xFFu)\n"
            "            + xv[6] * float((w1 >> 16) & 0xFFu) + xv[7] * float((w1 >> 24) & 0xFFu);\n"
            "  return s * acc + bi * xsum;\n"
            "}\n"
            "inline float bmlx_load8_8(const device bfloat16_t* xp, thread float* xv) {\n"
            "  vec<bfloat16_t, 4> v0 = *((const device vec<bfloat16_t, 4>*)(xp));\n"
            "  vec<bfloat16_t, 4> v1 = *((const device vec<bfloat16_t, 4>*)(xp + 4));\n"
            "  xv[0] = float(v0[0]); xv[1] = float(v0[1]); xv[2] = float(v0[2]); xv[3] = float(v0[3]);\n"
            "  xv[4] = float(v1[0]); xv[5] = float(v1[1]); xv[6] = float(v1[2]); xv[7] = float(v1[3]);\n"
            "  return xv[0]+xv[1]+xv[2]+xv[3]+xv[4]+xv[5]+xv[6]+xv[7];\n"
            "}\n";
        static const char* src =
            "uint sg = simdgroup_index_in_threadgroup;\n"
            "uint lid = thread_index_in_simdgroup;\n"
            "int S = s_arr[0];\n"
            "int tg_y = int(threadgroup_position_in_grid.y);\n"
            "int row = tg_y % S;\n"
            "int b = tg_y / S;\n"
            "const device bfloat16_t* xr = x + long(row) * 2048;\n"
            "device bfloat16_t* yr = y + long(row) * 4609;\n"
            "if (b == 0) {\n"
            "  if (sg == 0) {\n"
            "    float acc = 0.0f;\n"
            "    float xv[8];\n"
            "    const device uchar* wp = (const device uchar*)sh_gt_w + lid * 8;\n"
            "    const device bfloat16_t* sp = sh_gt_s + (lid >> 3);\n"
            "    const device bfloat16_t* bp = sh_gt_b + (lid >> 3);\n"
            "    const device bfloat16_t* xp = xr + lid * 8;\n"
            "    for (int k = 0; k < 2048; k += 256) {\n"
            "      float xsum = bmlx_load8_8(xp, xv);\n"
            "      acc += bmlx_qdot8_8(wp, xv, float(sp[0]), float(bp[0]), xsum);\n"
            "      wp += 256; sp += 4; bp += 4; xp += 256;\n"
            "    }\n"
            "    acc = simd_sum(acc);\n"
            "    if (lid == 0) yr[4608] = bfloat16_t(acc);\n"
            "  }\n"
            "  return;\n"
            "}\n"
            "if (b <= 128) {\n"
            "  int out_row = (b - 1) * 4 + int(sg) * 2;\n"
            "  float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
            "  float xv[8];\n"
            "  const device uchar* wg = (const device uchar*)sh_gu_w + long(out_row) * 2048 + lid * 8;\n"
            "  const device uchar* wu = (const device uchar*)sh_gu_w + long(out_row + 512) * 2048 + lid * 8;\n"
            "  const device bfloat16_t* sg_p = sh_gu_s + long(out_row) * 16 + (lid >> 4);\n"
            "  const device bfloat16_t* su_p = sh_gu_s + long(out_row + 512) * 16 + (lid >> 4);\n"
            "  const device bfloat16_t* bg_p = sh_gu_b + long(out_row) * 16 + (lid >> 4);\n"
            "  const device bfloat16_t* bu_p = sh_gu_b + long(out_row + 512) * 16 + (lid >> 4);\n"
            "  const device bfloat16_t* xp = xr + lid * 8;\n"
            "  for (int k = 0; k < 2048; k += 256) {\n"
            "    float xsum = bmlx_load8_8(xp, xv);\n"
            "    res[0] += bmlx_qdot8_8(wg,        xv, float(sg_p[0]),  float(bg_p[0]),  xsum);\n"
            "    res[1] += bmlx_qdot8_8(wg + 2048, xv, float(sg_p[16]), float(bg_p[16]), xsum);\n"
            "    res[2] += bmlx_qdot8_8(wu,        xv, float(su_p[0]),  float(bu_p[0]),  xsum);\n"
            "    res[3] += bmlx_qdot8_8(wu + 2048, xv, float(su_p[16]), float(bu_p[16]), xsum);\n"
            "    wg += 256; wu += 256; sg_p += 2; su_p += 2; bg_p += 2; bu_p += 2; xp += 256;\n"
            "  }\n"
            "  for (int i = 0; i < 4; ++i) res[i] = simd_sum(res[i]);\n"
            "  if (lid == 0) {\n"
            "    for (int r = 0; r < 2; ++r) {\n"
            "      bfloat16_t gv = bfloat16_t(res[r]);\n"
            "      bfloat16_t uv = bfloat16_t(res[r + 2]);\n"
            "      float gf = float(gv);\n"
            "      bfloat16_t sv = bfloat16_t(gf / (1.0f + metal::exp(-gf)));\n"
            "      yr[4096 + out_row + r] = bfloat16_t(float(sv) * float(uv));\n"
            "    }\n"
            "  }\n"
            "  return;\n"
            "}\n"
            "int rb = b - 129;\n"
            "int slot = rb >> 7;\n"
            "int out_row = (rb & 127) * 4 + int(sg) * 2;\n"
            "long exp = long(inds[long(row) * 8 + slot]);\n"
            "long rg = exp * 1024 + out_row;\n"
            "long ru = exp * 1024 + 512 + out_row;\n"
            "const device uint* wg = sw_gu_w + rg * 256 + lid * 2;\n"
            "const device uint* wu = sw_gu_w + ru * 256 + lid * 2;\n"
            "const device bfloat16_t* sg_p = sw_gu_s + rg * 32 + (lid >> 2);\n"
            "const device bfloat16_t* su_p = sw_gu_s + ru * 32 + (lid >> 2);\n"
            "const device bfloat16_t* bg_p = sw_gu_b + rg * 32 + (lid >> 2);\n"
            "const device bfloat16_t* bu_p = sw_gu_b + ru * 32 + (lid >> 2);\n"
            "const device bfloat16_t* xp = xr + lid * 16;\n"
            "float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
            "float xv[16];\n"
            "for (int k = 0; k < 2048; k += 512) {\n"
            "  float xsum = bmlx_load4_16(xp, xv);\n"
            "  res[0] += bmlx_qdot4_16(wg,       xv, float(sg_p[0]),  float(bg_p[0]),  xsum);\n"
            "  res[1] += bmlx_qdot4_16(wg + 256, xv, float(sg_p[32]), float(bg_p[32]), xsum);\n"
            "  res[2] += bmlx_qdot4_16(wu,       xv, float(su_p[0]),  float(bu_p[0]),  xsum);\n"
            "  res[3] += bmlx_qdot4_16(wu + 256, xv, float(su_p[32]), float(bu_p[32]), xsum);\n"
            "  wg += 64; wu += 64; sg_p += 8; su_p += 8; bg_p += 8; bu_p += 8; xp += 512;\n"
            "}\n"
            "for (int i = 0; i < 4; ++i) res[i] = simd_sum(res[i]);\n"
            "if (lid == 0) {\n"
            "  for (int r = 0; r < 2; ++r) {\n"
            "    bfloat16_t gv = bfloat16_t(res[r]);\n"
            "    bfloat16_t uv = bfloat16_t(res[r + 2]);\n"
            "    float gf = float(gv);\n"
            "    bfloat16_t sv = bfloat16_t(gf / (1.0f + metal::exp(-gf)));\n"
            "    yr[slot * 512 + out_row + r] = bfloat16_t(float(sv) * float(uv));\n"
            "  }\n"
            "}\n";
        const char* ins[12] = {
            "x", "inds", "sw_gu_w", "sw_gu_s", "sw_gu_b",
            "sh_gu_w", "sh_gu_s", "sh_gu_b",
            "sh_gt_w", "sh_gt_s", "sh_gt_b", "s_arr"
        };
        const char* outs[1] = {"y"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 12);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_moe_gu_v3_k = mlx_fast_metal_kernel_new("bmlx_moe_gu_v3", vi, vo, src, hdr, true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);

        // 5b. 64-thread bitonic sort of (expert << 8) | orig_idx for S in 2..8 L2 expert grouping!
        static const char* sort_src =
            "uint tid = thread_position_in_threadgroup.x;\n"
            "int N = n_arr[0];\n"
            "threadgroup uint keys[64];\n"
            "if (int(tid) < N) keys[tid] = (uint(inds[tid]) << 8) | tid;\n"
            "else keys[tid] = 0xFFFFFFFFu;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "for (uint k = 2; k <= 64; k <<= 1) {\n"
            "  for (uint j = k >> 1; j > 0; j >>= 1) {\n"
            "    uint ixj = tid ^ j;\n"
            "    if (ixj > tid) {\n"
            "      uint a = keys[tid], b = keys[ixj];\n"
            "      bool asc = ((tid & k) == 0);\n"
            "      if ((asc && a > b) || (!asc && a < b)) { keys[tid] = b; keys[ixj] = a; }\n"
            "    }\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  }\n"
            "}\n"
            "if (int(tid) < N) sorted_pairs[tid] = keys[tid];\n";
        const char* sins[2] = {"inds", "n_arr"};
        const char* souts[1] = {"sorted_pairs"};
        mlx_vector_string svi = mlx_vector_string_new_data(sins, 2);
        mlx_vector_string svo = mlx_vector_string_new_data(souts, 1);
        g_moe_pair_sort_k = mlx_fast_metal_kernel_new("bmlx_moe_pair_sort64", svi, svo, sort_src, "", true, false);
        mlx_vector_string_free(svi);
        mlx_vector_string_free(svo);

        // 5c. Expert-grouped MoE Gate+Up+SwiGLU for S in 2..8:
        //     All rows sharing expert E run back-to-back on the SAME output tile -> 1 DRAM read per expert!
        static const char* src_sorted =
            "uint sg = simdgroup_index_in_threadgroup;\n"
            "uint lid = thread_index_in_simdgroup;\n"
            "int S = s_arr[0];\n"
            "int tg_y = int(threadgroup_position_in_grid.y);\n"
            "if (tg_y < 129 * S) {\n"
            "  int row = tg_y % S;\n"
            "  int b = tg_y / S;\n"
            "  const device bfloat16_t* xr = x + long(row) * 2048;\n"
            "  device bfloat16_t* yr = y + long(row) * 4609;\n"
            "  if (b == 0) {\n"
            "    if (sg == 0) {\n"
            "      float acc = 0.0f; float xv[8];\n"
            "      const device uchar* wp = (const device uchar*)sh_gt_w + lid * 8;\n"
            "      const device bfloat16_t* sp = sh_gt_s + (lid >> 3);\n"
            "      const device bfloat16_t* bp = sh_gt_b + (lid >> 3);\n"
            "      const device bfloat16_t* xp = xr + lid * 8;\n"
            "      for (int k = 0; k < 2048; k += 256) {\n"
            "        float xsum = bmlx_load8_8(xp, xv);\n"
            "        acc += bmlx_qdot8_8(wp, xv, float(sp[0]), float(bp[0]), xsum);\n"
            "        wp += 256; sp += 4; bp += 4; xp += 256;\n"
            "      }\n"
            "      acc = simd_sum(acc);\n"
            "      if (lid == 0) yr[4608] = bfloat16_t(acc);\n"
            "    }\n"
            "    return;\n"
            "  }\n"
            "  int out_row = (b - 1) * 4 + int(sg) * 2;\n"
            "  float res[4] = {0.0f, 0.0f, 0.0f, 0.0f}; float xv[8];\n"
            "  const device uchar* wg = (const device uchar*)sh_gu_w + long(out_row) * 2048 + lid * 8;\n"
            "  const device uchar* wu = (const device uchar*)sh_gu_w + long(out_row + 512) * 2048 + lid * 8;\n"
            "  const device bfloat16_t* sg_p = sh_gu_s + long(out_row) * 16 + (lid >> 4);\n"
            "  const device bfloat16_t* su_p = sh_gu_s + long(out_row + 512) * 16 + (lid >> 4);\n"
            "  const device bfloat16_t* bg_p = sh_gu_b + long(out_row) * 16 + (lid >> 4);\n"
            "  const device bfloat16_t* bu_p = sh_gu_b + long(out_row + 512) * 16 + (lid >> 4);\n"
            "  const device bfloat16_t* xp = xr + lid * 8;\n"
            "  for (int k = 0; k < 2048; k += 256) {\n"
            "    float xsum = bmlx_load8_8(xp, xv);\n"
            "    res[0] += bmlx_qdot8_8(wg,        xv, float(sg_p[0]),  float(bg_p[0]),  xsum);\n"
            "    res[1] += bmlx_qdot8_8(wg + 2048, xv, float(sg_p[16]), float(bg_p[16]), xsum);\n"
            "    res[2] += bmlx_qdot8_8(wu,        xv, float(su_p[0]),  float(bu_p[0]),  xsum);\n"
            "    res[3] += bmlx_qdot8_8(wu + 2048, xv, float(su_p[16]), float(bu_p[16]), xsum);\n"
            "    wg += 256; wu += 256; sg_p += 2; su_p += 2; bg_p += 2; bu_p += 2; xp += 256;\n"
            "  }\n"
            "  for (int i = 0; i < 4; ++i) res[i] = simd_sum(res[i]);\n"
            "  if (lid == 0) {\n"
            "    for (int r = 0; r < 2; ++r) {\n"
            "      bfloat16_t gv = bfloat16_t(res[r]);\n"
            "      bfloat16_t uv = bfloat16_t(res[r + 2]);\n"
            "      float gf = float(gv);\n"
            "      bfloat16_t sv = bfloat16_t(gf / (1.0f + metal::exp(-gf)));\n"
            "      yr[4096 + out_row + r] = bfloat16_t(float(sv) * float(uv));\n"
            "    }\n"
            "  }\n"
            "  return;\n"
            "}\n"
            "int rb = tg_y - 129 * S;\n"
            "int n_pairs = 8 * S;\n"
            "int p_idx = rb % n_pairs;\n"
            "int blk = rb / n_pairs;\n"
            "uint pk = sorted_pairs[p_idx];\n"
            "long exp = long(pk >> 8);\n"
            "int orig = int(pk & 0xFFu);\n"
            "int row = orig >> 3;\n"
            "int slot = orig & 7;\n"
            "int out_row = blk * 4 + int(sg) * 2;\n"
            "const device bfloat16_t* xr = x + long(row) * 2048;\n"
            "device bfloat16_t* yr = y + long(row) * 4609;\n"
            "long rg = exp * 1024 + out_row;\n"
            "long ru = exp * 1024 + 512 + out_row;\n"
            "const device uint* wg = sw_gu_w + rg * 256 + lid * 2;\n"
            "const device uint* wu = sw_gu_w + ru * 256 + lid * 2;\n"
            "const device bfloat16_t* sg_p = sw_gu_s + rg * 32 + (lid >> 2);\n"
            "const device bfloat16_t* su_p = sw_gu_s + ru * 32 + (lid >> 2);\n"
            "const device bfloat16_t* bg_p = sw_gu_b + rg * 32 + (lid >> 2);\n"
            "const device bfloat16_t* bu_p = sw_gu_b + ru * 32 + (lid >> 2);\n"
            "const device bfloat16_t* xp = xr + lid * 16;\n"
            "float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
            "float xv[16];\n"
            "for (int k = 0; k < 2048; k += 512) {\n"
            "  float xsum = bmlx_load4_16(xp, xv);\n"
            "  res[0] += bmlx_qdot4_16(wg,       xv, float(sg_p[0]),  float(bg_p[0]),  xsum);\n"
            "  res[1] += bmlx_qdot4_16(wg + 256, xv, float(sg_p[32]), float(bg_p[32]), xsum);\n"
            "  res[2] += bmlx_qdot4_16(wu,       xv, float(su_p[0]),  float(bu_p[0]),  xsum);\n"
            "  res[3] += bmlx_qdot4_16(wu + 256, xv, float(su_p[32]), float(bu_p[32]), xsum);\n"
            "  wg += 64; wu += 64; sg_p += 8; su_p += 8; bg_p += 8; bu_p += 8; xp += 512;\n"
            "}\n"
            "for (int i = 0; i < 4; ++i) res[i] = simd_sum(res[i]);\n"
            "if (lid == 0) {\n"
            "  for (int r = 0; r < 2; ++r) {\n"
            "    bfloat16_t gv = bfloat16_t(res[r]);\n"
            "    bfloat16_t uv = bfloat16_t(res[r + 2]);\n"
            "    float gf = float(gv);\n"
            "    bfloat16_t sv = bfloat16_t(gf / (1.0f + metal::exp(-gf)));\n"
            "    yr[slot * 512 + out_row + r] = bfloat16_t(float(sv) * float(uv));\n"
            "  }\n"
            "}\n";
        const char* ins_s[12] = {
            "x", "sorted_pairs", "sw_gu_w", "sw_gu_s", "sw_gu_b",
            "sh_gu_w", "sh_gu_s", "sh_gu_b",
            "sh_gt_w", "sh_gt_s", "sh_gt_b", "s_arr"
        };
        mlx_vector_string vi_s = mlx_vector_string_new_data(ins_s, 12);
        mlx_vector_string vo_s = mlx_vector_string_new_data(outs, 1);
        g_moe_gu_v3_sorted_k = mlx_fast_metal_kernel_new("bmlx_moe_gu_v3_sorted", vi_s, vo_s, src_sorted, hdr, true, false);
        mlx_vector_string_free(vi_s);
        mlx_vector_string_free(vo_s);
    }

    // ------------------------------------------------------------------------
    // 6. Fused MoE Down + Shared Down + Weighted Combine + Shared Residual!
    //    Binds 1-expert view (0.52 MB -> ZERO 50 MB forced CB commits!)
    //    9 simdgroups/TG (8 routed + 1 shared), RPS template (2 for S=1, 4 for S>1)
    //    K=512 (routed 4-bit g64 = SINGLE STEP!), N=2048 -> out [1, S, 2048]
    // ------------------------------------------------------------------------
    {
        static const char* hdr =
            "using namespace metal;\n"
            "inline float bmlx_dn_qdot4_16(const device uint* wp, thread const float* xv, float s, float bi, float xsum) {\n"
            "  uint w0 = wp[0]; uint w1 = wp[1];\n"
            "  float acc = 0.0f;\n"
            "  acc += xv[0] * float(w0 & 0xFu);\n"
            "  acc += xv[1] * float(w0 & 0xF0u);\n"
            "  acc += xv[2] * float(w0 & 0xF00u);\n"
            "  acc += xv[3] * float(w0 & 0xF000u);\n"
            "  w0 >>= 16;\n"
            "  acc += xv[4] * float(w0 & 0xFu);\n"
            "  acc += xv[5] * float(w0 & 0xF0u);\n"
            "  acc += xv[6] * float(w0 & 0xF00u);\n"
            "  acc += xv[7] * float(w0 & 0xF000u);\n"
            "  acc += xv[8] * float(w1 & 0xFu);\n"
            "  acc += xv[9] * float(w1 & 0xF0u);\n"
            "  acc += xv[10] * float(w1 & 0xF00u);\n"
            "  acc += xv[11] * float(w1 & 0xF000u);\n"
            "  w1 >>= 16;\n"
            "  acc += xv[12] * float(w1 & 0xFu);\n"
            "  acc += xv[13] * float(w1 & 0xF0u);\n"
            "  acc += xv[14] * float(w1 & 0xF00u);\n"
            "  acc += xv[15] * float(w1 & 0xF000u);\n"
            "  return s * acc + bi * xsum;\n"
            "}\n"
            "inline float bmlx_dn_load4_16(const device bfloat16_t* xp, thread float* xv) {\n"
            "  float sum = 0.0f;\n"
            "  for (int i = 0; i < 16; i += 4) {\n"
            "    vec<bfloat16_t, 4> v = *((const device vec<bfloat16_t, 4>*)(xp + i));\n"
            "    float a = float(v[0]), b = float(v[1]), c = float(v[2]), d = float(v[3]);\n"
            "    sum += a + b + c + d;\n"
            "    xv[i + 0] = a; xv[i + 1] = b * (1.0f / 16.0f);\n"
            "    xv[i + 2] = c * (1.0f / 256.0f); xv[i + 3] = d * (1.0f / 4096.0f);\n"
            "  }\n"
            "  return sum;\n"
            "}\n"
            "inline float bmlx_dn_qdot8_8(const device uchar* wp, thread const float* xv, float s, float bi, float xsum) {\n"
            "  const device uint* p = (const device uint*)wp;\n"
            "  uint w0 = p[0]; uint w1 = p[1];\n"
            "  float acc = xv[0] * float(w0 & 0xFFu) + xv[1] * float((w0 >> 8) & 0xFFu)\n"
            "            + xv[2] * float((w0 >> 16) & 0xFFu) + xv[3] * float((w0 >> 24) & 0xFFu)\n"
            "            + xv[4] * float(w1 & 0xFFu) + xv[5] * float((w1 >> 8) & 0xFFu)\n"
            "            + xv[6] * float((w1 >> 16) & 0xFFu) + xv[7] * float((w1 >> 24) & 0xFFu);\n"
            "  return s * acc + bi * xsum;\n"
            "}\n"
            "inline float bmlx_dn_load8_8(const device bfloat16_t* xp, thread float* xv) {\n"
            "  vec<bfloat16_t, 4> v0 = *((const device vec<bfloat16_t, 4>*)(xp));\n"
            "  vec<bfloat16_t, 4> v1 = *((const device vec<bfloat16_t, 4>*)(xp + 4));\n"
            "  xv[0] = float(v0[0]); xv[1] = float(v0[1]); xv[2] = float(v0[2]); xv[3] = float(v0[3]);\n"
            "  xv[4] = float(v1[0]); xv[5] = float(v1[1]); xv[6] = float(v1[2]); xv[7] = float(v1[3]);\n"
            "  return xv[0]+xv[1]+xv[2]+xv[3]+xv[4]+xv[5]+xv[6]+xv[7];\n"
            "}\n";
        static const char* src =
            "uint sg = simdgroup_index_in_threadgroup;\n"
            "uint lid = thread_index_in_simdgroup;\n"
            "int S = s_arr[0];\n"
            "int tg_y = int(threadgroup_position_in_grid.y);\n"
            "int row = tg_y % S;\n"
            "int out_row = (tg_y / S) * RPS;\n"
            "const device bfloat16_t* yr = y_mid + long(row) * 4609;\n"
            "threadgroup float part[9 * RPS];\n"
            "float res[RPS];\n"
            "for (int r = 0; r < RPS; ++r) res[r] = 0.0f;\n"
            "if (sg < 8) {\n"
            "  long exp = long(inds[long(row) * 8 + sg]);\n"
            "  long rbase = exp * 2048 + out_row;\n"
            "  float xv[16];\n"
            "  float xsum = bmlx_dn_load4_16(yr + long(sg) * 512 + lid * 16, xv);\n"
            "  const device uint* wp = sw_dn_w + rbase * 64 + lid * 2;\n"
            "  const device bfloat16_t* sp = sw_dn_s + rbase * 8 + (lid >> 2);\n"
            "  const device bfloat16_t* bp = sw_dn_b + rbase * 8 + (lid >> 2);\n"
            "  for (int r = 0; r < RPS; ++r) {\n"
            "    res[r] = simd_sum(bmlx_dn_qdot4_16(wp + r * 64, xv, float(sp[r * 8]), float(bp[r * 8]), xsum));\n"
            "  }\n"
            "} else {\n"
            "  float xv[8];\n"
            "  const device uchar* wp = (const device uchar*)sh_dn_w + long(out_row) * 512 + lid * 8;\n"
            "  const device bfloat16_t* sp = sh_dn_s + long(out_row) * 4 + (lid >> 4);\n"
            "  const device bfloat16_t* bp = sh_dn_b + long(out_row) * 4 + (lid >> 4);\n"
            "  const device bfloat16_t* xp = yr + 4096 + lid * 8;\n"
            "  for (int k = 0; k < 512; k += 256) {\n"
            "    float xsum = bmlx_dn_load8_8(xp, xv);\n"
            "    for (int r = 0; r < RPS; ++r) {\n"
            "      res[r] += bmlx_dn_qdot8_8(wp + r * 512, xv, float(sp[r * 4]), float(bp[r * 4]), xsum);\n"
            "    }\n"
            "    wp += 256; sp += 2; bp += 2; xp += 256;\n"
            "  }\n"
            "  for (int r = 0; r < RPS; ++r) res[r] = simd_sum(res[r]);\n"
            "}\n"
            "if (lid == 0) {\n"
            "  for (int r = 0; r < RPS; ++r) part[sg * RPS + r] = float(bfloat16_t(res[r]));\n"
            "}\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (sg == 0 && int(lid) < RPS) {\n"
            "  const device bfloat16_t* scp = scores + long(row) * 8;\n"
            "  float acc = 0.0f;\n"
            "  for (int k = 0; k < 8; ++k) acc += part[k * RPS + lid] * float(scp[k]);\n"
            "  float sg_v = float(yr[4608]);\n"
            "  float sh_s = 1.0f / (1.0f + metal::exp(-sg_v));\n"
            "  acc += sh_s * part[8 * RPS + lid];\n"
            "  out[long(row) * 2048 + out_row + lid] = bfloat16_t(acc);\n"
            "}\n";
        const char* ins[10] = {
            "y_mid", "inds", "scores",
            "sw_dn_w", "sw_dn_s", "sw_dn_b",
            "sh_dn_w", "sh_dn_s", "sh_dn_b", "s_arr"
        };
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 10);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_moe_dn_v3_k = mlx_fast_metal_kernel_new("bmlx_moe_dn_v3", vi, vo, src, hdr, true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }

    // ------------------------------------------------------------------------
    // 7. 2-Launch Fused HyperConnection for S in 1..8 (8-bit g64, HC=4, D=2048, R=256)
    //    Launch 1a (no pending write): norm + down_inj K-slice (8-bit g64) -> xn [S, 8192], parts [S, 4, 260]
    //    Launch 1b (with pending write): inject + norm + down_inj K-slice -> out_h, xn, parts
    //    Grid: (256, 36, S), TG: (256, 1, 1) -> gy = g * 4 + s (g in 0..8, s in 0..3)
    // ------------------------------------------------------------------------
    {
        static const char* hdr =
            "using namespace metal;\n"
            "inline float hc8_dot(const device uchar* wp, const threadgroup bfloat16_t* xp, float s, float bi) {\n"
            "  const device uint* p = (const device uint*)wp;\n"
            "  uint w0 = p[0]; uint w1 = p[1];\n"
            "  float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[2]), x3 = float(xp[3]);\n"
            "  float x4 = float(xp[4]), x5 = float(xp[5]), x6 = float(xp[6]), x7 = float(xp[7]);\n"
            "  float xsum = x0+x1+x2+x3+x4+x5+x6+x7;\n"
            "  float acc = x0 * float(w0 & 0xFFu) + x1 * float((w0 >> 8) & 0xFFu)\n"
            "            + x2 * float((w0 >> 16) & 0xFFu) + x3 * float((w0 >> 24) & 0xFFu)\n"
            "            + x4 * float(w1 & 0xFFu) + x5 * float((w1 >> 8) & 0xFFu)\n"
            "            + x6 * float((w1 >> 16) & 0xFFu) + x7 * float((w1 >> 24) & 0xFFu);\n"
            "  return s * acc + bi * xsum;\n"
            "}\n";
        static const char* src_no_w =
            "int S = s_arr[0];\n"
            "uint tg_y = threadgroup_position_in_grid.y;\n"
            "uint row = tg_y % uint(S);\n"
            "uint gy = tg_y / uint(S);\n"
            "uint t = thread_position_in_threadgroup.x;\n"
            "uint sg = simdgroup_index_in_threadgroup;\n"
            "uint lane = thread_index_in_simdgroup;\n"
            "uint s = gy & 3;\n"
            "uint g = gy >> 2;\n"
            "threadgroup bfloat16_t xs[2048];\n"
            "threadgroup float npart[8];\n"
            "float v[8];\n"
            "float wv[8];\n"
            "bfloat16_t n_mine = bfloat16_t(0.0f);\n"
            "long base = long(row) * 8192 + long(s) * 2048;\n"
            "const device float* wp = norm_scale + long(s) * 2048;\n"
            "const device bfloat16_t* xp = x + base;\n"
            "float ss = 0.0f;\n"
            "for (int i = 0; i < 8; ++i) {\n"
            "  int k = int(t) + i * 256;\n"
            "  wv[i] = wp[k];\n"
            "  v[i] = float(xp[k]);\n"
            "  ss += v[i] * v[i];\n"
            "}\n"
            "ss = simd_sum(ss);\n"
            "if (lane == 0) npart[sg] = ss;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float tot = npart[0]+npart[1]+npart[2]+npart[3]+npart[4]+npart[5]+npart[6]+npart[7];\n"
            "float inv = metal::rsqrt(tot * (1.0f / 2048.0f) + 1e-6f);\n"
            "for (int i = 0; i < 8; ++i) {\n"
            "  int k = int(t) + i * 256;\n"
            "  bfloat16_t nv = bfloat16_t(v[i] * inv * wv[i]);\n"
            "  xs[k] = nv;\n"
            "  if (i == int(g)) n_mine = nv;\n"
            "}\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "device float* pp = parts + (long(row) * 4 + long(s)) * 260;\n"
            "if (g < 8) {\n"
            "  int out_row = int(g) * 32 + int(sg) * 4;\n"
            "  const device uchar* wq = (const device uchar*)down_w + long(out_row) * 8192 + long(s) * 2048 + lane * 8;\n"
            "  const device bfloat16_t* sp = down_s + long(out_row) * 128 + long(s) * 32 + (lane >> 3);\n"
            "  const device bfloat16_t* bp = down_b + long(out_row) * 128 + long(s) * 32 + (lane >> 3);\n"
            "  const threadgroup bfloat16_t* tx = xs + lane * 8;\n"
            "  float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
            "  for (int k = 0; k < 2048; k += 256) {\n"
            "    for (int r = 0; r < 4; ++r) {\n"
            "      res[r] += hc8_dot(wq + r * 8192, tx, float(sp[r * 128]), float(bp[r * 128]));\n"
            "    }\n"
            "    wq += 256; sp += 4; bp += 4; tx += 256;\n"
            "  }\n"
            "  for (int r = 0; r < 4; ++r) {\n"
            "    float sv = simd_sum(res[r]);\n"
            "    if (lane == 0) pp[out_row + r] = sv;\n"
            "  }\n"
            "} else if (INJ != 0 && sg < 4) {\n"
            "  int out_row = 256 + int(sg);\n"
            "  const device uchar* wq = (const device uchar*)down_w + long(out_row) * 8192 + long(s) * 2048 + lane * 8;\n"
            "  const device bfloat16_t* sp = down_s + long(out_row) * 128 + long(s) * 32 + (lane >> 3);\n"
            "  const device bfloat16_t* bp = down_b + long(out_row) * 128 + long(s) * 32 + (lane >> 3);\n"
            "  const threadgroup bfloat16_t* tx = xs + lane * 8;\n"
            "  float acc = 0.0f;\n"
            "  for (int k = 0; k < 2048; k += 256) {\n"
            "    acc += hc8_dot(wq, tx, float(sp[0]), float(bp[0]));\n"
            "    wq += 256; sp += 4; bp += 4; tx += 256;\n"
            "  }\n"
            "  float sv = simd_sum(acc);\n"
            "  if (lane == 0) pp[256 + sg] = sv;\n"
            "}\n"
            "if (g < 8) xn[base + int(t) + int(g) * 256] = n_mine;\n";
        const char* ins1[6] = {"x", "norm_scale", "down_w", "down_s", "down_b", "s_arr"};
        const char* outs1[2] = {"xn", "parts"};
        mlx_vector_string vi1 = mlx_vector_string_new_data(ins1, 6);
        mlx_vector_string vo1 = mlx_vector_string_new_data(outs1, 2);
        g_hc_ndn_v3_k = mlx_fast_metal_kernel_new("bmlx_hc_ndn_v3", vi1, vo1, src_no_w, hdr, true, false);
        mlx_vector_string_free(vi1);
        mlx_vector_string_free(vo1);

        static const char* src_with_w =
            "int S = s_arr[0];\n"
            "uint tg_y = threadgroup_position_in_grid.y;\n"
            "uint row = tg_y % uint(S);\n"
            "uint gy = tg_y / uint(S);\n"
            "uint t = thread_position_in_threadgroup.x;\n"
            "uint sg = simdgroup_index_in_threadgroup;\n"
            "uint lane = thread_index_in_simdgroup;\n"
            "uint s = gy & 3;\n"
            "uint g = gy >> 2;\n"
            "threadgroup bfloat16_t xs[2048];\n"
            "threadgroup float npart[8];\n"
            "float v[8];\n"
            "float wv[8];\n"
            "bfloat16_t y_mine = bfloat16_t(0.0f);\n"
            "bfloat16_t n_mine = bfloat16_t(0.0f);\n"
            "long base = long(row) * 8192 + long(s) * 2048;\n"
            "const device float* wp = norm_scale + long(s) * 2048;\n"
            "const device bfloat16_t* xp = x + base;\n"
            "const device bfloat16_t* bp_in = branch + long(row) * 2048;\n"
            "float inj_g = float(prev_inj[long(row) * 4 + s]);\n"
            "float ss = 0.0f;\n"
            "for (int i = 0; i < 8; ++i) {\n"
            "  int k = int(t) + i * 256;\n"
            "  wv[i] = wp[k];\n"
            "  bfloat16_t hv = bfloat16_t(float(xp[k]) + float(bp_in[k]) * inj_g);\n"
            "  if (i == int(g)) y_mine = hv;\n"
            "  v[i] = float(hv);\n"
            "  ss += v[i] * v[i];\n"
            "}\n"
            "ss = simd_sum(ss);\n"
            "if (lane == 0) npart[sg] = ss;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float tot = npart[0]+npart[1]+npart[2]+npart[3]+npart[4]+npart[5]+npart[6]+npart[7];\n"
            "float inv = metal::rsqrt(tot * (1.0f / 2048.0f) + 1e-6f);\n"
            "for (int i = 0; i < 8; ++i) {\n"
            "  int k = int(t) + i * 256;\n"
            "  bfloat16_t nv = bfloat16_t(v[i] * inv * wv[i]);\n"
            "  xs[k] = nv;\n"
            "  if (i == int(g)) n_mine = nv;\n"
            "}\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "device float* pp = parts + (long(row) * 4 + long(s)) * 260;\n"
            "if (g < 8) {\n"
            "  int out_row = int(g) * 32 + int(sg) * 4;\n"
            "  const device uchar* wq = (const device uchar*)down_w + long(out_row) * 8192 + long(s) * 2048 + lane * 8;\n"
            "  const device bfloat16_t* sp = down_s + long(out_row) * 128 + long(s) * 32 + (lane >> 3);\n"
            "  const device bfloat16_t* bp = down_b + long(out_row) * 128 + long(s) * 32 + (lane >> 3);\n"
            "  const threadgroup bfloat16_t* tx = xs + lane * 8;\n"
            "  float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
            "  for (int k = 0; k < 2048; k += 256) {\n"
            "    for (int r = 0; r < 4; ++r) {\n"
            "      res[r] += hc8_dot(wq + r * 8192, tx, float(sp[r * 128]), float(bp[r * 128]));\n"
            "    }\n"
            "    wq += 256; sp += 4; bp += 4; tx += 256;\n"
            "  }\n"
            "  for (int r = 0; r < 4; ++r) {\n"
            "    float sv = simd_sum(res[r]);\n"
            "    if (lane == 0) pp[out_row + r] = sv;\n"
            "  }\n"
            "} else if (INJ != 0 && sg < 4) {\n"
            "  int out_row = 256 + int(sg);\n"
            "  const device uchar* wq = (const device uchar*)down_w + long(out_row) * 8192 + long(s) * 2048 + lane * 8;\n"
            "  const device bfloat16_t* sp = down_s + long(out_row) * 128 + long(s) * 32 + (lane >> 3);\n"
            "  const device bfloat16_t* bp = down_b + long(out_row) * 128 + long(s) * 32 + (lane >> 3);\n"
            "  const threadgroup bfloat16_t* tx = xs + lane * 8;\n"
            "  float acc = 0.0f;\n"
            "  for (int k = 0; k < 2048; k += 256) {\n"
            "    acc += hc8_dot(wq, tx, float(sp[0]), float(bp[0]));\n"
            "    wq += 256; sp += 4; bp += 4; tx += 256;\n"
            "  }\n"
            "  float sv = simd_sum(acc);\n"
            "  if (lane == 0) pp[256 + sg] = sv;\n"
            "}\n"
            "if (g < 8) {\n"
            "  long at = base + int(t) + int(g) * 256;\n"
            "  out_h[at] = y_mine;\n"
            "  xn[at] = n_mine;\n"
            "}\n";
        const char* ins2[8] = {"x", "branch", "prev_inj", "norm_scale", "down_w", "down_s", "down_b", "s_arr"};
        const char* outs2[3] = {"out_h", "xn", "parts"};
        mlx_vector_string vi2 = mlx_vector_string_new_data(ins2, 8);
        mlx_vector_string vo2 = mlx_vector_string_new_data(outs2, 3);
        g_hc_ndnw_v3_k = mlx_fast_metal_kernel_new("bmlx_hc_ndnw_v3", vi2, vo2, src_with_w, hdr, true, false);
        mlx_vector_string_free(vi2);
        mlx_vector_string_free(vo2);
    }

    // Launch 2 of Fused HC: reduce parts -> silu(/4) + 2*sigmoid(inj/4) + 8-bit up QMV + sigmoid*xn mean!
    // Grid: (256, 64, S) -> 64 TGs/row, each TG handles HB=32 output cols (NO=128 = 32*4 streams),
    // TGS=256 threads, NC=32 chunks of 8 elements (R=256), JS = 256/32 = 8 rows per pass (128/8 = 16 iters)!
    {
        static const char* hdr =
            "using namespace metal;\n"
            "inline float hc8_up_dot(const device uchar* wp, const threadgroup bfloat16_t* xp, float s, float bi) {\n"
            "  const device uint* p = (const device uint*)wp;\n"
            "  uint w0 = p[0]; uint w1 = p[1];\n"
            "  float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[2]), x3 = float(xp[3]);\n"
            "  float x4 = float(xp[4]), x5 = float(xp[5]), x6 = float(xp[6]), x7 = float(xp[7]);\n"
            "  float xsum = x0+x1+x2+x3+x4+x5+x6+x7;\n"
            "  float acc = x0 * float(w0 & 0xFFu) + x1 * float((w0 >> 8) & 0xFFu)\n"
            "            + x2 * float((w0 >> 16) & 0xFFu) + x3 * float((w0 >> 24) & 0xFFu)\n"
            "            + x4 * float(w1 & 0xFFu) + x5 * float((w1 >> 8) & 0xFFu)\n"
            "            + x6 * float((w1 >> 16) & 0xFFu) + x7 * float((w1 >> 24) & 0xFFu);\n"
            "  return s * acc + bi * xsum;\n"
            "}\n";
        static const char* src =
            "constexpr int HB = 32;\n"
            "constexpr int NO = 128;\n"
            "constexpr int NC = 32;\n"
            "constexpr int NCP = 33;\n"
            "constexpr int JS = 8;\n"
            "threadgroup bfloat16_t acts[256];\n"
            "threadgroup float q[NO * NCP];\n"
            "uint t = thread_position_in_threadgroup.x;\n"
            "int S = s_arr[0];\n"
            "int tg_y = int(threadgroup_position_in_grid.y);\n"
            "int r = tg_y % S;\n"
            "int blk = tg_y / S;\n"
            "int h0 = blk * HB;\n"
            "int s = int(t & 3);\n"
            "int h = h0 + int(t >> 2);\n"
            "int n = s * 2048 + h;\n"
            "float xnv = int(t) < NO ? float(xn[long(r) * 8192 + n]) : 0.0f;\n"
            "const device float* pp = parts + long(r) * 4 * 260;\n"
            "{\n"
            "  float v = (pp[t] + pp[260 + t] + pp[520 + t] + pp[780 + t]) * 0.25f;\n"
            "  acts[t] = bfloat16_t(v / (1.0f + metal::exp(-v)));\n"
            "}\n"
            "bool inj_thr = (INJ != 0 && blk == 0 && t < 4);\n"
            "bfloat16_t injv = bfloat16_t(0.0f);\n"
            "if (inj_thr) {\n"
            "  int idx = 256 + int(t);\n"
            "  float v = (pp[idx] + pp[260 + idx] + pp[520 + idx] + pp[780 + idx]) * 0.25f;\n"
            "  injv = bfloat16_t(2.0f / (1.0f + metal::exp(-v)));\n"
            "}\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "{\n"
            "  int c = int(t) & 31;\n"
            "  int gq = c >> 3;\n"
            "  int e = c << 3;\n"
            "  for (int j = int(t >> 5); j < NO; j += JS) {\n"
            "    int nj = (j / HB) * 2048 + h0 + (j % HB);\n"
            "    const device uchar* w = (const device uchar*)up_w + long(nj) * 256 + e;\n"
            "    float sc = float(up_s[long(nj) * 4 + gq]);\n"
            "    float bi = float(up_b[long(nj) * 4 + gq]);\n"
            "    q[j * NCP + c] = hc8_up_dot(w, acts + e, sc, bi);\n"
            "  }\n"
            "}\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (int(t) >= NO) return;\n"
            "const threadgroup float* qp = q + (s * HB + int(t >> 2)) * NCP;\n"
            "float acc = 0.0f;\n"
            "for (int c = 0; c < NC; ++c) acc += qp[c];\n"
            "float gate = 1.0f / (1.0f + metal::exp(-acc));\n"
            "float val = gate * xnv;\n"
            "val += simd_shuffle_down(val, 1);\n"
            "val += simd_shuffle_down(val, 2);\n"
            "if (s == 0) mixed[long(r) * 2048 + h] = bfloat16_t(val * 0.25f);\n"
            "if (inj_thr) inj[long(r) * 4 + t] = injv;\n";
        const char* ins[6] = {"xn", "parts", "up_w", "up_s", "up_b", "s_arr"};
        const char* outs[2] = {"mixed", "inj"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 6);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 2);
        g_hc_u2_v3_k = mlx_fast_metal_kernel_new("bmlx_hc_u2_v3", vi, vo, src, hdr, true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }

    // ------------------------------------------------------------------------
    // 8. QSA Fused Indexer Query Prep (slice + RMSNorm(1+w) + NeoX RoPE(64) + transpose)
    //    Input: fused [1, S, 9856], idx_q_scale [128] f32, past_len [1] i32
    //    Output: out_iq [1, 4, S, 128] f32 (ready for direct f32 matmul!)
    //    Grid: (4 * 32, S, 1), TG: (32, 1, 1)
    // ------------------------------------------------------------------------
    {
        static const char* src =
            "uint h = threadgroup_position_in_grid.x;\n"
            "uint t = threadgroup_position_in_grid.y;\n"
            "uint S = threads_per_grid.y;\n"
            "uint lid = thread_index_in_simdgroup;\n"
            "threadgroup float sh[128];\n"
            "long src_off = long(t) * 9856 + 9216 + long(h) * 128;\n"
            "float ss = 0.0f;\n"
            "for (int e = 0; e < 4; ++e) {\n"
            "  uint d = lid * 4 + e;\n"
            "  float v = float(fused[src_off + d]);\n"
            "  sh[d] = v;\n"
            "  ss += v * v;\n"
            "}\n"
            "ss = simd_sum(ss);\n"
            "float inv = metal::rsqrt(ss * (1.0f / 128.0f) + 1e-6f);\n"
            "for (int e = 0; e < 4; ++e) {\n"
            "  uint d = lid * 4 + e;\n"
            "  sh[d] = float(bfloat16_t(sh[d] * inv * q_scale[d]));\n"
            "}\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float pos = float(past_len[0] + int(t));\n"
            "device float* dst = out_iq + (long(h) * S + t) * 128;\n"
            "float freq = metal::pow(10000000.0f, -float(lid * 2) * (1.0f / 64.0f));\n"
            "float ang = pos * freq;\n"
            "float c = metal::cos(ang), s = metal::sin(ang);\n"
            "float x1 = sh[lid], x2 = sh[lid + 32];\n"
            "dst[lid] = float(bfloat16_t(x1 * c - x2 * s));\n"
            "dst[lid + 32] = float(bfloat16_t(x2 * c + x1 * s));\n"
            "dst[64 + lid] = sh[64 + lid];\n"
            "dst[96 + lid] = sh[96 + lid];\n";
        const char* ins[3] = {"fused", "q_scale", "past_len"};
        const char* outs[1] = {"out_iq"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 3);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_qsa_idxq_prep_k = mlx_fast_metal_kernel_new("bmlx_qsa_idxq_prep", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }

    // ------------------------------------------------------------------------
    // 9a. QSA 1-Launch 1024-thread Radix-Select -> Sorted Token Indices (S=1!)
    //     Input: head_scores [1, 4, 1, N] f32, params [4] i32 = {N, tail, K=512, R=4}
    //     Output: tokens [K*R + tail] i32
    // ------------------------------------------------------------------------
    {
        static const char* hdr =
            "using namespace metal;\n"
            "inline uint qsa_ord_key(float s) { return metal::isnan(s) ? 0xFFFFFFFFu : as_type<uint>(s); }\n";
        static const char* src_tok =
            "constexpr uint TG = 1024;\n"
            "uint n = uint(params[0]);\n"
            "uint tail = uint(params[1]);\n"
            "uint K = uint(params[2]);\n"
            "uint tid = thread_position_in_threadgroup.x;\n"
            "uint lane = thread_index_in_simdgroup;\n"
            "uint sg = simdgroup_index_in_threadgroup;\n"
            "threadgroup atomic_uint hist[256];\n"
            "threadgroup uint decided[2];\n"
            "threadgroup uint sg_counts[PER][32];\n"
            "uint keys[PER];\n"
            "float inv_sq = 1.0f / 11.313708498984761f;\n"
            "for (uint j = 0; j < PER; ++j) {\n"
            "  uint e = j * TG + tid;\n"
            "  if (e < n) {\n"
            "    float tot = 0.0f;\n"
            "    for (uint h = 0; h < 4; ++h) {\n"
            "      float v = head_scores[h * n + e];\n"
            "      tot += (metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f));\n"
            "    }\n"
            "    keys[j] = qsa_ord_key(tot * inv_sq);\n"
            "  } else keys[j] = 0u;\n"
            "}\n"
            "uint prefix = 0; uint remaining = K;\n"
            "for (uint pass = 0; pass < 4; ++pass) {\n"
            "  uint shift = 24 - 8 * pass;\n"
            "  if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);\n"
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  for (uint j = 0; j < PER; ++j) {\n"
            "    uint e = j * TG + tid;\n"
            "    if (e < n && (pass == 0 || (keys[j] >> (shift + 8)) == prefix)) {\n"
            "      atomic_fetch_add_explicit(&hist[(keys[j] >> shift) & 255u], 1u, memory_order_relaxed);\n"
            "    }\n"
            "  }\n"
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  if (sg == 0) {\n"
            "    uint counts[8]; uint owned = 0;\n"
            "    for (uint j = 0; j < 8; ++j) {\n"
            "      counts[j] = atomic_load_explicit(&hist[8 * lane + j], memory_order_relaxed);\n"
            "      owned += counts[j];\n"
            "    }\n"
            "    uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);\n"
            "    if (above < remaining && remaining <= above + owned) {\n"
            "      uint acc = above;\n"
            "      for (int j = 7; j >= 0; --j) {\n"
            "        if (acc + counts[j] >= remaining) {\n"
            "          decided[0] = (prefix << 8) | (8 * lane + uint(j));\n"
            "          decided[1] = remaining - acc;\n"
            "          break;\n"
            "        }\n"
            "        acc += counts[j];\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  prefix = decided[0]; remaining = decided[1];\n"
            "}\n"
            "uint threshold = prefix;\n"
            "uint skip = atomic_load_explicit(&hist[threshold & 255u], memory_order_relaxed) - remaining;\n"
            "uint hits = 0;\n"
            "if (skip == 0) {\n"
            "  for (uint j = 0; j < PER; ++j) hits |= uint(j * TG + tid < n && keys[j] >= threshold) << j;\n"
            "} else {\n"
            "  uint ties = 0;\n"
            "  for (uint j = 0; j < PER; ++j) {\n"
            "    uint tie = uint(j * TG + tid < n && keys[j] == threshold);\n"
            "    ties |= tie << j;\n"
            "    uint st = simd_sum(tie);\n"
            "    if (lane == 0) sg_counts[j][sg] = st;\n"
            "  }\n"
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  uint carry = 0;\n"
            "  for (uint j = 0; j < PER; ++j) {\n"
            "    uint v = sg_counts[j][lane];\n"
            "    uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);\n"
            "    uint tie = (ties >> j) & 1u;\n"
            "    uint rank = carry + before + simd_prefix_exclusive_sum(tie);\n"
            "    hits |= uint(j * TG + tid < n && (keys[j] > threshold || (tie && rank >= skip))) << j;\n"
            "    carry += simd_sum(v);\n"
            "  }\n"
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            "for (uint j = 0; j < PER; ++j) {\n"
            "  uint sh = simd_sum((hits >> j) & 1u);\n"
            "  if (lane == 0) sg_counts[j][sg] = sh;\n"
            "}\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "uint carry = 0;\n"
            "for (uint j = 0; j < PER; ++j) {\n"
            "  uint v = sg_counts[j][lane];\n"
            "  uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);\n"
            "  uint hit = (hits >> j) & 1u;\n"
            "  uint rank = carry + before + simd_prefix_exclusive_sum(hit);\n"
            "  if (hit) {\n"
            "    uint e = j * TG + tid;\n"
            "    tokens[rank * 4 + 0] = int(e * 4 + 0);\n"
            "    tokens[rank * 4 + 1] = int(e * 4 + 1);\n"
            "    tokens[rank * 4 + 2] = int(e * 4 + 2);\n"
            "    tokens[rank * 4 + 3] = int(e * 4 + 3);\n"
            "  }\n"
            "  carry += simd_sum(v);\n"
            "}\n"
            "if (tid < tail) tokens[K * 4 + tid] = int(n * 4 + tid);\n";
        const char* ins[2] = {"head_scores", "params"};
        const char* outs[1] = {"tokens"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 2);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_qsa_radix_tok_k = mlx_fast_metal_kernel_new("bmlx_qsa_radix_tok", vi, vo, src_tok, hdr, true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);

        // 9b. Multi-row Radix-Select -> Boolean Mask [1, 1, S, key_len] for S in 2..16!
        //     params = {past_len, rows, max_blocks, key_len, K=512}
        static const char* src_mask =
            "constexpr uint TG = 1024;\n"
            "uint row = threadgroup_position_in_grid.y;\n"
            "uint past = uint(params[0]);\n"
            "uint rows = uint(params[1]);\n"
            "uint max_blocks = uint(params[2]);\n"
            "uint key_len = uint(params[3]);\n"
            "uint K = uint(params[4]);\n"
            "uint q_end = past + row + 1u;\n"
            "uint n = q_end >> 2;\n"
            "uint tail = q_end & 3u;\n"
            "uint tid = thread_position_in_threadgroup.x;\n"
            "uint lane = thread_index_in_simdgroup;\n"
            "uint sg = simdgroup_index_in_threadgroup;\n"
            "device bool* out_row = mask + long(row) * key_len;\n"
            "if (n <= K) {\n"
            "  for (uint p = tid; p < key_len; p += TG) out_row[p] = (p < q_end);\n"
            "  return;\n"
            "}\n"
            "threadgroup atomic_uint hist[256];\n"
            "threadgroup uint decided[2];\n"
            "threadgroup uint sg_counts[PER][32];\n"
            "uint keys[PER];\n"
            "float inv_sq = 1.0f / 11.313708498984761f;\n"
            "for (uint j = 0; j < PER; ++j) {\n"
            "  uint e = j * TG + tid;\n"
            "  if (e < n) {\n"
            "    float tot = 0.0f;\n"
            "    for (uint h = 0; h < 4; ++h) {\n"
            "      float v = head_scores[(h * rows + row) * max_blocks + e];\n"
            "      tot += (metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f));\n"
            "    }\n"
            "    keys[j] = qsa_ord_key(tot * inv_sq);\n"
            "  } else keys[j] = 0u;\n"
            "}\n"
            "uint prefix = 0; uint remaining = K;\n"
            "for (uint pass = 0; pass < 4; ++pass) {\n"
            "  uint shift = 24 - 8 * pass;\n"
            "  if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);\n"
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  for (uint j = 0; j < PER; ++j) {\n"
            "    uint e = j * TG + tid;\n"
            "    if (e < n && (pass == 0 || (keys[j] >> (shift + 8)) == prefix)) {\n"
            "      atomic_fetch_add_explicit(&hist[(keys[j] >> shift) & 255u], 1u, memory_order_relaxed);\n"
            "    }\n"
            "  }\n"
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  if (sg == 0) {\n"
            "    uint counts[8]; uint owned = 0;\n"
            "    for (uint j = 0; j < 8; ++j) {\n"
            "      counts[j] = atomic_load_explicit(&hist[8 * lane + j], memory_order_relaxed);\n"
            "      owned += counts[j];\n"
            "    }\n"
            "    uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);\n"
            "    if (above < remaining && remaining <= above + owned) {\n"
            "      uint acc = above;\n"
            "      for (int j = 7; j >= 0; --j) {\n"
            "        if (acc + counts[j] >= remaining) {\n"
            "          decided[0] = (prefix << 8) | (8 * lane + uint(j));\n"
            "          decided[1] = remaining - acc;\n"
            "          break;\n"
            "        }\n"
            "        acc += counts[j];\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  prefix = decided[0]; remaining = decided[1];\n"
            "}\n"
            "uint threshold = prefix;\n"
            "uint skip = atomic_load_explicit(&hist[threshold & 255u], memory_order_relaxed) - remaining;\n"
            "uint hits = 0;\n"
            "if (skip == 0) {\n"
            "  for (uint j = 0; j < PER; ++j) hits |= uint(j * TG + tid < n && keys[j] >= threshold) << j;\n"
            "} else {\n"
            "  uint ties = 0;\n"
            "  for (uint j = 0; j < PER; ++j) {\n"
            "    uint tie = uint(j * TG + tid < n && keys[j] == threshold);\n"
            "    ties |= tie << j;\n"
            "    uint st = simd_sum(tie);\n"
            "    if (lane == 0) sg_counts[j][sg] = st;\n"
            "  }\n"
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  uint carry = 0;\n"
            "  for (uint j = 0; j < PER; ++j) {\n"
            "    uint v = sg_counts[j][lane];\n"
            "    uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);\n"
            "    uint tie = (ties >> j) & 1u;\n"
            "    uint rank = carry + before + simd_prefix_exclusive_sum(tie);\n"
            "    hits |= uint(j * TG + tid < n && (keys[j] > threshold || (tie && rank >= skip))) << j;\n"
            "    carry += simd_sum(v);\n"
            "  }\n"
            "}\n"
            "for (uint j = 0; j < PER; ++j) {\n"
            "  uint e = j * TG + tid;\n"
            "  if (e < n) {\n"
            "    bool hit = ((hits >> j) & 1u) != 0;\n"
            "    out_row[e * 4 + 0] = hit; out_row[e * 4 + 1] = hit;\n"
            "    out_row[e * 4 + 2] = hit; out_row[e * 4 + 3] = hit;\n"
            "  }\n"
            "}\n"
            "if (tid < tail) out_row[n * 4 + tid] = true;\n"
            "for (uint p = tid; p < key_len - q_end; p += TG) out_row[q_end + p] = false;\n";
        const char* ins2[2] = {"head_scores", "params"};
        const char* outs2[1] = {"mask"};
        mlx_vector_string vi2 = mlx_vector_string_new_data(ins2, 2);
        mlx_vector_string vo2 = mlx_vector_string_new_data(outs2, 1);
        g_qsa_radix_mask_k = mlx_fast_metal_kernel_new("bmlx_qsa_radix_mask", vi2, vo2, src_mask, hdr, true, false);
        mlx_vector_string_free(vi2);
        mlx_vector_string_free(vo2);
    }

    // ------------------------------------------------------------------------
    // 10. DFlash2 1-Launch All-5-Layer Context K/V Prep (kills 35 MLX ops!)
    //     Input: all_ctx_kv [1, S, 2560], kn0..kn4 [128], offs [5] i32
    //     Outputs: k0,v0..k4,v4 each [1, 2, S, 128]
    //     Grid: (20 * 32, S, 1), TG: (32, 1, 1) -> 5 layers x (2 K + 2 V heads)
    // ------------------------------------------------------------------------
    {
        static const char* src =
            "uint idx = threadgroup_position_in_grid.x;\n"
            "uint t = threadgroup_position_in_grid.y;\n"
            "uint S = threads_per_grid.y;\n"
            "uint lid = thread_index_in_simdgroup;\n"
            "uint li = idx >> 2;\n"
            "uint sub = idx & 3;\n"
            "bool is_k = (sub < 2);\n"
            "uint h = is_k ? sub : (sub - 2);\n"
            "long src_off = long(t) * 2560 + long(li) * 512 + (is_k ? long(h) * 128 : (256 + long(h) * 128));\n"
            "device bfloat16_t* dst;\n"
            "if (is_k) {\n"
            "  dst = (li==0 ? k0 : li==1 ? k1 : li==2 ? k2 : li==3 ? k3 : k4) + (long(h) * S + t) * 128;\n"
            "  const device bfloat16_t* kn = (li==0 ? kn0 : li==1 ? kn1 : li==2 ? kn2 : li==3 ? kn3 : kn4);\n"
            "  threadgroup float sh[128];\n"
            "  float ss = 0.0f;\n"
            "  for (int e = 0; e < 4; ++e) {\n"
            "    uint d = lid * 4 + e;\n"
            "    float v = float(all_ctx_kv[src_off + d]);\n"
            "    sh[d] = v; ss += v * v;\n"
            "  }\n"
            "  ss = simd_sum(ss);\n"
            "  float inv = metal::rsqrt(ss * (1.0f / 128.0f) + 1e-6f);\n"
            "  for (int e = 0; e < 4; ++e) {\n"
            "    uint d = lid * 4 + e;\n"
            "    sh[d] = float(bfloat16_t(sh[d] * inv * float(kn[d])));\n"
            "  }\n"
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  float pos = float(offs[li] + int(t));\n"
            "  for (int p = 0; p < 2; ++p) {\n"
            "    uint j = lid + uint(p) * 32;\n"
            "    float freq = metal::pow(10000000.0f, -float(j * 2) * (1.0f / 128.0f));\n"
            "    float ang = pos * freq;\n"
            "    float c = metal::cos(ang), s = metal::sin(ang);\n"
            "    float x1 = sh[j], x2 = sh[j + 64];\n"
            "    dst[j] = bfloat16_t(x1 * c - x2 * s);\n"
            "    dst[j + 64] = bfloat16_t(x2 * c + x1 * s);\n"
            "  }\n"
            "} else {\n"
            "  dst = (li==0 ? v0 : li==1 ? v1 : li==2 ? v2 : li==3 ? v3 : v4) + (long(h) * S + t) * 128;\n"
            "  for (int e = 0; e < 4; ++e) {\n"
            "    uint d = lid * 4 + e;\n"
            "    dst[d] = all_ctx_kv[src_off + d];\n"
            "  }\n"
            "}\n";
        const char* ins[7] = {"all_ctx_kv", "kn0", "kn1", "kn2", "kn3", "kn4", "offs"};
        const char* outs[10] = {"k0", "v0", "k1", "v1", "k2", "v2", "k3", "v3", "k4", "v4"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 7);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 10);
        g_df2_ctx_kv5_k = mlx_fast_metal_kernel_new("bmlx_df2_ctx_kv5", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
}

// ============================================================================
// Public C FFI Implementations
// ============================================================================

uint64_t bmlx_qmm_v3(uint64_t x_h, uint64_t w_h, uint64_t s_h, uint64_t b_h, int32_t group_size, int32_t bits) {
    mlx_stream s = bmlx_gpu_stream();
    ensure_v3_kernels();
    mlx_array x = to_arr(x_h);
    mlx_array w = to_arr(w_h);
    mlx_dtype dt = mlx_array_dtype(x);
    size_t nd = mlx_array_ndim(x);
    const int* xsh = mlx_array_shape(x);
    const int* wsh = mlx_array_shape(w);
    int K = xsh[nd - 1];
    int N = wsh[0];
    int M = 1;
    for (size_t i = 0; i + 1 < nd; ++i) M *= xsh[i];

    // Path 1: SG8 6-bit g64 simdgroup-matrix for M in 4..8 (crushes lm_head M=7..8 by 5x!)
    if (dt == MLX_BFLOAT16 && bits == 6 && group_size == 64 && M >= 4 && M <= 8 && N >= 1024) {
        int nsg = (N >= 65536) ? 4 : 8;
        int ct  = (N >= 65536) ? 4 : 1;
        if (K % (64 * nsg) == 0 && N % (8 * ct) == 0) {
            int p_data[3] = {M, K, N};
            int p_sh[1] = {3};
            mlx_array p_arr = mlx_array_new_data(p_data, p_sh, 1, MLX_INT32);
            int osh[8];
            for (size_t i = 0; i + 1 < nd; ++i) osh[i] = xsh[i];
            osh[nd - 1] = N;
            mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
            mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, nd, dt);
            mlx_fast_metal_kernel_config_set_grid(cfg, 32 * nsg, N / (8 * ct), 1);
            mlx_fast_metal_kernel_config_set_thread_group(cfg, 32 * nsg, 1, 1);
            mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", nsg);
            mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "CT", ct);
            mlx_array ins[5] = {x, w, to_arr(s_h), to_arr(b_h), p_arr};
            mlx_vector_array vi = mlx_vector_array_new_data(ins, 5);
            mlx_vector_array vo = mlx_vector_array_new();
            int rc = mlx_fast_metal_kernel_apply(&vo, g_sg8_q6_k, vi, cfg, s);
            mlx_array_free(p_arr);
            mlx_vector_array_free(vi);
            mlx_fast_metal_kernel_config_free(cfg);
            if (rc == 0) {
                mlx_array out = mlx_array_new();
                mlx_vector_array_get(&out, vo, 0);
                mlx_vector_array_free(vo);
                return from_arr(out);
            }
            mlx_vector_array_free(vo);
        }
    }

    // Path 1b: SG8 4-bit g64 simdgroup-matrix for M in 4..8 (crushes Q4 DFlash2 drafter!)
    if (dt == MLX_BFLOAT16 && bits == 4 && group_size == 64 && M >= 4 && M <= 8 && N >= 1024) {
        int nsg = (K >= 512 && K % 512 == 0) ? 8 : 4;
        int ct = (N >= 65536) ? 4 : 1;
        if (K % (64 * nsg) == 0 && N % (8 * ct) == 0) {
            int p_data[3] = {M, K, N};
            int p_sh[1] = {3};
            mlx_array p_arr = mlx_array_new_data(p_data, p_sh, 1, MLX_INT32);
            int osh[8];
            for (size_t i = 0; i + 1 < nd; ++i) osh[i] = xsh[i];
            osh[nd - 1] = N;
            mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
            mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, nd, dt);
            mlx_fast_metal_kernel_config_set_grid(cfg, 32 * nsg, N / (8 * ct), 1);
            mlx_fast_metal_kernel_config_set_thread_group(cfg, 32 * nsg, 1, 1);
            mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", nsg);
            mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "CT", ct);
            mlx_array ins[5] = {x, w, to_arr(s_h), to_arr(b_h), p_arr};
            mlx_vector_array vi = mlx_vector_array_new_data(ins, 5);
            mlx_vector_array vo = mlx_vector_array_new();
            int rc = mlx_fast_metal_kernel_apply(&vo, g_sg8_q4_k, vi, cfg, s);
            mlx_array_free(p_arr);
            mlx_vector_array_free(vi);
            mlx_fast_metal_kernel_config_free(cfg);
            if (rc == 0) {
                mlx_array out = mlx_array_new();
                mlx_vector_array_get(&out, vo, 0);
                mlx_vector_array_free(vo);
                return from_arr(out);
            }
            mlx_vector_array_free(vo);
        }
    }

    // Path 2: MMA-8row 8-bit g64 simdgroup-matrix for M in 4..8, N >= 2048 (GDN / QSA!)
    if (dt == MLX_BFLOAT16 && bits == 8 && group_size == 64 && M >= 4 && M <= 8 && N >= 2048 && (K % 256 == 0) && (N % 16 == 0)) {
        int p_data[3] = {M, K, N};
        int p_sh[1] = {3};
        mlx_array p_arr = mlx_array_new_data(p_data, p_sh, 1, MLX_INT32);
        int osh[8];
        for (size_t i = 0; i + 1 < nd; ++i) osh[i] = xsh[i];
        osh[nd - 1] = N;
        mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
        mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, nd, dt);
        mlx_fast_metal_kernel_config_set_grid(cfg, 128, N / 16, 1);
        mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1);
        mlx_array ins[5] = {x, w, to_arr(s_h), to_arr(b_h), p_arr};
        mlx_vector_array vi = mlx_vector_array_new_data(ins, 5);
        mlx_vector_array vo = mlx_vector_array_new();
        int rc = mlx_fast_metal_kernel_apply(&vo, g_mma_q8_k, vi, cfg, s);
        mlx_array_free(p_arr);
        mlx_vector_array_free(vi);
        mlx_fast_metal_kernel_config_free(cfg);
        if (rc == 0) {
            mlx_array out = mlx_array_new();
            mlx_vector_array_get(&out, vo, 0);
            mlx_vector_array_free(vo);
            return from_arr(out);
        }
        mlx_vector_array_free(vo);
    }

    return bmlx_qmm(x_h, w_h, s_h, b_h, group_size, bits);
}

uint64_t bmlx_qwen4_moe_v3_fused(
    uint64_t x_h, uint64_t router_w_orig_h,
    uint64_t sw_gu_w_v1, uint64_t sw_gu_s_v1, uint64_t sw_gu_b_v1,
    uint64_t sw_dn_w_v1, uint64_t sw_dn_s_v1, uint64_t sw_dn_b_v1,
    uint64_t sh_gu_w, uint64_t sh_gu_s, uint64_t sh_gu_b,
    uint64_t sh_dn_w, uint64_t sh_dn_s, uint64_t sh_dn_b,
    uint64_t sh_gt_w, uint64_t sh_gt_s, uint64_t sh_gt_b
) {
    mlx_stream s = bmlx_gpu_stream();
    ensure_v3_kernels();
    mlx_array x = to_arr(x_h);
    const int* xsh = mlx_array_shape(x);
    int B = xsh[0], S = xsh[1];
    int rows = B * S;
    int s_data[1] = {rows};
    int one_sh[1] = {1};
    mlx_array s_arr = mlx_array_new_data(s_data, one_sh, 1, MLX_INT32);

    // 1. Spread BF16 Router GEMV [1, S, 256]
    int lsh[3] = {B, S, 256};
    mlx_fast_metal_kernel_config rcfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(rcfg, lsh, 3, MLX_BFLOAT16);
    mlx_fast_metal_kernel_config_set_grid(rcfg, 32, 256 * rows, 1);
    mlx_fast_metal_kernel_config_set_thread_group(rcfg, 32, 1, 1);
    mlx_array rins[3] = {x, to_arr(router_w_orig_h), s_arr};
    mlx_vector_array rvi = mlx_vector_array_new_data(rins, 3);
    mlx_vector_array rvo = mlx_vector_array_new();
    int rrc = mlx_fast_metal_kernel_apply(&rvo, g_router_gemv_k, rvi, rcfg, s);
    mlx_vector_array_free(rvi);
    mlx_fast_metal_kernel_config_free(rcfg);
    if (rrc != 0) { mlx_array_free(s_arr); mlx_vector_array_free(rvo); return 0; }
    mlx_array logits = mlx_array_new();
    mlx_vector_array_get(&logits, rvo, 0);
    mlx_vector_array_free(rvo);

    // 2. Softmax + Top-8
    int ish[3] = {B, S, 8};
    mlx_fast_metal_kernel_config tcfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(tcfg, ish, 3, MLX_INT32);
    mlx_fast_metal_kernel_config_add_output_arg(tcfg, ish, 3, MLX_BFLOAT16);
    mlx_fast_metal_kernel_config_set_grid(tcfg, rows * 32, 1, 1);
    mlx_fast_metal_kernel_config_set_thread_group(tcfg, 32, 1, 1);
    mlx_vector_array tvi = mlx_vector_array_new_value(logits);
    mlx_vector_array tvo = mlx_vector_array_new();
    int trc = mlx_fast_metal_kernel_apply(&tvo, g_router_topk_v3_k, tvi, tcfg, s);
    mlx_array_free(logits);
    mlx_vector_array_free(tvi);
    mlx_fast_metal_kernel_config_free(tcfg);
    if (trc != 0) { mlx_array_free(s_arr); mlx_vector_array_free(tvo); return 0; }
    mlx_array inds = mlx_array_new(), scores = mlx_array_new();
    mlx_vector_array_get(&inds, tvo, 0);
    mlx_vector_array_get(&scores, tvo, 1);
    mlx_vector_array_free(tvo);

    // 3. Fused Routed + Shared Gate+Up+SwiGLU + Shared Gate (binds 1-expert view -> ZERO CB commit!)
    //    For rows > 1 (spec verify), sort (expert, row, slot) pairs so shared experts hit L2 cache!
    int ysh[2] = {rows, 4609};
    mlx_array y_mid = mlx_array_empty;
    if (rows > 1 && rows <= 8) {
        int n_pairs = rows * 8;
        int np_d[1] = {n_pairs};
        mlx_array np_arr = mlx_array_new_data(np_d, one_sh, 1, MLX_INT32);
        int sp_sh[1] = {n_pairs};
        mlx_fast_metal_kernel_config scfg = mlx_fast_metal_kernel_config_new();
        mlx_fast_metal_kernel_config_add_output_arg(scfg, sp_sh, 1, MLX_UINT32);
        mlx_fast_metal_kernel_config_set_grid(scfg, 64, 1, 1);
        mlx_fast_metal_kernel_config_set_thread_group(scfg, 64, 1, 1);
        mlx_array sins[2] = {inds, np_arr};
        mlx_vector_array svi = mlx_vector_array_new_data(sins, 2);
        mlx_vector_array svo = mlx_vector_array_new();
        int src = mlx_fast_metal_kernel_apply(&svo, g_moe_pair_sort_k, svi, scfg, s);
        mlx_array_free(np_arr);
        mlx_vector_array_free(svi);
        mlx_fast_metal_kernel_config_free(scfg);
        if (src != 0) {
            mlx_array_free(s_arr); mlx_array_free(inds); mlx_array_free(scores);
            mlx_vector_array_free(svo);
            return 0;
        }
        mlx_array sorted_pairs = mlx_array_new();
        mlx_vector_array_get(&sorted_pairs, svo, 0);
        mlx_vector_array_free(svo);

        mlx_fast_metal_kernel_config gcfg = mlx_fast_metal_kernel_config_new();
        mlx_fast_metal_kernel_config_add_output_arg(gcfg, ysh, 2, MLX_BFLOAT16);
        mlx_fast_metal_kernel_config_set_grid(gcfg, 64, 1153 * rows, 1);
        mlx_fast_metal_kernel_config_set_thread_group(gcfg, 64, 1, 1);
        mlx_array gins[12] = {
            x, sorted_pairs,
            to_arr(sw_gu_w_v1), to_arr(sw_gu_s_v1), to_arr(sw_gu_b_v1),
            to_arr(sh_gu_w), to_arr(sh_gu_s), to_arr(sh_gu_b),
            to_arr(sh_gt_w), to_arr(sh_gt_s), to_arr(sh_gt_b),
            s_arr
        };
        mlx_vector_array gvi = mlx_vector_array_new_data(gins, 12);
        mlx_vector_array gvo = mlx_vector_array_new();
        int grc = mlx_fast_metal_kernel_apply(&gvo, g_moe_gu_v3_sorted_k, gvi, gcfg, s);
        mlx_array_free(sorted_pairs);
        mlx_vector_array_free(gvi);
        mlx_fast_metal_kernel_config_free(gcfg);
        if (grc != 0) {
            mlx_array_free(s_arr); mlx_array_free(inds); mlx_array_free(scores);
            mlx_vector_array_free(gvo);
            return 0;
        }
        y_mid = mlx_array_new();
        mlx_vector_array_get(&y_mid, gvo, 0);
        mlx_vector_array_free(gvo);
    } else {
        mlx_fast_metal_kernel_config gcfg = mlx_fast_metal_kernel_config_new();
        mlx_fast_metal_kernel_config_add_output_arg(gcfg, ysh, 2, MLX_BFLOAT16);
        mlx_fast_metal_kernel_config_set_grid(gcfg, 64, 1153 * rows, 1);
        mlx_fast_metal_kernel_config_set_thread_group(gcfg, 64, 1, 1);
        mlx_array gins[12] = {
            x, inds,
            to_arr(sw_gu_w_v1), to_arr(sw_gu_s_v1), to_arr(sw_gu_b_v1),
            to_arr(sh_gu_w), to_arr(sh_gu_s), to_arr(sh_gu_b),
            to_arr(sh_gt_w), to_arr(sh_gt_s), to_arr(sh_gt_b),
            s_arr
        };
        mlx_vector_array gvi = mlx_vector_array_new_data(gins, 12);
        mlx_vector_array gvo = mlx_vector_array_new();
        int grc = mlx_fast_metal_kernel_apply(&gvo, g_moe_gu_v3_k, gvi, gcfg, s);
        mlx_vector_array_free(gvi);
        mlx_fast_metal_kernel_config_free(gcfg);
        if (grc != 0) {
            mlx_array_free(s_arr); mlx_array_free(inds); mlx_array_free(scores);
            mlx_vector_array_free(gvo);
            return 0;
        }
        y_mid = mlx_array_new();
        mlx_vector_array_get(&y_mid, gvo, 0);
        mlx_vector_array_free(gvo);
    }

    // 4. Fused Routed + Shared Down + Weighted Combine + Shared Residual (binds 1-expert view!)
    int rps = (rows == 1) ? 2 : 4;
    int osh[3] = {B, S, 2048};
    mlx_fast_metal_kernel_config dcfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(dcfg, osh, 3, MLX_BFLOAT16);
    mlx_fast_metal_kernel_config_set_grid(dcfg, 9 * 32, (2048 / rps) * rows, 1);
    mlx_fast_metal_kernel_config_set_thread_group(dcfg, 9 * 32, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_int(dcfg, "RPS", rps);
    mlx_array dins[10] = {
        y_mid, inds, scores,
        to_arr(sw_dn_w_v1), to_arr(sw_dn_s_v1), to_arr(sw_dn_b_v1),
        to_arr(sh_dn_w), to_arr(sh_dn_s), to_arr(sh_dn_b),
        s_arr
    };
    mlx_vector_array dvi = mlx_vector_array_new_data(dins, 10);
    mlx_vector_array dvo = mlx_vector_array_new();
    int drc = mlx_fast_metal_kernel_apply(&dvo, g_moe_dn_v3_k, dvi, dcfg, s);
    mlx_array_free(y_mid);
    mlx_array_free(inds);
    mlx_array_free(scores);
    mlx_array_free(s_arr);
    mlx_vector_array_free(dvi);
    mlx_fast_metal_kernel_config_free(dcfg);
    if (drc != 0) { mlx_vector_array_free(dvo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, dvo, 0);
    mlx_vector_array_free(dvo);
    return from_arr(out);
}

int32_t bmlx_qwen4_hc_fused_v3(
    uint64_t hyper_in_h, uint64_t branch_or_0, uint64_t prev_inj_or_0,
    uint64_t norm_scale_h, uint64_t down_w_h, uint64_t down_s_h, uint64_t down_b_h,
    uint64_t up_w_h, uint64_t up_s_h, uint64_t up_b_h,
    int32_t has_combine,
    uint64_t* out_h_or_0, uint64_t* out_mixed, uint64_t* out_inj_or_0
) {
    mlx_stream s = bmlx_gpu_stream();
    ensure_v3_kernels();
    mlx_array hyper = to_arr(hyper_in_h);
    const int* hsh = mlx_array_shape(hyper);
    int B = hsh[0], S = hsh[1];
    int rows = B * S;
    int s_d[1] = {rows};
    int one_sh[1] = {1};
    mlx_array s_arr = mlx_array_new_data(s_d, one_sh, 1, MLX_INT32);
    int xsh[3] = {B, S, 8192};
    int psh[3] = {rows, 4, 260};

    mlx_array xn = mlx_array_empty;
    mlx_array parts = mlx_array_empty;
    mlx_array new_h = mlx_array_empty;

    if (branch_or_0 != 0 && prev_inj_or_0 != 0) {
        mlx_fast_metal_kernel_config cfg1 = mlx_fast_metal_kernel_config_new();
        mlx_fast_metal_kernel_config_add_output_arg(cfg1, xsh, 3, MLX_BFLOAT16);
        mlx_fast_metal_kernel_config_add_output_arg(cfg1, xsh, 3, MLX_BFLOAT16);
        mlx_fast_metal_kernel_config_add_output_arg(cfg1, psh, 3, MLX_FLOAT32);
        mlx_fast_metal_kernel_config_set_grid(cfg1, 256, (has_combine ? 36 : 32) * rows, 1);
        mlx_fast_metal_kernel_config_set_thread_group(cfg1, 256, 1, 1);
        mlx_fast_metal_kernel_config_add_template_arg_int(cfg1, "INJ", has_combine ? 1 : 0);
        mlx_array ins1[8] = {
            hyper, to_arr(branch_or_0), to_arr(prev_inj_or_0),
            to_arr(norm_scale_h), to_arr(down_w_h), to_arr(down_s_h), to_arr(down_b_h), s_arr
        };
        mlx_vector_array vi1 = mlx_vector_array_new_data(ins1, 8);
        mlx_vector_array vo1 = mlx_vector_array_new();
        int rc1 = mlx_fast_metal_kernel_apply(&vo1, g_hc_ndnw_v3_k, vi1, cfg1, s);
        mlx_vector_array_free(vi1);
        mlx_fast_metal_kernel_config_free(cfg1);
        if (rc1 != 0) { mlx_array_free(s_arr); mlx_vector_array_free(vo1); return rc1; }
        new_h = mlx_array_new(); xn = mlx_array_new(); parts = mlx_array_new();
        mlx_vector_array_get(&new_h, vo1, 0);
        mlx_vector_array_get(&xn, vo1, 1);
        mlx_vector_array_get(&parts, vo1, 2);
        mlx_vector_array_free(vo1);
    } else {
        mlx_fast_metal_kernel_config cfg1 = mlx_fast_metal_kernel_config_new();
        mlx_fast_metal_kernel_config_add_output_arg(cfg1, xsh, 3, MLX_BFLOAT16);
        mlx_fast_metal_kernel_config_add_output_arg(cfg1, psh, 3, MLX_FLOAT32);
        mlx_fast_metal_kernel_config_set_grid(cfg1, 256, (has_combine ? 36 : 32) * rows, 1);
        mlx_fast_metal_kernel_config_set_thread_group(cfg1, 256, 1, 1);
        mlx_fast_metal_kernel_config_add_template_arg_int(cfg1, "INJ", has_combine ? 1 : 0);
        mlx_array ins1[6] = {
            hyper, to_arr(norm_scale_h), to_arr(down_w_h), to_arr(down_s_h), to_arr(down_b_h), s_arr
        };
        mlx_vector_array vi1 = mlx_vector_array_new_data(ins1, 6);
        mlx_vector_array vo1 = mlx_vector_array_new();
        int rc1 = mlx_fast_metal_kernel_apply(&vo1, g_hc_ndn_v3_k, vi1, cfg1, s);
        mlx_vector_array_free(vi1);
        mlx_fast_metal_kernel_config_free(cfg1);
        if (rc1 != 0) { mlx_array_free(s_arr); mlx_vector_array_free(vo1); return rc1; }
        xn = mlx_array_new(); parts = mlx_array_new();
        mlx_vector_array_get(&xn, vo1, 0);
        mlx_vector_array_get(&parts, vo1, 1);
        mlx_vector_array_free(vo1);
    }

    int msh[3] = {B, S, 2048};
    int ish[3] = {B, S, 4};
    mlx_fast_metal_kernel_config cfg2 = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg2, msh, 3, MLX_BFLOAT16);
    mlx_fast_metal_kernel_config_add_output_arg(cfg2, ish, 3, MLX_BFLOAT16);
    mlx_fast_metal_kernel_config_set_grid(cfg2, 256, 64 * rows, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg2, 256, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg2, "INJ", has_combine ? 1 : 0);
    mlx_array ins2[6] = {xn, parts, to_arr(up_w_h), to_arr(up_s_h), to_arr(up_b_h), s_arr};
    mlx_vector_array vi2 = mlx_vector_array_new_data(ins2, 6);
    mlx_vector_array vo2 = mlx_vector_array_new();
    int rc2 = mlx_fast_metal_kernel_apply(&vo2, g_hc_u2_v3_k, vi2, cfg2, s);
    mlx_array_free(s_arr);
    mlx_array_free(xn);
    mlx_array_free(parts);
    mlx_vector_array_free(vi2);
    mlx_fast_metal_kernel_config_free(cfg2);
    if (rc2 != 0) {
        if (new_h.ctx) mlx_array_free(new_h);
        mlx_vector_array_free(vo2);
        return rc2;
    }
    mlx_array mixed = mlx_array_new(), inj = mlx_array_new();
    mlx_vector_array_get(&mixed, vo2, 0);
    mlx_vector_array_get(&inj, vo2, 1);
    mlx_vector_array_free(vo2);

    if (out_h_or_0) *out_h_or_0 = new_h.ctx ? from_arr(new_h) : 0;
    else if (new_h.ctx) mlx_array_free(new_h);

    *out_mixed = from_arr(mixed);
    if (has_combine && out_inj_or_0) {
        *out_inj_or_0 = from_arr(inj);
    } else {
        mlx_array_free(inj);
        if (out_inj_or_0) *out_inj_or_0 = 0;
    }
    return 0;
}

uint64_t bmlx_qwen4_qsa_pool_blocks(
    uint64_t raw_index_k_h, uint64_t k_norm_scale_h,
    int32_t prev_blocks, int32_t new_blocks, int32_t compress_ratio,
    int32_t rotary_dims, float rope_base
) {
    mlx_stream s = bmlx_gpu_stream();
    int delta = new_blocks - prev_blocks;
    if (delta <= 0) return 0;
    mlx_array rk = to_arr(raw_index_k_h);
    const int* ksh = mlx_array_shape(rk);
    int B = ksh[0], D = ksh[2];
    int s0[3] = {0, prev_blocks * compress_ratio, 0};
    int s1[3] = {B, new_blocks * compress_ratio, D};
    int st[3] = {1, 1, 1};
    mlx_array sl = mlx_array_new();
    mlx_slice(&sl, rk, s0, 3, s1, 3, st, 3, s);

    int rsh[4] = {B, delta, compress_ratio, D};
    mlx_array r4 = mlx_array_new();
    mlx_reshape(&r4, sl, rsh, 4, s);
    mlx_array_free(sl);

    mlx_array rf = mlx_array_new();
    mlx_astype(&rf, r4, MLX_FLOAT32, s);
    mlx_array_free(r4);

    mlx_array pf = mlx_array_new();
    mlx_mean_axis(&pf, rf, -2, false, s);
    mlx_array_free(rf);

    mlx_array pdt = mlx_array_new();
    mlx_astype(&pdt, pf, mlx_array_dtype(rk), s);
    mlx_array_free(pf);

    mlx_array pn = mlx_array_new();
    mlx_fast_rms_norm(&pn, pdt, to_arr(k_norm_scale_h), 1e-6f, s);
    mlx_array_free(pdt);

    int esh[4] = {B, 1, delta, D};
    mlx_array p4 = mlx_array_new();
    mlx_reshape(&p4, pn, esh, 4, s);
    mlx_array_free(pn);

    // Block j's position is j * compress_ratio -> offset = prev_blocks with scale = compress_ratio!
    mlx_optional_float base_opt = { .value = rope_base, .has_value = true };
    mlx_array prot = mlx_array_new();
    int rc = mlx_fast_rope(&prot, p4, rotary_dims, false, base_opt, (float)compress_ratio, prev_blocks, mlx_array_empty, s);
    mlx_array_free(p4);
    if (rc != 0) { mlx_array_free(prot); return 0; }
    return from_arr(prot);
}

uint64_t bmlx_qwen4_qsa_sparse_sdpa(
    uint64_t q_rot_h, uint64_t k_act_h, uint64_t v_act_h,
    uint64_t fused_qkv_h, uint64_t idx_q_norm_scale_h, uint64_t pooled_k_act_h,
    int32_t past_len, int32_t key_len, int32_t compress_ratio, int32_t block_topk,
    int32_t rotary_dims, float rope_base, float attn_scale
) {
    (void)rotary_dims; (void)rope_base;
    mlx_stream s = bmlx_gpu_stream();
    ensure_v3_kernels();
    mlx_array q_rot = to_arr(q_rot_h);
    mlx_array k_act = to_arr(k_act_h);
    mlx_array v_act = to_arr(v_act_h);
    mlx_array fused = to_arr(fused_qkv_h);
    mlx_array pk_act = to_arr(pooled_k_act_h); // [1, 1, max_blocks, 128] BF16 (already normed+RoPE'd!)
    const int* qsh = mlx_array_shape(q_rot);
    int B = qsh[0], S = qsh[2];
    int max_blocks = key_len / compress_ratio;
    int tail = key_len - max_blocks * compress_ratio;

    // 1. Fused idx_q slice + RMSNorm + RoPE(64) -> [1, 4, S, 128] f32
    int pl_d[1] = {past_len};
    int one_sh[1] = {1};
    mlx_array pl_arr = mlx_array_new_data(pl_d, one_sh, 1, MLX_INT32);
    int iqsh[4] = {B, 4, S, 128};
    mlx_fast_metal_kernel_config qcfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(qcfg, iqsh, 4, MLX_FLOAT32);
    mlx_fast_metal_kernel_config_set_grid(qcfg, 4 * 32, S, 1);
    mlx_fast_metal_kernel_config_set_thread_group(qcfg, 32, 1, 1);
    mlx_array qins[3] = {fused, to_arr(idx_q_norm_scale_h), pl_arr};
    mlx_vector_array qvi = mlx_vector_array_new_data(qins, 3);
    mlx_vector_array qvo = mlx_vector_array_new();
    int qrc = mlx_fast_metal_kernel_apply(&qvo, g_qsa_idxq_prep_k, qvi, qcfg, s);
    mlx_array_free(pl_arr);
    mlx_vector_array_free(qvi);
    mlx_fast_metal_kernel_config_free(qcfg);
    if (qrc != 0) { mlx_vector_array_free(qvo); return 0; }
    mlx_array iq_f = mlx_array_new();
    mlx_vector_array_get(&iq_f, qvo, 0);
    mlx_vector_array_free(qvo);

    // 2. Scores = iq_f @ pk_act.f32.T -> [1, 4, S, max_blocks] f32
    mlx_array pk_f = mlx_array_new();
    mlx_astype(&pk_f, pk_act, MLX_FLOAT32, s);
    int tr_ax[4] = {0, 1, 3, 2};
    mlx_array pk_t = mlx_array_new();
    mlx_transpose_axes(&pk_t, pk_f, tr_ax, 4, s);
    mlx_array_free(pk_f);
    mlx_array head_scores = mlx_array_new();
    mlx_matmul(&head_scores, iq_f, pk_t, s);
    mlx_array_free(iq_f);
    mlx_array_free(pk_t);

    // Compute PER = smallest power-of-2 with PER*1024 >= max_blocks (up to 32 -> 131K ctx)
    int per = 1;
    while (per * 1024 < max_blocks && per < 32) per *= 2;

    // Path A: S == 1 (AR decode) -> 1-launch Radix-Select token list -> O(1) gathered fast_sdpa_none!
    if (S == 1 && per * 1024 >= max_blocks && compress_ratio == 4) {
        int n_sel = block_topk * 4 + tail;
        int p_d[4] = {max_blocks, tail, block_topk, 4};
        int p_sh[1] = {4};
        mlx_array p_arr = mlx_array_new_data(p_d, p_sh, 1, MLX_INT32);
        int tsh[1] = {n_sel};
        mlx_fast_metal_kernel_config rcfg = mlx_fast_metal_kernel_config_new();
        mlx_fast_metal_kernel_config_add_output_arg(rcfg, tsh, 1, MLX_INT32);
        mlx_fast_metal_kernel_config_set_grid(rcfg, 1024, 1, 1);
        mlx_fast_metal_kernel_config_set_thread_group(rcfg, 1024, 1, 1);
        mlx_fast_metal_kernel_config_add_template_arg_int(rcfg, "PER", per);
        mlx_array rins[2] = {head_scores, p_arr};
        mlx_vector_array rvi = mlx_vector_array_new_data(rins, 2);
        mlx_vector_array rvo = mlx_vector_array_new();
        int rrc = mlx_fast_metal_kernel_apply(&rvo, g_qsa_radix_tok_k, rvi, rcfg, s);
        mlx_array_free(head_scores);
        mlx_array_free(p_arr);
        mlx_vector_array_free(rvi);
        mlx_fast_metal_kernel_config_free(rcfg);
        if (rrc != 0) { mlx_vector_array_free(rvo); return 0; }
        mlx_array tok_idx = mlx_array_new();
        mlx_vector_array_get(&tok_idx, rvo, 0);
        mlx_vector_array_free(rvo);

        mlx_array k_sel = mlx_array_new(), v_sel = mlx_array_new();
        mlx_take_axis(&k_sel, k_act, tok_idx, 2, s);
        mlx_take_axis(&v_sel, v_act, tok_idx, 2, s);
        mlx_array_free(tok_idx);

        mlx_array out = mlx_array_new();
        int rc = mlx_fast_scaled_dot_product_attention(&out, q_rot, k_sel, v_sel, attn_scale, -1, "", mlx_array_empty, mlx_array_empty, false, s);
        mlx_array_free(k_sel);
        mlx_array_free(v_sel);
        if (rc != 0) { mlx_array_free(out); return 0; }
        return from_arr(out);
    }

    // Path B: S in 2..16 (speculative verify!) -> 1-launch Radix-Select bool mask -> fast_sdpa_mask!
    if (S <= 16 && per * 1024 >= max_blocks && compress_ratio == 4) {
        int p_d[5] = {past_len, S, max_blocks, key_len, block_topk};
        int p_sh[1] = {5};
        mlx_array p_arr = mlx_array_new_data(p_d, p_sh, 1, MLX_INT32);
        int msh[4] = {B, 1, S, key_len};
        mlx_fast_metal_kernel_config rcfg = mlx_fast_metal_kernel_config_new();
        mlx_fast_metal_kernel_config_add_output_arg(rcfg, msh, 4, MLX_BOOL);
        mlx_fast_metal_kernel_config_set_grid(rcfg, 1024, S, 1);
        mlx_fast_metal_kernel_config_set_thread_group(rcfg, 1024, 1, 1);
        mlx_fast_metal_kernel_config_add_template_arg_int(rcfg, "PER", per);
        mlx_array rins[2] = {head_scores, p_arr};
        mlx_vector_array rvi = mlx_vector_array_new_data(rins, 2);
        mlx_vector_array rvo = mlx_vector_array_new();
        int rrc = mlx_fast_metal_kernel_apply(&rvo, g_qsa_radix_mask_k, rvi, rcfg, s);
        mlx_array_free(head_scores);
        mlx_array_free(p_arr);
        mlx_vector_array_free(rvi);
        mlx_fast_metal_kernel_config_free(rcfg);
        if (rrc != 0) { mlx_vector_array_free(rvo); return 0; }
        mlx_array mask = mlx_array_new();
        mlx_vector_array_get(&mask, rvo, 0);
        mlx_vector_array_free(rvo);

        mlx_array out = mlx_array_new();
        int rc = mlx_fast_scaled_dot_product_attention(&out, q_rot, k_act, v_act, attn_scale, -1, "", mask, mlx_array_empty, false, s);
        mlx_array_free(mask);
        if (rc != 0) { mlx_array_free(out); return 0; }
        return from_arr(out);
    }

    // Path C: Large prefill chunks (S > 16) using already-cached pooled_k_act (ZERO re-pooling!)
    mlx_array zero = mlx_array_new_float32(0.0f);
    mlx_array relu = mlx_array_new();
    mlx_maximum(&relu, head_scores, zero, s);
    mlx_array_free(head_scores);
    mlx_array_free(zero);

    mlx_array sum_s = mlx_array_new();
    mlx_sum_axis(&sum_s, relu, 1, false, s);
    mlx_array_free(relu);

    mlx_array inv_sd = mlx_array_new_float32(1.0f / sqrtf(128.0f));
    mlx_array scores = mlx_array_new();
    mlx_multiply(&scores, sum_s, inv_sd, s);
    mlx_array_free(sum_s);
    mlx_array_free(inv_sd);

    mlx_array q_idx = mlx_array_new();
    mlx_arange(&q_idx, (double)(past_len + 1), (double)(past_len + S + 1), 1.0, MLX_INT32, s);
    mlx_array cr_arr = mlx_array_new_int(compress_ratio);
    mlx_array comp_cnt = mlx_array_new();
    mlx_floor_divide(&comp_cnt, q_idx, cr_arr, s);

    mlx_array blk_idx = mlx_array_new();
    mlx_arange(&blk_idx, 0.0, (double)max_blocks, 1.0, MLX_INT32, s);
    int bsh[3] = {1, 1, max_blocks};
    mlx_array blk_3 = mlx_array_new();
    mlx_reshape(&blk_3, blk_idx, bsh, 3, s);
    mlx_array_free(blk_idx);

    int csh[3] = {1, S, 1};
    mlx_array cc_3 = mlx_array_new();
    mlx_reshape(&cc_3, comp_cnt, csh, 3, s);

    mlx_array valid_blk = mlx_array_new();
    mlx_less(&valid_blk, blk_3, cc_3, s);
    mlx_array_free(blk_3);

    mlx_array ninf = mlx_array_new_float32(-INFINITY);
    mlx_array masked_scores = mlx_array_new();
    mlx_where(&masked_scores, valid_blk, scores, ninf, s);
    mlx_array_free(valid_blk);
    mlx_array_free(scores);
    mlx_array_free(ninf);

    mlx_array ap = mlx_array_new();
    mlx_argpartition_axis(&ap, masked_scores, -block_topk, -1, s);
    mlx_array_free(masked_scores);

    int ps0[3] = {0, 0, max_blocks - block_topk}, ps1[3] = {B, S, max_blocks}, pst[3] = {1, 1, 1};
    mlx_array sel_blk = mlx_array_new();
    mlx_slice(&sel_blk, ap, ps0, 3, ps1, 3, pst, 3, s);
    mlx_array_free(ap);

    int hsh[3] = {B, S, max_blocks};
    mlx_array zeros_b = mlx_array_new();
    mlx_zeros(&zeros_b, hsh, 3, MLX_BOOL, s);
    mlx_array true_v = mlx_array_new_bool(true);
    mlx_array hits = mlx_array_new();
    mlx_put_along_axis(&hits, zeros_b, sel_blk, true_v, -1, s);
    mlx_array_free(zeros_b);
    mlx_array_free(sel_blk);
    mlx_array_free(true_v);

    mlx_array sel_toks = mlx_array_new();
    mlx_repeat_axis(&sel_toks, hits, compress_ratio, -1, s);
    mlx_array_free(hits);

    int complete_len = max_blocks * compress_ratio;
    if (complete_len < key_len) {
        int rsh[3] = {B, S, key_len - complete_len};
        mlx_array pad_z = mlx_array_new();
        mlx_zeros(&pad_z, rsh, 3, MLX_BOOL, s);
        mlx_array pair[2] = {sel_toks, pad_z};
        mlx_vector_array pv = mlx_vector_array_new_data(pair, 2);
        mlx_array joined = mlx_array_new();
        mlx_concatenate_axis(&joined, pv, -1, s);
        mlx_vector_array_free(pv);
        mlx_array_free(sel_toks);
        mlx_array_free(pad_z);
        sel_toks = joined;
    }

    mlx_array tok_idx = mlx_array_new();
    mlx_arange(&tok_idx, 0.0, (double)key_len, 1.0, MLX_INT32, s);
    int tsh[3] = {1, 1, key_len};
    mlx_array tok_3 = mlx_array_new();
    mlx_reshape(&tok_3, tok_idx, tsh, 3, s);
    mlx_array_free(tok_idx);

    mlx_array qe_3 = mlx_array_new();
    mlx_reshape(&qe_3, q_idx, csh, 3, s);
    mlx_array_free(q_idx);

    mlx_array tail_st = mlx_array_new();
    mlx_multiply(&tail_st, cc_3, cr_arr, s);
    mlx_array_free(cr_arr);

    mlx_array ge_t = mlx_array_new(), lt_q = mlx_array_new(), tail_m = mlx_array_new();
    mlx_greater_equal(&ge_t, tok_3, tail_st, s);
    mlx_less(&lt_q, tok_3, qe_3, s);
    mlx_logical_and(&tail_m, ge_t, lt_q, s);
    mlx_array_free(tok_3);
    mlx_array_free(qe_3);
    mlx_array_free(tail_st);
    mlx_array_free(ge_t);

    mlx_array sparse_or_tail = mlx_array_new();
    mlx_logical_or(&sparse_or_tail, sel_toks, tail_m, s);
    mlx_array_free(sel_toks);
    mlx_array_free(tail_m);

    mlx_array topk_arr = mlx_array_new_int(block_topk);
    mlx_array use_sparse = mlx_array_new();
    mlx_greater(&use_sparse, cc_3, topk_arr, s);
    mlx_array_free(cc_3);
    mlx_array_free(comp_cnt);
    mlx_array_free(topk_arr);

    mlx_array final_3 = mlx_array_new();
    mlx_where(&final_3, use_sparse, sparse_or_tail, lt_q, s);
    mlx_array_free(use_sparse);
    mlx_array_free(sparse_or_tail);
    mlx_array_free(lt_q);

    mlx_array final_4 = mlx_array_new();
    mlx_expand_dims(&final_4, final_3, 1, s);
    mlx_array_free(final_3);

    mlx_array out = mlx_array_new();
    int rc = mlx_fast_scaled_dot_product_attention(&out, q_rot, k_act, v_act, attn_scale, -1, "", final_4, mlx_array_empty, false, s);
    mlx_array_free(final_4);
    if (rc != 0) { mlx_array_free(out); return 0; }
    return from_arr(out);
}

int32_t bmlx_quantize_qlinear(
    uint64_t w_bf16_h, int32_t group_size, int32_t bits,
    uint64_t* out_w, uint64_t* out_s, uint64_t* out_b
) {
    mlx_stream s = bmlx_gpu_stream();
    mlx_vector_array res = mlx_vector_array_new();
    mlx_optional_int gs = { .value = group_size, .has_value = true };
    mlx_optional_int bt = { .value = bits, .has_value = true };
    int rc = mlx_quantize(&res, to_arr(w_bf16_h), gs, bt, "affine", mlx_array_empty, s);
    if (rc != 0) { mlx_vector_array_free(res); return rc; }
    mlx_array wq = mlx_array_new(), sc = mlx_array_new(), bi = mlx_array_new();
    mlx_vector_array_get(&wq, res, 0);
    mlx_vector_array_get(&sc, res, 1);
    mlx_vector_array_get(&bi, res, 2);
    mlx_vector_array_free(res);
    mlx_array arrs[3] = {wq, sc, bi};
    mlx_vector_array ev = mlx_vector_array_new_data(arrs, 3);
    rc = mlx_eval(ev);
    mlx_vector_array_free(ev);
    if (rc != 0) { mlx_array_free(wq); mlx_array_free(sc); mlx_array_free(bi); return rc; }
    *out_w = from_arr(wq);
    *out_s = from_arr(sc);
    *out_b = from_arr(bi);
    return 0;
}

int32_t bmlx_dflash2_ctx_kv_prep_all5(
    uint64_t all_ctx_kv_h,
    uint64_t kn0, uint64_t kn1, uint64_t kn2, uint64_t kn3, uint64_t kn4,
    int32_t off0, int32_t off1, int32_t off2, int32_t off3, int32_t off4,
    uint64_t* out_k0, uint64_t* out_v0,
    uint64_t* out_k1, uint64_t* out_v1,
    uint64_t* out_k2, uint64_t* out_v2,
    uint64_t* out_k3, uint64_t* out_v3,
    uint64_t* out_k4, uint64_t* out_v4
) {
    mlx_stream s = bmlx_gpu_stream();
    ensure_v3_kernels();
    mlx_array inp = to_arr(all_ctx_kv_h);
    const int* sh = mlx_array_shape(inp);
    int B = sh[0], S = sh[1];
    int o_d[5] = {off0, off1, off2, off3, off4};
    int o_sh[1] = {5};
    mlx_array o_arr = mlx_array_new_data(o_d, o_sh, 1, MLX_INT32);

    int kvsh[4] = {B, 2, S, 128};
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    for (int i = 0; i < 10; ++i) mlx_fast_metal_kernel_config_add_output_arg(cfg, kvsh, 4, MLX_BFLOAT16);
    mlx_fast_metal_kernel_config_set_grid(cfg, 20 * 32, S, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1);
    mlx_array ins[7] = {inp, to_arr(kn0), to_arr(kn1), to_arr(kn2), to_arr(kn3), to_arr(kn4), o_arr};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 7);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_df2_ctx_kv5_k, vi, cfg, s);
    mlx_array_free(o_arr);
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return rc; }

    uint64_t* outs[10] = {out_k0, out_v0, out_k1, out_v1, out_k2, out_v2, out_k3, out_v3, out_k4, out_v4};
    for (int i = 0; i < 10; ++i) {
        mlx_array a = mlx_array_new();
        mlx_vector_array_get(&a, vo, i);
        *outs[i] = from_arr(a);
    }
    mlx_vector_array_free(vo);
    return 0;
}

void bmlx_v3_prewarm(void) {
    mlx_stream s = bmlx_gpu_stream();
    ensure_v3_kernels();
    // Pre-compile QSA radix-select shaders for PER=1 (<=4K), PER=2 (<=8K), PER=4 (<=16K) -> ZERO JIT stall!
    int pers[3] = {1, 2, 4};
    for (int i = 0; i < 3; ++i) {
        int per = pers[i];
        int nb = 516;
        int kl = nb * 4 + 1;
        int hs_sh1[4] = {1, 4, 1, nb};
        mlx_array hs1 = mlx_array_new();
        mlx_zeros(&hs1, hs_sh1, 4, MLX_FLOAT32, s);
        int pd1[4] = {nb, 1, 512, 4};
        int psh1[1] = {4};
        mlx_array pa1 = mlx_array_new_data(pd1, psh1, 1, MLX_INT32);
        int tsh[1] = {512 * 4 + 1};
        mlx_fast_metal_kernel_config c1 = mlx_fast_metal_kernel_config_new();
        mlx_fast_metal_kernel_config_add_output_arg(c1, tsh, 1, MLX_INT32);
        mlx_fast_metal_kernel_config_set_grid(c1, 1024, 1, 1);
        mlx_fast_metal_kernel_config_set_thread_group(c1, 1024, 1, 1);
        mlx_fast_metal_kernel_config_add_template_arg_int(c1, "PER", per);
        mlx_array in1[2] = {hs1, pa1};
        mlx_vector_array vi1 = mlx_vector_array_new_data(in1, 2);
        mlx_vector_array vo1 = mlx_vector_array_new();
        mlx_fast_metal_kernel_apply(&vo1, g_qsa_radix_tok_k, vi1, c1, s);
        mlx_eval(vo1);
        mlx_vector_array_free(vi1);
        mlx_vector_array_free(vo1);
        mlx_fast_metal_kernel_config_free(c1);
        mlx_array_free(hs1);
        mlx_array_free(pa1);

        int hs_sh2[4] = {1, 4, 2, nb};
        mlx_array hs2 = mlx_array_new();
        mlx_zeros(&hs2, hs_sh2, 4, MLX_FLOAT32, s);
        int pd2[5] = {kl - 2, 2, nb, kl, 512};
        int psh2[1] = {5};
        mlx_array pa2 = mlx_array_new_data(pd2, psh2, 1, MLX_INT32);
        int msh[4] = {1, 1, 2, kl};
        mlx_fast_metal_kernel_config c2 = mlx_fast_metal_kernel_config_new();
        mlx_fast_metal_kernel_config_add_output_arg(c2, msh, 4, MLX_BOOL);
        mlx_fast_metal_kernel_config_set_grid(c2, 1024, 2, 1);
        mlx_fast_metal_kernel_config_set_thread_group(c2, 1024, 1, 1);
        mlx_fast_metal_kernel_config_add_template_arg_int(c2, "PER", per);
        mlx_array in2[2] = {hs2, pa2};
        mlx_vector_array vi2 = mlx_vector_array_new_data(in2, 2);
        mlx_vector_array vo2 = mlx_vector_array_new();
        mlx_fast_metal_kernel_apply(&vo2, g_qsa_radix_mask_k, vi2, c2, s);
        mlx_eval(vo2);
        mlx_vector_array_free(vi2);
        mlx_vector_array_free(vo2);
        mlx_fast_metal_kernel_config_free(c2);
        mlx_array_free(hs2);
        mlx_array_free(pa2);
    }
}
