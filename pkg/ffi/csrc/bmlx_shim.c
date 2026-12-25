#include "bmlx_shim.h"

#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "mlx/c/mlx.h"

static _Thread_local char g_last_error[1024] = {0};
static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;
static mlx_stream g_gpu_stream = {NULL};

static void bmlx_err_handler(const char* msg, void* data) {
    (void)data;
    if (msg) {
        size_t n = strlen(msg);
        if (n >= sizeof(g_last_error)) n = sizeof(g_last_error) - 1;
        memcpy(g_last_error, msg, n);
        g_last_error[n] = '\0';
    }
}

static void bmlx_do_init(void) {
    mlx_set_error_handler(bmlx_err_handler, NULL, NULL);
    mlx_device gpu = mlx_device_new_type(MLX_GPU, 0);
    mlx_set_default_device(gpu);
    g_gpu_stream = mlx_default_gpu_stream_new();
    mlx_device_free(gpu);
}

int32_t bmlx_init(void) {
    pthread_once(&g_init_once, bmlx_do_init);
    return g_gpu_stream.ctx != NULL ? 0 : -1;
}

uint64_t bmlx_last_error_copy(uint8_t* dst, uint64_t cap) {
    size_t len = strlen(g_last_error);
    if (!dst || cap == 0) return (uint64_t)len;
    size_t n = len < (size_t)cap ? len : (size_t)cap;
    memcpy(dst, g_last_error, n);
    return (uint64_t)n;
}

void bmlx_clear_error(void) {
    g_last_error[0] = '\0';
}

static inline mlx_array to_arr(uint64_t h) {
    mlx_array a;
    a.ctx = (void*)(uintptr_t)h;
    return a;
}

static inline uint64_t from_arr(mlx_array a) {
    return (uint64_t)(uintptr_t)a.ctx;
}

static inline mlx_stream gpu_s(void) {
    bmlx_init();
    return g_gpu_stream;
}

mlx_stream bmlx_gpu_stream(void) {
    return gpu_s();
}

// ---------- Memory & Metal ----------

int32_t bmlx_metal_available(void) {
    bmlx_init();
    bool avail = false;
    if (mlx_metal_is_available(&avail) != 0) return 0;
    return avail ? 1 : 0;
}

uint64_t bmlx_get_active_memory(void) {
    bmlx_init();
    size_t v = 0;
    mlx_get_active_memory(&v);
    return (uint64_t)v;
}

uint64_t bmlx_get_peak_memory(void) {
    bmlx_init();
    size_t v = 0;
    mlx_get_peak_memory(&v);
    return (uint64_t)v;
}

uint64_t bmlx_get_cache_memory(void) {
    bmlx_init();
    size_t v = 0;
    mlx_get_cache_memory(&v);
    return (uint64_t)v;
}

int32_t bmlx_reset_peak_memory(void) {
    bmlx_init();
    return mlx_reset_peak_memory();
}

int32_t bmlx_clear_cache(void) {
    bmlx_init();
    return mlx_clear_cache();
}

int32_t bmlx_set_wired_limit(uint64_t limit_bytes) {
    bmlx_init();
    size_t prev = 0;
    return mlx_set_wired_limit(&prev, (size_t)limit_bytes);
}

int32_t bmlx_set_cache_limit(uint64_t limit_bytes) {
    bmlx_init();
    size_t prev = 0;
    return mlx_set_cache_limit(&prev, (size_t)limit_bytes);
}

int32_t bmlx_set_memory_limit(uint64_t limit_bytes) {
    bmlx_init();
    size_t prev = 0;
    return mlx_set_memory_limit(&prev, (size_t)limit_bytes);
}

int32_t bmlx_synchronize(void) {
    return mlx_synchronize(gpu_s());
}

// ---------- Tensor handle lifecycle ----------

uint64_t bmlx_array_retain(uint64_t h) {
    if (h == 0) return 0;
    mlx_array dst = mlx_array_new();
    if (mlx_array_set(&dst, to_arr(h)) != 0) {
        mlx_array_free(dst);
        return 0;
    }
    return from_arr(dst);
}

void bmlx_array_free(uint64_t h) {
    if (h != 0) {
        mlx_array_free(to_arr(h));
    }
}

uint64_t bmlx_array_ndim(uint64_t h) {
    if (h == 0) return 0;
    return (uint64_t)mlx_array_ndim(to_arr(h));
}

int32_t bmlx_array_dim(uint64_t h, int32_t axis) {
    if (h == 0) return 0;
    size_t nd = mlx_array_ndim(to_arr(h));
    int32_t ax = axis < 0 ? (int32_t)nd + axis : axis;
    if (ax < 0 || (size_t)ax >= nd) return 0;
    const int* sh = mlx_array_shape(to_arr(h));
    return sh ? (int32_t)sh[ax] : 0;
}

int32_t bmlx_array_dtype(uint64_t h) {
    if (h == 0) return -1;
    return (int32_t)mlx_array_dtype(to_arr(h));
}

uint64_t bmlx_array_size(uint64_t h) {
    if (h == 0) return 0;
    return (uint64_t)mlx_array_size(to_arr(h));
}

uint64_t bmlx_array_nbytes(uint64_t h) {
    if (h == 0) return 0;
    return (uint64_t)mlx_array_nbytes(to_arr(h));
}

// ---------- Constructors & host transfer ----------

uint64_t bmlx_scalar_f32(float val) {
    bmlx_init();
    return from_arr(mlx_array_new_float32(val));
}

uint64_t bmlx_scalar_i32(int32_t val) {
    bmlx_init();
    return from_arr(mlx_array_new_int(val));
}

uint64_t bmlx_scalar_bf16_from_f32(float val) {
    mlx_array f = mlx_array_new_float32(val);
    mlx_array res = mlx_array_new();
    int rc = mlx_astype(&res, f, MLX_BFLOAT16, gpu_s());
    mlx_array_free(f);
    if (rc != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_from_f32(const float* data, const int32_t* shape, uint64_t ndim) {
    bmlx_init();
    return from_arr(mlx_array_new_data(data, (const int*)shape, (int)ndim, MLX_FLOAT32));
}

uint64_t bmlx_from_i32(const int32_t* data, const int32_t* shape, uint64_t ndim) {
    bmlx_init();
    return from_arr(mlx_array_new_data(data, (const int*)shape, (int)ndim, MLX_INT32));
}

uint64_t bmlx_from_u32(const uint32_t* data, const int32_t* shape, uint64_t ndim) {
    bmlx_init();
    return from_arr(mlx_array_new_data(data, (const int*)shape, (int)ndim, MLX_UINT32));
}

uint64_t bmlx_from_u16_bf16(const uint16_t* data, const int32_t* shape, uint64_t ndim) {
    bmlx_init();
    return from_arr(mlx_array_new_data(data, (const int*)shape, (int)ndim, MLX_BFLOAT16));
}

uint64_t bmlx_zeros(const int32_t* shape, uint64_t ndim, int32_t dtype) {
    mlx_array res = mlx_array_new();
    if (mlx_zeros(&res, (const int*)shape, (size_t)ndim, (mlx_dtype)dtype, gpu_s()) != 0) {
        mlx_array_free(res);
        return 0;
    }
    return from_arr(res);
}

uint64_t bmlx_ones(const int32_t* shape, uint64_t ndim, int32_t dtype) {
    mlx_array res = mlx_array_new();
    if (mlx_ones(&res, (const int*)shape, (size_t)ndim, (mlx_dtype)dtype, gpu_s()) != 0) {
        mlx_array_free(res);
        return 0;
    }
    return from_arr(res);
}

uint64_t bmlx_arange_i32(int32_t start, int32_t stop, int32_t step) {
    mlx_array res = mlx_array_new();
    if (mlx_arange(&res, (double)start, (double)stop, (double)step, MLX_INT32, gpu_s()) != 0) {
        mlx_array_free(res);
        return 0;
    }
    return from_arr(res);
}

int32_t bmlx_eval_batch(const uint64_t* handles, uint64_t count) {
    if (!handles || count == 0) return 0;
    bmlx_init();
    mlx_array stack_arr[64];
    mlx_array* arrs = count <= 64 ? stack_arr : (mlx_array*)malloc(sizeof(mlx_array) * count);
    if (!arrs) return -1;
    for (uint64_t i = 0; i < count; ++i) arrs[i] = to_arr(handles[i]);
    mlx_vector_array vec = mlx_vector_array_new_data(arrs, (size_t)count);
    int rc = mlx_eval(vec);
    mlx_vector_array_free(vec);
    if (arrs != stack_arr) free(arrs);
    return rc;
}

int32_t bmlx_async_eval_batch(const uint64_t* handles, uint64_t count) {
    if (!handles || count == 0) return 0;
    bmlx_init();
    mlx_array stack_arr[64];
    mlx_array* arrs = count <= 64 ? stack_arr : (mlx_array*)malloc(sizeof(mlx_array) * count);
    if (!arrs) return -1;
    for (uint64_t i = 0; i < count; ++i) arrs[i] = to_arr(handles[i]);
    mlx_vector_array vec = mlx_vector_array_new_data(arrs, (size_t)count);
    int rc = mlx_async_eval(vec);
    mlx_vector_array_free(vec);
    if (arrs != stack_arr) free(arrs);
    return rc;
}

int32_t bmlx_item_i32(uint64_t h, int32_t* out_val) {
    if (h == 0 || !out_val) return -1;
    mlx_array a = to_arr(h);
    mlx_array ev = mlx_array_new();
    if (mlx_array_dtype(a) != MLX_INT32) {
        if (mlx_astype(&ev, a, MLX_INT32, gpu_s()) != 0) { mlx_array_free(ev); return -1; }
        mlx_vector_array v = mlx_vector_array_new_value(ev);
        int rc = mlx_eval(v);
        mlx_vector_array_free(v);
        if (rc != 0) { mlx_array_free(ev); return rc; }
        rc = mlx_array_item_int32(out_val, ev);
        mlx_array_free(ev);
        return rc;
    }
    mlx_array_free(ev);
    mlx_vector_array v = mlx_vector_array_new_value(a);
    int rc = mlx_eval(v);
    mlx_vector_array_free(v);
    if (rc != 0) return rc;
    return mlx_array_item_int32(out_val, a);
}

int32_t bmlx_item_f32(uint64_t h, float* out_val) {
    if (h == 0 || !out_val) return -1;
    mlx_array a = to_arr(h);
    if (mlx_array_dtype(a) != MLX_FLOAT32) {
        mlx_array ev = mlx_array_new();
        if (mlx_astype(&ev, a, MLX_FLOAT32, gpu_s()) != 0) { mlx_array_free(ev); return -1; }
        mlx_vector_array v = mlx_vector_array_new_value(ev);
        int rc = mlx_eval(v);
        mlx_vector_array_free(v);
        if (rc != 0) { mlx_array_free(ev); return rc; }
        rc = mlx_array_item_float32(out_val, ev);
        mlx_array_free(ev);
        return rc;
    }
    mlx_vector_array v = mlx_vector_array_new_value(a);
    int rc = mlx_eval(v);
    mlx_vector_array_free(v);
    if (rc != 0) return rc;
    return mlx_array_item_float32(out_val, a);
}

int32_t bmlx_copy_f32(uint64_t h, float* dst, uint64_t count) {
    if (h == 0 || !dst) return -1;
    mlx_array a = to_arr(h);
    mlx_array c = mlx_array_new();
    bool owned = false;
    if (mlx_array_dtype(a) != MLX_FLOAT32) {
        if (mlx_astype(&c, a, MLX_FLOAT32, gpu_s()) != 0) { mlx_array_free(c); return -1; }
        owned = true;
    } else {
        mlx_array_free(c);
        c = a;
    }
    mlx_array cont = mlx_array_new();
    if (mlx_contiguous(&cont, c, false, gpu_s()) != 0) {
        mlx_array_free(cont);
        if (owned) mlx_array_free(c);
        return -1;
    }
    if (owned) mlx_array_free(c);
    mlx_vector_array v = mlx_vector_array_new_value(cont);
    int rc = mlx_eval(v);
    mlx_vector_array_free(v);
    if (rc == 0) {
        size_t sz = mlx_array_size(cont);
        size_t n = sz < (size_t)count ? sz : (size_t)count;
        const float* ptr = mlx_array_data_float32(cont);
        if (ptr) memcpy(dst, ptr, n * sizeof(float));
        else rc = -1;
    }
    mlx_array_free(cont);
    return rc;
}

int32_t bmlx_copy_i32(uint64_t h, int32_t* dst, uint64_t count) {
    if (h == 0 || !dst) return -1;
    mlx_array a = to_arr(h);
    mlx_array c = mlx_array_new();
    bool owned = false;
    if (mlx_array_dtype(a) != MLX_INT32) {
        if (mlx_astype(&c, a, MLX_INT32, gpu_s()) != 0) { mlx_array_free(c); return -1; }
        owned = true;
    } else {
        mlx_array_free(c);
        c = a;
    }
    mlx_array cont = mlx_array_new();
    if (mlx_contiguous(&cont, c, false, gpu_s()) != 0) {
        mlx_array_free(cont);
        if (owned) mlx_array_free(c);
        return -1;
    }
    if (owned) mlx_array_free(c);
    mlx_vector_array v = mlx_vector_array_new_value(cont);
    int rc = mlx_eval(v);
    mlx_vector_array_free(v);
    if (rc == 0) {
        size_t sz = mlx_array_size(cont);
        size_t n = sz < (size_t)count ? sz : (size_t)count;
        const int32_t* ptr = mlx_array_data_int32(cont);
        if (ptr) memcpy(dst, ptr, n * sizeof(int32_t));
        else rc = -1;
    }
    mlx_array_free(cont);
    return rc;
}

int32_t bmlx_copy_i64(uint64_t h, int64_t* dst, uint64_t count) {
    if (h == 0 || !dst) return -1;
    mlx_array a = to_arr(h);
    mlx_array c = mlx_array_new();
    bool owned = false;
    if (mlx_array_dtype(a) != MLX_INT64) {
        if (mlx_astype(&c, a, MLX_INT64, gpu_s()) != 0) { mlx_array_free(c); return -1; }
        owned = true;
    } else {
        mlx_array_free(c);
        c = a;
    }
    mlx_array cont = mlx_array_new();
    if (mlx_contiguous(&cont, c, false, gpu_s()) != 0) {
        mlx_array_free(cont);
        if (owned) mlx_array_free(c);
        return -1;
    }
    if (owned) mlx_array_free(c);
    mlx_vector_array v = mlx_vector_array_new_value(cont);
    int rc = mlx_eval(v);
    mlx_vector_array_free(v);
    if (rc == 0) {
        size_t sz = mlx_array_size(cont);
        size_t n = sz < (size_t)count ? sz : (size_t)count;
        const int64_t* ptr = mlx_array_data_int64(cont);
        if (ptr) memcpy(dst, ptr, n * sizeof(int64_t));
        else rc = -1;
    }
    mlx_array_free(cont);
    return rc;
}

// ---------- Safetensors ----------

uint64_t bmlx_load_safetensors(const char* path) {
    if (!path) return 0;
    bmlx_init();
    mlx_stream cpu_s = mlx_default_cpu_stream_new();
    mlx_map_string_to_array tensors = mlx_map_string_to_array_new();
    mlx_map_string_to_string meta = mlx_map_string_to_string_new();
    int rc = mlx_load_safetensors(&tensors, &meta, path, cpu_s);
    mlx_stream_free(cpu_s);
    mlx_map_string_to_string_free(meta);
    if (rc != 0) {
        mlx_map_string_to_array_free(tensors);
        return 0;
    }
    return (uint64_t)(uintptr_t)tensors.ctx;
}

uint64_t bmlx_map_get(uint64_t map_h, const char* key) {
    if (map_h == 0 || !key) return 0;
    mlx_map_string_to_array m = { .ctx = (void*)(uintptr_t)map_h };
    mlx_array out = mlx_array_new();
    if (mlx_map_string_to_array_get(&out, m, key) != 0) {
        mlx_array_free(out);
        return 0;
    }
    return from_arr(out);
}

void bmlx_map_free(uint64_t map_h) {
    if (map_h != 0) {
        mlx_map_string_to_array m = { .ctx = (void*)(uintptr_t)map_h };
        mlx_map_string_to_array_free(m);
    }
}

// ---------- Ops ----------

#define UNARY_OP(name, fn) \
uint64_t name(uint64_t a) { \
    mlx_array res = mlx_array_new(); \
    if (fn(&res, to_arr(a), gpu_s()) != 0) { mlx_array_free(res); return 0; } \
    return from_arr(res); \
}

#define BINARY_OP(name, fn) \
uint64_t name(uint64_t a, uint64_t b) { \
    mlx_array res = mlx_array_new(); \
    if (fn(&res, to_arr(a), to_arr(b), gpu_s()) != 0) { mlx_array_free(res); return 0; } \
    return from_arr(res); \
}

UNARY_OP(bmlx_abs, mlx_abs)
UNARY_OP(bmlx_sign, mlx_sign)
UNARY_OP(bmlx_sqrt, mlx_sqrt)
UNARY_OP(bmlx_rsqrt, mlx_rsqrt)
UNARY_OP(bmlx_exp, mlx_exp)
UNARY_OP(bmlx_log1p, mlx_log1p)
UNARY_OP(bmlx_sigmoid, mlx_sigmoid)

BINARY_OP(bmlx_add, mlx_add)
BINARY_OP(bmlx_sub, mlx_subtract)
BINARY_OP(bmlx_mul, mlx_multiply)
BINARY_OP(bmlx_div, mlx_divide)
BINARY_OP(bmlx_maximum, mlx_maximum)
BINARY_OP(bmlx_matmul, mlx_matmul)
BINARY_OP(bmlx_less, mlx_less)
BINARY_OP(bmlx_greater_equal, mlx_greater_equal)
BINARY_OP(bmlx_logical_and, mlx_logical_and)
BINARY_OP(bmlx_logical_or, mlx_logical_or)

uint64_t bmlx_astype(uint64_t a, int32_t dtype) {
    mlx_array res = mlx_array_new();
    if (mlx_astype(&res, to_arr(a), (mlx_dtype)dtype, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_contiguous(uint64_t a) {
    mlx_array res = mlx_array_new();
    if (mlx_contiguous(&res, to_arr(a), false, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_reshape(uint64_t a, const int32_t* shape, uint64_t ndim) {
    mlx_array res = mlx_array_new();
    if (mlx_reshape(&res, to_arr(a), (const int*)shape, (size_t)ndim, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_transpose(uint64_t a, const int32_t* axes, uint64_t ndim) {
    mlx_array res = mlx_array_new();
    if (mlx_transpose_axes(&res, to_arr(a), (const int*)axes, (size_t)ndim, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_tile(uint64_t a, const int32_t* reps, uint64_t ndim) {
    mlx_array res = mlx_array_new();
    if (mlx_tile(&res, to_arr(a), (const int*)reps, (size_t)ndim, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_expand_dims(uint64_t a, int32_t axis) {
    mlx_array res = mlx_array_new();
    if (mlx_expand_dims(&res, to_arr(a), axis, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_squeeze_axis(uint64_t a, int32_t axis) {
    mlx_array res = mlx_array_new();
    if (mlx_squeeze_axis(&res, to_arr(a), axis, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_repeat_axis(uint64_t a, int32_t repeats, int32_t axis) {
    mlx_array res = mlx_array_new();
    if (mlx_repeat_axis(&res, to_arr(a), repeats, axis, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_slice(uint64_t a, const int32_t* start, const int32_t* stop, const int32_t* strides, uint64_t ndim) {
    mlx_array res = mlx_array_new();
    if (mlx_slice(&res, to_arr(a), (const int*)start, (size_t)ndim, (const int*)stop, (size_t)ndim, (const int*)strides, (size_t)ndim, gpu_s()) != 0) {
        mlx_array_free(res);
        return 0;
    }
    return from_arr(res);
}

uint64_t bmlx_slice_update(uint64_t src, uint64_t upd, const int32_t* start, const int32_t* stop, const int32_t* strides, uint64_t ndim) {
    mlx_array res = mlx_array_new();
    if (mlx_slice_update(&res, to_arr(src), to_arr(upd), (const int*)start, (size_t)ndim, (const int*)stop, (size_t)ndim, (const int*)strides, (size_t)ndim, gpu_s()) != 0) {
        mlx_array_free(res);
        return 0;
    }
    return from_arr(res);
}

uint64_t bmlx_concat_axis(const uint64_t* handles, uint64_t count, int32_t axis) {
    if (!handles || count == 0) return 0;
    mlx_array stack_arr[32];
    mlx_array* arrs = count <= 32 ? stack_arr : (mlx_array*)malloc(sizeof(mlx_array) * count);
    if (!arrs) return 0;
    for (uint64_t i = 0; i < count; ++i) arrs[i] = to_arr(handles[i]);
    mlx_vector_array vec = mlx_vector_array_new_data(arrs, (size_t)count);
    mlx_array res = mlx_array_new();
    int rc = mlx_concatenate_axis(&res, vec, axis, gpu_s());
    mlx_vector_array_free(vec);
    if (arrs != stack_arr) free(arrs);
    if (rc != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_take_axis(uint64_t a, uint64_t indices, int32_t axis) {
    mlx_array res = mlx_array_new();
    if (mlx_take_axis(&res, to_arr(a), to_arr(indices), axis, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_take_along_axis(uint64_t a, uint64_t indices, int32_t axis) {
    mlx_array res = mlx_array_new();
    if (mlx_take_along_axis(&res, to_arr(a), to_arr(indices), axis, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_put_along_axis(uint64_t a, uint64_t indices, uint64_t values, int32_t axis) {
    mlx_array res = mlx_array_new();
    if (mlx_put_along_axis(&res, to_arr(a), to_arr(indices), to_arr(values), axis, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_mul_scalar_f32(uint64_t a, float s) {
    mlx_dtype dt = mlx_array_dtype(to_arr(a));
    mlx_array sc = mlx_array_new_float32(s);
    mlx_array sc_cast = mlx_array_new();
    bool cast = (dt == MLX_BFLOAT16 || dt == MLX_FLOAT16);
    if (cast) {
        mlx_astype(&sc_cast, sc, dt, gpu_s());
        mlx_array_free(sc);
        sc = sc_cast;
    } else {
        mlx_array_free(sc_cast);
    }
    mlx_array res = mlx_array_new();
    int rc = mlx_multiply(&res, to_arr(a), sc, gpu_s());
    mlx_array_free(sc);
    if (rc != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_add_scalar_f32(uint64_t a, float s) {
    mlx_dtype dt = mlx_array_dtype(to_arr(a));
    mlx_array sc = mlx_array_new_float32(s);
    mlx_array sc_cast = mlx_array_new();
    bool cast = (dt == MLX_BFLOAT16 || dt == MLX_FLOAT16);
    if (cast) {
        mlx_astype(&sc_cast, sc, dt, gpu_s());
        mlx_array_free(sc);
        sc = sc_cast;
    } else {
        mlx_array_free(sc_cast);
    }
    mlx_array res = mlx_array_new();
    int rc = mlx_add(&res, to_arr(a), sc, gpu_s());
    mlx_array_free(sc);
    if (rc != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_maximum_scalar_f32(uint64_t a, float s) {
    mlx_dtype dt = mlx_array_dtype(to_arr(a));
    mlx_array sc = mlx_array_new_float32(s);
    mlx_array sc_cast = mlx_array_new();
    bool cast = (dt == MLX_BFLOAT16 || dt == MLX_FLOAT16);
    if (cast) {
        mlx_astype(&sc_cast, sc, dt, gpu_s());
        mlx_array_free(sc);
        sc = sc_cast;
    } else {
        mlx_array_free(sc_cast);
    }
    mlx_array res = mlx_array_new();
    int rc = mlx_maximum(&res, to_arr(a), sc, gpu_s());
    mlx_array_free(sc);
    if (rc != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_silu(uint64_t a) {
    mlx_array sig = mlx_array_new();
    if (mlx_sigmoid(&sig, to_arr(a), gpu_s()) != 0) { mlx_array_free(sig); return 0; }
    mlx_array res = mlx_array_new();
    int rc = mlx_multiply(&res, to_arr(a), sig, gpu_s());
    mlx_array_free(sig);
    if (rc != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_softplus(uint64_t a) {
    // logaddexp(a, 0.0)
    mlx_array zero = mlx_array_new_float32(0.0f);
    mlx_dtype dt = mlx_array_dtype(to_arr(a));
    if (dt == MLX_BFLOAT16 || dt == MLX_FLOAT16) {
        mlx_array z2 = mlx_array_new();
        mlx_astype(&z2, zero, dt, gpu_s());
        mlx_array_free(zero);
        zero = z2;
    }
    mlx_array res = mlx_array_new();
    int rc = mlx_logaddexp(&res, to_arr(a), zero, gpu_s());
    mlx_array_free(zero);
    if (rc != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_where(uint64_t cond, uint64_t x, uint64_t y) {
    mlx_array res = mlx_array_new();
    if (mlx_where(&res, to_arr(cond), to_arr(x), to_arr(y), gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_sum_axis(uint64_t a, int32_t axis, int32_t keepdims) {
    mlx_array res = mlx_array_new();
    if (mlx_sum_axis(&res, to_arr(a), axis, keepdims != 0, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_mean_axis(uint64_t a, int32_t axis, int32_t keepdims) {
    mlx_array res = mlx_array_new();
    if (mlx_mean_axis(&res, to_arr(a), axis, keepdims != 0, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_softmax_axis(uint64_t a, int32_t axis, int32_t precise) {
    mlx_array res = mlx_array_new();
    if (mlx_softmax_axis(&res, to_arr(a), axis, precise != 0, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_argpartition_axis(uint64_t a, int32_t kth, int32_t axis) {
    mlx_array res = mlx_array_new();
    if (mlx_argpartition_axis(&res, to_arr(a), kth, axis, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_argmax_axis(uint64_t a, int32_t axis, int32_t keepdims) {
    mlx_array res = mlx_array_new();
    if (mlx_argmax_axis(&res, to_arr(a), axis, keepdims != 0, gpu_s()) != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_qmm(uint64_t x, uint64_t w, uint64_t scales, uint64_t biases, int32_t group_size, int32_t bits) {
    mlx_array res = mlx_array_new();
    mlx_optional_int gs = { .value = group_size, .has_value = true };
    mlx_optional_int bt = { .value = bits, .has_value = true };
    int rc = mlx_quantized_matmul(
        &res, to_arr(x), to_arr(w), to_arr(scales),
        biases ? to_arr(biases) : mlx_array_empty,
        true, gs, bt, "affine", gpu_s()
    );
    if (rc != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_gather_qmm(
    uint64_t x, uint64_t w, uint64_t scales, uint64_t biases,
    uint64_t rhs_indices, int32_t group_size, int32_t bits, int32_t sorted_indices
) {
    mlx_array res = mlx_array_new();
    mlx_optional_int gs = { .value = group_size, .has_value = true };
    mlx_optional_int bt = { .value = bits, .has_value = true };
    int rc = mlx_gather_qmm(
        &res, to_arr(x), to_arr(w), to_arr(scales),
        biases ? to_arr(biases) : mlx_array_empty,
        mlx_array_empty,
        rhs_indices ? to_arr(rhs_indices) : mlx_array_empty,
        true, gs, bt, "affine", mlx_array_empty,
        sorted_indices != 0, gpu_s()
    );
    if (rc != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_dequantize(uint64_t w, uint64_t scales, uint64_t biases, int32_t group_size, int32_t bits, int32_t dtype) {
    mlx_array res = mlx_array_new();
    mlx_optional_int gs = { .value = group_size, .has_value = true };
    mlx_optional_int bt = { .value = bits, .has_value = true };
    mlx_optional_dtype dt = { .value = (mlx_dtype)dtype, .has_value = dtype >= 0 };
    int rc = mlx_dequantize(
        &res, to_arr(w), to_arr(scales),
        biases ? to_arr(biases) : mlx_array_empty,
        gs, bt, "affine", mlx_array_empty, dt, gpu_s()
    );
    if (rc != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_conv1d(uint64_t input, uint64_t weight, int32_t stride, int32_t padding, int32_t dilation, int32_t groups) {
    mlx_array res = mlx_array_new();
    int rc = mlx_conv1d(&res, to_arr(input), to_arr(weight), stride, padding, dilation, groups, gpu_s());
    if (rc != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_fast_rms_norm(uint64_t x, uint64_t weight_or_0, float eps) {
    mlx_array res = mlx_array_new();
    int rc = mlx_fast_rms_norm(&res, to_arr(x), weight_or_0 ? to_arr(weight_or_0) : mlx_array_empty, eps, gpu_s());
    if (rc != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_fast_rope(uint64_t x, int32_t dims, int32_t traditional, float base, float scale, int32_t offset) {
    mlx_array res = mlx_array_new();
    mlx_optional_float b = { .value = base, .has_value = true };
    int rc = mlx_fast_rope(&res, to_arr(x), dims, traditional != 0, b, scale, offset, mlx_array_empty, gpu_s());
    if (rc != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_fast_rope_dynamic(uint64_t x, int32_t dims, int32_t traditional, float base, float scale, uint64_t offset_arr) {
    mlx_array res = mlx_array_new();
    mlx_optional_float b = { .value = base, .has_value = true };
    int rc = mlx_fast_rope_dynamic(&res, to_arr(x), dims, traditional != 0, b, scale, to_arr(offset_arr), mlx_array_empty, gpu_s());
    if (rc != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

uint64_t bmlx_fast_sdpa(uint64_t q, uint64_t k, uint64_t v, float scale, const char* mask_mode, uint64_t mask_arr_or_0) {
    mlx_array res = mlx_array_new();
    int rc = mlx_fast_scaled_dot_product_attention(
        &res, to_arr(q), to_arr(k), to_arr(v),
        scale, -1,
        mask_mode ? mask_mode : "",
        mask_arr_or_0 ? to_arr(mask_arr_or_0) : mlx_array_empty,
        mlx_array_empty, false, gpu_s()
    );
    if (rc != 0) { mlx_array_free(res); return 0; }
    return from_arr(res);
}

int32_t bmlx_fast_gated_delta_update(
    uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta,
    uint64_t state_or_0, uint64_t mask_or_0,
    uint64_t* out_y, uint64_t* out_state
) {
    mlx_vector_array res = mlx_vector_array_new();
    int rc = mlx_fast_gated_delta_update(
        &res, to_arr(q), to_arr(k), to_arr(v), to_arr(g), to_arr(beta),
        state_or_0 ? to_arr(state_or_0) : mlx_array_empty,
        mask_or_0 ? to_arr(mask_or_0) : mlx_array_empty,
        gpu_s()
    );
    if (rc != 0) {
        mlx_vector_array_free(res);
        return rc;
    }
    mlx_array y = mlx_array_new();
    mlx_array st = mlx_array_new();
    mlx_vector_array_get(&y, res, 0);
    mlx_vector_array_get(&st, res, 1);
    mlx_vector_array_free(res);
    *out_y = from_arr(y);
    *out_state = from_arr(st);
    return 0;
}

// ---------- Fused Metal kernels for Qwen4 hot paths ----------

static mlx_fast_metal_kernel g_gdn_decay_k = {NULL};
static mlx_fast_metal_kernel g_l2_norm_k = {NULL};
static mlx_fast_metal_kernel g_grouped_rmsnorm_k = {NULL};
static mlx_fast_metal_kernel g_hc_mix_mean_k = {NULL};
static mlx_fast_metal_kernel g_hc_inject_raw_k = {NULL};
static mlx_fast_metal_kernel g_rmsnorm_gated_k = {NULL};

static void ensure_qwen4_fused_kernels(void) {
    if (g_gdn_decay_k.ctx != NULL) return;
    {
        static const char* src =
            "uint idx = thread_position_in_grid.x;\n"
            "uint h = idx % H;\n"
            "float al = static_cast<float>(a_log[h]);\n"
            "float av = static_cast<float>(a[idx]) + static_cast<float>(dt_bias[h]);\n"
            "float sp = av > 20.0f ? av : (av < -20.0f ? metal::exp(av) : metal::log(1.0f + metal::exp(av)));\n"
            "g[idx] = metal::exp(-metal::exp(al) * sp);\n";
        const char* ins[3] = {"a_log", "a", "dt_bias"};
        const char* outs[1] = {"g"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 3);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_gdn_decay_k = mlx_fast_metal_kernel_new("bmlx_qwen4_gdn_decay", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // 32 threads per row of size D=128 (4 elems/thread), simd_sum reduction
        static const char* src =
            "uint row = threadgroup_position_in_grid.x;\n"
            "uint lid = thread_index_in_simdgroup;\n"
            "constexpr int ELEMS = D / 32;\n"
            "auto src = x + (size_t)row * D;\n"
            "device T* dst = y + (size_t)row * D;\n"
            "float vals[ELEMS];\n"
            "float ss = 0.0f;\n"
            "for (int i = 0; i < ELEMS; ++i) {\n"
            "  float v = static_cast<float>(src[lid * ELEMS + i]);\n"
            "  vals[i] = v;\n"
            "  ss += v * v;\n"
            "}\n"
            "ss = simd_sum(ss);\n"
            "float inv = metal::rsqrt(ss + 1e-6f) * scale;\n"
            "for (int i = 0; i < ELEMS; ++i) {\n"
            "  dst[lid * ELEMS + i] = static_cast<T>(vals[i] * inv);\n"
            "}\n";
        const char* ins[2] = {"x", "scale"};
        const char* outs[1] = {"y"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 2);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_l2_norm_k = mlx_fast_metal_kernel_new("bmlx_qwen4_l2_norm", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Grouped RMSNorm: 128 threads (4 simdgroups) per (row, group) of size GSIZE=2048
        static const char* src =
            "uint row = threadgroup_position_in_grid.y;\n"
            "uint grp = threadgroup_position_in_grid.x;\n"
            "uint tid = thread_position_in_threadgroup.x;\n"
            "uint sid = simdgroup_index_in_threadgroup;\n"
            "uint lid = thread_index_in_simdgroup;\n"
            "threadgroup float partial[4];\n"
            "auto src = x + ((size_t)row * GROUPS + grp) * GSIZE;\n"
            "auto sc = scale + (size_t)grp * GSIZE;\n"
            "device T* dst = y + ((size_t)row * GROUPS + grp) * GSIZE;\n"
            "float ss = 0.0f;\n"
            "for (uint i = tid; i < GSIZE; i += 128) {\n"
            "  float v = static_cast<float>(src[i]);\n"
            "  ss += v * v;\n"
            "}\n"
            "ss = simd_sum(ss);\n"
            "if (lid == 0) partial[sid] = ss;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float total = partial[0] + partial[1] + partial[2] + partial[3];\n"
            "float inv = metal::rsqrt(total / float(GSIZE) + 1e-6f);\n"
            "for (uint i = tid; i < GSIZE; i += 128) {\n"
            "  float v = static_cast<float>(src[i]) * inv * sc[i];\n"
            "  dst[i] = static_cast<T>(v);\n"
            "}\n";
        const char* ins[2] = {"x", "scale"};
        const char* outs[1] = {"y"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 2);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_grouped_rmsnorm_k = mlx_fast_metal_kernel_new("bmlx_qwen4_grouped_rmsnorm", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Fused HC mix mean: out[row, d] = mean_{g in 0..HC} (sigmoid(mix_up[row, g, d]) * normed[row, g, d])
        static const char* src =
            "uint d = thread_position_in_grid.x;\n"
            "uint row = thread_position_in_grid.y;\n"
            "if (d >= D) return;\n"
            "auto mp = mix_up + (size_t)row * HC * D + d;\n"
            "auto np = normed + (size_t)row * HC * D + d;\n"
            "float acc = 0.0f;\n"
            "for (int g = 0; g < HC; ++g) {\n"
            "  float m = static_cast<float>(mp[(size_t)g * D]);\n"
            "  float s = 1.0f / (1.0f + metal::exp(-m));\n"
            "  acc += s * static_cast<float>(np[(size_t)g * D]);\n"
            "}\n"
            "out[(size_t)row * D + d] = static_cast<T>(acc * (1.0f / float(HC)));\n";
        const char* ins[2] = {"mix_up", "normed"};
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 2);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_hc_mix_mean_k = mlx_fast_metal_kernel_new("bmlx_qwen4_hc_mix_mean", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Fused HC inject from raw block_inject logits:
        // out[row, g, d] = hyper[row, g, d] + branch[row, d] * (2.0 * sigmoid(raw_inj[row, g] / HC))
        static const char* src =
            "uint d = thread_position_in_grid.x;\n"
            "uint row = thread_position_in_grid.y;\n"
            "if (d >= D) return;\n"
            "float br = static_cast<float>(branch[(size_t)row * D + d]);\n"
            "auto hp = hyper + (size_t)row * HC * D + d;\n"
            "auto ip = raw_inj + (size_t)row * HC;\n"
            "device T* op = out + (size_t)row * HC * D + d;\n"
            "for (int g = 0; g < HC; ++g) {\n"
            "  float x = static_cast<float>(ip[g]) * (1.0f / float(HC));\n"
            "  float w = 2.0f / (1.0f + metal::exp(-x));\n"
            "  op[(size_t)g * D] = static_cast<T>(static_cast<float>(hp[(size_t)g * D]) + br * w);\n"
            "}\n";
        const char* ins[3] = {"hyper", "branch", "raw_inj"};
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 3);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_hc_inject_raw_k = mlx_fast_metal_kernel_new("bmlx_qwen4_hc_inject_raw", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Fused Qwen4ExpRMSNormGated: 32 threads per head row of size D=128
        static const char* src =
            "uint row = threadgroup_position_in_grid.x;\n"
            "uint lid = thread_index_in_simdgroup;\n"
            "constexpr int ELEMS = D / 32;\n"
            "auto yp = y + (size_t)row * D;\n"
            "auto zp = z + (size_t)row * D;\n"
            "device T* op = out + (size_t)row * D;\n"
            "float yv[ELEMS];\n"
            "float ss = 0.0f;\n"
            "for (int i = 0; i < ELEMS; ++i) {\n"
            "  float v = static_cast<float>(yp[lid * ELEMS + i]);\n"
            "  yv[i] = v;\n"
            "  ss += v * v;\n"
            "}\n"
            "ss = simd_sum(ss);\n"
            "float inv = metal::rsqrt(ss / float(D) + 1e-6f);\n"
            "for (int i = 0; i < ELEMS; ++i) {\n"
            "  uint c = lid * ELEMS + i;\n"
            "  float w = static_cast<float>(weight[c]);\n"
            "  float zv = static_cast<float>(zp[c]);\n"
            "  float gate = 1.0f / (1.0f + metal::exp(-zv));\n"
            "  op[c] = static_cast<T>(yv[i] * inv * w * gate);\n"
            "}\n";
        const char* ins[3] = {"y", "z", "weight"};
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 3);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_rmsnorm_gated_k = mlx_fast_metal_kernel_new("bmlx_qwen4_rmsnorm_gated", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
}

uint64_t bmlx_qwen4_gdn_decay(uint64_t a_log_h, uint64_t a_h, uint64_t dt_bias_h) {
    bmlx_init();
    ensure_qwen4_fused_kernels();
    mlx_array a = to_arr(a_h);
    const int* ash = mlx_array_shape(a);
    int B = ash[0], S = ash[1], H = ash[2];
    int total = B * S * H;

    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    int osh[3] = {B, S, H};
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, MLX_FLOAT32);
    mlx_fast_metal_kernel_config_set_grid(cfg, total, 1, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, total < 256 ? total : 256, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", H);

    mlx_array ins[3] = {to_arr(a_log_h), a, to_arr(dt_bias_h)};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 3);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_gdn_decay_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

uint64_t bmlx_qwen4_l2_norm_qk(uint64_t x_h, float scale) {
    bmlx_init();
    ensure_qwen4_fused_kernels();
    mlx_array x = to_arr(x_h);
    mlx_dtype dt = mlx_array_dtype(x);
    size_t nd = mlx_array_ndim(x);
    const int* xsh = mlx_array_shape(x);
    int D = xsh[nd - 1];
    int rows = (int)(mlx_array_size(x) / (size_t)D);

    mlx_array sc = mlx_array_new_float32(scale);
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, xsh, nd, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, rows * 32, 1, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", D);

    mlx_array ins[2] = {x, sc};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 2);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_l2_norm_k, vi, cfg, gpu_s());
    mlx_array_free(sc);
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

uint64_t bmlx_qwen4_grouped_rmsnorm(uint64_t x_h, uint64_t scale_f32_h, int32_t groups, int32_t group_size, float eps) {
    (void)eps;
    bmlx_init();
    ensure_qwen4_fused_kernels();
    mlx_array x = to_arr(x_h);
    mlx_dtype dt = mlx_array_dtype(x);
    const int* xsh = mlx_array_shape(x);
    int B = xsh[0], S = xsh[1], D = xsh[2];
    int rows = B * S;

    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    int osh[3] = {B, S, D};
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, groups * 128, rows, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GROUPS", groups);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GSIZE", group_size);

    mlx_array ins[2] = {x, to_arr(scale_f32_h)};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 2);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_grouped_rmsnorm_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

uint64_t bmlx_qwen4_hc_mix_mean(uint64_t mix_up_h, uint64_t normed_h, int32_t hc_count, int32_t hidden_size) {
    bmlx_init();
    ensure_qwen4_fused_kernels();
    mlx_array normed = to_arr(normed_h);
    mlx_dtype dt = mlx_array_dtype(normed);
    const int* nsh = mlx_array_shape(normed);
    int B = nsh[0], S = nsh[1];
    int rows = B * S;

    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    int osh[3] = {B, S, hidden_size};
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, hidden_size, rows, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", hc_count);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", hidden_size);

    mlx_array ins[2] = {to_arr(mix_up_h), normed};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 2);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_hc_mix_mean_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

uint64_t bmlx_qwen4_hc_inject_raw(uint64_t hyper_h, uint64_t branch_h, uint64_t raw_inj_h, int32_t hc_count, int32_t hidden_size) {
    bmlx_init();
    ensure_qwen4_fused_kernels();
    mlx_array hyper = to_arr(hyper_h);
    mlx_dtype dt = mlx_array_dtype(hyper);
    const int* hsh = mlx_array_shape(hyper);
    int B = hsh[0], S = hsh[1], D_all = hsh[2];
    int rows = B * S;

    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    int osh[3] = {B, S, D_all};
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, hidden_size, rows, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", hc_count);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", hidden_size);

    mlx_array ins[3] = {hyper, to_arr(branch_h), to_arr(raw_inj_h)};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 3);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_hc_inject_raw_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

uint64_t bmlx_qwen4_rmsnorm_gated(uint64_t y_h, uint64_t z_h, uint64_t weight_h, float eps) {
    (void)eps;
    bmlx_init();
    ensure_qwen4_fused_kernels();
    mlx_array y = to_arr(y_h);
    mlx_dtype dt = mlx_array_dtype(y);
    const int* ysh = mlx_array_shape(y);
    int B = ysh[0], S = ysh[1], Hv = ysh[2], Dv = ysh[3];
    int rows = B * S * Hv;

    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    int osh[3] = {B, S, Hv * Dv};
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, rows * 32, 1, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", Dv);

    mlx_array ins[3] = {y, to_arr(z_h), to_arr(weight_h)};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 3);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_rmsnorm_gated_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

uint64_t bmlx_qwen4_rmsnorm_1plus(uint64_t x_h, uint64_t scale_f32_h, float eps) {
    mlx_array x = to_arr(x_h);
    mlx_dtype dt = mlx_array_dtype(x);
    mlx_array rn = mlx_array_new();
    if (mlx_fast_rms_norm(&rn, x, to_arr(scale_f32_h), eps, gpu_s()) != 0) {
        mlx_array_free(rn);
        return 0;
    }
    if (mlx_array_dtype(rn) == dt) return from_arr(rn);
    mlx_array out = mlx_array_new();
    int rc = mlx_astype(&out, rn, dt, gpu_s());
    mlx_array_free(rn);
    if (rc != 0) { mlx_array_free(out); return 0; }
    return from_arr(out);
}

uint64_t bmlx_qwen4_hc_inject(uint64_t hyper_h, uint64_t branch_h, uint64_t inj_h) {
    // hyper_in + (branch[..., None, :] * inj[..., None]).reshape(hyper_in.shape)
    mlx_array hyper = to_arr(hyper_h);
    const int* hsh = mlx_array_shape(hyper);
    mlx_array b_exp = mlx_array_new();
    mlx_expand_dims(&b_exp, to_arr(branch_h), -2, gpu_s());
    mlx_array w_exp = mlx_array_new();
    mlx_expand_dims(&w_exp, to_arr(inj_h), -1, gpu_s());
    mlx_array prod = mlx_array_new();
    mlx_multiply(&prod, b_exp, w_exp, gpu_s());
    mlx_array_free(b_exp);
    mlx_array_free(w_exp);
    mlx_array flat = mlx_array_new();
    mlx_reshape(&flat, prod, hsh, 3, gpu_s());
    mlx_array_free(prod);
    mlx_array out = mlx_array_new();
    int rc = mlx_add(&out, hyper, flat, gpu_s());
    mlx_array_free(flat);
    if (rc != 0) { mlx_array_free(out); return 0; }
    return from_arr(out);
}

uint64_t bmlx_qwen4_qsa_mask(
    uint64_t index_q_h, uint64_t raw_index_k_h, uint64_t k_norm_scale_h,
    int32_t past_len, int32_t compress_ratio, int32_t block_topk,
    int32_t rotary_dims, float rope_base
) {
    // index_q: [B, n_heads, S, D], raw_index_k: [B, key_len, D]
    mlx_array iq = to_arr(index_q_h);
    mlx_array rk = to_arr(raw_index_k_h);
    const int* qsh = mlx_array_shape(iq);
    const int* ksh = mlx_array_shape(rk);
    int B = qsh[0], S = qsh[2], D = qsh[3];
    int key_len = ksh[1];
    int max_blocks = key_len / compress_ratio;
    if (max_blocks <= block_topk) return 0;
    int complete_len = max_blocks * compress_ratio;

    // 1. Pool completed blocks: reshape [B, max_blocks, compress_ratio, D] -> mean f32 -> bf16 -> norm -> rope(block_starts)
    int s0[3] = {0, 0, 0}, s1[3] = {B, complete_len, D}, st[3] = {1, 1, 1};
    mlx_array rk_c = mlx_array_new();
    mlx_slice(&rk_c, rk, s0, 3, s1, 3, st, 3, gpu_s());
    int psh[4] = {B, max_blocks, compress_ratio, D};
    mlx_array rk_4 = mlx_array_new();
    mlx_reshape(&rk_4, rk_c, psh, 4, gpu_s());
    mlx_array_free(rk_c);

    mlx_array rk_f = mlx_array_new();
    mlx_astype(&rk_f, rk_4, MLX_FLOAT32, gpu_s());
    mlx_array_free(rk_4);

    mlx_array pooled_f = mlx_array_new();
    mlx_mean_axis(&pooled_f, rk_f, -2, false, gpu_s());
    mlx_array_free(rk_f);

    mlx_array pooled_dt = mlx_array_new();
    mlx_astype(&pooled_dt, pooled_f, mlx_array_dtype(rk), gpu_s());
    mlx_array_free(pooled_f);

    // k_layernorm (1 + w)
    mlx_array pooled_norm = mlx_array_new();
    mlx_fast_rms_norm(&pooled_norm, pooled_dt, to_arr(k_norm_scale_h), 1e-6f, gpu_s());
    mlx_array_free(pooled_dt);

    // RoPE at block_starts = 0, compress_ratio, 2*compress_ratio, ...
    // Apply fast_rope with scale = compress_ratio (since pos_j = j * compress_ratio, theta * scale * j == theta * (j*compress_ratio)!)
    int exp_sh[4] = {B, 1, max_blocks, D};
    mlx_array pk_4 = mlx_array_new();
    mlx_reshape(&pk_4, pooled_norm, exp_sh, 4, gpu_s());
    mlx_array_free(pooled_norm);

    mlx_optional_float base_opt = { .value = rope_base, .has_value = true };
    mlx_array pk_rot = mlx_array_new();
    mlx_fast_rope(&pk_rot, pk_4, rotary_dims, false, base_opt, (float)compress_ratio, 0, mlx_array_empty, gpu_s());
    mlx_array_free(pk_4);

    // Rotate query at offset = past_len
    mlx_array iq_rot = mlx_array_new();
    mlx_fast_rope(&iq_rot, iq, rotary_dims, false, base_opt, 1.0f, past_len, mlx_array_empty, gpu_s());

    // scores = iq_rot.f32 @ pk_rot.f32.T -> [B, n_heads, S, max_blocks]
    mlx_array iq_f = mlx_array_new(), pk_f = mlx_array_new();
    mlx_astype(&iq_f, iq_rot, MLX_FLOAT32, gpu_s());
    mlx_astype(&pk_f, pk_rot, MLX_FLOAT32, gpu_s());
    mlx_array_free(iq_rot);
    mlx_array_free(pk_rot);

    int tr_ax[4] = {0, 1, 3, 2};
    mlx_array pk_t = mlx_array_new();
    mlx_transpose_axes(&pk_t, pk_f, tr_ax, 4, gpu_s());
    mlx_array_free(pk_f);

    mlx_array raw_scores = mlx_array_new();
    mlx_matmul(&raw_scores, iq_f, pk_t, gpu_s());
    mlx_array_free(iq_f);
    mlx_array_free(pk_t);

    // sum(max(scores, 0), axis=1) / sqrt(D) -> [B, S, max_blocks]
    mlx_array zero = mlx_array_new_float32(0.0f);
    mlx_array relu = mlx_array_new();
    mlx_maximum(&relu, raw_scores, zero, gpu_s());
    mlx_array_free(raw_scores);
    mlx_array_free(zero);

    mlx_array sum_s = mlx_array_new();
    mlx_sum_axis(&sum_s, relu, 1, false, gpu_s());
    mlx_array_free(relu);

    mlx_array inv_sd = mlx_array_new_float32(1.0f / sqrtf((float)D));
    mlx_array scores = mlx_array_new();
    mlx_multiply(&scores, sum_s, inv_sd, gpu_s());
    mlx_array_free(sum_s);
    mlx_array_free(inv_sd);

    // Mask future blocks: query_ends = past_len + arange(S) + 1; complete_counts = query_ends // compress_ratio
    mlx_array q_idx = mlx_array_new();
    mlx_arange(&q_idx, (double)(past_len + 1), (double)(past_len + S + 1), 1.0, MLX_INT32, gpu_s());
    mlx_array cr_arr = mlx_array_new_int(compress_ratio);
    mlx_array comp_cnt = mlx_array_new();
    mlx_floor_divide(&comp_cnt, q_idx, cr_arr, gpu_s());

    mlx_array blk_idx = mlx_array_new();
    mlx_arange(&blk_idx, 0.0, (double)max_blocks, 1.0, MLX_INT32, gpu_s());
    int bsh[3] = {1, 1, max_blocks};
    mlx_array blk_3 = mlx_array_new();
    mlx_reshape(&blk_3, blk_idx, bsh, 3, gpu_s());
    mlx_array_free(blk_idx);

    int csh[3] = {1, S, 1};
    mlx_array cc_3 = mlx_array_new();
    mlx_reshape(&cc_3, comp_cnt, csh, 3, gpu_s());

    mlx_array valid_blk = mlx_array_new();
    mlx_less(&valid_blk, blk_3, cc_3, gpu_s());
    mlx_array_free(blk_3);

    mlx_array ninf = mlx_array_new_float32(-INFINITY);
    mlx_array masked_scores = mlx_array_new();
    mlx_where(&masked_scores, valid_blk, scores, ninf, gpu_s());
    mlx_array_free(valid_blk);
    mlx_array_free(scores);
    mlx_array_free(ninf);

    // argpartition(masked_scores, -block_topk, -1)[..., -block_topk:]
    mlx_array ap = mlx_array_new();
    mlx_argpartition_axis(&ap, masked_scores, -block_topk, -1, gpu_s());
    mlx_array_free(masked_scores);

    int ps0[3] = {0, 0, max_blocks - block_topk}, ps1[3] = {B, S, max_blocks}, pst[3] = {1, 1, 1};
    mlx_array sel_blk = mlx_array_new();
    mlx_slice(&sel_blk, ap, ps0, 3, ps1, 3, pst, 3, gpu_s());
    mlx_array_free(ap);

    int hsh[3] = {B, S, max_blocks};
    mlx_array zeros_b = mlx_array_new();
    mlx_zeros(&zeros_b, hsh, 3, MLX_BOOL, gpu_s());
    mlx_array true_v = mlx_array_new_bool(true);
    mlx_array hits = mlx_array_new();
    mlx_put_along_axis(&hits, zeros_b, sel_blk, true_v, -1, gpu_s());
    mlx_array_free(zeros_b);
    mlx_array_free(sel_blk);
    mlx_array_free(true_v);

    mlx_array sel_toks = mlx_array_new();
    mlx_repeat_axis(&sel_toks, hits, compress_ratio, -1, gpu_s());
    mlx_array_free(hits);

    if (complete_len < key_len) {
        int rsh[3] = {B, S, key_len - complete_len};
        mlx_array pad_z = mlx_array_new();
        mlx_zeros(&pad_z, rsh, 3, MLX_BOOL, gpu_s());
        mlx_array pair[2] = {sel_toks, pad_z};
        mlx_vector_array pv = mlx_vector_array_new_data(pair, 2);
        mlx_array joined = mlx_array_new();
        mlx_concatenate_axis(&joined, pv, -1, gpu_s());
        mlx_vector_array_free(pv);
        mlx_array_free(sel_toks);
        mlx_array_free(pad_z);
        sel_toks = joined;
    }

    // tail = (tok_idx >= cc*cr) & (tok_idx < query_ends); causal = tok_idx < query_ends
    mlx_array tok_idx = mlx_array_new();
    mlx_arange(&tok_idx, 0.0, (double)key_len, 1.0, MLX_INT32, gpu_s());
    int tsh[3] = {1, 1, key_len};
    mlx_array tok_3 = mlx_array_new();
    mlx_reshape(&tok_3, tok_idx, tsh, 3, gpu_s());
    mlx_array_free(tok_idx);

    mlx_array qe_3 = mlx_array_new();
    mlx_reshape(&qe_3, q_idx, csh, 3, gpu_s());
    mlx_array_free(q_idx);

    mlx_array tail_st = mlx_array_new();
    mlx_multiply(&tail_st, cc_3, cr_arr, gpu_s());
    mlx_array_free(cr_arr);

    mlx_array ge_t = mlx_array_new(), lt_q = mlx_array_new(), tail = mlx_array_new();
    mlx_greater_equal(&ge_t, tok_3, tail_st, gpu_s());
    mlx_less(&lt_q, tok_3, qe_3, gpu_s());
    mlx_logical_and(&tail, ge_t, lt_q, gpu_s());
    mlx_array_free(tok_3);
    mlx_array_free(qe_3);
    mlx_array_free(tail_st);
    mlx_array_free(ge_t);

    mlx_array sparse_or_tail = mlx_array_new();
    mlx_logical_or(&sparse_or_tail, sel_toks, tail, gpu_s());
    mlx_array_free(sel_toks);
    mlx_array_free(tail);

    mlx_array topk_arr = mlx_array_new_int(block_topk);
    mlx_array use_sparse = mlx_array_new();
    mlx_greater(&use_sparse, cc_3, topk_arr, gpu_s());
    mlx_array_free(cc_3);
    mlx_array_free(comp_cnt);
    mlx_array_free(topk_arr);

    mlx_array final_3 = mlx_array_new();
    mlx_where(&final_3, use_sparse, sparse_or_tail, lt_q, gpu_s());
    mlx_array_free(use_sparse);
    mlx_array_free(sparse_or_tail);
    mlx_array_free(lt_q);

    mlx_array final_4 = mlx_array_new();
    int rc = mlx_expand_dims(&final_4, final_3, 1, gpu_s());
    mlx_array_free(final_3);
    if (rc != 0) { mlx_array_free(final_4); return 0; }
    return from_arr(final_4);
}

uint64_t bmlx_qwen4_switch_moe(
    uint64_t x_h, uint64_t inds_h, uint64_t scores_h,
    uint64_t gw, uint64_t gs, uint64_t gb, int32_t g_gs, int32_t g_bits,
    uint64_t uw, uint64_t us, uint64_t ub, int32_t u_gs, int32_t u_bits,
    uint64_t dw, uint64_t ds, uint64_t db, int32_t d_gs, int32_t d_bits
) {
    // Sorted gather_qmm when S*K >= 64 (exact mlx-lm SwitchGLU prefill path -> 3-4x faster prefill!)
    mlx_array x = to_arr(x_h);
    mlx_array inds = to_arr(inds_h);
    mlx_array scores = to_arr(scores_h);
    const int* xsh = mlx_array_shape(x);
    const int* ish = mlx_array_shape(inds);
    int B = xsh[0], S = xsh[1], D = xsh[2], K = ish[2];
    int total_toks = B * S;
    int total_idx = total_toks * K;

    mlx_optional_int g_gso = { .value = g_gs, .has_value = true };
    mlx_optional_int g_bto = { .value = g_bits, .has_value = true };
    mlx_optional_int u_gso = { .value = u_gs, .has_value = true };
    mlx_optional_int u_bto = { .value = u_bits, .has_value = true };
    mlx_optional_int d_gso = { .value = d_gs, .has_value = true };
    mlx_optional_int d_bto = { .value = d_bits, .has_value = true };

    if (total_idx >= 64) {
        int flat_sh[1] = {total_idx};
        mlx_array flat_inds = mlx_array_new();
        mlx_reshape(&flat_inds, inds, flat_sh, 1, gpu_s());

        mlx_array order = mlx_array_new();
        mlx_argsort_axis(&order, flat_inds, -1, gpu_s());

        mlx_array sorted_inds = mlx_array_new();
        mlx_take_axis(&sorted_inds, flat_inds, order, 0, gpu_s());
        mlx_array_free(flat_inds);

        mlx_array k_arr = mlx_array_new_int(K);
        mlx_array tok_order = mlx_array_new();
        mlx_floor_divide(&tok_order, order, k_arr, gpu_s());
        mlx_array_free(k_arr);

        int x_flat_sh[3] = {total_toks, 1, D};
        mlx_array x_flat = mlx_array_new();
        mlx_reshape(&x_flat, x, x_flat_sh, 3, gpu_s());

        mlx_array x_sorted = mlx_array_new();
        mlx_take_axis(&x_sorted, x_flat, tok_order, 0, gpu_s());
        mlx_array_free(x_flat);
        mlx_array_free(tok_order);

        int xs_3d[3] = {total_idx, 1, D};
        mlx_array x_in = mlx_array_new();
        mlx_reshape(&x_in, x_sorted, xs_3d, 3, gpu_s());
        mlx_array_free(x_sorted);

        mlx_array hg = mlx_array_new(), hu = mlx_array_new();
        mlx_gather_qmm(&hg, x_in, to_arr(gw), to_arr(gs), to_arr(gb), mlx_array_empty, sorted_inds, true, g_gso, g_bto, "affine", mlx_array_empty, true, gpu_s());
        mlx_gather_qmm(&hu, x_in, to_arr(uw), to_arr(us), to_arr(ub), mlx_array_empty, sorted_inds, true, u_gso, u_bto, "affine", mlx_array_empty, true, gpu_s());
        mlx_array_free(x_in);

        mlx_array sig = mlx_array_new(), hg_s = mlx_array_new(), h_act = mlx_array_new();
        mlx_sigmoid(&sig, hg, gpu_s());
        mlx_multiply(&hg_s, hg, sig, gpu_s());
        mlx_array_free(hg);
        mlx_array_free(sig);
        mlx_multiply(&h_act, hg_s, hu, gpu_s());
        mlx_array_free(hg_s);
        mlx_array_free(hu);

        mlx_array y_sorted = mlx_array_new();
        mlx_gather_qmm(&y_sorted, h_act, to_arr(dw), to_arr(ds), to_arr(db), mlx_array_empty, sorted_inds, true, d_gso, d_bto, "affine", mlx_array_empty, true, gpu_s());
        mlx_array_free(h_act);
        mlx_array_free(sorted_inds);

        int y2d_sh[2] = {total_idx, D};
        mlx_array y_s2d = mlx_array_new();
        mlx_reshape(&y_s2d, y_sorted, y2d_sh, 2, gpu_s());
        mlx_array_free(y_sorted);

        mlx_array inv_order = mlx_array_new();
        mlx_zeros(&inv_order, flat_sh, 1, MLX_INT32, gpu_s());
        mlx_array seq = mlx_array_new();
        mlx_arange(&seq, 0.0, (double)total_idx, 1.0, MLX_INT32, gpu_s());
        mlx_array inv_filled = mlx_array_new();
        mlx_put_along_axis(&inv_filled, inv_order, order, seq, 0, gpu_s());
        mlx_array_free(inv_order);
        mlx_array_free(order);
        mlx_array_free(seq);

        mlx_array y_unsorted = mlx_array_new();
        mlx_take_axis(&y_unsorted, y_s2d, inv_filled, 0, gpu_s());
        mlx_array_free(y_s2d);
        mlx_array_free(inv_filled);

        int y4d_sh[4] = {B, S, K, D};
        mlx_array y_4d = mlx_array_new();
        mlx_reshape(&y_4d, y_unsorted, y4d_sh, 4, gpu_s());
        mlx_array_free(y_unsorted);

        mlx_array sc_exp = mlx_array_new();
        mlx_expand_dims(&sc_exp, scores, -1, gpu_s());
        mlx_array weighted = mlx_array_new();
        mlx_multiply(&weighted, y_4d, sc_exp, gpu_s());
        mlx_array_free(y_4d);
        mlx_array_free(sc_exp);

        mlx_array out = mlx_array_new();
        int rc = mlx_sum_axis(&out, weighted, -2, false, gpu_s());
        mlx_array_free(weighted);
        if (rc != 0) { mlx_array_free(out); return 0; }
        return from_arr(out);
    }

    int x5d[5] = {B, S, 1, 1, D};
    mlx_array x_in = mlx_array_new();
    mlx_reshape(&x_in, x, x5d, 5, gpu_s());

    mlx_array hg = mlx_array_new(), hu = mlx_array_new();
    mlx_gather_qmm(&hg, x_in, to_arr(gw), to_arr(gs), to_arr(gb), mlx_array_empty, inds, true, g_gso, g_bto, "affine", mlx_array_empty, false, gpu_s());
    mlx_gather_qmm(&hu, x_in, to_arr(uw), to_arr(us), to_arr(ub), mlx_array_empty, inds, true, u_gso, u_bto, "affine", mlx_array_empty, false, gpu_s());
    mlx_array_free(x_in);

    mlx_array sig = mlx_array_new(), hg_s = mlx_array_new(), h_act = mlx_array_new();
    mlx_sigmoid(&sig, hg, gpu_s());
    mlx_multiply(&hg_s, hg, sig, gpu_s());
    mlx_array_free(hg);
    mlx_array_free(sig);
    mlx_multiply(&h_act, hg_s, hu, gpu_s());
    mlx_array_free(hg_s);
    mlx_array_free(hu);

    mlx_array y_5d = mlx_array_new();
    mlx_gather_qmm(&y_5d, h_act, to_arr(dw), to_arr(ds), to_arr(db), mlx_array_empty, inds, true, d_gso, d_bto, "affine", mlx_array_empty, false, gpu_s());
    mlx_array_free(h_act);

    mlx_array y_4d = mlx_array_new();
    mlx_squeeze_axis(&y_4d, y_5d, -2, gpu_s());
    mlx_array_free(y_5d);

    mlx_array sc_exp = mlx_array_new();
    mlx_expand_dims(&sc_exp, scores, -1, gpu_s());
    mlx_array weighted = mlx_array_new();
    mlx_multiply(&weighted, y_4d, sc_exp, gpu_s());
    mlx_array_free(y_4d);
    mlx_array_free(sc_exp);

    mlx_array out = mlx_array_new();
    int rc = mlx_sum_axis(&out, weighted, -2, false, gpu_s());
    mlx_array_free(weighted);
    if (rc != 0) { mlx_array_free(out); return 0; }
    return from_arr(out);
}

// ---------- Phase-1 Ultra-Fused Metal kernels for Qwen4 ----------

static mlx_fast_metal_kernel g_hc_down_silu_k = {NULL};
static mlx_fast_metal_kernel g_hc_inject_fused_k = {NULL};
static mlx_fast_metal_kernel g_gdn_conv_silu_k = {NULL};
static mlx_fast_metal_kernel g_gdn_g_beta_k = {NULL};
static mlx_fast_metal_kernel g_rmsnorm_gated_off_k = {NULL};
static mlx_fast_metal_kernel g_router_topk_k = {NULL};
static mlx_fast_metal_kernel g_swiglu_pair_k = {NULL};
static mlx_fast_metal_kernel g_swiglu_fused_k = {NULL};
static mlx_fast_metal_kernel g_moe_combine_k = {NULL};
static mlx_fast_metal_kernel g_qsa_gate_out_k = {NULL};
static mlx_fast_metal_kernel g_hc_inject_norm_k = {NULL};
static mlx_fast_metal_kernel g_hc_up_mix_q8_k = {NULL};
static mlx_fast_metal_kernel g_qsa_qkv_prep_k = {NULL};
static mlx_fast_metal_kernel g_gdn_verify_k = {NULL};
static mlx_fast_metal_kernel g_dflash2_conv_prep_k = {NULL};
static mlx_fast_metal_kernel g_dflash2_conv_fin_k = {NULL};
static mlx_fast_metal_kernel g_dflash2_select_k = {NULL};
static mlx_fast_metal_kernel g_dflash2_topk_s1_k = {NULL};
static mlx_fast_metal_kernel g_dflash2_qkv_prep_k = {NULL};
static mlx_fast_metal_kernel g_moe_sort64_k = {NULL};
static mlx_fast_metal_kernel g_moe_combine_inv_k = {NULL};

static void ensure_qwen4_v2_kernels(void) {
    if (g_hc_down_silu_k.ctx != NULL) return;
    {
        // Reads first LOWRANK cols of fused [B, S, STRIDE] down_inj -> silu(x / HC)
        static const char* src =
            "uint d = thread_position_in_grid.x;\n"
            "uint row = thread_position_in_grid.y;\n"
            "if (d >= LOWRANK) return;\n"
            "float v = static_cast<float>(inp[(size_t)row * STRIDE + d]) * (1.0f / float(HC));\n"
            "out[(size_t)row * LOWRANK + d] = static_cast<T>(v / (1.0f + metal::exp(-v)));\n";
        const char* ins[1] = {"inp"};
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 1);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_hc_down_silu_k = mlx_fast_metal_kernel_new("bmlx_hc_down_silu", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Reads raw_inj directly at offset LOWRANK inside fused down_inj [B, S, LOWRANK+HC]
        static const char* src =
            "uint d = thread_position_in_grid.x;\n"
            "uint row = thread_position_in_grid.y;\n"
            "if (d >= D) return;\n"
            "float br = static_cast<float>(branch[(size_t)row * D + d]);\n"
            "auto hp = hyper + (size_t)row * HC * D + d;\n"
            "auto ip = down_inj + (size_t)row * (LOWRANK + HC) + LOWRANK;\n"
            "device T* op = out + (size_t)row * HC * D + d;\n"
            "for (int g = 0; g < HC; ++g) {\n"
            "  float x = static_cast<float>(ip[g]) * (1.0f / float(HC));\n"
            "  float w = 2.0f / (1.0f + metal::exp(-x));\n"
            "  op[(size_t)g * D] = static_cast<T>(static_cast<float>(hp[(size_t)g * D]) + br * w);\n"
            "}\n";
        const char* ins[3] = {"hyper", "branch", "down_inj"};
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 3);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_hc_inject_fused_k = mlx_fast_metal_kernel_new("bmlx_hc_inject_fused", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Single-pass GDN conv_state update + causal depthwise conv1d + SiLU + split(q, k, v) + L2-norm(q, k)!
        // Grid: (32 threads * (Hk + Hk + Hv), S, 1) -> 1 simdgroup (32 threads) per head (128 dims = 4 elems/thread)!
        // Head index h_all in 0..63:
        //   0..15  -> q head (offset h*128 in 0..2048), L2-norm * (1/sqrt(128))
        //   16..31 -> k head (offset h*128 in 2048..4096), L2-norm
        //   32..63 -> v head (offset h*128 in 4096..8192), SiLU only
        // Also writes new_conv_state [1, 3, 8192] when t == S - 1 (last 3 steps of [conv_state, qkv]).
        static const char* src =
            "uint h_all = threadgroup_position_in_grid.x;\n"
            "uint t = threadgroup_position_in_grid.y;\n"
            "uint lid = thread_index_in_simdgroup;\n"
            "constexpr int HD = 128;\n"
            "constexpr int ELEMS = 4;\n"
            "constexpr int C = 8192;\n"
            "constexpr int K = 4;\n"
            "constexpr int ST = 3;\n"
            "uint base_c = h_all * HD + lid * ELEMS;\n"
            "float vals[ELEMS];\n"
            "float ss = 0.0f;\n"
            "for (int e = 0; e < ELEMS; ++e) {\n"
            "  uint c = base_c + e;\n"
            "  float acc = 0.0f;\n"
            "  for (int k = 0; k < K; ++k) {\n"
            "    int src_t = int(t) + k;\n"
            "    float xv;\n"
            "    if (src_t < ST) {\n"
            "      xv = static_cast<float>(conv_st[(size_t)src_t * C + c]);\n"
            "    } else {\n"
            "      xv = static_cast<float>(fused[(size_t)(src_t - ST) * FUSED_STRIDE + c]);\n"
            "    }\n"
            "    acc += xv * static_cast<float>(cw[c * K + k]);\n"
            "  }\n"
            "  float s = acc / (1.0f + metal::exp(-acc));\n"
            "  vals[e] = s;\n"
            "  ss += s * s;\n"
            "  if (t == (threads_per_grid.y - 1)) {\n"
            "    for (int st_i = 0; st_i < ST; ++st_i) {\n"
            "      int src_t = int(threads_per_grid.y) + st_i;\n"
            "      T mv;\n"
            "      if (src_t < ST) {\n"
            "        mv = conv_st[(size_t)src_t * C + c];\n"
            "      } else {\n"
            "        mv = fused[(size_t)(src_t - ST) * FUSED_STRIDE + c];\n"
            "      }\n"
            "      new_st[(size_t)st_i * C + c] = mv;\n"
            "    }\n"
            "  }\n"
            "}\n"
            "if (h_all < 16) {\n"
            "  ss = simd_sum(ss);\n"
            "  float inv = metal::rsqrt(ss + 1e-6f) * 0.0883883476f;\n"
            "  device T* dst = out_q + ((size_t)t * 16 + h_all) * HD + lid * ELEMS;\n"
            "  for (int e = 0; e < ELEMS; ++e) dst[e] = static_cast<T>(vals[e] * inv);\n"
            "} else if (h_all < 32) {\n"
            "  ss = simd_sum(ss);\n"
            "  float inv = metal::rsqrt(ss + 1e-6f);\n"
            "  device T* dst = out_k + ((size_t)t * 16 + (h_all - 16)) * HD + lid * ELEMS;\n"
            "  for (int e = 0; e < ELEMS; ++e) dst[e] = static_cast<T>(vals[e] * inv);\n"
            "} else {\n"
            "  device T* dst = out_v + ((size_t)t * 32 + (h_all - 32)) * HD + lid * ELEMS;\n"
            "  for (int e = 0; e < ELEMS; ++e) dst[e] = static_cast<T>(vals[e]);\n"
            "}\n";
        const char* ins[3] = {"fused", "conv_st", "cw"};
        const char* outs[4] = {"new_st", "out_q", "out_k", "out_v"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 3);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 4);
        g_gdn_conv_silu_k = mlx_fast_metal_kernel_new("bmlx_gdn_conv_silu_l2", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Fused GDN g (f32) and beta (T) directly from fused_qkvzba offsets [b_off=12288, a_off=12320]
        static const char* src =
            "uint idx = thread_position_in_grid.x;\n"
            "uint t = idx / H;\n"
            "uint h = idx % H;\n"
            "float bv = static_cast<float>(fused[(size_t)t * FUSED_STRIDE + B_OFF + h]);\n"
            "float av = static_cast<float>(fused[(size_t)t * FUSED_STRIDE + A_OFF + h]) + static_cast<float>(dt_bias[h]);\n"
            "float al = static_cast<float>(a_log[h]);\n"
            "float sp = av > 20.0f ? av : (av < -20.0f ? metal::exp(av) : metal::log(1.0f + metal::exp(av)));\n"
            "out_g[idx] = metal::exp(-metal::exp(al) * sp);\n"
            "out_beta[idx] = static_cast<T>(1.0f / (1.0f + metal::exp(-bv)));\n";
        const char* ins[3] = {"fused", "a_log", "dt_bias"};
        const char* outs[2] = {"out_g", "out_beta"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 3);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 2);
        g_gdn_g_beta_k = mlx_fast_metal_kernel_new("bmlx_gdn_g_beta", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Fused RMSNormGated reading z directly from fused_qkvzba at offset Z_OFF=8192
        static const char* src =
            "uint row = threadgroup_position_in_grid.x;\n"
            "uint lid = thread_index_in_simdgroup;\n"
            "uint t = row / 32;\n"
            "uint h = row % 32;\n"
            "constexpr int D = 128;\n"
            "constexpr int ELEMS = 4;\n"
            "auto yp = y + (size_t)row * D;\n"
            "auto zp = fused + (size_t)t * FUSED_STRIDE + Z_OFF + (size_t)h * D;\n"
            "device T* op = out + (size_t)row * D;\n"
            "float yv[ELEMS];\n"
            "float ss = 0.0f;\n"
            "for (int i = 0; i < ELEMS; ++i) {\n"
            "  float v = static_cast<float>(yp[lid * ELEMS + i]);\n"
            "  yv[i] = v;\n"
            "  ss += v * v;\n"
            "}\n"
            "ss = simd_sum(ss);\n"
            "float inv = metal::rsqrt(ss / float(D) + 1e-6f);\n"
            "for (int i = 0; i < ELEMS; ++i) {\n"
            "  uint c = lid * ELEMS + i;\n"
            "  float w = static_cast<float>(weight[c]);\n"
            "  float zv = static_cast<float>(zp[c]);\n"
            "  float gate = 1.0f / (1.0f + metal::exp(-zv));\n"
            "  op[c] = static_cast<T>(yv[i] * inv * w * gate);\n"
            "}\n";
        const char* ins[3] = {"y", "fused", "weight"};
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 3);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_rmsnorm_gated_off_k = mlx_fast_metal_kernel_new("bmlx_rmsnorm_gated_off", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Fused MoE Router: 256 experts -> FP32 softmax + top-8 + normalize in ONE 32-thread simdgroup per token!
        static const char* src =
            "uint row = threadgroup_position_in_grid.x;\n"
            "uint lid = thread_index_in_simdgroup;\n"
            "auto lp = logits + (size_t)row * 256;\n"
            "float v[8];\n"
            "float lmax = -3.402823466e38f;\n"
            "for (int i = 0; i < 8; ++i) {\n"
            "  float x = static_cast<float>(lp[lid * 8 + i]);\n"
            "  v[i] = x;\n"
            "  lmax = metal::max(lmax, x);\n"
            "}\n"
            "lmax = simd_max(lmax);\n"
            "float lsum = 0.0f;\n"
            "for (int i = 0; i < 8; ++i) {\n"
            "  v[i] = metal::exp(v[i] - lmax);\n"
            "  lsum += v[i];\n"
            "}\n"
            "lsum = simd_sum(lsum);\n"
            "float inv_sum = 1.0f / lsum;\n"
            "for (int i = 0; i < 8; ++i) v[i] *= inv_sum;\n"
            "float top_val[8];\n"
            "int top_idx[8];\n"
            "float top_sum = 0.0f;\n"
            "for (int k = 0; k < 8; ++k) {\n"
            "  float bm = -1.0f;\n"
            "  int bi = -1;\n"
            "  for (int i = 0; i < 8; ++i) {\n"
            "    if (v[i] > bm) { bm = v[i]; bi = int(lid) * 8 + i; }\n"
            "  }\n"
            "  float gmax = simd_max(bm);\n"
            "  uint cand = (bm == gmax && bi >= 0) ? uint(bi) : 0xFFFFFFFFu;\n"
            "  uint win = simd_min(cand);\n"
            "  if (int(win) >= int(lid) * 8 && int(win) < int(lid) * 8 + 8) {\n"
            "    v[int(win) - int(lid) * 8] = -2.0f;\n"
            "  }\n"
            "  top_val[k] = gmax;\n"
            "  top_idx[k] = int(win);\n"
            "  top_sum += gmax;\n"
            "}\n"
            "if (lid < 8) {\n"
            "  out_inds[(size_t)row * 8 + lid] = top_idx[lid];\n"
            "  out_scores[(size_t)row * 8 + lid] = static_cast<T>(top_val[lid] / top_sum);\n"
            "}\n";
        const char* ins[1] = {"logits"};
        const char* outs[2] = {"out_inds", "out_scores"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 1);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 2);
        g_router_topk_k = mlx_fast_metal_kernel_new("bmlx_moe_router_topk8", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Fused SwiGLU(a, b) = silu(a) * b
        static const char* src =
            "uint idx = thread_position_in_grid.x;\n"
            "float av = static_cast<float>(a[idx]);\n"
            "float bv = static_cast<float>(b[idx]);\n"
            "out[idx] = static_cast<T>((av / (1.0f + metal::exp(-av))) * bv);\n";
        const char* ins[2] = {"a", "b"};
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 2);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_swiglu_pair_k = mlx_fast_metal_kernel_new("bmlx_swiglu_pair", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Fused SwiGLU on concatenated [gate, up] -> [B, S, H]
        static const char* src =
            "uint d = thread_position_in_grid.x;\n"
            "uint row = thread_position_in_grid.y;\n"
            "if (d >= H) return;\n"
            "float gv = static_cast<float>(gu[(size_t)row * 2 * H + d]);\n"
            "float uv = static_cast<float>(gu[(size_t)row * 2 * H + H + d]);\n"
            "out[(size_t)row * H + d] = static_cast<T>((gv / (1.0f + metal::exp(-gv))) * uv);\n";
        const char* ins[1] = {"gu"};
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 1);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_swiglu_fused_k = mlx_fast_metal_kernel_new("bmlx_swiglu_fused", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Fused MoE combine: sum_{k=0..7}(y[row,k,d] * scores[row,k]) + sigmoid(sh_gate[row]) * sh_y[row,d]
        static const char* src =
            "uint d = thread_position_in_grid.x;\n"
            "uint row = thread_position_in_grid.y;\n"
            "if (d >= D) return;\n"
            "auto yp = y + (size_t)row * 8 * D + d;\n"
            "auto sp = scores + (size_t)row * 8;\n"
            "float acc = 0.0f;\n"
            "for (int k = 0; k < 8; ++k) {\n"
            "  acc += static_cast<float>(yp[(size_t)k * D]) * static_cast<float>(sp[k]);\n"
            "}\n"
            "float sg = static_cast<float>(sh_gate[row]);\n"
            "float sh_s = 1.0f / (1.0f + metal::exp(-sg));\n"
            "acc += sh_s * static_cast<float>(sh_y[(size_t)row * D + d]);\n"
            "out[(size_t)row * D + d] = static_cast<T>(acc);\n";
        const char* ins[4] = {"y", "scores", "sh_y", "sh_gate"};
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 4);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_moe_combine_k = mlx_fast_metal_kernel_new("bmlx_moe_combine8", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Fused QSA transpose + sigmoid(gate) * attn_out reading gate directly from fused qkv_idx!
        // attn_out: [B, H, S, HD], fused_qkv: [B, S, STRIDE] where q+gate sits at [h*2*HD .. (h*2+2)*HD]
        static const char* src =
            "uint col = thread_position_in_grid.x;\n"
            "uint t = thread_position_in_grid.y;\n"
            "if (col >= H * HD) return;\n"
            "uint h = col / HD;\n"
            "uint d = col % HD;\n"
            "float av = static_cast<float>(attn[((size_t)h * threads_per_grid.y + t) * HD + d]);\n"
            "float gv = static_cast<float>(fused[(size_t)t * FUSED_STRIDE + (h * 2 + 1) * HD + d]);\n"
            "out[(size_t)t * H * HD + col] = static_cast<T>(av / (1.0f + metal::exp(-gv)));\n";
        const char* ins[2] = {"attn", "fused"};
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 2);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_qsa_gate_out_k = mlx_fast_metal_kernel_new("bmlx_qsa_gate_out", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Fused HC inject + next grouped RMSNorm in ONE pass!
        // Grid: (HC * 128, B * S, 1), TG: (128, 1, 1)
        static const char* src =
            "uint g = threadgroup_position_in_grid.x;\n"
            "uint row = threadgroup_position_in_grid.y;\n"
            "uint tid = thread_position_in_threadgroup.x;\n"
            "uint sid = tid >> 5;\n"
            "uint lid = tid & 31;\n"
            "constexpr int ELEMS = 16;\n"
            "threadgroup float sm[4];\n"
            "float inj_x = static_cast<float>(down_inj[(size_t)row * (LOWRANK + HC) + LOWRANK + g]) * (1.0f / float(HC));\n"
            "float inj_w = 2.0f / (1.0f + metal::exp(-inj_x));\n"
            "auto hp = hyper + ((size_t)row * HC + g) * D;\n"
            "auto bp = branch + (size_t)row * D;\n"
            "auto sp = scale + (size_t)g * D;\n"
            "device T* oh = out_h + ((size_t)row * HC + g) * D;\n"
            "device T* on = out_norm + ((size_t)row * HC + g) * D;\n"
            "float vals[ELEMS];\n"
            "float ss = 0.0f;\n"
            "for (int i = 0; i < ELEMS; ++i) {\n"
            "  uint d = tid * ELEMS + i;\n"
            "  T hv = static_cast<T>(static_cast<float>(hp[d]) + static_cast<float>(bp[d]) * inj_w);\n"
            "  oh[d] = hv;\n"
            "  float hf = static_cast<float>(hv);\n"
            "  vals[i] = hf;\n"
            "  ss += hf * hf;\n"
            "}\n"
            "ss = simd_sum(ss);\n"
            "if (lid == 0) sm[sid] = ss;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float total = sm[0] + sm[1] + sm[2] + sm[3];\n"
            "float inv = metal::rsqrt(total / float(D) + 1e-6f);\n"
            "for (int i = 0; i < ELEMS; ++i) {\n"
            "  uint d = tid * ELEMS + i;\n"
            "  on[d] = static_cast<T>(vals[i] * inv * sp[d]);\n"
            "}\n";
        const char* ins[4] = {"hyper", "branch", "down_inj", "scale"};
        const char* outs[2] = {"out_h", "out_norm"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 4);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 2);
        g_hc_inject_norm_k = mlx_fast_metal_kernel_new("bmlx_hc_inject_norm", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Multi-row Coalesced Fused HC silu(/4) + 8-bit QMV (up [8192, 256] g64) + sigmoid*normed mean!
        // Reads W_up ONCE for ALL rows in 1..8 (zero extra DRAM bandwidth during speculative verify!).
        // Grid: (2048 * 32, 1, 1), TG: (128, 1, 1) -> 4 columns per TG, 100% coalesced 128B loads!
        static const char* src =
            "threadgroup float x_sh[8][256];\n"
            "uint tid = thread_position_in_threadgroup.x;\n"
            "uint sid = tid >> 5;\n"
            "uint lid = tid & 31;\n"
            "uint d = threadgroup_position_in_grid.x * 4 + sid;\n"
            "int n_rows = rows_arr[0];\n"
            "for (int r = 0; r < n_rows; ++r) {\n"
            "  for (int e = 0; e < 2; ++e) {\n"
            "    uint k = tid * 2 + e;\n"
            "    float v = static_cast<float>(down_inj[(size_t)r * STRIDE + k]) * (1.0f / float(HC));\n"
            "    x_sh[r][k] = static_cast<float>(static_cast<T>(v / (1.0f + metal::exp(-v))));\n"
            "  }\n"
            "}\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (d >= D) return;\n"
            "uint g0 = lid >> 4;\n"
            "uint g1 = g0 + 2;\n"
            "uint b0 = lid * 4;\n"
            "uint b1 = (lid + 32) * 4;\n"
            "float acc[8];\n"
            "for (int r = 0; r < n_rows; ++r) acc[r] = 0.0f;\n"
            "for (int g = 0; g < HC; ++g) {\n"
            "  size_t wrow = (size_t)g * D + d;\n"
            "  auto wp = w + wrow * 64;\n"
            "  auto sp = scales + wrow * 4;\n"
            "  auto bp = biases + wrow * 4;\n"
            "  uint32_t p0 = wp[lid];\n"
            "  uint32_t p1 = wp[lid + 32];\n"
            "  float s0 = static_cast<float>(sp[g0]), bi0 = static_cast<float>(bp[g0]);\n"
            "  float s1 = static_cast<float>(sp[g1]), bi1 = static_cast<float>(bp[g1]);\n"
            "  float w0 = float(p0 & 0xFFu) * s0 + bi0;\n"
            "  float w1 = float((p0 >> 8) & 0xFFu) * s0 + bi0;\n"
            "  float w2 = float((p0 >> 16) & 0xFFu) * s0 + bi0;\n"
            "  float w3 = float((p0 >> 24) & 0xFFu) * s0 + bi0;\n"
            "  float w4 = float(p1 & 0xFFu) * s1 + bi1;\n"
            "  float w5 = float((p1 >> 8) & 0xFFu) * s1 + bi1;\n"
            "  float w6 = float((p1 >> 16) & 0xFFu) * s1 + bi1;\n"
            "  float w7 = float((p1 >> 24) & 0xFFu) * s1 + bi1;\n"
            "  for (int r = 0; r < n_rows; ++r) {\n"
            "    float part = w0 * x_sh[r][b0] + w1 * x_sh[r][b0 + 1] + w2 * x_sh[r][b0 + 2] + w3 * x_sh[r][b0 + 3]\n"
            "               + w4 * x_sh[r][b1] + w5 * x_sh[r][b1 + 1] + w6 * x_sh[r][b1 + 2] + w7 * x_sh[r][b1 + 3];\n"
            "    float dot = simd_sum(part);\n"
            "    if (lid == 0) {\n"
            "      float mw = 1.0f / (1.0f + metal::exp(-dot));\n"
            "      acc[r] += mw * static_cast<float>(normed[((size_t)r * HC + g) * D + d]);\n"
            "    }\n"
            "  }\n"
            "}\n"
            "if (lid == 0) {\n"
            "  for (int r = 0; r < n_rows; ++r) {\n"
            "    out[(size_t)r * D + d] = static_cast<T>(acc[r] * (1.0f / float(HC)));\n"
            "  }\n"
            "}\n";
        const char* ins[6] = {"down_inj", "w", "scales", "biases", "normed", "rows_arr"};
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 6);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_hc_up_mix_q8_k = mlx_fast_metal_kernel_new("bmlx_hc_up_mix_q8", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Fused QSA QKV+Idx split + RMSNorm(1+w) + NeoX RoPE(rotary_dims=64) + transpose!
        // Grid: (21 * 32, S, 1), TG: (32, 1, 1) -> 1 simdgroup per head:
        //   0..15  -> q head h (offset h*512 in fused), RMSNorm + RoPE -> out_q [1, 16, S, 256]
        //   16..17 -> k head h-16 (offset 8192 + (h-16)*256), RMSNorm + RoPE -> out_k [1, 2, S, 256]
        //   18..19 -> v head h-18 (offset 8704 + (h-18)*256) -> out_v [1, 2, S, 256]
        //   20     -> raw_idx_k (offset 9216 + 4*128, 128 dims) -> out_ik [1, S, 128]
        static const char* src =
            "uint h_all = threadgroup_position_in_grid.x;\n"
            "uint t = threadgroup_position_in_grid.y;\n"
            "uint S = threads_per_grid.y;\n"
            "uint lid = thread_index_in_simdgroup;\n"
            "threadgroup float sh[256];\n"
            "if (h_all < 18) {\n"
            "  bool is_q = (h_all < 16);\n"
            "  uint h = is_q ? h_all : (h_all - 16);\n"
            "  size_t src_off = (size_t)t * FUSED_STRIDE + (is_q ? (size_t)h * 512 : (8192 + (size_t)h * 256));\n"
            "  auto sc = is_q ? q_scale : k_scale;\n"
            "  float ss = 0.0f;\n"
            "  for (int e = 0; e < 8; ++e) {\n"
            "    uint d = lid * 8 + e;\n"
            "    float v = static_cast<float>(fused[src_off + d]);\n"
            "    sh[d] = v;\n"
            "    ss += v * v;\n"
            "  }\n"
            "  ss = simd_sum(ss);\n"
            "  float inv = metal::rsqrt(ss * (1.0f / 256.0f) + 1e-6f);\n"
            "  for (int e = 0; e < 8; ++e) {\n"
            "    uint d = lid * 8 + e;\n"
            "    sh[d] = static_cast<float>(static_cast<T>(sh[d] * inv * sc[d]));\n"
            "  }\n"
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  float pos = float(past_len[0] + int(t));\n"
            "  device T* dst = (is_q ? out_q : out_k) + ((size_t)h * S + t) * 256;\n"
            "  // NeoX RoPE on first 64 dims: lid in 0..31 handles pair (lid, lid + 32)\n"
            "  float freq = metal::pow(10000000.0f, -float(lid * 2) * (1.0f / 64.0f));\n"
            "  float ang = pos * freq;\n"
            "  float c = metal::cos(ang);\n"
            "  float s = metal::sin(ang);\n"
            "  float x1 = sh[lid];\n"
            "  float x2 = sh[lid + 32];\n"
            "  dst[lid] = static_cast<T>(x1 * c - x2 * s);\n"
            "  dst[lid + 32] = static_cast<T>(x2 * c + x1 * s);\n"
            "  for (uint d = 64 + lid; d < 256; d += 32) {\n"
            "    dst[d] = static_cast<T>(sh[d]);\n"
            "  }\n"
            "} else if (h_all < 20) {\n"
            "  uint h = h_all - 18;\n"
            "  size_t src_off = (size_t)t * FUSED_STRIDE + 8704 + (size_t)h * 256;\n"
            "  device T* dst = out_v + ((size_t)h * S + t) * 256;\n"
            "  for (int e = 0; e < 8; ++e) {\n"
            "    uint d = lid * 8 + e;\n"
            "    dst[d] = fused[src_off + d];\n"
            "  }\n"
            "} else {\n"
            "  size_t src_off = (size_t)t * FUSED_STRIDE + 9216 + 512;\n"
            "  device T* dst = out_ik + (size_t)t * 128;\n"
            "  for (int e = 0; e < 4; ++e) {\n"
            "    uint d = lid * 4 + e;\n"
            "    dst[d] = fused[src_off + d];\n"
            "  }\n"
            "}\n";
        const char* ins[4] = {"fused", "q_scale", "k_scale", "past_len"};
        const char* outs[4] = {"out_q", "out_k", "out_v", "out_ik"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 4);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 4);
        g_qsa_qkv_prep_k = mlx_fast_metal_kernel_new("bmlx_qsa_qkv_prep", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Exact GDN verify update for T <= 8 tokens returning BOTH y [1,T,32,128] AND all_states [T,32,128,128]!
        // Grid: (32 * 128 * 32, 1, 1), TG: (32, 1, 1) -> 1 simdgroup per (h, dv), 4 fp32 regs/thread!
        static const char* src =
            "uint idx = threadgroup_position_in_grid.x;\n"
            "uint h = idx >> 7;\n"
            "uint dv = idx & 127;\n"
            "uint kh = h >> 1;\n"
            "uint lid = thread_index_in_simdgroup;\n"
            "int T_LEN = t_len[0];\n"
            "auto sp = init_st + ((size_t)h * 128 + dv) * 128 + lid * 4;\n"
            "float s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3];\n"
            "for (int t = 0; t < T_LEN; ++t) {\n"
            "  float gt = g[(size_t)t * 32 + h];\n"
            "  float bt = static_cast<float>(beta[(size_t)t * 32 + h]);\n"
            "  float vt = static_cast<float>(v[((size_t)t * 32 + h) * 128 + dv]);\n"
            "  auto kp = k + ((size_t)t * 16 + kh) * 128 + lid * 4;\n"
            "  auto qp = q + ((size_t)t * 16 + kh) * 128 + lid * 4;\n"
            "  float k0 = static_cast<float>(kp[0]), k1 = static_cast<float>(kp[1]);\n"
            "  float k2 = static_cast<float>(kp[2]), k3 = static_cast<float>(kp[3]);\n"
            "  float q0 = static_cast<float>(qp[0]), q1 = static_cast<float>(qp[1]);\n"
            "  float q2 = static_cast<float>(qp[2]), q3 = static_cast<float>(qp[3]);\n"
            "  s0 *= gt; s1 *= gt; s2 *= gt; s3 *= gt;\n"
            "  float kv = simd_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);\n"
            "  float delta = (vt - kv) * bt;\n"
            "  s0 += k0 * delta; s1 += k1 * delta; s2 += k2 * delta; s3 += k3 * delta;\n"
            "  float yv = simd_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3);\n"
            "  if (lid == 0) {\n"
            "    out_y[((size_t)t * 32 + h) * 128 + dv] = static_cast<T>(yv);\n"
            "  }\n"
            "  device float* dst = all_st + (((size_t)t * 32 + h) * 128 + dv) * 128 + lid * 4;\n"
            "  dst[0] = s0; dst[1] = s1; dst[2] = s2; dst[3] = s3;\n"
            "}\n";
        const char* ins[7] = {"q", "k", "v", "g", "beta", "init_st", "t_len"};
        const char* outs[2] = {"out_y", "all_st"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 7);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 2);
        g_gdn_verify_k = mlx_fast_metal_kernel_new("bmlx_gdn_verify_states", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // DFlash2 GroupedDynamicCausalConv prepare (K=2, group_size=16, D=2048, groups=128)
        // dyn: [1, L, 512] = [part(2), offset(2), groups(128)], base: [2, 2, 2048]
        static const char* src =
            "uint d = thread_position_in_grid.x;\n"
            "uint t = thread_position_in_grid.y;\n"
            "if (d >= 2048) return;\n"
            "uint grp = d >> 4;\n"
            "float k0 = static_cast<float>(base[d]) + static_cast<float>(dyn[(size_t)t * 512 + grp]);\n"
            "float acc = k0 * static_cast<float>(hidden[(size_t)t * 2048 + d]);\n"
            "if (t > 0) {\n"
            "  float k1 = static_cast<float>(base[2048 + d]) + static_cast<float>(dyn[(size_t)t * 512 + 128 + grp]);\n"
            "  acc += k1 * static_cast<float>(hidden[(size_t)(t - 1) * 2048 + d]);\n"
            "}\n"
            "out[(size_t)t * 2048 + d] = static_cast<T>(acc);\n";
        const char* ins[3] = {"hidden", "dyn", "base"};
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 3);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_dflash2_conv_prep_k = mlx_fast_metal_kernel_new("bmlx_dflash2_conv_prep", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // DFlash2 GroupedDynamicCausalConv finish + residual add (part=1 in base & dyn)
        static const char* src =
            "uint d = thread_position_in_grid.x;\n"
            "uint t = thread_position_in_grid.y;\n"
            "if (d >= 2048) return;\n"
            "uint grp = d >> 4;\n"
            "float k0 = static_cast<float>(base[4096 + d]) + static_cast<float>(dyn[(size_t)t * 512 + 256 + grp]);\n"
            "float acc = k0 * static_cast<float>(hidden[(size_t)t * 2048 + d]);\n"
            "if (t > 0) {\n"
            "  float k1 = static_cast<float>(base[6144 + d]) + static_cast<float>(dyn[(size_t)t * 512 + 384 + grp]);\n"
            "  acc += k1 * static_cast<float>(hidden[(size_t)(t - 1) * 2048 + d]);\n"
            "}\n"
            "out[(size_t)t * 2048 + d] = static_cast<T>(static_cast<float>(residual[(size_t)t * 2048 + d]) + acc);\n";
        const char* ins[4] = {"residual", "hidden", "dyn", "base"};
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 4);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_dflash2_conv_fin_k = mlx_fast_metal_kernel_new("bmlx_dflash2_conv_fin_add", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Stage 1 fast top-16 over vocab V=248320: 32 blocks/row x 128 threads/block -> [L, 32, 16] (f32, i32)!
        static const char* src =
            "uint blk = threadgroup_position_in_grid.x;\n"
            "uint row = threadgroup_position_in_grid.y;\n"
            "uint tid = thread_position_in_threadgroup.x;\n"
            "int V = v_arr[0];\n"
            "int chunk = (V + 31) / 32;\n"
            "int start = int(blk) * chunk;\n"
            "int stop = metal::min(start + chunk, V);\n"
            "float tv[4] = {-3.402823466e38f, -3.402823466e38f, -3.402823466e38f, -3.402823466e38f};\n"
            "int ti[4] = {0, 0, 0, 0};\n"
            "auto lp = logits + (size_t)row * V;\n"
            "for (int i = start + int(tid); i < stop; i += 128) {\n"
            "  float x = static_cast<float>(lp[i]);\n"
            "  if (x > tv[3]) {\n"
            "    int j = 3;\n"
            "    while (j > 0 && x > tv[j - 1]) {\n"
            "      tv[j] = tv[j - 1]; ti[j] = ti[j - 1]; --j;\n"
            "    }\n"
            "    tv[j] = x; ti[j] = i;\n"
            "  }\n"
            "}\n"
            "threadgroup float sh_v[512];\n"
            "threadgroup int sh_i[512];\n"
            "for (int e = 0; e < 4; ++e) {\n"
            "  sh_v[tid * 4 + e] = tv[e];\n"
            "  sh_i[tid * 4 + e] = ti[e];\n"
            "}\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (tid < 32) {\n"
            "  float lv[16]; int li[16];\n"
            "  for (int e = 0; e < 16; ++e) {\n"
            "    lv[e] = sh_v[tid * 16 + e];\n"
            "    li[e] = sh_i[tid * 16 + e];\n"
            "  }\n"
            "  for (int k = 0; k < 16; ++k) {\n"
            "    float bm = -3.402823466e38f;\n"
            "    int be = -1;\n"
            "    int bi = 0x7FFFFFFF;\n"
            "    for (int e = 0; e < 16; ++e) {\n"
            "      if (lv[e] > bm || (lv[e] == bm && li[e] < bi)) { bm = lv[e]; be = e; bi = li[e]; }\n"
            "    }\n"
            "    float gmax = simd_max(bm);\n"
            "    uint cand = (bm == gmax && be >= 0) ? uint(bi) : 0xFFFFFFFFu;\n"
            "    uint win = simd_min(cand);\n"
            "    if (be >= 0 && uint(bi) == win) lv[be] = -3.402823466e38f;\n"
            "    if (tid == 0) {\n"
            "      size_t dst = ((size_t)row * 32 + blk) * 16 + k;\n"
            "      out_v[dst] = gmax;\n"
            "      out_i[dst] = int(win);\n"
            "    }\n"
            "  }\n"
            "}\n";
        const char* ins[2] = {"logits", "v_arr"};
        const char* outs[2] = {"out_v", "out_i"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 2);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 2);
        g_dflash2_topk_s1_k = mlx_fast_metal_kernel_new("bmlx_dflash2_topk_s1", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Stage 2: Exact global top-16 reduction from [L, 32, 16] + DFlash2 CandidateSelector path decode in ONE 32-thread simdgroup!
        static const char* src =
            "uint lid = thread_index_in_simdgroup;\n"
            "int L = l_arr[0];\n"
            "int pred = anchor[0];\n"
            "for (int p = 0; p < L; ++p) {\n"
            "  float lv[16]; int li[16];\n"
            "  size_t base = ((size_t)p * 32 + lid) * 16;\n"
            "  for (int e = 0; e < 16; ++e) {\n"
            "    lv[e] = part_v[base + e];\n"
            "    li[e] = part_i[base + e];\n"
            "  }\n"
            "  float top_v[16]; int top_i[16];\n"
            "  for (int k = 0; k < 16; ++k) {\n"
            "    float bm = -3.402823466e38f;\n"
            "    int be = -1; int bi = 0x7FFFFFFF;\n"
            "    for (int e = 0; e < 16; ++e) {\n"
            "      if (lv[e] > bm || (lv[e] == bm && li[e] < bi)) { bm = lv[e]; be = e; bi = li[e]; }\n"
            "    }\n"
            "    float gmax = simd_max(bm);\n"
            "    uint cand = (bm == gmax && be >= 0) ? uint(bi) : 0xFFFFFFFFu;\n"
            "    uint win = simd_min(cand);\n"
            "    if (be >= 0 && uint(bi) == win) lv[be] = -3.402823466e38f;\n"
            "    top_v[k] = gmax;\n"
            "    top_i[k] = int(win);\n"
            "  }\n"
            "  float ph[8];\n"
            "  auto pp = pred_cb + (size_t)pred * 256 + lid * 8;\n"
            "  auto hp = h_proj + (size_t)p * 256 + lid * 8;\n"
            "  for (int e = 0; e < 8; ++e) {\n"
            "    ph[e] = static_cast<float>(pp[e]) * static_cast<float>(hp[e]);\n"
            "  }\n"
            "  float best_score = -3.402823466e38f;\n"
            "  int best_id = 0;\n"
            "  for (int k = 0; k < 16; ++k) {\n"
            "    int cid = top_i[k];\n"
            "    auto sp = succ_cb + (size_t)cid * 256 + lid * 8;\n"
            "    float dot = 0.0f;\n"
            "    for (int e = 0; e < 8; ++e) dot += ph[e] * static_cast<float>(sp[e]);\n"
            "    dot = simd_sum(dot);\n"
            "    float sc = top_v[k] + dot;\n"
            "    if (sc > best_score) { best_score = sc; best_id = cid; }\n"
            "  }\n"
            "  pred = simd_broadcast_first(best_id);\n"
            "  if (lid == 0) out_ids[p] = pred;\n"
            "}\n";
        const char* ins[7] = {"h_proj", "part_v", "part_i", "pred_cb", "succ_cb", "anchor", "l_arr"};
        const char* outs[1] = {"out_ids"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 7);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_dflash2_select_k = mlx_fast_metal_kernel_new("bmlx_dflash2_select_v2", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Fused DFlash2 proposal QKV split + 1-centered RMSNorm(128) + full NeoX RoPE(128) + transpose!
        // Input: qkv [1, L, 2560], q_norm [128], k_norm [128], off_arr [1] i32
        // Outputs: out_q [1, 16, L, 128], out_k [1, 2, L, 128], out_v [1, 2, L, 128]
        // Grid: (20 * 32, L, 1), TG: (32, 1, 1) -> 1 simdgroup per head (128 dims = 4 elems/thread)
        static const char* src =
            "uint h_all = threadgroup_position_in_grid.x;\n"
            "uint t = threadgroup_position_in_grid.y;\n"
            "uint L = threads_per_grid.y;\n"
            "uint lid = thread_index_in_simdgroup;\n"
            "threadgroup float sh[128];\n"
            "if (h_all < 18) {\n"
            "  bool is_q = (h_all < 16);\n"
            "  uint h = is_q ? h_all : (h_all - 16);\n"
            "  size_t src_off = (size_t)t * 2560 + (is_q ? (size_t)h * 128 : (2048 + (size_t)h * 128));\n"
            "  auto nw = is_q ? q_norm : k_norm;\n"
            "  float ss = 0.0f;\n"
            "  for (int e = 0; e < 4; ++e) {\n"
            "    uint d = lid * 4 + e;\n"
            "    float v = static_cast<float>(qkv[src_off + d]);\n"
            "    sh[d] = v;\n"
            "    ss += v * v;\n"
            "  }\n"
            "  ss = simd_sum(ss);\n"
            "  float inv = metal::rsqrt(ss * (1.0f / 128.0f) + 1e-6f);\n"
            "  for (int e = 0; e < 4; ++e) {\n"
            "    uint d = lid * 4 + e;\n"
            "    sh[d] = static_cast<float>(static_cast<T>(sh[d] * inv * static_cast<float>(nw[d])));\n"
            "  }\n"
            "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  float pos = float(off_arr[0] + int(t));\n"
            "  device T* dst = (is_q ? out_q : out_k) + ((size_t)h * L + t) * 128;\n"
            "  // Full NeoX RoPE on 128 dims: 2 pairs per thread (j = lid and j = lid + 32)\n"
            "  for (int p = 0; p < 2; ++p) {\n"
            "    uint j = lid + uint(p) * 32;\n"
            "    float freq = metal::pow(10000000.0f, -float(j * 2) * (1.0f / 128.0f));\n"
            "    float ang = pos * freq;\n"
            "    float c = metal::cos(ang);\n"
            "    float s = metal::sin(ang);\n"
            "    float x1 = sh[j];\n"
            "    float x2 = sh[j + 64];\n"
            "    dst[j] = static_cast<T>(x1 * c - x2 * s);\n"
            "    dst[j + 64] = static_cast<T>(x2 * c + x1 * s);\n"
            "  }\n"
            "} else {\n"
            "  uint h = h_all - 18;\n"
            "  size_t src_off = (size_t)t * 2560 + 2304 + (size_t)h * 128;\n"
            "  device T* dst = out_v + ((size_t)h * L + t) * 128;\n"
            "  for (int e = 0; e < 4; ++e) {\n"
            "    uint d = lid * 4 + e;\n"
            "    dst[d] = qkv[src_off + d];\n"
            "  }\n"
            "}\n";
        const char* ins[4] = {"qkv", "q_norm", "k_norm", "off_arr"};
        const char* outs[3] = {"out_q", "out_k", "out_v"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 4);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 3);
        g_dflash2_qkv_prep_k = mlx_fast_metal_kernel_new("bmlx_dflash2_qkv_prep", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Ultra-fast 64-thread bitonic sort for MoE speculative verify (total_idx <= 64, K=8)!
        // Produces sorted_inds [N], tok_order [N] (lhs_indices), inv_order [N] in ONE 2-us Metal kernel!
        static const char* src =
            "uint tid = thread_position_in_threadgroup.x;\n"
            "int N = n_arr[0];\n"
            "threadgroup uint keys[64];\n"
            "if (int(tid) < N) {\n"
            "  uint e = uint(inds[tid]);\n"
            "  keys[tid] = (e << 8) | tid;\n"
            "} else {\n"
            "  keys[tid] = 0xFFFFFFFFu;\n"
            "}\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "for (uint k = 2; k <= 64; k <<= 1) {\n"
            "  for (uint j = k >> 1; j > 0; j >>= 1) {\n"
            "    uint ixj = tid ^ j;\n"
            "    if (ixj > tid) {\n"
            "      uint a = keys[tid];\n"
            "      uint b = keys[ixj];\n"
            "      bool asc = ((tid & k) == 0);\n"
            "      if ((asc && a > b) || (!asc && a < b)) {\n"
            "        keys[tid] = b;\n"
            "        keys[ixj] = a;\n"
            "      }\n"
            "    }\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "  }\n"
            "}\n"
            "if (int(tid) < N) {\n"
            "  uint key = keys[tid];\n"
            "  uint orig = key & 0xFFu;\n"
            "  sorted_inds[tid] = int(key >> 8);\n"
            "  tok_order[tid] = int(orig >> 3);\n"
            "  inv_order[orig] = int(tid);\n"
            "}\n";
        const char* ins[2] = {"inds", "n_arr"};
        const char* outs[3] = {"sorted_inds", "tok_order", "inv_order"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 2);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 3);
        g_moe_sort64_k = mlx_fast_metal_kernel_new("bmlx_moe_sort64", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
    {
        // Fused MoE unsort + weighted combine + shared expert residual!
        // Reads y_sorted directly via inv_order[row * 8 + k] (ZERO unsort copy!).
        static const char* src =
            "uint d = thread_position_in_grid.x;\n"
            "uint row = thread_position_in_grid.y;\n"
            "if (d >= D) return;\n"
            "auto sp = scores + (size_t)row * 8;\n"
            "auto invp = inv_order + (size_t)row * 8;\n"
            "float acc = 0.0f;\n"
            "for (int k = 0; k < 8; ++k) {\n"
            "  int src_idx = invp[k];\n"
            "  acc += static_cast<float>(y_sorted[(size_t)src_idx * D + d]) * static_cast<float>(sp[k]);\n"
            "}\n"
            "float sg = static_cast<float>(sh_gate[row]);\n"
            "float sh_s = 1.0f / (1.0f + metal::exp(-sg));\n"
            "acc += sh_s * static_cast<float>(sh_y[(size_t)row * D + d]);\n"
            "out[(size_t)row * D + d] = static_cast<T>(acc);\n";
        const char* ins[5] = {"y_sorted", "inv_order", "scores", "sh_y", "sh_gate"};
        const char* outs[1] = {"out"};
        mlx_vector_string vi = mlx_vector_string_new_data(ins, 5);
        mlx_vector_string vo = mlx_vector_string_new_data(outs, 1);
        g_moe_combine_inv_k = mlx_fast_metal_kernel_new("bmlx_moe_combine8_inv", vi, vo, src, "", true, false);
        mlx_vector_string_free(vi);
        mlx_vector_string_free(vo);
    }
}

uint64_t bmlx_qwen4_hc_down_silu(uint64_t down_out_h, int32_t hc_count, int32_t lowrank) {
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array inp = to_arr(down_out_h);
    mlx_dtype dt = mlx_array_dtype(inp);
    const int* sh = mlx_array_shape(inp);
    int B = sh[0], S = sh[1], stride = sh[2];
    int rows = B * S;
    int osh[3] = {B, S, lowrank};
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, lowrank, rows, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, lowrank < 256 ? lowrank : 256, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "LOWRANK", lowrank);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "STRIDE", stride);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", hc_count);
    mlx_vector_array vi = mlx_vector_array_new_value(inp);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_hc_down_silu_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

uint64_t bmlx_qwen4_hc_inject_fused(uint64_t hyper_h, uint64_t branch_h, uint64_t down_inj_h, int32_t lowrank, int32_t hc_count, int32_t hidden_size) {
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array hyper = to_arr(hyper_h);
    mlx_dtype dt = mlx_array_dtype(hyper);
    const int* hsh = mlx_array_shape(hyper);
    int B = hsh[0], S = hsh[1], D_all = hsh[2];
    int rows = B * S;
    int osh[3] = {B, S, D_all};
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, hidden_size, rows, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "LOWRANK", lowrank);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", hc_count);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", hidden_size);
    mlx_array ins[3] = {hyper, to_arr(branch_h), to_arr(down_inj_h)};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 3);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_hc_inject_fused_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

int32_t bmlx_qwen4_gdn_fused_prep(
    uint64_t fused_h, uint64_t conv_st_or_0, uint64_t cw_h,
    uint64_t a_log_h, uint64_t dt_bias_h,
    int32_t num_k_heads, int32_t num_v_heads, int32_t head_dim, int32_t conv_kernel,
    uint64_t* out_new_conv, uint64_t* out_q, uint64_t* out_k, uint64_t* out_v,
    uint64_t* out_g, uint64_t* out_beta
) {
    (void)num_k_heads; (void)head_dim; (void)conv_kernel;
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array fused = to_arr(fused_h);
    mlx_dtype dt = mlx_array_dtype(fused);
    const int* fsh = mlx_array_shape(fused);
    int B = fsh[0], S = fsh[1], stride = fsh[2];

    mlx_array cst = mlx_array_new();
    bool owned_cst = false;
    if (conv_st_or_0 != 0) {
        mlx_array_free(cst);
        cst = to_arr(conv_st_or_0);
    } else {
        int z_sh[3] = {B, 3, 8192};
        mlx_zeros(&cst, z_sh, 3, dt, gpu_s());
        owned_cst = true;
    }

    // Kernel 1: conv_state update + conv1d + SiLU + L2-norm(q, k) + v
    mlx_fast_metal_kernel_config cfg1 = mlx_fast_metal_kernel_config_new();
    int st_sh[3] = {B, 3, 8192};
    int qk_sh[4] = {B, S, 16, 128};
    int v_sh[4] = {B, S, 32, 128};
    mlx_fast_metal_kernel_config_add_output_arg(cfg1, st_sh, 3, dt);
    mlx_fast_metal_kernel_config_add_output_arg(cfg1, qk_sh, 4, dt);
    mlx_fast_metal_kernel_config_add_output_arg(cfg1, qk_sh, 4, dt);
    mlx_fast_metal_kernel_config_add_output_arg(cfg1, v_sh, 4, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg1, 64 * 32, S, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg1, 32, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg1, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg1, "FUSED_STRIDE", stride);

    mlx_array ins1[3] = {fused, cst, to_arr(cw_h)};
    mlx_vector_array vi1 = mlx_vector_array_new_data(ins1, 3);
    mlx_vector_array vo1 = mlx_vector_array_new();
    int rc1 = mlx_fast_metal_kernel_apply(&vo1, g_gdn_conv_silu_k, vi1, cfg1, gpu_s());
    mlx_vector_array_free(vi1);
    mlx_fast_metal_kernel_config_free(cfg1);
    if (owned_cst) mlx_array_free(cst);
    if (rc1 != 0) { mlx_vector_array_free(vo1); return rc1; }

    mlx_array nst = mlx_array_new(), q = mlx_array_new(), k = mlx_array_new(), v = mlx_array_new();
    mlx_vector_array_get(&nst, vo1, 0);
    mlx_vector_array_get(&q, vo1, 1);
    mlx_vector_array_get(&k, vo1, 2);
    mlx_vector_array_get(&v, vo1, 3);
    mlx_vector_array_free(vo1);

    // Kernel 2: g (f32) and beta (dt) from fused offsets 12288 / 12320
    mlx_fast_metal_kernel_config cfg2 = mlx_fast_metal_kernel_config_new();
    int gb_sh[3] = {B, S, num_v_heads};
    int total = B * S * num_v_heads;
    mlx_fast_metal_kernel_config_add_output_arg(cfg2, gb_sh, 3, MLX_FLOAT32);
    mlx_fast_metal_kernel_config_add_output_arg(cfg2, gb_sh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg2, total, 1, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg2, total < 256 ? total : 256, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg2, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg2, "H", num_v_heads);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg2, "FUSED_STRIDE", stride);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg2, "B_OFF", 12288);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg2, "A_OFF", 12320);

    mlx_array ins2[3] = {fused, to_arr(a_log_h), to_arr(dt_bias_h)};
    mlx_vector_array vi2 = mlx_vector_array_new_data(ins2, 3);
    mlx_vector_array vo2 = mlx_vector_array_new();
    int rc2 = mlx_fast_metal_kernel_apply(&vo2, g_gdn_g_beta_k, vi2, cfg2, gpu_s());
    mlx_vector_array_free(vi2);
    mlx_fast_metal_kernel_config_free(cfg2);
    if (rc2 != 0) {
        mlx_vector_array_free(vo2);
        mlx_array_free(nst); mlx_array_free(q); mlx_array_free(k); mlx_array_free(v);
        return rc2;
    }

    mlx_array g = mlx_array_new(), beta = mlx_array_new();
    mlx_vector_array_get(&g, vo2, 0);
    mlx_vector_array_get(&beta, vo2, 1);
    mlx_vector_array_free(vo2);

    *out_new_conv = from_arr(nst);
    *out_q = from_arr(q);
    *out_k = from_arr(k);
    *out_v = from_arr(v);
    *out_g = from_arr(g);
    *out_beta = from_arr(beta);
    return 0;
}

uint64_t bmlx_qwen4_rmsnorm_gated_offset(uint64_t y_h, uint64_t fused_h, uint64_t weight_h, int32_t z_offset, int32_t fused_stride) {
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array y = to_arr(y_h);
    mlx_dtype dt = mlx_array_dtype(y);
    const int* ysh = mlx_array_shape(y);
    int B = ysh[0], S = ysh[1], Hv = ysh[2], Dv = ysh[3];
    int rows = B * S * Hv;
    int osh[3] = {B, S, Hv * Dv};
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, rows * 32, 1, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "Z_OFF", z_offset);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "FUSED_STRIDE", fused_stride);
    mlx_array ins[3] = {y, to_arr(fused_h), to_arr(weight_h)};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 3);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_rmsnorm_gated_off_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

int32_t bmlx_qwen4_moe_router_topk(uint64_t logits_h, uint64_t* out_inds, uint64_t* out_scores) {
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array logits = to_arr(logits_h);
    mlx_dtype dt = mlx_array_dtype(logits);
    const int* sh = mlx_array_shape(logits);
    int B = sh[0], S = sh[1];
    int rows = B * S;
    int osh[3] = {B, S, 8};
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, MLX_INT32);
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, rows * 32, 1, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_vector_array vi = mlx_vector_array_new_value(logits);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_router_topk_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return rc; }
    mlx_array inds = mlx_array_new(), scores = mlx_array_new();
    mlx_vector_array_get(&inds, vo, 0);
    mlx_vector_array_get(&scores, vo, 1);
    mlx_vector_array_free(vo);
    *out_inds = from_arr(inds);
    *out_scores = from_arr(scores);
    return 0;
}

uint64_t bmlx_qwen4_swiglu_fused(uint64_t gu_h) {
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array gu = to_arr(gu_h);
    mlx_dtype dt = mlx_array_dtype(gu);
    const int* sh = mlx_array_shape(gu);
    int B = sh[0], S = sh[1], H = sh[2] / 2;
    int rows = B * S;
    int osh[3] = {B, S, H};
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, H, rows, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, H < 256 ? H : 256, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", H);
    mlx_vector_array vi = mlx_vector_array_new_value(gu);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_swiglu_fused_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

static mlx_array apply_swiglu_pair(mlx_array a, mlx_array b) {
    ensure_qwen4_v2_kernels();
    mlx_dtype dt = mlx_array_dtype(a);
    size_t nd = mlx_array_ndim(a);
    const int* sh = mlx_array_shape(a);
    int total = (int)mlx_array_size(a);
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, sh, nd, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, total, 1, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, total < 256 ? total : 256, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_array ins[2] = {a, b};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 2);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_swiglu_pair_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return mlx_array_empty; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return out;
}

uint64_t bmlx_qwen4_moe_full(
    uint64_t x_h, uint64_t inds_h, uint64_t scores_h,
    uint64_t gw, uint64_t gs, uint64_t gb, int32_t g_gs, int32_t g_bits,
    uint64_t uw, uint64_t us, uint64_t ub, int32_t u_gs, int32_t u_bits,
    uint64_t dw, uint64_t ds, uint64_t db, int32_t d_gs, int32_t d_bits,
    uint64_t sh_y_h, uint64_t sh_gate_h
) {
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array x = to_arr(x_h);
    mlx_array inds = to_arr(inds_h);
    mlx_array scores = to_arr(scores_h);
    mlx_dtype dt = mlx_array_dtype(x);
    const int* xsh = mlx_array_shape(x);
    const int* ish = mlx_array_shape(inds);
    int B = xsh[0], S = xsh[1], D = xsh[2], K = ish[2];
    int total_toks = B * S;
    int total_idx = total_toks * K;

    mlx_optional_int g_gso = { .value = g_gs, .has_value = true };
    mlx_optional_int g_bto = { .value = g_bits, .has_value = true };
    mlx_optional_int u_gso = { .value = u_gs, .has_value = true };
    mlx_optional_int u_bto = { .value = u_bits, .has_value = true };
    mlx_optional_int d_gso = { .value = d_gs, .has_value = true };
    mlx_optional_int d_bto = { .value = d_bits, .has_value = true };

    mlx_array y_4d = mlx_array_empty;
    if (total_idx >= 64) {
        int flat_sh[1] = {total_idx};
        mlx_array flat_inds = mlx_array_new();
        mlx_reshape(&flat_inds, inds, flat_sh, 1, gpu_s());

        mlx_array order = mlx_array_new();
        mlx_argsort_axis(&order, flat_inds, -1, gpu_s());

        mlx_array sorted_inds = mlx_array_new();
        mlx_take_axis(&sorted_inds, flat_inds, order, 0, gpu_s());
        mlx_array_free(flat_inds);

        mlx_array k_arr = mlx_array_new_int(K);
        mlx_array tok_order = mlx_array_new();
        mlx_floor_divide(&tok_order, order, k_arr, gpu_s());
        mlx_array_free(k_arr);

        int x_flat_sh[3] = {total_toks, 1, D};
        mlx_array x_flat = mlx_array_new();
        mlx_reshape(&x_flat, x, x_flat_sh, 3, gpu_s());

        mlx_array x_sorted = mlx_array_new();
        mlx_take_axis(&x_sorted, x_flat, tok_order, 0, gpu_s());
        mlx_array_free(x_flat);
        mlx_array_free(tok_order);

        int xs_3d[3] = {total_idx, 1, D};
        mlx_array x_in = mlx_array_new();
        mlx_reshape(&x_in, x_sorted, xs_3d, 3, gpu_s());
        mlx_array_free(x_sorted);

        mlx_array hg = mlx_array_new(), hu = mlx_array_new();
        mlx_gather_qmm(&hg, x_in, to_arr(gw), to_arr(gs), to_arr(gb), mlx_array_empty, sorted_inds, true, g_gso, g_bto, "affine", mlx_array_empty, true, gpu_s());
        mlx_gather_qmm(&hu, x_in, to_arr(uw), to_arr(us), to_arr(ub), mlx_array_empty, sorted_inds, true, u_gso, u_bto, "affine", mlx_array_empty, true, gpu_s());
        mlx_array_free(x_in);

        mlx_array h_act = apply_swiglu_pair(hg, hu);
        mlx_array_free(hg);
        mlx_array_free(hu);

        mlx_array y_sorted = mlx_array_new();
        mlx_gather_qmm(&y_sorted, h_act, to_arr(dw), to_arr(ds), to_arr(db), mlx_array_empty, sorted_inds, true, d_gso, d_bto, "affine", mlx_array_empty, true, gpu_s());
        mlx_array_free(h_act);
        mlx_array_free(sorted_inds);

        int y2d_sh[2] = {total_idx, D};
        mlx_array y_s2d = mlx_array_new();
        mlx_reshape(&y_s2d, y_sorted, y2d_sh, 2, gpu_s());
        mlx_array_free(y_sorted);

        mlx_array inv_order = mlx_array_new();
        mlx_zeros(&inv_order, flat_sh, 1, MLX_INT32, gpu_s());
        mlx_array seq = mlx_array_new();
        mlx_arange(&seq, 0.0, (double)total_idx, 1.0, MLX_INT32, gpu_s());
        mlx_array inv_filled = mlx_array_new();
        mlx_put_along_axis(&inv_filled, inv_order, order, seq, 0, gpu_s());
        mlx_array_free(inv_order);
        mlx_array_free(order);
        mlx_array_free(seq);

        mlx_array y_unsorted = mlx_array_new();
        mlx_take_axis(&y_unsorted, y_s2d, inv_filled, 0, gpu_s());
        mlx_array_free(y_s2d);
        mlx_array_free(inv_filled);

        int y4d_sh[4] = {B, S, K, D};
        y_4d = mlx_array_new();
        mlx_reshape(&y_4d, y_unsorted, y4d_sh, 4, gpu_s());
        mlx_array_free(y_unsorted);
    } else {
        int x5d[5] = {B, S, 1, 1, D};
        mlx_array x_in = mlx_array_new();
        mlx_reshape(&x_in, x, x5d, 5, gpu_s());

        mlx_array hg = mlx_array_new(), hu = mlx_array_new();
        mlx_gather_qmm(&hg, x_in, to_arr(gw), to_arr(gs), to_arr(gb), mlx_array_empty, inds, true, g_gso, g_bto, "affine", mlx_array_empty, false, gpu_s());
        mlx_gather_qmm(&hu, x_in, to_arr(uw), to_arr(us), to_arr(ub), mlx_array_empty, inds, true, u_gso, u_bto, "affine", mlx_array_empty, false, gpu_s());
        mlx_array_free(x_in);

        mlx_array h_act = apply_swiglu_pair(hg, hu);
        mlx_array_free(hg);
        mlx_array_free(hu);

        mlx_array y_5d = mlx_array_new();
        mlx_gather_qmm(&y_5d, h_act, to_arr(dw), to_arr(ds), to_arr(db), mlx_array_empty, inds, true, d_gso, d_bto, "affine", mlx_array_empty, false, gpu_s());
        mlx_array_free(h_act);

        y_4d = mlx_array_new();
        mlx_squeeze_axis(&y_4d, y_5d, -2, gpu_s());
        mlx_array_free(y_5d);
    }

    // Fused combine: sum(y_4d * scores) + sigmoid(sh_gate) * sh_y
    int osh[3] = {B, S, D};
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, D, total_toks, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", D);
    mlx_array ins[4] = {y_4d, scores, to_arr(sh_y_h), to_arr(sh_gate_h)};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 4);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_moe_combine_k, vi, cfg, gpu_s());
    mlx_array_free(y_4d);
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

static mlx_array apply_swiglu_concat_nd(mlx_array gu) {
    ensure_qwen4_v2_kernels();
    mlx_dtype dt = mlx_array_dtype(gu);
    size_t nd = mlx_array_ndim(gu);
    const int* sh = mlx_array_shape(gu);
    int osh[8];
    int rows = 1;
    for (size_t i = 0; i + 1 < nd; ++i) {
        osh[i] = sh[i];
        rows *= sh[i];
    }
    int H = sh[nd - 1] / 2;
    osh[nd - 1] = H;
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, nd, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, H, rows, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, H < 256 ? H : 256, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", H);
    mlx_vector_array vi = mlx_vector_array_new_value(gu);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_swiglu_fused_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return mlx_array_empty; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return out;
}

uint64_t bmlx_qwen4_moe_full_gu(
    uint64_t x_h, uint64_t inds_h, uint64_t scores_h,
    uint64_t guw, uint64_t gus, uint64_t gub, int32_t gu_gs, int32_t gu_bits,
    uint64_t dw, uint64_t ds, uint64_t db, int32_t d_gs, int32_t d_bits,
    uint64_t sh_y_h, uint64_t sh_gate_h
) {
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array x = to_arr(x_h);
    mlx_array inds = to_arr(inds_h);
    mlx_array scores = to_arr(scores_h);
    mlx_dtype dt = mlx_array_dtype(x);
    const int* xsh = mlx_array_shape(x);
    const int* ish = mlx_array_shape(inds);
    int B = xsh[0], S = xsh[1], D = xsh[2], K = ish[2];
    int total_toks = B * S;
    int total_idx = total_toks * K;

    mlx_optional_int gu_gso = { .value = gu_gs, .has_value = true };
    mlx_optional_int gu_bto = { .value = gu_bits, .has_value = true };
    mlx_optional_int d_gso = { .value = d_gs, .has_value = true };
    mlx_optional_int d_bto = { .value = d_bits, .has_value = true };

    mlx_array y_4d = mlx_array_empty;
    if (total_idx > 8 && total_idx <= 64 && K == 8) {
        // Ultra-fast speculative verify path: 1 bitonic-sort kernel + lhs_indices gather_qmm + fused unsort-combine!
        int flat_sh[1] = {total_idx};
        mlx_array flat_inds = mlx_array_new();
        mlx_reshape(&flat_inds, inds, flat_sh, 1, gpu_s());

        int n_data[1] = {total_idx};
        int one_sh[1] = {1};
        mlx_array n_arr = mlx_array_new_data(n_data, one_sh, 1, MLX_INT32);

        mlx_fast_metal_kernel_config scfg = mlx_fast_metal_kernel_config_new();
        mlx_fast_metal_kernel_config_add_output_arg(scfg, flat_sh, 1, MLX_INT32);
        mlx_fast_metal_kernel_config_add_output_arg(scfg, flat_sh, 1, MLX_INT32);
        mlx_fast_metal_kernel_config_add_output_arg(scfg, flat_sh, 1, MLX_INT32);
        mlx_fast_metal_kernel_config_set_grid(scfg, 64, 1, 1);
        mlx_fast_metal_kernel_config_set_thread_group(scfg, 64, 1, 1);
        mlx_array sins[2] = {flat_inds, n_arr};
        mlx_vector_array svi = mlx_vector_array_new_data(sins, 2);
        mlx_vector_array svo = mlx_vector_array_new();
        int src_rc = mlx_fast_metal_kernel_apply(&svo, g_moe_sort64_k, svi, scfg, gpu_s());
        mlx_array_free(flat_inds);
        mlx_array_free(n_arr);
        mlx_vector_array_free(svi);
        mlx_fast_metal_kernel_config_free(scfg);
        if (src_rc != 0) { mlx_vector_array_free(svo); return 0; }
        mlx_array sorted_inds = mlx_array_new(), tok_order = mlx_array_new(), inv_order = mlx_array_new();
        mlx_vector_array_get(&sorted_inds, svo, 0);
        mlx_vector_array_get(&tok_order, svo, 1);
        mlx_vector_array_get(&inv_order, svo, 2);
        mlx_vector_array_free(svo);

        int x_flat_sh[3] = {total_toks, 1, D};
        mlx_array x_flat = mlx_array_new();
        mlx_reshape(&x_flat, x, x_flat_sh, 3, gpu_s());

        // For large prefill (total_idx > 64), pre-gathering contiguous x_sorted enables MLX's tiled MMA gather_qmm!
        mlx_array x_sorted = mlx_array_new();
        mlx_take_axis(&x_sorted, x_flat, tok_order, 0, gpu_s());
        mlx_array_free(x_flat);
        mlx_array_free(tok_order);

        int xs_3d[3] = {total_idx, 1, D};
        mlx_array x_in = mlx_array_new();
        mlx_reshape(&x_in, x_sorted, xs_3d, 3, gpu_s());
        mlx_array_free(x_sorted);

        mlx_array hgu = mlx_array_new();
        mlx_gather_qmm(&hgu, x_in, to_arr(guw), to_arr(gus), to_arr(gub), mlx_array_empty, sorted_inds, true, gu_gso, gu_bto, "affine", mlx_array_empty, true, gpu_s());
        mlx_array_free(x_in);

        mlx_array h_act = apply_swiglu_concat_nd(hgu);
        mlx_array_free(hgu);

        mlx_array y_sorted = mlx_array_new();
        mlx_gather_qmm(&y_sorted, h_act, to_arr(dw), to_arr(ds), to_arr(db), mlx_array_empty, sorted_inds, true, d_gso, d_bto, "affine", mlx_array_empty, true, gpu_s());
        mlx_array_free(h_act);
        mlx_array_free(sorted_inds);

        int osh[3] = {B, S, D};
        mlx_fast_metal_kernel_config ccfg = mlx_fast_metal_kernel_config_new();
        mlx_fast_metal_kernel_config_add_output_arg(ccfg, osh, 3, dt);
        mlx_fast_metal_kernel_config_set_grid(ccfg, D, total_toks, 1);
        mlx_fast_metal_kernel_config_set_thread_group(ccfg, 256, 1, 1);
        mlx_fast_metal_kernel_config_add_template_arg_dtype(ccfg, "T", dt);
        mlx_fast_metal_kernel_config_add_template_arg_int(ccfg, "D", D);
        mlx_array cins[5] = {y_sorted, inv_order, scores, to_arr(sh_y_h), to_arr(sh_gate_h)};
        mlx_vector_array cvi = mlx_vector_array_new_data(cins, 5);
        mlx_vector_array cvo = mlx_vector_array_new();
        int crc = mlx_fast_metal_kernel_apply(&cvo, g_moe_combine_inv_k, cvi, ccfg, gpu_s());
        mlx_array_free(y_sorted);
        mlx_array_free(inv_order);
        mlx_vector_array_free(cvi);
        mlx_fast_metal_kernel_config_free(ccfg);
        if (crc != 0) { mlx_vector_array_free(cvo); return 0; }
        mlx_array out = mlx_array_new();
        mlx_vector_array_get(&out, cvo, 0);
        mlx_vector_array_free(cvo);
        return from_arr(out);
    }
    if (total_idx >= 64) {
        int flat_sh[1] = {total_idx};
        mlx_array flat_inds = mlx_array_new();
        mlx_reshape(&flat_inds, inds, flat_sh, 1, gpu_s());

        mlx_array order = mlx_array_new();
        mlx_argsort_axis(&order, flat_inds, -1, gpu_s());

        mlx_array sorted_inds = mlx_array_new();
        mlx_take_axis(&sorted_inds, flat_inds, order, 0, gpu_s());
        mlx_array_free(flat_inds);

        mlx_array k_arr = mlx_array_new_int(K);
        mlx_array tok_order = mlx_array_new();
        mlx_floor_divide(&tok_order, order, k_arr, gpu_s());
        mlx_array_free(k_arr);

        int x_flat_sh[3] = {total_toks, 1, D};
        mlx_array x_flat = mlx_array_new();
        mlx_reshape(&x_flat, x, x_flat_sh, 3, gpu_s());

        // For large prefill (total_idx > 64), pre-gathering contiguous x_sorted enables MLX's tiled MMA gather_qmm!
        mlx_array x_sorted = mlx_array_new();
        mlx_take_axis(&x_sorted, x_flat, tok_order, 0, gpu_s());
        mlx_array_free(x_flat);
        mlx_array_free(tok_order);

        int xs_3d[3] = {total_idx, 1, D};
        mlx_array x_in = mlx_array_new();
        mlx_reshape(&x_in, x_sorted, xs_3d, 3, gpu_s());
        mlx_array_free(x_sorted);

        mlx_array hgu = mlx_array_new();
        mlx_gather_qmm(&hgu, x_in, to_arr(guw), to_arr(gus), to_arr(gub), mlx_array_empty, sorted_inds, true, gu_gso, gu_bto, "affine", mlx_array_empty, true, gpu_s());
        mlx_array_free(x_in);

        mlx_array h_act = apply_swiglu_concat_nd(hgu);
        mlx_array_free(hgu);

        mlx_array y_sorted = mlx_array_new();
        mlx_gather_qmm(&y_sorted, h_act, to_arr(dw), to_arr(ds), to_arr(db), mlx_array_empty, sorted_inds, true, d_gso, d_bto, "affine", mlx_array_empty, true, gpu_s());
        mlx_array_free(h_act);
        mlx_array_free(sorted_inds);

        mlx_array inv_order = mlx_array_new();
        mlx_zeros(&inv_order, flat_sh, 1, MLX_INT32, gpu_s());
        mlx_array seq = mlx_array_new();
        mlx_arange(&seq, 0.0, (double)total_idx, 1.0, MLX_INT32, gpu_s());
        mlx_array inv_filled = mlx_array_new();
        mlx_put_along_axis(&inv_filled, inv_order, order, seq, 0, gpu_s());
        mlx_array_free(inv_order);
        mlx_array_free(order);
        mlx_array_free(seq);

        int osh[3] = {B, S, D};
        mlx_fast_metal_kernel_config ccfg = mlx_fast_metal_kernel_config_new();
        mlx_fast_metal_kernel_config_add_output_arg(ccfg, osh, 3, dt);
        mlx_fast_metal_kernel_config_set_grid(ccfg, D, total_toks, 1);
        mlx_fast_metal_kernel_config_set_thread_group(ccfg, 256, 1, 1);
        mlx_fast_metal_kernel_config_add_template_arg_dtype(ccfg, "T", dt);
        mlx_fast_metal_kernel_config_add_template_arg_int(ccfg, "D", D);
        mlx_array cins[5] = {y_sorted, inv_filled, scores, to_arr(sh_y_h), to_arr(sh_gate_h)};
        mlx_vector_array cvi = mlx_vector_array_new_data(cins, 5);
        mlx_vector_array cvo = mlx_vector_array_new();
        int crc = mlx_fast_metal_kernel_apply(&cvo, g_moe_combine_inv_k, cvi, ccfg, gpu_s());
        mlx_array_free(y_sorted);
        mlx_array_free(inv_filled);
        mlx_vector_array_free(cvi);
        mlx_fast_metal_kernel_config_free(ccfg);
        if (crc != 0) { mlx_vector_array_free(cvo); return 0; }
        mlx_array out = mlx_array_new();
        mlx_vector_array_get(&out, cvo, 0);
        mlx_vector_array_free(cvo);
        return from_arr(out);
    } else {
        int x5d[5] = {B, S, 1, 1, D};
        mlx_array x_in = mlx_array_new();
        mlx_reshape(&x_in, x, x5d, 5, gpu_s());

        mlx_array hgu = mlx_array_new();
        mlx_gather_qmm(&hgu, x_in, to_arr(guw), to_arr(gus), to_arr(gub), mlx_array_empty, inds, true, gu_gso, gu_bto, "affine", mlx_array_empty, false, gpu_s());
        mlx_array_free(x_in);

        mlx_array h_act = apply_swiglu_concat_nd(hgu);
        mlx_array_free(hgu);

        mlx_array y_5d = mlx_array_new();
        mlx_gather_qmm(&y_5d, h_act, to_arr(dw), to_arr(ds), to_arr(db), mlx_array_empty, inds, true, d_gso, d_bto, "affine", mlx_array_empty, false, gpu_s());
        mlx_array_free(h_act);

        y_4d = mlx_array_new();
        mlx_squeeze_axis(&y_4d, y_5d, -2, gpu_s());
        mlx_array_free(y_5d);
    }

    int osh[3] = {B, S, D};
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, D, total_toks, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", D);
    mlx_array ins[4] = {y_4d, scores, to_arr(sh_y_h), to_arr(sh_gate_h)};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 4);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_moe_combine_k, vi, cfg, gpu_s());
    mlx_array_free(y_4d);
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

uint64_t bmlx_qwen4_qsa_gate_out(uint64_t attn_h, uint64_t fused_h, int32_t num_heads, int32_t head_dim, int32_t fused_stride) {
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array attn = to_arr(attn_h);
    mlx_dtype dt = mlx_array_dtype(attn);
    const int* ash = mlx_array_shape(attn);
    int B = ash[0], S = ash[2];
    int cols = num_heads * head_dim;
    int osh[3] = {B, S, cols};
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, cols, S, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", num_heads);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HD", head_dim);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "FUSED_STRIDE", fused_stride);
    mlx_array ins[2] = {attn, to_arr(fused_h)};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 2);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_qsa_gate_out_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

int32_t bmlx_qwen4_hc_inject_and_norm(
    uint64_t hyper_h, uint64_t branch_h, uint64_t down_inj_h, uint64_t next_scale_h,
    int32_t lowrank, int32_t hc_count, int32_t hidden_size,
    uint64_t* out_h, uint64_t* out_norm
) {
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array hyper = to_arr(hyper_h);
    mlx_dtype dt = mlx_array_dtype(hyper);
    const int* hsh = mlx_array_shape(hyper);
    int B = hsh[0], S = hsh[1], D_all = hsh[2];
    int rows = B * S;
    int osh[3] = {B, S, D_all};
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, hc_count * 128, rows, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "LOWRANK", lowrank);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", hc_count);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", hidden_size);
    mlx_array ins[4] = {hyper, to_arr(branch_h), to_arr(down_inj_h), to_arr(next_scale_h)};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 4);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_hc_inject_norm_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return rc; }
    mlx_array oh = mlx_array_new(), on = mlx_array_new();
    mlx_vector_array_get(&oh, vo, 0);
    mlx_vector_array_get(&on, vo, 1);
    mlx_vector_array_free(vo);
    *out_h = from_arr(oh);
    *out_norm = from_arr(on);
    return 0;
}

uint64_t bmlx_qwen4_hc_up_mix_q8(
    uint64_t down_inj_h, uint64_t w_h, uint64_t s_h, uint64_t b_h, uint64_t normed_h,
    int32_t hc_count, int32_t hidden_size
) {
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array di = to_arr(down_inj_h);
    mlx_dtype dt = mlx_array_dtype(di);
    const int* sh = mlx_array_shape(di);
    int B = sh[0], S = sh[1], stride = sh[2];
    int rows = B * S;
    int osh[3] = {B, S, hidden_size};
    int r_data[1] = {rows};
    int r_sh[1] = {1};
    mlx_array r_arr = mlx_array_new_data(r_data, r_sh, 1, MLX_INT32);
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, hidden_size * 32, 1, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "STRIDE", stride);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", hc_count);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", hidden_size);
    mlx_array ins[6] = {di, to_arr(w_h), to_arr(s_h), to_arr(b_h), to_arr(normed_h), r_arr};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 6);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_hc_up_mix_q8_k, vi, cfg, gpu_s());
    mlx_array_free(r_arr);
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

int32_t bmlx_qwen4_qsa_qkv_prep(
    uint64_t fused_h, uint64_t q_scale_h, uint64_t k_scale_h, int32_t past_len,
    uint64_t* out_q, uint64_t* out_k, uint64_t* out_v, uint64_t* out_ik
) {
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array fused = to_arr(fused_h);
    mlx_dtype dt = mlx_array_dtype(fused);
    const int* fsh = mlx_array_shape(fused);
    int B = fsh[0], S = fsh[1], stride = fsh[2];
    int pl_data[1] = {past_len};
    int pl_sh[1] = {1};
    mlx_array pl_arr = mlx_array_new_data(pl_data, pl_sh, 1, MLX_INT32);

    int qsh[4] = {B, 16, S, 256};
    int kvsh[4] = {B, 2, S, 256};
    int iksh[3] = {B, S, 128};
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, qsh, 4, dt);
    mlx_fast_metal_kernel_config_add_output_arg(cfg, kvsh, 4, dt);
    mlx_fast_metal_kernel_config_add_output_arg(cfg, kvsh, 4, dt);
    mlx_fast_metal_kernel_config_add_output_arg(cfg, iksh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, 21 * 32, S, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "FUSED_STRIDE", stride);
    mlx_array ins[4] = {fused, to_arr(q_scale_h), to_arr(k_scale_h), pl_arr};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 4);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_qsa_qkv_prep_k, vi, cfg, gpu_s());
    mlx_array_free(pl_arr);
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return rc; }
    mlx_array oq = mlx_array_new(), ok = mlx_array_new(), ov = mlx_array_new(), oik = mlx_array_new();
    mlx_vector_array_get(&oq, vo, 0);
    mlx_vector_array_get(&ok, vo, 1);
    mlx_vector_array_get(&ov, vo, 2);
    mlx_vector_array_get(&oik, vo, 3);
    mlx_vector_array_free(vo);
    *out_q = from_arr(oq);
    *out_k = from_arr(ok);
    *out_v = from_arr(ov);
    *out_ik = from_arr(oik);
    return 0;
}

int32_t bmlx_qwen4_gdn_verify_update(
    uint64_t q_h, uint64_t k_h, uint64_t v_h, uint64_t g_h, uint64_t beta_h, uint64_t state_h,
    uint64_t* out_y, uint64_t* out_all_states
) {
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array q = to_arr(q_h);
    mlx_dtype dt = mlx_array_dtype(q);
    const int* qsh = mlx_array_shape(q);
    int B = qsh[0], T = qsh[1];
    int tl_data[1] = {T};
    int tl_sh[1] = {1};
    mlx_array tl_arr = mlx_array_new_data(tl_data, tl_sh, 1, MLX_INT32);

    int ysh[4] = {B, T, 32, 128};
    int stsh[4] = {T, 32, 128, 128};
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, ysh, 4, dt);
    mlx_fast_metal_kernel_config_add_output_arg(cfg, stsh, 4, MLX_FLOAT32);
    mlx_fast_metal_kernel_config_set_grid(cfg, 32 * 128 * 32, 1, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);

    mlx_array ins[7] = {q, to_arr(k_h), to_arr(v_h), to_arr(g_h), to_arr(beta_h), to_arr(state_h), tl_arr};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 7);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_gdn_verify_k, vi, cfg, gpu_s());
    mlx_array_free(tl_arr);
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return rc; }
    mlx_array oy = mlx_array_new(), ost = mlx_array_new();
    mlx_vector_array_get(&oy, vo, 0);
    mlx_vector_array_get(&ost, vo, 1);
    mlx_vector_array_free(vo);
    *out_y = from_arr(oy);
    *out_all_states = from_arr(ost);
    return 0;
}

uint64_t bmlx_dflash2_conv_prep(uint64_t hidden_h, uint64_t dyn_h, uint64_t base_h) {
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array h = to_arr(hidden_h);
    mlx_dtype dt = mlx_array_dtype(h);
    const int* sh = mlx_array_shape(h);
    int B = sh[0], L = sh[1], D = sh[2];
    int osh[3] = {B, L, D};
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, D, L, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_array ins[3] = {h, to_arr(dyn_h), to_arr(base_h)};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 3);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_dflash2_conv_prep_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

uint64_t bmlx_dflash2_conv_finish_add(uint64_t residual_h, uint64_t hidden_h, uint64_t dyn_h, uint64_t base_h) {
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array h = to_arr(hidden_h);
    mlx_dtype dt = mlx_array_dtype(h);
    const int* sh = mlx_array_shape(h);
    int B = sh[0], L = sh[1], D = sh[2];
    int osh[3] = {B, L, D};
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, osh, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, D, L, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_array ins[4] = {to_arr(residual_h), h, to_arr(dyn_h), to_arr(base_h)};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 4);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_dflash2_conv_fin_k, vi, cfg, gpu_s());
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo, 0);
    mlx_vector_array_free(vo);
    return from_arr(out);
}

uint64_t bmlx_dflash2_candidate_select(
    uint64_t h_out_h, uint64_t logits_h, int32_t anchor_id,
    uint64_t h_proj_t_h, uint64_t pred_cb_h, uint64_t succ_cb_h, int32_t top_k
) {
    // 2-stage fused Metal top-16 + CandidateSelector (~0.08 ms vs ~2.0 ms argpartition on 248K vocab!)
    (void)top_k;
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array h_out = to_arr(h_out_h);   // [1, L, 2048]
    mlx_array logits = to_arr(logits_h); // [1, L, V]
    mlx_dtype ldt = mlx_array_dtype(logits);
    const int* lsh = mlx_array_shape(logits);
    int L = lsh[1], V = lsh[2];

    int one_sh[1] = {1};
    int v_data[1] = {V};
    mlx_array v_arr = mlx_array_new_data(v_data, one_sh, 1, MLX_INT32);

    // Stage 1: [L, 32, 16] partial top-16
    int psh[3] = {L, 32, 16};
    mlx_fast_metal_kernel_config cfg1 = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg1, psh, 3, MLX_FLOAT32);
    mlx_fast_metal_kernel_config_add_output_arg(cfg1, psh, 3, MLX_INT32);
    mlx_fast_metal_kernel_config_set_grid(cfg1, 32 * 128, L, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg1, 128, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg1, "T", ldt);
    mlx_array ins1[2] = {logits, v_arr};
    mlx_vector_array vi1 = mlx_vector_array_new_data(ins1, 2);
    mlx_vector_array vo1 = mlx_vector_array_new();
    int rc1 = mlx_fast_metal_kernel_apply(&vo1, g_dflash2_topk_s1_k, vi1, cfg1, gpu_s());
    mlx_array_free(v_arr);
    mlx_vector_array_free(vi1);
    mlx_fast_metal_kernel_config_free(cfg1);
    if (rc1 != 0) { mlx_vector_array_free(vo1); return 0; }
    mlx_array part_v = mlx_array_new(), part_i = mlx_array_new();
    mlx_vector_array_get(&part_v, vo1, 0);
    mlx_vector_array_get(&part_i, vo1, 1);
    mlx_vector_array_free(vo1);

    mlx_array h_proj = mlx_array_new(); // [1, L, 256]
    mlx_matmul(&h_proj, h_out, to_arr(h_proj_t_h), gpu_s());

    int a_data[1] = {anchor_id};
    int l_data[1] = {L};
    mlx_array a_arr = mlx_array_new_data(a_data, one_sh, 1, MLX_INT32);
    mlx_array l_arr = mlx_array_new_data(l_data, one_sh, 1, MLX_INT32);

    // Stage 2: Exact global top-16 + bilinear codebook path decode in 1 simdgroup!
    int osh[1] = {L};
    mlx_fast_metal_kernel_config cfg2 = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg2, osh, 1, MLX_INT32);
    mlx_fast_metal_kernel_config_set_grid(cfg2, 32, 1, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg2, 32, 1, 1);
    mlx_array ins2[7] = {h_proj, part_v, part_i, to_arr(pred_cb_h), to_arr(succ_cb_h), a_arr, l_arr};
    mlx_vector_array vi2 = mlx_vector_array_new_data(ins2, 7);
    mlx_vector_array vo2 = mlx_vector_array_new();
    int rc2 = mlx_fast_metal_kernel_apply(&vo2, g_dflash2_select_k, vi2, cfg2, gpu_s());
    mlx_array_free(h_proj);
    mlx_array_free(part_v);
    mlx_array_free(part_i);
    mlx_array_free(a_arr);
    mlx_array_free(l_arr);
    mlx_vector_array_free(vi2);
    mlx_fast_metal_kernel_config_free(cfg2);
    if (rc2 != 0) { mlx_vector_array_free(vo2); return 0; }
    mlx_array out = mlx_array_new();
    mlx_vector_array_get(&out, vo2, 0);
    mlx_vector_array_free(vo2);
    return from_arr(out);
}

int32_t bmlx_dflash2_qkv_prep(
    uint64_t qkv_h, uint64_t q_norm_h, uint64_t k_norm_h, int32_t offset,
    uint64_t* out_q, uint64_t* out_k, uint64_t* out_v
) {
    bmlx_init();
    ensure_qwen4_v2_kernels();
    mlx_array qkv = to_arr(qkv_h);
    mlx_dtype dt = mlx_array_dtype(qkv);
    const int* sh = mlx_array_shape(qkv);
    int B = sh[0], L = sh[1];
    int o_data[1] = {offset};
    int o_sh[1] = {1};
    mlx_array o_arr = mlx_array_new_data(o_data, o_sh, 1, MLX_INT32);

    int qsh[4] = {B, 16, L, 128};
    int kvsh[4] = {B, 2, L, 128};
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    mlx_fast_metal_kernel_config_add_output_arg(cfg, qsh, 4, dt);
    mlx_fast_metal_kernel_config_add_output_arg(cfg, kvsh, 4, dt);
    mlx_fast_metal_kernel_config_add_output_arg(cfg, kvsh, 4, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, 20 * 32, L, 1);
    mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_array ins[4] = {qkv, to_arr(q_norm_h), to_arr(k_norm_h), o_arr};
    mlx_vector_array vi = mlx_vector_array_new_data(ins, 4);
    mlx_vector_array vo = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&vo, g_dflash2_qkv_prep_k, vi, cfg, gpu_s());
    mlx_array_free(o_arr);
    mlx_vector_array_free(vi);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) { mlx_vector_array_free(vo); return rc; }
    mlx_array oq = mlx_array_new(), ok = mlx_array_new(), ov = mlx_array_new();
    mlx_vector_array_get(&oq, vo, 0);
    mlx_vector_array_get(&ok, vo, 1);
    mlx_vector_array_get(&ov, vo, 2);
    mlx_vector_array_free(vo);
    *out_q = from_arr(oq);
    *out_k = from_arr(ok);
    *out_v = from_arr(ov);
    return 0;
}

uint64_t bmlx_dflash2_sliding_mask(int32_t L, int32_t total_len, int32_t window_size) {
    // Boolean mask [1, 1, L, total_len]: (k <= q) & (k > q - window_size) where q = total_len - L + arange(L)
    int q_start = total_len - L;
    mlx_array q_1d = mlx_array_new(), k_1d = mlx_array_new();
    mlx_arange(&q_1d, (double)q_start, (double)total_len, 1.0, MLX_INT32, gpu_s());
    mlx_arange(&k_1d, 0.0, (double)total_len, 1.0, MLX_INT32, gpu_s());
    int qsh[4] = {1, 1, L, 1}, ksh[4] = {1, 1, 1, total_len};
    mlx_array q4 = mlx_array_new(), k4 = mlx_array_new();
    mlx_reshape(&q4, q_1d, qsh, 4, gpu_s());
    mlx_reshape(&k4, k_1d, ksh, 4, gpu_s());
    mlx_array_free(q_1d);
    mlx_array_free(k_1d);

    mlx_array c_le = mlx_array_new();
    mlx_less_equal(&c_le, k4, q4, gpu_s());

    mlx_array w_arr = mlx_array_new_int(window_size);
    mlx_array q_lo = mlx_array_new();
    mlx_subtract(&q_lo, q4, w_arr, gpu_s());
    mlx_array_free(q4);
    mlx_array_free(w_arr);

    mlx_array c_gt = mlx_array_new();
    mlx_greater(&c_gt, k4, q_lo, gpu_s());
    mlx_array_free(k4);
    mlx_array_free(q_lo);

    mlx_array out = mlx_array_new();
    int rc = mlx_logical_and(&out, c_le, c_gt, gpu_s());
    mlx_array_free(c_le);
    mlx_array_free(c_gt);
    if (rc != 0) { mlx_array_free(out); return 0; }
    return from_arr(out);
}

uint64_t bmlx_sample_top_p(uint64_t logits_h, float temperature, float top_p, float min_p, uint64_t seed) {
    (void)top_p;
    (void)min_p;
    (void)seed;
    mlx_array logits = to_arr(logits_h);
    if (temperature <= 0.0f) {
        mlx_array out = mlx_array_new();
        if (mlx_argmax_axis(&out, logits, -1, false, gpu_s()) != 0) {
            mlx_array_free(out);
            return 0;
        }
        return from_arr(out);
    }
    mlx_array inv_t = mlx_array_new_float32(1.0f / temperature);
    mlx_array scaled = mlx_array_new();
    mlx_multiply(&scaled, logits, inv_t, gpu_s());
    mlx_array_free(inv_t);
    mlx_array out = mlx_array_new();
    int rc = mlx_random_categorical(&out, scaled, -1, mlx_array_empty, gpu_s());
    mlx_array_free(scaled);
    if (rc != 0) { mlx_array_free(out); return 0; }
    return from_arr(out);
}

// ---------- Custom Metal depthwise dilated conv1d ----------

static mlx_fast_metal_kernel g_dw_conv_kernel = {NULL};

static void ensure_dw_conv_kernel(void) {
    if (g_dw_conv_kernel.ctx != NULL) return;
    static const char* kSrc =
        "const uint c = thread_position_in_grid.x;\n"
        "const uint t = thread_position_in_grid.y;\n"
        "const uint b = thread_position_in_grid.z;\n"
        "if (c >= C) return;\n"
        "const size_t t_out = threads_per_grid.y;\n"
        "const size_t t_in = t_out + (K - 1) * DIL;\n"
        "auto src = x + ((size_t)b * t_in + t) * C + c;\n"
        "float acc = 0.0f;\n"
        "for (int i = 0; i < K; ++i) {\n"
        "  acc += static_cast<float>(src[(size_t)i * DIL * C]) * static_cast<float>(w[c * K + i]);\n"
        "}\n"
        "y[((size_t)b * t_out + t) * C + c] = static_cast<T>(acc);\n";
    const char* in_names[2] = {"x", "w"};
    const char* out_names[1] = {"y"};
    mlx_vector_string ins = mlx_vector_string_new_data(in_names, 2);
    mlx_vector_string outs = mlx_vector_string_new_data(out_names, 1);
    g_dw_conv_kernel = mlx_fast_metal_kernel_new("bmlx_dw_conv1d", ins, outs, kSrc, "", true, false);
    mlx_vector_string_free(ins);
    mlx_vector_string_free(outs);
}

uint64_t bmlx_qwen4_depthwise_conv1d(uint64_t x_h, uint64_t w_h, int32_t dilation) {
    bmlx_init();
    ensure_dw_conv_kernel();
    mlx_array x = to_arr(x_h);
    mlx_array w = to_arr(w_h);
    const int* xsh = mlx_array_shape(x);
    const int* wsh = mlx_array_shape(w);
    int B = xsh[0], T_in = xsh[1], C = xsh[2];
    int K = wsh[1];
    int T_out = T_in - (K - 1) * dilation;
    if (T_out <= 0) return 0;

    mlx_dtype dt = mlx_array_dtype(x);
    mlx_fast_metal_kernel_config cfg = mlx_fast_metal_kernel_config_new();
    int out_shape[3] = {B, T_out, C};
    mlx_fast_metal_kernel_config_add_output_arg(cfg, out_shape, 3, dt);
    mlx_fast_metal_kernel_config_set_grid(cfg, C, T_out, B);
    int tg_x = C < 256 ? C : 256;
    mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_x, 1, 1);
    mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "C", C);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", K);
    mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "DIL", dilation);

    mlx_array in_arrs[2] = {x, w};
    mlx_vector_array inputs = mlx_vector_array_new_data(in_arrs, 2);
    mlx_vector_array outputs = mlx_vector_array_new();
    int rc = mlx_fast_metal_kernel_apply(&outputs, g_dw_conv_kernel, inputs, cfg, gpu_s());
    mlx_vector_array_free(inputs);
    mlx_fast_metal_kernel_config_free(cfg);
    if (rc != 0) {
        mlx_vector_array_free(outputs);
        return 0;
    }
    mlx_array y = mlx_array_new();
    mlx_vector_array_get(&y, outputs, 0);
    mlx_vector_array_free(outputs);
    return from_arr(y);
}

// ---------- Fast mmap-backed PLE Sharded Gather (zero GPU sync) ----------

typedef struct {
    int fd;
    uint8_t* map;
    size_t map_len;
    uint64_t data_start;
    char filename[128];
} PleFile;

typedef struct {
    int file_idx;
    uint64_t w_off;
    uint64_t s_off;
    uint64_t b_off;
    uint64_t rows;
    uint32_t w_words;
    uint32_t s_groups;
    uint32_t bits;
    uint32_t group_size;
} PleShard;

typedef struct {
    PleFile files[16];
    int num_files;
    PleShard* shards;
    uint64_t* shard_offsets;
    uint32_t num_shards;
    uint32_t dims;
} PleTable;

// Minimal JSON string lookup inside safetensors header / index
static bool find_json_string(const char* buf, const char* key, char* out, size_t cap) {
    char pat[256];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(buf, pat);
    if (!p) return false;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == ':' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    if (*p != '"') return false;
    p++;
    size_t i = 0;
    while (*p && *p != '"' && i + 1 < cap) out[i++] = *p++;
    out[i] = '\0';
    return *p == '"';
}

static bool find_st_tensor_info(const char* hdr, const char* key, uint64_t* off_start, uint64_t* off_end, uint64_t* shape0, uint64_t* shape1) {
    char pat[256];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(hdr, pat);
    if (!p) return false;
    const char* obj = strchr(p + strlen(pat), '{');
    if (!obj) return false;
    const char* end_obj = strchr(obj, '}');
    if (!end_obj) return false;

    const char* sh = strstr(obj, "\"shape\"");
    if (!sh || sh > end_obj) return false;
    const char* lb = strchr(sh, '[');
    if (!lb || lb > end_obj) return false;
    char* ep = NULL;
    *shape0 = strtoull(lb + 1, &ep, 10);
    if (ep && *ep == ',') *shape1 = strtoull(ep + 1, &ep, 10);
    else *shape1 = 1;

    const char* dof = strstr(obj, "\"data_offsets\"");
    if (!dof || dof > end_obj) return false;
    lb = strchr(dof, '[');
    if (!lb || lb > end_obj) return false;
    *off_start = strtoull(lb + 1, &ep, 10);
    if (!ep || *ep != ',') return false;
    *off_end = strtoull(ep + 1, &ep, 10);
    return true;
}

static int ple_get_or_open_file(PleTable* tbl, const char* model_dir, const char* filename, char** out_hdr) {
    for (int i = 0; i < tbl->num_files; ++i) {
        if (strcmp(tbl->files[i].filename, filename) == 0) {
            // Re-read header pointer from map
            uint64_t hlen = 0;
            memcpy(&hlen, tbl->files[i].map, 8);
            *out_hdr = (char*)malloc(hlen + 1);
            memcpy(*out_hdr, tbl->files[i].map + 8, hlen);
            (*out_hdr)[hlen] = '\0';
            return i;
        }
    }
    if (tbl->num_files >= 16) return -1;
    char full[1024];
    snprintf(full, sizeof(full), "%s/%s", model_dir, filename);
    int fd = open(full, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -1; }
    uint8_t* map = (uint8_t*)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { close(fd); return -1; }
    uint64_t hlen = 0;
    memcpy(&hlen, map, 8);
    int idx = tbl->num_files++;
    tbl->files[idx].fd = fd;
    tbl->files[idx].map = map;
    tbl->files[idx].map_len = (size_t)st.st_size;
    tbl->files[idx].data_start = 8 + hlen;
    snprintf(tbl->files[idx].filename, sizeof(tbl->files[idx].filename), "%s", filename);
    *out_hdr = (char*)malloc(hlen + 1);
    memcpy(*out_hdr, map + 8, hlen);
    (*out_hdr)[hlen] = '\0';
    return idx;
}

uint64_t bmlx_ple_open(const char* model_dir, uint32_t layer_idx, uint32_t num_shards, uint32_t dims) {
    if (!model_dir || num_shards == 0) return 0;
    char idx_path[1024];
    snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", model_dir);
    FILE* f = fopen(idx_path, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* idx_buf = (char*)malloc((size_t)fsz + 1);
    if (!idx_buf) { fclose(f); return 0; }
    size_t rd = fread(idx_buf, 1, (size_t)fsz, f);
    fclose(f);
    idx_buf[rd] = '\0';

    PleTable* tbl = (PleTable*)calloc(1, sizeof(PleTable));
    tbl->shards = (PleShard*)calloc(num_shards, sizeof(PleShard));
    tbl->shard_offsets = (uint64_t*)calloc(num_shards + 1, sizeof(uint64_t));
    tbl->num_shards = num_shards;
    tbl->dims = dims;

    // Cache file headers so we don't reallocate per shard
    char* file_hdrs[16] = {0};
    uint64_t running = 0;

    for (uint32_t s = 0; s < num_shards; ++s) {
        char wk[256], sk[256], bk[256];
        snprintf(wk, sizeof(wk), "language_model.model.layers.%u.ple.ple_embedding.ngram_embedding.shards.%u.weight", layer_idx, s);
        snprintf(sk, sizeof(sk), "language_model.model.layers.%u.ple.ple_embedding.ngram_embedding.shards.%u.scales", layer_idx, s);
        snprintf(bk, sizeof(bk), "language_model.model.layers.%u.ple.ple_embedding.ngram_embedding.shards.%u.biases", layer_idx, s);

        char fname[128];
        if (!find_json_string(idx_buf, wk, fname, sizeof(fname))) {
            goto fail;
        }
        int fidx = -1;
        for (int i = 0; i < tbl->num_files; ++i) {
            if (strcmp(tbl->files[i].filename, fname) == 0) { fidx = i; break; }
        }
        if (fidx < 0) {
            char* hdr = NULL;
            fidx = ple_get_or_open_file(tbl, model_dir, fname, &hdr);
            if (fidx < 0) { free(hdr); goto fail; }
            file_hdrs[fidx] = hdr;
        }

        uint64_t ws = 0, we = 0, wr0 = 0, wr1 = 0;
        uint64_t ss = 0, se = 0, sr0 = 0, sr1 = 0;
        uint64_t bs = 0, be = 0, br0 = 0, br1 = 0;
        if (!find_st_tensor_info(file_hdrs[fidx], wk, &ws, &we, &wr0, &wr1)) goto fail;
        if (!find_st_tensor_info(file_hdrs[fidx], sk, &ss, &se, &sr0, &sr1)) goto fail;
        if (!find_st_tensor_info(file_hdrs[fidx], bk, &bs, &be, &br0, &br1)) goto fail;

        PleShard* sh = &tbl->shards[s];
        sh->file_idx = fidx;
        sh->w_off = tbl->files[fidx].data_start + ws;
        sh->s_off = tbl->files[fidx].data_start + ss;
        sh->b_off = tbl->files[fidx].data_start + bs;
        sh->rows = wr0;
        sh->w_words = (uint32_t)wr1;
        sh->s_groups = (uint32_t)sr1;
        sh->bits = (uint32_t)((wr1 * 32) / dims);
        sh->group_size = (uint32_t)(dims / sr1);

        tbl->shard_offsets[s] = running;
        running += wr0;
    }
    tbl->shard_offsets[num_shards] = running;

    for (int i = 0; i < tbl->num_files; ++i) free(file_hdrs[i]);
    free(idx_buf);
    return (uint64_t)(uintptr_t)tbl;

fail:
    for (int i = 0; i < 16; ++i) free(file_hdrs[i]);
    free(idx_buf);
    bmlx_ple_close((uint64_t)(uintptr_t)tbl);
    return 0;
}

void bmlx_ple_close(uint64_t ple_h) {
    if (ple_h == 0) return;
    PleTable* tbl = (PleTable*)(uintptr_t)ple_h;
    for (int i = 0; i < tbl->num_files; ++i) {
        if (tbl->files[i].map) munmap(tbl->files[i].map, tbl->files[i].map_len);
        if (tbl->files[i].fd >= 0) close(tbl->files[i].fd);
    }
    free(tbl->shards);
    free(tbl->shard_offsets);
    free(tbl);
}

static inline uint32_t ple_find_shard(const PleTable* tbl, uint64_t row) {
    uint32_t lo = 0, hi = tbl->num_shards;
    while (lo + 1 < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (tbl->shard_offsets[mid] <= row) lo = mid;
        else hi = mid;
    }
    return lo;
}

uint64_t bmlx_ple_gather(uint64_t ple_h, const int64_t* flat_indices, uint64_t count, int32_t out_dtype) {
    if (ple_h == 0 || !flat_indices || count == 0) return 0;
    PleTable* tbl = (PleTable*)(uintptr_t)ple_h;
    uint32_t w_words = tbl->shards[0].w_words;
    uint32_t s_groups = tbl->shards[0].s_groups;
    uint32_t bits = tbl->shards[0].bits;
    uint32_t group_size = tbl->shards[0].group_size;

    size_t w_row_bytes = (size_t)w_words * 4;
    size_t s_row_bytes = (size_t)s_groups * 2;
    uint32_t w_stack[64 * 16];
    uint16_t s_stack[64 * 4];
    uint16_t b_stack[64 * 4];
    bool use_stack = (count <= 64 && w_words <= 16 && s_groups <= 4);
    uint32_t* w_buf = use_stack ? w_stack : (uint32_t*)malloc(count * w_row_bytes);
    uint16_t* s_buf = use_stack ? s_stack : (uint16_t*)malloc(count * s_row_bytes);
    uint16_t* b_buf = use_stack ? b_stack : (uint16_t*)malloc(count * s_row_bytes);
    if (!w_buf || !s_buf || !b_buf) {
        if (!use_stack) { free(w_buf); free(s_buf); free(b_buf); }
        return 0;
    }

    for (uint64_t i = 0; i < count; ++i) {
        uint64_t idx = (uint64_t)flat_indices[i];
        uint32_t sh_i = ple_find_shard(tbl, idx);
        const PleShard* sh = &tbl->shards[sh_i];
        uint64_t local = idx - tbl->shard_offsets[sh_i];
        const uint8_t* base = tbl->files[sh->file_idx].map;
        memcpy((uint8_t*)w_buf + i * w_row_bytes, base + sh->w_off + local * w_row_bytes, w_row_bytes);
        memcpy((uint8_t*)s_buf + i * s_row_bytes, base + sh->s_off + local * s_row_bytes, s_row_bytes);
        memcpy((uint8_t*)b_buf + i * s_row_bytes, base + sh->b_off + local * s_row_bytes, s_row_bytes);
    }

    int w_shape[2] = {(int)count, (int)w_words};
    int s_shape[2] = {(int)count, (int)s_groups};
    mlx_array w_arr = mlx_array_new_data(w_buf, w_shape, 2, MLX_UINT32);
    mlx_array s_arr = mlx_array_new_data(s_buf, s_shape, 2, MLX_BFLOAT16);
    mlx_array b_arr = mlx_array_new_data(b_buf, s_shape, 2, MLX_BFLOAT16);
    if (!use_stack) {
        free(w_buf);
        free(s_buf);
        free(b_buf);
    }

    mlx_array deq = mlx_array_new();
    mlx_optional_int gs = { .value = (int)group_size, .has_value = true };
    mlx_optional_int bt = { .value = (int)bits, .has_value = true };
    mlx_optional_dtype dt = { .value = (mlx_dtype)out_dtype, .has_value = out_dtype >= 0 };
    int rc = mlx_dequantize(&deq, w_arr, s_arr, b_arr, gs, bt, "affine", mlx_array_empty, dt, gpu_s());
    mlx_array_free(w_arr);
    mlx_array_free(s_arr);
    mlx_array_free(b_arr);
    if (rc != 0) { mlx_array_free(deq); return 0; }
    return from_arr(deq);
}
