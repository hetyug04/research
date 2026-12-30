// step5_p0_confirmatory.hip
// P0/P1 Patch & Untouched-Split Confirmatory Verification for Exact Residual-Certified lm_head
// Target: AMD Radeon RX 6750 XT (gfx1031, zero bf16, zero host sync inside timed loops)
//
// Fixes ALL Astra 6.3 High P0 + key P1 defects:
//   P0-1: Single canonical 32-thread warp dot product (canonical_dot_f16_f32_warp) across
//         FP16 baseline, anchor scoring, survivor rescoring, top-K, and fixed-M rerank.
//         Replays Astra's exact 4-nonzero top-1 counterexample (asserts token 117563 wins).
//   P0-2: Derived conservative IEEE-754 rounding enclosure (FP64 norm/residual accumulation,
//         bit-cast safe float2half_ceil_pos, Higham gamma_k * ||w|| * ||h|| rounding error,
//         strict outward rounding via nextup_f32/nextdown_f32, zero magic EPS_ROUND=2e-3f)
//         PLUS device-guarded automatic FP64 exact tie-break escalation for top-1 & top-K.
//         Replays Astra's exact K=10 (h[4]=128, h[5]=2^-14), K=40 (h[0]=128, h[1171]=2^-14),
//         and synthetic Q4 130048 & INT8 16790289 counterexamples.
//   P0-3: Fixed shared-memory reduction scratch reuse hazard (trailing __syncthreads() in
//         all block_reduce_* helpers + distinct scratch slots).
//   P0-4: Genuine, functionally verified global top-M (M=1, 4, 16) stripped GPU comparator
//         with exact ID-set verification vs CPU reference global top-M (comparator_id_mism==0).
//   P0-5: Supports untouched fresh confirmatory split + 2nd model via -DD_FIXED={1536,640}.
//   P1-1: Matched 1-stage vs 2-stage q4g128_c32_i8out_ceil ablation, 128 MB vs 256 MB rotating
//         L3 flush check, fastest Step-2 LDS-cached FP16 baseline at B=4 and B=8, and unified
//         ceil + derived rounding enclosure propagated across ALL experiments (incl. B=2..32).
//
// Compile:
//   hipcc -O3 -std=c++17 --offload-arch=gfx1031 -DD_FIXED=1536 step5_p0_confirmatory.hip -o step5_p0_d1536.exe
//   hipcc -O3 -std=c++17 --offload-arch=gfx1031 -DD_FIXED=640  step5_p0_confirmatory.hip -o step5_p0_d640.exe

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef D_FIXED
#define D_FIXED 1536
#endif

static_assert(D_FIXED % 128 == 0, "D_FIXED must be a multiple of 128");

#define HIP_CHECK(expr) do { \
    hipError_t _err = (expr); \
    if (_err != hipSuccess) { \
        fprintf(stderr, "HIP error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__, hipGetErrorString(_err)); \
        exit(1); \
    } \
} while (0)

static constexpr int D_VAL = D_FIXED;
static constexpr int N_VEC_C = D_VAL / 8;
static constexpr int N_U4_C = D_VAL / 16;
static constexpr int SUB32_C = D_VAL / 32;
static constexpr int IT_I8_C = (N_U4_C + 31) / 32;
static constexpr int IT_Q4_C = (SUB32_C + 15) / 16;
static constexpr int N_VEC_LANE_C = (N_VEC_C + 31) / 32;
static constexpr int K_ORACLE = 40;
static constexpr int MAX_SURV = 160000;
static constexpr int RBLK = 40;

// ============================================================================
// P0-2: Derived IEEE-754 Higham gamma_k constants & bit-cast safe directed rounding
// ============================================================================

__device__ __host__ __forceinline__ float nextup_f32(float x) {
    if (isnan(x) || isinf(x) && x > 0.0f) return x;
    if (x == 0.0f) return FLT_TRUE_MIN;
    uint32_t u;
#ifdef __HIP_DEVICE_COMPILE__
    u = __float_as_uint(x);
    if (x > 0.0f) u += 1u; else u -= 1u;
    return __uint_as_float(u);
#else
    memcpy(&u, &x, sizeof(u));
    if (x > 0.0f) u += 1u; else u -= 1u;
    float r; memcpy(&r, &u, sizeof(r));
    return r;
#endif
}

__device__ __host__ __forceinline__ float nextdown_f32(float x) {
    if (isnan(x) || isinf(x) && x < 0.0f) return x;
    if (x == 0.0f) return -FLT_TRUE_MIN;
    uint32_t u;
#ifdef __HIP_DEVICE_COMPILE__
    u = __float_as_uint(x);
    if (x > 0.0f) u -= 1u; else u += 1u;
    return __uint_as_float(u);
#else
    memcpy(&u, &x, sizeof(u));
    if (x > 0.0f) u -= 1u; else u += 1u;
    float r; memcpy(&r, &u, sizeof(r));
    return r;
#endif
}

__device__ __host__ __forceinline__ float double_to_float_ru(double x) {
    if (isnan(x)) return NAN;
    if (isinf(x)) return (x > 0.0) ? INFINITY : -INFINITY;
    float f = (float)x;
    if ((double)f < x) f = nextup_f32(f);
    return f;
}

// Branchless IEEE-754 upward rounding for FINITE NONNEGATIVE floats (NaN-safe, +inf handled at final ub/lb!).
__device__ __forceinline__ float nextup_f32_pos_fast(float x) {
    // For x >= 0.0f finite: +1 ulp (even 0.0f -> FLT_TRUE_MIN, NaN stays NaN; +inf -> NaN which filter keeps!).
    // If x < 0.0f (impossible for norms/errors) fall back conservatively to 0.
    uint32_t u = __float_as_uint(x);
    return __uint_as_float(u + 1u);
}

__device__ __host__ __forceinline__ float fadd_ru_safe(float a, float b) {
    return nextup_f32(a + b);
}
__device__ __host__ __forceinline__ float fsub_rd_safe(float a, float b) {
    return nextdown_f32(a - b);
}
__device__ __host__ __forceinline__ float fmul_ru_safe(float a, float b) {
    return nextup_f32(a * b);
}
__device__ __host__ __forceinline__ float fmaf_ru_safe(float a, float b, float c) {
    return nextup_f32(fmaf(a, b, c));
}
__device__ __forceinline__ float fadd_ru_pos(float a, float b) {
    return nextup_f32_pos_fast(a + b);
}
__device__ __forceinline__ float fmul_ru_pos(float a, float b) {
    return nextup_f32_pos_fast(a * b);
}
__device__ __forceinline__ float fmaf_ru_pos(float a, float b, float c) {
    return nextup_f32_pos_fast(fmaf(a, b, c));
}

// Strict upward-rounded binary16 conversion for nonnegative inputs (zero UB, NaN/inf/subnormal safe!)
__device__ __forceinline__ __half float2half_ceil_pos(float x) {
    if (isnan(x)) return __ushort_as_half(0x7E00u);
    if (x <= 0.0f) return __float2half_rn(0.0f);
    if (x > 65504.0f) return __ushort_as_half(0x7C00u); // +inf
    __half h = __float2half_rn(x);
    if (__half2float(h) < x) {
        uint16_t bits = __half_as_ushort(h);
        bits += 1u;
        h = __ushort_as_half(bits);
    }
    return h;
}

// Higham gamma_k = k*u / (1 - k*u), u = 2^-24, rounded strictly upward to FP32.
static constexpr double U_F32 = 5.9604644775390625e-8;       // 2^-24
static constexpr double U_F64 = 1.11022302462515654042e-16;  // 2^-53
// Conservative upward multipliers for FP64-accumulated norms: (1 + 1e-11) >> (1 + gamma_d(u_64))
static constexpr double NORM_F64_RU = 1.0 + 1e-11;
// Subnormal / FTZ guard (covers 64 * FLT_MIN ~ 7.5e-37, negligible on normal inputs)
static constexpr float SUBNORM_GUARD = 64.0f * FLT_MIN;

static inline float compute_gamma_ru(int k) {
    double ku = (double)k * U_F32;
    double g = (ku / (1.0 - ku)) * (1.0 + 1e-6);
    return double_to_float_ru(g);
}

// Constant device values populated before launches (per D_FIXED)
__constant__ float c_gamma_dot;      // k = SUB32 + 8 (canonical warp dot product)
__constant__ float c_gamma_zhat_q4;  // k = IT_Q4 + 12 (Q4 screen z_hat)
__constant__ float c_gamma_zhat_i8;  // k = 12 (INT8 screen z_hat)
__constant__ float c_gamma_out;      // k = 12 (outlier C=32 half-warp dot)

// ============================================================================
// Primitive warp / block reductions (P0-3: trailing __syncthreads() eliminates reuse hazard!)
// ============================================================================

__device__ __forceinline__ int sdot4_i8(uint32_t a, uint32_t b, int acc) {
    return __builtin_amdgcn_sdot4((int)a, (int)b, acc, false);
}
__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}
__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}
__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}
__device__ __forceinline__ float halfwarp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_down(v, off, 16);
    return v;
}
__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

// P0-3 fix: trailing __syncthreads() ensures every warp reads smem[0] before next call can overwrite smem!
__device__ __forceinline__ float block_reduce_sum_f32(float v, float* smem) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_reduce_sum_f32(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < nw) ? smem[lane] : 0.0f;
        x = warp_reduce_sum_f32(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}
__device__ __forceinline__ double block_reduce_sum_f64(double v, double* smem) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_reduce_sum_f64(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        double x = (lane < nw) ? smem[lane] : 0.0;
        x = warp_reduce_sum_f64(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    double res = smem[0];
    __syncthreads();
    return res;
}
__device__ __forceinline__ float block_reduce_max_f32(float v, float* smem) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_reduce_max_f32(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < nw) ? smem[lane] : -INFINITY;
        x = warp_reduce_max_f32(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ int clamp_i8_127(float x) {
    int q = (int)rintf(x);
    return q < -127 ? -127 : (q > 127 ? 127 : q);
}
__device__ __forceinline__ uint32_t clamp_u4_q8(float x) {
    int q = (int)rintf(x);
    if (q < -8) q = -8;
    if (q > 7) q = 7;
    return (uint32_t)(q + 8);
}

// ============================================================================
// P0-1: ONE Canonical 32-Thread Warp Dot Product (used EVERYWHERE!)
// ============================================================================
// Returns valid dot product on lane 0 (identical FP32 rounding tree everywhere).
__device__ __forceinline__ float canonical_dot_f16_f32_warp(
    const uint4* __restrict__ w_u4, const uint4* __restrict__ h_u4, int lane
) {
    float acc = 0.0f;
    for (int i = lane; i < N_VEC_C; i += 32) {
        uint4 wv = w_u4[i], hv = h_u4[i];
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        const __half2* hh = reinterpret_cast<const __half2*>(&hv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(wh[j]), hf = __half22float2(hh[j]);
            acc = fmaf(wf.x, hf.x, acc);
            acc = fmaf(wf.y, hf.y, acc);
        }
    }
    return warp_reduce_sum_f32(acc);
}

// Exact FP64 dot product (32-thread warp, exact for all binary16 products & sums up to ~1e15 dynamic range)
__device__ __forceinline__ double exact_dot_f16_f64_warp(
    const __half* __restrict__ w_row, const __half* __restrict__ h_row, int lane
) {
    double acc = 0.0;
    for (int i = lane; i < D_VAL; i += 32) {
        acc += (double)__half2float(w_row[i]) * (double)__half2float(h_row[i]);
    }
    return warp_reduce_sum_f64(acc);
}

// Strict FP32 dot-product error bound for a row & token (handles NaN/inf conservatively)
__device__ __forceinline__ float dot_err_bound_f32(float w_norm_up, float h_norm_up) {
    return fadd_ru_safe(fmul_ru_safe(c_gamma_dot, fmul_ru_safe(w_norm_up, h_norm_up)), SUBNORM_GUARD);
}

// Deterministic better-pair comparator: larger score wins, smaller token ID breaks ties
__device__ __forceinline__ bool better_f32(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}
__device__ __forceinline__ bool better_f64(double va, int ia, double vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__global__ void flush_l3_kernel(const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ sink) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu && sink) sink[0] = acc;
}

// ============================================================================
// 1. Native FP16 Baselines (canonical warp dot + Step-2 LDS B=4,8!)
// ============================================================================

template <int B, int ROWS_PER_BLOCK, bool WRITE_LOGITS, bool USE_LDS>
__global__ void fp16_gemv_f32acc_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H,
    float* __restrict__ logits, float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    __shared__ uint4 s_h[(USE_LDS ? B : 1)][N_VEC_C];
    if constexpr (USE_LDS) {
        const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
        for (int i = threadIdx.x; i < B * N_VEC_C; i += blockDim.x)
            s_h[i / N_VEC_C][i % N_VEC_C] = h_u4[i];
        __syncthreads();
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_BLOCK + warp;
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = -INFINITY;
    if (row < V) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)row * D_VAL);
        const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
        if constexpr (B == 1) {
            acc[0] = canonical_dot_f16_f32_warp(w_u4, USE_LDS ? s_h[0] : h_u4, lane);
        } else {
            #pragma unroll
            for (int b = 0; b < B; ++b) acc[b] = 0.0f;
            for (int i = lane; i < N_VEC_C; i += 32) {
                uint4 wv = w_u4[i];
                const __half2* wh = reinterpret_cast<const __half2*>(&wv);
                float2 wf0 = __half22float2(wh[0]), wf1 = __half22float2(wh[1]);
                float2 wf2 = __half22float2(wh[2]), wf3 = __half22float2(wh[3]);
                #pragma unroll
                for (int b = 0; b < B; ++b) {
                    uint4 hv = USE_LDS ? s_h[b][i] : h_u4[(size_t)b * N_VEC_C + i];
                    const __half2* hh = reinterpret_cast<const __half2*>(&hv);
                    float2 hf0 = __half22float2(hh[0]), hf1 = __half22float2(hh[1]);
                    float2 hf2 = __half22float2(hh[2]), hf3 = __half22float2(hh[3]);
                    acc[b] = fmaf(wf0.x, hf0.x, acc[b]); acc[b] = fmaf(wf0.y, hf0.y, acc[b]);
                    acc[b] = fmaf(wf1.x, hf1.x, acc[b]); acc[b] = fmaf(wf1.y, hf1.y, acc[b]);
                    acc[b] = fmaf(wf2.x, hf2.x, acc[b]); acc[b] = fmaf(wf2.y, hf2.y, acc[b]);
                    acc[b] = fmaf(wf3.x, hf3.x, acc[b]); acc[b] = fmaf(wf3.y, hf3.y, acc[b]);
                }
            }
            #pragma unroll
            for (int b = 0; b < B; ++b) acc[b] = warp_reduce_sum_f32(acc[b]);
        }
    }
    __shared__ float wv_s[B][ROWS_PER_BLOCK];
    __shared__ int wi_s[B][ROWS_PER_BLOCK];
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            if (row < V) {
                if constexpr (WRITE_LOGITS) logits[(size_t)b * V + row] = acc[b];
                wv_s[b][warp] = acc[b]; wi_s[b][warp] = row;
            } else {
                wv_s[b][warp] = -INFINITY; wi_s[b][warp] = 0x7fffffff;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < B) {
        int b = threadIdx.x;
        float bv = wv_s[b][0]; int bi = wi_s[b][0];
        #pragma unroll
        for (int r = 1; r < ROWS_PER_BLOCK; ++r)
            if (better_f32(wv_s[b][r], wi_s[b][r], bv, bi)) { bv = wv_s[b][r]; bi = wi_s[b][r]; }
        blk_val[(size_t)b * gridDim.x + blockIdx.x] = bv;
        blk_idx[(size_t)b * gridDim.x + blockIdx.x] = bi;
    }
}

template <int B, int ROWS_PER_BLOCK>
__global__ void fp16_gemv_bchunk_nologit_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H,
    float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_BLOCK + warp;
    __shared__ float wv_s[B][ROWS_PER_BLOCK];
    __shared__ int wi_s[B][ROWS_PER_BLOCK];
    if (row < V) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)row * D_VAL);
        uint4 wv[N_VEC_LANE_C];
        #pragma unroll
        for (int it = 0; it < N_VEC_LANE_C; ++it) {
            int col = lane + it * 32;
            if (col < N_VEC_C) wv[it] = w_u4[col];
        }
        const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
        #pragma unroll 1
        for (int b = 0; b < B; ++b) {
            float acc = 0.0f;
            #pragma unroll
            for (int it = 0; it < N_VEC_LANE_C; ++it) {
                int col = lane + it * 32;
                if (col < N_VEC_C) {
                    uint4 hv = h_u4[(size_t)b * N_VEC_C + col];
                    const __half2* wh = reinterpret_cast<const __half2*>(&wv[it]);
                    const __half2* hh = reinterpret_cast<const __half2*>(&hv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 wf = __half22float2(wh[j]), hf = __half22float2(hh[j]);
                        acc = fmaf(wf.x, hf.x, acc); acc = fmaf(wf.y, hf.y, acc);
                    }
                }
            }
            acc = warp_reduce_sum_f32(acc);
            if (lane == 0) { wv_s[b][warp] = acc; wi_s[b][warp] = row; }
        }
    } else if (lane == 0) {
        for (int b = 0; b < B; ++b) { wv_s[b][warp] = -INFINITY; wi_s[b][warp] = 0x7fffffff; }
    }
    __syncthreads();
    for (int b = threadIdx.x; b < B; b += blockDim.x) {
        float bv = wv_s[b][0]; int bi = wi_s[b][0];
        #pragma unroll
        for (int r = 1; r < ROWS_PER_BLOCK; ++r)
            if (better_f32(wv_s[b][r], wi_s[b][r], bv, bi)) { bv = wv_s[b][r]; bi = wi_s[b][r]; }
        blk_val[(size_t)b * gridDim.x + blockIdx.x] = bv;
        blk_idx[(size_t)b * gridDim.x + blockIdx.x] = bi;
    }
}

template <int B>
__global__ void final_argmax_kernel(
    const float* __restrict__ blk_val, const int* __restrict__ blk_idx, int nblk, int* __restrict__ out_idx
) {
    int b = blockIdx.x, tid = threadIdx.x;
    __shared__ float sv[256]; __shared__ int si[256];
    const float* bvr = blk_val + (size_t)b * nblk;
    const int* bir = blk_idx + (size_t)b * nblk;
    float best_v = -INFINITY; int best_i = 0x7fffffff;
    for (int i = tid; i < nblk; i += 256) {
        float v = bvr[i]; int id = bir[i];
        if (better_f32(v, id, best_v, best_i)) { best_v = v; best_i = id; }
    }
    sv[tid] = best_v; si[tid] = best_i; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && better_f32(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[b] = si[0];
}

// Fast FP16 Top-K baseline helpers (canonical warp dot logits + exact FP64 tie check)
template <int K>
__global__ void fp16_tau_from_blk_kernel(const float* __restrict__ blk_val, int nblk, float* __restrict__ out_tau) {
    __shared__ float sv[256];
    int tid = threadIdx.x;
    float bv = -INFINITY;
    for (int i = tid; i < nblk; i += 256) bv = fmaxf(bv, blk_val[i]);
    sv[tid] = bv; __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        for (int k = 0; k < K; ++k) {
            m = -INFINITY; int mj = 0;
            for (int j = 0; j < 256; ++j) if (sv[j] > m) { m = sv[j]; mj = j; }
            sv[mj] = -INFINITY;
        }
        *out_tau = m;
    }
}

__global__ void filter_logits_ge_tau_kernel(
    const float* __restrict__ logits, int V, const float* __restrict__ tau_ptr,
    int* __restrict__ cand_idx, float* __restrict__ cand_val, int* __restrict__ cand_cnt
) {
    float thr = *tau_ptr;
    int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
    bool keep = (i < V) && (!(logits[i] < thr));
    __shared__ int s_cnt, s_off, s_id[256];
    __shared__ float s_v[256];
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    if (keep) { int p = atomicAdd(&s_cnt, 1); s_id[p] = i; s_v[p] = logits[i]; }
    __syncthreads();
    if (tid == 0 && s_cnt > 0) s_off = atomicAdd(cand_cnt, s_cnt);
    __syncthreads();
    if (tid < s_cnt) {
        int dst = s_off + tid;
        if (dst < MAX_SURV) { cand_idx[dst] = s_id[tid]; cand_val[dst] = s_v[tid]; }
    }
}

__global__ void exact_fp64_row_logits_d64_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H, double* __restrict__ logits, int V
) {
    __shared__ __half s_h[D_VAL];
    for (int i = threadIdx.x; i < D_VAL; i += blockDim.x) s_h[i] = H[i];
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= V) return;
    double acc = exact_dot_f16_f64_warp(W + (size_t)row * D_VAL, s_h, lane);
    if (lane == 0) logits[row] = acc;
}

__global__ void exact_fp64_argmax_kernel(
    const double* __restrict__ logits, int V, int* __restrict__ out_idx
) {
    __shared__ double sv[256]; __shared__ int si[256];
    int tid = threadIdx.x;
    double bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = tid; i < V; i += 256) {
        double v = logits[i];
        if (better_f64(v, i, bv, bi)) { bv = v; bi = i; }
    }
    sv[tid] = bv; si[tid] = bi; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && better_f64(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) *out_idx = si[0];
}

// ============================================================================
// 2. Offline Quantization Kernels (P0-2: FP64 norm/residual accumulation + ceil!)
// ============================================================================

template <int K_OUT>
__global__ void quant_w_int8_coord_ceil_kernel(
    const __half* __restrict__ W, const uint8_t* __restrict__ is_outlier, const int* __restrict__ out_dims,
    int8_t* __restrict__ Q, __half* __restrict__ W_out,
    float* __restrict__ S_w, float* __restrict__ E_perp, float* __restrict__ Wh_norm,
    __half* __restrict__ W_norm_up, int V
) {
    __shared__ uint8_t s_out[D_VAL];
    for (int i = threadIdx.x; i < D_VAL; i += blockDim.x) s_out[i] = (K_OUT > 0) ? is_outlier[i] : 0;
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= V) return;
    const __half* wr = W + (size_t)row * D_VAL;
    if constexpr (K_OUT > 0) { if (lane < K_OUT) W_out[(size_t)row * K_OUT + lane] = wr[out_dims[lane]]; }

    float amax = 0.0f;
    for (int i = lane; i < D_VAL; i += 32)
        if (!s_out[i]) amax = fmaxf(amax, fabsf(__half2float(wr[i])));
    amax = warp_reduce_max_f32(amax);
    float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    double err2 = 0.0, wn2 = 0.0, wtot2 = 0.0;
    int8_t* qr = Q + (size_t)row * D_VAL;
    for (int i = lane; i < D_VAL; i += 32) {
        double v = (double)__half2float(wr[i]);
        wtot2 += v * v;
        if (s_out[i]) qr[i] = 0;
        else {
            int q = clamp_i8_127((float)v * inv_s);
            qr[i] = (int8_t)q;
            double wh = (double)q * (double)s;
            double r = v - wh;
            err2 += r * r;
            wn2 += wh * wh;
        }
    }
    err2 = warp_reduce_sum_f64(err2);
    wn2 = warp_reduce_sum_f64(wn2);
    wtot2 = warp_reduce_sum_f64(wtot2);
    if (lane == 0) {
        S_w[row] = s;
        E_perp[row] = double_to_float_ru(sqrt(err2) * NORM_F64_RU);
        Wh_norm[row] = double_to_float_ru(sqrt(wn2) * NORM_F64_RU);
        W_norm_up[row] = float2half_ceil_pos(double_to_float_ru(sqrt(wtot2) * NORM_F64_RU));
    }
}

template <int G, int K_OUT, bool I8_OUT>
__global__ void quant_w_q4_soa_coord_ceil_kernel(
    const __half* __restrict__ W, const uint8_t* __restrict__ is_outlier, const int* __restrict__ out_dims,
    uint8_t* __restrict__ Q, __half* __restrict__ S_w,
    __half* __restrict__ W_out_f16, int8_t* __restrict__ W_out_i8, __half* __restrict__ S_out_i8,
    float* __restrict__ E_perp, float* __restrict__ Wh_norm, __half* __restrict__ W_norm_up, int V
) {
    constexpr int NG = D_VAL / G;
    __shared__ uint8_t s_out[D_VAL];
    for (int i = threadIdx.x; i < D_VAL; i += blockDim.x) s_out[i] = (K_OUT > 0) ? is_outlier[i] : 0;
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= V) return;
    const __half* wr = W + (size_t)row * D_VAL;

    double wtot2 = 0.0;
    for (int i = lane; i < D_VAL; i += 32) {
        double v = (double)__half2float(wr[i]);
        wtot2 += v * v;
    }
    wtot2 = warp_reduce_sum_f64(wtot2);

    double out_err2 = 0.0;
    if constexpr (K_OUT > 0) {
        if constexpr (!I8_OUT) {
            if (lane < K_OUT) W_out_f16[(size_t)row * K_OUT + lane] = wr[out_dims[lane]];
        } else {
            float ov = (lane < K_OUT) ? __half2float(wr[out_dims[lane]]) : 0.0f;
            float om = warp_reduce_max_f32(fabsf(ov));
            float os = (om > 0.0f) ? (om / 127.0f) : 1.0f;
            __half osh = __float2half_rn(os);
            float osf = __half2float(osh);
            float inv_os = (osf > 0.0f) ? (1.0f / osf) : 0.0f;
            if (lane == 0) S_out_i8[row] = osh;
            if (lane < K_OUT) {
                int q = clamp_i8_127(ov * inv_os);
                W_out_i8[(size_t)row * K_OUT + lane] = (int8_t)q;
                double r = (double)ov - (double)q * (double)osf;
                out_err2 = r * r;
            }
            out_err2 = warp_reduce_sum_f64(out_err2);
        }
    }

    uint8_t* qr = Q + (size_t)row * (D_VAL / 2);
    __half* sr = S_w + (size_t)row * NG;
    double err2 = 0.0, wn2 = 0.0;
    for (int g = 0; g < NG; ++g) {
        int base = g * G;
        float amax = 0.0f;
        for (int k = lane; k < G; k += 32) {
            int c = base + k;
            if (!s_out[c]) amax = fmaxf(amax, fabsf(__half2float(wr[c])));
        }
        amax = warp_reduce_max_f32(amax);
        float scale = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
        float inv_s = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
        __half sh = __float2half_rn(scale);
        float sf = __half2float(sh);
        if (lane == 0) sr[g] = sh;
        constexpr int SUB_PER_G = G / 32;
        for (int sp = 0; sp < SUB_PER_G; ++sp) {
            int sub = g * SUB_PER_G + sp, sb = sub * 32;
            if (lane < 16) {
                int c_lo = sb + lane, c_hi = sb + lane + 16;
                float vlo = s_out[c_lo] ? 0.0f : __half2float(wr[c_lo]);
                float vhi = s_out[c_hi] ? 0.0f : __half2float(wr[c_hi]);
                uint32_t u_lo = s_out[c_lo] ? 8u : clamp_u4_q8(vlo * inv_s);
                uint32_t u_hi = s_out[c_hi] ? 8u : clamp_u4_q8(vhi * inv_s);
                qr[sub * 16 + lane] = (uint8_t)(u_lo | (u_hi << 4));
                if (!s_out[c_lo]) {
                    double wh = (double)((int)u_lo - 8) * (double)sf;
                    double r = (double)vlo - wh;
                    err2 += r * r; wn2 += wh * wh;
                }
                if (!s_out[c_hi]) {
                    double wh = (double)((int)u_hi - 8) * (double)sf;
                    double r = (double)vhi - wh;
                    err2 += r * r; wn2 += wh * wh;
                }
            }
        }
    }
    err2 = warp_reduce_sum_f64(err2);
    wn2 = warp_reduce_sum_f64(wn2);
    if (lane == 0) {
        E_perp[row] = double_to_float_ru(sqrt(err2) * NORM_F64_RU);
        Wh_norm[row] = double_to_float_ru(sqrt(wn2) * NORM_F64_RU);
        W_norm_up[row] = float2half_ceil_pos(double_to_float_ru(sqrt(wtot2) * NORM_F64_RU));
        if constexpr (I8_OUT) {
            float eo = double_to_float_ru(sqrt(out_err2) * NORM_F64_RU);
            S_out_i8[V + row] = float2half_ceil_pos(eo);
        }
    }
}

// ============================================================================
// 3. Dynamic Activation Prep (P0-2: exact FP64 norms of real residual + P0-3 safe scratch!)
//    H_params layout (stride HP_STRIDE = 8 floats per token):
//      0: h_p_norm_up     (>= ||h_P||_2)
//      1: scale1          (exact FP32)
//      2: scale2          (exact FP32; 0.0f for 1-stage)
//      3: rh_norm_up      (>= ||h_P - s1*q1 - s2*q2||_2)
//      4: h_o_norm_up     (>= ||h_C||_2)
//      5: h_tot_norm_up   (>= ||h||_2)
//      6: h1_norm_up      (>= ||s1*q1||_2)
//      7: h2_norm_up      (>= ||s2*q2||_2)
// ============================================================================
static constexpr int HP_STRIDE = 8;

template <int K_OUT, int B, bool TWO_STAGE>
__global__ void prep_h_coord_kernel(
    const __half* __restrict__ H, const uint8_t* __restrict__ is_outlier, const int* __restrict__ out_dims,
    int8_t* __restrict__ H_q1, int8_t* __restrict__ H_q2, float* __restrict__ H_out,
    float* __restrict__ H_params, int32_t* __restrict__ Sum32_1, int32_t* __restrict__ Sum32_2
) {
    int b = blockIdx.x; if (b >= B) return;
    int tid = threadIdx.x;
    __shared__ float hs[D_VAL];
    __shared__ float h_orig[D_VAL];
    __shared__ uint8_t s_out[D_VAL];
    // P0-3: distinct scratch buffers per reduction + trailing __syncthreads() in helpers!
    __shared__ double red_d0[8], red_d1[8], red_d2[8], red_d3[8], red_d4[8], red_d5[8];
    __shared__ float red_f0[8], red_f1[8];

    const __half* hr = H + (size_t)b * D_VAL;
    double s2_p = 0.0, s2_tot = 0.0;
    float amax1 = 0.0f;
    for (int i = tid; i < D_VAL; i += blockDim.x) {
        uint8_t o = (K_OUT > 0) ? is_outlier[i] : 0;
        s_out[i] = o;
        float vf = __half2float(hr[i]);
        double vd = (double)vf;
        s2_tot += vd * vd;
        float vp = o ? 0.0f : vf;
        h_orig[i] = vp;
        hs[i] = vp;
        if (!o) s2_p += vd * vd;
        amax1 = fmaxf(amax1, fabsf(vp));
    }
    double os2 = 0.0;
    if constexpr (K_OUT > 0) {
        float ov = (tid < K_OUT) ? __half2float(hr[out_dims[tid]]) : 0.0f;
        if (tid < K_OUT) H_out[(size_t)b * K_OUT + tid] = ov;
        os2 = (double)ov * (double)ov;
    }
    double d_os2 = block_reduce_sum_f64(os2, red_d0);
    double d_s2p = block_reduce_sum_f64(s2_p, red_d1);
    double d_s2t = block_reduce_sum_f64(s2_tot, red_d2);
    float max1 = block_reduce_max_f32(amax1, red_f0);
    float scale1 = (max1 > 0.0f) ? (max1 / 127.0f) : 1.0f;
    float inv_s1 = (max1 > 0.0f) ? (127.0f / max1) : 0.0f;

    int8_t* q1r = H_q1 + (size_t)b * D_VAL;
    float amax2 = 0.0f;
    double h1s2 = 0.0;
    for (int i = tid; i < D_VAL; i += blockDim.x) {
        float v = h_orig[i];
        int q1 = s_out[i] ? 0 : clamp_i8_127(v * inv_s1);
        q1r[i] = (int8_t)q1;
        double h1v = (double)q1 * (double)scale1;
        h1s2 += h1v * h1v;
        double r1 = s_out[i] ? 0.0 : ((double)v - h1v);
        hs[i] = (float)r1;
        amax2 = fmaxf(amax2, fabsf((float)r1));
    }
    double d_h1s2 = block_reduce_sum_f64(h1s2, red_d3);

    float scale2 = 0.0f;
    double err2 = 0.0, h2s2 = 0.0;
    int8_t* q2r = H_q2 ? (H_q2 + (size_t)b * D_VAL) : nullptr;
    if constexpr (TWO_STAGE) {
        float max2 = block_reduce_max_f32(amax2, red_f1);
        scale2 = (max2 > 0.0f) ? (max2 / 127.0f) : 1.0f;
        float inv_s2 = (max2 > 0.0f) ? (127.0f / max2) : 0.0f;
        for (int i = tid; i < D_VAL; i += blockDim.x) {
            int q2 = s_out[i] ? 0 : clamp_i8_127(hs[i] * inv_s2);
            q2r[i] = (int8_t)q2;
            // Exact real residual of STORED (scale1, q1, scale2, q2) in FP64!
            double h1v = (double)q1r[i] * (double)scale1;
            double h2v = (double)q2 * (double)scale2;
            h2s2 += h2v * h2v;
            double r2 = s_out[i] ? 0.0 : ((double)h_orig[i] - h1v - h2v);
            err2 += r2 * r2;
        }
    } else {
        for (int i = tid; i < D_VAL; i += blockDim.x) {
            if (q2r) q2r[i] = 0;
            double h1v = (double)q1r[i] * (double)scale1;
            double r1 = s_out[i] ? 0.0 : ((double)h_orig[i] - h1v);
            err2 += r1 * r1;
        }
    }
    double d_err2 = block_reduce_sum_f64(err2, red_d4);
    double d_h2s2 = block_reduce_sum_f64(h2s2, red_d5);

    if (tid == 0) {
        H_params[b * HP_STRIDE + 0] = double_to_float_ru(sqrt(d_s2p) * NORM_F64_RU);
        H_params[b * HP_STRIDE + 1] = scale1;
        H_params[b * HP_STRIDE + 2] = scale2;
        H_params[b * HP_STRIDE + 3] = double_to_float_ru(sqrt(d_err2) * NORM_F64_RU);
        H_params[b * HP_STRIDE + 4] = double_to_float_ru(sqrt(d_os2) * NORM_F64_RU);
        H_params[b * HP_STRIDE + 5] = double_to_float_ru(sqrt(d_s2t) * NORM_F64_RU);
        H_params[b * HP_STRIDE + 6] = double_to_float_ru(sqrt(d_h1s2) * NORM_F64_RU);
        H_params[b * HP_STRIDE + 7] = double_to_float_ru(sqrt(d_h2s2) * NORM_F64_RU);
    }
    if (Sum32_1 && tid < SUB32_C) {
        int sum1 = 0, sum2 = 0, base = tid * 32;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            sum1 += (int)q1r[base + k];
            if constexpr (TWO_STAGE) sum2 += (int)q2r[base + k];
        }
        Sum32_1[(size_t)b * SUB32_C + tid] = sum1;
        if (Sum32_2) Sum32_2[(size_t)b * SUB32_C + tid] = TWO_STAGE ? sum2 : 0;
    }
}

// ============================================================================
// 4. Screened GEMV Kernels (1-stage & 2-stage, derived conservative bounds!)
// ============================================================================

template <int K_OUT, int B, int ROWS_PER_BLOCK, bool WRITE_BOUND>
__global__ void int8_2s_screen_kernel(
    const int8_t* __restrict__ Q, const __half* __restrict__ W_out,
    const float* __restrict__ S_w, const float* __restrict__ E_perp, const float* __restrict__ Wh_norm,
    const __half* __restrict__ W_norm_up,
    const int8_t* __restrict__ H_q1, const int8_t* __restrict__ H_q2,
    const float* __restrict__ H_out, const float* __restrict__ H_params,
    float* __restrict__ out_ub, float* __restrict__ out_lb,
    float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    __shared__ uint32_t sh1[IT_I8_C][(B <= 2 ? B : 1)][4][32];
    __shared__ uint32_t sh2[IT_I8_C][(B <= 2 ? B : 1)][4][32];
    __shared__ float s_hp[B][HP_STRIDE];
    __shared__ float s_ho[B][K_OUT > 0 ? K_OUT : 1];

    const uint4* p1 = reinterpret_cast<const uint4*>(H_q1);
    const uint4* p2 = reinterpret_cast<const uint4*>(H_q2);
    if constexpr (B <= 2) {
        for (int i = threadIdx.x; i < B * N_U4_C; i += blockDim.x) {
            int b = i / N_U4_C, col = i - b * N_U4_C, it = col >> 5, ln = col & 31;
            uint4 v1 = p1[i], v2 = p2[i];
            sh1[it][b][0][ln] = v1.x; sh1[it][b][1][ln] = v1.y; sh1[it][b][2][ln] = v1.z; sh1[it][b][3][ln] = v1.w;
            sh2[it][b][0][ln] = v2.x; sh2[it][b][1][ln] = v2.y; sh2[it][b][2][ln] = v2.z; sh2[it][b][3][ln] = v2.w;
        }
    }
    for (int i = threadIdx.x; i < B * HP_STRIDE; i += blockDim.x) s_hp[i / HP_STRIDE][i % HP_STRIDE] = H_params[i];
    if constexpr (K_OUT > 0) {
        for (int i = threadIdx.x; i < B * K_OUT; i += blockDim.x) s_ho[i / K_OUT][i % K_OUT] = H_out[i];
    }
    __syncthreads();

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_BLOCK + warp;
    float zh[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) zh[b] = -INFINITY;

    if (row < V) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(Q + (size_t)row * D_VAL);
        int a1[B], a2[B];
        #pragma unroll
        for (int b = 0; b < B; ++b) { a1[b] = 0; a2[b] = 0; }
        #pragma unroll
        for (int it = 0; it < IT_I8_C; ++it) {
            int col = lane + it * 32;
            if (col < N_U4_C) {
                uint4 qv = q_u4[col];
                #pragma unroll
                for (int b = 0; b < B; ++b) {
                    uint32_t h1x, h1y, h1z, h1w, h2x, h2y, h2z, h2w;
                    if constexpr (B <= 2) {
                        h1x = sh1[it][b][0][lane]; h1y = sh1[it][b][1][lane]; h1z = sh1[it][b][2][lane]; h1w = sh1[it][b][3][lane];
                        h2x = sh2[it][b][0][lane]; h2y = sh2[it][b][1][lane]; h2z = sh2[it][b][2][lane]; h2w = sh2[it][b][3][lane];
                    } else {
                        uint4 v1 = p1[(size_t)b * N_U4_C + col], v2 = p2[(size_t)b * N_U4_C + col];
                        h1x = v1.x; h1y = v1.y; h1z = v1.z; h1w = v1.w;
                        h2x = v2.x; h2y = v2.y; h2z = v2.z; h2w = v2.w;
                    }
                    a1[b] = sdot4_i8(qv.x, h1x, a1[b]); a1[b] = sdot4_i8(qv.y, h1y, a1[b]);
                    a1[b] = sdot4_i8(qv.z, h1z, a1[b]); a1[b] = sdot4_i8(qv.w, h1w, a1[b]);
                    a2[b] = sdot4_i8(qv.x, h2x, a2[b]); a2[b] = sdot4_i8(qv.y, h2y, a2[b]);
                    a2[b] = sdot4_i8(qv.z, h2z, a2[b]); a2[b] = sdot4_i8(qv.w, h2w, a2[b]);
                }
            }
        }
        float oacc[B];
        #pragma unroll
        for (int b = 0; b < B; ++b) oacc[b] = 0.0f;
        if constexpr (K_OUT > 0) {
            if (lane < K_OUT) {
                float wv = __half2float(W_out[(size_t)row * K_OUT + lane]);
                #pragma unroll
                for (int b = 0; b < B; ++b) oacc[b] = wv * s_ho[b][lane];
            }
        }
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            int s1i = warp_reduce_sum_i32(a1[b]);
            int s2i = warp_reduce_sum_i32(a2[b]);
            float od = (K_OUT > 0) ? warp_reduce_sum_f32(oacc[b]) : 0.0f;
            if (lane == 0) {
                float z_val = S_w[row] * ((float)s1i * s_hp[b][1] + (float)s2i * s_hp[b][2]) + od;
                if constexpr (WRITE_BOUND) {
                    float wn = Wh_norm[row];
                    float e_q = fmaf_ru_pos(E_perp[row], s_hp[b][0], fmul_ru_pos(wn, s_hp[b][3]));
                    float h12 = fadd_ru_pos(s_hp[b][6], s_hp[b][7]);
                    float e_fp = fmul_ru_pos(c_gamma_zhat_i8, fmul_ru_pos(wn, h12));
                    if constexpr (K_OUT > 0) {
                        float wt_u = __half2float(W_norm_up[row]);
                        e_fp = fmaf_ru_pos(c_gamma_out, fmul_ru_pos(wt_u, s_hp[b][4]), e_fp);
                    }
                    float err = fadd_ru_pos(fadd_ru_pos(e_q, e_fp), SUBNORM_GUARD);
                    out_ub[(size_t)b * V + row] = fadd_ru_safe(z_val, err);
                    if (out_lb) out_lb[(size_t)b * V + row] = fsub_rd_safe(z_val, err);
                } else {
                    out_ub[(size_t)b * V + row] = z_val;
                }
                zh[b] = z_val;
            }
        }
    }
    __shared__ float wv_s[B][ROWS_PER_BLOCK];
    __shared__ int wi_s[B][ROWS_PER_BLOCK];
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < B; ++b) { wv_s[b][warp] = zh[b]; wi_s[b][warp] = (row < V) ? row : 0x7fffffff; }
    }
    __syncthreads();
    if (threadIdx.x < B) {
        int b = threadIdx.x;
        float bv = wv_s[b][0]; int bi = wi_s[b][0];
        #pragma unroll
        for (int r = 1; r < ROWS_PER_BLOCK; ++r)
            if (better_f32(wv_s[b][r], wi_s[b][r], bv, bi)) { bv = wv_s[b][r]; bi = wi_s[b][r]; }
        blk_val[(size_t)b * gridDim.x + blockIdx.x] = bv;
        blk_idx[(size_t)b * gridDim.x + blockIdx.x] = bi;
    }
}

template <int K_OUT, int B, int ROWS_PER_BLOCK>
__global__ void int8_2s_screen_bchunk_kernel(
    const int8_t* __restrict__ Q, const float* __restrict__ S_w,
    const float* __restrict__ E_perp, const float* __restrict__ Wh_norm,
    const int8_t* __restrict__ H_q1, const int8_t* __restrict__ H_q2,
    const float* __restrict__ H_params,
    float* __restrict__ out_ub, float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    __shared__ float s_hp[B][HP_STRIDE];
    __shared__ float wv_s[B][ROWS_PER_BLOCK];
    __shared__ int wi_s[B][ROWS_PER_BLOCK];
    for (int i = threadIdx.x; i < B * HP_STRIDE; i += blockDim.x) s_hp[i / HP_STRIDE][i % HP_STRIDE] = H_params[i];
    __syncthreads();

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_BLOCK + warp;
    if (row < V) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(Q + (size_t)row * D_VAL);
        uint4 qv[IT_I8_C];
        #pragma unroll
        for (int it = 0; it < IT_I8_C; ++it) {
            int col = lane + it * 32;
            if (col < N_U4_C) qv[it] = q_u4[col];
        }
        float sw = S_w[row], ep = E_perp[row], wn = Wh_norm[row];
        const uint4* p1 = reinterpret_cast<const uint4*>(H_q1);
        const uint4* p2 = reinterpret_cast<const uint4*>(H_q2);
        #pragma unroll 1
        for (int b = 0; b < B; ++b) {
            int a1 = 0, a2 = 0;
            #pragma unroll
            for (int it = 0; it < IT_I8_C; ++it) {
                int col = lane + it * 32;
                if (col < N_U4_C) {
                    uint4 v1 = p1[(size_t)b * N_U4_C + col];
                    uint4 v2 = p2[(size_t)b * N_U4_C + col];
                    a1 = sdot4_i8(qv[it].x, v1.x, a1); a1 = sdot4_i8(qv[it].y, v1.y, a1);
                    a1 = sdot4_i8(qv[it].z, v1.z, a1); a1 = sdot4_i8(qv[it].w, v1.w, a1);
                    a2 = sdot4_i8(qv[it].x, v2.x, a2); a2 = sdot4_i8(qv[it].y, v2.y, a2);
                    a2 = sdot4_i8(qv[it].z, v2.z, a2); a2 = sdot4_i8(qv[it].w, v2.w, a2);
                }
            }
            int s1i = warp_reduce_sum_i32(a1);
            int s2i = warp_reduce_sum_i32(a2);
            if (lane == 0) {
                float z_val = sw * ((float)s1i * s_hp[b][1] + (float)s2i * s_hp[b][2]);
                float e_q = fmaf_ru_pos(ep, s_hp[b][0], fmul_ru_pos(wn, s_hp[b][3]));
                float h12 = fadd_ru_pos(s_hp[b][6], s_hp[b][7]);
                float e_fp = fmul_ru_pos(c_gamma_zhat_i8, fmul_ru_pos(wn, h12));
                float err = fadd_ru_pos(fadd_ru_pos(e_q, e_fp), SUBNORM_GUARD);
                out_ub[(size_t)b * V + row] = fadd_ru_safe(z_val, err);
                wv_s[b][warp] = z_val; wi_s[b][warp] = row;
            }
        }
    } else if (lane == 0) {
        for (int b = 0; b < B; ++b) { wv_s[b][warp] = -INFINITY; wi_s[b][warp] = 0x7fffffff; }
    }
    __syncthreads();
    for (int b = threadIdx.x; b < B; b += blockDim.x) {
        float bv = wv_s[b][0]; int bi = wi_s[b][0];
        #pragma unroll
        for (int r = 1; r < ROWS_PER_BLOCK; ++r)
            if (better_f32(wv_s[b][r], wi_s[b][r], bv, bi)) { bv = wv_s[b][r]; bi = wi_s[b][r]; }
        blk_val[(size_t)b * gridDim.x + blockIdx.x] = bv;
        blk_idx[(size_t)b * gridDim.x + blockIdx.x] = bi;
    }
}

// Q4 screening kernel supporting BOTH TWO_STAGE=true (2-stage INT8+INT8) and TWO_STAGE=false (1-stage INT8)!
template <int G, int K_OUT, bool I8_OUT, int B, int ROWS_PER_BLOCK, bool WRITE_BOUND, bool TWO_STAGE>
__global__ void q4_screen_kernel(
    const uint8_t* __restrict__ Q, const __half* __restrict__ S_w,
    const __half* __restrict__ W_out_f16, const int8_t* __restrict__ W_out_i8, const __half* __restrict__ S_out_i8,
    const float* __restrict__ E_perp, const float* __restrict__ Wh_norm, const __half* __restrict__ W_norm_up,
    const int8_t* __restrict__ H_q1, const int8_t* __restrict__ H_q2,
    const float* __restrict__ H_out, const float* __restrict__ H_params,
    const int32_t* __restrict__ Sum32_1, const int32_t* __restrict__ Sum32_2,
    float* __restrict__ out_ub, float* __restrict__ out_lb,
    float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    constexpr int NG = D_VAL / G;
    __shared__ uint32_t sh1[IT_Q4_C][(B <= 2 ? B : 1)][8][16];
    __shared__ uint32_t sh2[IT_Q4_C][(TWO_STAGE && B <= 2 ? B : 1)][8][16];
    __shared__ int32_t s_sum1[IT_Q4_C][B][16];
    __shared__ int32_t s_sum2[IT_Q4_C][TWO_STAGE ? B : 1][16];
    __shared__ float s_hp[B][HP_STRIDE];
    __shared__ float s_ho[B][K_OUT > 0 ? K_OUT : 1];

    const uint4* p1 = reinterpret_cast<const uint4*>(H_q1);
    const uint4* p2 = reinterpret_cast<const uint4*>(H_q2);
    if constexpr (B <= 2) {
        for (int i = threadIdx.x; i < B * N_U4_C; i += blockDim.x) {
            int b = i / N_U4_C, rem = i - b * N_U4_C, sub = rem >> 1, u = rem & 1, it = sub >> 4, ln = sub & 15;
            uint4 v1 = p1[i];
            sh1[it][b][u * 4 + 0][ln] = v1.x; sh1[it][b][u * 4 + 1][ln] = v1.y;
            sh1[it][b][u * 4 + 2][ln] = v1.z; sh1[it][b][u * 4 + 3][ln] = v1.w;
            if constexpr (TWO_STAGE) {
                uint4 v2 = p2[i];
                sh2[it][b][u * 4 + 0][ln] = v2.x; sh2[it][b][u * 4 + 1][ln] = v2.y;
                sh2[it][b][u * 4 + 2][ln] = v2.z; sh2[it][b][u * 4 + 3][ln] = v2.w;
            }
        }
    }
    for (int i = threadIdx.x; i < B * SUB32_C; i += blockDim.x) {
        int b = i / SUB32_C, sub = i - b * SUB32_C;
        s_sum1[sub >> 4][b][sub & 15] = Sum32_1[i];
        if constexpr (TWO_STAGE) s_sum2[sub >> 4][b][sub & 15] = Sum32_2[i];
    }
    for (int i = threadIdx.x; i < B * HP_STRIDE; i += blockDim.x) s_hp[i / HP_STRIDE][i % HP_STRIDE] = H_params[i];
    if constexpr (K_OUT > 0) {
        for (int i = threadIdx.x; i < B * K_OUT; i += blockDim.x) s_ho[i / K_OUT][i % K_OUT] = H_out[i];
    }
    __syncthreads();

    int row_in_blk = threadIdx.x >> 4, lane16 = threadIdx.x & 15;
    int row = blockIdx.x * ROWS_PER_BLOCK + row_in_blk;
    float zh[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) zh[b] = -INFINITY;

    if (row < V) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(Q + (size_t)row * (D_VAL / 2));
        const __half* s_row = S_w + (size_t)row * NG;
        float facc1[B], facc2[B];
        #pragma unroll
        for (int b = 0; b < B; ++b) { facc1[b] = 0.0f; facc2[b] = 0.0f; }
        #pragma unroll
        for (int it = 0; it < IT_Q4_C; ++it) {
            int sub = lane16 + it * 16;
            if (sub < SUB32_C) {
                uint4 qv = q_u4[sub];
                int g = (G == 32) ? sub : (sub >> 2);
                float sw = __half2float(s_row[g]);
                uint32_t lo0 = qv.x & 0x0F0F0F0Fu, hi0 = (qv.x >> 4) & 0x0F0F0F0Fu;
                uint32_t lo1 = qv.y & 0x0F0F0F0Fu, hi1 = (qv.y >> 4) & 0x0F0F0F0Fu;
                uint32_t lo2 = qv.z & 0x0F0F0F0Fu, hi2 = (qv.z >> 4) & 0x0F0F0F0Fu;
                uint32_t lo3 = qv.w & 0x0F0F0F0Fu, hi3 = (qv.w >> 4) & 0x0F0F0F0Fu;
                #pragma unroll
                for (int b = 0; b < B; ++b) {
                    uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
                    if constexpr (B <= 2) {
                        a0 = sh1[it][b][0][lane16]; a1 = sh1[it][b][1][lane16]; a2 = sh1[it][b][2][lane16]; a3 = sh1[it][b][3][lane16];
                        a4 = sh1[it][b][4][lane16]; a5 = sh1[it][b][5][lane16]; a6 = sh1[it][b][6][lane16]; a7 = sh1[it][b][7][lane16];
                    } else {
                        uint4 u0 = p1[(size_t)b * N_U4_C + sub * 2 + 0], u1 = p1[(size_t)b * N_U4_C + sub * 2 + 1];
                        a0 = u0.x; a1 = u0.y; a2 = u0.z; a3 = u0.w; a4 = u1.x; a5 = u1.y; a6 = u1.z; a7 = u1.w;
                    }
                    int d1 = sdot4_i8(lo0, a0, 0); d1 = sdot4_i8(lo1, a1, d1); d1 = sdot4_i8(lo2, a2, d1); d1 = sdot4_i8(lo3, a3, d1);
                    d1 = sdot4_i8(hi0, a4, d1); d1 = sdot4_i8(hi1, a5, d1); d1 = sdot4_i8(hi2, a6, d1); d1 = sdot4_i8(hi3, a7, d1);
                    d1 -= 8 * s_sum1[it][b][lane16];
                    facc1[b] = fmaf((float)d1, sw, facc1[b]);

                    if constexpr (TWO_STAGE) {
                        uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
                        if constexpr (B <= 2) {
                            b0 = sh2[it][b][0][lane16]; b1 = sh2[it][b][1][lane16]; b2 = sh2[it][b][2][lane16]; b3 = sh2[it][b][3][lane16];
                            b4 = sh2[it][b][4][lane16]; b5 = sh2[it][b][5][lane16]; b6 = sh2[it][b][6][lane16]; b7 = sh2[it][b][7][lane16];
                        } else {
                            uint4 w0 = p2[(size_t)b * N_U4_C + sub * 2 + 0], w1 = p2[(size_t)b * N_U4_C + sub * 2 + 1];
                            b0 = w0.x; b1 = w0.y; b2 = w0.z; b3 = w0.w; b4 = w1.x; b5 = w1.y; b6 = w1.z; b7 = w1.w;
                        }
                        int d2 = sdot4_i8(lo0, b0, 0); d2 = sdot4_i8(lo1, b1, d2); d2 = sdot4_i8(lo2, b2, d2); d2 = sdot4_i8(lo3, b3, d2);
                        d2 = sdot4_i8(hi0, b4, d2); d2 = sdot4_i8(hi1, b5, d2); d2 = sdot4_i8(hi2, b6, d2); d2 = sdot4_i8(hi3, b7, d2);
                        d2 -= 8 * s_sum2[it][b][lane16];
                        facc2[b] = fmaf((float)d2, sw, facc2[b]);
                    }
                }
            }
        }
        float oacc[B];
        #pragma unroll
        for (int b = 0; b < B; ++b) oacc[b] = 0.0f;
        if constexpr (K_OUT > 0) {
            if constexpr (!I8_OUT) {
                const __half* wor = W_out_f16 + (size_t)row * K_OUT;
                #pragma unroll
                for (int k = lane16; k < K_OUT; k += 16) {
                    float wv = __half2float(wor[k]);
                    #pragma unroll
                    for (int b = 0; b < B; ++b) oacc[b] = fmaf(wv, s_ho[b][k], oacc[b]);
                }
            } else {
                const int8_t* wor = W_out_i8 + (size_t)row * K_OUT;
                float os = __half2float(S_out_i8[row]);
                #pragma unroll
                for (int k = lane16; k < K_OUT; k += 16) {
                    float wv = (float)wor[k] * os;
                    #pragma unroll
                    for (int b = 0; b < B; ++b) oacc[b] = fmaf(wv, s_ho[b][k], oacc[b]);
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            float s1f = halfwarp_reduce_sum_f32(facc1[b]);
            float s2f = TWO_STAGE ? halfwarp_reduce_sum_f32(facc2[b]) : 0.0f;
            float od = (K_OUT > 0) ? halfwarp_reduce_sum_f32(oacc[b]) : 0.0f;
            if (lane16 == 0) {
                float z_val = TWO_STAGE ? (s1f * s_hp[b][1] + s2f * s_hp[b][2] + od)
                                        : (s1f * s_hp[b][1] + od);
                if constexpr (WRITE_BOUND) {
                    float wn = Wh_norm[row];
                    float eout_s = (K_OUT > 0 && I8_OUT) ? __half2float(S_out_i8[V + row]) : 0.0f;
                    float e_q = fmaf_ru_pos(E_perp[row], s_hp[b][0],
                                 fmaf_ru_pos(wn, s_hp[b][3],
                                             fmul_ru_pos(eout_s, s_hp[b][4])));
                    float h12 = TWO_STAGE ? fadd_ru_pos(s_hp[b][6], s_hp[b][7]) : s_hp[b][6];
                    float e_fp = fmul_ru_pos(c_gamma_zhat_q4, fmul_ru_pos(wn, h12));
                    if constexpr (K_OUT > 0) {
                        float wout_u = fadd_ru_pos(__half2float(W_norm_up[row]), eout_s);
                        e_fp = fmaf_ru_pos(c_gamma_out, fmul_ru_pos(wout_u, s_hp[b][4]), e_fp);
                    }
                    float err = fadd_ru_pos(fadd_ru_pos(e_q, e_fp), SUBNORM_GUARD);
                    out_ub[(size_t)b * V + row] = fadd_ru_safe(z_val, err);
                    if (out_lb) out_lb[(size_t)b * V + row] = fsub_rd_safe(z_val, err);
                } else {
                    out_ub[(size_t)b * V + row] = z_val;
                }
                zh[b] = z_val;
            }
        }
    }
    __shared__ float wv_s[B][ROWS_PER_BLOCK];
    __shared__ int wi_s[B][ROWS_PER_BLOCK];
    if (lane16 == 0) {
        #pragma unroll
        for (int b = 0; b < B; ++b) { wv_s[b][row_in_blk] = zh[b]; wi_s[b][row_in_blk] = (row < V) ? row : 0x7fffffff; }
    }
    __syncthreads();
    if (threadIdx.x < B) {
        int b = threadIdx.x;
        float bv = wv_s[b][0]; int bi = wi_s[b][0];
        #pragma unroll
        for (int r = 1; r < ROWS_PER_BLOCK; ++r)
            if (better_f32(wv_s[b][r], wi_s[b][r], bv, bi)) { bv = wv_s[b][r]; bi = wi_s[b][r]; }
        blk_val[(size_t)b * gridDim.x + blockIdx.x] = bv;
        blk_idx[(size_t)b * gridDim.x + blockIdx.x] = bi;
    }
}

template <int G, int K_OUT, int B, int ROWS_PER_BLOCK>
__global__ void q4_2s_screen_bchunk_ceil_kernel(
    const uint8_t* __restrict__ Q, const __half* __restrict__ S_w,
    const int8_t* __restrict__ W_out_i8, const __half* __restrict__ S_out_i8,
    const float* __restrict__ E_perp, const float* __restrict__ Wh_norm, const __half* __restrict__ W_norm_up,
    const int8_t* __restrict__ H_q1, const int8_t* __restrict__ H_q2,
    const float* __restrict__ H_out, const float* __restrict__ H_params,
    const int32_t* __restrict__ Sum32_1, const int32_t* __restrict__ Sum32_2,
    float* __restrict__ out_ub, float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    constexpr int NG = D_VAL / G;
    __shared__ float s_hp[B][HP_STRIDE];
    __shared__ float s_ho[B][K_OUT];
    __shared__ float wv_s[B][ROWS_PER_BLOCK];
    __shared__ int wi_s[B][ROWS_PER_BLOCK];
    for (int i = threadIdx.x; i < B * HP_STRIDE; i += blockDim.x) s_hp[i / HP_STRIDE][i % HP_STRIDE] = H_params[i];
    for (int i = threadIdx.x; i < B * K_OUT; i += blockDim.x) s_ho[i / K_OUT][i % K_OUT] = H_out[i];
    __syncthreads();

    int row_in_blk = threadIdx.x >> 4, lane16 = threadIdx.x & 15;
    int row = blockIdx.x * ROWS_PER_BLOCK + row_in_blk;
    if (row < V) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(Q + (size_t)row * (D_VAL / 2));
        const __half* s_row = S_w + (size_t)row * NG;
        uint4 qv[IT_Q4_C];
        float sw[IT_Q4_C];
        #pragma unroll
        for (int it = 0; it < IT_Q4_C; ++it) {
            int sub = lane16 + it * 16;
            if (sub < SUB32_C) {
                qv[it] = q_u4[sub];
                sw[it] = __half2float(s_row[(G == 32) ? sub : (sub >> 2)]);
            }
        }
        float os = __half2float(S_out_i8[row]);
        float wo0 = (float)W_out_i8[(size_t)row * K_OUT + lane16] * os;
        float wo1 = (float)W_out_i8[(size_t)row * K_OUT + lane16 + 16] * os;
        float ep = E_perp[row], wn = Wh_norm[row], eo_s = __half2float(S_out_i8[V + row]);
        float wout_u = fadd_ru_safe(__half2float(W_norm_up[row]), eo_s);
        const uint4* p1 = reinterpret_cast<const uint4*>(H_q1);
        const uint4* p2 = reinterpret_cast<const uint4*>(H_q2);

        #pragma unroll 1
        for (int b = 0; b < B; ++b) {
            float facc1 = 0.0f, facc2 = 0.0f;
            #pragma unroll
            for (int it = 0; it < IT_Q4_C; ++it) {
                int sub = lane16 + it * 16;
                if (sub < SUB32_C) {
                    uint32_t lo0 = qv[it].x & 0x0F0F0F0Fu, hi0 = (qv[it].x >> 4) & 0x0F0F0F0Fu;
                    uint32_t lo1 = qv[it].y & 0x0F0F0F0Fu, hi1 = (qv[it].y >> 4) & 0x0F0F0F0Fu;
                    uint32_t lo2 = qv[it].z & 0x0F0F0F0Fu, hi2 = (qv[it].z >> 4) & 0x0F0F0F0Fu;
                    uint32_t lo3 = qv[it].w & 0x0F0F0F0Fu, hi3 = (qv[it].w >> 4) & 0x0F0F0F0Fu;
                    uint4 u0 = p1[(size_t)b * N_U4_C + sub * 2 + 0];
                    uint4 u1 = p1[(size_t)b * N_U4_C + sub * 2 + 1];
                    int d1 = sdot4_i8(lo0, u0.x, 0); d1 = sdot4_i8(lo1, u0.y, d1); d1 = sdot4_i8(lo2, u0.z, d1); d1 = sdot4_i8(lo3, u0.w, d1);
                    d1 = sdot4_i8(hi0, u1.x, d1); d1 = sdot4_i8(hi1, u1.y, d1); d1 = sdot4_i8(hi2, u1.z, d1); d1 = sdot4_i8(hi3, u1.w, d1);
                    d1 -= 8 * Sum32_1[(size_t)b * SUB32_C + sub];
                    facc1 = fmaf((float)d1, sw[it], facc1);

                    uint4 w0 = p2[(size_t)b * N_U4_C + sub * 2 + 0];
                    uint4 w1 = p2[(size_t)b * N_U4_C + sub * 2 + 1];
                    int d2 = sdot4_i8(lo0, w0.x, 0); d2 = sdot4_i8(lo1, w0.y, d2); d2 = sdot4_i8(lo2, w0.z, d2); d2 = sdot4_i8(lo3, w0.w, d2);
                    d2 = sdot4_i8(hi0, w1.x, d2); d2 = sdot4_i8(hi1, w1.y, d2); d2 = sdot4_i8(hi2, w1.z, d2); d2 = sdot4_i8(hi3, w1.w, d2);
                    d2 -= 8 * Sum32_2[(size_t)b * SUB32_C + sub];
                    facc2 = fmaf((float)d2, sw[it], facc2);
                }
            }
            float oacc = fmaf(wo0, s_ho[b][lane16], wo1 * s_ho[b][lane16 + 16]);
            float s1f = halfwarp_reduce_sum_f32(facc1);
            float s2f = halfwarp_reduce_sum_f32(facc2);
            float od = halfwarp_reduce_sum_f32(oacc);
            if (lane16 == 0) {
                float z_val = s1f * s_hp[b][1] + s2f * s_hp[b][2] + od;
                float e_q = fmaf_ru_pos(ep, s_hp[b][0], fmaf_ru_pos(wn, s_hp[b][3], fmul_ru_pos(eo_s, s_hp[b][4])));
                float h12 = fadd_ru_pos(s_hp[b][6], s_hp[b][7]);
                float e_fp = fmaf_ru_pos(c_gamma_out, fmul_ru_pos(wout_u, s_hp[b][4]),
                                         fmul_ru_pos(c_gamma_zhat_q4, fmul_ru_pos(wn, h12)));
                float err = fadd_ru_pos(fadd_ru_pos(e_q, e_fp), SUBNORM_GUARD);
                out_ub[(size_t)b * V + row] = fadd_ru_safe(z_val, err);
                wv_s[b][row_in_blk] = z_val; wi_s[b][row_in_blk] = row;
            }
        }
    } else if (lane16 == 0) {
        for (int b = 0; b < B; ++b) { wv_s[b][row_in_blk] = -INFINITY; wi_s[b][row_in_blk] = 0x7fffffff; }
    }
    __syncthreads();
    for (int b = threadIdx.x; b < B; b += blockDim.x) {
        float bv = wv_s[b][0]; int bi = wi_s[b][0];
        #pragma unroll
        for (int r = 1; r < ROWS_PER_BLOCK; ++r)
            if (better_f32(wv_s[b][r], wi_s[b][r], bv, bi)) { bv = wv_s[b][r]; bi = wi_s[b][r]; }
        blk_val[(size_t)b * gridDim.x + blockIdx.x] = bv;
        blk_idx[(size_t)b * gridDim.x + blockIdx.x] = bi;
    }
}

// ============================================================================
// 5. P0-1 & P0-2: Canonical Anchor, Safe Filter, Parallel Rescore, FP64 Escalation!
// ============================================================================

template <int B>
__global__ void anchor_top1_canon_kernel(
    const float* __restrict__ blk_val, const int* __restrict__ blk_idx, int nblk,
    const __half* __restrict__ W, const __half* __restrict__ H,
    const __half* __restrict__ W_norm_up, const float* __restrict__ H_params,
    int* __restrict__ out_vstar, float* __restrict__ out_zstar_lb,
    int* __restrict__ out_surv_cnt, int* __restrict__ out_escalate
) {
    int b = blockIdx.x, tid = threadIdx.x;
    __shared__ float sv[256]; __shared__ int si[256];
    const float* bvr = blk_val + (size_t)b * nblk;
    const int* bir = blk_idx + (size_t)b * nblk;
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = tid; i < nblk; i += 256)
        if (better_f32(bvr[i], bir[i], bv, bi)) { bv = bvr[i]; bi = bir[i]; }
    sv[tid] = bv; si[tid] = bi; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && better_f32(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    int vstar = (si[0] >= 0 && si[0] < 0x7fffffff) ? si[0] : 0;
    // P0-1 FIX: Warp 0 scores vstar using the EXACT SAME canonical 32-thread warp reduction!
    if (tid < 32) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)vstar * D_VAL);
        const uint4* h_u4 = reinterpret_cast<const uint4*>(H + (size_t)b * D_VAL);
        float z_f32 = canonical_dot_f16_f32_warp(w_u4, h_u4, tid);
        if (tid == 0) {
            float e_dot = dot_err_bound_f32(__half2float(W_norm_up[vstar]), H_params[b * HP_STRIDE + 5]);
            float z_lb = fsub_rd_safe(z_f32, e_dot);
            out_vstar[b] = vstar;
            out_zstar_lb[b] = z_lb;
            out_surv_cnt[b] = 0;
            out_escalate[b] = 0;
        }
    }
}

template <int B>
__global__ void filter_compact_kernel(
    const float* __restrict__ ub, int V, const float* __restrict__ zstar_lb,
    int* __restrict__ surv_idx, int* __restrict__ surv_cnt
) {
    int b = blockIdx.y;
    float thr = zstar_lb[b];
    const float* ub_row = ub + (size_t)b * V;
    int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
    // !(ub < thr) is TRUE for NaN/inf so nonfinite bounds are NEVER silently dropped!
    bool keep = (i < V) && (!(ub_row[i] < thr));
    __shared__ int s_cnt, s_off, s_buf[256];
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    if (keep) { int pos = atomicAdd(&s_cnt, 1); s_buf[pos] = i; }
    __syncthreads();
    if (tid == 0 && s_cnt > 0) s_off = atomicAdd(&surv_cnt[b], s_cnt);
    __syncthreads();
    if (tid < s_cnt) {
        int dst = s_off + tid;
        if (dst < MAX_SURV) surv_idx[(size_t)b * MAX_SURV + dst] = s_buf[tid];
    }
}

// Helper to merge a (ub, id) candidate into a (top1_ub, top1_id, top2_ub, top2_id) tracker with distinct IDs
__device__ __forceinline__ void update_top2_ub(
    float u, int id, float& u1, int& i1, float& u2, int& i2
) {
    if (id < 0 || id == 0x7fffffff) return;
    if (id == i1) { if (u > u1) u1 = u; return; }
    if (u > u1 || (u == u1 && id < i1) || i1 == 0x7fffffff) {
        if (i1 != 0x7fffffff && i1 != id) { u2 = u1; i2 = i1; }
        u1 = u; i1 = id;
    } else if (id != i1 && (u > u2 || (u == u2 && id < i2) || i2 == 0x7fffffff)) {
        u2 = u; i2 = id;
    }
}

template <int B>
__global__ void rescore_top1_canon_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H,
    const __half* __restrict__ W_norm_up, const float* __restrict__ H_params,
    const int* __restrict__ surv_idx, const int* __restrict__ surv_cnt,
    float* __restrict__ blk_best_v, int* __restrict__ blk_best_i,
    float* __restrict__ blk_best_lb, int* __restrict__ blk_best_lb_i,
    float* __restrict__ blk_u1, int* __restrict__ blk_i1,
    float* __restrict__ blk_u2, int* __restrict__ blk_i2
) {
    int b = blockIdx.y, cnt = min(surv_cnt[b], MAX_SURV);
    int warp_in_blk = threadIdx.x >> 5, lane = threadIdx.x & 31, nw_blk = blockDim.x >> 5;
    int gw = blockIdx.x * nw_blk + warp_in_blk, tw = gridDim.x * nw_blk;
    __shared__ uint4 s_h[N_VEC_C];
    const uint4* h_u4 = reinterpret_cast<const uint4*>(H + (size_t)b * D_VAL);
    for (int i = threadIdx.x; i < N_VEC_C; i += blockDim.x) s_h[i] = h_u4[i];
    __syncthreads();

    float h_tot_u = H_params[b * HP_STRIDE + 5];
    float best_v = -INFINITY; int best_i = 0x7fffffff;
    float best_lb = -INFINITY; int best_lb_i = 0x7fffffff;
    float u1 = -INFINITY; int i1 = 0x7fffffff;
    float u2 = -INFINITY; int i2 = 0x7fffffff;

    const int* s_row = surv_idx + (size_t)b * MAX_SURV;
    for (int s = gw; s < cnt; s += tw) {
        int row = s_row[s];
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)row * D_VAL);
        float z = canonical_dot_f16_f32_warp(w_u4, s_h, lane);
        if (lane == 0) {
            if (better_f32(z, row, best_v, best_i)) { best_v = z; best_i = row; }
            float e = dot_err_bound_f32(__half2float(W_norm_up[row]), h_tot_u);
            float z_lb = isnan(z) || isnan(e) ? -INFINITY : fsub_rd_safe(z, e);
            float z_ub = isnan(z) || isnan(e) ? INFINITY : fadd_ru_safe(z, e);
            if (better_f32(z_lb, row, best_lb, best_lb_i)) { best_lb = z_lb; best_lb_i = row; }
            update_top2_ub(z_ub, row, u1, i1, u2, i2);
        }
    }
    __shared__ float wv[8], wlb[8], wu1[8], wu2[8];
    __shared__ int wi[8], wlbi[8], wi1[8], wi2[8];
    if (lane == 0) {
        wv[warp_in_blk] = best_v; wi[warp_in_blk] = best_i;
        wlb[warp_in_blk] = best_lb; wlbi[warp_in_blk] = best_lb_i;
        wu1[warp_in_blk] = u1; wi1[warp_in_blk] = i1;
        wu2[warp_in_blk] = u2; wi2[warp_in_blk] = i2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = wv[0]; int bi = wi[0];
        float blb = wlb[0]; int blbi = wlbi[0];
        float gu1 = -INFINITY; int gi1 = 0x7fffffff;
        float gu2 = -INFINITY; int gi2 = 0x7fffffff;
        for (int k = 0; k < nw_blk; ++k) {
            if (k > 0) {
                if (better_f32(wv[k], wi[k], bv, bi)) { bv = wv[k]; bi = wi[k]; }
                if (better_f32(wlb[k], wlbi[k], blb, blbi)) { blb = wlb[k]; blbi = wlbi[k]; }
            }
            update_top2_ub(wu1[k], wi1[k], gu1, gi1, gu2, gi2);
            update_top2_ub(wu2[k], wi2[k], gu1, gi1, gu2, gi2);
        }
        size_t o = (size_t)b * gridDim.x + blockIdx.x;
        blk_best_v[o] = bv; blk_best_i[o] = bi;
        blk_best_lb[o] = blb; blk_best_lb_i[o] = blbi;
        blk_u1[o] = gu1; blk_i1[o] = gi1;
        blk_u2[o] = gu2; blk_i2[o] = gi2;
    }
}

template <int B>
__global__ void finalize_top1_cert_kernel(
    const float* __restrict__ bv_arr, const int* __restrict__ bi_arr,
    const float* __restrict__ blb_arr, const int* __restrict__ blbi_arr,
    const float* __restrict__ bu1_arr, const int* __restrict__ bi1_arr,
    const float* __restrict__ bu2_arr, const int* __restrict__ bi2_arr,
    const float* __restrict__ zstar_lb, const int* __restrict__ surv_cnt,
    int n_rblk, int* __restrict__ out_pred, int* __restrict__ out_escalate, int* __restrict__ escalate_counter
) {
    int b = blockIdx.x;
    if (threadIdx.x == 0) {
        size_t off = (size_t)b * n_rblk;
        float bv = bv_arr[off]; int bi = bi_arr[off];
        float blb = blb_arr[off]; int blbi = blbi_arr[off];
        float gu1 = -INFINITY; int gi1 = 0x7fffffff;
        float gu2 = -INFINITY; int gi2 = 0x7fffffff;
        for (int k = 0; k < n_rblk; ++k) {
            if (k > 0) {
                if (better_f32(bv_arr[off + k], bi_arr[off + k], bv, bi)) { bv = bv_arr[off + k]; bi = bi_arr[off + k]; }
                if (better_f32(blb_arr[off + k], blbi_arr[off + k], blb, blbi)) { blb = blb_arr[off + k]; blbi = blbi_arr[off + k]; }
            }
            update_top2_ub(bu1_arr[off + k], bi1_arr[off + k], gu1, gi1, gu2, gi2);
            update_top2_ub(bu2_arr[off + k], bi2_arr[off + k], gu1, gi1, gu2, gi2);
        }
        // Certified unique real/FP64 winner iff challenger_ub < best_lb AND best_lb >= zstar_lb AND no overflow
        float chal_ub = (gi1 != blbi) ? gu1 : gu2;
        bool certified_unique = (surv_cnt[b] > 0) && (surv_cnt[b] <= MAX_SURV) &&
                                (blbi >= 0 && blbi < 0x7fffffff) &&
                                isfinite(blb) && (isfinite(chal_ub) || gi2 == 0x7fffffff) &&
                                (blb >= zstar_lb[b]) &&
                                (chal_ub < blb);
        if (certified_unique) {
            out_pred[b] = blbi;
            out_escalate[b] = 0;
        } else {
            out_pred[b] = bi;
            out_escalate[b] = 1;
            if (escalate_counter) atomicAdd(escalate_counter, 1);
        }
    }
}

// Device-guarded exact FP64 tie-break escalation (zero host sync! Returns instantly when flag==0!)
template <int B>
__global__ void rescore_top1_fp64_fallback_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H,
    const int* __restrict__ surv_idx, const int* __restrict__ surv_cnt,
    const int* __restrict__ vstar_ptr, const int* __restrict__ escalate_flag,
    int* __restrict__ out_pred
) {
    int b = blockIdx.x;
    if (!escalate_flag[b]) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    __shared__ __half s_h[D_VAL];
    const __half* hr = H + (size_t)b * D_VAL;
    for (int i = tid; i < D_VAL; i += blockDim.x) s_h[i] = hr[i];
    __syncthreads();
    int cnt = min(surv_cnt[b], MAX_SURV);
    const int* s_row = surv_idx + (size_t)b * MAX_SURV;
    double bv = -INFINITY; int bi = 0x7fffffff;
    // Always include vstar explicitly
    if (warp == 0) {
        int vs = vstar_ptr[b];
        double zv = exact_dot_f16_f64_warp(W + (size_t)vs * D_VAL, s_h, lane);
        if (lane == 0 && better_f64(zv, vs, bv, bi)) { bv = zv; bi = vs; }
    }
    for (int s = warp; s < cnt; s += nw) {
        int row = s_row[s];
        double zv = exact_dot_f16_f64_warp(W + (size_t)row * D_VAL, s_h, lane);
        if (lane == 0 && better_f64(zv, row, bv, bi)) { bv = zv; bi = row; }
    }
    __shared__ double sv[8]; __shared__ int si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        double gv = sv[0]; int gi = si[0];
        for (int k = 1; k < nw; ++k) if (better_f64(sv[k], si[k], gv, gi)) { gv = sv[k]; gi = si[k]; }
        out_pred[b] = gi;
    }
}

// ============================================================================
// 5b. Canonical Top-K (K=10, 40) + Automatic FP64 Tie-Break Escalation!
// ============================================================================

template <int K>
__global__ void anchor_topk_canon_kernel(
    const float* __restrict__ blk_val, const int* __restrict__ blk_idx, int nblk,
    const __half* __restrict__ W, const __half* __restrict__ H,
    const __half* __restrict__ W_norm_up, const float* __restrict__ H_params,
    float* __restrict__ out_tau_k_lb, int* __restrict__ out_surv_cnt, int* __restrict__ out_escalate
) {
    __shared__ float sv[256]; __shared__ int si[256];
    __shared__ int anchor_ids[K]; __shared__ float anchor_z_lb[K];
    int tid = threadIdx.x;
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = tid; i < nblk; i += 256)
        if (better_f32(blk_val[i], blk_idx[i], bv, bi)) { bv = blk_val[i]; bi = blk_idx[i]; }
    sv[tid] = bv; si[tid] = bi; __syncthreads();
    if (tid == 0) {
        for (int k = 0; k < K; ++k) {
            float m = -INFINITY; int mj = 0;
            for (int j = 0; j < 256; ++j) if (sv[j] > m) { m = sv[j]; mj = j; }
            anchor_ids[k] = (si[mj] >= 0 && si[mj] < 0x7fffffff) ? si[mj] : k;
            sv[mj] = -INFINITY;
        }
    }
    __syncthreads();
    int warp = tid >> 5, lane = tid & 31;
    const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
    float h_tot_u = H_params[5];
    for (int k = warp; k < K; k += 8) {
        int id = anchor_ids[k];
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)id * D_VAL);
        float z = canonical_dot_f16_f32_warp(w_u4, h_u4, lane);
        if (lane == 0) {
            float e = dot_err_bound_f32(__half2float(W_norm_up[id]), h_tot_u);
            anchor_z_lb[k] = isnan(z) || isnan(e) ? -INFINITY : fsub_rd_safe(z, e);
        }
    }
    __syncthreads();
    if (tid == 0) {
        float mn = anchor_z_lb[0];
        for (int k = 1; k < K; ++k) mn = fminf(mn, anchor_z_lb[k]);
        *out_tau_k_lb = mn; *out_surv_cnt = 0; *out_escalate = 0;
    }
}

__global__ void rescore_write_logits_canon_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H,
    const int* __restrict__ surv_idx, const int* __restrict__ surv_cnt, float* __restrict__ surv_z
) {
    int cnt = min(*surv_cnt, MAX_SURV);
    int warp_in_blk = threadIdx.x >> 5, lane = threadIdx.x & 31, nw_blk = blockDim.x >> 5;
    int gw = blockIdx.x * nw_blk + warp_in_blk, tw = gridDim.x * nw_blk;
    __shared__ uint4 s_h[N_VEC_C];
    const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
    for (int i = threadIdx.x; i < N_VEC_C; i += blockDim.x) s_h[i] = h_u4[i];
    __syncthreads();
    for (int s = gw; s < cnt; s += tw) {
        int row = surv_idx[s];
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)row * D_VAL);
        float z = canonical_dot_f16_f32_warp(w_u4, s_h, lane);
        if (lane == 0) surv_z[s] = z;
    }
}

// Lean zero-truncation FP32 top-K selector for the FP16 baseline (no norm checks!)
template <int K>
__global__ void select_topk_f32_baseline_kernel(
    const int* __restrict__ surv_idx, const float* __restrict__ surv_z, const int* __restrict__ surv_cnt,
    const float* __restrict__ tau_k_ptr, int* __restrict__ out_ids, float* __restrict__ out_vals
) {
    int cnt = min(*surv_cnt, MAX_SURV);
    float thr = *tau_k_ptr;
    constexpr int CAP = 1024;
    __shared__ int c_cnt;
    __shared__ float c_val[CAP];
    __shared__ int c_id[CAP];
    int tid = threadIdx.x;
    if (tid == 0) c_cnt = 0;
    __syncthreads();
    for (int s = tid; s < cnt; s += blockDim.x) {
        float v = surv_z[s];
        if (!(v < thr)) {
            int pos = atomicAdd(&c_cnt, 1);
            if (pos < CAP) { c_val[pos] = v; c_id[pos] = surv_idx[s]; }
        }
    }
    __syncthreads();
    if (c_cnt > CAP || c_cnt < K) {
        for (int k = 0; k < K; ++k) {
            float bv = -INFINITY; int bi = 0x7fffffff;
            for (int s = tid; s < cnt; s += blockDim.x) {
                float v = surv_z[s]; int id = surv_idx[s];
                bool skip = false;
                for (int p = 0; p < k; ++p) if (out_ids[p] == id) { skip = true; break; }
                if (!skip && better_f32(v, id, bv, bi)) { bv = v; bi = id; }
            }
            c_val[tid] = bv; c_id[tid] = bi; __syncthreads();
            for (int st = 128; st > 0; st >>= 1) {
                if (tid < st && better_f32(c_val[tid + st], c_id[tid + st], c_val[tid], c_id[tid])) {
                    c_val[tid] = c_val[tid + st]; c_id[tid] = c_id[tid + st];
                }
                __syncthreads();
            }
            if (tid == 0) { out_ids[k] = c_id[0]; out_vals[k] = c_val[0]; }
            __syncthreads();
        }
        return;
    }
    if (tid == 0) {
        for (int k = 0; k < K; ++k) {
            float bv = -INFINITY; int bi = 0x7fffffff; int mj = 0;
            for (int j = 0; j < c_cnt; ++j) {
                if (better_f32(c_val[j], c_id[j], bv, bi)) { bv = c_val[j]; bi = c_id[j]; mj = j; }
            }
            out_ids[k] = bi; out_vals[k] = bv;
            c_val[mj] = -INFINITY;
        }
    }
}

template <int K>
__global__ void select_topk_cert_kernel(
    const int* __restrict__ surv_idx, const float* __restrict__ surv_z, const int* __restrict__ surv_cnt,
    const __half* __restrict__ W_norm_up, const float* __restrict__ H_params,
    const float* __restrict__ tau_k_lb_ptr,
    int* __restrict__ out_ids, float* __restrict__ out_vals,
    int* __restrict__ out_escalate, int* __restrict__ escalate_counter, int* __restrict__ overflow_flag,
    int* __restrict__ ambig_idx, int* __restrict__ ambig_cnt
) {
    int cnt = min(*surv_cnt, MAX_SURV);
    float tau_k_lb = *tau_k_lb_ptr;
    float h_tot_u = H_params[5];
    constexpr int CAP = 1024;
    __shared__ int c_cnt, s_any_bad, s_amb_cnt;
    __shared__ float c_val[CAP];
    __shared__ int c_id[CAP];
    __shared__ float top_lb[K], top_ub[K];
    int tid = threadIdx.x;
    if (tid == 0) { c_cnt = 0; s_any_bad = 0; s_amb_cnt = 0; }
    __syncthreads();

    // Keep candidates with upper bound >= tau_k_lb (guaranteed to include all real top-K)
    for (int s = tid; s < cnt; s += blockDim.x) {
        float v = surv_z[s];
        int id = surv_idx[s];
        float e = dot_err_bound_f32(__half2float(W_norm_up[id]), h_tot_u);
        float v_ub = (isnan(v) || isnan(e)) ? INFINITY : fadd_ru_safe(v, e);
        if (!(v_ub < tau_k_lb)) {
            int pos = atomicAdd(&c_cnt, 1);
            if (pos < CAP) { c_val[pos] = v; c_id[pos] = id; }
        }
    }
    __syncthreads();

    if (c_cnt > CAP || c_cnt < K || *surv_cnt > MAX_SURV) {
        if (tid == 0 && overflow_flag && c_cnt > CAP) atomicAdd(overflow_flag, 1);
        for (int k = 0; k < K; ++k) {
            float bv = -INFINITY; int bi = 0x7fffffff;
            for (int s = tid; s < cnt; s += blockDim.x) {
                float v = surv_z[s]; int id = surv_idx[s];
                bool skip = false;
                for (int p = 0; p < k; ++p) if (out_ids[p] == id) { skip = true; break; }
                if (!skip && better_f32(v, id, bv, bi)) { bv = v; bi = id; }
            }
            c_val[tid] = bv; c_id[tid] = bi; __syncthreads();
            for (int st = 128; st > 0; st >>= 1) {
                if (tid < st && better_f32(c_val[tid + st], c_id[tid + st], c_val[tid], c_id[tid])) {
                    c_val[tid] = c_val[tid + st]; c_id[tid] = c_id[tid + st];
                }
                __syncthreads();
            }
            if (tid == 0) { out_ids[k] = c_id[0]; out_vals[k] = c_val[0]; }
            __syncthreads();
        }
    } else if (tid == 0) {
        for (int k = 0; k < K; ++k) {
            float bv = -INFINITY; int bi = 0x7fffffff; int mj = 0;
            for (int j = 0; j < c_cnt; ++j) {
                if (better_f32(c_val[j], c_id[j], bv, bi)) { bv = c_val[j]; bi = c_id[j]; mj = j; }
            }
            out_ids[k] = bi; out_vals[k] = bv;
            c_val[mj] = -INFINITY;
        }
    }
    __syncthreads();

    // P0-2 Check: Verify exact real-arithmetic ordering separation across ALL top-K pairs AND boundary!
    if (tid == 0) {
        for (int k = 0; k < K; ++k) {
            int id = out_ids[k];
            float v = out_vals[k];
            float e = dot_err_bound_f32(__half2float(W_norm_up[id]), h_tot_u);
            top_lb[k] = (isnan(v) || isnan(e)) ? -INFINITY : fsub_rd_safe(v, e);
            top_ub[k] = (isnan(v) || isnan(e)) ? INFINITY : fadd_ru_safe(v, e);
            if (!isfinite(top_lb[k]) || !isfinite(top_ub[k])) s_any_bad = 1;
        }
        for (int k = 0; k < K - 1; ++k) {
            if (!(top_lb[k] > top_ub[k + 1])) s_any_bad = 1;
        }
        if (!(top_lb[K - 1] >= tau_k_lb)) s_any_bad = 1;
    }
    __syncthreads();
    // Conservative threshold for selective FP64 fallback: min_{k < K} top_lb[k]
    float k_lb = top_lb[0];
    #pragma unroll
    for (int k = 1; k < K; ++k) k_lb = fminf(k_lb, top_lb[k]);
    // Parallel boundary check vs ALL remaining survivors not in top-K
    for (int s = tid; s < cnt; s += blockDim.x) {
        int id = surv_idx[s];
        float v = surv_z[s];
        float e = dot_err_bound_f32(__half2float(W_norm_up[id]), h_tot_u);
        float v_ub = (isnan(v) || isnan(e)) ? INFINITY : fadd_ru_safe(v, e);
        if (!(v_ub < k_lb)) {
            int pos = atomicAdd(&s_amb_cnt, 1);
            if (pos < MAX_SURV) ambig_idx[pos] = id;
            bool in_k = false;
            #pragma unroll
            for (int k = 0; k < K; ++k) if (out_ids[k] == id) { in_k = true; break; }
            if (!in_k) s_any_bad = 1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        *ambig_cnt = s_amb_cnt;
        if (s_any_bad || *surv_cnt > MAX_SURV || s_amb_cnt < K || s_amb_cnt > MAX_SURV) {
            *out_escalate = 1;
            if (escalate_counter) atomicAdd(escalate_counter, 1);
        } else {
            *out_escalate = 0;
        }
    }
}

// Device-guarded SELECTIVE exact FP64 top-K fallback (only rescores ~40-60 overlapping boundary rows, NOT all survivors!)
template <int K>
__global__ void topk_fp64_fallback_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H,
    const int* __restrict__ surv_idx, const int* __restrict__ surv_cnt,
    const int* __restrict__ ambig_idx, const int* __restrict__ ambig_cnt,
    const int* __restrict__ escalate_flag,
    int* __restrict__ out_ids, float* __restrict__ out_vals, double* __restrict__ surv_z64
) {
    if (!(*escalate_flag)) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    int acnt = *ambig_cnt;
    bool use_ambig = (acnt >= K && acnt <= MAX_SURV && *surv_cnt <= MAX_SURV);
    const int* list_ptr = use_ambig ? ambig_idx : surv_idx;
    int cnt = use_ambig ? acnt : min(*surv_cnt, MAX_SURV);
    __shared__ __half s_h[D_VAL];
    for (int i = tid; i < D_VAL; i += blockDim.x) s_h[i] = H[i];
    __syncthreads();
    for (int s = warp; s < cnt; s += nw) {
        int row = list_ptr[s];
        double z = exact_dot_f16_f64_warp(W + (size_t)row * D_VAL, s_h, lane);
        if (lane == 0) surv_z64[s] = z;
    }
    __syncthreads();
    __shared__ double sv[256]; __shared__ int si[256];
    for (int k = 0; k < K; ++k) {
        double bv = -INFINITY; int bi = 0x7fffffff;
        for (int s = tid; s < cnt; s += blockDim.x) {
            int id = list_ptr[s];
            bool skip = false;
            for (int p = 0; p < k; ++p) if (out_ids[p] == id) { skip = true; break; }
            if (!skip && better_f64(surv_z64[s], id, bv, bi)) { bv = surv_z64[s]; bi = id; }
        }
        sv[tid] = bv; si[tid] = bi; __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st && better_f64(sv[tid + st], si[tid + st], sv[tid], si[tid])) {
                sv[tid] = sv[tid + st]; si[tid] = si[tid + st];
            }
            __syncthreads();
        }
        if (tid == 0) { out_ids[k] = si[0]; out_vals[k] = (float)sv[0]; }
        __syncthreads();
    }
}

// ============================================================================
// 6. P0-4: Genuine Verified GLOBAL Top-M (M=1, 4, 16) Stripped GPU Comparator!
//    Exact theorem: partition [0, V) across G2 blocks; each block finds EXACT
//    top-M of its partition; 1 final block merges G2*M -> EXACT global top-M!
// ============================================================================

template <int M, int NBLK2>
__global__ void global_topm_stage1_kernel(
    const float* __restrict__ zhat, int V, float* __restrict__ blk_v, int* __restrict__ blk_i
) {
    int tid = threadIdx.x, b = blockIdx.x;
    int t_global = b * blockDim.x + tid;
    int t_stride = gridDim.x * blockDim.x;
    // Per-thread sorted descending top-M register array (tie-break: smaller id wins!)
    float lv[M]; int li[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) { lv[m] = -INFINITY; li[m] = 0x7fffffff; }
    for (int i = t_global; i < V; i += t_stride) {
        float v = zhat[i];
        if (better_f32(v, i, lv[M - 1], li[M - 1])) {
            int pos = M - 1;
            while (pos > 0 && better_f32(v, i, lv[pos - 1], li[pos - 1])) {
                lv[pos] = lv[pos - 1]; li[pos] = li[pos - 1];
                pos--;
            }
            lv[pos] = v; li[pos] = i;
        }
    }
    // Block-level exact top-M selection: M rounds of block argmax over each thread's cursor!
    int cur = 0;
    __shared__ float sv[256]; __shared__ int si[256]; __shared__ int sw[256]; __shared__ int s_win_tid;
    for (int m = 0; m < M; ++m) {
        float tv = (cur < M) ? lv[cur] : -INFINITY;
        int ti = (cur < M) ? li[cur] : 0x7fffffff;
        sv[tid] = tv; si[tid] = ti; sw[tid] = tid;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && better_f32(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
                sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; sw[tid] = sw[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            blk_v[b * M + m] = sv[0];
            blk_i[b * M + m] = si[0];
            s_win_tid = sw[0];
        }
        __syncthreads();
        if (tid == s_win_tid) cur++;
        __syncthreads();
    }
}

template <int M>
__global__ void global_topm_stage2_kernel(
    const float* __restrict__ blk_v, const int* __restrict__ blk_i, int total,
    int* __restrict__ out_ids, float* __restrict__ out_vals
) {
    int tid = threadIdx.x;
    // Note: total <= 64*16 = 1024. M rounds of exact block argmax over [0, total)!
    __shared__ uint8_t used[1024];
    for (int i = tid; i < total; i += blockDim.x) used[i] = 0;
    __syncthreads();
    __shared__ float sv[256]; __shared__ int si[256]; __shared__ int sp[256];
    for (int m = 0; m < M; ++m) {
        float bv = -INFINITY; int bi = 0x7fffffff; int bp = -1;
        for (int i = tid; i < total; i += blockDim.x) {
            if (!used[i] && better_f32(blk_v[i], blk_i[i], bv, bi)) {
                bv = blk_v[i]; bi = blk_i[i]; bp = i;
            }
        }
        sv[tid] = bv; si[tid] = bi; sp[tid] = bp;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && better_f32(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
                sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; sp[tid] = sp[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            out_ids[m] = si[0];
            out_vals[m] = sv[0];
            if (sp[0] >= 0) used[sp[0]] = 1;
        }
        __syncthreads();
    }
}

// Fast canonical rescore of exact M candidates (1 block, M <= 16 warps!)
template <int M>
__global__ void rescore_topm_canon_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H,
    const int* __restrict__ cand_ids, int* __restrict__ out_pred
) {
    constexpr int NW = (M <= 8) ? M : 8;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ uint4 s_h[N_VEC_C];
    const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
    for (int i = threadIdx.x; i < N_VEC_C; i += blockDim.x) s_h[i] = h_u4[i];
    __syncthreads();
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int m = warp; m < M; m += NW) {
        int id = cand_ids[m];
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)id * D_VAL);
        float z = canonical_dot_f16_f32_warp(w_u4, s_h, lane);
        if (lane == 0 && better_f32(z, id, bv, bi)) { bv = z; bi = id; }
    }
    __shared__ float sv[8]; __shared__ int si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float gv = sv[0]; int gi = si[0];
        for (int k = 1; k < NW; ++k) if (better_f32(sv[k], si[k], gv, gi)) { gv = sv[k]; gi = si[k]; }
        *out_pred = gi;
    }
}

// ============================================================================
// 7. Full FP64-endpoint Bound Safety Check (counts violations AND nonfinite!)
// ============================================================================

__global__ void bound_check_f64_reduce_kernel(
    const double* __restrict__ z64, const float* __restrict__ ub, const float* __restrict__ lb,
    int V, double* __restrict__ out_max_under_ub, double* __restrict__ out_max_over_lb,
    int* __restrict__ out_viol_cnt, int* __restrict__ out_nonfinite_cnt,
    double* __restrict__ out_max_abs_err
) {
    double m_ub = -1e30, m_lb = -1e30, m_ae = 0.0;
    int viol = 0, nf = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
        double ze = z64[i], u = (double)ub[i], l = (double)lb[i];
        if (!isfinite(ze) || !isfinite(u) || !isfinite(l)) { nf++; continue; }
        double du = ze - u;
        double dl = l - ze;
        m_ub = fmax(m_ub, du);
        m_lb = fmax(m_lb, dl);
        m_ae = fmax(m_ae, fabs(ze - 0.5 * (u + l)));
        if (du > 0.0 || dl > 0.0) viol++;
    }
    __shared__ double sm_d0[8], sm_d1[8], sm_d2[8];
    __shared__ float sm_f0[8], sm_f1[8];
    // Simple block reductions via distinct scratch (zero hazard!)
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    auto bmax_d = [&](double v, double* sm) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v = fmax(v, __shfl_xor(v, off, 32));
        if (lane == 0) sm[warp] = v;
        __syncthreads();
        if (warp == 0) {
            double x = (lane < nw) ? sm[lane] : -1e30;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) x = fmax(x, __shfl_xor(x, off, 32));
            if (lane == 0) sm[0] = x;
        }
        __syncthreads();
        double r = sm[0]; __syncthreads(); return r;
    };
    double gub = bmax_d(m_ub, sm_d0);
    double glb = bmax_d(m_lb, sm_d1);
    double gae = bmax_d(m_ae, sm_d2);
    int tv = (int)block_reduce_sum_f32((float)viol, sm_f0);
    int tnf = (int)block_reduce_sum_f32((float)nf, sm_f1);
    if (threadIdx.x == 0) {
        out_max_under_ub[blockIdx.x] = gub;
        out_max_over_lb[blockIdx.x] = glb;
        out_max_abs_err[blockIdx.x] = gae;
        if (tv > 0) atomicAdd(out_viol_cnt, tv);
        if (tnf > 0) atomicAdd(out_nonfinite_cnt, tnf);
    }
}

// ============================================================================
// Host helpers
// ============================================================================

struct BenchStats { std::vector<double> samples; double min_v, med_v, max_v, spread_v; };
static BenchStats calc_stats(std::vector<double> s) {
    std::vector<double> c = s; std::sort(c.begin(), c.end());
    return {s, c.front(), c[c.size() / 2], c.back(), c.back() - c.front()};
}
static std::string stats_json(const BenchStats& st, int prec = 5) {
    std::ostringstream os; os << std::fixed << std::setprecision(prec);
    os << "{\"samples\":[";
    for (size_t i = 0; i < st.samples.size(); ++i) { if (i) os << ","; os << st.samples[i]; }
    os << "],\"min\":" << st.min_v << ",\"median\":" << st.med_v << ",\"max\":" << st.max_v << ",\"spread\":" << st.spread_v << "}";
    return os.str();
}

template <typename LaunchFn>
static double time_mode(
    LaunchFn fn, int n_batches, int B, bool cold_l3,
    uint4* d_flush, size_t flush_u4, uint32_t* d_sink, hipEvent_t* evs, hipEvent_t* eve
) {
    float total_ms = 0.0f;
    if (cold_l3) {
        for (int bi = 0; bi < n_batches; ++bi) {
            flush_l3_kernel<<<256, 256>>>(d_flush, flush_u4, d_sink);
            HIP_CHECK(hipEventRecord(evs[bi], 0));
            fn(bi);
            HIP_CHECK(hipEventRecord(eve[bi], 0));
        }
        HIP_CHECK(hipEventSynchronize(eve[n_batches - 1]));
        for (int bi = 0; bi < n_batches; ++bi) {
            float dt = 0.0f; HIP_CHECK(hipEventElapsedTime(&dt, evs[bi], eve[bi]));
            total_ms += dt;
        }
    } else {
        HIP_CHECK(hipEventRecord(evs[0], 0));
        for (int bi = 0; bi < n_batches; ++bi) fn(bi);
        HIP_CHECK(hipEventRecord(eve[0], 0));
        HIP_CHECK(hipEventSynchronize(eve[0]));
        HIP_CHECK(hipEventElapsedTime(&total_ms, evs[0], eve[0]));
    }
    return (double)total_ms / (double)(n_batches * B);
}

static std::vector<int> load_outliers_checked(const char* path, int d_max) {
    std::vector<int> v; std::ifstream f(path);
    if (!f) { fprintf(stderr, "Cannot open outlier list %s\n", path); exit(1); }
    int x; while (f >> x) {
        if (x < 0 || x >= d_max) { fprintf(stderr, "Outlier dim %d out of range [0, %d)\n", x, d_max); exit(1); }
        v.push_back(x);
    }
    std::vector<int> s = v; std::sort(s.begin(), s.end());
    if (std::adjacent_find(s.begin(), s.end()) != s.end()) { fprintf(stderr, "Duplicate outlier dim in %s\n", path); exit(1); }
    if ((int)v.size() != 32) { fprintf(stderr, "Expected 32 outliers in %s, got %zu\n", path, v.size()); exit(1); }
    return v;
}

static void print_percentiles(std::ostream& os, const std::vector<int>& v) {
    std::vector<int> s = v; std::sort(s.begin(), s.end());
    int n = (int)s.size();
    double mean = std::accumulate(s.begin(), s.end(), 0.0) / n;
    auto pct = [&](double p) { return s[std::min(n - 1, (int)(p * n))]; };
    os << std::fixed << std::setprecision(2)
       << "{\"count\":" << n << ",\"mean\":" << mean << ",\"p50\":" << pct(0.50)
       << ",\"p75\":" << pct(0.75) << ",\"p90\":" << pct(0.90) << ",\"p95\":" << pct(0.95)
       << ",\"p99\":" << pct(0.99) << ",\"max\":" << s.back() << "}";
}

// Host helper: exact binary16 encoding for counterexample tests
static uint16_t f32_to_f16_bits(float x) {
    __half h = __float2half_rn(x);
    uint16_t u; memcpy(&u, &h, 2); return u;
}
static float f16_bits_to_f32(uint16_t u) {
    __half h; memcpy(&h, &u, 2); return __half2float(h);
}

static void read_exact(std::ifstream& f, void* dst, size_t nbytes, const char* what) {
    f.read(reinterpret_cast<char*>(dst), nbytes);
    if ((size_t)f.gcount() != nbytes) {
        fprintf(stderr, "Short read for %s: expected %zu got %lld\n", what, nbytes, (long long)f.gcount());
        exit(1);
    }
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <eval.bin> <cal32.txt> <out.json> <full|quick>\n", argv[0]);
        return 1;
    }
    const char* eval_path = argv[1];
    const char* cal32_path = argv[2];
    const char* out_json_path = argv[3];
    bool is_full = (std::string(argv[4]) == "full");

    // Initialize derived IEEE-754 gamma constants on device
    float g_dot = compute_gamma_ru(SUB32_C + 8);
    float g_zhat_q4 = compute_gamma_ru(IT_Q4_C + 12);
    float g_zhat_i8 = compute_gamma_ru(12);
    float g_out = compute_gamma_ru(12);
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_gamma_dot), &g_dot, sizeof(float)));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_gamma_zhat_q4), &g_zhat_q4, sizeof(float)));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_gamma_zhat_i8), &g_zhat_i8, sizeof(float)));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_gamma_out), &g_out, sizeof(float)));
    printf("[Step 5] D_FIXED=%d gammas: dot=%.3e zhat_q4=%.3e zhat_i8=%.3e out=%.3e\n",
           D_VAL, g_dot, g_zhat_q4, g_zhat_i8, g_out); fflush(stdout);

    // Load & validate binary dataset
    std::ifstream f(eval_path, std::ios::binary);
    if (!f) { fprintf(stderr, "Cannot open %s\n", eval_path); return 1; }
    int V = 0, d = 0, N = 0, K_ora = 0;
    read_exact(f, &V, 4, "V"); read_exact(f, &d, 4, "d"); read_exact(f, &N, 4, "N"); read_exact(f, &K_ora, 4, "K_ora");
    if (d != D_VAL) { fprintf(stderr, "Mismatch d=%d vs D_FIXED=%d\n", d, D_VAL); return 1; }
    if (V <= 0 || V > MAX_SURV || N <= 0 || K_ora != K_ORACLE) {
        fprintf(stderr, "Invalid header V=%d d=%d N=%d K_ora=%d\n", V, d, N, K_ora); return 1;
    }
    std::vector<uint16_t> W_h((size_t)V * d), H_h((size_t)N * d);
    std::vector<int32_t> reg_h(N), ora1(N), ora40((size_t)N * K_ORACLE), topp90(N);
    std::vector<float> ora40z((size_t)N * K_ORACLE), margins(N), ents(N);
    read_exact(f, W_h.data(), W_h.size() * 2, "W_h");
    read_exact(f, H_h.data(), H_h.size() * 2, "H_h");
    read_exact(f, reg_h.data(), N * 4, "reg_h");
    read_exact(f, ora1.data(), N * 4, "ora1");
    read_exact(f, ora40.data(), ora40.size() * 4, "ora40");
    read_exact(f, ora40z.data(), ora40z.size() * 4, "ora40z");
    read_exact(f, margins.data(), N * 4, "margins");
    read_exact(f, ents.data(), N * 4, "ents");
    read_exact(f, topp90.data(), N * 4, "topp90");
    printf("[Step 5] Loaded %s: V=%d d=%d N=%d mode=%s\n", eval_path, V, d, N, is_full ? "full" : "quick"); fflush(stdout);

    auto out32 = load_outliers_checked(cal32_path, d);
    std::vector<uint8_t> mask32(d, 0);
    for (int x : out32) mask32[x] = 1;

    // Mean ||h|| for isotropic OOD stress test
    double mean_hnorm = 0.0;
    for (int i = 0; i < N; ++i) {
        double s2 = 0.0;
        for (int j = 0; j < d; ++j) {
            double v = (double)f16_bits_to_f32(H_h[(size_t)i * d + j]);
            s2 += v * v;
        }
        mean_hnorm += sqrt(s2);
    }
    mean_hnorm /= N;
    const int N_ISO = is_full ? 128 : 64;
    std::vector<uint16_t> H_iso_h((size_t)N_ISO * d);
    {
        std::mt19937 rng(20261231u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> tmp(d);
        for (int i = 0; i < N_ISO; ++i) {
            double s2 = 0.0;
            for (int j = 0; j < d; ++j) { tmp[j] = nd(rng); s2 += (double)tmp[j] * tmp[j]; }
            float sc = (float)(mean_hnorm / sqrt(s2));
            for (int j = 0; j < d; ++j) H_iso_h[(size_t)i * d + j] = f32_to_f16_bits(tmp[j] * sc);
        }
    }

    // Upload W, H, H_iso, mask, flush buffers (128 MB and 256 MB!)
    __half *dW, *dH, *dH_iso;
    HIP_CHECK(hipMalloc(&dW, W_h.size() * 2)); HIP_CHECK(hipMemcpy(dW, W_h.data(), W_h.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&dH, H_h.size() * 2)); HIP_CHECK(hipMemcpy(dH, H_h.data(), H_h.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&dH_iso, H_iso_h.size() * 2)); HIP_CHECK(hipMemcpy(dH_iso, H_iso_h.data(), H_iso_h.size() * 2, hipMemcpyHostToDevice));

    uint8_t *d_mask32; int *d_out32;
    HIP_CHECK(hipMalloc(&d_mask32, d)); HIP_CHECK(hipMemcpy(d_mask32, mask32.data(), d, hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&d_out32, 32 * 4)); HIP_CHECK(hipMemcpy(d_out32, out32.data(), 32 * 4, hipMemcpyHostToDevice));

    size_t flush128_bytes = 128ull * 1024 * 1024, flush128_u4 = flush128_bytes / 16;
    size_t flush256_bytes = 256ull * 1024 * 1024, flush256_u4 = flush256_bytes / 16;
    uint4* d_flush256; uint32_t* d_sink;
    HIP_CHECK(hipMalloc(&d_flush256, flush256_bytes));
    HIP_CHECK(hipMemset(d_flush256, 0xA5, flush256_bytes));
    HIP_CHECK(hipMalloc(&d_sink, 4));
    uint4* d_flush128 = d_flush256;

    // Allocate unified ceil quantized weight buffers
    size_t q4b = (size_t)V * (d / 2), sw128 = (size_t)V * (d / 128) * 2, sw32 = (size_t)V * (d / 32) * 2;
    int8_t *dQ_i8, *dWout_i8_ceil;
    uint8_t *dQ_g128n, *dQ_g128c32_i8_ceil, *dQ_g32c32;
    __half *dSw_g128n, *dSw_g128c32_i8_ceil, *dSw_g32c32, *dWout_g32, *dSout_i8_ceil;
    __half *dWnup_i8, *dWnup_g128n, *dWnup_g128c32_i8_ceil, *dWnup_g32c32;
    float *dS_i8, *dE_i8, *dWn_i8;
    float *dE_g128n, *dWn_g128n;
    float *dE_g128c32_i8_ceil, *dWn_g128c32_i8_ceil;
    float *dE_g32c32, *dWn_g32c32;

    HIP_CHECK(hipMalloc(&dQ_i8, (size_t)V * d)); HIP_CHECK(hipMalloc(&dS_i8, V * 4));
    HIP_CHECK(hipMalloc(&dE_i8, V * 4)); HIP_CHECK(hipMalloc(&dWn_i8, V * 4)); HIP_CHECK(hipMalloc(&dWnup_i8, V * 2));

    HIP_CHECK(hipMalloc(&dQ_g128n, q4b)); HIP_CHECK(hipMalloc(&dSw_g128n, sw128));
    HIP_CHECK(hipMalloc(&dE_g128n, V * 4)); HIP_CHECK(hipMalloc(&dWn_g128n, V * 4)); HIP_CHECK(hipMalloc(&dWnup_g128n, V * 2));

    HIP_CHECK(hipMalloc(&dQ_g128c32_i8_ceil, q4b)); HIP_CHECK(hipMalloc(&dSw_g128c32_i8_ceil, sw128));
    HIP_CHECK(hipMalloc(&dWout_i8_ceil, (size_t)V * 32)); HIP_CHECK(hipMalloc(&dSout_i8_ceil, (size_t)V * 2 * 2));
    HIP_CHECK(hipMalloc(&dE_g128c32_i8_ceil, V * 4)); HIP_CHECK(hipMalloc(&dWn_g128c32_i8_ceil, V * 4));
    HIP_CHECK(hipMalloc(&dWnup_g128c32_i8_ceil, V * 2));

    HIP_CHECK(hipMalloc(&dQ_g32c32, q4b)); HIP_CHECK(hipMalloc(&dSw_g32c32, sw32));
    HIP_CHECK(hipMalloc(&dWout_g32, (size_t)V * 32 * 2));
    HIP_CHECK(hipMalloc(&dE_g32c32, V * 4)); HIP_CHECK(hipMalloc(&dWn_g32c32, V * 4));
    HIP_CHECK(hipMalloc(&dWnup_g32c32, V * 2));

    int n_ev = std::max(N, 64);
    std::vector<hipEvent_t> evs(n_ev), eve(n_ev);
    for (int i = 0; i < n_ev; ++i) { hipEventCreate(&evs[i]); hipEventCreate(&eve[i]); }
    int qblk = (V + 3) / 4;

    auto time_quant = [&](auto fn) -> double {
        fn(); HIP_CHECK(hipDeviceSynchronize());
        std::vector<double> ss;
        for (int r = 0; r < 5; ++r) {
            flush_l3_kernel<<<256, 256>>>(d_flush128, flush128_u4, d_sink);
            HIP_CHECK(hipEventRecord(evs[0], 0)); fn(); HIP_CHECK(hipEventRecord(eve[0], 0));
            HIP_CHECK(hipEventSynchronize(eve[0]));
            float dt = 0.0f; HIP_CHECK(hipEventElapsedTime(&dt, evs[0], eve[0]));
            ss.push_back(dt);
        }
        return calc_stats(ss).med_v;
    };

    double setup_i8 = time_quant([&](){ quant_w_int8_coord_ceil_kernel<0><<<qblk, 128>>>(dW, nullptr, nullptr, dQ_i8, nullptr, dS_i8, dE_i8, dWn_i8, dWnup_i8, V); });
    double setup_g128n = time_quant([&](){ quant_w_q4_soa_coord_ceil_kernel<128, 0, false><<<qblk, 128>>>(dW, nullptr, nullptr, dQ_g128n, dSw_g128n, nullptr, nullptr, nullptr, dE_g128n, dWn_g128n, dWnup_g128n, V); });
    double setup_g128c32_i8_ceil = time_quant([&](){ quant_w_q4_soa_coord_ceil_kernel<128, 32, true><<<qblk, 128>>>(dW, d_mask32, d_out32, dQ_g128c32_i8_ceil, dSw_g128c32_i8_ceil, nullptr, dWout_i8_ceil, dSout_i8_ceil, dE_g128c32_i8_ceil, dWn_g128c32_i8_ceil, dWnup_g128c32_i8_ceil, V); });
    double setup_g32c32_f16 = time_quant([&](){ quant_w_q4_soa_coord_ceil_kernel<32, 32, false><<<qblk, 128>>>(dW, d_mask32, d_out32, dQ_g32c32, dSw_g32c32, dWout_g32, nullptr, nullptr, dE_g32c32, dWn_g32c32, dWnup_g32c32, V); });
    printf("[Step 5] Setup quant cold_l3 (ms): i8=%.3f g128n=%.3f g128c32_i8_ceil=%.3f g32c32_f16=%.3f\n",
           setup_i8, setup_g128n, setup_g128c32_i8_ceil, setup_g32c32_f16); fflush(stdout);

    // Scratch buffers up to maxB = 32
    int maxB = 32, nb8 = (V + 3) / 4, nb4 = (V + 7) / 8, nb_f8 = (V + 7) / 8;
    int8_t *dHq1, *dHq2;
    float *dHout, *dHp, *dUb, *dLb, *dLogits, *dBlkVal, *dZstar, *dSurvZ, *dTopkVals;
    double *dZ64, *dSurvZ64, *dBC_u, *dBC_l, *dBC_a;
    int32_t *dSum1, *dSum2;
    int *dBlkIdx, *dVstar, *dSurvCnt, *dSurvIdx, *dPred, *dTopkIds, *dOverflow, *dEsc, *dEscCnt;
    float *dRBV, *dRBLB, *dRBU1, *dRBU2, *dTopmBV, *dTopmVals;
    int *dRBI, *dRBLBI, *dRBI1, *dRBI2, *dTopmBI, *dTopmIds, *dBC_v, *dBC_nf, *dAmbigIdx, *dAmbigCnt;

    HIP_CHECK(hipMalloc(&dHq1, (size_t)maxB * d)); HIP_CHECK(hipMalloc(&dHq2, (size_t)maxB * d));
    HIP_CHECK(hipMalloc(&dAmbigIdx, (size_t)MAX_SURV * 4)); HIP_CHECK(hipMalloc(&dAmbigCnt, 4));
    HIP_CHECK(hipMalloc(&dHout, (size_t)maxB * 32 * 4)); HIP_CHECK(hipMalloc(&dHp, (size_t)maxB * HP_STRIDE * 4));
    HIP_CHECK(hipMalloc(&dSum1, (size_t)maxB * SUB32_C * 4)); HIP_CHECK(hipMalloc(&dSum2, (size_t)maxB * SUB32_C * 4));
    HIP_CHECK(hipMalloc(&dUb, (size_t)maxB * V * 4)); HIP_CHECK(hipMalloc(&dLb, (size_t)V * 4));
    HIP_CHECK(hipMalloc(&dLogits, (size_t)V * 4));
    HIP_CHECK(hipMalloc(&dZ64, (size_t)V * 8)); HIP_CHECK(hipMalloc(&dSurvZ64, (size_t)MAX_SURV * 8));
    HIP_CHECK(hipMalloc(&dBlkVal, (size_t)maxB * nb8 * 4)); HIP_CHECK(hipMalloc(&dBlkIdx, (size_t)maxB * nb8 * 4));
    HIP_CHECK(hipMalloc(&dZstar, maxB * 4)); HIP_CHECK(hipMalloc(&dVstar, maxB * 4));
    HIP_CHECK(hipMalloc(&dSurvCnt, maxB * 4)); HIP_CHECK(hipMalloc(&dSurvIdx, (size_t)maxB * MAX_SURV * 4));
    HIP_CHECK(hipMalloc(&dPred, maxB * 4));
    HIP_CHECK(hipMalloc(&dRBV, (size_t)maxB * RBLK * 4)); HIP_CHECK(hipMalloc(&dRBI, (size_t)maxB * RBLK * 4));
    HIP_CHECK(hipMalloc(&dRBLB, (size_t)maxB * RBLK * 4)); HIP_CHECK(hipMalloc(&dRBLBI, (size_t)maxB * RBLK * 4));
    HIP_CHECK(hipMalloc(&dRBU1, (size_t)maxB * RBLK * 4)); HIP_CHECK(hipMalloc(&dRBI1, (size_t)maxB * RBLK * 4));
    HIP_CHECK(hipMalloc(&dRBU2, (size_t)maxB * RBLK * 4)); HIP_CHECK(hipMalloc(&dRBI2, (size_t)maxB * RBLK * 4));
    HIP_CHECK(hipMalloc(&dSurvZ, MAX_SURV * 4));
    HIP_CHECK(hipMalloc(&dTopkIds, 40 * 4)); HIP_CHECK(hipMalloc(&dTopkVals, 40 * 4));
    HIP_CHECK(hipMalloc(&dOverflow, 4)); HIP_CHECK(hipMalloc(&dEsc, maxB * 4)); HIP_CHECK(hipMalloc(&dEscCnt, 4));
    constexpr int G2_TOPM = 64;
    HIP_CHECK(hipMalloc(&dTopmBV, G2_TOPM * 16 * 4)); HIP_CHECK(hipMalloc(&dTopmBI, G2_TOPM * 16 * 4));
    HIP_CHECK(hipMalloc(&dTopmIds, 16 * 4)); HIP_CHECK(hipMalloc(&dTopmVals, 16 * 4));
    int bc_nblk = 120;
    HIP_CHECK(hipMalloc(&dBC_u, bc_nblk * 8)); HIP_CHECK(hipMalloc(&dBC_l, bc_nblk * 8));
    HIP_CHECK(hipMalloc(&dBC_a, bc_nblk * 8)); HIP_CHECK(hipMalloc(&dBC_v, 4)); HIP_CHECK(hipMalloc(&dBC_nf, 4));

    // Compute exact FP64 oracle for ALL N eval tokens directly on GPU!
    printf("[Step 5] Computing exact FP64 oracle for N=%d tokens...\n", N); fflush(stdout);
    std::vector<int> fp64_ora1(N);
    for (int i = 0; i < N; ++i) {
        exact_fp64_row_logits_d64_kernel<<<nb8, 128>>>(dW, dH + (size_t)i * d, dZ64, V);
        exact_fp64_argmax_kernel<<<1, 256>>>(dZ64, V, dPred);
        HIP_CHECK(hipMemcpy(&fp64_ora1[i], dPred, 4, hipMemcpyDeviceToHost));
    }
    int py_vs_fp64_top1_mism = 0;
    for (int i = 0; i < N; ++i) if (fp64_ora1[i] != ora1[i]) py_vs_fp64_top1_mism++;
    printf("[Step 5] Saved top-1 vs exact FP64 top-1 disagreements: %d/%d\n", py_vs_fp64_top1_mism, N); fflush(stdout);

    // Screening & finish launchers (UNIFIED ceil + derived rounding + canonical dot + FP64 escalation!)
    auto scr_i8 = [&](const __half* hb, float* ub, float* lb, bool wb = true) {
        prep_h_coord_kernel<0, 1, true><<<1, 256>>>(hb, nullptr, nullptr, dHq1, dHq2, nullptr, dHp, nullptr, nullptr);
        if (wb) int8_2s_screen_kernel<0, 1, 4, true><<<nb8, 128>>>(dQ_i8, nullptr, dS_i8, dE_i8, dWn_i8, dWnup_i8, dHq1, dHq2, nullptr, dHp, ub, lb, dBlkVal, dBlkIdx, V);
        else int8_2s_screen_kernel<0, 1, 4, false><<<nb8, 128>>>(dQ_i8, nullptr, dS_i8, dE_i8, dWn_i8, dWnup_i8, dHq1, dHq2, nullptr, dHp, ub, lb, dBlkVal, dBlkIdx, V);
    };
    auto scr_g128n = [&](const __half* hb, float* ub, float* lb) {
        prep_h_coord_kernel<0, 1, true><<<1, 256>>>(hb, nullptr, nullptr, dHq1, dHq2, nullptr, dHp, dSum1, dSum2);
        q4_screen_kernel<128, 0, false, 1, 8, true, true><<<nb4, 128>>>(dQ_g128n, dSw_g128n, nullptr, nullptr, nullptr, dE_g128n, dWn_g128n, dWnup_g128n, dHq1, dHq2, nullptr, dHp, dSum1, dSum2, ub, lb, dBlkVal, dBlkIdx, V);
    };
    auto scr_g128c32_i8_ceil_2s = [&](const __half* hb, float* ub, float* lb, bool wb = true) {
        prep_h_coord_kernel<32, 1, true><<<1, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
        if (wb) q4_screen_kernel<128, 32, true, 1, 8, true, true><<<nb4, 128>>>(dQ_g128c32_i8_ceil, dSw_g128c32_i8_ceil, nullptr, dWout_i8_ceil, dSout_i8_ceil, dE_g128c32_i8_ceil, dWn_g128c32_i8_ceil, dWnup_g128c32_i8_ceil, dHq1, dHq2, dHout, dHp, dSum1, dSum2, ub, lb, dBlkVal, dBlkIdx, V);
        else q4_screen_kernel<128, 32, true, 1, 8, false, true><<<nb4, 128>>>(dQ_g128c32_i8_ceil, dSw_g128c32_i8_ceil, nullptr, dWout_i8_ceil, dSout_i8_ceil, dE_g128c32_i8_ceil, dWn_g128c32_i8_ceil, dWnup_g128c32_i8_ceil, dHq1, dHq2, dHout, dHp, dSum1, dSum2, ub, lb, dBlkVal, dBlkIdx, V);
    };
    auto scr_g128c32_i8_ceil_1s = [&](const __half* hb, float* ub, float* lb, bool wb = true) {
        prep_h_coord_kernel<32, 1, false><<<1, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
        if (wb) q4_screen_kernel<128, 32, true, 1, 8, true, false><<<nb4, 128>>>(dQ_g128c32_i8_ceil, dSw_g128c32_i8_ceil, nullptr, dWout_i8_ceil, dSout_i8_ceil, dE_g128c32_i8_ceil, dWn_g128c32_i8_ceil, dWnup_g128c32_i8_ceil, dHq1, dHq2, dHout, dHp, dSum1, dSum2, ub, lb, dBlkVal, dBlkIdx, V);
        else q4_screen_kernel<128, 32, true, 1, 8, false, false><<<nb4, 128>>>(dQ_g128c32_i8_ceil, dSw_g128c32_i8_ceil, nullptr, dWout_i8_ceil, dSout_i8_ceil, dE_g128c32_i8_ceil, dWn_g128c32_i8_ceil, dWnup_g128c32_i8_ceil, dHq1, dHq2, dHout, dHp, dSum1, dSum2, ub, lb, dBlkVal, dBlkIdx, V);
    };
    auto scr_g32c32_f16 = [&](const __half* hb, float* ub, float* lb, bool wb = true) {
        prep_h_coord_kernel<32, 1, true><<<1, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
        if (wb) q4_screen_kernel<32, 32, false, 1, 8, true, true><<<nb4, 128>>>(dQ_g32c32, dSw_g32c32, dWout_g32, nullptr, nullptr, dE_g32c32, dWn_g32c32, dWnup_g32c32, dHq1, dHq2, dHout, dHp, dSum1, dSum2, ub, lb, dBlkVal, dBlkIdx, V);
        else q4_screen_kernel<32, 32, false, 1, 8, false, true><<<nb4, 128>>>(dQ_g32c32, dSw_g32c32, dWout_g32, nullptr, nullptr, dE_g32c32, dWn_g32c32, dWnup_g32c32, dHq1, dHq2, dHout, dHp, dSum1, dSum2, ub, lb, dBlkVal, dBlkIdx, V);
    };

    auto finish_top1 = [&](const __half* hb, int nbs, const __half* dWnup, bool count_esc = false) {
        anchor_top1_canon_kernel<1><<<1, 256>>>(dBlkVal, dBlkIdx, nbs, dW, hb, dWnup, dHp, dVstar, dZstar, dSurvCnt, dEsc);
        filter_compact_kernel<1><<<dim3((V + 255) / 256, 1), 256>>>(dUb, V, dZstar, dSurvIdx, dSurvCnt);
        rescore_top1_canon_kernel<1><<<dim3(RBLK, 1), 128>>>(dW, hb, dWnup, dHp, dSurvIdx, dSurvCnt, dRBV, dRBI, dRBLB, dRBLBI, dRBU1, dRBI1, dRBU2, dRBI2);
        finalize_top1_cert_kernel<1><<<1, 32>>>(dRBV, dRBI, dRBLB, dRBLBI, dRBU1, dRBI1, dRBU2, dRBI2, dZstar, dSurvCnt, RBLK, dPred, dEsc, count_esc ? dEscCnt : nullptr);
        rescore_top1_fp64_fallback_kernel<1><<<1, 256>>>(dW, hb, dSurvIdx, dSurvCnt, dVstar, dEsc, dPred);
    };

    auto fp16_nologit_8 = [&](int bi) {
        const __half* hb = dH + (size_t)bi * d;
        fp16_gemv_f32acc_kernel<1, 8, false, true><<<nb_f8, 256>>>(dW, hb, nullptr, dBlkVal, dBlkIdx, V);
        final_argmax_kernel<1><<<1, 256>>>(dBlkVal, dBlkIdx, nb_f8, dPred);
    };
    auto fp16_nologit_4 = [&](int bi) {
        const __half* hb = dH + (size_t)bi * d;
        fp16_gemv_f32acc_kernel<1, 4, false, true><<<nb8, 128>>>(dW, hb, nullptr, dBlkVal, dBlkIdx, V);
        final_argmax_kernel<1><<<1, 256>>>(dBlkVal, dBlkIdx, nb8, dPred);
    };

    std::ofstream jo(out_json_path);
    jo << "{\n";
    jo << "  \"meta\": {\"V\":" << V << ",\"d\":" << d << ",\"N\":" << N << ",\"N_iso\":" << N_ISO
       << ",\"mean_hnorm\":" << mean_hnorm << ",\"py_vs_fp64_top1_mism\":" << py_vs_fp64_top1_mism
       << ",\"gamma_dot\":" << std::scientific << std::setprecision(6) << g_dot
       << ",\"gamma_zhat_q4\":" << g_zhat_q4 << ",\"gamma_zhat_i8\":" << g_zhat_i8
       << ",\"gamma_out\":" << g_out << std::defaultfloat << "},\n";

    // =========================================================================
    // TEST 0 (only when D_FIXED==1536 & Qwen2.5 weights): ASTRA COUNTEREXAMPLE REPLAYS!
    // =========================================================================
    if (is_full && D_VAL == 1536 && V == 151936) {
        printf("\n=== ASTRA 6.3 HIGH COUNTEREXAMPLE REPLAYS (ON REAL SAVED QWEN WEIGHTS) ===\n");
        __half* dH_adv;
        HIP_CHECK(hipMalloc(&dH_adv, (size_t)d * 2));
        auto run_adv_top1 = [&](const std::vector<std::pair<int, float>>& nz) -> std::tuple<int, int, int, int> {
            std::vector<uint16_t> hbuf(d, 0);
            for (auto& kv : nz) hbuf[kv.first] = f32_to_f16_bits(kv.second);
            HIP_CHECK(hipMemcpy(dH_adv, hbuf.data(), (size_t)d * 2, hipMemcpyHostToDevice));
            // Exact FP64 ground truth
            exact_fp64_row_logits_d64_kernel<<<nb8, 128>>>(dW, dH_adv, dZ64, V);
            exact_fp64_argmax_kernel<<<1, 256>>>(dZ64, V, dPred);
            int true_id = -1; HIP_CHECK(hipMemcpy(&true_id, dPred, 4, hipMemcpyDeviceToHost));
            // Bound check
            scr_g128c32_i8_ceil_2s(dH_adv, dUb, dLb, true);
            HIP_CHECK(hipMemsetAsync(dBC_v, 0, 4, 0)); HIP_CHECK(hipMemsetAsync(dBC_nf, 0, 4, 0));
            bound_check_f64_reduce_kernel<<<bc_nblk, 256>>>(dZ64, dUb, dLb, V, dBC_u, dBC_l, dBC_v, dBC_nf, dBC_a);
            int bviol = 0, bnf = 0;
            HIP_CHECK(hipMemcpy(&bviol, dBC_v, 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(&bnf, dBC_nf, 4, hipMemcpyDeviceToHost));
            // Hero top-1 prediction + escalation check
            scr_g128c32_i8_ceil_2s(dH_adv, dUb, nullptr, true);
            finish_top1(dH_adv, nb4, dWnup_g128c32_i8_ceil, false);
            int got_id = -1, esc = 0;
            HIP_CHECK(hipMemcpy(&got_id, dPred, 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(&esc, dEsc, 4, hipMemcpyDeviceToHost));
            return {true_id, got_id, esc, bviol + bnf};
        };
        auto run_adv_topk = [&](const std::vector<std::pair<int, float>>& nz, int K_val) -> std::tuple<bool, int, int, int> {
            std::vector<uint16_t> hbuf(d, 0);
            for (auto& kv : nz) hbuf[kv.first] = f32_to_f16_bits(kv.second);
            HIP_CHECK(hipMemcpy(dH_adv, hbuf.data(), (size_t)d * 2, hipMemcpyHostToDevice));
            // Exact FP64 top-K on host from GPU dZ64
            exact_fp64_row_logits_d64_kernel<<<nb8, 128>>>(dW, dH_adv, dZ64, V);
            std::vector<double> z64_h(V);
            HIP_CHECK(hipMemcpy(z64_h.data(), dZ64, (size_t)V * 8, hipMemcpyDeviceToHost));
            std::vector<int> ord(V); std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + K_val, ord.end(), [&](int a, int b){
                return z64_h[a] > z64_h[b] || (z64_h[a] == z64_h[b] && a < b);
            });
            std::vector<int> ora_k(ord.begin(), ord.begin() + K_val);
            // Hero top-K with derived bound + FP64 escalation
            scr_g128c32_i8_ceil_2s(dH_adv, dUb, nullptr, true);
            if (K_val == 10) anchor_topk_canon_kernel<10><<<1, 256>>>(dBlkVal, dBlkIdx, nb4, dW, dH_adv, dWnup_g128c32_i8_ceil, dHp, dZstar, dSurvCnt, dEsc);
            else anchor_topk_canon_kernel<40><<<1, 256>>>(dBlkVal, dBlkIdx, nb4, dW, dH_adv, dWnup_g128c32_i8_ceil, dHp, dZstar, dSurvCnt, dEsc);
            filter_compact_kernel<1><<<dim3((V + 255) / 256, 1), 256>>>(dUb, V, dZstar, dSurvIdx, dSurvCnt);
            rescore_write_logits_canon_kernel<<<RBLK, 128>>>(dW, dH_adv, dSurvIdx, dSurvCnt, dSurvZ);
            HIP_CHECK(hipMemsetAsync(dOverflow, 0, 4, 0));
            if (K_val == 10) {
                select_topk_cert_kernel<10><<<1, 256>>>(dSurvIdx, dSurvZ, dSurvCnt, dWnup_g128c32_i8_ceil, dHp, dZstar, dTopkIds, dTopkVals, dEsc, nullptr, dOverflow, dAmbigIdx, dAmbigCnt);
                topk_fp64_fallback_kernel<10><<<1, 256>>>(dW, dH_adv, dSurvIdx, dSurvCnt, dAmbigIdx, dAmbigCnt, dEsc, dTopkIds, dTopkVals, dSurvZ64);
            } else {
                select_topk_cert_kernel<40><<<1, 256>>>(dSurvIdx, dSurvZ, dSurvCnt, dWnup_g128c32_i8_ceil, dHp, dZstar, dTopkIds, dTopkVals, dEsc, nullptr, dOverflow, dAmbigIdx, dAmbigCnt);
                topk_fp64_fallback_kernel<40><<<1, 256>>>(dW, dH_adv, dSurvIdx, dSurvCnt, dAmbigIdx, dAmbigCnt, dEsc, dTopkIds, dTopkVals, dSurvZ64);
            }
            std::vector<int> got_k(K_val); int esc = 0;
            HIP_CHECK(hipMemcpy(got_k.data(), dTopkIds, K_val * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(&esc, dEsc, 4, hipMemcpyDeviceToHost));
            bool ok = (got_k == ora_k);
            return {ok, esc, got_k[K_val - 1], ora_k[K_val - 1]};
        };

        auto [t1_true, t1_got, t1_esc, t1_bviol] = run_adv_top1({
            {53, 128.0f}, {788, -3632.0f * ldexpf(1.0f, -24)},
            {1241, -1175.0f * ldexpf(1.0f, -24)}, {1326, 1759.0f * ldexpf(1.0f, -24)}
        });
        auto [k10_ok, k10_esc, k10_glast, k10_olast] = run_adv_topk({{4, 128.0f}, {5, ldexpf(1.0f, -14)}}, 10);
        auto [k40_ok, k40_esc, k40_glast, k40_olast] = run_adv_topk({{0, 128.0f}, {1171, ldexpf(1.0f, -14)}}, 40);

        // Also replay Astra's synthetic Q4 130048 bound check (w_A = (127,1,1,0), h_C = (1024, 3/1024, 3/1024, 5/1024))
        // Directly test our derived formula on exact FP64 truth
        double exact_q4_syn = 127.0 * 1024.0 + 3.0 / 1024.0 + 3.0 / 1024.0;
        float wn_syn = double_to_float_ru(sqrt(127.0 * 127.0 + 2.0) * NORM_F64_RU);
        float hn_syn = double_to_float_ru(sqrt(1024.0 * 1024.0 + 43.0 / (1024.0 * 1024.0)) * NORM_F64_RU);
        float z_f32_bad = (127.0f * 1024.0f + 3.0f / 1024.0f) + 3.0f / 1024.0f; // rounds to 130048.0f!
        float e_fp_syn = fadd_ru_safe(fmul_ru_safe(g_out, fmul_ru_safe(wn_syn, hn_syn)), SUBNORM_GUARD);
        float ub_syn = fadd_ru_safe(z_f32_bad, e_fp_syn);
        bool syn_q4_ok = ((double)ub_syn >= exact_q4_syn);

        // Also replay Astra's synthetic INT8 16790289 bound check (1041 * 127^2)
        double exact_i8_syn = 1041.0 * 127.0 * 127.0;
        float wn_i8s = double_to_float_ru(sqrt(exact_i8_syn) * NORM_F64_RU);
        float z_i8_bad = (float)16790289; // rounds down to 16790288.0f!
        float e_i8_syn = fadd_ru_safe(fmul_ru_safe(g_zhat_i8, fmul_ru_safe(wn_i8s, wn_i8s)), SUBNORM_GUARD);
        float ub_i8_syn = fadd_ru_safe(z_i8_bad, e_i8_syn);
        bool syn_i8_ok = ((double)ub_i8_syn >= exact_i8_syn);

        printf("  P0-1 top-1 counterexample : true=%d got=%d esc=%d bviol=%d %s\n",
               t1_true, t1_got, t1_esc, t1_bviol, (t1_got == t1_true && t1_true == 117563 && t1_bviol == 0) ? "PASS" : "FAIL");
        printf("  P0-2 K=10  counterexample : exact_match=%d esc=%d last_got=%d last_ora=%d %s\n",
               (int)k10_ok, k10_esc, k10_glast, k10_olast, (k10_ok && k10_esc == 1) ? "PASS" : "FAIL");
        printf("  P0-2 K=40  counterexample : exact_match=%d esc=%d last_got=%d last_ora=%d %s\n",
               (int)k40_ok, k40_esc, k40_glast, k40_olast, (k40_ok && k40_esc == 1) ? "PASS" : "FAIL");
        printf("  P0-2 Q4  130048 bound     : ub=%.4f exact=%.6f %s\n", ub_syn, exact_q4_syn, syn_q4_ok ? "PASS" : "FAIL");
        printf("  P0-2 I8  16790289 bound   : ub=%.1f exact=%.1f %s\n", ub_i8_syn, exact_i8_syn, syn_i8_ok ? "PASS" : "FAIL");

        jo << "  \"astra_counterexamples\": {"
           << "\"top1_4nz\":{\"true_id\":" << t1_true << ",\"got_id\":" << t1_got << ",\"escalated\":" << t1_esc
           << ",\"bound_viol\":" << t1_bviol << ",\"pass\":" << ((t1_got == t1_true && t1_true == 117563 && t1_bviol == 0) ? "true" : "false") << "},"
           << "\"k10_2nz\":{\"exact_match\":" << (k10_ok ? "true" : "false") << ",\"escalated\":" << k10_esc
           << ",\"got_k10\":" << k10_glast << ",\"ora_k10\":" << k10_olast << "},"
           << "\"k40_2nz\":{\"exact_match\":" << (k40_ok ? "true" : "false") << ",\"escalated\":" << k40_esc
           << ",\"got_k40\":" << k40_glast << ",\"ora_k40\":" << k40_olast << "},"
           << "\"syn_q4_130048\":{\"ub\":" << std::fixed << std::setprecision(5) << ub_syn << ",\"exact\":" << exact_q4_syn
           << ",\"pass\":" << (syn_q4_ok ? "true" : "false") << "},"
           << "\"syn_i8_16790289\":{\"ub\":" << std::setprecision(1) << ub_i8_syn << ",\"exact\":" << exact_i8_syn
           << ",\"pass\":" << (syn_i8_ok ? "true" : "false") << "}"
           << std::defaultfloat << "},\n";
        HIP_CHECK(hipFree(dH_adv));
    }

    // =========================================================================
    // 1. Verify FP16 baselines (incl. winning 8-row variant!) + All Certified Heroes vs Exact FP64!
    // =========================================================================
    int fp16_nl8_m = 0, fp16_nl4_m = 0;
    for (int i = 0; i < N; ++i) {
        int p = -1;
        fp16_nologit_8(i); HIP_CHECK(hipMemcpy(&p, dPred, 4, hipMemcpyDeviceToHost)); if (p != fp64_ora1[i]) fp16_nl8_m++;
        fp16_nologit_4(i); HIP_CHECK(hipMemcpy(&p, dPred, 4, hipMemcpyDeviceToHost)); if (p != fp64_ora1[i]) fp16_nl4_m++;
    }
    printf("\n=== VERIFY TOP-1 vs EXACT FP64 ORACLE (N=%d) ===\n", N);
    printf("  fp16_nologit_8_f32acc: mism=%d/%d | fp16_nologit_4_f32acc: mism=%d/%d\n", fp16_nl8_m, N, fp16_nl4_m, N);

    struct MethodEntry {
        const char* name;
        std::function<void(const __half*, float*, float*, bool)> scr;
        int nbs;
        const __half* wnup;
    };
    std::vector<MethodEntry> methods = {
        {"hero_int8_row_2s_ceil", [&](const __half* h, float* u, float* l, bool wb){ scr_i8(h, u, l, wb); }, nb8, dWnup_i8},
        {"hero_q4g128_naive_2s_ceil", [&](const __half* h, float* u, float* l, bool wb){ scr_g128n(h, u, l); }, nb4, dWnup_g128n},
        {"hero_q4g128_c32_i8out_ceil_1s", [&](const __half* h, float* u, float* l, bool wb){ scr_g128c32_i8_ceil_1s(h, u, l, wb); }, nb4, dWnup_g128c32_i8_ceil},
        {"hero_q4g128_c32_i8out_ceil_2s", [&](const __half* h, float* u, float* l, bool wb){ scr_g128c32_i8_ceil_2s(h, u, l, wb); }, nb4, dWnup_g128c32_i8_ceil},
        {"hero_q4g32_c32_f16_ceil_2s", [&](const __half* h, float* u, float* l, bool wb){ scr_g32c32_f16(h, u, l, wb); }, nb4, dWnup_g32c32},
    };

    jo << "  \"verify_top1\": {\n";
    jo << "    \"fp16_nologit_8_f32acc\":{\"mism\":" << fp16_nl8_m << "},\n";
    jo << "    \"fp16_nologit_4_f32acc\":{\"mism\":" << fp16_nl4_m << "}";
    std::vector<std::vector<int>> all_surv(methods.size(), std::vector<int>(N));
    for (size_t mi = 0; mi < methods.size(); ++mi) {
        int mism = 0, esc_tot = 0;
        HIP_CHECK(hipMemset(dEscCnt, 0, 4));
        for (int i = 0; i < N; ++i) {
            const __half* hb = dH + (size_t)i * d;
            methods[mi].scr(hb, dUb, nullptr, true);
            finish_top1(hb, methods[mi].nbs, methods[mi].wnup, true);
            int p = -1, sc = 0;
            HIP_CHECK(hipMemcpy(&p, dPred, 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(&sc, dSurvCnt, 4, hipMemcpyDeviceToHost));
            if (p != fp64_ora1[i]) mism++;
            all_surv[mi][i] = sc;
        }
        HIP_CHECK(hipMemcpy(&esc_tot, dEscCnt, 4, hipMemcpyDeviceToHost));
        jo << ",\n    \"" << methods[mi].name << "\":{\"mism\":" << mism << ",\"escalations\":" << esc_tot << ",\"surv\":";
        print_percentiles(jo, all_surv[mi]); jo << "}";
        double mean_s = std::accumulate(all_surv[mi].begin(), all_surv[mi].end(), 0.0) / N;
        printf("  %-32s mism=%d/%d esc=%d mean_s=%.2f max_s=%d\n",
               methods[mi].name, mism, N, esc_tot, mean_s, *std::max_element(all_surv[mi].begin(), all_surv[mi].end()));
    }
    jo << "\n  },\n"; fflush(stdout);

    // =========================================================================
    // 2. P0-4: Genuine Verified GLOBAL M=1, M=4, M=16 Stripped Fixed-M Comparator!
    // =========================================================================
    printf("\n=== P0-4: VERIFIED GLOBAL TOP-M (M=1, 4, 16) STRIPPED COMPARATOR ===\n");
    auto launch_global_topm = [&](int bi, int M_val) {
        const __half* hb = dH + (size_t)bi * d;
        scr_g128c32_i8_ceil_2s(hb, dUb, nullptr, false); // pure z_hat, NO error bound!
        if (M_val == 1) {
            anchor_top1_canon_kernel<1><<<1, 256>>>(dBlkVal, dBlkIdx, nb4, dW, hb, dWnup_g128c32_i8_ceil, dHp, dVstar, dZstar, dSurvCnt, dEsc);
            // Copy vstar directly to dPred (no rescore needed for M=1!)
            HIP_CHECK(hipMemcpyAsync(dPred, dVstar, 4, hipMemcpyDeviceToDevice, 0));
        } else if (M_val == 4) {
            global_topm_stage1_kernel<4, G2_TOPM><<<G2_TOPM, 256>>>(dUb, V, dTopmBV, dTopmBI);
            global_topm_stage2_kernel<4><<<1, 256>>>(dTopmBV, dTopmBI, G2_TOPM * 4, dTopmIds, dTopmVals);
            rescore_topm_canon_kernel<4><<<1, 128>>>(dW, hb, dTopmIds, dPred);
        } else {
            global_topm_stage1_kernel<16, G2_TOPM><<<G2_TOPM, 256>>>(dUb, V, dTopmBV, dTopmBI);
            global_topm_stage2_kernel<16><<<1, 256>>>(dTopmBV, dTopmBI, G2_TOPM * 16, dTopmIds, dTopmVals);
            rescore_topm_canon_kernel<16><<<1, 256>>>(dW, hb, dTopmIds, dPred);
        }
    };

    jo << "  \"global_topm_verify\": {";
    std::vector<int> M_list = {1, 4, 16};
    std::vector<float> zhat_h(V);
    for (size_t mi = 0; mi < M_list.size(); ++mi) {
        int M_val = M_list[mi];
        int id_mism = 0, pred_mism = 0;
        std::vector<int> gpu_ids(M_val);
        for (int i = 0; i < N; ++i) {
            launch_global_topm(i, M_val);
            int p = -1; HIP_CHECK(hipMemcpy(&p, dPred, 4, hipMemcpyDeviceToHost));
            if (p != fp64_ora1[i]) pred_mism++;
            if (M_val > 1) {
                HIP_CHECK(hipMemcpy(gpu_ids.data(), dTopmIds, M_val * 4, hipMemcpyDeviceToHost));
                // CPU reference exact global top-M of dUb (z_hat)!
                HIP_CHECK(hipMemcpy(zhat_h.data(), dUb, (size_t)V * 4, hipMemcpyDeviceToHost));
                std::vector<int> ord(V); std::iota(ord.begin(), ord.end(), 0);
                std::partial_sort(ord.begin(), ord.begin() + M_val, ord.end(), [&](int a, int b){
                    return zhat_h[a] > zhat_h[b] || (zhat_h[a] == zhat_h[b] && a < b);
                });
                ord.resize(M_val);
                if (gpu_ids != ord) id_mism++;
            } else {
                // For M=1 verify vstar matches CPU global argmax of z_hat
                HIP_CHECK(hipMemcpy(zhat_h.data(), dUb, (size_t)V * 4, hipMemcpyDeviceToHost));
                float bv = -INFINITY; int bi = 0x7fffffff;
                for (int v = 0; v < V; ++v) if (zhat_h[v] > bv || (zhat_h[v] == bv && v < bi)) { bv = zhat_h[v]; bi = v; }
                if (p != bi) id_mism++;
            }
        }
        printf("  global_topM M=%2d: comparator_id_mism=%d/%d | pred_vs_fp64_mism=%d/%d\n",
               M_val, id_mism, N, pred_mism, N);
        if (mi) jo << ",";
        jo << "\"M" << M_val << "\":{\"comparator_id_mism\":" << id_mism << ",\"pred_vs_fp64_mism\":" << pred_mism << "}";
    }
    jo << "},\n"; fflush(stdout);

    // =========================================================================
    // 3. Interleaved Warm Median-of-5 B=1 Scoreboard (cold_l3 128 MB + 256 MB flush check!)
    // =========================================================================
    auto bench_arms = [&](const char* key, int B_val, bool cold_l3, uint4* fbuf, size_t fu4,
                          const std::vector<std::pair<const char*, std::function<void(int)>>>& arms) {
        int nb_batches = N / B_val;
        std::vector<std::vector<double>> ts(arms.size());
        for (int w = 0; w < 2; ++w)
            for (auto& a : arms) time_mode(a.second, nb_batches, B_val, cold_l3, fbuf, fu4, d_sink, evs.data(), eve.data());
        for (int r = 0; r < 5; ++r)
            for (size_t k = 0; k < arms.size(); ++k)
                ts[k].push_back(time_mode(arms[k].second, nb_batches, B_val, cold_l3, fbuf, fu4, d_sink, evs.data(), eve.data()));
        double base = calc_stats(ts[0]).med_v;
        jo << "  \"" << key << "\": {";
        printf("\n=== %s (B=%d, %s) ===\n", key, B_val, cold_l3 ? (fu4 == flush256_u4 ? "cold_l3_256MB" : "cold_l3_128MB") : "hot_l3");
        for (size_t k = 0; k < arms.size(); ++k) {
            BenchStats st = calc_stats(ts[k]);
            printf("  %-32s: [%.5f, %.5f, %.5f] ms/t  %.3fx vs %s\n", arms[k].first, st.min_v, st.med_v, st.max_v, base / st.med_v, arms[0].first);
            if (k) jo << ",";
            jo << "\"" << arms[k].first << "\":" << stats_json(st, 5);
        }
        jo << "},\n"; fflush(stdout);
    };

    std::vector<std::pair<const char*, std::function<void(int)>>> b1_arms = {
        {"fp16_nologit_8_f32acc", fp16_nologit_8},
        {"hero_q4g128_naive_2s_ceil", [&](int bi){ const __half* h=dH+(size_t)bi*d; scr_g128n(h,dUb,nullptr); finish_top1(h,nb4,dWnup_g128n); }},
        {"hero_int8_row_2s_ceil", [&](int bi){ const __half* h=dH+(size_t)bi*d; scr_i8(h,dUb,nullptr,true); finish_top1(h,nb8,dWnup_i8); }},
        {"hero_q4g32_c32_f16_ceil_2s", [&](int bi){ const __half* h=dH+(size_t)bi*d; scr_g32c32_f16(h,dUb,nullptr,true); finish_top1(h,nb4,dWnup_g32c32); }},
        {"hero_q4g128_c32_i8out_ceil_1s", [&](int bi){ const __half* h=dH+(size_t)bi*d; scr_g128c32_i8_ceil_1s(h,dUb,nullptr,true); finish_top1(h,nb4,dWnup_g128c32_i8_ceil); }},
        {"hero_q4g128_c32_i8out_ceil_2s", [&](int bi){ const __half* h=dH+(size_t)bi*d; scr_g128c32_i8_ceil_2s(h,dUb,nullptr,true); finish_top1(h,nb4,dWnup_g128c32_i8_ceil); }},
        {"stripped_global_M1", [&](int bi){ launch_global_topm(bi, 1); }},
        {"stripped_global_M4", [&](int bi){ launch_global_topm(bi, 4); }},
        {"stripped_global_M16", [&](int bi){ launch_global_topm(bi, 16); }},
    };
    bench_arms("top1_B1_cold_l3_128MB", 1, true, d_flush128, flush128_u4, b1_arms);

    if (is_full) {
        // P1-1: 128 MB vs 256 MB L3 flush stability check!
        std::vector<std::pair<const char*, std::function<void(int)>>> flush_arms = {
            {"fp16_nologit_8_f32acc", fp16_nologit_8},
            {"hero_int8_row_2s_ceil", [&](int bi){ const __half* h=dH+(size_t)bi*d; scr_i8(h,dUb,nullptr,true); finish_top1(h,nb8,dWnup_i8); }},
            {"hero_q4g128_c32_i8out_ceil_2s", [&](int bi){ const __half* h=dH+(size_t)bi*d; scr_g128c32_i8_ceil_2s(h,dUb,nullptr,true); finish_top1(h,nb4,dWnup_g128c32_i8_ceil); }},
        };
        bench_arms("flush_check_cold_l3_256MB", 1, true, d_flush256, flush256_u4, flush_arms);

        // =====================================================================
        // 4. Exact Top-K (K=10, 40) with unified ceil + derived bound + FP64 escalation!
        // =====================================================================
        printf("\n=== TOP-K (K=10, 40) EXACT FP64 VERIFICATION & SPEED ===\n");
        jo << "  \"topk_confirmatory\": [\n";
        int tk_printed = 0;
        for (int K_val : {10, 40}) {
            auto fp16_topk_fn = [&](int bi) {
                const __half* hb = dH + (size_t)bi * d;
                fp16_gemv_f32acc_kernel<1, 4, true, true><<<nb8, 128>>>(dW, hb, dLogits, dBlkVal, dBlkIdx, V);
                if (K_val == 10) fp16_tau_from_blk_kernel<10><<<1, 256>>>(dBlkVal, nb8, dZstar);
                else fp16_tau_from_blk_kernel<40><<<1, 256>>>(dBlkVal, nb8, dZstar);
                HIP_CHECK(hipMemsetAsync(dSurvCnt, 0, 4, 0));
                filter_logits_ge_tau_kernel<<<(V + 255) / 256, 256>>>(dLogits, V, dZstar, dSurvIdx, dSurvZ, dSurvCnt);
                if (K_val == 10) {
                    select_topk_f32_baseline_kernel<10><<<1, 256>>>(dSurvIdx, dSurvZ, dSurvCnt, dZstar, dTopkIds, dTopkVals);
                } else {
                    select_topk_f32_baseline_kernel<40><<<1, 256>>>(dSurvIdx, dSurvZ, dSurvCnt, dZstar, dTopkIds, dTopkVals);
                }
            };
            // Precompute exact FP64 top-K oracle on host once per K (for 100% rigorous comparison!)
            std::vector<std::vector<int>> fp64_topk_ora(N, std::vector<int>(K_val));
            std::vector<double> z64_h(V);
            for (int i = 0; i < N; ++i) {
                exact_fp64_row_logits_d64_kernel<<<nb8, 128>>>(dW, dH + (size_t)i * d, dZ64, V);
                HIP_CHECK(hipMemcpy(z64_h.data(), dZ64, (size_t)V * 8, hipMemcpyDeviceToHost));
                std::vector<int> ord(V); std::iota(ord.begin(), ord.end(), 0);
                std::partial_sort(ord.begin(), ord.begin() + K_val, ord.end(), [&](int a, int b){
                    return z64_h[a] > z64_h[b] || (z64_h[a] == z64_h[b] && a < b);
                });
                std::copy(ord.begin(), ord.begin() + K_val, fp64_topk_ora[i].begin());
            }
            // Ensure dHp has a valid dummy value before timing fp16_topk_fn
            prep_h_coord_kernel<32, 1, true><<<1, 256>>>(dH, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
            for (int mi : {0, 3, 4}) { // int8_row_2s_ceil, q4g128_c32_i8out_ceil_2s, q4g32_c32_f16_ceil_2s
                auto lk = [&](int bi, bool count_esc = false) {
                    const __half* hb = dH + (size_t)bi * d;
                    methods[mi].scr(hb, dUb, nullptr, true);
                    if (K_val == 10) anchor_topk_canon_kernel<10><<<1, 256>>>(dBlkVal, dBlkIdx, methods[mi].nbs, dW, hb, methods[mi].wnup, dHp, dZstar, dSurvCnt, dEsc);
                    else anchor_topk_canon_kernel<40><<<1, 256>>>(dBlkVal, dBlkIdx, methods[mi].nbs, dW, hb, methods[mi].wnup, dHp, dZstar, dSurvCnt, dEsc);
                    filter_compact_kernel<1><<<dim3((V + 255) / 256, 1), 256>>>(dUb, V, dZstar, dSurvIdx, dSurvCnt);
                    rescore_write_logits_canon_kernel<<<RBLK, 128>>>(dW, hb, dSurvIdx, dSurvCnt, dSurvZ);
                    if (K_val == 10) {
                        select_topk_cert_kernel<10><<<1, 256>>>(dSurvIdx, dSurvZ, dSurvCnt, methods[mi].wnup, dHp, dZstar, dTopkIds, dTopkVals, dEsc, count_esc ? dEscCnt : nullptr, dOverflow, dAmbigIdx, dAmbigCnt);
                        topk_fp64_fallback_kernel<10><<<1, 256>>>(dW, hb, dSurvIdx, dSurvCnt, dAmbigIdx, dAmbigCnt, dEsc, dTopkIds, dTopkVals, dSurvZ64);
                    } else {
                        select_topk_cert_kernel<40><<<1, 256>>>(dSurvIdx, dSurvZ, dSurvCnt, methods[mi].wnup, dHp, dZstar, dTopkIds, dTopkVals, dEsc, count_esc ? dEscCnt : nullptr, dOverflow, dAmbigIdx, dAmbigCnt);
                        topk_fp64_fallback_kernel<40><<<1, 256>>>(dW, hb, dSurvIdx, dSurvCnt, dAmbigIdx, dAmbigCnt, dEsc, dTopkIds, dTopkVals, dSurvZ64);
                    }
                };
                int set_m = 0, ord_m = 0, ovf = 0, esc = 0;
                HIP_CHECK(hipMemset(dOverflow, 0, 4)); HIP_CHECK(hipMemset(dEscCnt, 0, 4));
                std::vector<int> ids(K_val), scs(N);
                for (int i = 0; i < N; ++i) {
                    lk(i, true);
                    int sc = 0; HIP_CHECK(hipMemcpy(&sc, dSurvCnt, 4, hipMemcpyDeviceToHost)); scs[i] = sc;
                    HIP_CHECK(hipMemcpy(ids.data(), dTopkIds, K_val * 4, hipMemcpyDeviceToHost));
                    if (ids != fp64_topk_ora[i]) ord_m++;
                    std::vector<int> a = ids, b = fp64_topk_ora[i]; std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
                    if (a != b) set_m++;
                }
                HIP_CHECK(hipMemcpy(&ovf, dOverflow, 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(&esc, dEscCnt, 4, hipMemcpyDeviceToHost));
                // Benchmark paired against fp16_nologit_8 AND fp16_fast_topk
                std::vector<double> tf_tk, th;
                for (int w = 0; w < 2; ++w) {
                    time_mode(fp16_topk_fn, N, 1, true, d_flush128, flush128_u4, d_sink, evs.data(), eve.data());
                    time_mode([&](int bi){ lk(bi, false); }, N, 1, true, d_flush128, flush128_u4, d_sink, evs.data(), eve.data());
                }
                for (int r = 0; r < 5; ++r) {
                    tf_tk.push_back(time_mode(fp16_topk_fn, N, 1, true, d_flush128, flush128_u4, d_sink, evs.data(), eve.data()));
                    th.push_back(time_mode([&](int bi){ lk(bi, false); }, N, 1, true, d_flush128, flush128_u4, d_sink, evs.data(), eve.data()));
                }
                BenchStats sf = calc_stats(tf_tk), sh = calc_stats(th);
                printf("  %-30s K=%2d set=%d ord=%d ovf=%d esc=%d | [%.4f,%.4f,%.4f] ms | %.3fx vs fp16_fast_topk(%.4f)\n",
                       methods[mi].name, K_val, set_m, ord_m, ovf, esc, sh.min_v, sh.med_v, sh.max_v, sf.med_v / sh.med_v, sf.med_v);
                if (tk_printed++) jo << ",\n";
                jo << "    {\"name\":\"" << methods[mi].name << "\",\"K\":" << K_val
                   << ",\"set_mism_fp64\":" << set_m << ",\"ord_mism_fp64\":" << ord_m
                   << ",\"overflow\":" << ovf << ",\"escalations\":" << esc << ",\"surv\":";
                print_percentiles(jo, scs);
                jo << ",\"fp16_fast_topk\":" << stats_json(sf, 5) << ",\"hero\":" << stats_json(sh, 5)
                   << ",\"speedup_vs_fp16_fast_topk\":" << std::fixed << std::setprecision(4) << (sf.med_v / sh.med_v) << "}";
            }
        }
        jo << "\n  ],\n"; fflush(stdout);

        // =====================================================================
        // 5. Batch Crossover (B=2, 4, 8, 16, 32) — unified ceil + FASTEST Step-2 LDS FP16 B=4,8!
        // =====================================================================
        auto run_fp16_lds = [&](int bi, int B_val) {
            const __half* hb = dH + (size_t)bi * B_val * d;
            if (B_val == 2) { fp16_gemv_f32acc_kernel<2, 4, false, true><<<nb8, 128>>>(dW, hb, nullptr, dBlkVal, dBlkIdx, V); final_argmax_kernel<2><<<2, 256>>>(dBlkVal, dBlkIdx, nb8, dPred); }
            else if (B_val == 4) { fp16_gemv_f32acc_kernel<4, 4, false, true><<<nb8, 128>>>(dW, hb, nullptr, dBlkVal, dBlkIdx, V); final_argmax_kernel<4><<<4, 256>>>(dBlkVal, dBlkIdx, nb8, dPred); }
            else if (B_val == 8) { fp16_gemv_f32acc_kernel<8, 4, false, true><<<nb8, 128>>>(dW, hb, nullptr, dBlkVal, dBlkIdx, V); final_argmax_kernel<8><<<8, 256>>>(dBlkVal, dBlkIdx, nb8, dPred); }
            else if (B_val == 16) { fp16_gemv_bchunk_nologit_kernel<16, 4><<<nb8, 128>>>(dW, hb, dBlkVal, dBlkIdx, V); final_argmax_kernel<16><<<16, 256>>>(dBlkVal, dBlkIdx, nb8, dPred); }
            else { fp16_gemv_bchunk_nologit_kernel<32, 4><<<nb8, 128>>>(dW, hb, dBlkVal, dBlkIdx, V); final_argmax_kernel<32><<<32, 256>>>(dBlkVal, dBlkIdx, nb8, dPred); }
        };
        auto run_fp16_bchunk = [&](int bi, int B_val) {
            const __half* hb = dH + (size_t)bi * B_val * d;
            if (B_val == 8) { fp16_gemv_bchunk_nologit_kernel<8, 4><<<nb8, 128>>>(dW, hb, dBlkVal, dBlkIdx, V); final_argmax_kernel<8><<<8, 256>>>(dBlkVal, dBlkIdx, nb8, dPred); }
            else { run_fp16_lds(bi, B_val); }
        };
        auto finish_top1_b = [&](const __half* hb, int B_val, int nbs, const __half* dWnup) {
            dim3 fg((V + 255) / 256, B_val), rg(RBLK, B_val);
            if (B_val == 2) {
                anchor_top1_canon_kernel<2><<<2, 256>>>(dBlkVal, dBlkIdx, nbs, dW, hb, dWnup, dHp, dVstar, dZstar, dSurvCnt, dEsc);
                filter_compact_kernel<2><<<fg, 256>>>(dUb, V, dZstar, dSurvIdx, dSurvCnt);
                rescore_top1_canon_kernel<2><<<rg, 128>>>(dW, hb, dWnup, dHp, dSurvIdx, dSurvCnt, dRBV, dRBI, dRBLB, dRBLBI, dRBU1, dRBI1, dRBU2, dRBI2);
                finalize_top1_cert_kernel<2><<<2, 32>>>(dRBV, dRBI, dRBLB, dRBLBI, dRBU1, dRBI1, dRBU2, dRBI2, dZstar, dSurvCnt, RBLK, dPred, dEsc, nullptr);
                rescore_top1_fp64_fallback_kernel<2><<<2, 256>>>(dW, hb, dSurvIdx, dSurvCnt, dVstar, dEsc, dPred);
            } else if (B_val == 4) {
                anchor_top1_canon_kernel<4><<<4, 256>>>(dBlkVal, dBlkIdx, nbs, dW, hb, dWnup, dHp, dVstar, dZstar, dSurvCnt, dEsc);
                filter_compact_kernel<4><<<fg, 256>>>(dUb, V, dZstar, dSurvIdx, dSurvCnt);
                rescore_top1_canon_kernel<4><<<rg, 128>>>(dW, hb, dWnup, dHp, dSurvIdx, dSurvCnt, dRBV, dRBI, dRBLB, dRBLBI, dRBU1, dRBI1, dRBU2, dRBI2);
                finalize_top1_cert_kernel<4><<<4, 32>>>(dRBV, dRBI, dRBLB, dRBLBI, dRBU1, dRBI1, dRBU2, dRBI2, dZstar, dSurvCnt, RBLK, dPred, dEsc, nullptr);
                rescore_top1_fp64_fallback_kernel<4><<<4, 256>>>(dW, hb, dSurvIdx, dSurvCnt, dVstar, dEsc, dPred);
            } else if (B_val == 8) {
                anchor_top1_canon_kernel<8><<<8, 256>>>(dBlkVal, dBlkIdx, nbs, dW, hb, dWnup, dHp, dVstar, dZstar, dSurvCnt, dEsc);
                filter_compact_kernel<8><<<fg, 256>>>(dUb, V, dZstar, dSurvIdx, dSurvCnt);
                rescore_top1_canon_kernel<8><<<rg, 128>>>(dW, hb, dWnup, dHp, dSurvIdx, dSurvCnt, dRBV, dRBI, dRBLB, dRBLBI, dRBU1, dRBI1, dRBU2, dRBI2);
                finalize_top1_cert_kernel<8><<<8, 32>>>(dRBV, dRBI, dRBLB, dRBLBI, dRBU1, dRBI1, dRBU2, dRBI2, dZstar, dSurvCnt, RBLK, dPred, dEsc, nullptr);
                rescore_top1_fp64_fallback_kernel<8><<<8, 256>>>(dW, hb, dSurvIdx, dSurvCnt, dVstar, dEsc, dPred);
            } else if (B_val == 16) {
                anchor_top1_canon_kernel<16><<<16, 256>>>(dBlkVal, dBlkIdx, nbs, dW, hb, dWnup, dHp, dVstar, dZstar, dSurvCnt, dEsc);
                filter_compact_kernel<16><<<fg, 256>>>(dUb, V, dZstar, dSurvIdx, dSurvCnt);
                rescore_top1_canon_kernel<16><<<rg, 128>>>(dW, hb, dWnup, dHp, dSurvIdx, dSurvCnt, dRBV, dRBI, dRBLB, dRBLBI, dRBU1, dRBI1, dRBU2, dRBI2);
                finalize_top1_cert_kernel<16><<<16, 32>>>(dRBV, dRBI, dRBLB, dRBLBI, dRBU1, dRBI1, dRBU2, dRBI2, dZstar, dSurvCnt, RBLK, dPred, dEsc, nullptr);
                rescore_top1_fp64_fallback_kernel<16><<<16, 256>>>(dW, hb, dSurvIdx, dSurvCnt, dVstar, dEsc, dPred);
            } else {
                anchor_top1_canon_kernel<32><<<32, 256>>>(dBlkVal, dBlkIdx, nbs, dW, hb, dWnup, dHp, dVstar, dZstar, dSurvCnt, dEsc);
                filter_compact_kernel<32><<<fg, 256>>>(dUb, V, dZstar, dSurvIdx, dSurvCnt);
                rescore_top1_canon_kernel<32><<<rg, 128>>>(dW, hb, dWnup, dHp, dSurvIdx, dSurvCnt, dRBV, dRBI, dRBLB, dRBLBI, dRBU1, dRBI1, dRBU2, dRBI2);
                finalize_top1_cert_kernel<32><<<32, 32>>>(dRBV, dRBI, dRBLB, dRBLBI, dRBU1, dRBI1, dRBU2, dRBI2, dZstar, dSurvCnt, RBLK, dPred, dEsc, nullptr);
                rescore_top1_fp64_fallback_kernel<32><<<32, 256>>>(dW, hb, dSurvIdx, dSurvCnt, dVstar, dEsc, dPred);
            }
        };
        auto run_i8_bchunk = [&](int bi, int B_val) {
            const __half* hb = dH + (size_t)bi * B_val * d;
            if (B_val == 2) {
                prep_h_coord_kernel<0, 2, true><<<2, 256>>>(hb, nullptr, nullptr, dHq1, dHq2, nullptr, dHp, nullptr, nullptr);
                int8_2s_screen_kernel<0, 2, 4, true><<<nb8, 128>>>(dQ_i8, nullptr, dS_i8, dE_i8, dWn_i8, dWnup_i8, dHq1, dHq2, nullptr, dHp, dUb, nullptr, dBlkVal, dBlkIdx, V);
            } else if (B_val == 4) {
                prep_h_coord_kernel<0, 4, true><<<4, 256>>>(hb, nullptr, nullptr, dHq1, dHq2, nullptr, dHp, nullptr, nullptr);
                int8_2s_screen_bchunk_kernel<0, 4, 4><<<nb8, 128>>>(dQ_i8, dS_i8, dE_i8, dWn_i8, dHq1, dHq2, dHp, dUb, dBlkVal, dBlkIdx, V);
            } else if (B_val == 8) {
                prep_h_coord_kernel<0, 8, true><<<8, 256>>>(hb, nullptr, nullptr, dHq1, dHq2, nullptr, dHp, nullptr, nullptr);
                int8_2s_screen_bchunk_kernel<0, 8, 4><<<nb8, 128>>>(dQ_i8, dS_i8, dE_i8, dWn_i8, dHq1, dHq2, dHp, dUb, dBlkVal, dBlkIdx, V);
            } else if (B_val == 16) {
                prep_h_coord_kernel<0, 16, true><<<16, 256>>>(hb, nullptr, nullptr, dHq1, dHq2, nullptr, dHp, nullptr, nullptr);
                int8_2s_screen_bchunk_kernel<0, 16, 4><<<nb8, 128>>>(dQ_i8, dS_i8, dE_i8, dWn_i8, dHq1, dHq2, dHp, dUb, dBlkVal, dBlkIdx, V);
            } else {
                prep_h_coord_kernel<0, 32, true><<<32, 256>>>(hb, nullptr, nullptr, dHq1, dHq2, nullptr, dHp, nullptr, nullptr);
                int8_2s_screen_bchunk_kernel<0, 32, 4><<<nb8, 128>>>(dQ_i8, dS_i8, dE_i8, dWn_i8, dHq1, dHq2, dHp, dUb, dBlkVal, dBlkIdx, V);
            }
            finish_top1_b(hb, B_val, nb8, dWnup_i8);
        };
        auto run_q4_bchunk = [&](int bi, int B_val) {
            const __half* hb = dH + (size_t)bi * B_val * d;
            if (B_val == 2) {
                prep_h_coord_kernel<32, 2, true><<<2, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
                q4_screen_kernel<128, 32, true, 2, 8, true, true><<<nb4, 128>>>(dQ_g128c32_i8_ceil, dSw_g128c32_i8_ceil, nullptr, dWout_i8_ceil, dSout_i8_ceil, dE_g128c32_i8_ceil, dWn_g128c32_i8_ceil, dWnup_g128c32_i8_ceil, dHq1, dHq2, dHout, dHp, dSum1, dSum2, dUb, nullptr, dBlkVal, dBlkIdx, V);
            } else if (B_val == 4) {
                prep_h_coord_kernel<32, 4, true><<<4, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
                q4_2s_screen_bchunk_ceil_kernel<128, 32, 4, 8><<<nb4, 128>>>(dQ_g128c32_i8_ceil, dSw_g128c32_i8_ceil, dWout_i8_ceil, dSout_i8_ceil, dE_g128c32_i8_ceil, dWn_g128c32_i8_ceil, dWnup_g128c32_i8_ceil, dHq1, dHq2, dHout, dHp, dSum1, dSum2, dUb, dBlkVal, dBlkIdx, V);
            } else if (B_val == 8) {
                prep_h_coord_kernel<32, 8, true><<<8, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
                q4_2s_screen_bchunk_ceil_kernel<128, 32, 8, 8><<<nb4, 128>>>(dQ_g128c32_i8_ceil, dSw_g128c32_i8_ceil, dWout_i8_ceil, dSout_i8_ceil, dE_g128c32_i8_ceil, dWn_g128c32_i8_ceil, dWnup_g128c32_i8_ceil, dHq1, dHq2, dHout, dHp, dSum1, dSum2, dUb, dBlkVal, dBlkIdx, V);
            } else if (B_val == 16) {
                prep_h_coord_kernel<32, 16, true><<<16, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
                q4_2s_screen_bchunk_ceil_kernel<128, 32, 16, 8><<<nb4, 128>>>(dQ_g128c32_i8_ceil, dSw_g128c32_i8_ceil, dWout_i8_ceil, dSout_i8_ceil, dE_g128c32_i8_ceil, dWn_g128c32_i8_ceil, dWnup_g128c32_i8_ceil, dHq1, dHq2, dHout, dHp, dSum1, dSum2, dUb, dBlkVal, dBlkIdx, V);
            } else {
                prep_h_coord_kernel<32, 32, true><<<32, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
                q4_2s_screen_bchunk_ceil_kernel<128, 32, 32, 8><<<nb4, 128>>>(dQ_g128c32_i8_ceil, dSw_g128c32_i8_ceil, dWout_i8_ceil, dSout_i8_ceil, dE_g128c32_i8_ceil, dWn_g128c32_i8_ceil, dWnup_g128c32_i8_ceil, dHq1, dHq2, dHout, dHp, dSum1, dSum2, dUb, dBlkVal, dBlkIdx, V);
            }
            finish_top1_b(hb, B_val, nb4, dWnup_g128c32_i8_ceil);
        };

        // Verify ALL batch sizes INCLUDING B=2 (fixes Astra omission)!
        jo << "  \"batch_verify\": {";
        for (int B_val : {2, 4, 8, 16, 32}) {
            int m_f = 0, m_i8 = 0, m_q4 = 0;
            std::vector<int> p(B_val);
            for (int bi = 0; bi < N / B_val; ++bi) {
                run_fp16_lds(bi, B_val); HIP_CHECK(hipMemcpy(p.data(), dPred, B_val * 4, hipMemcpyDeviceToHost));
                for (int s = 0; s < B_val; ++s) if (p[s] != fp64_ora1[bi * B_val + s]) m_f++;
                run_i8_bchunk(bi, B_val); HIP_CHECK(hipMemcpy(p.data(), dPred, B_val * 4, hipMemcpyDeviceToHost));
                for (int s = 0; s < B_val; ++s) if (p[s] != fp64_ora1[bi * B_val + s]) m_i8++;
                run_q4_bchunk(bi, B_val); HIP_CHECK(hipMemcpy(p.data(), dPred, B_val * 4, hipMemcpyDeviceToHost));
                for (int s = 0; s < B_val; ++s) if (p[s] != fp64_ora1[bi * B_val + s]) m_q4++;
            }
            printf("  [batch_verify B=%2d] fp16_m=%d i8_m=%d q4_ceil_m=%d\n", B_val, m_f, m_i8, m_q4);
            if (B_val != 2) jo << ",";
            jo << "\"B" << B_val << "\":{\"fp16_mism\":" << m_f << ",\"i8_bchunk_mism\":" << m_i8 << ",\"q4_ceil_bchunk_mism\":" << m_q4 << "}";
        }
        jo << "},\n"; fflush(stdout);

        for (int B_val : {2, 4, 8, 16, 32}) {
            std::string key = "batch_B" + std::to_string(B_val) + "_cold_l3";
            std::vector<std::pair<const char*, std::function<void(int)>>> arms = {
                {"fp16_nologit_lds", [&](int bi){ run_fp16_lds(bi, B_val); }},
                {"hero_int8_row_2s_ceil_bchunk", [&](int bi){ run_i8_bchunk(bi, B_val); }},
                {"hero_q4g128_i8out_ceil_bchunk", [&](int bi){ run_q4_bchunk(bi, B_val); }},
            };
            if (B_val == 8) {
                arms.push_back({"fp16_nologit_bchunk", [&](int bi){ run_fp16_bchunk(bi, B_val); }});
            }
            bench_arms(key.c_str(), B_val, true, d_flush128, flush128_u4, arms);
        }
    }

    // =========================================================================
    // 6. Exhaustive FULL FP64-Endpoint Bound Violation Check (+ Nonfinite Check!)
    // =========================================================================
    printf("\n=== EXHAUSTIVE FULL-FP64 BOUND SAFETY CHECK (ZERO MAGIC EPS_ROUND!) ===\n");
    {
        auto run_bound_check = [&](const char* label, int mi, const __half* dH_src, int n_src) -> std::string {
            double max_under_ub = -1e30, max_over_lb = -1e30, max_abs_err = 0.0;
            int total_viol = 0, total_nf = 0;
            std::vector<double> h_bu(bc_nblk), h_bl(bc_nblk), h_ba(bc_nblk);
            for (int i = 0; i < n_src; ++i) {
                const __half* hb = dH_src + (size_t)i * d;
                exact_fp64_row_logits_d64_kernel<<<nb8, 128>>>(dW, hb, dZ64, V);
                methods[mi].scr(hb, dUb, dLb, true);
                HIP_CHECK(hipMemsetAsync(dBC_v, 0, 4, 0));
                HIP_CHECK(hipMemsetAsync(dBC_nf, 0, 4, 0));
                bound_check_f64_reduce_kernel<<<bc_nblk, 256>>>(dZ64, dUb, dLb, V, dBC_u, dBC_l, dBC_v, dBC_nf, dBC_a);
                HIP_CHECK(hipMemcpy(h_bu.data(), dBC_u, bc_nblk * 8, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_bl.data(), dBC_l, bc_nblk * 8, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_ba.data(), dBC_a, bc_nblk * 8, hipMemcpyDeviceToHost));
                int v_i = 0, nf_i = 0;
                HIP_CHECK(hipMemcpy(&v_i, dBC_v, 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(&nf_i, dBC_nf, 4, hipMemcpyDeviceToHost));
                total_viol += v_i; total_nf += nf_i;
                for (int b = 0; b < bc_nblk; ++b) {
                    if (h_bu[b] > max_under_ub) max_under_ub = h_bu[b];
                    if (h_bl[b] > max_over_lb) max_over_lb = h_bl[b];
                    if (h_ba[b] > max_abs_err) max_abs_err = h_ba[b];
                }
            }
            printf("  %-36s viol=%d nf=%d/%lld | max(z64-ub)=%+.6f max(lb-z64)=%+.6f | max_err=%.4f\n",
                   label, total_viol, total_nf, (long long)n_src * V, max_under_ub, max_over_lb, max_abs_err);
            std::ostringstream os;
            os << std::fixed << std::setprecision(7)
               << "\"" << label << "\":{\"n_logits\":" << (long long)n_src * V
               << ",\"violations\":" << total_viol << ",\"nonfinite\":" << total_nf
               << ",\"max_z64_minus_ub\":" << max_under_ub
               << ",\"max_lb_minus_z64\":" << max_over_lb
               << ",\"max_abs_logit_err\":" << max_abs_err << "}";
            return os.str();
        };
        jo << "  \"bound_safety_f64\": {";
        jo << run_bound_check("int8_row_2s_ceil_eval", 0, dH, N) << ",";
        jo << run_bound_check("q4g128_naive_2s_ceil_eval", 1, dH, N) << ",";
        jo << run_bound_check("q4g128_c32_i8out_ceil_1s_eval", 2, dH, N) << ",";
        jo << run_bound_check("q4g128_c32_i8out_ceil_2s_eval", 3, dH, N) << ",";
        jo << run_bound_check("q4g32_c32_f16_ceil_2s_eval", 4, dH, N) << ",";
        jo << run_bound_check("q4g128_c32_i8out_ceil_2s_ISO", 3, dH_iso, N_ISO);
        jo << "}\n";
    }

    jo << "}\n";
    jo.close();
    printf("\n[Step 5] Wrote %s\n", out_json_path);
    return 0;
}
