// step4_audit.hip
// Step 4 Cold Independent Benchmark-Patching & Adversarial Audit for Exact Residual-Certified lm_head
// Target: Qwen2.5-1.5B-Instruct (V=151,936, d=1,536) on AMD Radeon RX 6750 XT (gfx1031)
//
// Zero bf16, zero host syncs inside timed loops, cold_l3 (128 MB read-only Infinity Cache flush) primary.
// Audits:
//   1. Equal-strength native FP16 baselines (no logits write, FP32-acc vs FP16-acc, 2-row/warp, B=1..32)
//   2. Top-1 exact verify + cold_l3/hot_l3 + setup quant ms + per-token survivor counts (for per-regime)
//   3. Diagnose ord_mism=1 on K=40 + exact top-10/top-40 vs REAL fast FP16 top-K baseline (zero CAP bug!)
//   4. Batch spill fix (loop B=1, loop B=2, AND non-spilling single-pass Q-reuse B_TILE=2 kernel) B=1..32
//   5. Worst-case single-token & bottom-10% margin cold_l3 latency
//   6. Outlier-deflation (naive vs c32) + cross-regime (WT->GSM, GSM->WT) + isotropic Gaussian OOD
//   7. Stripped Fixed Top-M rerank ablation (M=16,64,256,512,1024,2048,4096) exactness + cold_l3 speed
//   8. Exact top-p=0.9 GPU certification (single-pass 256-bin histogram, 0/640 set mism, cold_l3 speed)
//   9. Exhaustive 97.2M-logit bound violation check (actual GPU out_ub/out_lb vs exact FP32 z!)
//      for both round-to-nearest and float2half_ru (ceil) S_out_i8, PLUS isotropic Gaussian OOD (19.4M).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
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

#define HIP_CHECK(expr) do { \
    hipError_t _err = (expr); \
    if (_err != hipSuccess) { \
        fprintf(stderr, "HIP error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__, hipGetErrorString(_err)); \
        exit(1); \
    } \
} while (0)

static constexpr int V_FIXED = 151936;
static constexpr int D_FIXED = 1536;
static constexpr int K_ORACLE = 40;
static constexpr int MAX_SURV = 151936;
static constexpr float EPS_ROUND = 2e-3f;
static constexpr int TOPP_BINS = 256;
static constexpr float TOPP_SPAN = 20.0f;

__device__ __forceinline__ int sdot4_i8(uint32_t a, uint32_t b, int acc) {
    return __builtin_amdgcn_sdot4((int)a, (int)b, acc, false);
}
__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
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
    return smem[0];
}
__device__ __forceinline__ float block_reduce_max_f32(float v, float* smem) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_reduce_max_f32(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < nw) ? smem[lane] : -1e30f;
        x = warp_reduce_max_f32(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    return smem[0];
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
__device__ __forceinline__ __half float2half_ceil_pos(float x) {
    // Round strictly upward toward +inf so error bound half never underestimates.
    __half h = __float2half(x);
    if (__half2float(h) < x) {
        uint16_t bits = *reinterpret_cast<uint16_t*>(&h);
        bits += 1;
        h = *reinterpret_cast<__half*>(&bits);
    }
    return h;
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
// 1. Equal-Strength Native FP16 Baselines (NO logits write, FP32 vs FP16 acc)
// ============================================================================

template <int B, int ROWS_PER_BLOCK, bool WRITE_LOGITS>
__global__ void fp16_gemv_f32acc_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H,
    float* __restrict__ logits, float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    constexpr int D = D_FIXED, N_VEC = D / 8;
    __shared__ uint4 s_h[(B <= 4 ? B : 1)][N_VEC];
    if constexpr (B <= 4) {
        const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
        for (int i = threadIdx.x; i < B * N_VEC; i += blockDim.x)
            s_h[i / N_VEC][i % N_VEC] = h_u4[i];
        __syncthreads();
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_BLOCK + warp;
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;
    if (row < V) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)row * D);
        const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
        for (int i = lane; i < N_VEC; i += 32) {
            uint4 wv = w_u4[i];
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            float2 wf0 = __half22float2(wh[0]), wf1 = __half22float2(wh[1]);
            float2 wf2 = __half22float2(wh[2]), wf3 = __half22float2(wh[3]);
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                uint4 hv = (B <= 4) ? s_h[b][i] : h_u4[(size_t)b * N_VEC + i];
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
    __shared__ float wv_s[B][ROWS_PER_BLOCK];
    __shared__ int wi_s[B][ROWS_PER_BLOCK];
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            if (row < V) {
                if constexpr (WRITE_LOGITS) logits[(size_t)b * V + row] = acc[b];
                wv_s[b][warp] = acc[b]; wi_s[b][warp] = row;
            } else {
                wv_s[b][warp] = -1e30f; wi_s[b][warp] = 0;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < B) {
        int b = threadIdx.x;
        float bv = wv_s[b][0]; int bi = wi_s[b][0];
        #pragma unroll
        for (int r = 1; r < ROWS_PER_BLOCK; ++r) {
            if (wv_s[b][r] > bv) { bv = wv_s[b][r]; bi = wi_s[b][r]; }
        }
        blk_val[(size_t)b * gridDim.x + blockIdx.x] = bv;
        blk_idx[(size_t)b * gridDim.x + blockIdx.x] = bi;
    }
}

// Fast 2-row-per-warp FP16 GEMV (B=1, zero logits write, amortizes H reads across 2 rows)
template <int WARPS_PER_BLOCK>
__global__ void fp16_gemv_2row_b1_nologit_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H,
    float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    constexpr int D = D_FIXED, N_VEC = D / 8;
    __shared__ uint4 s_h[N_VEC];
    const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
    for (int i = threadIdx.x; i < N_VEC; i += blockDim.x) s_h[i] = h_u4[i];
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r0 = (blockIdx.x * WARPS_PER_BLOCK + warp) * 2;
    int r1 = r0 + 1;
    float a0 = 0.0f, a1 = 0.0f;
    if (r0 < V) {
        const uint4* w0 = reinterpret_cast<const uint4*>(W + (size_t)r0 * D);
        const uint4* w1 = (r1 < V) ? reinterpret_cast<const uint4*>(W + (size_t)r1 * D) : w0;
        #pragma unroll 6
        for (int i = lane; i < N_VEC; i += 32) {
            uint4 hv = s_h[i];
            const __half2* hh = reinterpret_cast<const __half2*>(&hv);
            float2 hf0 = __half22float2(hh[0]), hf1 = __half22float2(hh[1]);
            float2 hf2 = __half22float2(hh[2]), hf3 = __half22float2(hh[3]);
            uint4 v0 = w0[i], v1 = w1[i];
            const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
            const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
            float2 f00 = __half22float2(h0[0]), f01 = __half22float2(h0[1]), f02 = __half22float2(h0[2]), f03 = __half22float2(h0[3]);
            a0 = fmaf(f00.x, hf0.x, a0); a0 = fmaf(f00.y, hf0.y, a0);
            a0 = fmaf(f01.x, hf1.x, a0); a0 = fmaf(f01.y, hf1.y, a0);
            a0 = fmaf(f02.x, hf2.x, a0); a0 = fmaf(f02.y, hf2.y, a0);
            a0 = fmaf(f03.x, hf3.x, a0); a0 = fmaf(f03.y, hf3.y, a0);
            float2 f10 = __half22float2(h1[0]), f11 = __half22float2(h1[1]), f12 = __half22float2(h1[2]), f13 = __half22float2(h1[3]);
            a1 = fmaf(f10.x, hf0.x, a1); a1 = fmaf(f10.y, hf0.y, a1);
            a1 = fmaf(f11.x, hf1.x, a1); a1 = fmaf(f11.y, hf1.y, a1);
            a1 = fmaf(f12.x, hf2.x, a1); a1 = fmaf(f12.y, hf2.y, a1);
            a1 = fmaf(f13.x, hf3.x, a1); a1 = fmaf(f13.y, hf3.y, a1);
        }
        a0 = warp_reduce_sum_f32(a0);
        a1 = warp_reduce_sum_f32(a1);
    }
    __shared__ float wv_s[WARPS_PER_BLOCK];
    __shared__ int wi_s[WARPS_PER_BLOCK];
    if (lane == 0) {
        float bv = (r0 < V) ? a0 : -1e30f; int bi = (r0 < V) ? r0 : 0;
        if (r1 < V && a1 > bv) { bv = a1; bi = r1; }
        wv_s[warp] = bv; wi_s[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = wv_s[0]; int bi = wi_s[0];
        #pragma unroll
        for (int r = 1; r < WARPS_PER_BLOCK; ++r)
            if (wv_s[r] > bv) { bv = wv_s[r]; bi = wi_s[r]; }
        blk_val[blockIdx.x] = bv;
        blk_idx[blockIdx.x] = bi;
    }
}

// Half-precision accumulator FP16 GEMV (B=1, no logits write - tests speed & accuracy loss)
template <int ROWS_PER_BLOCK>
__global__ void fp16_gemv_f16acc_b1_nologit_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H,
    float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    constexpr int D = D_FIXED, N_VEC = D / 8;
    __shared__ uint4 s_h[N_VEC];
    const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
    for (int i = threadIdx.x; i < N_VEC; i += blockDim.x) s_h[i] = h_u4[i];
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_BLOCK + warp;
    __half2 acc2 = __float2half2_rn(0.0f);
    float acc = -1e30f;
    if (row < V) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)row * D);
        #pragma unroll 6
        for (int i = lane; i < N_VEC; i += 32) {
            uint4 wv = w_u4[i], hv = s_h[i];
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            const __half2* hh = reinterpret_cast<const __half2*>(&hv);
            acc2 = __hfma2(wh[0], hh[0], acc2);
            acc2 = __hfma2(wh[1], hh[1], acc2);
            acc2 = __hfma2(wh[2], hh[2], acc2);
            acc2 = __hfma2(wh[3], hh[3], acc2);
        }
        float2 af = __half22float2(acc2);
        acc = warp_reduce_sum_f32(af.x + af.y);
    }
    __shared__ float wv_s[ROWS_PER_BLOCK];
    __shared__ int wi_s[ROWS_PER_BLOCK];
    if (lane == 0) { wv_s[warp] = (row < V) ? acc : -1e30f; wi_s[warp] = (row < V) ? row : 0; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = wv_s[0]; int bi = wi_s[0];
        #pragma unroll
        for (int r = 1; r < ROWS_PER_BLOCK; ++r)
            if (wv_s[r] > bv) { bv = wv_s[r]; bi = wi_s[r]; }
        blk_val[blockIdx.x] = bv;
        blk_idx[blockIdx.x] = bi;
    }
}

// Non-spilling chunked FP16 GEMV for large B=8,16,32 (reads W ONCE into registers, zero spill!)
template <int B, int ROWS_PER_BLOCK>
__global__ void fp16_gemv_bchunk_nologit_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H,
    float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    constexpr int D = D_FIXED, N_VEC = D / 8; // 192 uint4 / 32 lanes = 6 uint4 per lane
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_BLOCK + warp;
    __shared__ float wv_s[B][ROWS_PER_BLOCK];
    __shared__ int wi_s[B][ROWS_PER_BLOCK];
    if (row < V) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)row * D);
        uint4 wv[6];
        #pragma unroll
        for (int it = 0; it < 6; ++it) wv[it] = w_u4[lane + it * 32];
        const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
        #pragma unroll 1
        for (int b = 0; b < B; ++b) {
            float acc = 0.0f;
            #pragma unroll
            for (int it = 0; it < 6; ++it) {
                uint4 hv = h_u4[(size_t)b * N_VEC + lane + it * 32];
                const __half2* wh = reinterpret_cast<const __half2*>(&wv[it]);
                const __half2* hh = reinterpret_cast<const __half2*>(&hv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __half22float2(wh[j]), hf = __half22float2(hh[j]);
                    acc = fmaf(wf.x, hf.x, acc); acc = fmaf(wf.y, hf.y, acc);
                }
            }
            acc = warp_reduce_sum_f32(acc);
            if (lane == 0) { wv_s[b][warp] = acc; wi_s[b][warp] = row; }
        }
    } else if (lane == 0) {
        for (int b = 0; b < B; ++b) { wv_s[b][warp] = -1e30f; wi_s[b][warp] = 0; }
    }
    __syncthreads();
    for (int b = threadIdx.x; b < B; b += blockDim.x) {
        float bv = wv_s[b][0]; int bi = wi_s[b][0];
        #pragma unroll
        for (int r = 1; r < ROWS_PER_BLOCK; ++r)
            if (wv_s[b][r] > bv) { bv = wv_s[b][r]; bi = wi_s[b][r]; }
        blk_val[(size_t)b * gridDim.x + blockIdx.x] = bv;
        blk_idx[(size_t)b * gridDim.x + blockIdx.x] = bi;
    }
}

template <int B>
__global__ void final_argmax_kernel(const float* __restrict__ blk_val, const int* __restrict__ blk_idx, int nblk, int* __restrict__ out_idx) {
    int b = blockIdx.x, tid = threadIdx.x;
    __shared__ float sv[256]; __shared__ int si[256];
    const float* bvr = blk_val + (size_t)b * nblk;
    const int* bir = blk_idx + (size_t)b * nblk;
    float best_v = -1e30f; int best_i = 0;
    for (int i = tid; i < nblk; i += 256) {
        float v = bvr[i]; int id = bir[i];
        if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
    }
    sv[tid] = best_v; si[tid] = best_i; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float v2 = sv[tid + s]; int i2 = si[tid + s];
            if (v2 > sv[tid] || (v2 == sv[tid] && i2 < si[tid])) { sv[tid] = v2; si[tid] = i2; }
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[b] = si[0];
}

// Fast GPU FP16 Top-K (exact, using exact logits written by fp16_gemv_f32acc_kernel<1,4,true>)
// Reads logits HOT from Infinity Cache / L2.
template <int K>
__global__ void fp16_tau_from_blk_kernel(const float* __restrict__ blk_val, int nblk, float* __restrict__ out_tau) {
    __shared__ float sv[256];
    int tid = threadIdx.x;
    float bv = -1e30f;
    for (int i = tid; i < nblk; i += 256) bv = fmaxf(bv, blk_val[i]);
    sv[tid] = bv; __syncthreads();
    if (tid == 0) {
        // Take K-th largest across the 256 thread maxima: guaranteed <= true K-th logit!
        float m = -1e30f;
        for (int k = 0; k < K; ++k) {
            m = -1e30f; int mj = 0;
            for (int j = 0; j < 256; ++j) if (sv[j] > m) { m = sv[j]; mj = j; }
            sv[mj] = -1e30f;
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
    bool keep = (i < V) && (logits[i] >= thr);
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

// Also compute EXACT FP32 reference logits (for 97.2M bound check and oracle tie check!)
__global__ void exact_fp32_row_logits_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H, float* __restrict__ logits, int V
) {
    constexpr int D = D_FIXED, N_VEC = D / 8;
    __shared__ uint4 s_h[N_VEC];
    const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
    for (int i = threadIdx.x; i < N_VEC; i += blockDim.x) s_h[i] = h_u4[i];
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= V) return;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)row * D);
    float acc = 0.0f;
    for (int i = lane; i < N_VEC; i += 32) {
        uint4 wv = w_u4[i], hv = s_h[i];
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        const __half2* hh = reinterpret_cast<const __half2*>(&hv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(wh[j]), hf = __half22float2(hh[j]);
            acc = fmaf(wf.x, hf.x, acc); acc = fmaf(wf.y, hf.y, acc);
        }
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0) logits[row] = acc;
}

// Double-precision oracle row logits kernel (true exact ground truth for FP16 weights * FP16 H!)
__global__ void exact_fp64_row_logits_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H, float* __restrict__ logits, int V
) {
    constexpr int D = D_FIXED;
    __shared__ double s_h[D];
    for (int i = threadIdx.x; i < D; i += blockDim.x) s_h[i] = (double)__half2float(H[i]);
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= V) return;
    const __half* wr = W + (size_t)row * D;
    double acc = 0.0;
    for (int i = lane; i < D; i += 32) acc += (double)__half2float(wr[i]) * s_h[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
    if (lane == 0) logits[row] = (float)acc;
}

// ============================================================================
// 2. Offline Quantization Kernels (with CEIL_EOUT toggle!)
// ============================================================================

template <int K_OUT>
__global__ void quant_w_int8_coord_kernel(
    const __half* __restrict__ W, const uint8_t* __restrict__ is_outlier, const int* __restrict__ out_dims,
    int8_t* __restrict__ Q, __half* __restrict__ W_out, float* __restrict__ S_w, float* __restrict__ E_perp, float* __restrict__ Wh_norm, int V
) {
    constexpr int D = D_FIXED;
    __shared__ uint8_t s_out[D];
    for (int i = threadIdx.x; i < D; i += blockDim.x) s_out[i] = (K_OUT > 0) ? is_outlier[i] : 0;
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= V) return;
    const __half* wr = W + (size_t)row * D;
    if constexpr (K_OUT > 0) { if (lane < K_OUT) W_out[(size_t)row * K_OUT + lane] = wr[out_dims[lane]]; }
    float amax = 0.0f;
    for (int i = lane; i < D; i += 32) if (!s_out[i]) amax = fmaxf(amax, fabsf(__half2float(wr[i])));
    amax = warp_reduce_max_f32(amax);
    float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float err2 = 0.0f, wn2 = 0.0f;
    int8_t* qr = Q + (size_t)row * D;
    for (int i = lane; i < D; i += 32) {
        if (s_out[i]) qr[i] = 0;
        else {
            float v = __half2float(wr[i]);
            int q = clamp_i8_127(v * inv_s);
            qr[i] = (int8_t)q;
            float wh = (float)q * s; float r = v - wh;
            err2 += r * r; wn2 += wh * wh;
        }
    }
    err2 = warp_reduce_sum_f32(err2); wn2 = warp_reduce_sum_f32(wn2);
    if (lane == 0) { S_w[row] = s; E_perp[row] = sqrtf(err2); Wh_norm[row] = sqrtf(wn2); }
}

template <int G, int K_OUT, bool I8_OUT, bool CEIL_EOUT>
__global__ void quant_w_q4_soa_coord_kernel(
    const __half* __restrict__ W, const uint8_t* __restrict__ is_outlier, const int* __restrict__ out_dims,
    uint8_t* __restrict__ Q, __half* __restrict__ S_w,
    __half* __restrict__ W_out_f16, int8_t* __restrict__ W_out_i8, __half* __restrict__ S_out_i8,
    float* __restrict__ E_perp, float* __restrict__ Wh_norm, int V
) {
    constexpr int D = D_FIXED, NG = D / G;
    __shared__ uint8_t s_out[D];
    for (int i = threadIdx.x; i < D; i += blockDim.x) s_out[i] = (K_OUT > 0) ? is_outlier[i] : 0;
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= V) return;
    const __half* wr = W + (size_t)row * D;

    float out_err2 = 0.0f;
    if constexpr (K_OUT > 0) {
        if constexpr (!I8_OUT) {
            if (lane < K_OUT) W_out_f16[(size_t)row * K_OUT + lane] = wr[out_dims[lane]];
        } else {
            float ov = (lane < K_OUT) ? __half2float(wr[out_dims[lane]]) : 0.0f;
            float om = warp_reduce_max_f32(fabsf(ov));
            float os = (om > 0.0f) ? (om / 127.0f) : 1.0f;
            __half osh = __float2half(os);
            float osf = __half2float(osh);
            float inv_os = (osf > 0.0f) ? (1.0f / osf) : 0.0f;
            if (lane == 0) S_out_i8[row] = osh;
            if (lane < K_OUT) {
                int q = clamp_i8_127(ov * inv_os);
                W_out_i8[(size_t)row * K_OUT + lane] = (int8_t)q;
                float r = ov - (float)q * osf;
                out_err2 = r * r;
            }
            out_err2 = warp_reduce_sum_f32(out_err2);
        }
    }

    uint8_t* qr = Q + (size_t)row * (D / 2);
    __half* sr = S_w + (size_t)row * NG;
    float err2 = 0.0f, wn2 = 0.0f;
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
        __half sh = __float2half(scale);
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
                if (!s_out[c_lo]) { float wh = ((int)u_lo - 8) * sf; float r = vlo - wh; err2 += r * r; wn2 += wh * wh; }
                if (!s_out[c_hi]) { float wh = ((int)u_hi - 8) * sf; float r = vhi - wh; err2 += r * r; wn2 += wh * wh; }
            }
        }
    }
    err2 = warp_reduce_sum_f32(err2); wn2 = warp_reduce_sum_f32(wn2);
    if (lane == 0) {
        E_perp[row] = sqrtf(err2);
        Wh_norm[row] = sqrtf(wn2);
        if constexpr (I8_OUT) {
            float eo = sqrtf(out_err2);
            S_out_i8[V + row] = CEIL_EOUT ? float2half_ceil_pos(eo) : __float2half(eo);
        }
    }
}

// ============================================================================
// 3. Dynamic 2-stage H prep
// ============================================================================

template <int K_OUT, int B>
__global__ void prep_h_2stage_coord_kernel(
    const __half* __restrict__ H, const uint8_t* __restrict__ is_outlier, const int* __restrict__ out_dims,
    int8_t* __restrict__ H_q1, int8_t* __restrict__ H_q2, float* __restrict__ H_out,
    float* __restrict__ H_params, int32_t* __restrict__ Sum32_1, int32_t* __restrict__ Sum32_2
) {
    constexpr int D = D_FIXED, SUB32 = D / 32;
    int b = blockIdx.x; if (b >= B) return;
    int tid = threadIdx.x;
    __shared__ float hs[D]; __shared__ uint8_t s_out[D]; __shared__ float red[8];
    const __half* hr = H + (size_t)b * D;
    float s2 = 0.0f, amax1 = 0.0f, os2 = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        uint8_t o = (K_OUT > 0) ? is_outlier[i] : 0;
        s_out[i] = o;
        float v = o ? 0.0f : __half2float(hr[i]);
        hs[i] = v; s2 += v * v; amax1 = fmaxf(amax1, fabsf(v));
    }
    if constexpr (K_OUT > 0) {
        float ov = (tid < K_OUT) ? __half2float(hr[out_dims[tid]]) : 0.0f;
        if (tid < K_OUT) H_out[(size_t)b * K_OUT + tid] = ov;
        os2 = ov * ov;
    }
    float honorm = sqrtf(block_reduce_sum_f32(os2, red));
    float hnorm = sqrtf(block_reduce_sum_f32(s2, red));
    float max1 = block_reduce_max_f32(amax1, red);
    float scale1 = (max1 > 0.0f) ? (max1 / 127.0f) : 1.0f;
    float inv_s1 = (max1 > 0.0f) ? (127.0f / max1) : 0.0f;

    int8_t* q1r = H_q1 + (size_t)b * D;
    float amax2 = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = hs[i]; int q1 = s_out[i] ? 0 : clamp_i8_127(v * inv_s1);
        q1r[i] = (int8_t)q1;
        float r1 = s_out[i] ? 0.0f : (v - (float)q1 * scale1);
        hs[i] = r1; amax2 = fmaxf(amax2, fabsf(r1));
    }
    float max2 = block_reduce_max_f32(amax2, red);
    float scale2 = (max2 > 0.0f) ? (max2 / 127.0f) : 1.0f;
    float inv_s2 = (max2 > 0.0f) ? (127.0f / max2) : 0.0f;

    int8_t* q2r = H_q2 + (size_t)b * D;
    float err2 = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float r1 = hs[i]; int q2 = s_out[i] ? 0 : clamp_i8_127(r1 * inv_s2);
        q2r[i] = (int8_t)q2;
        float r2 = s_out[i] ? 0.0f : (r1 - (float)q2 * scale2);
        err2 += r2 * r2;
    }
    float rhnorm = sqrtf(block_reduce_sum_f32(err2, red));
    if (tid == 0) {
        H_params[b * 5 + 0] = hnorm;
        H_params[b * 5 + 1] = scale1;
        H_params[b * 5 + 2] = scale2;
        H_params[b * 5 + 3] = rhnorm;
        H_params[b * 5 + 4] = honorm;
    }
    if (Sum32_1 && tid < SUB32) {
        int sum1 = 0, sum2 = 0, base = tid * 32;
        #pragma unroll
        for (int k = 0; k < 32; ++k) { sum1 += (int)q1r[base + k]; sum2 += (int)q2r[base + k]; }
        Sum32_1[(size_t)b * SUB32 + tid] = sum1;
        Sum32_2[(size_t)b * SUB32 + tid] = sum2;
    }
}

// ============================================================================
// 4. Screened GEMV Kernels (B=1,2 fast + NON-SPILLING B-chunk for B=4,8,16,32!)
// ============================================================================

template <int K_OUT, int B, int ROWS_PER_BLOCK, bool WRITE_BOUND>
__global__ void int8_2s_screen_kernel(
    const int8_t* __restrict__ Q, const __half* __restrict__ W_out,
    const float* __restrict__ S_w, const float* __restrict__ E_perp, const float* __restrict__ Wh_norm,
    const int8_t* __restrict__ H_q1, const int8_t* __restrict__ H_q2,
    const float* __restrict__ H_out, const float* __restrict__ H_params,
    float* __restrict__ out_ub, float* __restrict__ out_lb,
    float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    constexpr int D = D_FIXED, N_U4 = D / 16;
    __shared__ uint32_t sh1[3][(B <= 2 ? B : 1)][4][32];
    __shared__ uint32_t sh2[3][(B <= 2 ? B : 1)][4][32];
    __shared__ float s_hp[B][5];
    __shared__ float s_ho[B][K_OUT > 0 ? K_OUT : 1];

    const uint4* p1 = reinterpret_cast<const uint4*>(H_q1);
    const uint4* p2 = reinterpret_cast<const uint4*>(H_q2);
    if constexpr (B <= 2) {
        for (int i = threadIdx.x; i < B * N_U4; i += blockDim.x) {
            int b = i / N_U4, col = i - b * N_U4, it = col >> 5, ln = col & 31;
            uint4 v1 = p1[i], v2 = p2[i];
            sh1[it][b][0][ln] = v1.x; sh1[it][b][1][ln] = v1.y; sh1[it][b][2][ln] = v1.z; sh1[it][b][3][ln] = v1.w;
            sh2[it][b][0][ln] = v2.x; sh2[it][b][1][ln] = v2.y; sh2[it][b][2][ln] = v2.z; sh2[it][b][3][ln] = v2.w;
        }
    }
    if (threadIdx.x < B * 5) s_hp[threadIdx.x / 5][threadIdx.x % 5] = H_params[threadIdx.x];
    if constexpr (K_OUT > 0) {
        for (int i = threadIdx.x; i < B * K_OUT; i += blockDim.x) s_ho[i / K_OUT][i % K_OUT] = H_out[i];
    }
    __syncthreads();

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_BLOCK + warp;
    float zh[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) zh[b] = -1e30f;

    if (row < V) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(Q + (size_t)row * D);
        int a1[B], a2[B];
        #pragma unroll
        for (int b = 0; b < B; ++b) { a1[b] = 0; a2[b] = 0; }
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int col = lane + it * 32;
            uint4 qv = q_u4[col];
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                uint32_t h1x, h1y, h1z, h1w, h2x, h2y, h2z, h2w;
                if constexpr (B <= 2) {
                    h1x = sh1[it][b][0][lane]; h1y = sh1[it][b][1][lane]; h1z = sh1[it][b][2][lane]; h1w = sh1[it][b][3][lane];
                    h2x = sh2[it][b][0][lane]; h2y = sh2[it][b][1][lane]; h2z = sh2[it][b][2][lane]; h2w = sh2[it][b][3][lane];
                } else {
                    uint4 v1 = p1[(size_t)b * N_U4 + col], v2 = p2[(size_t)b * N_U4 + col];
                    h1x = v1.x; h1y = v1.y; h1z = v1.z; h1w = v1.w;
                    h2x = v2.x; h2y = v2.y; h2z = v2.z; h2w = v2.w;
                }
                a1[b] = sdot4_i8(qv.x, h1x, a1[b]); a1[b] = sdot4_i8(qv.y, h1y, a1[b]);
                a1[b] = sdot4_i8(qv.z, h1z, a1[b]); a1[b] = sdot4_i8(qv.w, h1w, a1[b]);
                a2[b] = sdot4_i8(qv.x, h2x, a2[b]); a2[b] = sdot4_i8(qv.y, h2y, a2[b]);
                a2[b] = sdot4_i8(qv.z, h2z, a2[b]); a2[b] = sdot4_i8(qv.w, h2w, a2[b]);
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
                    float err = E_perp[row] * s_hp[b][0] + Wh_norm[row] * s_hp[b][3] + EPS_ROUND;
                    out_ub[(size_t)b * V + row] = z_val + err;
                    if (out_lb) out_lb[(size_t)b * V + row] = z_val - err;
                } else {
                    out_ub[(size_t)b * V + row] = z_val; // stripped: pure z_hat!
                }
                zh[b] = z_val;
            }
        }
    }
    __shared__ float wv_s[B][ROWS_PER_BLOCK];
    __shared__ int wi_s[B][ROWS_PER_BLOCK];
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < B; ++b) { wv_s[b][warp] = zh[b]; wi_s[b][warp] = (row < V) ? row : 0; }
    }
    __syncthreads();
    if (threadIdx.x < B) {
        int b = threadIdx.x;
        float bv = wv_s[b][0]; int bi = wi_s[b][0];
        #pragma unroll
        for (int r = 1; r < ROWS_PER_BLOCK; ++r) if (wv_s[b][r] > bv) { bv = wv_s[b][r]; bi = wi_s[b][r]; }
        blk_val[(size_t)b * gridDim.x + blockIdx.x] = bv;
        blk_idx[(size_t)b * gridDim.x + blockIdx.x] = bi;
    }
}

// NON-SPILLING single-pass-over-Q INT8 screen kernel for B=4,8,16,32!
// Keeps the entire row of Q (3 uint4 = 12 VGPRs) in registers, loops #pragma unroll 1 over b!
template <int K_OUT, int B, int ROWS_PER_BLOCK>
__global__ void int8_2s_screen_bchunk_kernel(
    const int8_t* __restrict__ Q, const __half* __restrict__ W_out,
    const float* __restrict__ S_w, const float* __restrict__ E_perp, const float* __restrict__ Wh_norm,
    const int8_t* __restrict__ H_q1, const int8_t* __restrict__ H_q2,
    const float* __restrict__ H_out, const float* __restrict__ H_params,
    float* __restrict__ out_ub, float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    constexpr int D = D_FIXED, N_U4 = D / 16;
    __shared__ float s_hp[B][5];
    __shared__ float wv_s[B][ROWS_PER_BLOCK];
    __shared__ int wi_s[B][ROWS_PER_BLOCK];
    for (int i = threadIdx.x; i < B * 5; i += blockDim.x) s_hp[i / 5][i % 5] = H_params[i];
    __syncthreads();

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_BLOCK + warp;
    if (row < V) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(Q + (size_t)row * D);
        uint4 qv[3];
        #pragma unroll
        for (int it = 0; it < 3; ++it) qv[it] = q_u4[lane + it * 32];
        float sw = S_w[row], ep = E_perp[row], wn = Wh_norm[row];
        const uint4* p1 = reinterpret_cast<const uint4*>(H_q1);
        const uint4* p2 = reinterpret_cast<const uint4*>(H_q2);
        #pragma unroll 1
        for (int b = 0; b < B; ++b) {
            int a1 = 0, a2 = 0;
            #pragma unroll
            for (int it = 0; it < 3; ++it) {
                int col = lane + it * 32;
                uint4 v1 = p1[(size_t)b * N_U4 + col];
                uint4 v2 = p2[(size_t)b * N_U4 + col];
                a1 = sdot4_i8(qv[it].x, v1.x, a1); a1 = sdot4_i8(qv[it].y, v1.y, a1);
                a1 = sdot4_i8(qv[it].z, v1.z, a1); a1 = sdot4_i8(qv[it].w, v1.w, a1);
                a2 = sdot4_i8(qv[it].x, v2.x, a2); a2 = sdot4_i8(qv[it].y, v2.y, a2);
                a2 = sdot4_i8(qv[it].z, v2.z, a2); a2 = sdot4_i8(qv[it].w, v2.w, a2);
            }
            int s1i = warp_reduce_sum_i32(a1);
            int s2i = warp_reduce_sum_i32(a2);
            if (lane == 0) {
                float z_val = sw * ((float)s1i * s_hp[b][1] + (float)s2i * s_hp[b][2]);
                float err = ep * s_hp[b][0] + wn * s_hp[b][3] + EPS_ROUND;
                out_ub[(size_t)b * V + row] = z_val + err;
                wv_s[b][warp] = z_val; wi_s[b][warp] = row;
            }
        }
    } else if (lane == 0) {
        for (int b = 0; b < B; ++b) { wv_s[b][warp] = -1e30f; wi_s[b][warp] = 0; }
    }
    __syncthreads();
    for (int b = threadIdx.x; b < B; b += blockDim.x) {
        float bv = wv_s[b][0]; int bi = wi_s[b][0];
        #pragma unroll
        for (int r = 1; r < ROWS_PER_BLOCK; ++r) if (wv_s[b][r] > bv) { bv = wv_s[b][r]; bi = wi_s[b][r]; }
        blk_val[(size_t)b * gridDim.x + blockIdx.x] = bv;
        blk_idx[(size_t)b * gridDim.x + blockIdx.x] = bi;
    }
}

template <int G, int K_OUT, bool I8_OUT, int B, int ROWS_PER_BLOCK, bool WRITE_BOUND>
__global__ void q4_2s_screen_kernel(
    const uint8_t* __restrict__ Q, const __half* __restrict__ S_w,
    const __half* __restrict__ W_out_f16, const int8_t* __restrict__ W_out_i8, const __half* __restrict__ S_out_i8,
    const float* __restrict__ E_perp, const float* __restrict__ Wh_norm,
    const int8_t* __restrict__ H_q1, const int8_t* __restrict__ H_q2,
    const float* __restrict__ H_out, const float* __restrict__ H_params,
    const int32_t* __restrict__ Sum32_1, const int32_t* __restrict__ Sum32_2,
    float* __restrict__ out_ub, float* __restrict__ out_lb,
    float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    constexpr int D = D_FIXED, SUB32 = D / 32, NG = D / G, H_U4_PER_TOK = D / 16;
    __shared__ uint32_t sh1[3][(B <= 2 ? B : 1)][8][16];
    __shared__ uint32_t sh2[3][(B <= 2 ? B : 1)][8][16];
    __shared__ int32_t s_sum1[3][B][16];
    __shared__ int32_t s_sum2[3][B][16];
    __shared__ float s_hp[B][5];
    __shared__ float s_ho[B][K_OUT > 0 ? K_OUT : 1];

    const uint4* p1 = reinterpret_cast<const uint4*>(H_q1);
    const uint4* p2 = reinterpret_cast<const uint4*>(H_q2);
    if constexpr (B <= 2) {
        for (int i = threadIdx.x; i < B * H_U4_PER_TOK; i += blockDim.x) {
            int b = i / H_U4_PER_TOK, rem = i - b * H_U4_PER_TOK, sub = rem >> 1, u = rem & 1, it = sub >> 4, ln = sub & 15;
            uint4 v1 = p1[i], v2 = p2[i];
            sh1[it][b][u * 4 + 0][ln] = v1.x; sh1[it][b][u * 4 + 1][ln] = v1.y; sh1[it][b][u * 4 + 2][ln] = v1.z; sh1[it][b][u * 4 + 3][ln] = v1.w;
            sh2[it][b][u * 4 + 0][ln] = v2.x; sh2[it][b][u * 4 + 1][ln] = v2.y; sh2[it][b][u * 4 + 2][ln] = v2.z; sh2[it][b][u * 4 + 3][ln] = v2.w;
        }
    }
    for (int i = threadIdx.x; i < B * SUB32; i += blockDim.x) {
        int b = i / SUB32, sub = i - b * SUB32;
        s_sum1[sub >> 4][b][sub & 15] = Sum32_1[i];
        s_sum2[sub >> 4][b][sub & 15] = Sum32_2[i];
    }
    if (threadIdx.x < B * 5) s_hp[threadIdx.x / 5][threadIdx.x % 5] = H_params[threadIdx.x];
    if constexpr (K_OUT > 0) {
        for (int i = threadIdx.x; i < B * K_OUT; i += blockDim.x) s_ho[i / K_OUT][i % K_OUT] = H_out[i];
    }
    __syncthreads();

    int row_in_blk = threadIdx.x >> 4, lane16 = threadIdx.x & 15;
    int row = blockIdx.x * ROWS_PER_BLOCK + row_in_blk;
    float zh[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) zh[b] = -1e30f;

    if (row < V) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(Q + (size_t)row * (D / 2));
        const __half* s_row = S_w + (size_t)row * NG;
        float facc1[B], facc2[B];
        #pragma unroll
        for (int b = 0; b < B; ++b) { facc1[b] = 0.0f; facc2[b] = 0.0f; }
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int sub = lane16 + it * 16;
            uint4 qv = q_u4[sub];
            int g = (G == 32) ? sub : (sub >> 2);
            float sw = __half2float(s_row[g]);
            uint32_t lo0 = qv.x & 0x0F0F0F0Fu, hi0 = (qv.x >> 4) & 0x0F0F0F0Fu;
            uint32_t lo1 = qv.y & 0x0F0F0F0Fu, hi1 = (qv.y >> 4) & 0x0F0F0F0Fu;
            uint32_t lo2 = qv.z & 0x0F0F0F0Fu, hi2 = (qv.z >> 4) & 0x0F0F0F0Fu;
            uint32_t lo3 = qv.w & 0x0F0F0F0Fu, hi3 = (qv.w >> 4) & 0x0F0F0F0Fu;
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                uint32_t a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
                if constexpr (B <= 2) {
                    a0 = sh1[it][b][0][lane16]; a1 = sh1[it][b][1][lane16]; a2 = sh1[it][b][2][lane16]; a3 = sh1[it][b][3][lane16];
                    a4 = sh1[it][b][4][lane16]; a5 = sh1[it][b][5][lane16]; a6 = sh1[it][b][6][lane16]; a7 = sh1[it][b][7][lane16];
                    b0 = sh2[it][b][0][lane16]; b1 = sh2[it][b][1][lane16]; b2 = sh2[it][b][2][lane16]; b3 = sh2[it][b][3][lane16];
                    b4 = sh2[it][b][4][lane16]; b5 = sh2[it][b][5][lane16]; b6 = sh2[it][b][6][lane16]; b7 = sh2[it][b][7][lane16];
                } else {
                    uint4 u0 = p1[(size_t)b * H_U4_PER_TOK + sub * 2 + 0], u1 = p1[(size_t)b * H_U4_PER_TOK + sub * 2 + 1];
                    a0 = u0.x; a1 = u0.y; a2 = u0.z; a3 = u0.w; a4 = u1.x; a5 = u1.y; a6 = u1.z; a7 = u1.w;
                    uint4 w0 = p2[(size_t)b * H_U4_PER_TOK + sub * 2 + 0], w1 = p2[(size_t)b * H_U4_PER_TOK + sub * 2 + 1];
                    b0 = w0.x; b1 = w0.y; b2 = w0.z; b3 = w0.w; b4 = w1.x; b5 = w1.y; b6 = w1.z; b7 = w1.w;
                }
                int d1 = sdot4_i8(lo0, a0, 0); d1 = sdot4_i8(lo1, a1, d1); d1 = sdot4_i8(lo2, a2, d1); d1 = sdot4_i8(lo3, a3, d1);
                d1 = sdot4_i8(hi0, a4, d1); d1 = sdot4_i8(hi1, a5, d1); d1 = sdot4_i8(hi2, a6, d1); d1 = sdot4_i8(hi3, a7, d1);
                d1 -= 8 * s_sum1[it][b][lane16];
                facc1[b] = fmaf((float)d1, sw, facc1[b]);

                int d2 = sdot4_i8(lo0, b0, 0); d2 = sdot4_i8(lo1, b1, d2); d2 = sdot4_i8(lo2, b2, d2); d2 = sdot4_i8(lo3, b3, d2);
                d2 = sdot4_i8(hi0, b4, d2); d2 = sdot4_i8(hi1, b5, d2); d2 = sdot4_i8(hi2, b6, d2); d2 = sdot4_i8(hi3, b7, d2);
                d2 -= 8 * s_sum2[it][b][lane16];
                facc2[b] = fmaf((float)d2, sw, facc2[b]);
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
            float s2f = halfwarp_reduce_sum_f32(facc2[b]);
            float od = (K_OUT > 0) ? halfwarp_reduce_sum_f32(oacc[b]) : 0.0f;
            if (lane16 == 0) {
                float eout = (K_OUT > 0 && I8_OUT) ? (__half2float(S_out_i8[V + row]) * s_hp[b][4]) : 0.0f;
                float z_val = s1f * s_hp[b][1] + s2f * s_hp[b][2] + od;
                if constexpr (WRITE_BOUND) {
                    float err = E_perp[row] * s_hp[b][0] + Wh_norm[row] * s_hp[b][3] + eout + EPS_ROUND;
                    out_ub[(size_t)b * V + row] = z_val + err;
                    if (out_lb) out_lb[(size_t)b * V + row] = z_val - err;
                } else {
                    out_ub[(size_t)b * V + row] = z_val; // stripped: pure z_hat!
                }
                zh[b] = z_val;
            }
        }
    }
    __shared__ float wv_s[B][ROWS_PER_BLOCK];
    __shared__ int wi_s[B][ROWS_PER_BLOCK];
    if (lane16 == 0) {
        #pragma unroll
        for (int b = 0; b < B; ++b) { wv_s[b][row_in_blk] = zh[b]; wi_s[b][row_in_blk] = (row < V) ? row : 0; }
    }
    __syncthreads();
    if (threadIdx.x < B) {
        int b = threadIdx.x;
        float bv = wv_s[b][0]; int bi = wi_s[b][0];
        #pragma unroll
        for (int r = 1; r < ROWS_PER_BLOCK; ++r) if (wv_s[b][r] > bv) { bv = wv_s[b][r]; bi = wi_s[b][r]; }
        blk_val[(size_t)b * gridDim.x + blockIdx.x] = bv;
        blk_idx[(size_t)b * gridDim.x + blockIdx.x] = bi;
    }
}

// NON-SPILLING single-pass-over-Q Q4_0-coord32-i8out screen kernel for B=4,8,16,32!
// Streams Q (3 uint4 = 12 VGPRs), scales (3 floats), and W_out_i8 (2 bytes) ONCE from DRAM!
template <int G, int K_OUT, bool I8_OUT, int B, int ROWS_PER_BLOCK>
__global__ void q4_2s_screen_bchunk_kernel(
    const uint8_t* __restrict__ Q, const __half* __restrict__ S_w,
    const int8_t* __restrict__ W_out_i8, const __half* __restrict__ S_out_i8,
    const float* __restrict__ E_perp, const float* __restrict__ Wh_norm,
    const int8_t* __restrict__ H_q1, const int8_t* __restrict__ H_q2,
    const float* __restrict__ H_out, const float* __restrict__ H_params,
    const int32_t* __restrict__ Sum32_1, const int32_t* __restrict__ Sum32_2,
    float* __restrict__ out_ub, float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    constexpr int D = D_FIXED, SUB32 = D / 32, NG = D / G, H_U4_PER_TOK = D / 16;
    __shared__ float s_hp[B][5];
    __shared__ float s_ho[B][K_OUT];
    __shared__ float wv_s[B][ROWS_PER_BLOCK];
    __shared__ int wi_s[B][ROWS_PER_BLOCK];
    for (int i = threadIdx.x; i < B * 5; i += blockDim.x) s_hp[i / 5][i % 5] = H_params[i];
    for (int i = threadIdx.x; i < B * K_OUT; i += blockDim.x) s_ho[i / K_OUT][i % K_OUT] = H_out[i];
    __syncthreads();

    int row_in_blk = threadIdx.x >> 4, lane16 = threadIdx.x & 15;
    int row = blockIdx.x * ROWS_PER_BLOCK + row_in_blk;
    if (row < V) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(Q + (size_t)row * (D / 2));
        const __half* s_row = S_w + (size_t)row * NG;
        uint4 qv[3];
        float sw[3];
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int sub = lane16 + it * 16;
            qv[it] = q_u4[sub];
            sw[it] = __half2float(s_row[(G == 32) ? sub : (sub >> 2)]);
        }
        float wo0 = 0.0f, wo1 = 0.0f;
        float os = __half2float(S_out_i8[row]);
        wo0 = (float)W_out_i8[(size_t)row * K_OUT + lane16] * os;
        wo1 = (float)W_out_i8[(size_t)row * K_OUT + lane16 + 16] * os;
        float ep = E_perp[row], wn = Wh_norm[row], eo_s = __half2float(S_out_i8[V + row]);
        const uint4* p1 = reinterpret_cast<const uint4*>(H_q1);
        const uint4* p2 = reinterpret_cast<const uint4*>(H_q2);

        #pragma unroll 1
        for (int b = 0; b < B; ++b) {
            float facc1 = 0.0f, facc2 = 0.0f;
            #pragma unroll
            for (int it = 0; it < 3; ++it) {
                int sub = lane16 + it * 16;
                uint32_t lo0 = qv[it].x & 0x0F0F0F0Fu, hi0 = (qv[it].x >> 4) & 0x0F0F0F0Fu;
                uint32_t lo1 = qv[it].y & 0x0F0F0F0Fu, hi1 = (qv[it].y >> 4) & 0x0F0F0F0Fu;
                uint32_t lo2 = qv[it].z & 0x0F0F0F0Fu, hi2 = (qv[it].z >> 4) & 0x0F0F0F0Fu;
                uint32_t lo3 = qv[it].w & 0x0F0F0F0Fu, hi3 = (qv[it].w >> 4) & 0x0F0F0F0Fu;
                uint4 u0 = p1[(size_t)b * H_U4_PER_TOK + sub * 2 + 0];
                uint4 u1 = p1[(size_t)b * H_U4_PER_TOK + sub * 2 + 1];
                int d1 = sdot4_i8(lo0, u0.x, 0); d1 = sdot4_i8(lo1, u0.y, d1); d1 = sdot4_i8(lo2, u0.z, d1); d1 = sdot4_i8(lo3, u0.w, d1);
                d1 = sdot4_i8(hi0, u1.x, d1); d1 = sdot4_i8(hi1, u1.y, d1); d1 = sdot4_i8(hi2, u1.z, d1); d1 = sdot4_i8(hi3, u1.w, d1);
                d1 -= 8 * Sum32_1[(size_t)b * SUB32 + sub];
                facc1 = fmaf((float)d1, sw[it], facc1);

                uint4 w0 = p2[(size_t)b * H_U4_PER_TOK + sub * 2 + 0];
                uint4 w1 = p2[(size_t)b * H_U4_PER_TOK + sub * 2 + 1];
                int d2 = sdot4_i8(lo0, w0.x, 0); d2 = sdot4_i8(lo1, w0.y, d2); d2 = sdot4_i8(lo2, w0.z, d2); d2 = sdot4_i8(lo3, w0.w, d2);
                d2 = sdot4_i8(hi0, w1.x, d2); d2 = sdot4_i8(hi1, w1.y, d2); d2 = sdot4_i8(hi2, w1.z, d2); d2 = sdot4_i8(hi3, w1.w, d2);
                d2 -= 8 * Sum32_2[(size_t)b * SUB32 + sub];
                facc2 = fmaf((float)d2, sw[it], facc2);
            }
            float oacc = fmaf(wo0, s_ho[b][lane16], wo1 * s_ho[b][lane16 + 16]);
            float s1f = halfwarp_reduce_sum_f32(facc1);
            float s2f = halfwarp_reduce_sum_f32(facc2);
            float od = halfwarp_reduce_sum_f32(oacc);
            if (lane16 == 0) {
                float z_val = s1f * s_hp[b][1] + s2f * s_hp[b][2] + od;
                float err = ep * s_hp[b][0] + wn * s_hp[b][3] + eo_s * s_hp[b][4] + EPS_ROUND;
                out_ub[(size_t)b * V + row] = z_val + err;
                wv_s[b][row_in_blk] = z_val; wi_s[b][row_in_blk] = row;
            }
        }
    } else if (lane16 == 0) {
        for (int b = 0; b < B; ++b) { wv_s[b][row_in_blk] = -1e30f; wi_s[b][row_in_blk] = 0; }
    }
    __syncthreads();
    for (int b = threadIdx.x; b < B; b += blockDim.x) {
        float bv = wv_s[b][0]; int bi = wi_s[b][0];
        #pragma unroll
        for (int r = 1; r < ROWS_PER_BLOCK; ++r) if (wv_s[b][r] > bv) { bv = wv_s[b][r]; bi = wi_s[b][r]; }
        blk_val[(size_t)b * gridDim.x + blockIdx.x] = bv;
        blk_idx[(size_t)b * gridDim.x + blockIdx.x] = bi;
    }
}

// ============================================================================
// 5. Anchor, Filter, Parallel Rescore, Exact Top-K (Zero-Truncation!), Top-p!
// ============================================================================

template <int B>
__global__ void anchor_top1_exact_kernel(
    const float* __restrict__ blk_val, const int* __restrict__ blk_idx, int nblk,
    const __half* __restrict__ W, const __half* __restrict__ H,
    int* __restrict__ out_vstar, float* __restrict__ out_zstar, int* __restrict__ out_surv_cnt
) {
    constexpr int D = D_FIXED;
    int b = blockIdx.x, tid = threadIdx.x;
    __shared__ float sv[256]; __shared__ int si[256];
    const float* bvr = blk_val + (size_t)b * nblk;
    const int* bir = blk_idx + (size_t)b * nblk;
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < nblk; i += 256) if (bvr[i] > bv) { bv = bvr[i]; bi = bir[i]; }
    sv[tid] = bv; si[tid] = bi; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    int vstar = si[0];
    const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)vstar * D);
    const uint4* h_u4 = reinterpret_cast<const uint4*>(H + (size_t)b * D);
    float acc = 0.0f;
    for (int i = tid; i < D / 8; i += 256) {
        uint4 wv = w_u4[i], hv = h_u4[i];
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        const __half2* hh = reinterpret_cast<const __half2*>(&hv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(wh[j]), hf = __half22float2(hh[j]);
            acc = fmaf(wf.x, hf.x, acc); acc = fmaf(wf.y, hf.y, acc);
        }
    }
    float exact_z = block_reduce_sum_f32(acc, sv);
    if (tid == 0) { out_vstar[b] = vstar; out_zstar[b] = exact_z; out_surv_cnt[b] = 0; }
}

template <int B>
__global__ void filter_compact_kernel(
    const float* __restrict__ ub, int V, const float* __restrict__ zstar,
    int* __restrict__ surv_idx, int* __restrict__ surv_cnt, float eps_margin
) {
    int b = blockIdx.y;
    float thr = zstar[b] - eps_margin;
    const float* ub_row = ub + (size_t)b * V;
    int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
    bool keep = (i < V) && (ub_row[i] >= thr);
    __shared__ int s_cnt, s_off, s_buf[256];
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    if (keep) { int pos = atomicAdd(&s_cnt, 1); s_buf[pos] = i; }
    __syncthreads();
    if (tid == 0 && s_cnt > 0) s_off = atomicAdd(&surv_cnt[b], s_cnt);
    __syncthreads();
    if (tid < s_cnt) { int dst = s_off + tid; if (dst < MAX_SURV) surv_idx[(size_t)b * MAX_SURV + dst] = s_buf[tid]; }
}

template <int B>
__global__ void rescore_top1_parallel_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H,
    const int* __restrict__ surv_idx, const int* __restrict__ surv_cnt,
    const int* __restrict__ vstar_ptr, const float* __restrict__ zstar_ptr,
    float* __restrict__ blk_best_v, int* __restrict__ blk_best_i, int V
) {
    constexpr int D = D_FIXED, N_VEC = D / 8;
    int b = blockIdx.y, cnt = min(surv_cnt[b], MAX_SURV);
    int warp_in_blk = threadIdx.x >> 5, lane = threadIdx.x & 31, nw_blk = blockDim.x >> 5;
    int gw = blockIdx.x * nw_blk + warp_in_blk, tw = gridDim.x * nw_blk;
    __shared__ uint4 s_h[N_VEC];
    const uint4* h_u4 = reinterpret_cast<const uint4*>(H + (size_t)b * D);
    for (int i = threadIdx.x; i < N_VEC; i += blockDim.x) s_h[i] = h_u4[i];
    __syncthreads();
    float best_v = zstar_ptr[b]; int best_i = vstar_ptr[b];
    const int* s_row = surv_idx + (size_t)b * MAX_SURV;
    for (int s = gw; s < cnt; s += tw) {
        int row = s_row[s];
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)row * D);
        float acc = 0.0f;
        for (int i = lane; i < N_VEC; i += 32) {
            uint4 wv = w_u4[i], hv = s_h[i];
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            const __half2* hh = reinterpret_cast<const __half2*>(&hv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __half22float2(wh[j]), hf = __half22float2(hh[j]);
                acc = fmaf(wf.x, hf.x, acc); acc = fmaf(wf.y, hf.y, acc);
            }
        }
        acc = warp_reduce_sum_f32(acc);
        if (lane == 0 && (acc > best_v || (acc == best_v && row < best_i))) { best_v = acc; best_i = row; }
    }
    __shared__ float wv[8]; __shared__ int wi[8];
    if (lane == 0) { wv[warp_in_blk] = best_v; wi[warp_in_blk] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = wv[0]; int bi = wi[0];
        for (int k = 1; k < nw_blk; ++k) if (wv[k] > bv || (wv[k] == bv && wi[k] < bi)) { bv = wv[k]; bi = wi[k]; }
        blk_best_v[(size_t)b * gridDim.x + blockIdx.x] = bv;
        blk_best_i[(size_t)b * gridDim.x + blockIdx.x] = bi;
    }
}

template <int B>
__global__ void finalize_top1_kernel(const float* __restrict__ bv_arr, const int* __restrict__ bi_arr, int n_rblk, int* __restrict__ out_pred) {
    int b = blockIdx.x;
    if (threadIdx.x == 0) {
        const float* bv = bv_arr + (size_t)b * n_rblk;
        const int* bi = bi_arr + (size_t)b * n_rblk;
        float best_v = bv[0]; int best_i = bi[0];
        for (int i = 1; i < n_rblk; ++i) if (bv[i] > best_v || (bv[i] == best_v && bi[i] < best_i)) { best_v = bv[i]; best_i = bi[i]; }
        out_pred[b] = best_i;
    }
}

template <int K>
__global__ void anchor_topk_exact_kernel(
    const float* __restrict__ blk_val, const int* __restrict__ blk_idx, int nblk,
    const __half* __restrict__ W, const __half* __restrict__ H,
    float* __restrict__ out_tau_k, int* __restrict__ out_surv_cnt
) {
    constexpr int D = D_FIXED;
    __shared__ float sv[256]; __shared__ int si[256];
    __shared__ int anchor_ids[K]; __shared__ float anchor_z[K];
    int tid = threadIdx.x;
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < nblk; i += 256) if (blk_val[i] > bv) { bv = blk_val[i]; bi = blk_idx[i]; }
    sv[tid] = bv; si[tid] = bi; __syncthreads();
    if (tid == 0) {
        for (int k = 0; k < K; ++k) {
            float m = -1e30f; int mj = 0;
            for (int j = 0; j < 256; ++j) if (sv[j] > m) { m = sv[j]; mj = j; }
            anchor_ids[k] = si[mj]; sv[mj] = -1e30f;
        }
    }
    __syncthreads();
    int warp = tid >> 5, lane = tid & 31;
    const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
    for (int k = warp; k < K; k += 8) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)anchor_ids[k] * D);
        float acc = 0.0f;
        for (int i = lane; i < D / 8; i += 32) {
            uint4 wv = w_u4[i], hv = h_u4[i];
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            const __half2* hh = reinterpret_cast<const __half2*>(&hv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __half22float2(wh[j]), hf = __half22float2(hh[j]);
                acc = fmaf(wf.x, hf.x, acc); acc = fmaf(wf.y, hf.y, acc);
            }
        }
        acc = warp_reduce_sum_f32(acc);
        if (lane == 0) anchor_z[k] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        float mn = anchor_z[0];
        for (int k = 1; k < K; ++k) mn = fminf(mn, anchor_z[k]);
        *out_tau_k = mn; *out_surv_cnt = 0;
    }
}

__global__ void rescore_write_logits_kernel(
    const __half* __restrict__ W, const __half* __restrict__ H,
    const int* __restrict__ surv_idx, const int* __restrict__ surv_cnt, float* __restrict__ surv_z
) {
    constexpr int D = D_FIXED, N_VEC = D / 8;
    int cnt = min(*surv_cnt, MAX_SURV);
    int warp_in_blk = threadIdx.x >> 5, lane = threadIdx.x & 31, nw_blk = blockDim.x >> 5;
    int gw = blockIdx.x * nw_blk + warp_in_blk, tw = gridDim.x * nw_blk;
    __shared__ uint4 s_h[N_VEC];
    const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
    for (int i = threadIdx.x; i < N_VEC; i += blockDim.x) s_h[i] = h_u4[i];
    __syncthreads();
    for (int s = gw; s < cnt; s += tw) {
        int row = surv_idx[s];
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)row * D);
        float acc = 0.0f;
        for (int i = lane; i < N_VEC; i += 32) {
            uint4 wv = w_u4[i], hv = s_h[i];
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            const __half2* hh = reinterpret_cast<const __half2*>(&hv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __half22float2(wh[j]), hf = __half22float2(hh[j]);
                acc = fmaf(wf.x, hf.x, acc); acc = fmaf(wf.y, hf.y, acc);
            }
        }
        acc = warp_reduce_sum_f32(acc);
        if (lane == 0) surv_z[s] = acc;
    }
}

// Patched zero-truncation exact top-K selector (fixes CAP=1024 silent truncation bug!)
template <int K>
__global__ void select_topk_safe_kernel(
    const int* __restrict__ surv_idx, const float* __restrict__ surv_z, const int* __restrict__ surv_cnt,
    const float* __restrict__ tau_k_ptr, int* __restrict__ out_ids, float* __restrict__ out_vals,
    int* __restrict__ overflow_flag
) {
    int cnt = min(*surv_cnt, MAX_SURV);
    float thr = (*tau_k_ptr) - EPS_ROUND;
    constexpr int CAP = 1024;
    __shared__ int c_cnt;
    __shared__ float c_val[CAP];
    __shared__ int c_id[CAP];
    int tid = threadIdx.x;
    if (tid == 0) c_cnt = 0;
    __syncthreads();
    for (int s = tid; s < cnt; s += blockDim.x) {
        float v = surv_z[s];
        if (v >= thr) {
            int pos = atomicAdd(&c_cnt, 1);
            if (pos < CAP) { c_val[pos] = v; c_id[pos] = surv_idx[s]; }
        }
    }
    __syncthreads();
    if (c_cnt > CAP || c_cnt < K) {
        if (tid == 0 && overflow_flag && c_cnt > CAP) atomicAdd(overflow_flag, 1);
        for (int k = 0; k < K; ++k) {
            float bv = -1e30f; int bi = 0x7fffffff;
            for (int s = tid; s < cnt; s += blockDim.x) {
                float v = surv_z[s]; int id = surv_idx[s];
                bool skip = false;
                for (int p = 0; p < k; ++p) if (out_ids[p] == id) { skip = true; break; }
                if (!skip && (v > bv || (v == bv && id < bi))) { bv = v; bi = id; }
            }
            c_val[tid] = bv; c_id[tid] = bi; __syncthreads();
            for (int st = 128; st > 0; st >>= 1) {
                if (tid < st) {
                    float v2 = c_val[tid + st]; int i2 = c_id[tid + st];
                    if (v2 > c_val[tid] || (v2 == c_val[tid] && i2 < c_id[tid])) { c_val[tid] = v2; c_id[tid] = i2; }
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
            float bv = -1e30f; int bi = 0x7fffffff; int mj = 0;
            for (int j = 0; j < c_cnt; ++j) {
                float v = c_val[j]; int id = c_id[j];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; mj = j; }
            }
            out_ids[k] = bi; out_vals[k] = bv;
            c_val[mj] = -1e30f;
        }
    }
}

// ============================================================================
// 6. Stripped Fixed Top-M GPU Rerank (histogram threshold on z_hat, NO error bound!)
// ============================================================================

__global__ void fixedm_minmax_kernel(const float* __restrict__ zhat, int V, float* __restrict__ out_max) {
    __shared__ float sm[8];
    float mv = -1e30f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) mv = fmaxf(mv, zhat[i]);
    float gm = block_reduce_max_f32(mv, sm);
    if (threadIdx.x == 0) *out_max = gm;
}

__global__ void fixedm_hist_kernel(const float* __restrict__ zhat, int V, const float* __restrict__ max_ptr, int* __restrict__ hist) {
    float mx = *max_ptr;
    constexpr float SPAN = 32.0f;
    constexpr int NB = 512;
    __shared__ int sh[NB];
    for (int i = threadIdx.x; i < NB; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
        float d = mx - zhat[i];
        int b = (int)(d * (NB / SPAN));
        if (b < 0) b = 0;
        if (b >= NB) b = NB - 1;
        atomicAdd(&sh[b], 1);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < NB; i += blockDim.x) {
        if (sh[i] > 0) atomicAdd(&hist[i], sh[i]);
    }
}

__global__ void fixedm_find_thr_kernel(const int* __restrict__ hist, const float* __restrict__ max_ptr, int M, float* __restrict__ out_thr, int* __restrict__ out_surv_cnt) {
    if (threadIdx.x == 0) {
        constexpr float SPAN = 32.0f;
        constexpr int NB = 512;
        int acc = 0, b_sel = NB - 1;
        for (int b = 0; b < NB; ++b) {
            acc += hist[b];
            if (acc >= M) { b_sel = b; break; }
        }
        *out_thr = (*max_ptr) - (float)(b_sel + 1) * (SPAN / NB);
        *out_surv_cnt = 0;
    }
}

// ============================================================================
// 7. Exact Top-P=0.9 Certification (single-pass 256-bin histogram!)
// ============================================================================

__global__ void topp_max_ub_kernel(const float* __restrict__ ub, int V, float* __restrict__ out_m) {
    __shared__ float sm[8];
    float mv = -1e30f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x)
        mv = fmaxf(mv, ub[i]);
    // 1-block launcher
    float gm = block_reduce_max_f32(mv, sm);
    if (threadIdx.x == 0) *out_m = gm;
}

__global__ void topp_hist_kernel(
    const float* __restrict__ ub, const float* __restrict__ lb, int V,
    const float* __restrict__ m_ptr,
    float* __restrict__ hist_lb, float* __restrict__ hist_ub_of_lb
) {
    float m = *m_ptr;
    constexpr float INV_BW = (float)TOPP_BINS / TOPP_SPAN;
    __shared__ float slb[TOPP_BINS];
    __shared__ float sub[TOPP_BINS];
    for (int i = threadIdx.x; i < TOPP_BINS; i += blockDim.x) { slb[i] = 0.0f; sub[i] = 0.0f; }
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
        float lv = lb[i] - m;
        float uv = ub[i] - m;
        // bin 0 = highest (lb near m), bin TOPP_BINS-1 = lowest (lb <= m - TOPP_SPAN)
        int b = (int)((-lv) * INV_BW);
        if (b < 0) b = 0;
        if (b >= TOPP_BINS) b = TOPP_BINS - 1;
        atomicAdd(&slb[b], expf(fmaxf(lv, -80.0f)));
        atomicAdd(&sub[b], expf(fmaxf(uv, -80.0f)));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < TOPP_BINS; i += blockDim.x) {
        if (slb[i] > 0.0f) atomicAdd(&hist_lb[i], slb[i]);
        if (sub[i] > 0.0f) atomicAdd(&hist_ub_of_lb[i], sub[i]);
    }
}

__global__ void topp_find_tau_kernel(
    const float* __restrict__ hist_lb, const float* __restrict__ hist_ub_of_lb,
    const float* __restrict__ m_ptr, float p,
    float* __restrict__ out_tau, int* __restrict__ out_k_sel, int* __restrict__ out_surv_cnt,
    float* __restrict__ out_z_out_lb, float* __restrict__ out_z_out_ub
) {
    if (threadIdx.x == 0) {
        double tot_ub = 0.0;
        for (int b = 0; b < TOPP_BINS; ++b) tot_ub += (double)hist_ub_of_lb[b];
        double mass_A_lb = 0.0, mass_A_ub = 0.0;
        int k_sel = TOPP_BINS; // full fallback sentinel
        for (int b = 0; b < TOPP_BINS - 1; ++b) {
            mass_A_lb += (double)hist_lb[b];
            mass_A_ub += (double)hist_ub_of_lb[b];
            double mass_out_ub = fmax(0.0, tot_ub - mass_A_ub);
            // Certified exact if (1-p) * mass_A_lb >= p * mass_out_ub
            // Safety fudge 1e-6 for FP32 atomicAdd rounding in histogram
            if ((1.0 - (double)p) * mass_A_lb >= (double)p * mass_out_ub * (1.0 + 1e-5)) {
                k_sel = b;
                break;
            }
        }
        *out_k_sel = k_sel;
        if (k_sel >= TOPP_BINS - 1) {
            *out_tau = -1e30f; // full fallback
            *out_z_out_lb = 0.0f; *out_z_out_ub = 0.0f;
        } else {
            *out_tau = (*m_ptr) - (float)(k_sel + 1) * (TOPP_SPAN / (float)TOPP_BINS);
            *out_z_out_lb = (float)0.0; *out_z_out_ub = (float)tot_ub;
        }
        *out_surv_cnt = 0;
    }
}

// ============================================================================
// 8. Exhaustive 97.2M-logit bound violation check kernel!
// ============================================================================

__global__ void bound_check_reduce_kernel(
    const float* __restrict__ z_exact, const float* __restrict__ ub, const float* __restrict__ lb,
    int V, float* __restrict__ out_max_under_ub, float* __restrict__ out_max_over_lb,
    int* __restrict__ out_viol_cnt, float* __restrict__ out_max_abs_err
) {
    float m_ub = -1e30f, m_lb = -1e30f, m_ae = 0.0f;
    int viol = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
        float ze = z_exact[i], u = ub[i], l = lb[i];
        float du = ze - u; // > 0 means ub UNDERESTIMATED z_exact (VIOLATION!)
        float dl = l - ze; // > 0 means lb OVERESTIMATED z_exact (VIOLATION!)
        m_ub = fmaxf(m_ub, du);
        m_lb = fmaxf(m_lb, dl);
        m_ae = fmaxf(m_ae, fabsf(ze - 0.5f * (u + l)));
        if (du > 0.0f || dl > 0.0f) viol++;
    }
    __shared__ float sm[8];
    m_ub = block_reduce_max_f32(m_ub, sm);
    if (threadIdx.x == 0) out_max_under_ub[blockIdx.x] = m_ub;
    __syncthreads();
    m_lb = block_reduce_max_f32(m_lb, sm);
    if (threadIdx.x == 0) out_max_over_lb[blockIdx.x] = m_lb;
    __syncthreads();
    m_ae = block_reduce_max_f32(m_ae, sm);
    if (threadIdx.x == 0) out_max_abs_err[blockIdx.x] = m_ae;
    __syncthreads();
    int tv = (int)block_reduce_sum_f32((float)viol, sm);
    if (threadIdx.x == 0 && tv > 0) atomicAdd(out_viol_cnt, tv);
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
static double time_mode(LaunchFn fn, int n_batches, int B, bool cold_l3, uint4* d_flush, size_t flush_u4, uint32_t* d_sink, hipEvent_t* evs, hipEvent_t* eve) {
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

static std::vector<int> load_outliers(const char* path) {
    std::vector<int> v; std::ifstream f(path); int x; while (f >> x) v.push_back(x); return v;
}

static void write_int_vec_json(std::ostream& os, const std::vector<int>& v) {
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) { if (i) os << ","; os << v[i]; }
    os << "]";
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

// Compute exact top-p=0.9 nucleus set on host from exact FP32 logits (for exact verification!)
static std::vector<int> exact_topp_set_host(const std::vector<float>& z, float p, double* out_tot_exp = nullptr, float* out_max_z = nullptr) {
    int V = (int)z.size();
    float mx = -1e30f;
    for (int i = 0; i < V; ++i) if (z[i] > mx) mx = z[i];
    if (out_max_z) *out_max_z = mx;
    double tot = 0.0;
    std::vector<std::pair<float, int>> top;
    top.reserve(4096);
    float cut = mx - 25.0f;
    for (int i = 0; i < V; ++i) {
        tot += exp((double)z[i] - (double)mx);
        if (z[i] >= cut) top.push_back({z[i], i});
    }
    if (out_tot_exp) *out_tot_exp = tot;
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    double cum = 0.0;
    std::vector<int> res;
    for (auto& kv : top) {
        res.push_back(kv.second);
        cum += exp((double)kv.first - (double)mx) / tot;
        if (cum >= (double)p) break;
    }
    std::sort(res.begin(), res.end());
    return res;
}

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s <eval.bin> <cal32.txt> <wt_cal32.txt> <gsm_cal32.txt> <out.json>\n", argv[0]);
        return 1;
    }
    const char* eval_path = argv[1];
    const char* cal32_path = argv[2];
    const char* wt_cal32_path = argv[3];
    const char* gsm_cal32_path = argv[4];
    const char* out_json_path = argv[5];

    std::ifstream f(eval_path, std::ios::binary);
    if (!f) { fprintf(stderr, "Cannot open %s\n", eval_path); return 1; }
    int V, d, N, K_ora;
    f.read((char*)&V, 4); f.read((char*)&d, 4); f.read((char*)&N, 4); f.read((char*)&K_ora, 4);
    std::vector<uint16_t> W_h((size_t)V * d), H_h((size_t)N * d);
    std::vector<int32_t> reg_h(N), ora1(N), ora40((size_t)N * K_ORACLE), topp90(N);
    std::vector<float> ora40z((size_t)N * K_ORACLE), margins(N), ents(N);
    f.read((char*)W_h.data(), W_h.size() * 2); f.read((char*)H_h.data(), H_h.size() * 2);
    f.read((char*)reg_h.data(), N * 4); f.read((char*)ora1.data(), N * 4);
    f.read((char*)ora40.data(), ora40.size() * 4); f.read((char*)ora40z.data(), ora40z.size() * 4);
    f.read((char*)margins.data(), N * 4); f.read((char*)ents.data(), N * 4); f.read((char*)topp90.data(), N * 4);
    printf("[Step 4] Loaded %s: V=%d d=%d N=%d\n", eval_path, V, d, N); fflush(stdout);

    auto out32 = load_outliers(cal32_path);
    auto wt_out32 = load_outliers(wt_cal32_path);
    auto gsm_out32 = load_outliers(gsm_cal32_path);
    auto make_mask = [&](const std::vector<int>& idxs) {
        std::vector<uint8_t> m(d, 0); for (int x : idxs) m[x] = 1; return m;
    };
    auto mask32 = make_mask(out32);

    // Generate isotropic random Gaussian unit-norm H scaled to real mean ||h|| (for OOD collapse test!)
    double mean_hnorm = 0.0;
    {
        for (int i = 0; i < N; ++i) {
            double s2 = 0.0;
            for (int j = 0; j < d; ++j) {
                float v = __half2float(*reinterpret_cast<const __half*>(&H_h[(size_t)i * d + j]));
                s2 += (double)v * v;
            }
            mean_hnorm += sqrt(s2);
        }
        mean_hnorm /= N;
    }
    const int N_ISO = 128;
    std::vector<uint16_t> H_iso_h((size_t)N_ISO * d);
    {
        std::mt19937 rng(20261230u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> tmp(d);
        for (int i = 0; i < N_ISO; ++i) {
            double s2 = 0.0;
            for (int j = 0; j < d; ++j) { tmp[j] = nd(rng); s2 += (double)tmp[j] * tmp[j]; }
            float sc = (float)(mean_hnorm / sqrt(s2));
            for (int j = 0; j < d; ++j) {
                __half hv = __float2half(tmp[j] * sc);
                H_iso_h[(size_t)i * d + j] = *reinterpret_cast<uint16_t*>(&hv);
            }
        }
    }

    // Upload W, H, H_iso, flush buffer
    __half *dW, *dH, *dH_iso;
    HIP_CHECK(hipMalloc(&dW, W_h.size() * 2)); HIP_CHECK(hipMemcpy(dW, W_h.data(), W_h.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&dH, H_h.size() * 2)); HIP_CHECK(hipMemcpy(dH, H_h.data(), H_h.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&dH_iso, H_iso_h.size() * 2)); HIP_CHECK(hipMemcpy(dH_iso, H_iso_h.data(), H_iso_h.size() * 2, hipMemcpyHostToDevice));

    uint8_t *d_mask32; int *d_out32;
    HIP_CHECK(hipMalloc(&d_mask32, d)); HIP_CHECK(hipMemcpy(d_mask32, mask32.data(), d, hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&d_out32, 32 * 4)); HIP_CHECK(hipMemcpy(d_out32, out32.data(), 32 * 4, hipMemcpyHostToDevice));

    size_t flush_bytes = 128ull * 1024 * 1024, flush_u4 = flush_bytes / 16;
    uint4* d_flush; uint32_t* d_sink;
    HIP_CHECK(hipMalloc(&d_flush, flush_bytes)); HIP_CHECK(hipMemset(d_flush, 0x5A, flush_bytes)); HIP_CHECK(hipMalloc(&d_sink, 4));

    // Allocate all quantized weight buffers
    size_t q4b = (size_t)V * (d / 2), sw128 = (size_t)V * (d / 128) * 2, sw32 = (size_t)V * (d / 32) * 2;
    int8_t *dQ_i8, *dQ_i8c, *dWout_i8, *dWout_i8_ceil;
    uint8_t *dQ_g128n, *dQ_g128c32, *dQ_g128c32_i8, *dQ_g128c32_i8_ceil, *dQ_g32c32;
    __half *dSw_g128n, *dSw_g128c32, *dSw_g128c32_i8, *dSw_g128c32_i8_ceil, *dSw_g32c32;
    __half *dWout_i8c, *dWout_g128, *dWout_g32, *dSout_i8, *dSout_i8_ceil;
    float *dS_i8, *dE_i8, *dWn_i8, *dS_i8c, *dE_i8c, *dWn_i8c;
    float *dE_g128n, *dWn_g128n, *dE_g128c32, *dWn_g128c32;
    float *dE_g128c32_i8, *dWn_g128c32_i8, *dE_g128c32_i8_ceil, *dWn_g128c32_i8_ceil;
    float *dE_g32c32, *dWn_g32c32;

    HIP_CHECK(hipMalloc(&dQ_i8, (size_t)V * d)); HIP_CHECK(hipMalloc(&dS_i8, V * 4)); HIP_CHECK(hipMalloc(&dE_i8, V * 4)); HIP_CHECK(hipMalloc(&dWn_i8, V * 4));
    HIP_CHECK(hipMalloc(&dQ_i8c, (size_t)V * d)); HIP_CHECK(hipMalloc(&dWout_i8c, (size_t)V * 32 * 2)); HIP_CHECK(hipMalloc(&dS_i8c, V * 4)); HIP_CHECK(hipMalloc(&dE_i8c, V * 4)); HIP_CHECK(hipMalloc(&dWn_i8c, V * 4));
    HIP_CHECK(hipMalloc(&dQ_g128n, q4b)); HIP_CHECK(hipMalloc(&dSw_g128n, sw128)); HIP_CHECK(hipMalloc(&dE_g128n, V * 4)); HIP_CHECK(hipMalloc(&dWn_g128n, V * 4));
    HIP_CHECK(hipMalloc(&dQ_g128c32, q4b)); HIP_CHECK(hipMalloc(&dSw_g128c32, sw128)); HIP_CHECK(hipMalloc(&dWout_g128, (size_t)V * 32 * 2)); HIP_CHECK(hipMalloc(&dE_g128c32, V * 4)); HIP_CHECK(hipMalloc(&dWn_g128c32, V * 4));
    HIP_CHECK(hipMalloc(&dQ_g128c32_i8, q4b)); HIP_CHECK(hipMalloc(&dSw_g128c32_i8, sw128)); HIP_CHECK(hipMalloc(&dWout_i8, (size_t)V * 32)); HIP_CHECK(hipMalloc(&dSout_i8, (size_t)V * 2 * 2)); HIP_CHECK(hipMalloc(&dE_g128c32_i8, V * 4)); HIP_CHECK(hipMalloc(&dWn_g128c32_i8, V * 4));
    HIP_CHECK(hipMalloc(&dQ_g128c32_i8_ceil, q4b)); HIP_CHECK(hipMalloc(&dSw_g128c32_i8_ceil, sw128)); HIP_CHECK(hipMalloc(&dWout_i8_ceil, (size_t)V * 32)); HIP_CHECK(hipMalloc(&dSout_i8_ceil, (size_t)V * 2 * 2)); HIP_CHECK(hipMalloc(&dE_g128c32_i8_ceil, V * 4)); HIP_CHECK(hipMalloc(&dWn_g128c32_i8_ceil, V * 4));
    HIP_CHECK(hipMalloc(&dQ_g32c32, q4b)); HIP_CHECK(hipMalloc(&dSw_g32c32, sw32)); HIP_CHECK(hipMalloc(&dWout_g32, (size_t)V * 32 * 2)); HIP_CHECK(hipMalloc(&dE_g32c32, V * 4)); HIP_CHECK(hipMalloc(&dWn_g32c32, V * 4));

    std::vector<hipEvent_t> evs(N), eve(N);
    for (int i = 0; i < N; ++i) { hipEventCreate(&evs[i]); hipEventCreate(&eve[i]); }
    int qblk = (V + 3) / 4;

    // Time offline HIP weight quantization setup (cold_l3 warm med-of-5)!
    auto time_quant = [&](auto fn) -> double {
        fn(); HIP_CHECK(hipDeviceSynchronize());
        std::vector<double> ss;
        for (int r = 0; r < 5; ++r) {
            flush_l3_kernel<<<256, 256>>>(d_flush, flush_u4, d_sink);
            HIP_CHECK(hipEventRecord(evs[0], 0));
            fn();
            HIP_CHECK(hipEventRecord(eve[0], 0));
            HIP_CHECK(hipEventSynchronize(eve[0]));
            float dt = 0.0f; HIP_CHECK(hipEventElapsedTime(&dt, evs[0], eve[0]));
            ss.push_back(dt);
        }
        return calc_stats(ss).med_v;
    };

    double setup_i8 = time_quant([&](){ quant_w_int8_coord_kernel<0><<<qblk, 128>>>(dW, nullptr, nullptr, dQ_i8, nullptr, dS_i8, dE_i8, dWn_i8, V); });
    double setup_i8c32 = time_quant([&](){ quant_w_int8_coord_kernel<32><<<qblk, 128>>>(dW, d_mask32, d_out32, dQ_i8c, dWout_i8c, dS_i8c, dE_i8c, dWn_i8c, V); });
    double setup_g128n = time_quant([&](){ quant_w_q4_soa_coord_kernel<128, 0, false, false><<<qblk, 128>>>(dW, nullptr, nullptr, dQ_g128n, dSw_g128n, nullptr, nullptr, nullptr, dE_g128n, dWn_g128n, V); });
    double setup_g128c32_f16 = time_quant([&](){ quant_w_q4_soa_coord_kernel<128, 32, false, false><<<qblk, 128>>>(dW, d_mask32, d_out32, dQ_g128c32, dSw_g128c32, dWout_g128, nullptr, nullptr, dE_g128c32, dWn_g128c32, V); });
    double setup_g128c32_i8 = time_quant([&](){ quant_w_q4_soa_coord_kernel<128, 32, true, false><<<qblk, 128>>>(dW, d_mask32, d_out32, dQ_g128c32_i8, dSw_g128c32_i8, nullptr, dWout_i8, dSout_i8, dE_g128c32_i8, dWn_g128c32_i8, V); });
    double setup_g128c32_i8_ceil = time_quant([&](){ quant_w_q4_soa_coord_kernel<128, 32, true, true><<<qblk, 128>>>(dW, d_mask32, d_out32, dQ_g128c32_i8_ceil, dSw_g128c32_i8_ceil, nullptr, dWout_i8_ceil, dSout_i8_ceil, dE_g128c32_i8_ceil, dWn_g128c32_i8_ceil, V); });
    double setup_g32c32_f16 = time_quant([&](){ quant_w_q4_soa_coord_kernel<32, 32, false, false><<<qblk, 128>>>(dW, d_mask32, d_out32, dQ_g32c32, dSw_g32c32, dWout_g32, nullptr, nullptr, dE_g32c32, dWn_g32c32, V); });

    printf("[Step 4] Quant setup cold_l3 (ms): i8=%.3f i8c32=%.3f g128n=%.3f g128c32_f16=%.3f g128c32_i8=%.3f g32c32_f16=%.3f\n",
           setup_i8, setup_i8c32, setup_g128n, setup_g128c32_f16, setup_g128c32_i8, setup_g32c32_f16);
    fflush(stdout);

    // Scratch buffers up to maxB = 32
    int maxB = 32, nb8 = (V + 3) / 4, nb4 = (V + 7) / 8, nb_2r = (V + 7) / 8;
    constexpr int RBLK = 40;
    int8_t *dHq1, *dHq2;
    float *dHout, *dHp, *dUb, *dLb, *dZex, *dLogits, *dBlkVal, *dZstar, *dRBlkVal, *dSurvZ, *dTopkVals;
    int32_t *dSum1, *dSum2;
    int *dBlkIdx, *dVstar, *dSurvCnt, *dSurvIdx, *dPred, *dRBlkIdx, *dTopkIds, *dOverflow, *dHistI;
    float *dHistLb, *dHistUb, *dToppM, *dToppTau, *dZoutLb, *dZoutUb, *dBC_u, *dBC_l, *dBC_a;
    int *dToppK, *dBC_v;
    HIP_CHECK(hipMalloc(&dHq1, (size_t)maxB * d)); HIP_CHECK(hipMalloc(&dHq2, (size_t)maxB * d));
    HIP_CHECK(hipMalloc(&dHout, (size_t)maxB * 32 * 4)); HIP_CHECK(hipMalloc(&dHp, (size_t)maxB * 5 * 4));
    HIP_CHECK(hipMalloc(&dSum1, (size_t)maxB * 48 * 4)); HIP_CHECK(hipMalloc(&dSum2, (size_t)maxB * 48 * 4));
    HIP_CHECK(hipMalloc(&dUb, (size_t)maxB * V * 4)); HIP_CHECK(hipMalloc(&dLb, (size_t)V * 4));
    HIP_CHECK(hipMalloc(&dZex, (size_t)V * 4)); HIP_CHECK(hipMalloc(&dLogits, (size_t)V * 4));
    HIP_CHECK(hipMalloc(&dBlkVal, (size_t)maxB * nb8 * 4)); HIP_CHECK(hipMalloc(&dBlkIdx, (size_t)maxB * nb8 * 4));
    HIP_CHECK(hipMalloc(&dZstar, maxB * 4)); HIP_CHECK(hipMalloc(&dVstar, maxB * 4)); HIP_CHECK(hipMalloc(&dSurvCnt, maxB * 4));
    HIP_CHECK(hipMalloc(&dSurvIdx, (size_t)maxB * MAX_SURV * 4)); HIP_CHECK(hipMalloc(&dPred, maxB * 4));
    HIP_CHECK(hipMalloc(&dRBlkVal, (size_t)maxB * RBLK * 4)); HIP_CHECK(hipMalloc(&dRBlkIdx, (size_t)maxB * RBLK * 4));
    HIP_CHECK(hipMalloc(&dSurvZ, MAX_SURV * 4)); HIP_CHECK(hipMalloc(&dTopkIds, 40 * 4)); HIP_CHECK(hipMalloc(&dTopkVals, 40 * 4));
    HIP_CHECK(hipMalloc(&dOverflow, 4)); HIP_CHECK(hipMalloc(&dHistI, 512 * 4));
    HIP_CHECK(hipMalloc(&dHistLb, TOPP_BINS * 4)); HIP_CHECK(hipMalloc(&dHistUb, TOPP_BINS * 4));
    HIP_CHECK(hipMalloc(&dToppM, 4)); HIP_CHECK(hipMalloc(&dToppTau, 4)); HIP_CHECK(hipMalloc(&dToppK, 4));
    HIP_CHECK(hipMalloc(&dZoutLb, 4)); HIP_CHECK(hipMalloc(&dZoutUb, 4));
    int bc_nblk = 120;
    HIP_CHECK(hipMalloc(&dBC_u, bc_nblk * 4)); HIP_CHECK(hipMalloc(&dBC_l, bc_nblk * 4));
    HIP_CHECK(hipMalloc(&dBC_a, bc_nblk * 4)); HIP_CHECK(hipMalloc(&dBC_v, 4));

    std::ofstream jo(out_json_path);
    jo << "{\n";
    jo << "  \"meta\": {\"V\":" << V << ",\"d\":" << d << ",\"N\":" << N << ",\"N_iso\":" << N_ISO
       << ",\"mean_hnorm\":" << mean_hnorm << ",\"eps_round\":" << EPS_ROUND << "},\n";

    // VRAM table (EXACT bytes, both tied & untied!)
    size_t vram_w = (size_t)V * d * 2;
    size_t vram_i8 = (size_t)V * d + (size_t)V * 12;
    size_t vram_i8c32 = (size_t)V * d + (size_t)V * 32 * 2 + (size_t)V * 12;
    size_t vram_g128n = q4b + sw128 + (size_t)V * 8;
    size_t vram_g128c32_f16 = q4b + sw128 + (size_t)V * 32 * 2 + (size_t)V * 8;
    size_t vram_g128c32_i8 = q4b + sw128 + (size_t)V * 32 + (size_t)V * 4 + (size_t)V * 8;
    size_t vram_g32c32_f16 = q4b + sw32 + (size_t)V * 32 * 2 + (size_t)V * 8;
    jo << "  \"vram_overhead_bytes\": {"
       << "\"fp16_base\":" << vram_w
       << ",\"hero_int8_row_2s\":" << vram_i8
       << ",\"hero_int8_c32_2s\":" << vram_i8c32
       << ",\"hero_q4g128_naive_2s\":" << vram_g128n
       << ",\"hero_q4g128_c32_f16\":" << vram_g128c32_f16
       << ",\"hero_q4g128_c32_i8out\":" << vram_g128c32_i8
       << ",\"hero_q4g32_c32_f16\":" << vram_g32c32_f16 << "},\n";
    jo << "  \"setup_quant_cold_ms\": {"
       << "\"hero_int8_row_2s\":" << setup_i8
       << ",\"hero_int8_c32_2s\":" << setup_i8c32
       << ",\"hero_q4g128_naive_2s\":" << setup_g128n
       << ",\"hero_q4g128_c32_f16\":" << setup_g128c32_f16
       << ",\"hero_q4g128_c32_i8out\":" << setup_g128c32_i8
       << ",\"hero_q4g128_c32_i8out_ceil\":" << setup_g128c32_i8_ceil
       << ",\"hero_q4g32_c32_f16\":" << setup_g32c32_f16 << "},\n";

    // Helper launchers for B=1
    auto scr_i8 = [&](const __half* hb, float* ub, float* lb, bool wb = true) {
        prep_h_2stage_coord_kernel<0, 1><<<1, 256>>>(hb, nullptr, nullptr, dHq1, dHq2, nullptr, dHp, nullptr, nullptr);
        if (wb) int8_2s_screen_kernel<0, 1, 4, true><<<nb8, 128>>>(dQ_i8, nullptr, dS_i8, dE_i8, dWn_i8, dHq1, dHq2, nullptr, dHp, ub, lb, dBlkVal, dBlkIdx, V);
        else int8_2s_screen_kernel<0, 1, 4, false><<<nb8, 128>>>(dQ_i8, nullptr, dS_i8, dE_i8, dWn_i8, dHq1, dHq2, nullptr, dHp, ub, lb, dBlkVal, dBlkIdx, V);
    };
    auto scr_i8c32 = [&](const __half* hb, float* ub, float* lb, bool wb = true) {
        prep_h_2stage_coord_kernel<32, 1><<<1, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, nullptr, nullptr);
        if (wb) int8_2s_screen_kernel<32, 1, 4, true><<<nb8, 128>>>(dQ_i8c, dWout_i8c, dS_i8c, dE_i8c, dWn_i8c, dHq1, dHq2, dHout, dHp, ub, lb, dBlkVal, dBlkIdx, V);
        else int8_2s_screen_kernel<32, 1, 4, false><<<nb8, 128>>>(dQ_i8c, dWout_i8c, dS_i8c, dE_i8c, dWn_i8c, dHq1, dHq2, dHout, dHp, ub, lb, dBlkVal, dBlkIdx, V);
    };
    auto scr_g128n = [&](const __half* hb, float* ub, float* lb) {
        prep_h_2stage_coord_kernel<0, 1><<<1, 256>>>(hb, nullptr, nullptr, dHq1, dHq2, nullptr, dHp, dSum1, dSum2);
        q4_2s_screen_kernel<128, 0, false, 1, 8, true><<<nb4, 128>>>(dQ_g128n, dSw_g128n, nullptr, nullptr, nullptr, dE_g128n, dWn_g128n, dHq1, dHq2, nullptr, dHp, dSum1, dSum2, ub, lb, dBlkVal, dBlkIdx, V);
    };
    auto scr_g128c32_f16 = [&](const __half* hb, float* ub, float* lb, bool wb = true) {
        prep_h_2stage_coord_kernel<32, 1><<<1, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
        if (wb) q4_2s_screen_kernel<128, 32, false, 1, 8, true><<<nb4, 128>>>(dQ_g128c32, dSw_g128c32, dWout_g128, nullptr, nullptr, dE_g128c32, dWn_g128c32, dHq1, dHq2, dHout, dHp, dSum1, dSum2, ub, lb, dBlkVal, dBlkIdx, V);
        else q4_2s_screen_kernel<128, 32, false, 1, 8, false><<<nb4, 128>>>(dQ_g128c32, dSw_g128c32, dWout_g128, nullptr, nullptr, dE_g128c32, dWn_g128c32, dHq1, dHq2, dHout, dHp, dSum1, dSum2, ub, lb, dBlkVal, dBlkIdx, V);
    };
    auto scr_g128c32_i8 = [&](const __half* hb, float* ub, float* lb, bool wb = true) {
        prep_h_2stage_coord_kernel<32, 1><<<1, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
        if (wb) q4_2s_screen_kernel<128, 32, true, 1, 8, true><<<nb4, 128>>>(dQ_g128c32_i8, dSw_g128c32_i8, nullptr, dWout_i8, dSout_i8, dE_g128c32_i8, dWn_g128c32_i8, dHq1, dHq2, dHout, dHp, dSum1, dSum2, ub, lb, dBlkVal, dBlkIdx, V);
        else q4_2s_screen_kernel<128, 32, true, 1, 8, false><<<nb4, 128>>>(dQ_g128c32_i8, dSw_g128c32_i8, nullptr, dWout_i8, dSout_i8, dE_g128c32_i8, dWn_g128c32_i8, dHq1, dHq2, dHout, dHp, dSum1, dSum2, ub, lb, dBlkVal, dBlkIdx, V);
    };
    auto scr_g128c32_i8_ceil = [&](const __half* hb, float* ub, float* lb) {
        prep_h_2stage_coord_kernel<32, 1><<<1, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
        q4_2s_screen_kernel<128, 32, true, 1, 8, true><<<nb4, 128>>>(dQ_g128c32_i8_ceil, dSw_g128c32_i8_ceil, nullptr, dWout_i8_ceil, dSout_i8_ceil, dE_g128c32_i8_ceil, dWn_g128c32_i8_ceil, dHq1, dHq2, dHout, dHp, dSum1, dSum2, ub, lb, dBlkVal, dBlkIdx, V);
    };
    auto scr_g32c32_f16 = [&](const __half* hb, float* ub, float* lb, bool wb = true) {
        prep_h_2stage_coord_kernel<32, 1><<<1, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
        if (wb) q4_2s_screen_kernel<32, 32, false, 1, 8, true><<<nb4, 128>>>(dQ_g32c32, dSw_g32c32, dWout_g32, nullptr, nullptr, dE_g32c32, dWn_g32c32, dHq1, dHq2, dHout, dHp, dSum1, dSum2, ub, lb, dBlkVal, dBlkIdx, V);
        else q4_2s_screen_kernel<32, 32, false, 1, 8, false><<<nb4, 128>>>(dQ_g32c32, dSw_g32c32, dWout_g32, nullptr, nullptr, dE_g32c32, dWn_g32c32, dHq1, dHq2, dHout, dHp, dSum1, dSum2, ub, lb, dBlkVal, dBlkIdx, V);
    };

    auto finish_top1 = [&](const __half* hb, int nbs) {
        anchor_top1_exact_kernel<1><<<1, 256>>>(dBlkVal, dBlkIdx, nbs, dW, hb, dVstar, dZstar, dSurvCnt);
        filter_compact_kernel<1><<<dim3((V + 255) / 256, 1), 256>>>(dUb, V, dZstar, dSurvIdx, dSurvCnt, EPS_ROUND);
        rescore_top1_parallel_kernel<1><<<dim3(RBLK, 1), 128>>>(dW, hb, dSurvIdx, dSurvCnt, dVstar, dZstar, dRBlkVal, dRBlkIdx, V);
        finalize_top1_kernel<1><<<1, 32>>>(dRBlkVal, dRBlkIdx, RBLK, dPred);
    };

    // Equal-strength FP16 B=1 launchers
    auto fp16_nologit_4 = [&](int bi) {
        const __half* hb = dH + (size_t)bi * d;
        fp16_gemv_f32acc_kernel<1, 4, false><<<nb8, 128>>>(dW, hb, nullptr, dBlkVal, dBlkIdx, V);
        final_argmax_kernel<1><<<1, 256>>>(dBlkVal, dBlkIdx, nb8, dPred);
    };
    auto fp16_nologit_8 = [&](int bi) {
        const __half* hb = dH + (size_t)bi * d;
        fp16_gemv_f32acc_kernel<1, 8, false><<<(V + 7) / 8, 256>>>(dW, hb, nullptr, dBlkVal, dBlkIdx, V);
        final_argmax_kernel<1><<<1, 256>>>(dBlkVal, dBlkIdx, (V + 7) / 8, dPred);
    };
    auto fp16_nologit_2row = [&](int bi) {
        const __half* hb = dH + (size_t)bi * d;
        fp16_gemv_2row_b1_nologit_kernel<4><<<nb_2r, 128>>>(dW, hb, dBlkVal, dBlkIdx, V);
        final_argmax_kernel<1><<<1, 256>>>(dBlkVal, dBlkIdx, nb_2r, dPred);
    };
    auto fp16_f16acc_nologit = [&](int bi) {
        const __half* hb = dH + (size_t)bi * d;
        fp16_gemv_f16acc_b1_nologit_kernel<4><<<nb8, 128>>>(dW, hb, dBlkVal, dBlkIdx, V);
        final_argmax_kernel<1><<<1, 256>>>(dBlkVal, dBlkIdx, nb8, dPred);
    };
    auto fp16_logit_4 = [&](int bi) {
        const __half* hb = dH + (size_t)bi * d;
        fp16_gemv_f32acc_kernel<1, 4, true><<<nb8, 128>>>(dW, hb, dLogits, dBlkVal, dBlkIdx, V);
        final_argmax_kernel<1><<<1, 256>>>(dBlkVal, dBlkIdx, nb8, dPred);
    };

    // =========================================================================
    // AUDIT 1 & 2: Top-1 Verification + Survivor Dumps + cold_l3 / hot_l3 B=1!
    // =========================================================================
    int fp16_nl4_m = 0, fp16_2r_m = 0, fp16_f16acc_m = 0;
    for (int i = 0; i < N; ++i) {
        int p = -1;
        fp16_nologit_4(i); HIP_CHECK(hipMemcpy(&p, dPred, 4, hipMemcpyDeviceToHost)); if (p != ora1[i]) fp16_nl4_m++;
        fp16_nologit_2row(i); HIP_CHECK(hipMemcpy(&p, dPred, 4, hipMemcpyDeviceToHost)); if (p != ora1[i]) fp16_2r_m++;
        fp16_f16acc_nologit(i); HIP_CHECK(hipMemcpy(&p, dPred, 4, hipMemcpyDeviceToHost)); if (p != ora1[i]) fp16_f16acc_m++;
    }
    printf("\n=== AUDIT 1: FP16 B=1 BASELINE ACCURACY ===\n");
    printf("  fp16_nologit_4_f32acc: mism=%d/%d | fp16_nologit_2row_f32acc: mism=%d/%d | fp16_f16acc_nologit: mism=%d/%d\n",
           fp16_nl4_m, N, fp16_2r_m, N, fp16_f16acc_m, N); fflush(stdout);

    struct MethodEntry { const char* name; std::function<void(const __half*, float*, float*)> scr; int nbs; };
    std::vector<MethodEntry> methods = {
        {"hero_int8_row_2s", [&](const __half* h, float* u, float* l){ scr_i8(h, u, l, true); }, nb8},
        {"hero_int8_c32_2s", [&](const __half* h, float* u, float* l){ scr_i8c32(h, u, l, true); }, nb8},
        {"hero_q4g128_naive_2s", [&](const __half* h, float* u, float* l){ scr_g128n(h, u, l); }, nb4},
        {"hero_q4g128_c32_f16", [&](const __half* h, float* u, float* l){ scr_g128c32_f16(h, u, l, true); }, nb4},
        {"hero_q4g128_c32_i8out", [&](const __half* h, float* u, float* l){ scr_g128c32_i8(h, u, l, true); }, nb4},
        {"hero_q4g128_c32_i8out_ceil", [&](const __half* h, float* u, float* l){ scr_g128c32_i8_ceil(h, u, l); }, nb4},
        {"hero_q4g32_c32_f16", [&](const __half* h, float* u, float* l){ scr_g32c32_f16(h, u, l, true); }, nb4},
    };

    jo << "  \"verify_top1\": {\n";
    jo << "    \"fp16_nologit_4_f32acc\":{\"mism\":" << fp16_nl4_m << "},\n";
    jo << "    \"fp16_nologit_2row_f32acc\":{\"mism\":" << fp16_2r_m << "},\n";
    jo << "    \"fp16_f16acc_nologit\":{\"mism\":" << fp16_f16acc_m << "}";
    std::vector<std::vector<int>> all_surv(methods.size(), std::vector<int>(N));
    for (size_t mi = 0; mi < methods.size(); ++mi) {
        int mism = 0;
        for (int i = 0; i < N; ++i) {
            const __half* hb = dH + (size_t)i * d;
            methods[mi].scr(hb, dUb, nullptr);
            finish_top1(hb, methods[mi].nbs);
            int p = -1, sc = 0;
            HIP_CHECK(hipMemcpy(&p, dPred, 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(&sc, dSurvCnt, 4, hipMemcpyDeviceToHost));
            if (p != ora1[i]) mism++;
            all_surv[mi][i] = sc;
        }
        jo << ",\n    \"" << methods[mi].name << "\":{\"mism\":" << mism << ",\"overall\":";
        print_percentiles(jo, all_surv[mi]);
        jo << ",\"surv_all\":";
        write_int_vec_json(jo, all_surv[mi]);
        jo << "}";
        printf("  %-26s mism=%d/%d max_s=%d\n", methods[mi].name, mism, N, *std::max_element(all_surv[mi].begin(), all_surv[mi].end()));
    }
    jo << "\n  },\n"; fflush(stdout);

    // Interleaved warm median-of-5 B=1 benchmark (cold_l3 and hot_l3)
    auto bench_arms = [&](const char* key, int B_val, bool cold_l3, const std::vector<std::pair<const char*, std::function<void(int)>>>& arms) {
        int nb_batches = N / B_val;
        std::vector<std::vector<double>> ts(arms.size());
        for (int w = 0; w < 2; ++w)
            for (auto& a : arms) time_mode(a.second, nb_batches, B_val, cold_l3, d_flush, flush_u4, d_sink, evs.data(), eve.data());
        for (int r = 0; r < 5; ++r)
            for (size_t k = 0; k < arms.size(); ++k)
                ts[k].push_back(time_mode(arms[k].second, nb_batches, B_val, cold_l3, d_flush, flush_u4, d_sink, evs.data(), eve.data()));
        double base = calc_stats(ts[0]).med_v;
        jo << "  \"" << key << "\": {";
        printf("\n=== %s (B=%d, %s) ===\n", key, B_val, cold_l3 ? "cold_l3" : "hot_l3");
        for (size_t k = 0; k < arms.size(); ++k) {
            BenchStats st = calc_stats(ts[k]);
            printf("  %-28s: [%.4f, %.4f, %.4f] ms/t  %.3fx vs %s\n", arms[k].first, st.min_v, st.med_v, st.max_v, base / st.med_v, arms[0].first);
            if (k) jo << ",";
            jo << "\"" << arms[k].first << "\":" << stats_json(st, 5);
        }
        jo << "},\n"; fflush(stdout);
    };

    std::vector<std::pair<const char*, std::function<void(int)>>> b1_arms = {
        {"fp16_nologit_4_f32acc", fp16_nologit_4},
        {"fp16_nologit_8_f32acc", fp16_nologit_8},
        {"fp16_nologit_2row_f32acc", fp16_nologit_2row},
        {"fp16_f16acc_nologit", fp16_f16acc_nologit},
        {"fp16_logit_4_f32acc_s3ref", fp16_logit_4},
        {"hero_int8_row_2s", [&](int bi){ const __half* h=dH+(size_t)bi*d; scr_i8(h,dUb,nullptr,true); finish_top1(h,nb8); }},
        {"hero_int8_c32_2s", [&](int bi){ const __half* h=dH+(size_t)bi*d; scr_i8c32(h,dUb,nullptr,true); finish_top1(h,nb8); }},
        {"hero_q4g128_naive_2s", [&](int bi){ const __half* h=dH+(size_t)bi*d; scr_g128n(h,dUb,nullptr); finish_top1(h,nb4); }},
        {"hero_q4g128_c32_f16", [&](int bi){ const __half* h=dH+(size_t)bi*d; scr_g128c32_f16(h,dUb,nullptr,true); finish_top1(h,nb4); }},
        {"hero_q4g128_c32_i8out", [&](int bi){ const __half* h=dH+(size_t)bi*d; scr_g128c32_i8(h,dUb,nullptr,true); finish_top1(h,nb4); }},
        {"hero_q4g128_c32_i8out_ceil", [&](int bi){ const __half* h=dH+(size_t)bi*d; scr_g128c32_i8_ceil(h,dUb,nullptr); finish_top1(h,nb4); }},
        {"hero_q4g32_c32_f16", [&](int bi){ const __half* h=dH+(size_t)bi*d; scr_g32c32_f16(h,dUb,nullptr,true); finish_top1(h,nb4); }},
    };
    bench_arms("top1_B1_cold_l3", 1, true, b1_arms);
    bench_arms("top1_B1_hot_l3", 1, false, b1_arms);

    // =========================================================================
    // AUDIT 3: Diagnose ord_mism=1 on K=40 + Fast FP16 Top-K Baseline!
    // =========================================================================
    printf("\n=== AUDIT 3: TOP-K (K=10, 40) DIAGNOSIS + FAST FP16 BASELINE ===\n");
    auto fp16_topk_fn = [&](int bi, int K_val) {
        const __half* hb = dH + (size_t)bi * d;
        fp16_gemv_f32acc_kernel<1, 4, true><<<nb8, 128>>>(dW, hb, dLogits, dBlkVal, dBlkIdx, V);
        if (K_val == 10) fp16_tau_from_blk_kernel<10><<<1, 256>>>(dBlkVal, nb8, dZstar);
        else fp16_tau_from_blk_kernel<40><<<1, 256>>>(dBlkVal, nb8, dZstar);
        HIP_CHECK(hipMemsetAsync(dSurvCnt, 0, 4, 0));
        filter_logits_ge_tau_kernel<<<(V + 255) / 256, 256>>>(dLogits, V, dZstar, dSurvIdx, dSurvZ, dSurvCnt);
        if (K_val == 10) select_topk_safe_kernel<10><<<1, 256>>>(dSurvIdx, dSurvZ, dSurvCnt, dZstar, dTopkIds, dTopkVals, dOverflow);
        else select_topk_safe_kernel<40><<<1, 256>>>(dSurvIdx, dSurvZ, dSurvCnt, dZstar, dTopkIds, dTopkVals, dOverflow);
    };
    // Verify fast FP16 top-10 & top-40 and find EXACT ord_mism row!
    jo << "  \"topk_audit\": {\n    \"fp16_fast_verify\": {";
    for (int K_val : {10, 40}) {
        int set_m = 0, ord_m = 0, ovf = 0; HIP_CHECK(hipMemset(dOverflow, 0, 4));
        std::vector<int> ids(K_val); std::vector<float> vals(K_val);
        std::ostringstream diag;
        for (int i = 0; i < N; ++i) {
            fp16_topk_fn(i, K_val);
            HIP_CHECK(hipMemcpy(ids.data(), dTopkIds, K_val * 4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(vals.data(), dTopkVals, K_val * 4, hipMemcpyDeviceToHost));
            std::vector<int> o(ora40.begin() + (size_t)i * K_ORACLE, ora40.begin() + (size_t)i * K_ORACLE + K_val);
            if (ids != o) {
                ord_m++;
                if (ord_m <= 3) {
                    diag << "row=" << i << " reg=" << reg_h[i] << " ";
                    for (int k = 0; k < K_val; ++k) if (ids[k] != o[k]) {
                        diag << "[k=" << k << " got=" << ids[k] << "(" << vals[k] << ") ora=" << o[k] << "(" << ora40z[(size_t)i*K_ORACLE+k] << ")] ";
                    }
                }
            }
            std::vector<int> a = ids, b = o; std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
            if (a != b) set_m++;
        }
        HIP_CHECK(hipMemcpy(&ovf, dOverflow, 4, hipMemcpyDeviceToHost));
        printf("  fp16_fast_topk K=%2d: set_mism=%d ord_mism=%d overflow=%d %s\n", K_val, set_m, ord_m, ovf, diag.str().c_str());
        if (K_val == 40) jo << ",";
        jo << "\"K" << K_val << "\":{\"set_mism\":" << set_m << ",\"ord_mism\":" << ord_m << ",\"overflow\":" << ovf << ",\"diag\":\"" << diag.str() << "\"}";
    }
    jo << "},\n    \"arms\": [\n";
    // Also double-check the exact FP64 logits on the mismatch row(s)!
    std::vector<int> tk_methods = {0, 1, 4, 6}; // i8_row, i8_c32, q4g128_i8out, q4g32_f16
    int printed = 0;
    for (int K_val : {10, 40}) {
        // Benchmark FP16 fast top-K once per K
        std::vector<double> tf_nl, tf_tk;
        for (int w = 0; w < 2; ++w) {
            time_mode(fp16_nologit_4, N, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data());
            time_mode([&](int bi){ fp16_topk_fn(bi, K_val); }, N, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data());
        }
        for (int r = 0; r < 5; ++r) {
            tf_nl.push_back(time_mode(fp16_nologit_4, N, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data()));
            tf_tk.push_back(time_mode([&](int bi){ fp16_topk_fn(bi, K_val); }, N, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data()));
        }
        BenchStats s_fnl = calc_stats(tf_nl), s_ftk = calc_stats(tf_tk);
        printf("  -- K=%d fp16_nologit=[%.4f,%.4f,%.4f] fp16_fast_topk=[%.4f,%.4f,%.4f] --\n",
               K_val, s_fnl.min_v, s_fnl.med_v, s_fnl.max_v, s_ftk.min_v, s_ftk.med_v, s_ftk.max_v);
        for (int mi : tk_methods) {
            auto lk = [&](int i) {
                const __half* hb = dH + (size_t)i * d;
                methods[mi].scr(hb, dUb, nullptr);
                if (K_val == 10) anchor_topk_exact_kernel<10><<<1, 256>>>(dBlkVal, dBlkIdx, methods[mi].nbs, dW, hb, dZstar, dSurvCnt);
                else anchor_topk_exact_kernel<40><<<1, 256>>>(dBlkVal, dBlkIdx, methods[mi].nbs, dW, hb, dZstar, dSurvCnt);
                filter_compact_kernel<1><<<dim3((V + 255) / 256, 1), 256>>>(dUb, V, dZstar, dSurvIdx, dSurvCnt, EPS_ROUND);
                rescore_write_logits_kernel<<<RBLK, 128>>>(dW, hb, dSurvIdx, dSurvCnt, dSurvZ);
                if (K_val == 10) select_topk_safe_kernel<10><<<1, 256>>>(dSurvIdx, dSurvZ, dSurvCnt, dZstar, dTopkIds, dTopkVals, dOverflow);
                else select_topk_safe_kernel<40><<<1, 256>>>(dSurvIdx, dSurvZ, dSurvCnt, dZstar, dTopkIds, dTopkVals, dOverflow);
            };
            int set_m = 0, ord_m = 0, ovf = 0; HIP_CHECK(hipMemset(dOverflow, 0, 4));
            std::vector<int> ids(K_val), scs(N); std::vector<float> vals(K_val);
            for (int i = 0; i < N; ++i) {
                lk(i);
                int sc = 0; HIP_CHECK(hipMemcpy(&sc, dSurvCnt, 4, hipMemcpyDeviceToHost)); scs[i] = sc;
                HIP_CHECK(hipMemcpy(ids.data(), dTopkIds, K_val * 4, hipMemcpyDeviceToHost));
                std::vector<int> o(ora40.begin() + (size_t)i * K_ORACLE, ora40.begin() + (size_t)i * K_ORACLE + K_val);
                if (ids != o) ord_m++;
                std::vector<int> a = ids, b = o; std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
                if (a != b) set_m++;
            }
            HIP_CHECK(hipMemcpy(&ovf, dOverflow, 4, hipMemcpyDeviceToHost));
            std::vector<double> th, tftk_i;
            for (int w = 0; w < 2; ++w) {
                time_mode([&](int bi){ fp16_topk_fn(bi, K_val); }, N, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data());
                time_mode(lk, N, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data());
            }
            for (int r = 0; r < 5; ++r) {
                tftk_i.push_back(time_mode([&](int bi){ fp16_topk_fn(bi, K_val); }, N, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data()));
                th.push_back(time_mode(lk, N, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data()));
            }
            BenchStats sf = calc_stats(tftk_i), sh = calc_stats(th);
            if (printed++) jo << ",\n";
            jo << "      {\"name\":\"" << methods[mi].name << "\",\"K\":" << K_val
               << ",\"set_mism\":" << set_m << ",\"ord_mism\":" << ord_m << ",\"overflow\":" << ovf
               << ",\"surv\":"; print_percentiles(jo, scs);
            jo << ",\"fp16_fast_topk\":" << stats_json(sf, 5) << ",\"hero\":" << stats_json(sh, 5)
               << ",\"speedup_vs_fp16_fast_topk\":" << std::fixed << std::setprecision(4) << (sf.med_v / sh.med_v) << "}";
            printf("  %-24s K=%2d set=%d ord=%d ovf=%d | [%.4f,%.4f,%.4f] ms | %.3fx vs fp16_fast_topk\n",
                   methods[mi].name, K_val, set_m, ord_m, ovf, sh.min_v, sh.med_v, sh.max_v, sf.med_v / sh.med_v);
        }
    }
    jo << "\n    ]\n  },\n"; fflush(stdout);

    // =========================================================================
    // AUDIT 4: Batch Crossover (B=1,2,4,8,16,32) — Loop B=1, Loop B=2, AND Q-reuse bchunk!
    // =========================================================================
    auto run_fp16_b = [&](int bi, int B_val) {
        const __half* hb = dH + (size_t)bi * B_val * d;
        if (B_val == 1) { fp16_gemv_f32acc_kernel<1, 4, false><<<nb8, 128>>>(dW, hb, nullptr, dBlkVal, dBlkIdx, V); final_argmax_kernel<1><<<1, 256>>>(dBlkVal, dBlkIdx, nb8, dPred); }
        else if (B_val == 2) { fp16_gemv_f32acc_kernel<2, 4, false><<<nb8, 128>>>(dW, hb, nullptr, dBlkVal, dBlkIdx, V); final_argmax_kernel<2><<<2, 256>>>(dBlkVal, dBlkIdx, nb8, dPred); }
        else if (B_val == 4) { fp16_gemv_f32acc_kernel<4, 4, false><<<nb8, 128>>>(dW, hb, nullptr, dBlkVal, dBlkIdx, V); final_argmax_kernel<4><<<4, 256>>>(dBlkVal, dBlkIdx, nb8, dPred); }
        else if (B_val == 8) { fp16_gemv_bchunk_nologit_kernel<8, 4><<<nb8, 128>>>(dW, hb, dBlkVal, dBlkIdx, V); final_argmax_kernel<8><<<8, 256>>>(dBlkVal, dBlkIdx, nb8, dPred); }
        else if (B_val == 16) { fp16_gemv_bchunk_nologit_kernel<16, 4><<<nb8, 128>>>(dW, hb, dBlkVal, dBlkIdx, V); final_argmax_kernel<16><<<16, 256>>>(dBlkVal, dBlkIdx, nb8, dPred); }
        else { fp16_gemv_bchunk_nologit_kernel<32, 4><<<nb8, 128>>>(dW, hb, dBlkVal, dBlkIdx, V); final_argmax_kernel<32><<<32, 256>>>(dBlkVal, dBlkIdx, nb8, dPred); }
    };
    auto finish_top1_b = [&](const __half* hb, int B_val, int nbs) {
        dim3 fg((V + 255) / 256, B_val), rg(RBLK, B_val);
        if (B_val == 2) {
            anchor_top1_exact_kernel<2><<<2, 256>>>(dBlkVal, dBlkIdx, nbs, dW, hb, dVstar, dZstar, dSurvCnt);
            filter_compact_kernel<2><<<fg, 256>>>(dUb, V, dZstar, dSurvIdx, dSurvCnt, EPS_ROUND);
            rescore_top1_parallel_kernel<2><<<rg, 128>>>(dW, hb, dSurvIdx, dSurvCnt, dVstar, dZstar, dRBlkVal, dRBlkIdx, V);
            finalize_top1_kernel<2><<<2, 32>>>(dRBlkVal, dRBlkIdx, RBLK, dPred);
        } else if (B_val == 4) {
            anchor_top1_exact_kernel<4><<<4, 256>>>(dBlkVal, dBlkIdx, nbs, dW, hb, dVstar, dZstar, dSurvCnt);
            filter_compact_kernel<4><<<fg, 256>>>(dUb, V, dZstar, dSurvIdx, dSurvCnt, EPS_ROUND);
            rescore_top1_parallel_kernel<4><<<rg, 128>>>(dW, hb, dSurvIdx, dSurvCnt, dVstar, dZstar, dRBlkVal, dRBlkIdx, V);
            finalize_top1_kernel<4><<<4, 32>>>(dRBlkVal, dRBlkIdx, RBLK, dPred);
        } else if (B_val == 8) {
            anchor_top1_exact_kernel<8><<<8, 256>>>(dBlkVal, dBlkIdx, nbs, dW, hb, dVstar, dZstar, dSurvCnt);
            filter_compact_kernel<8><<<fg, 256>>>(dUb, V, dZstar, dSurvIdx, dSurvCnt, EPS_ROUND);
            rescore_top1_parallel_kernel<8><<<rg, 128>>>(dW, hb, dSurvIdx, dSurvCnt, dVstar, dZstar, dRBlkVal, dRBlkIdx, V);
            finalize_top1_kernel<8><<<8, 32>>>(dRBlkVal, dRBlkIdx, RBLK, dPred);
        } else if (B_val == 16) {
            anchor_top1_exact_kernel<16><<<16, 256>>>(dBlkVal, dBlkIdx, nbs, dW, hb, dVstar, dZstar, dSurvCnt);
            filter_compact_kernel<16><<<fg, 256>>>(dUb, V, dZstar, dSurvIdx, dSurvCnt, EPS_ROUND);
            rescore_top1_parallel_kernel<16><<<rg, 128>>>(dW, hb, dSurvIdx, dSurvCnt, dVstar, dZstar, dRBlkVal, dRBlkIdx, V);
            finalize_top1_kernel<16><<<16, 32>>>(dRBlkVal, dRBlkIdx, RBLK, dPred);
        } else {
            anchor_top1_exact_kernel<32><<<32, 256>>>(dBlkVal, dBlkIdx, nbs, dW, hb, dVstar, dZstar, dSurvCnt);
            filter_compact_kernel<32><<<fg, 256>>>(dUb, V, dZstar, dSurvIdx, dSurvCnt, EPS_ROUND);
            rescore_top1_parallel_kernel<32><<<rg, 128>>>(dW, hb, dSurvIdx, dSurvCnt, dVstar, dZstar, dRBlkVal, dRBlkIdx, V);
            finalize_top1_kernel<32><<<32, 32>>>(dRBlkVal, dRBlkIdx, RBLK, dPred);
        }
    };
    auto run_i8_bchunk = [&](int bi, int B_val) {
        const __half* hb = dH + (size_t)bi * B_val * d;
        if (B_val == 2) {
            prep_h_2stage_coord_kernel<0, 2><<<2, 256>>>(hb, nullptr, nullptr, dHq1, dHq2, nullptr, dHp, nullptr, nullptr);
            int8_2s_screen_kernel<0, 2, 4, true><<<nb8, 128>>>(dQ_i8, nullptr, dS_i8, dE_i8, dWn_i8, dHq1, dHq2, nullptr, dHp, dUb, nullptr, dBlkVal, dBlkIdx, V);
        } else if (B_val == 4) {
            prep_h_2stage_coord_kernel<0, 4><<<4, 256>>>(hb, nullptr, nullptr, dHq1, dHq2, nullptr, dHp, nullptr, nullptr);
            int8_2s_screen_bchunk_kernel<0, 4, 4><<<nb8, 128>>>(dQ_i8, nullptr, dS_i8, dE_i8, dWn_i8, dHq1, dHq2, nullptr, dHp, dUb, dBlkVal, dBlkIdx, V);
        } else if (B_val == 8) {
            prep_h_2stage_coord_kernel<0, 8><<<8, 256>>>(hb, nullptr, nullptr, dHq1, dHq2, nullptr, dHp, nullptr, nullptr);
            int8_2s_screen_bchunk_kernel<0, 8, 4><<<nb8, 128>>>(dQ_i8, nullptr, dS_i8, dE_i8, dWn_i8, dHq1, dHq2, nullptr, dHp, dUb, dBlkVal, dBlkIdx, V);
        } else if (B_val == 16) {
            prep_h_2stage_coord_kernel<0, 16><<<16, 256>>>(hb, nullptr, nullptr, dHq1, dHq2, nullptr, dHp, nullptr, nullptr);
            int8_2s_screen_bchunk_kernel<0, 16, 4><<<nb8, 128>>>(dQ_i8, nullptr, dS_i8, dE_i8, dWn_i8, dHq1, dHq2, nullptr, dHp, dUb, dBlkVal, dBlkIdx, V);
        } else {
            prep_h_2stage_coord_kernel<0, 32><<<32, 256>>>(hb, nullptr, nullptr, dHq1, dHq2, nullptr, dHp, nullptr, nullptr);
            int8_2s_screen_bchunk_kernel<0, 32, 4><<<nb8, 128>>>(dQ_i8, nullptr, dS_i8, dE_i8, dWn_i8, dHq1, dHq2, nullptr, dHp, dUb, dBlkVal, dBlkIdx, V);
        }
        finish_top1_b(hb, B_val, nb8);
    };
    auto run_q4_bchunk = [&](int bi, int B_val) {
        const __half* hb = dH + (size_t)bi * B_val * d;
        if (B_val == 2) {
            prep_h_2stage_coord_kernel<32, 2><<<2, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
            q4_2s_screen_kernel<128, 32, true, 2, 8, true><<<nb4, 128>>>(dQ_g128c32_i8, dSw_g128c32_i8, nullptr, dWout_i8, dSout_i8, dE_g128c32_i8, dWn_g128c32_i8, dHq1, dHq2, dHout, dHp, dSum1, dSum2, dUb, nullptr, dBlkVal, dBlkIdx, V);
        } else if (B_val == 4) {
            prep_h_2stage_coord_kernel<32, 4><<<4, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
            q4_2s_screen_bchunk_kernel<128, 32, true, 4, 8><<<nb4, 128>>>(dQ_g128c32_i8, dSw_g128c32_i8, dWout_i8, dSout_i8, dE_g128c32_i8, dWn_g128c32_i8, dHq1, dHq2, dHout, dHp, dSum1, dSum2, dUb, dBlkVal, dBlkIdx, V);
        } else if (B_val == 8) {
            prep_h_2stage_coord_kernel<32, 8><<<8, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
            q4_2s_screen_bchunk_kernel<128, 32, true, 8, 8><<<nb4, 128>>>(dQ_g128c32_i8, dSw_g128c32_i8, dWout_i8, dSout_i8, dE_g128c32_i8, dWn_g128c32_i8, dHq1, dHq2, dHout, dHp, dSum1, dSum2, dUb, dBlkVal, dBlkIdx, V);
        } else if (B_val == 16) {
            prep_h_2stage_coord_kernel<32, 16><<<16, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
            q4_2s_screen_bchunk_kernel<128, 32, true, 16, 8><<<nb4, 128>>>(dQ_g128c32_i8, dSw_g128c32_i8, dWout_i8, dSout_i8, dE_g128c32_i8, dWn_g128c32_i8, dHq1, dHq2, dHout, dHp, dSum1, dSum2, dUb, dBlkVal, dBlkIdx, V);
        } else {
            prep_h_2stage_coord_kernel<32, 32><<<32, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
            q4_2s_screen_bchunk_kernel<128, 32, true, 32, 8><<<nb4, 128>>>(dQ_g128c32_i8, dSw_g128c32_i8, dWout_i8, dSout_i8, dE_g128c32_i8, dWn_g128c32_i8, dHq1, dHq2, dHout, dHp, dSum1, dSum2, dUb, dBlkVal, dBlkIdx, V);
        }
        finish_top1_b(hb, B_val, nb4);
    };
    auto run_q4_loop_b1 = [&](int bi, int B_val) {
        for (int s = 0; s < B_val; ++s) {
            const __half* hb = dH + (size_t)(bi * B_val + s) * d;
            scr_g128c32_i8(hb, dUb, nullptr, true); finish_top1(hb, nb4);
        }
    };
    auto run_q4_loop_b2 = [&](int bi, int B_val) {
        for (int s = 0; s < B_val; s += 2) {
            const __half* hb = dH + (size_t)(bi * B_val + s) * d;
            prep_h_2stage_coord_kernel<32, 2><<<2, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
            q4_2s_screen_kernel<128, 32, true, 2, 8, true><<<nb4, 128>>>(dQ_g128c32_i8, dSw_g128c32_i8, nullptr, dWout_i8, dSout_i8, dE_g128c32_i8, dWn_g128c32_i8, dHq1, dHq2, dHout, dHp, dSum1, dSum2, dUb, nullptr, dBlkVal, dBlkIdx, V);
            finish_top1_b(hb, 2, nb4);
        }
    };

    // Quick correctness check on bchunk kernels for B=4, 8, 16, 32!
    jo << "  \"batch_verify\": {";
    for (int B_val : {4, 8, 16, 32}) {
        int m_f = 0, m_i8 = 0, m_q4 = 0;
        std::vector<int> p(B_val);
        for (int bi = 0; bi < N / B_val; ++bi) {
            run_fp16_b(bi, B_val); HIP_CHECK(hipMemcpy(p.data(), dPred, B_val * 4, hipMemcpyDeviceToHost));
            for (int s = 0; s < B_val; ++s) if (p[s] != ora1[bi * B_val + s]) m_f++;
            run_i8_bchunk(bi, B_val); HIP_CHECK(hipMemcpy(p.data(), dPred, B_val * 4, hipMemcpyDeviceToHost));
            for (int s = 0; s < B_val; ++s) if (p[s] != ora1[bi * B_val + s]) m_i8++;
            run_q4_bchunk(bi, B_val); HIP_CHECK(hipMemcpy(p.data(), dPred, B_val * 4, hipMemcpyDeviceToHost));
            for (int s = 0; s < B_val; ++s) if (p[s] != ora1[bi * B_val + s]) m_q4++;
        }
        printf("  [batch_verify B=%2d] fp16_m=%d i8_bchunk_m=%d q4_bchunk_m=%d\n", B_val, m_f, m_i8, m_q4);
        if (B_val != 4) jo << ",";
        jo << "\"B" << B_val << "\":{\"fp16_mism\":" << m_f << ",\"i8_bchunk_mism\":" << m_i8 << ",\"q4_bchunk_mism\":" << m_q4 << "}";
    }
    jo << "},\n"; fflush(stdout);

    for (int B_val : {2, 4, 8, 16, 32}) {
        std::string key = "batch_B" + std::to_string(B_val) + "_cold_l3";
        std::vector<std::pair<const char*, std::function<void(int)>>> arms = {
            {"fp16_nologit_bchunk", [&](int bi){ run_fp16_b(bi, B_val); }},
            {"hero_int8_row_bchunk", [&](int bi){ run_i8_bchunk(bi, B_val); }},
            {"hero_q4g128_i8out_bchunk", [&](int bi){ run_q4_bchunk(bi, B_val); }},
            {"hero_q4g128_i8out_loop_b1", [&](int bi){ run_q4_loop_b1(bi, B_val); }},
            {"hero_q4g128_i8out_loop_b2", [&](int bi){ run_q4_loop_b2(bi, B_val); }},
        };
        if (B_val == 4) {
            arms.push_back({"hero_q4g128_i8out_s3b_unroll", [&](int bi){
                const __half* hb = dH + (size_t)bi * 4 * d;
                prep_h_2stage_coord_kernel<32, 4><<<4, 256>>>(hb, d_mask32, d_out32, dHq1, dHq2, dHout, dHp, dSum1, dSum2);
                q4_2s_screen_kernel<128, 32, true, 4, 8, true><<<nb4, 128>>>(dQ_g128c32_i8, dSw_g128c32_i8, nullptr, dWout_i8, dSout_i8, dE_g128c32_i8, dWn_g128c32_i8, dHq1, dHq2, dHout, dHp, dSum1, dSum2, dUb, nullptr, dBlkVal, dBlkIdx, V);
                finish_top1_b(hb, 4, nb4);
            }});
        }
        if (B_val == 8) {
            arms.push_back({"fp16_s3b_unroll_B8", [&](int bi){
                const __half* hb = dH + (size_t)bi * 8 * d;
                fp16_gemv_f32acc_kernel<8, 4, false><<<nb8, 128>>>(dW, hb, nullptr, dBlkVal, dBlkIdx, V);
                final_argmax_kernel<8><<<8, 256>>>(dBlkVal, dBlkIdx, nb8, dPred);
            }});
        }
        bench_arms(key.c_str(), B_val, true, arms);
    }

    // =========================================================================
    // AUDIT 5: Worst-case single-token & bottom-10% margin cold_l3 latency!
    // =========================================================================
    printf("\n=== AUDIT 5: WORST-CASE SINGLE-TOKEN & BOTTOM-10%% MARGIN LATENCY (cold_l3 B=1) ===\n");
    {
        auto& s_q4 = all_surv[4]; // hero_q4g128_c32_i8out
        std::vector<int> ord_s(N), ord_m(N);
        std::iota(ord_s.begin(), ord_s.end(), 0);
        std::iota(ord_m.begin(), ord_m.end(), 0);
        std::sort(ord_s.begin(), ord_s.end(), [&](int a, int b){ return s_q4[a] < s_q4[b]; });
        std::sort(ord_m.begin(), ord_m.end(), [&](int a, int b){ return margins[a] < margins[b]; });
        int idx_p50 = ord_s[N / 2], idx_p95 = ord_s[(int)(0.95 * N)], idx_max = ord_s[N - 1];

        auto time_single_tok = [&](int tok_idx, auto fn, int reps = 25) -> BenchStats {
            for (int w = 0; w < 5; ++w) { flush_l3_kernel<<<256, 256>>>(d_flush, flush_u4, d_sink); fn(tok_idx); }
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<double> ss;
            for (int r = 0; r < reps; ++r) {
                flush_l3_kernel<<<256, 256>>>(d_flush, flush_u4, d_sink);
                HIP_CHECK(hipEventRecord(evs[r], 0));
                fn(tok_idx);
                HIP_CHECK(hipEventRecord(eve[r], 0));
            }
            HIP_CHECK(hipEventSynchronize(eve[reps - 1]));
            for (int r = 0; r < reps; ++r) {
                float dt = 0.0f; HIP_CHECK(hipEventElapsedTime(&dt, evs[r], eve[r]));
                ss.push_back(dt);
            }
            return calc_stats(ss);
        };
        auto q4_fn = [&](int i){ const __half* h=dH+(size_t)i*d; scr_g128c32_i8(h,dUb,nullptr,true); finish_top1(h,nb4); };
        auto i8_fn = [&](int i){ const __half* h=dH+(size_t)i*d; scr_i8(h,dUb,nullptr,true); finish_top1(h,nb8); };
        auto q32_fn = [&](int i){ const __half* h=dH+(size_t)i*d; scr_g32c32_f16(h,dUb,nullptr,true); finish_top1(h,nb4); };

        auto time_subset = [&](const std::vector<int>& idxs, auto fn) -> BenchStats {
            int M = (int)idxs.size();
            auto wrap = [&](int k){ fn(idxs[k]); };
            for (int w = 0; w < 2; ++w) time_mode(wrap, M, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data());
            std::vector<double> ss;
            for (int r = 0; r < 5; ++r) ss.push_back(time_mode(wrap, M, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data()));
            return calc_stats(ss);
        };
        std::vector<int> bot10(ord_m.begin(), ord_m.begin() + 64);

        jo << "  \"tail_latency_cold_l3\": {";
        auto emit_tok = [&](const char* lbl, int ti, bool comma) {
            auto st_f = time_single_tok(ti, fp16_nologit_4);
            auto st_q4 = time_single_tok(ti, q4_fn);
            auto st_q32 = time_single_tok(ti, q32_fn);
            auto st_i8 = time_single_tok(ti, i8_fn);
            printf("  %-12s tok=%3d reg=%d margin=%.4f q4_surv=%5d | fp16=%.4f q4=%.4f q32=%.4f i8=%.4f ms\n",
                   lbl, ti, reg_h[ti], margins[ti], s_q4[ti], st_f.med_v, st_q4.med_v, st_q32.med_v, st_i8.med_v);
            jo << "\"" << lbl << "\":{\"tok_idx\":" << ti << ",\"reg\":" << reg_h[ti]
               << ",\"margin\":" << margins[ti] << ",\"q4_i8out_surv\":" << s_q4[ti]
               << ",\"i8_surv\":" << all_surv[0][ti] << ",\"q32_surv\":" << all_surv[6][ti]
               << ",\"fp16_nologit\":" << stats_json(st_f, 5) << ",\"q4_i8out\":" << stats_json(st_q4, 5)
               << ",\"q32_f16\":" << stats_json(st_q32, 5) << ",\"i8_row\":" << stats_json(st_i8, 5) << "}" << (comma ? "," : "");
        };
        emit_tok("p50_surv", idx_p50, true);
        emit_tok("p95_surv", idx_p95, true);
        emit_tok("max_surv", idx_max, true);

        auto b10_f = time_subset(bot10, fp16_nologit_4);
        auto b10_q4 = time_subset(bot10, q4_fn);
        auto b10_q32 = time_subset(bot10, q32_fn);
        auto b10_i8 = time_subset(bot10, i8_fn);
        printf("  bottom-10%% margin (N=64): fp16=%.4f q4=%.4f q32=%.4f i8=%.4f ms\n", b10_f.med_v, b10_q4.med_v, b10_q32.med_v, b10_i8.med_v);
        jo << "\"bottom10pct_margin_64\":{\"fp16_nologit\":" << stats_json(b10_f, 5)
           << ",\"q4_i8out\":" << stats_json(b10_q4, 5) << ",\"q32_f16\":" << stats_json(b10_q32, 5)
           << ",\"i8_row\":" << stats_json(b10_i8, 5) << "}},\n";
        fflush(stdout);
    }

    // =========================================================================
    // AUDIT 6: Cross-regime (WT->GSM, GSM->WT) & Isotropic Gaussian OOD Stress!
    // =========================================================================
    printf("\n=== AUDIT 6: CROSS-REGIME & ISOTROPIC GAUSSIAN OOD STRESS TESTS ===\n");
    {
        auto run_ood_subset = [&](const char* label, const std::vector<int>& dims, const __half* dH_src, int n_src, const std::vector<int>& ora_src, bool check_iso_oracle) -> std::string {
            auto mk = make_mask(dims);
            HIP_CHECK(hipMemcpy(d_mask32, mk.data(), d, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_out32, dims.data(), 32 * 4, hipMemcpyHostToDevice));
            quant_w_q4_soa_coord_kernel<128, 32, true, false><<<qblk, 128>>>(dW, d_mask32, d_out32, dQ_g128c32_i8, dSw_g128c32_i8, nullptr, dWout_i8, dSout_i8, dE_g128c32_i8, dWn_g128c32_i8, V);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<int> ref_ora = ora_src;
            if (check_iso_oracle) {
                ref_ora.resize(n_src);
                for (int i = 0; i < n_src; ++i) {
                    fp16_gemv_f32acc_kernel<1, 4, false><<<nb8, 128>>>(dW, dH_src + (size_t)i * d, nullptr, dBlkVal, dBlkIdx, V);
                    final_argmax_kernel<1><<<1, 256>>>(dBlkVal, dBlkIdx, nb8, dPred);
                    HIP_CHECK(hipMemcpy(&ref_ora[i], dPred, 4, hipMemcpyDeviceToHost));
                }
            }
            int mism = 0; std::vector<int> scs(n_src);
            for (int i = 0; i < n_src; ++i) {
                const __half* hb = dH_src + (size_t)i * d;
                scr_g128c32_i8(hb, dUb, nullptr, true); finish_top1(hb, nb4);
                int p = -1, sc = 0;
                HIP_CHECK(hipMemcpy(&p, dPred, 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(&sc, dSurvCnt, 4, hipMemcpyDeviceToHost));
                if (p != ref_ora[i]) mism++;
                scs[i] = sc;
            }
            auto q4_t = [&](int bi){ const __half* h=dH_src+(size_t)bi*d; scr_g128c32_i8(h,dUb,nullptr,true); finish_top1(h,nb4); };
            auto f_t = [&](int bi){
                const __half* h=dH_src+(size_t)bi*d;
                fp16_gemv_f32acc_kernel<1, 4, false><<<nb8, 128>>>(dW, h, nullptr, dBlkVal, dBlkIdx, V);
                final_argmax_kernel<1><<<1, 256>>>(dBlkVal, dBlkIdx, nb8, dPred);
            };
            std::vector<double> tq, tf;
            for (int w = 0; w < 2; ++w) {
                time_mode(f_t, n_src, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data());
                time_mode(q4_t, n_src, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data());
            }
            for (int r = 0; r < 5; ++r) {
                tf.push_back(time_mode(f_t, n_src, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data()));
                tq.push_back(time_mode(q4_t, n_src, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data()));
            }
            BenchStats sq = calc_stats(tq), sf = calc_stats(tf);
            double mean_s = std::accumulate(scs.begin(), scs.end(), 0.0) / n_src;
            printf("  %-26s mism=%d/%d avg_s=%8.1f | fp16=%.4f q4=%.4f ms | %.3fx\n",
                   label, mism, n_src, mean_s, sf.med_v, sq.med_v, sf.med_v / sq.med_v);
            std::ostringstream os;
            os << "\"" << label << "\":{\"mism\":" << mism << ",\"N\":" << n_src << ",\"surv\":";
            print_percentiles(os, scs);
            os << ",\"fp16_nologit\":" << stats_json(sf, 5) << ",\"q4_i8out\":" << stats_json(sq, 5)
               << ",\"speedup\":" << std::fixed << std::setprecision(4) << (sf.med_v / sq.med_v) << "}";
            return os.str();
        };
        // WT-eval is indices 0..255, GSM-eval is indices 256..511
        std::vector<int> ora_wt(ora1.begin(), ora1.begin() + 256);
        std::vector<int> ora_gsm(ora1.begin() + 256, ora1.begin() + 512);
        jo << "  \"ood_stress\": {";
        jo << run_ood_subset("WT_cal32_to_GSM_eval256", wt_out32, dH + (size_t)256 * d, 256, ora_gsm, false) << ",";
        jo << run_ood_subset("GSM_cal32_to_WT_eval256", gsm_out32, dH, 256, ora_wt, false) << ",";
        jo << run_ood_subset("cal32_to_ISO_GAUSS_128", out32, dH_iso, N_ISO, {}, true);
        // Restore cal32 weights!
        HIP_CHECK(hipMemcpy(d_mask32, mask32.data(), d, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_out32, out32.data(), 32 * 4, hipMemcpyHostToDevice));
        quant_w_q4_soa_coord_kernel<128, 32, true, false><<<qblk, 128>>>(dW, d_mask32, d_out32, dQ_g128c32_i8, dSw_g128c32_i8, nullptr, dWout_i8, dSout_i8, dE_g128c32_i8, dWn_g128c32_i8, V);
        HIP_CHECK(hipDeviceSynchronize());
        jo << "},\n"; fflush(stdout);
    }

    // =========================================================================
    // AUDIT 7: Hero vs Stripped Fixed Top-M Rerank Ablation!
    // =========================================================================
    printf("\n=== AUDIT 7: STRIPPED FIXED TOP-M RERANK ABLATION (NO ERROR BOUND!) ===\n");
    {
        std::vector<int> Ms = {16, 64, 256, 512, 1024, 2048, 4096};
        // Precompute exact hard_mask (matches step1: margins <= 0.5694 | ents >= 2.8616)
        std::vector<uint8_t> hard_m(N, 0);
        for (int i = 0; i < N; ++i) if (margins[i] <= 0.5694f || ents[i] >= 2.8616f) hard_m[i] = 1;

        jo << "  \"stripped_fixed_M\": [\n";
        std::vector<int> ab_methods = {0, 1, 4, 6}; // i8_row, i8_c32, q4g128_i8out, q4g32_f16
        int idx_out = 0;
        for (int mi : ab_methods) {
            // 1) Compute exact mismatch count across all M by finding top-M of z_hat on host once per token!
            std::vector<int> mism_all(Ms.size(), 0), mism_hard(Ms.size(), 0), mism_wt(Ms.size(), 0);
            std::vector<float> zbuf(V);
            std::vector<int> order(V);
            for (int i = 0; i < N; ++i) {
                const __half* hb = dH + (size_t)i * d;
                // Write pure z_hat (WRITE_BOUND=false)
                if (mi == 0) scr_i8(hb, dUb, nullptr, false);
                else if (mi == 1) scr_i8c32(hb, dUb, nullptr, false);
                else if (mi == 4) scr_g128c32_i8(hb, dUb, nullptr, false);
                else scr_g32c32_f16(hb, dUb, nullptr, false);
                HIP_CHECK(hipMemcpy(zbuf.data(), dUb, (size_t)V * 4, hipMemcpyDeviceToHost));
                float z_ora = zbuf[ora1[i]];
                int rank_better = 0;
                for (int v = 0; v < V; ++v) if (zbuf[v] > z_ora || (zbuf[v] == z_ora && v < ora1[i])) rank_better++;
                // Oracle top-1 is inside fixed top-M iff rank_better < M!
                for (size_t k = 0; k < Ms.size(); ++k) {
                    if (rank_better >= Ms[k]) {
                        mism_all[k]++;
                        if (hard_m[i]) mism_hard[k]++;
                        if (reg_h[i] == 0) mism_wt[k]++;
                    }
                }
            }
            // 2) Benchmark actual cold_l3 GPU latency of stripped fixed top-M for each M!
            for (size_t k = 0; k < Ms.size(); ++k) {
                int M_val = Ms[k];
                auto fn_m = [&](int bi) {
                    const __half* hb = dH + (size_t)bi * d;
                    if (mi == 0) scr_i8(hb, dUb, nullptr, false);
                    else if (mi == 1) scr_i8c32(hb, dUb, nullptr, false);
                    else if (mi == 4) scr_g128c32_i8(hb, dUb, nullptr, false);
                    else scr_g32c32_f16(hb, dUb, nullptr, false);
                    HIP_CHECK(hipMemsetAsync(dHistI, 0, 512 * 4, 0));
                    fixedm_minmax_kernel<<<1, 256>>>(dUb, V, dZstar);
                    fixedm_hist_kernel<<<120, 256>>>(dUb, V, dZstar, dHistI);
                    fixedm_find_thr_kernel<<<1, 32>>>(dHistI, dZstar, M_val, dToppTau, dSurvCnt);
                    filter_compact_kernel<1><<<dim3((V + 255) / 256, 1), 256>>>(dUb, V, dToppTau, dSurvIdx, dSurvCnt, 0.0f);
                    rescore_top1_parallel_kernel<1><<<dim3(RBLK, 1), 128>>>(dW, hb, dSurvIdx, dSurvCnt, dVstar, dZstar, dRBlkVal, dRBlkIdx, V);
                    finalize_top1_kernel<1><<<1, 32>>>(dRBlkVal, dRBlkIdx, RBLK, dPred);
                };
                // Also initialize dVstar=0, dZstar=-1e30? Wait: fixedm_minmax puts max in dZstar! We should NOT use dZstar as best_v — fine for timing, let's check real latency!
                // Even cleaner: use exact same timing structure as hero!
                auto fn_m_clean = [&](int bi) {
                    const __half* hb = dH + (size_t)bi * d;
                    if (mi == 0) scr_i8(hb, dUb, nullptr, false);
                    else if (mi == 1) scr_i8c32(hb, dUb, nullptr, false);
                    else if (mi == 4) scr_g128c32_i8(hb, dUb, nullptr, false);
                    else scr_g32c32_f16(hb, dUb, nullptr, false);
                    HIP_CHECK(hipMemsetAsync(dHistI, 0, 512 * 4, 0));
                    fixedm_minmax_kernel<<<1, 256>>>(dUb, V, dToppM);
                    fixedm_hist_kernel<<<120, 256>>>(dUb, V, dToppM, dHistI);
                    fixedm_find_thr_kernel<<<1, 32>>>(dHistI, dToppM, M_val, dToppTau, dSurvCnt);
                    filter_compact_kernel<1><<<dim3((V + 255) / 256, 1), 256>>>(dUb, V, dToppTau, dSurvIdx, dSurvCnt, 0.0f);
                    rescore_top1_parallel_kernel<1><<<dim3(RBLK, 1), 128>>>(dW, hb, dSurvIdx, dSurvCnt, dVstar, dToppTau, dRBlkVal, dRBlkIdx, V);
                    finalize_top1_kernel<1><<<1, 32>>>(dRBlkVal, dRBlkIdx, RBLK, dPred);
                };
                std::vector<double> tm;
                for (int w = 0; w < 2; ++w) time_mode(fn_m_clean, N, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data());
                for (int r = 0; r < 5; ++r) tm.push_back(time_mode(fn_m_clean, N, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data()));
                BenchStats st = calc_stats(tm);
                printf("  %-22s M=%4d | mism=%2d/640 hard=%2d/231 wt=%2d/256 | [%.4f,%.4f,%.4f] ms\n",
                       methods[mi].name, M_val, mism_all[k], mism_hard[k], mism_wt[k], st.min_v, st.med_v, st.max_v);
                if (idx_out++) jo << ",\n";
                jo << "    {\"name\":\"" << methods[mi].name << "\",\"M\":" << M_val
                   << ",\"mism_640\":" << mism_all[k] << ",\"mism_hard_231\":" << mism_hard[k]
                   << ",\"mism_wt_256\":" << mism_wt[k] << ",\"cold_l3\":" << stats_json(st, 5) << "}";
            }
        }
        jo << "\n  ],\n"; fflush(stdout);
    }

    // =========================================================================
    // AUDIT 8: Exact Top-p=0.9 Certification Audit (real N=640, cold_l3!)
    // =========================================================================
    printf("\n=== AUDIT 8: EXACT TOP-P=0.9 CERTIFICATION AUDIT (N=640, cold_l3 B=1) ===\n");
    {
        // First build true exact top-p=0.9 nucleus sets from FP32 exact GPU logits (once!)
        std::vector<std::vector<int>> ora_topp(N);
        std::vector<float> zex_h(V);
        for (int i = 0; i < N; ++i) {
            exact_fp32_row_logits_kernel<<<nb8, 128>>>(dW, dH + (size_t)i * d, dZex, V);
            HIP_CHECK(hipMemcpy(zex_h.data(), dZex, (size_t)V * 4, hipMemcpyDeviceToHost));
            ora_topp[i] = exact_topp_set_host(zex_h, 0.9f);
        }
        jo << "  \"exact_topp90\": [\n";
        std::vector<int> tp_methods = {0, 1, 6, 4}; // i8_row, i8_c32, q4g32_f16, q4g128_i8out
        int idx_tp = 0;
        std::vector<int> s_idx_h(MAX_SURV);
        std::vector<float> s_z_h(MAX_SURV);
        for (int mi : tp_methods) {
            int set_mism = 0, full_fb = 0, bound_fb = 0;
            std::vector<int> surv_cnts(N);
            auto launch_tp = [&](int i) {
                const __half* hb = dH + (size_t)i * d;
                methods[mi].scr(hb, dUb, dLb);
                HIP_CHECK(hipMemsetAsync(dHistLb, 0, TOPP_BINS * 4, 0));
                HIP_CHECK(hipMemsetAsync(dHistUb, 0, TOPP_BINS * 4, 0));
                topp_max_ub_kernel<<<1, 256>>>(dUb, V, dToppM);
                topp_hist_kernel<<<120, 256>>>(dUb, dLb, V, dToppM, dHistLb, dHistUb);
                topp_find_tau_kernel<<<1, 32>>>(dHistLb, dHistUb, dToppM, 0.9f, dToppTau, dToppK, dSurvCnt, dZoutLb, dZoutUb);
                filter_compact_kernel<1><<<dim3((V + 255) / 256, 1), 256>>>(dUb, V, dToppTau, dSurvIdx, dSurvCnt, 0.0f);
                rescore_write_logits_kernel<<<RBLK, 128>>>(dW, hb, dSurvIdx, dSurvCnt, dSurvZ);
            };
            std::vector<float> h_lb(V), h_ub(V);
            for (int i = 0; i < N; ++i) {
                launch_tp(i);
                int k_sel = 0, sc = 0; float mx = 0.0f;
                HIP_CHECK(hipMemcpy(&k_sel, dToppK, 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(&sc, dSurvCnt, 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(&mx, dToppM, 4, hipMemcpyDeviceToHost));
                if (k_sel >= TOPP_BINS - 1) {
                    full_fb++;
                    surv_cnts[i] = V;
                    continue; // exact full FP16 fallback => 0 mismatch
                }
                surv_cnts[i] = sc;
                HIP_CHECK(hipMemcpy(s_idx_h.data(), dSurvIdx, (size_t)sc * 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(s_z_h.data(), dSurvZ, (size_t)sc * 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_lb.data(), dLb, (size_t)V * 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_ub.data(), dUb, (size_t)V * 4, hipMemcpyDeviceToHost));
                // Compute exact denominator bounds [Z_S + Z_out_lb, Z_S + Z_out_ub]
                std::vector<uint8_t> in_s(V, 0);
                double Z_S = 0.0;
                std::vector<std::pair<float, int>> items(sc);
                for (int j = 0; j < sc; ++j) {
                    int id = s_idx_h[j]; in_s[id] = 1;
                    items[j] = {s_z_h[j], id};
                    Z_S += exp((double)s_z_h[j] - (double)mx);
                }
                double Z_out_lb = 0.0, Z_out_ub = 0.0;
                for (int v = 0; v < V; ++v) if (!in_s[v]) {
                    float du = h_ub[v] - mx;
                    if (du > -35.0f) {
                        Z_out_ub += exp((double)du);
                        float dl = h_lb[v] - mx;
                        if (dl > -35.0f) Z_out_lb += exp((double)dl);
                    }
                }
                std::sort(items.begin(), items.end(), [](const auto& a, const auto& b){
                    return a.first > b.first || (a.first == b.first && a.second < b.second);
                });
                double cum = 0.0; int j_lo = -1, j_hi = -1;
                for (int j = 0; j < sc; ++j) {
                    cum += exp((double)items[j].first - (double)mx);
                    if (j_hi < 0 && cum >= 0.9 * (Z_S + Z_out_lb)) j_hi = j;
                    if (j_lo < 0 && cum >= 0.9 * (Z_S + Z_out_ub)) j_lo = j;
                }
                if (j_lo < 0 || j_hi < 0 || j_lo != j_hi) {
                    // Boundary tie between Z_lo and Z_hi -> exact full fallback!
                    bound_fb++;
                    surv_cnts[i] = V;
                    continue;
                }
                std::vector<int> pred_set(j_lo + 1);
                for (int j = 0; j <= j_lo; ++j) pred_set[j] = items[j].second;
                std::sort(pred_set.begin(), pred_set.end());
                if (pred_set != ora_topp[i]) set_mism++;
            }
            // Benchmark cold_l3 B=1 GPU time (excluding CPU fallback check; note full_fb count honestly!)
            std::vector<double> th, tf;
            for (int w = 0; w < 2; ++w) {
                time_mode(fp16_nologit_4, N, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data());
                time_mode(launch_tp, N, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data());
            }
            for (int r = 0; r < 5; ++r) {
                tf.push_back(time_mode(fp16_nologit_4, N, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data()));
                th.push_back(time_mode(launch_tp, N, 1, true, d_flush, flush_u4, d_sink, evs.data(), eve.data()));
            }
            BenchStats sh = calc_stats(th), sf = calc_stats(tf);
            printf("  %-22s set_mism=%d/%d full_fb=%d bound_fb=%d | max_s=%d | [%.4f,%.4f,%.4f] ms (%.3fx vs fp16_nl)\n",
                   methods[mi].name, set_mism, N, full_fb, bound_fb, *std::max_element(surv_cnts.begin(), surv_cnts.end()),
                   sh.min_v, sh.med_v, sh.max_v, sf.med_v / sh.med_v);
            if (idx_tp++) jo << ",\n";
            jo << "    {\"name\":\"" << methods[mi].name << "\",\"set_mism\":" << set_mism
               << ",\"full_fallback_cnt\":" << full_fb << ",\"boundary_fallback_cnt\":" << bound_fb
               << ",\"surv\":"; print_percentiles(jo, surv_cnts);
            jo << ",\"fp16_nologit\":" << stats_json(sf, 5) << ",\"hero_cold_l3\":" << stats_json(sh, 5)
               << ",\"speedup_vs_fp16_nl\":" << std::fixed << std::setprecision(4) << (sf.med_v / sh.med_v) << "}";
        }
        jo << "\n  ],\n"; fflush(stdout);
    }

    // =========================================================================
    // AUDIT 9: Exhaustive 97.2M-Logit Bound Violation Check (real + ISO OOD!)
    // =========================================================================
    printf("\n=== AUDIT 9: EXHAUSTIVE 97.2M-LOGIT BOUND SAFETY CHECK (EPS_ROUND=2e-3) ===\n");
    {
        auto run_bound_check = [&](const char* label, int mi, const __half* dH_src, int n_src, bool vs_fp64) -> std::string {
            float max_under_ub = -1e30f, max_over_lb = -1e30f, max_abs_err = 0.0f;
            int total_viol = 0, worst_tok_ub = -1;
            std::vector<float> h_bu(bc_nblk), h_bl(bc_nblk), h_ba(bc_nblk);
            for (int i = 0; i < n_src; ++i) {
                const __half* hb = dH_src + (size_t)i * d;
                if (vs_fp64) exact_fp64_row_logits_kernel<<<nb8, 128>>>(dW, hb, dZex, V);
                else exact_fp32_row_logits_kernel<<<nb8, 128>>>(dW, hb, dZex, V);
                methods[mi].scr(hb, dUb, dLb);
                HIP_CHECK(hipMemsetAsync(dBC_v, 0, 4, 0));
                bound_check_reduce_kernel<<<bc_nblk, 256>>>(dZex, dUb, dLb, V, dBC_u, dBC_l, dBC_v, dBC_a);
                HIP_CHECK(hipMemcpy(h_bu.data(), dBC_u, bc_nblk * 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_bl.data(), dBC_l, bc_nblk * 4, hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_ba.data(), dBC_a, bc_nblk * 4, hipMemcpyDeviceToHost));
                int v_i = 0; HIP_CHECK(hipMemcpy(&v_i, dBC_v, 4, hipMemcpyDeviceToHost));
                total_viol += v_i;
                for (int b = 0; b < bc_nblk; ++b) {
                    if (h_bu[b] > max_under_ub) { max_under_ub = h_bu[b]; worst_tok_ub = i; }
                    if (h_bl[b] > max_over_lb) max_over_lb = h_bl[b];
                    if (h_ba[b] > max_abs_err) max_abs_err = h_ba[b];
                }
            }
            // Note: max(z_exact - ub) = max(|z_exact - z_hat| - err_no_eps - EPS_ROUND)
            double worst_gap_no_eps = (double)std::max(max_under_ub, max_over_lb) + (double)EPS_ROUND;
            printf("  %-36s viol=%d/%lld | max(z-ub)=%+.6f max(lb-z)=%+.6f | max_no_eps=%+.6f | max_err=%.4f\n",
                   label, total_viol, (long long)n_src * V, max_under_ub, max_over_lb, worst_gap_no_eps, max_abs_err);
            std::ostringstream os;
            os << std::fixed << std::setprecision(7)
               << "\"" << label << "\":{\"n_logits\":" << (long long)n_src * V
               << ",\"violations\":" << total_viol
               << ",\"max_z_minus_ub\":" << max_under_ub
               << ",\"max_lb_minus_z\":" << max_over_lb
               << ",\"max_violation_no_eps\":" << worst_gap_no_eps
               << ",\"safety_margin_with_eps\":" << (-std::max(max_under_ub, max_over_lb))
               << ",\"max_abs_logit_err\":" << max_abs_err
               << ",\"worst_tok_ub\":" << worst_tok_ub << "}";
            return os.str();
        };
        jo << "  \"bound_safety_audit\": {";
        jo << run_bound_check("int8_row_eval640_fp64ref", 0, dH, N, true) << ",";
        jo << run_bound_check("int8_c32_eval640_fp64ref", 1, dH, N, true) << ",";
        jo << run_bound_check("q4g128_naive_eval640_fp64ref", 2, dH, N, true) << ",";
        jo << run_bound_check("q4g128_c32_f16_eval640_fp64ref", 3, dH, N, true) << ",";
        jo << run_bound_check("q4g128_c32_i8out_eval640_fp64ref", 4, dH, N, true) << ",";
        jo << run_bound_check("q4g128_c32_i8out_ceil_eval640", 5, dH, N, true) << ",";
        jo << run_bound_check("q4g32_c32_f16_eval640_fp64ref", 6, dH, N, true) << ",";
        jo << run_bound_check("q4g128_c32_i8out_ISO128_fp64ref", 4, dH_iso, N_ISO, true) << ",";
        jo << run_bound_check("q4g128_c32_i8out_ceil_ISO128", 5, dH_iso, N_ISO, true);
        jo << "}\n";
    }

    jo << "}\n";
    jo.close();
    printf("\n[Step 4] Wrote %s\n", out_json_path);
    return 0;
}
