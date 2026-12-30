// step2_baselines.hip
// Hero-blind Step 2 native HIP baselines for Qwen2.5-1.5B-Instruct lm_head on AMD RX 6750 XT (gfx1031).
// All baselines use FP16 weights (NO bf16 on RDNA2) and exact FP32 accumulation (or native sdot4 int32 acc).
// Measures BOTH:
//   - cold_l3: 128 MB Infinity Cache flush (> 96 MB L3) before every batch (realistic LLM decode!)
//   - hot_l3:  back-to-back lm_head-only loop (Infinity Cache retains up to ~90 MB)
//
// Compile: hipcc -O3 -std=c++17 --offload-arch=gfx1031 --rocm-device-lib-path=<bitcode> step2_baselines.hip -o step2_baselines.exe
// Run:     step2_baselines.exe <qwen25_eval_640.bin> <out_dir> [--skip-dump]

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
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
static constexpr int N_FIXED = 640;
static constexpr int K_ORACLE = 40;

__device__ __forceinline__ int sdot4_i8(uint32_t a, uint32_t b, int acc) {
    return __builtin_amdgcn_sdot4((int)a, (int)b, acc, false);
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

__device__ __forceinline__ float halfwarp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_down(v, off, 16);
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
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

__device__ __forceinline__ uint32_t pack4_i8(int a, int b, int c, int d) {
    return ((uint32_t)(uint8_t)a) |
           ((uint32_t)(uint8_t)b << 8) |
           ((uint32_t)(uint8_t)c << 16) |
           ((uint32_t)(uint8_t)d << 24);
}

// ============================================================================
// Infinity Cache (L3, 96 MB on RX 6750 XT) flush kernel (128 MB streaming write)
// ============================================================================
// Read-only 128 MB streaming flush (> 96 MB L3 Infinity Cache, zero dirty writeback!)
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
// Offline weight quantization kernels
// ============================================================================

__global__ void quant_w_int8_per_row(
    const __half* __restrict__ W,
    int8_t* __restrict__ Q,
    float* __restrict__ S,
    int V
) {
    constexpr int D = D_FIXED;
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warps_per_block = blockDim.x >> 5;
    int row = blockIdx.x * warps_per_block + warp_in_block;
    if (row >= V) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)row * D);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        uint4 v = w_u4[lane + i * 32];
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h2[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = warp_reduce_max_f32(amax);
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) S[row] = scale;

    uint2* q_u2 = reinterpret_cast<uint2*>(Q + (size_t)row * D);
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        uint4 v = w_u4[lane + i * 32];
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]);
        float2 f3 = __half22float2(h2[3]);
        uint2 out;
        out.x = pack4_i8(clamp_i8_127(f0.x * inv_s), clamp_i8_127(f0.y * inv_s),
                         clamp_i8_127(f1.x * inv_s), clamp_i8_127(f1.y * inv_s));
        out.y = pack4_i8(clamp_i8_127(f2.x * inv_s), clamp_i8_127(f2.y * inv_s),
                         clamp_i8_127(f3.x * inv_s), clamp_i8_127(f3.y * inv_s));
        q_u2[lane + i * 32] = out;
    }
}

template <int G>
__global__ void quant_w_q4_soa(
    const __half* __restrict__ W,
    uint8_t* __restrict__ Q,
    __half* __restrict__ S,
    int V
) {
    static_assert(G == 32 || G == 128, "G must be 32 or 128");
    constexpr int D = D_FIXED;
    constexpr int NUM_G = D / G;
    constexpr int SUB32_PER_ROW = D / 32; // 48

    int tid_global = blockIdx.x * blockDim.x + threadIdx.x;
    int sub32_global = tid_global >> 2;
    int t4 = tid_global & 3;
    int row = sub32_global / SUB32_PER_ROW;
    if (row >= V) return;
    int sub32 = sub32_global - row * SUB32_PER_ROW;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)row * D);
    uint4 v = w_u4[sub32 * 4 + t4];
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);

    float wf[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(h2[j]);
        wf[2 * j] = f.x;
        wf[2 * j + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    if constexpr (G == 128) {
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    }

    float scale_f = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
    __half scale_h = __float2half(scale_f);
    float s_round = __half2float(scale_h);
    float inv_s = (s_round > 0.0f) ? (1.0f / s_round) : 0.0f;

    if constexpr (G == 32) {
        if (t4 == 0) S[(size_t)row * NUM_G + sub32] = scale_h;
    } else {
        if ((sub32 & 3) == 0 && t4 == 0) S[(size_t)row * NUM_G + (sub32 >> 2)] = scale_h;
    }

    uint32_t p0 = clamp_u4_q8(wf[0] * inv_s) |
                  (clamp_u4_q8(wf[1] * inv_s) << 8) |
                  (clamp_u4_q8(wf[2] * inv_s) << 16) |
                  (clamp_u4_q8(wf[3] * inv_s) << 24);
    uint32_t p1 = clamp_u4_q8(wf[4] * inv_s) |
                  (clamp_u4_q8(wf[5] * inv_s) << 8) |
                  (clamp_u4_q8(wf[6] * inv_s) << 16) |
                  (clamp_u4_q8(wf[7] * inv_s) << 24);

    uint32_t hi0 = __shfl_xor(p0, 2, 32);
    uint32_t hi1 = __shfl_xor(p1, 2, 32);
    if (t4 < 2) {
        uint2 out;
        out.x = p0 | (hi0 << 4);
        out.y = p1 | (hi1 << 4);
        uint2* q_u2 = reinterpret_cast<uint2*>(Q + (size_t)row * (D / 2) + sub32 * 16);
        q_u2[t4] = out;
    }
}

// ============================================================================
// Dynamic activation (H) quantization kernels (run inside timed window!)
// ============================================================================

__global__ void quant_h_int8_per_token(
    const __half* __restrict__ H,
    int8_t* __restrict__ H_q,
    float* __restrict__ S_h,
    int B
) {
    constexpr int D = D_FIXED;
    int b = blockIdx.x;
    if (b >= B) return;
    int lane = threadIdx.x;

    const uint4* h_u4 = reinterpret_cast<const uint4*>(H + (size_t)b * D);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        uint4 v = h_u4[lane + i * 32];
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h2[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = warp_reduce_max_f32(amax);
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) S_h[b] = scale;

    uint2* q_u2 = reinterpret_cast<uint2*>(H_q + (size_t)b * D);
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        uint4 v = h_u4[lane + i * 32];
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]);
        float2 f3 = __half22float2(h2[3]);
        uint2 out;
        out.x = pack4_i8(clamp_i8_127(f0.x * inv_s), clamp_i8_127(f0.y * inv_s),
                         clamp_i8_127(f1.x * inv_s), clamp_i8_127(f1.y * inv_s));
        out.y = pack4_i8(clamp_i8_127(f2.x * inv_s), clamp_i8_127(f2.y * inv_s),
                         clamp_i8_127(f3.x * inv_s), clamp_i8_127(f3.y * inv_s));
        q_u2[lane + i * 32] = out;
    }
}

__global__ void quant_h_int8_g128(
    const __half* __restrict__ H,
    int8_t* __restrict__ H_q,
    float* __restrict__ S_h,
    int32_t* __restrict__ Sum32,
    int B
) {
    constexpr int D = D_FIXED;
    constexpr int NG = D / 128; // 12
    int b = blockIdx.x;
    if (b >= B) return;
    int g = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    const __half2* h2_ptr = reinterpret_cast<const __half2*>(H + (size_t)b * D + g * 128);
    float2 f0 = __half22float2(h2_ptr[lane * 2 + 0]);
    float2 f1 = __half22float2(h2_ptr[lane * 2 + 1]);
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = warp_reduce_max_f32(amax);

    float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) S_h[(size_t)b * NG + g] = scale;

    int q0 = clamp_i8_127(f0.x * inv_s);
    int q1 = clamp_i8_127(f0.y * inv_s);
    int q2 = clamp_i8_127(f1.x * inv_s);
    int q3 = clamp_i8_127(f1.y * inv_s);

    uint32_t* q_u32 = reinterpret_cast<uint32_t*>(H_q + (size_t)b * D + g * 128);
    q_u32[lane] = pack4_i8(q0, q1, q2, q3);

    if (Sum32) {
        int s = q0 + q1 + q2 + q3;
        s += __shfl_down(s, 4, 8);
        s += __shfl_down(s, 2, 8);
        s += __shfl_down(s, 1, 8);
        if ((lane & 7) == 0) {
            Sum32[(size_t)b * (D / 32) + g * 4 + (lane >> 3)] = s;
        }
    }
}

__global__ void quant_h_int8_g32(
    const __half* __restrict__ H,
    int8_t* __restrict__ H_q,
    float* __restrict__ S_h,
    int32_t* __restrict__ Sum32,
    int B
) {
    constexpr int D = D_FIXED;
    constexpr int NG = D / 32; // 48
    int b = blockIdx.x;
    if (b >= B) return;
    int g = threadIdx.x >> 3;
    int t8 = threadIdx.x & 7;

    const __half2* h2_ptr = reinterpret_cast<const __half2*>(H + (size_t)b * D + g * 32);
    float2 f0 = __half22float2(h2_ptr[t8 * 2 + 0]);
    float2 f1 = __half22float2(h2_ptr[t8 * 2 + 1]);
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 8));

    float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (t8 == 0) S_h[(size_t)b * NG + g] = scale;

    int q0 = clamp_i8_127(f0.x * inv_s);
    int q1 = clamp_i8_127(f0.y * inv_s);
    int q2 = clamp_i8_127(f1.x * inv_s);
    int q3 = clamp_i8_127(f1.y * inv_s);

    uint32_t* q_u32 = reinterpret_cast<uint32_t*>(H_q + (size_t)b * D + g * 32);
    q_u32[t8] = pack4_i8(q0, q1, q2, q3);

    int s = q0 + q1 + q2 + q3;
    s += __shfl_down(s, 4, 8);
    s += __shfl_down(s, 2, 8);
    s += __shfl_down(s, 1, 8);
    if (t8 == 0) Sum32[(size_t)b * NG + g] = s;
}

// ============================================================================
// Argmax reduction
// ============================================================================

__global__ void final_argmax_kernel(
    const float* __restrict__ blk_val,
    const int* __restrict__ blk_idx,
    int* __restrict__ out_top1,
    int n_blocks
) {
    int b = blockIdx.x;
    const float* vals = blk_val + (size_t)b * n_blocks;
    const int* idxs = blk_idx + (size_t)b * n_blocks;

    float best_v = -1e38f;
    int best_i = 0;
    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        float v = vals[i];
        int id = idxs[i];
        if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
    }
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down(best_v, off, 32);
        int oi = __shfl_down(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        best_v = (lane < 8) ? s_val[lane] : -1e38f;
        best_i = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down(best_v, off, 32);
            int oi = __shfl_down(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) out_top1[b] = best_i;
    }
}

template <int B, int ROWS_PER_BLOCK>
__device__ __forceinline__ void block_argmax_epilogue(
    int row_in_block, int row, bool is_row_leader,
    float vals[B],
    float* __restrict__ logits,
    float* __restrict__ blk_val,
    int* __restrict__ blk_idx,
    int V, int n_blocks
) {
    __shared__ float s_rv[B][ROWS_PER_BLOCK];
    if (is_row_leader) {
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            if (logits) logits[(size_t)b * V + row] = vals[b];
            s_rv[b][row_in_block] = vals[b];
        }
    }
    __syncthreads();
    int base_row = blockIdx.x * ROWS_PER_BLOCK;
    if (threadIdx.x < B) {
        int b = threadIdx.x;
        float bv = -1e38f;
        int bi = 0;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_BLOCK; ++r) {
            int rid = base_row + r;
            if (rid < V) {
                float v = s_rv[b][r];
                if (v > bv || (v == bv && rid < bi)) { bv = v; bi = rid; }
            }
        }
        blk_val[(size_t)b * n_blocks + blockIdx.x] = bv;
        blk_idx[(size_t)b * n_blocks + blockIdx.x] = bi;
    }
}

// ============================================================================
// Baseline 1: Peak Vectorized FP16 GEMV (uint4 loads, FP32 accumulation)
// 1 wave32 per row, H cached in L1 via const uint4* (zero LDS bank conflicts!)
//Wait: compare LDS SoA vs L1 — for FP16 B=1,4,8 we got 412/405/392 GB/s!
// Let's keep the proven-peak 412 GB/s LDS kernel!
// ============================================================================

template <int B, int ROWS_PER_BLOCK>
__global__ void fp16_gemv_kernel(
    const __half* __restrict__ W,
    const __half* __restrict__ H,
    float* __restrict__ logits,
    float* __restrict__ blk_val,
    int* __restrict__ blk_idx,
    int V
) {
    constexpr int D = D_FIXED;
    constexpr int U4_PER_ROW = D / 8; // 192
    __shared__ uint4 s_h[B][U4_PER_ROW];

    const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
    constexpr int TOTAL_H_U4 = B * U4_PER_ROW;
    constexpr int THREADS = ROWS_PER_BLOCK * 32;
    for (int i = threadIdx.x; i < TOTAL_H_U4; i += THREADS) {
        int b = i / U4_PER_ROW;
        int c = i - b * U4_PER_ROW;
        s_h[b][c] = h_u4[i];
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_BLOCK + warp;

    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    if (row < V) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)row * D);
        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            int col = lane + it * 32;
            uint4 wv = w_u4[col];
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            float2 w0 = __half22float2(wh[0]);
            float2 w1 = __half22float2(wh[1]);
            float2 w2 = __half22float2(wh[2]);
            float2 w3 = __half22float2(wh[3]);
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                uint4 hv = s_h[b][col];
                const __half2* hh = reinterpret_cast<const __half2*>(&hv);
                float2 h0 = __half22float2(hh[0]);
                float2 h1 = __half22float2(hh[1]);
                float2 h2 = __half22float2(hh[2]);
                float2 h3 = __half22float2(hh[3]);
                acc[b] = fmaf(w0.x, h0.x, acc[b]);
                acc[b] = fmaf(w0.y, h0.y, acc[b]);
                acc[b] = fmaf(w1.x, h1.x, acc[b]);
                acc[b] = fmaf(w1.y, h1.y, acc[b]);
                acc[b] = fmaf(w2.x, h2.x, acc[b]);
                acc[b] = fmaf(w2.y, h2.y, acc[b]);
                acc[b] = fmaf(w3.x, h3.x, acc[b]);
                acc[b] = fmaf(w3.y, h3.y, acc[b]);
            }
        }
        #pragma unroll
        for (int b = 0; b < B; ++b) acc[b] = warp_reduce_sum_f32(acc[b]);
    }
    block_argmax_epilogue<B, ROWS_PER_BLOCK>(warp, row, (lane == 0 && row < V), acc, logits, blk_val, blk_idx, V, gridDim.x);
}

// ============================================================================
// Baseline 2A: Lossy INT8 per-row W * per-token INT8 H (native sdot4)
// Bank-conflict-free SoA LDS: s_h[it][b][word][lane] -> 0 LDS bank conflicts!
// ============================================================================

template <int B, int ROWS_PER_BLOCK>
__global__ void int8_sdot4_htok_kernel(
    const int8_t* __restrict__ Q,
    const float* __restrict__ S_w,
    const int8_t* __restrict__ H_q,
    const float* __restrict__ S_h,
    float* __restrict__ logits,
    float* __restrict__ blk_val,
    int* __restrict__ blk_idx,
    int V
) {
    constexpr int D = D_FIXED;
    constexpr int U4_PER_ROW = D / 16; // 96
    // SoA layout: consecutive lanes access consecutive 32-bit banks -> ZERO bank conflicts!
    __shared__ uint32_t s_h[3][B][4][32]; // B=8 -> 12 KB
    __shared__ float s_sh[B];

    const uint4* h_u4 = reinterpret_cast<const uint4*>(H_q);
    constexpr int TOTAL_H_U4 = B * U4_PER_ROW;
    constexpr int THREADS = ROWS_PER_BLOCK * 32;
    for (int i = threadIdx.x; i < TOTAL_H_U4; i += THREADS) {
        int b = i / U4_PER_ROW;
        int col = i - b * U4_PER_ROW;
        int it = col >> 5;
        int ln = col & 31;
        uint4 v = h_u4[i];
        s_h[it][b][0][ln] = v.x;
        s_h[it][b][1][ln] = v.y;
        s_h[it][b][2][ln] = v.z;
        s_h[it][b][3][ln] = v.w;
    }
    if (threadIdx.x < B) s_sh[threadIdx.x] = S_h[threadIdx.x];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_BLOCK + warp;

    int iacc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) iacc[b] = 0;

    if (row < V) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(Q + (size_t)row * D);
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            uint4 wv = q_u4[lane + it * 32];
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                iacc[b] = sdot4_i8(wv.x, s_h[it][b][0][lane], iacc[b]);
                iacc[b] = sdot4_i8(wv.y, s_h[it][b][1][lane], iacc[b]);
                iacc[b] = sdot4_i8(wv.z, s_h[it][b][2][lane], iacc[b]);
                iacc[b] = sdot4_i8(wv.w, s_h[it][b][3][lane], iacc[b]);
            }
        }
    }
    float facc[B];
    float sw = (row < V) ? S_w[row] : 0.0f;
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        int tot = warp_reduce_sum_i32(iacc[b]);
        facc[b] = (float)tot * (sw * s_sh[b]);
    }
    block_argmax_epilogue<B, ROWS_PER_BLOCK>(warp, row, (lane == 0 && row < V), facc, logits, blk_val, blk_idx, V, gridDim.x);
}

// ============================================================================
// Baseline 2B: Lossy INT8 per-row W * per-group G=128 INT8 H (native sdot4)
// Bank-conflict-free SoA LDS!
// ============================================================================

template <int B, int ROWS_PER_BLOCK>
__global__ void int8_sdot4_hg128_kernel(
    const int8_t* __restrict__ Q,
    const float* __restrict__ S_w,
    const int8_t* __restrict__ H_q,
    const float* __restrict__ S_h,
    float* __restrict__ logits,
    float* __restrict__ blk_val,
    int* __restrict__ blk_idx,
    int V
) {
    constexpr int D = D_FIXED;
    constexpr int U4_PER_ROW = D / 16; // 96
    constexpr int NG = D / 128;        // 12
    __shared__ uint32_t s_h[3][B][4][32];
    __shared__ float s_sh[B][NG];

    const uint4* h_u4 = reinterpret_cast<const uint4*>(H_q);
    constexpr int TOTAL_H_U4 = B * U4_PER_ROW;
    constexpr int THREADS = ROWS_PER_BLOCK * 32;
    for (int i = threadIdx.x; i < TOTAL_H_U4; i += THREADS) {
        int b = i / U4_PER_ROW;
        int col = i - b * U4_PER_ROW;
        int it = col >> 5;
        int ln = col & 31;
        uint4 v = h_u4[i];
        s_h[it][b][0][ln] = v.x;
        s_h[it][b][1][ln] = v.y;
        s_h[it][b][2][ln] = v.z;
        s_h[it][b][3][ln] = v.w;
    }
    for (int i = threadIdx.x; i < B * NG; i += THREADS) {
        int b = i / NG;
        int g = i - b * NG;
        s_sh[b][g] = S_h[i];
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_BLOCK + warp;

    float facc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) facc[b] = 0.0f;

    if (row < V) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(Q + (size_t)row * D);
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int col = lane + it * 32;
            int g = col >> 3;
            uint4 wv = q_u4[col];
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                int dot = sdot4_i8(wv.x, s_h[it][b][0][lane], 0);
                dot = sdot4_i8(wv.y, s_h[it][b][1][lane], dot);
                dot = sdot4_i8(wv.z, s_h[it][b][2][lane], dot);
                dot = sdot4_i8(wv.w, s_h[it][b][3][lane], dot);
                facc[b] = fmaf((float)dot, s_sh[b][g], facc[b]);
            }
        }
        float sw = S_w[row];
        #pragma unroll
        for (int b = 0; b < B; ++b) facc[b] = warp_reduce_sum_f32(facc[b]) * sw;
    }
    block_argmax_epilogue<B, ROWS_PER_BLOCK>(warp, row, (lane == 0 && row < V), facc, logits, blk_val, blk_idx, V, gridDim.x);
}

// ============================================================================
// Baseline 3A: Q4_0 SoA (G=32 or G=128) with exact FP16 H (dequant to FP32)
// Bank-conflict-free SoA LDS: s_h[it][b][u_sub][m][lane16] (uint32_t = half2)!
// Half-warp (16 threads) per row -> 48 uint4s / 16 = 3 exact iterations!
// ============================================================================

template <int G, int B, int ROWS_PER_BLOCK>
__global__ void q4_fp32_gemv_kernel(
    const uint8_t* __restrict__ Q,
    const __half* __restrict__ S_w,
    const __half* __restrict__ H,
    float* __restrict__ logits,
    float* __restrict__ blk_val,
    int* __restrict__ blk_idx,
    int V
) {
    static_assert(G == 32 || G == 128, "G must be 32 or 128");
    static_assert((ROWS_PER_BLOCK & 1) == 0, "ROWS_PER_BLOCK must be even");
    constexpr int D = D_FIXED;
    constexpr int SUB32 = D / 32; // 48
    constexpr int NG = D / G;
    // Each sub32 = 32 halfs = 16 half2s. SoA layout: [3 it][B][16 half2][16 lane16] = 24 KB at B=8!
    __shared__ __half2 s_h[3][B][16][16];

    const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
    constexpr int H_U4_PER_TOK = D / 8; // 192 = 48 sub32 * 4 uint4s
    constexpr int TOTAL_H_U4 = B * H_U4_PER_TOK;
    constexpr int THREADS = ROWS_PER_BLOCK * 16;
    for (int i = threadIdx.x; i < TOTAL_H_U4; i += THREADS) {
        int b = i / H_U4_PER_TOK;
        int rem = i - b * H_U4_PER_TOK;
        int sub = rem >> 2;
        int u = rem & 3; // 0..3 (each uint4 = 4 half2s)
        int it = sub >> 4;
        int ln = sub & 15;
        uint4 v = h_u4[i];
        const __half2* hh = reinterpret_cast<const __half2*>(&v);
        s_h[it][b][u * 4 + 0][ln] = hh[0];
        s_h[it][b][u * 4 + 1][ln] = hh[1];
        s_h[it][b][u * 4 + 2][ln] = hh[2];
        s_h[it][b][u * 4 + 3][ln] = hh[3];
    }
    __syncthreads();

    int row_in_blk = threadIdx.x >> 4;
    int lane16 = threadIdx.x & 15;
    int row = blockIdx.x * ROWS_PER_BLOCK + row_in_blk;

    float facc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) facc[b] = 0.0f;

    if (row < V) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(Q + (size_t)row * (D / 2));
        const __half* s_row = S_w + (size_t)row * NG;

        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int sub = lane16 + it * 16;
            uint4 qv = q_u4[sub];
            int g = (G == 32) ? sub : (sub >> 2);
            float sw = __half2float(s_row[g]);

            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                uint32_t wm = qw[m];
                float w0 = (float)((int)(wm & 0xFu) - 8);
                float w1 = (float)((int)((wm >> 8) & 0xFu) - 8);
                float w2 = (float)((int)((wm >> 16) & 0xFu) - 8);
                float w3 = (float)((int)((wm >> 24) & 0xFu) - 8);
                float w4 = (float)((int)((wm >> 4) & 0xFu) - 8);
                float w5 = (float)((int)((wm >> 12) & 0xFu) - 8);
                float w6 = (float)((int)((wm >> 20) & 0xFu) - 8);
                float w7 = (float)((int)((wm >> 28) & 0xFu) - 8);
                #pragma unroll
                for (int b = 0; b < B; ++b) {
                    float2 l0 = __half22float2(s_h[it][b][m * 2 + 0][lane16]);
                    float2 l1 = __half22float2(s_h[it][b][m * 2 + 1][lane16]);
                    float2 h0 = __half22float2(s_h[it][b][8 + m * 2 + 0][lane16]);
                    float2 h1 = __half22float2(s_h[it][b][8 + m * 2 + 1][lane16]);
                    float dot = w0 * l0.x + w1 * l0.y + w2 * l1.x + w3 * l1.y
                              + w4 * h0.x + w5 * h0.y + w6 * h1.x + w7 * h1.y;
                    facc[b] = fmaf(dot, sw, facc[b]);
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < B; ++b) facc[b] = halfwarp_reduce_sum_f32(facc[b]);
    }
    block_argmax_epilogue<B, ROWS_PER_BLOCK>(row_in_blk, row, (lane16 == 0 && row < V), facc, logits, blk_val, blk_idx, V, gridDim.x);
}

// ============================================================================
// Baseline 3B: Q4_0 SoA (G=32 or G=128) with native RDNA2 sdot4 & quantized H
// Bank-conflict-free SoA LDS: s_h[it][b][word=0..7][lane16] -> ZERO conflicts!
// ============================================================================

template <int G, int B, int ROWS_PER_BLOCK>
__global__ void q4_sdot4_gemv_kernel(
    const uint8_t* __restrict__ Q,
    const __half* __restrict__ S_w,
    const int8_t* __restrict__ H_q,
    const float* __restrict__ S_h,
    const int32_t* __restrict__ Sum32,
    float* __restrict__ logits,
    float* __restrict__ blk_val,
    int* __restrict__ blk_idx,
    int V
) {
    static_assert(G == 32 || G == 128, "G must be 32 or 128");
    static_assert((ROWS_PER_BLOCK & 1) == 0, "ROWS_PER_BLOCK must be even");
    constexpr int D = D_FIXED;
    constexpr int SUB32 = D / 32; // 48
    constexpr int NG = D / G;
    constexpr int H_U4_PER_TOK = D / 16; // 96 = 48 sub32 * 2 uint4s

    __shared__ uint32_t s_h[3][B][8][16];    // B=8 -> 12 KB, 0 bank conflicts!
    __shared__ float s_sh[B][NG];
    __shared__ int32_t s_sum[3][B][16];      // 0 bank conflicts!

    const uint4* h_u4 = reinterpret_cast<const uint4*>(H_q);
    constexpr int TOTAL_H_U4 = B * H_U4_PER_TOK;
    constexpr int THREADS = ROWS_PER_BLOCK * 16;
    for (int i = threadIdx.x; i < TOTAL_H_U4; i += THREADS) {
        int b = i / H_U4_PER_TOK;
        int rem = i - b * H_U4_PER_TOK;
        int sub = rem >> 1;
        int hi = rem & 1; // 0 (lo 16) or 1 (hi 16)
        int it = sub >> 4;
        int ln = sub & 15;
        uint4 v = h_u4[i];
        s_h[it][b][hi * 4 + 0][ln] = v.x;
        s_h[it][b][hi * 4 + 1][ln] = v.y;
        s_h[it][b][hi * 4 + 2][ln] = v.z;
        s_h[it][b][hi * 4 + 3][ln] = v.w;
    }
    for (int i = threadIdx.x; i < B * NG; i += THREADS) {
        int b = i / NG;
        int g = i - b * NG;
        s_sh[b][g] = S_h[i];
    }
    for (int i = threadIdx.x; i < B * SUB32; i += THREADS) {
        int b = i / SUB32;
        int s = i - b * SUB32;
        s_sum[s >> 4][b][s & 15] = Sum32[i];
    }
    __syncthreads();

    int row_in_blk = threadIdx.x >> 4;
    int lane16 = threadIdx.x & 15;
    int row = blockIdx.x * ROWS_PER_BLOCK + row_in_blk;

    float facc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) facc[b] = 0.0f;

    if (row < V) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(Q + (size_t)row * (D / 2));
        const __half* s_row = S_w + (size_t)row * NG;

        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int sub = lane16 + it * 16;
            uint4 qv = q_u4[sub];
            int g = (G == 32) ? sub : (sub >> 2);
            float sw = __half2float(s_row[g]);

            uint32_t lo0 = qv.x & 0x0F0F0F0Fu;
            uint32_t lo1 = qv.y & 0x0F0F0F0Fu;
            uint32_t lo2 = qv.z & 0x0F0F0F0Fu;
            uint32_t lo3 = qv.w & 0x0F0F0F0Fu;
            uint32_t hi0 = (qv.x >> 4) & 0x0F0F0F0Fu;
            uint32_t hi1 = (qv.y >> 4) & 0x0F0F0F0Fu;
            uint32_t hi2 = (qv.z >> 4) & 0x0F0F0F0Fu;
            uint32_t hi3 = (qv.w >> 4) & 0x0F0F0F0Fu;

            #pragma unroll
            for (int b = 0; b < B; ++b) {
                int dot = sdot4_i8(lo0, s_h[it][b][0][lane16], 0);
                dot = sdot4_i8(lo1, s_h[it][b][1][lane16], dot);
                dot = sdot4_i8(lo2, s_h[it][b][2][lane16], dot);
                dot = sdot4_i8(lo3, s_h[it][b][3][lane16], dot);
                dot = sdot4_i8(hi0, s_h[it][b][4][lane16], dot);
                dot = sdot4_i8(hi1, s_h[it][b][5][lane16], dot);
                dot = sdot4_i8(hi2, s_h[it][b][6][lane16], dot);
                dot = sdot4_i8(hi3, s_h[it][b][7][lane16], dot);
                dot -= 8 * s_sum[it][b][lane16];
                facc[b] = fmaf((float)dot, sw * s_sh[b][g], facc[b]);
            }
        }
        #pragma unroll
        for (int b = 0; b < B; ++b) facc[b] = halfwarp_reduce_sum_f32(facc[b]);
    }
    block_argmax_epilogue<B, ROWS_PER_BLOCK>(row_in_blk, row, (lane16 == 0 && row < V), facc, logits, blk_val, blk_idx, V, gridDim.x);
}

// ============================================================================
// Stats & Host Driver
// ============================================================================

struct BenchStats {
    std::vector<double> samples_ms_tok;
    double min_ms_tok = 0, med_ms_tok = 0, max_ms_tok = 0, spread_ms_tok = 0;
    double med_ms_batch = 0;
    double eff_weight_gbs = 0;
    double eff_rw_gbs = 0;
};

static BenchStats summarize_samples(const std::vector<double>& ms_tok_samples, int B, size_t w_bytes, size_t rw_bytes_per_batch) {
    BenchStats s;
    s.samples_ms_tok = ms_tok_samples;
    std::vector<double> sorted = ms_tok_samples;
    std::sort(sorted.begin(), sorted.end());
    s.min_ms_tok = sorted.front();
    s.med_ms_tok = sorted[sorted.size() / 2];
    s.max_ms_tok = sorted.back();
    s.spread_ms_tok = s.max_ms_tok - s.min_ms_tok;
    s.med_ms_batch = s.med_ms_tok * B;
    s.eff_weight_gbs = (double)w_bytes / (s.med_ms_batch * 1e6);
    s.eff_rw_gbs = (double)rw_bytes_per_batch / (s.med_ms_batch * 1e6);
    return s;
}

static std::string json_stats(const BenchStats& s) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(5);
    oss << "{\"samples_ms_per_tok\": [";
    for (size_t i = 0; i < s.samples_ms_tok.size(); ++i) {
        if (i) oss << ", ";
        oss << s.samples_ms_tok[i];
    }
    oss << "], \"min_ms_per_tok\": " << s.min_ms_tok
        << ", \"median_ms_per_tok\": " << s.med_ms_tok
        << ", \"max_ms_per_tok\": " << s.max_ms_tok
        << ", \"spread_ms_per_tok\": " << s.spread_ms_tok
        << ", \"median_ms_per_batch\": " << s.med_ms_batch
        << ", \"effective_weight_gbs\": " << std::setprecision(2) << s.eff_weight_gbs
        << ", \"effective_rw_gbs\": " << s.eff_rw_gbs << "}";
    return oss.str();
}

enum MethodId {
    M_FP16 = 0,
    M_I8_HTOK = 1,
    M_I8_HG128 = 2,
    M_Q4_G32_FP32 = 3,
    M_Q4_G32_SDOT4 = 4,
    M_Q4_G128_FP32 = 5,
    M_Q4_G128_SDOT4 = 6,
    NUM_METHODS = 7
};

static const char* METHOD_NAMES[NUM_METHODS] = {
    "fp16_gemv_fp32acc",
    "lossy_int8_per_row_sdot4_htok",
    "lossy_int8_per_row_sdot4_hg128",
    "lossy_q4_g32_fp32",
    "lossy_q4_g32_sdot4",
    "lossy_q4_g128_fp32",
    "lossy_q4_g128_sdot4"
};

struct DeviceBuffers {
    __half* W = nullptr;
    __half* H = nullptr;
    int8_t* Q_i8 = nullptr;
    float* S_i8 = nullptr;
    uint8_t* Q_q4_32 = nullptr;
    __half* S_q4_32 = nullptr;
    uint8_t* Q_q4_128 = nullptr;
    __half* S_q4_128 = nullptr;
    int8_t* H_q = nullptr;
    float* S_h = nullptr;
    int32_t* Sum32 = nullptr;
    float* logits = nullptr;
    float* blk_val = nullptr;
    int* blk_idx = nullptr;
    int* top1 = nullptr;
    uint4* flush_buf = nullptr;
    size_t flush_n_u4 = 0;
};

template <int B>
static void launch_method(int m, const DeviceBuffers& db, int tok_off, int V, int* d_top1_out, float* d_logits_out) {
    constexpr int D = D_FIXED;
    const __half* h_ptr = db.H + (size_t)tok_off * D;
    constexpr int RPB_W = 8;
    constexpr int RPB_Q = 16;
    int grid_w = (V + RPB_W - 1) / RPB_W;
    int grid_q = (V + RPB_Q - 1) / RPB_Q;
    int* t1 = d_top1_out ? d_top1_out : (db.top1 + tok_off);

    switch (m) {
        case M_FP16:
            fp16_gemv_kernel<B, RPB_W><<<grid_w, RPB_W * 32>>>(db.W, h_ptr, d_logits_out, db.blk_val, db.blk_idx, V);
            final_argmax_kernel<<<B, 256>>>(db.blk_val, db.blk_idx, t1, grid_w);
            break;
        case M_I8_HTOK:
            quant_h_int8_per_token<<<B, 32>>>(h_ptr, db.H_q, db.S_h, B);
            int8_sdot4_htok_kernel<B, RPB_W><<<grid_w, RPB_W * 32>>>(db.Q_i8, db.S_i8, db.H_q, db.S_h, d_logits_out, db.blk_val, db.blk_idx, V);
            final_argmax_kernel<<<B, 256>>>(db.blk_val, db.blk_idx, t1, grid_w);
            break;
        case M_I8_HG128:
            quant_h_int8_g128<<<B, 384>>>(h_ptr, db.H_q, db.S_h, nullptr, B);
            int8_sdot4_hg128_kernel<B, RPB_W><<<grid_w, RPB_W * 32>>>(db.Q_i8, db.S_i8, db.H_q, db.S_h, d_logits_out, db.blk_val, db.blk_idx, V);
            final_argmax_kernel<<<B, 256>>>(db.blk_val, db.blk_idx, t1, grid_w);
            break;
        case M_Q4_G32_FP32:
            q4_fp32_gemv_kernel<32, B, RPB_Q><<<grid_q, RPB_Q * 16>>>(db.Q_q4_32, db.S_q4_32, h_ptr, d_logits_out, db.blk_val, db.blk_idx, V);
            final_argmax_kernel<<<B, 256>>>(db.blk_val, db.blk_idx, t1, grid_q);
            break;
        case M_Q4_G32_SDOT4:
            quant_h_int8_g32<<<B, 384>>>(h_ptr, db.H_q, db.S_h, db.Sum32, B);
            q4_sdot4_gemv_kernel<32, B, RPB_Q><<<grid_q, RPB_Q * 16>>>(db.Q_q4_32, db.S_q4_32, db.H_q, db.S_h, db.Sum32, d_logits_out, db.blk_val, db.blk_idx, V);
            final_argmax_kernel<<<B, 256>>>(db.blk_val, db.blk_idx, t1, grid_q);
            break;
        case M_Q4_G128_FP32:
            q4_fp32_gemv_kernel<128, B, RPB_Q><<<grid_q, RPB_Q * 16>>>(db.Q_q4_128, db.S_q4_128, h_ptr, d_logits_out, db.blk_val, db.blk_idx, V);
            final_argmax_kernel<<<B, 256>>>(db.blk_val, db.blk_idx, t1, grid_q);
            break;
        case M_Q4_G128_SDOT4:
            quant_h_int8_g128<<<B, 384>>>(h_ptr, db.H_q, db.S_h, db.Sum32, B);
            q4_sdot4_gemv_kernel<128, B, RPB_Q><<<grid_q, RPB_Q * 16>>>(db.Q_q4_128, db.S_q4_128, db.H_q, db.S_h, db.Sum32, d_logits_out, db.blk_val, db.blk_idx, V);
            final_argmax_kernel<<<B, 256>>>(db.blk_val, db.blk_idx, t1, grid_q);
            break;
    }
}

template <int B>
static void run_bench_for_B(
    const DeviceBuffers& db, int V, int N,
    const size_t w_bytes[NUM_METHODS],
    BenchStats out_hot[NUM_METHODS],
    BenchStats out_cold[NUM_METHODS],
    int out_top1[NUM_METHODS][N_FIXED]
) {
    int n_batches = N / B;
    hipEvent_t ev_s, ev_e;
    HIP_CHECK(hipEventCreate(&ev_s));
    HIP_CHECK(hipEventCreate(&ev_e));

    // Per-batch events for cold-L3 timing (ZERO host-device syncs inside timed loop!)
    std::vector<hipEvent_t> c_s(n_batches), c_e(n_batches);
    for (int bi = 0; bi < n_batches; ++bi) {
        HIP_CHECK(hipEventCreate(&c_s[bi]));
        HIP_CHECK(hipEventCreate(&c_e[bi]));
    }

    // Warmup >= 2 full passes over all N=640 tokens
    for (int wp = 0; wp < 2; ++wp) {
        for (int m = 0; m < NUM_METHODS; ++m) {
            for (int bi = 0; bi < n_batches; ++bi) {
                launch_method<B>(m, db, bi * B, V, nullptr, db.logits);
            }
        }
    }
    HIP_CHECK(hipDeviceSynchronize());

    // 1. Hot-L3 (back-to-back) interleaved warm median-of-5
    std::vector<double> hot_samples[NUM_METHODS];
    for (int r = 0; r < 5; ++r) {
        for (int m = 0; m < NUM_METHODS; ++m) {
            HIP_CHECK(hipEventRecord(ev_s));
            for (int bi = 0; bi < n_batches; ++bi) {
                launch_method<B>(m, db, bi * B, V, nullptr, db.logits);
            }
            HIP_CHECK(hipEventRecord(ev_e));
            HIP_CHECK(hipEventSynchronize(ev_e));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev_s, ev_e));
            hot_samples[m].push_back((double)ms / (double)N);
            if (r == 0) {
                HIP_CHECK(hipMemcpy(out_top1[m], db.top1, (size_t)N * sizeof(int), hipMemcpyDeviceToHost));
            }
        }
    }

    // 2. Cold-L3 (128 MB Infinity Cache flushed before every batch!)
    // Use 160 / B? No, run ALL N=640 tokens (n_batches) for B=4,8, and 128 evenly-spaced tokens for B=1?
    // Wait: 5 * 7 * 640 * 0.3 ms = ~6.7s -> run ALL N=640 tokens for EVERY B=1,4,8! Zero subsampling!
    std::vector<double> cold_samples[NUM_METHODS];
    uint4 flush_val = make_uint4(0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u);
    for (int r = 0; r < 5; ++r) {
        flush_val.x += 1u;
        for (int m = 0; m < NUM_METHODS; ++m) {
            for (int bi = 0; bi < n_batches; ++bi) {
                flush_l3_kernel<<<256, 256>>>(db.flush_buf, db.flush_n_u4, reinterpret_cast<uint32_t*>(db.blk_idx));
                HIP_CHECK(hipEventRecord(c_s[bi]));
                launch_method<B>(m, db, bi * B, V, nullptr, db.logits);
                HIP_CHECK(hipEventRecord(c_e[bi]));
            }
            HIP_CHECK(hipEventSynchronize(c_e[n_batches - 1]));
            double tot_ms = 0.0;
            for (int bi = 0; bi < n_batches; ++bi) {
                float ms = 0.0f;
                HIP_CHECK(hipEventElapsedTime(&ms, c_s[bi], c_e[bi]));
                tot_ms += (double)ms;
            }
            cold_samples[m].push_back(tot_ms / (double)N);
        }
    }

    for (int m = 0; m < NUM_METHODS; ++m) {
        size_t rw_bytes = w_bytes[m] + (size_t)B * D_FIXED * 2 + (size_t)B * V * 4;
        out_hot[m] = summarize_samples(hot_samples[m], B, w_bytes[m], rw_bytes);
        out_cold[m] = summarize_samples(cold_samples[m], B, w_bytes[m], rw_bytes);
    }

    for (int bi = 0; bi < n_batches; ++bi) {
        HIP_CHECK(hipEventDestroy(c_s[bi]));
        HIP_CHECK(hipEventDestroy(c_e[bi]));
    }
    HIP_CHECK(hipEventDestroy(ev_s));
    HIP_CHECK(hipEventDestroy(ev_e));
}

static void write_bytes_file(const std::string& path, const std::vector<const void*>& ptrs, const std::vector<size_t>& sizes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "Failed to open %s for writing\n", path.c_str()); exit(1); }
    for (size_t i = 0; i < ptrs.size(); ++i) f.write(reinterpret_cast<const char*>(ptrs[i]), sizes[i]);
    f.close();
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <qwen25_eval_640.bin> <out_dir> [--skip-dump]\n", argv[0]);
        return 1;
    }
    std::string eval_path = argv[1];
    std::string out_dir = argv[2];
    bool skip_dump = (argc >= 4 && std::string(argv[3]) == "--skip-dump");

    std::ifstream f(eval_path, std::ios::binary);
    if (!f) { fprintf(stderr, "Failed to open %s\n", eval_path.c_str()); return 1; }
    int32_t hdr[4];
    f.read(reinterpret_cast<char*>(hdr), 16);
    int V = hdr[0], d = hdr[1], N = hdr[2], K = hdr[3];
    if (V != V_FIXED || d != D_FIXED || N != N_FIXED || K != K_ORACLE) {
        fprintf(stderr, "Unexpected header: V=%d d=%d N=%d K=%d\n", V, d, N, K);
        return 1;
    }

    size_t w_numel = (size_t)V * d;
    size_t h_numel = (size_t)N * d;
    std::vector<uint16_t> h_W(w_numel);
    std::vector<uint16_t> h_H(h_numel);
    std::vector<int32_t> h_reg(N), h_oracle_t1(N), h_oracle_t40(N * K);
    std::vector<float> h_oracle_t40_z(N * K), h_margins(N), h_ents(N);
    std::vector<int32_t> h_topp(N);

    f.read(reinterpret_cast<char*>(h_W.data()), w_numel * 2);
    f.read(reinterpret_cast<char*>(h_H.data()), h_numel * 2);
    f.read(reinterpret_cast<char*>(h_reg.data()), N * 4);
    f.read(reinterpret_cast<char*>(h_oracle_t1.data()), N * 4);
    f.read(reinterpret_cast<char*>(h_oracle_t40.data()), (size_t)N * K * 4);
    f.read(reinterpret_cast<char*>(h_oracle_t40_z.data()), (size_t)N * K * 4);
    f.read(reinterpret_cast<char*>(h_margins.data()), N * 4);
    f.read(reinterpret_cast<char*>(h_ents.data()), N * 4);
    f.read(reinterpret_cast<char*>(h_topp.data()), N * 4);
    if (!f) { fprintf(stderr, "Short read from %s\n", eval_path.c_str()); return 1; }
    f.close();

    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("[Step 2 HIP] Device: %s (%s), CUs=%d, VRAM=%.2f GB, waveSize=%d\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.totalGlobalMem / 1e9, prop.warpSize);
    printf("[Step 2 HIP] Loaded %s: V=%d d=%d N=%d K=%d\n", eval_path.c_str(), V, d, N, K);

    DeviceBuffers db;
    size_t fp16_w_bytes = w_numel * 2;
    size_t i8_q_bytes = w_numel;
    size_t i8_s_bytes = (size_t)V * 4;
    size_t q4_q_bytes = w_numel / 2;
    size_t q4_32_s_bytes = (size_t)V * (d / 32) * 2;
    size_t q4_128_s_bytes = (size_t)V * (d / 128) * 2;
    size_t flush_bytes = 128ULL * 1024 * 1024; // 128 MB > 96 MB Infinity Cache
    db.flush_n_u4 = flush_bytes / sizeof(uint4);

    HIP_CHECK(hipMalloc(&db.W, fp16_w_bytes));
    HIP_CHECK(hipMalloc(&db.H, h_numel * 2));
    HIP_CHECK(hipMalloc(&db.Q_i8, i8_q_bytes));
    HIP_CHECK(hipMalloc(&db.S_i8, i8_s_bytes));
    HIP_CHECK(hipMalloc(&db.Q_q4_32, q4_q_bytes));
    HIP_CHECK(hipMalloc(&db.S_q4_32, q4_32_s_bytes));
    HIP_CHECK(hipMalloc(&db.Q_q4_128, q4_q_bytes));
    HIP_CHECK(hipMalloc(&db.S_q4_128, q4_128_s_bytes));
    HIP_CHECK(hipMalloc(&db.flush_buf, flush_bytes));
    HIP_CHECK(hipMemset(db.flush_buf, 0x5A, flush_bytes));

    constexpr int MAX_B = 8;
    HIP_CHECK(hipMalloc(&db.H_q, (size_t)MAX_B * d));
    HIP_CHECK(hipMalloc(&db.S_h, (size_t)MAX_B * (d / 32) * 4));
    HIP_CHECK(hipMalloc(&db.Sum32, (size_t)MAX_B * (d / 32) * 4));
    HIP_CHECK(hipMalloc(&db.logits, (size_t)MAX_B * V * 4));
    int max_grid = (V + 7) / 8;
    HIP_CHECK(hipMalloc(&db.blk_val, (size_t)MAX_B * max_grid * 4));
    HIP_CHECK(hipMalloc(&db.blk_idx, (size_t)MAX_B * max_grid * 4));
    HIP_CHECK(hipMalloc(&db.top1, (size_t)N * 4));

    HIP_CHECK(hipMemcpy(db.W, h_W.data(), fp16_w_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(db.H, h_H.data(), h_numel * 2, hipMemcpyHostToDevice));

    // One-time offline quantization setup timing
    hipEvent_t qs, qe;
    HIP_CHECK(hipEventCreate(&qs));
    HIP_CHECK(hipEventCreate(&qe));
    auto time_quant = [&](auto fn) -> float {
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipEventRecord(qs));
        fn();
        HIP_CHECK(hipEventRecord(qe));
        HIP_CHECK(hipEventSynchronize(qe));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, qs, qe));
        return ms;
    };

    int grid_i8 = (V + 7) / 8;
    int threads_q4 = 256;
    int64_t total_q4_threads = (int64_t)V * (d / 32) * 4;
    int grid_q4 = (int)((total_q4_threads + threads_q4 - 1) / threads_q4);

    float setup_i8_ms = time_quant([&]() { quant_w_int8_per_row<<<grid_i8, 256>>>(db.W, db.Q_i8, db.S_i8, V); });
    float setup_q4_32_ms = time_quant([&]() { quant_w_q4_soa<32><<<grid_q4, threads_q4>>>(db.W, db.Q_q4_32, db.S_q4_32, V); });
    float setup_q4_128_ms = time_quant([&]() { quant_w_q4_soa<128><<<grid_q4, threads_q4>>>(db.W, db.Q_q4_128, db.S_q4_128, V); });
    float setup_i8_warm_ms = time_quant([&]() { quant_w_int8_per_row<<<grid_i8, 256>>>(db.W, db.Q_i8, db.S_i8, V); });
    float setup_q4_32_warm_ms = time_quant([&]() { quant_w_q4_soa<32><<<grid_q4, threads_q4>>>(db.W, db.Q_q4_32, db.S_q4_32, V); });
    float setup_q4_128_warm_ms = time_quant([&]() { quant_w_q4_soa<128><<<grid_q4, threads_q4>>>(db.W, db.Q_q4_128, db.S_q4_128, V); });
    printf("[Step 2 HIP] Quant setup (cold/warm ms): INT8=%.3f/%.3f, Q4_G32=%.3f/%.3f, Q4_G128=%.3f/%.3f\n",
           setup_i8_ms, setup_i8_warm_ms, setup_q4_32_ms, setup_q4_32_warm_ms, setup_q4_128_ms, setup_q4_128_warm_ms);

    // Verify fp16_gemv_fp32acc vs oracle
    std::vector<float> h_logits_tmp(V);
    int fp16_mism = 0;
    float fp16_max_abs_err_t40 = 0.0f, fp16_mean_abs_err_t40 = 0.0f;
    for (int i = 0; i < N; ++i) {
        launch_method<1>(M_FP16, db, i, V, nullptr, db.logits);
        HIP_CHECK(hipMemcpy(h_logits_tmp.data(), db.logits, (size_t)V * 4, hipMemcpyDeviceToHost));
        int pred = -1;
        HIP_CHECK(hipMemcpy(&pred, db.top1 + i, 4, hipMemcpyDeviceToHost));
        if (pred != h_oracle_t1[i]) fp16_mism++;
        for (int k = 0; k < K; ++k) {
            int tid = h_oracle_t40[i * K + k];
            float err = fabsf(h_logits_tmp[tid] - h_oracle_t40_z[i * K + k]);
            if (err > fp16_max_abs_err_t40) fp16_max_abs_err_t40 = err;
            fp16_mean_abs_err_t40 += err;
        }
    }
    fp16_mean_abs_err_t40 /= (float)(N * K);
    printf("[Step 2 HIP] VERIFY fp16_gemv_fp32acc vs oracle: top1_mism=%d/%d, top40_max_abs_err=%.3e, top40_mean_abs_err=%.3e\n",
           fp16_mism, N, fp16_max_abs_err_t40, fp16_mean_abs_err_t40);

    size_t w_bytes[NUM_METHODS] = {
        fp16_w_bytes,
        i8_q_bytes + i8_s_bytes,
        i8_q_bytes + i8_s_bytes,
        q4_q_bytes + q4_32_s_bytes,
        q4_q_bytes + q4_32_s_bytes,
        q4_q_bytes + q4_128_s_bytes,
        q4_q_bytes + q4_128_s_bytes
    };

    BenchStats hot_b1[NUM_METHODS], hot_b4[NUM_METHODS], hot_b8[NUM_METHODS];
    BenchStats cold_b1[NUM_METHODS], cold_b4[NUM_METHODS], cold_b8[NUM_METHODS];
    static int top1_b1[NUM_METHODS][N_FIXED], top1_b4[NUM_METHODS][N_FIXED], top1_b8[NUM_METHODS][N_FIXED];

    run_bench_for_B<1>(db, V, N, w_bytes, hot_b1, cold_b1, top1_b1);
    run_bench_for_B<4>(db, V, N, w_bytes, hot_b4, cold_b4, top1_b4);
    run_bench_for_B<8>(db, V, N, w_bytes, hot_b8, cold_b8, top1_b8);

    // FP16 B=1 no-logits-write reference (both hot & cold)
    float fp16_b1_nologit_hot_ms = 0.0f, fp16_b1_nologit_cold_ms = 0.0f;
    {
        for (int wp = 0; wp < 2; ++wp)
            for (int i = 0; i < N; ++i) launch_method<1>(M_FP16, db, i, V, nullptr, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<double> sh;
        for (int r = 0; r < 5; ++r) {
            HIP_CHECK(hipEventRecord(qs));
            for (int i = 0; i < N; ++i) launch_method<1>(M_FP16, db, i, V, nullptr, nullptr);
            HIP_CHECK(hipEventRecord(qe));
            HIP_CHECK(hipEventSynchronize(qe));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, qs, qe));
            sh.push_back((double)ms / N);
        }
        std::sort(sh.begin(), sh.end());
        fp16_b1_nologit_hot_ms = (float)sh[2];

        std::vector<hipEvent_t> cs(N), ce(N);
        for (int i = 0; i < N; ++i) { HIP_CHECK(hipEventCreate(&cs[i])); HIP_CHECK(hipEventCreate(&ce[i])); }
        std::vector<double> sc;
        uint4 fv = make_uint4(7, 8, 9, 10);
        for (int r = 0; r < 5; ++r) {
            fv.x++;
            for (int i = 0; i < N; ++i) {
                flush_l3_kernel<<<256, 256>>>(db.flush_buf, db.flush_n_u4, reinterpret_cast<uint32_t*>(db.blk_idx));
                HIP_CHECK(hipEventRecord(cs[i]));
                launch_method<1>(M_FP16, db, i, V, nullptr, nullptr);
                HIP_CHECK(hipEventRecord(ce[i]));
            }
            HIP_CHECK(hipEventSynchronize(ce[N - 1]));
            double tot = 0.0;
            for (int i = 0; i < N; ++i) { float ms = 0.0f; HIP_CHECK(hipEventElapsedTime(&ms, cs[i], ce[i])); tot += ms; }
            sc.push_back(tot / N);
        }
        std::sort(sc.begin(), sc.end());
        fp16_b1_nologit_cold_ms = (float)sc[2];
        for (int i = 0; i < N; ++i) { HIP_CHECK(hipEventDestroy(cs[i])); HIP_CHECK(hipEventDestroy(ce[i])); }
    }
    HIP_CHECK(hipEventDestroy(qs));
    HIP_CHECK(hipEventDestroy(qe));

    int oracle_mism[NUM_METHODS], b4_diff[NUM_METHODS], b8_diff[NUM_METHODS];
    printf("\n--- COLD-L3 (128 MB Infinity Cache flushed before every batch — TRUE GDDR6 decode) ---\n");
    for (int m = 0; m < NUM_METHODS; ++m) {
        oracle_mism[m] = b4_diff[m] = b8_diff[m] = 0;
        for (int i = 0; i < N; ++i) {
            if (top1_b1[m][i] != h_oracle_t1[i]) oracle_mism[m]++;
            if (top1_b4[m][i] != top1_b1[m][i]) b4_diff[m]++;
            if (top1_b8[m][i] != top1_b1[m][i]) b8_diff[m]++;
        }
        printf("  %-32s B1=%.4f ms/t (%.1f GB/s)  B4=%.4f ms/t (%.1f GB/s)  B8=%.4f ms/t (%.1f GB/s)  mism=%d/640 (b4d=%d b8d=%d)\n",
               METHOD_NAMES[m],
               cold_b1[m].med_ms_tok, cold_b1[m].eff_weight_gbs,
               cold_b4[m].med_ms_tok, cold_b4[m].eff_weight_gbs,
               cold_b8[m].med_ms_tok, cold_b8[m].eff_weight_gbs,
               oracle_mism[m], b4_diff[m], b8_diff[m]);
    }
    printf("  [Ref] fp16_gemv_fp32acc B=1 no-logits-write COLD: %.4f ms/t (%.1f GB/s)\n",
           fp16_b1_nologit_cold_ms, (double)fp16_w_bytes / (fp16_b1_nologit_cold_ms * 1e6));

    printf("\n--- HOT-L3 (back-to-back lm_head-only loop — Infinity Cache warm) ---\n");
    for (int m = 0; m < NUM_METHODS; ++m) {
        printf("  %-32s B1=%.4f ms/t (%.1f GB/s)  B4=%.4f ms/t (%.1f GB/s)  B8=%.4f ms/t (%.1f GB/s)\n",
               METHOD_NAMES[m],
               hot_b1[m].med_ms_tok, hot_b1[m].eff_weight_gbs,
               hot_b4[m].med_ms_tok, hot_b4[m].eff_weight_gbs,
               hot_b8[m].med_ms_tok, hot_b8[m].eff_weight_gbs);
    }
    printf("  [Ref] fp16_gemv_fp32acc B=1 no-logits-write HOT : %.4f ms/t (%.1f GB/s)\n",
           fp16_b1_nologit_hot_ms, (double)fp16_w_bytes / (fp16_b1_nologit_hot_ms * 1e6));

    // Save top1 predictions from actual HIP kernels
    {
        std::string p_t1 = out_dir + "/step2_pred_top1.bin";
        std::ofstream tf(p_t1, std::ios::binary);
        int32_t thdr[2] = {NUM_METHODS, N};
        tf.write(reinterpret_cast<const char*>(thdr), 8);
        for (int m = 0; m < NUM_METHODS; ++m) tf.write(reinterpret_cast<const char*>(top1_b1[m]), (size_t)N * 4);
        tf.close();
    }

    if (!skip_dump) {
        int8_t *d_hq_tok, *d_hq_g128, *d_hq_g32;
        float *d_sh_tok, *d_sh_g128, *d_sh_g32;
        int32_t *d_sum_g128, *d_sum_g32;
        HIP_CHECK(hipMalloc(&d_hq_tok, h_numel));
        HIP_CHECK(hipMalloc(&d_hq_g128, h_numel));
        HIP_CHECK(hipMalloc(&d_hq_g32, h_numel));
        HIP_CHECK(hipMalloc(&d_sh_tok, (size_t)N * 4));
        HIP_CHECK(hipMalloc(&d_sh_g128, (size_t)N * (d / 128) * 4));
        HIP_CHECK(hipMalloc(&d_sh_g32, (size_t)N * (d / 32) * 4));
        HIP_CHECK(hipMalloc(&d_sum_g128, (size_t)N * (d / 32) * 4));
        HIP_CHECK(hipMalloc(&d_sum_g32, (size_t)N * (d / 32) * 4));

        quant_h_int8_per_token<<<N, 32>>>(db.H, d_hq_tok, d_sh_tok, N);
        quant_h_int8_g128<<<N, 384>>>(db.H, d_hq_g128, d_sh_g128, d_sum_g128, N);
        quant_h_int8_g32<<<N, 384>>>(db.H, d_hq_g32, d_sh_g32, d_sum_g32, N);
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<uint8_t> h_qi8(i8_q_bytes), h_qq4(q4_q_bytes);
        std::vector<float> h_si8(V);
        std::vector<uint16_t> h_sq4_32((size_t)V * (d / 32)), h_sq4_128((size_t)V * (d / 128));
        std::vector<int8_t> h_hqt(h_numel), h_hq128(h_numel), h_hq32(h_numel);
        std::vector<float> h_sht(N), h_sh128((size_t)N * (d / 128)), h_sh32((size_t)N * (d / 32));
        std::vector<int32_t> h_sum128((size_t)N * (d / 32)), h_sum32((size_t)N * (d / 32));

        HIP_CHECK(hipMemcpy(h_qi8.data(), db.Q_i8, i8_q_bytes, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_si8.data(), db.S_i8, i8_s_bytes, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_hqt.data(), d_hq_tok, h_numel, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_sht.data(), d_sh_tok, (size_t)N * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_hq128.data(), d_hq_g128, h_numel, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_sh128.data(), d_sh_g128, (size_t)N * (d / 128) * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_sum128.data(), d_sum_g128, (size_t)N * (d / 32) * 4, hipMemcpyDeviceToHost));
        write_bytes_file(out_dir + "/step2_dump_i8.bin",
            {h_qi8.data(), h_si8.data(), h_hqt.data(), h_sht.data(), h_hq128.data(), h_sh128.data()},
            {i8_q_bytes, i8_s_bytes, h_numel, (size_t)N * 4, h_numel, (size_t)N * (d / 128) * 4});

        HIP_CHECK(hipMemcpy(h_qq4.data(), db.Q_q4_32, q4_q_bytes, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_sq4_32.data(), db.S_q4_32, q4_32_s_bytes, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_hq32.data(), d_hq_g32, h_numel, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_sh32.data(), d_sh_g32, (size_t)N * (d / 32) * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_sum32.data(), d_sum_g32, (size_t)N * (d / 32) * 4, hipMemcpyDeviceToHost));
        write_bytes_file(out_dir + "/step2_dump_q4_g32.bin",
            {h_qq4.data(), h_sq4_32.data(), h_hq32.data(), h_sh32.data(), h_sum32.data()},
            {q4_q_bytes, q4_32_s_bytes, h_numel, (size_t)N * (d / 32) * 4, (size_t)N * (d / 32) * 4});

        HIP_CHECK(hipMemcpy(h_qq4.data(), db.Q_q4_128, q4_q_bytes, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_sq4_128.data(), db.S_q4_128, q4_128_s_bytes, hipMemcpyDeviceToHost));
        write_bytes_file(out_dir + "/step2_dump_q4_g128.bin",
            {h_qq4.data(), h_sq4_128.data(), h_hq128.data(), h_sh128.data(), h_sum128.data()},
            {q4_q_bytes, q4_128_s_bytes, h_numel, (size_t)N * (d / 128) * 4, (size_t)N * (d / 32) * 4});

        HIP_CHECK(hipFree(d_hq_tok)); HIP_CHECK(hipFree(d_hq_g128)); HIP_CHECK(hipFree(d_hq_g32));
        HIP_CHECK(hipFree(d_sh_tok)); HIP_CHECK(hipFree(d_sh_g128)); HIP_CHECK(hipFree(d_sh_g32));
        HIP_CHECK(hipFree(d_sum_g128)); HIP_CHECK(hipFree(d_sum_g32));
        printf("[Step 2 HIP] Dumped exact quantized buffers to %s/step2_dump_*.bin\n", out_dir.c_str());
    }

    // Save timing JSON
    std::string json_path = out_dir + "/step2_timing.json";
    std::ofstream jf(json_path);
    jf << "{\n";
    jf << "  \"device\": \"" << prop.name << "\",\n";
    jf << "  \"arch\": \"" << prop.gcnArchName << "\",\n";
    jf << "  \"V\": " << V << ", \"d\": " << d << ", \"N\": " << N << ",\n";
    jf << "  \"l3_flush_bytes\": " << flush_bytes << ",\n";
    jf << "  \"fp16_verify\": {\"top1_mismatches\": " << fp16_mism
       << ", \"top40_max_abs_err\": " << std::scientific << fp16_max_abs_err_t40
       << ", \"top40_mean_abs_err\": " << fp16_mean_abs_err_t40 << std::fixed << "},\n";
    jf << "  \"fp16_b1_nologit_hot_ms_per_tok\": " << std::setprecision(5) << fp16_b1_nologit_hot_ms << ",\n";
    jf << "  \"fp16_b1_nologit_cold_ms_per_tok\": " << std::setprecision(5) << fp16_b1_nologit_cold_ms << ",\n";
    jf << "  \"setup_quant_ms\": {\n"
       << "    \"int8_per_row_cold\": " << setup_i8_ms << ", \"int8_per_row_warm\": " << setup_i8_warm_ms << ",\n"
       << "    \"q4_g32_cold\": " << setup_q4_32_ms << ", \"q4_g32_warm\": " << setup_q4_32_warm_ms << ",\n"
       << "    \"q4_g128_cold\": " << setup_q4_128_ms << ", \"q4_g128_warm\": " << setup_q4_128_warm_ms << "\n  },\n";
    jf << "  \"vram_bytes\": {\n"
       << "    \"fp16\": " << fp16_w_bytes << ",\n"
       << "    \"int8_per_row\": " << (i8_q_bytes + i8_s_bytes) << ",\n"
       << "    \"int8_per_row_q\": " << i8_q_bytes << ", \"int8_per_row_scales\": " << i8_s_bytes << ",\n"
       << "    \"q4_g32\": " << (q4_q_bytes + q4_32_s_bytes) << ",\n"
       << "    \"q4_g32_q\": " << q4_q_bytes << ", \"q4_g32_scales\": " << q4_32_s_bytes << ",\n"
       << "    \"q4_g128\": " << (q4_q_bytes + q4_128_s_bytes) << ",\n"
       << "    \"q4_g128_q\": " << q4_q_bytes << ", \"q4_g128_scales\": " << q4_128_s_bytes << "\n  },\n";
    jf << "  \"methods\": {\n";
    for (int m = 0; m < NUM_METHODS; ++m) {
        jf << "    \"" << METHOD_NAMES[m] << "\": {\n";
        jf << "      \"vram_bytes\": " << w_bytes[m] << ",\n";
        jf << "      \"oracle_mism_b1\": " << oracle_mism[m] << ",\n";
        jf << "      \"b4_vs_b1_top1_diff\": " << b4_diff[m] << ",\n";
        jf << "      \"b8_vs_b1_top1_diff\": " << b8_diff[m] << ",\n";
        jf << "      \"cold_l3\": {\"B1\": " << json_stats(cold_b1[m]) << ", \"B4\": " << json_stats(cold_b4[m]) << ", \"B8\": " << json_stats(cold_b8[m]) << "},\n";
        jf << "      \"hot_l3\":  {\"B1\": " << json_stats(hot_b1[m]) << ", \"B4\": " << json_stats(hot_b4[m]) << ", \"B8\": " << json_stats(hot_b8[m]) << "}\n";
        jf << "    }" << (m + 1 < NUM_METHODS ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    jf.close();

    HIP_CHECK(hipFree(db.W)); HIP_CHECK(hipFree(db.H));
    HIP_CHECK(hipFree(db.Q_i8)); HIP_CHECK(hipFree(db.S_i8));
    HIP_CHECK(hipFree(db.Q_q4_32)); HIP_CHECK(hipFree(db.S_q4_32));
    HIP_CHECK(hipFree(db.Q_q4_128)); HIP_CHECK(hipFree(db.S_q4_128));
    HIP_CHECK(hipFree(db.H_q)); HIP_CHECK(hipFree(db.S_h)); HIP_CHECK(hipFree(db.Sum32));
    HIP_CHECK(hipFree(db.logits)); HIP_CHECK(hipFree(db.blk_val)); HIP_CHECK(hipFree(db.blk_idx));
    HIP_CHECK(hipFree(db.top1)); HIP_CHECK(hipFree(db.flush_buf));
    printf("[Step 2 HIP] Done. Saved %s\n", json_path.c_str());
    return 0;
}
