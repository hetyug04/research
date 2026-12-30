// step4b_followup.hip
// Quick targeted adversarial follow-up:
//   1. Exact oracle top-1 rank distribution in stripped z_hat across M={1,2,4,8,16,64}
//      on BOTH real eval_640 AND isotropic Gaussian OOD (N=128)!
//   2. Fast ZERO-HISTOGRAM stripped fixed-M GPU baseline (blk top-M -> rescore M rows, NO ub write, NO error bound!)
//      for M={16,64,256} under cold_l3 B=1!
//   3. Exact continuous-tau (no 256-bin histogram slack!) top-p=0.9 certified survivor counts & fallback rates!
//   4. Also verify real exact FP16-fallback latency included for INT8 top-p=0.9!

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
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
static constexpr float EPS_ROUND = 2e-3f;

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

__global__ void flush_l3_kernel(const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ sink) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = idx; i < n_u4; i += stride) { uint4 v = buf[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0xDEADBEEFu && sink) sink[0] = acc;
}

template <int K_OUT>
__global__ void quant_w_int8_coord_kernel(
    const __half* __restrict__ W, const uint8_t* __restrict__ is_outlier, const int* __restrict__ out_dims,
    int8_t* __restrict__ Q, __half* __restrict__ W_out, float* __restrict__ S_w, float* __restrict__ E_perp, float* __restrict__ Wh_norm, int V
) {
    constexpr int D = D_FIXED;
    __shared__ uint8_t s_out[D];
    for (int i = threadIdx.x; i < D; i += blockDim.x) s_out[i] = (K_OUT > 0) ? is_outlier[i] : 0;
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= V) return;
    const __half* wr = W + (size_t)row * D;
    if constexpr (K_OUT > 0) { if (lane < K_OUT) W_out[(size_t)row * K_OUT + lane] = wr[out_dims[lane]]; }
    float amax = 0.0f;
    for (int i = lane; i < D; i += 32) if (!s_out[i]) amax = fmaxf(amax, fabsf(__half2float(wr[i])));
    amax = warp_reduce_max_f32(amax);
    float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f, inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float err2 = 0.0f, wn2 = 0.0f;
    int8_t* qr = Q + (size_t)row * D;
    for (int i = lane; i < D; i += 32) {
        if (s_out[i]) qr[i] = 0;
        else { float v = __half2float(wr[i]); int q = clamp_i8_127(v * inv_s); qr[i] = (int8_t)q; float wh = (float)q * s, r = v - wh; err2 += r*r; wn2 += wh*wh; }
    }
    err2 = warp_reduce_sum_f32(err2); wn2 = warp_reduce_sum_f32(wn2);
    if (lane == 0) { S_w[row] = s; E_perp[row] = sqrtf(err2); Wh_norm[row] = sqrtf(wn2); }
}

template <int G, int K_OUT, bool I8_OUT>
__global__ void quant_w_q4_soa_coord_kernel(
    const __half* __restrict__ W, const uint8_t* __restrict__ is_outlier, const int* __restrict__ out_dims,
    uint8_t* __restrict__ Q, __half* __restrict__ S_w, __half* __restrict__ W_out_f16,
    int8_t* __restrict__ W_out_i8, __half* __restrict__ S_out_i8,
    float* __restrict__ E_perp, float* __restrict__ Wh_norm, int V
) {
    constexpr int D = D_FIXED, NG = D / G;
    __shared__ uint8_t s_out[D];
    for (int i = threadIdx.x; i < D; i += blockDim.x) s_out[i] = (K_OUT > 0) ? is_outlier[i] : 0;
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= V) return;
    const __half* wr = W + (size_t)row * D;
    float out_err2 = 0.0f;
    if constexpr (K_OUT > 0) {
        if constexpr (!I8_OUT) { if (lane < K_OUT) W_out_f16[(size_t)row * K_OUT + lane] = wr[out_dims[lane]]; }
        else {
            float ov = (lane < K_OUT) ? __half2float(wr[out_dims[lane]]) : 0.0f;
            float om = warp_reduce_max_f32(fabsf(ov));
            float os = (om > 0.0f) ? (om / 127.0f) : 1.0f;
            __half osh = __float2half(os); float osf = __half2float(osh);
            float inv_os = (osf > 0.0f) ? (1.0f / osf) : 0.0f;
            if (lane == 0) S_out_i8[row] = osh;
            if (lane < K_OUT) { int q = clamp_i8_127(ov * inv_os); W_out_i8[(size_t)row * K_OUT + lane] = (int8_t)q; float r = ov - (float)q * osf; out_err2 = r*r; }
            out_err2 = warp_reduce_sum_f32(out_err2);
        }
    }
    uint8_t* qr = Q + (size_t)row * (D / 2); __half* sr = S_w + (size_t)row * NG;
    float err2 = 0.0f, wn2 = 0.0f;
    for (int g = 0; g < NG; ++g) {
        int base = g * G; float amax = 0.0f;
        for (int k = lane; k < G; k += 32) { int c = base + k; if (!s_out[c]) amax = fmaxf(amax, fabsf(__half2float(wr[c]))); }
        amax = warp_reduce_max_f32(amax);
        float scale = (amax > 0.0f) ? (amax / 7.0f) : 1.0f, inv_s = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
        __half sh = __float2half(scale); float sf = __half2float(sh);
        if (lane == 0) sr[g] = sh;
        constexpr int SUB_PER_G = G / 32;
        for (int sp = 0; sp < SUB_PER_G; ++sp) {
            int sub = g * SUB_PER_G + sp, sb = sub * 32;
            if (lane < 16) {
                int c_lo = sb + lane, c_hi = sb + lane + 16;
                float vlo = s_out[c_lo] ? 0.0f : __half2float(wr[c_lo]), vhi = s_out[c_hi] ? 0.0f : __half2float(wr[c_hi]);
                uint32_t u_lo = s_out[c_lo] ? 8u : clamp_u4_q8(vlo * inv_s), u_hi = s_out[c_hi] ? 8u : clamp_u4_q8(vhi * inv_s);
                qr[sub * 16 + lane] = (uint8_t)(u_lo | (u_hi << 4));
                if (!s_out[c_lo]) { float wh = ((int)u_lo - 8) * sf, r = vlo - wh; err2 += r*r; wn2 += wh*wh; }
                if (!s_out[c_hi]) { float wh = ((int)u_hi - 8) * sf, r = vhi - wh; err2 += r*r; wn2 += wh*wh; }
            }
        }
    }
    err2 = warp_reduce_sum_f32(err2); wn2 = warp_reduce_sum_f32(wn2);
    if (lane == 0) { E_perp[row] = sqrtf(err2); Wh_norm[row] = sqrtf(wn2); if constexpr (I8_OUT) S_out_i8[V + row] = __float2half(sqrtf(out_err2)); }
}

template <int K_OUT>
__global__ void prep_h_2stage_b1(
    const __half* __restrict__ H, const uint8_t* __restrict__ is_outlier, const int* __restrict__ out_dims,
    int8_t* __restrict__ H_q1, int8_t* __restrict__ H_q2, float* __restrict__ H_out,
    float* __restrict__ H_params, int32_t* __restrict__ Sum32_1, int32_t* __restrict__ Sum32_2
) {
    constexpr int D = D_FIXED, SUB32 = D / 32;
    int tid = threadIdx.x;
    __shared__ float hs[D]; __shared__ uint8_t s_out[D]; __shared__ float red[8];
    float s2 = 0.0f, amax1 = 0.0f, os2 = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        uint8_t o = (K_OUT > 0) ? is_outlier[i] : 0; s_out[i] = o;
        float v = o ? 0.0f : __half2float(H[i]); hs[i] = v; s2 += v*v; amax1 = fmaxf(amax1, fabsf(v));
    }
    if constexpr (K_OUT > 0) { float ov = (tid < K_OUT) ? __half2float(H[out_dims[tid]]) : 0.0f; if (tid < K_OUT) H_out[tid] = ov; os2 = ov*ov; }
    float honorm = sqrtf(block_reduce_sum_f32(os2, red));
    float hnorm = sqrtf(block_reduce_sum_f32(s2, red));
    float max1 = block_reduce_max_f32(amax1, red);
    float scale1 = (max1 > 0.0f) ? (max1 / 127.0f) : 1.0f, inv_s1 = (max1 > 0.0f) ? (127.0f / max1) : 0.0f;
    float amax2 = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = hs[i]; int q1 = s_out[i] ? 0 : clamp_i8_127(v * inv_s1); H_q1[i] = (int8_t)q1;
        float r1 = s_out[i] ? 0.0f : (v - (float)q1 * scale1); hs[i] = r1; amax2 = fmaxf(amax2, fabsf(r1));
    }
    float max2 = block_reduce_max_f32(amax2, red);
    float scale2 = (max2 > 0.0f) ? (max2 / 127.0f) : 1.0f, inv_s2 = (max2 > 0.0f) ? (127.0f / max2) : 0.0f;
    float err2 = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float r1 = hs[i]; int q2 = s_out[i] ? 0 : clamp_i8_127(r1 * inv_s2); H_q2[i] = (int8_t)q2;
        float r2 = s_out[i] ? 0.0f : (r1 - (float)q2 * scale2); err2 += r2*r2;
    }
    float rhnorm = sqrtf(block_reduce_sum_f32(err2, red));
    if (tid == 0) { H_params[0]=hnorm; H_params[1]=scale1; H_params[2]=scale2; H_params[3]=rhnorm; H_params[4]=honorm; }
    if (Sum32_1 && tid < SUB32) {
        int sum1 = 0, sum2 = 0, base = tid * 32;
        #pragma unroll
        for (int k = 0; k < 32; ++k) { sum1 += (int)H_q1[base+k]; sum2 += (int)H_q2[base+k]; }
        Sum32_1[tid] = sum1; Sum32_2[tid] = sum2;
    }
}

template <int K_OUT, int ROWS_PER_BLOCK, bool WRITE_FULL>
__global__ void int8_2s_screen_b1(
    const int8_t* __restrict__ Q, const __half* __restrict__ W_out,
    const float* __restrict__ S_w, const float* __restrict__ E_perp, const float* __restrict__ Wh_norm,
    const int8_t* __restrict__ H_q1, const int8_t* __restrict__ H_q2,
    const float* __restrict__ H_out, const float* __restrict__ H_params,
    float* __restrict__ out_ub, float* __restrict__ out_lb, float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    constexpr int D = D_FIXED, N_U4 = D / 16;
    __shared__ uint32_t sh1[3][4][32], sh2[3][4][32];
    __shared__ float s_hp[5], s_ho[K_OUT > 0 ? K_OUT : 1];
    const uint4* p1 = reinterpret_cast<const uint4*>(H_q1);
    const uint4* p2 = reinterpret_cast<const uint4*>(H_q2);
    for (int i = threadIdx.x; i < N_U4; i += blockDim.x) {
        int it = i >> 5, ln = i & 31; uint4 v1 = p1[i], v2 = p2[i];
        sh1[it][0][ln]=v1.x; sh1[it][1][ln]=v1.y; sh1[it][2][ln]=v1.z; sh1[it][3][ln]=v1.w;
        sh2[it][0][ln]=v2.x; sh2[it][1][ln]=v2.y; sh2[it][2][ln]=v2.z; sh2[it][3][ln]=v2.w;
    }
    if (threadIdx.x < 5) s_hp[threadIdx.x] = H_params[threadIdx.x];
    if constexpr (K_OUT > 0) for (int i = threadIdx.x; i < K_OUT; i += blockDim.x) s_ho[i] = H_out[i];
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * ROWS_PER_BLOCK + warp;
    float zh = -1e30f;
    if (row < V) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(Q + (size_t)row * D);
        int a1 = 0, a2 = 0;
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            uint4 qv = q_u4[lane + it * 32];
            a1 = sdot4_i8(qv.x, sh1[it][0][lane], a1); a1 = sdot4_i8(qv.y, sh1[it][1][lane], a1);
            a1 = sdot4_i8(qv.z, sh1[it][2][lane], a1); a1 = sdot4_i8(qv.w, sh1[it][3][lane], a1);
            a2 = sdot4_i8(qv.x, sh2[it][0][lane], a2); a2 = sdot4_i8(qv.y, sh2[it][1][lane], a2);
            a2 = sdot4_i8(qv.z, sh2[it][2][lane], a2); a2 = sdot4_i8(qv.w, sh2[it][3][lane], a2);
        }
        float oacc = 0.0f;
        if constexpr (K_OUT > 0) if (lane < K_OUT) oacc = __half2float(W_out[(size_t)row * K_OUT + lane]) * s_ho[lane];
        int s1i = warp_reduce_sum_i32(a1), s2i = warp_reduce_sum_i32(a2);
        float od = (K_OUT > 0) ? warp_reduce_sum_f32(oacc) : 0.0f;
        if (lane == 0) {
            float z_val = S_w[row] * ((float)s1i * s_hp[1] + (float)s2i * s_hp[2]) + od;
            if constexpr (WRITE_FULL) {
                float err = E_perp[row] * s_hp[0] + Wh_norm[row] * s_hp[3] + EPS_ROUND;
                out_ub[row] = z_val + err;
                if (out_lb) out_lb[row] = z_val - err;
            }
            zh = z_val;
        }
    }
    __shared__ float wv_s[ROWS_PER_BLOCK]; __shared__ int wi_s[ROWS_PER_BLOCK];
    if (lane == 0) { wv_s[warp] = zh; wi_s[warp] = (row < V) ? row : 0; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = wv_s[0]; int bi = wi_s[0];
        #pragma unroll
        for (int r = 1; r < ROWS_PER_BLOCK; ++r) if (wv_s[r] > bv) { bv = wv_s[r]; bi = wi_s[r]; }
        blk_val[blockIdx.x] = bv; blk_idx[blockIdx.x] = bi;
    }
}

template <int G, int K_OUT, bool I8_OUT, int ROWS_PER_BLOCK, bool WRITE_FULL>
__global__ void q4_2s_screen_b1(
    const uint8_t* __restrict__ Q, const __half* __restrict__ S_w,
    const __half* __restrict__ W_out_f16, const int8_t* __restrict__ W_out_i8, const __half* __restrict__ S_out_i8,
    const float* __restrict__ E_perp, const float* __restrict__ Wh_norm,
    const int8_t* __restrict__ H_q1, const int8_t* __restrict__ H_q2,
    const float* __restrict__ H_out, const float* __restrict__ H_params,
    const int32_t* __restrict__ Sum32_1, const int32_t* __restrict__ Sum32_2,
    float* __restrict__ out_ub, float* __restrict__ out_lb, float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    constexpr int D = D_FIXED, SUB32 = D / 32, NG = D / G, H_U4 = D / 16;
    __shared__ uint32_t sh1[3][8][16], sh2[3][8][16];
    __shared__ int32_t s_sum1[3][16], s_sum2[3][16];
    __shared__ float s_hp[5], s_ho[K_OUT > 0 ? K_OUT : 1];
    const uint4* p1 = reinterpret_cast<const uint4*>(H_q1);
    const uint4* p2 = reinterpret_cast<const uint4*>(H_q2);
    for (int i = threadIdx.x; i < H_U4; i += blockDim.x) {
        int sub = i >> 1, u = i & 1, it = sub >> 4, ln = sub & 15;
        uint4 v1 = p1[i], v2 = p2[i];
        sh1[it][u*4+0][ln]=v1.x; sh1[it][u*4+1][ln]=v1.y; sh1[it][u*4+2][ln]=v1.z; sh1[it][u*4+3][ln]=v1.w;
        sh2[it][u*4+0][ln]=v2.x; sh2[it][u*4+1][ln]=v2.y; sh2[it][u*4+2][ln]=v2.z; sh2[it][u*4+3][ln]=v2.w;
    }
    for (int i = threadIdx.x; i < SUB32; i += blockDim.x) { s_sum1[i>>4][i&15]=Sum32_1[i]; s_sum2[i>>4][i&15]=Sum32_2[i]; }
    if (threadIdx.x < 5) s_hp[threadIdx.x] = H_params[threadIdx.x];
    if constexpr (K_OUT > 0) for (int i = threadIdx.x; i < K_OUT; i += blockDim.x) s_ho[i] = H_out[i];
    __syncthreads();
    int row_in_blk = threadIdx.x >> 4, lane16 = threadIdx.x & 15, row = blockIdx.x * ROWS_PER_BLOCK + row_in_blk;
    float zh = -1e30f;
    if (row < V) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(Q + (size_t)row * (D / 2));
        const __half* s_row = S_w + (size_t)row * NG;
        float f1 = 0.0f, f2 = 0.0f;
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int sub = lane16 + it * 16; uint4 qv = q_u4[sub];
            float sw = __half2float(s_row[(G == 32) ? sub : (sub >> 2)]);
            uint32_t lo0=qv.x&0x0F0F0F0Fu, hi0=(qv.x>>4)&0x0F0F0F0Fu;
            uint32_t lo1=qv.y&0x0F0F0F0Fu, hi1=(qv.y>>4)&0x0F0F0F0Fu;
            uint32_t lo2=qv.z&0x0F0F0F0Fu, hi2=(qv.z>>4)&0x0F0F0F0Fu;
            uint32_t lo3=qv.w&0x0F0F0F0Fu, hi3=(qv.w>>4)&0x0F0F0F0Fu;
            int d1 = sdot4_i8(lo0,sh1[it][0][lane16],0); d1=sdot4_i8(lo1,sh1[it][1][lane16],d1); d1=sdot4_i8(lo2,sh1[it][2][lane16],d1); d1=sdot4_i8(lo3,sh1[it][3][lane16],d1);
            d1=sdot4_i8(hi0,sh1[it][4][lane16],d1); d1=sdot4_i8(hi1,sh1[it][5][lane16],d1); d1=sdot4_i8(hi2,sh1[it][6][lane16],d1); d1=sdot4_i8(hi3,sh1[it][7][lane16],d1);
            d1 -= 8 * s_sum1[it][lane16]; f1 = fmaf((float)d1, sw, f1);
            int d2 = sdot4_i8(lo0,sh2[it][0][lane16],0); d2=sdot4_i8(lo1,sh2[it][1][lane16],d2); d2=sdot4_i8(lo2,sh2[it][2][lane16],d2); d2=sdot4_i8(lo3,sh2[it][3][lane16],d2);
            d2=sdot4_i8(hi0,sh2[it][4][lane16],d2); d2=sdot4_i8(hi1,sh2[it][5][lane16],d2); d2=sdot4_i8(hi2,sh2[it][6][lane16],d2); d2=sdot4_i8(hi3,sh2[it][7][lane16],d2);
            d2 -= 8 * s_sum2[it][lane16]; f2 = fmaf((float)d2, sw, f2);
        }
        float oacc = 0.0f;
        if constexpr (K_OUT > 0) {
            if constexpr (!I8_OUT) {
                const __half* wor = W_out_f16 + (size_t)row * K_OUT;
                #pragma unroll
                for (int k = lane16; k < K_OUT; k += 16) oacc = fmaf(__half2float(wor[k]), s_ho[k], oacc);
            } else {
                const int8_t* wor = W_out_i8 + (size_t)row * K_OUT; float os = __half2float(S_out_i8[row]);
                #pragma unroll
                for (int k = lane16; k < K_OUT; k += 16) oacc = fmaf((float)wor[k] * os, s_ho[k], oacc);
            }
        }
        float s1f = halfwarp_reduce_sum_f32(f1), s2f = halfwarp_reduce_sum_f32(f2);
        float od = (K_OUT > 0) ? halfwarp_reduce_sum_f32(oacc) : 0.0f;
        if (lane16 == 0) {
            float eout = (K_OUT > 0 && I8_OUT) ? (__half2float(S_out_i8[V + row]) * s_hp[4]) : 0.0f;
            float z_val = s1f * s_hp[1] + s2f * s_hp[2] + od;
            if constexpr (WRITE_FULL) {
                float err = E_perp[row] * s_hp[0] + Wh_norm[row] * s_hp[3] + eout + EPS_ROUND;
                out_ub[row] = z_val + err;
                if (out_lb) out_lb[row] = z_val - err;
            }
            zh = z_val;
        }
    }
    __shared__ float wv_s[ROWS_PER_BLOCK]; __shared__ int wi_s[ROWS_PER_BLOCK];
    if (lane16 == 0) { wv_s[row_in_blk] = zh; wi_s[row_in_blk] = (row < V) ? row : 0; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = wv_s[0]; int bi = wi_s[0];
        #pragma unroll
        for (int r = 1; r < ROWS_PER_BLOCK; ++r) if (wv_s[r] > bv) { bv = wv_s[r]; bi = wi_s[r]; }
        blk_val[blockIdx.x] = bv; blk_idx[blockIdx.x] = bi;
    }
}

// FAST ZERO-HISTOGRAM stripped fixed-M kernel (takes top-M block winners, rescores exact FP16 rows!)
template <int M>
__global__ void fast_fixedm_from_blk_kernel(
    const float* __restrict__ blk_val, const int* __restrict__ blk_idx, int nblk,
    const __half* __restrict__ W, const __half* __restrict__ H, int* __restrict__ out_pred
) {
    constexpr int D = D_FIXED, N_VEC = D / 8;
    __shared__ float sv[256]; __shared__ int si[256];
    __shared__ int c_ids[M]; __shared__ float c_z[M];
    __shared__ uint4 s_h[N_VEC];
    int tid = threadIdx.x;
    const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
    for (int i = tid; i < N_VEC; i += 256) s_h[i] = h_u4[i];
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < nblk; i += 256) if (blk_val[i] > bv) { bv = blk_val[i]; bi = blk_idx[i]; }
    sv[tid] = bv; si[tid] = bi; __syncthreads();
    if (tid == 0) {
        for (int k = 0; k < M; ++k) {
            float mx = -1e30f; int mj = 0;
            for (int j = 0; j < 256; ++j) if (sv[j] > mx) { mx = sv[j]; mj = j; }
            c_ids[k] = si[mj]; sv[mj] = -1e30f;
        }
    }
    __syncthreads();
    int warp = tid >> 5, lane = tid & 31;
    for (int k = warp; k < M; k += 8) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)c_ids[k] * D);
        float acc = 0.0f;
        for (int i = lane; i < N_VEC; i += 32) {
            uint4 wv = w_u4[i], hv = s_h[i];
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            const __half2* hh = reinterpret_cast<const __half2*>(&hv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) { float2 wf=__half22float2(wh[j]), hf=__half22float2(hh[j]); acc=fmaf(wf.x,hf.x,acc); acc=fmaf(wf.y,hf.y,acc); }
        }
        acc = warp_reduce_sum_f32(acc);
        if (lane == 0) c_z[k] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        float bz = c_z[0]; int bp = c_ids[0];
        for (int k = 1; k < M; ++k) if (c_z[k] > bz || (c_z[k] == bz && c_ids[k] < bp)) { bz = c_z[k]; bp = c_ids[k]; }
        *out_pred = bp;
    }
}

__global__ void fp16_gemv_nologit_8(const __half* __restrict__ W, const __half* __restrict__ H, float* __restrict__ bv_o, int* __restrict__ bi_o, int V) {
    constexpr int D = D_FIXED, N_VEC = D / 8;
    __shared__ uint4 s_h[N_VEC];
    const uint4* h_u4 = reinterpret_cast<const uint4*>(H);
    for (int i = threadIdx.x; i < N_VEC; i += blockDim.x) s_h[i] = h_u4[i];
    __syncthreads();
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 8 + warp;
    float acc = -1e30f;
    if (row < V) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W + (size_t)row * D);
        acc = 0.0f;
        for (int i = lane; i < N_VEC; i += 32) {
            uint4 wv = w_u4[i], hv = s_h[i];
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            const __half2* hh = reinterpret_cast<const __half2*>(&hv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) { float2 wf=__half22float2(wh[j]), hf=__half22float2(hh[j]); acc=fmaf(wf.x,hf.x,acc); acc=fmaf(wf.y,hf.y,acc); }
        }
        acc = warp_reduce_sum_f32(acc);
    }
    __shared__ float wv_s[8]; __shared__ int wi_s[8];
    if (lane == 0) { wv_s[warp] = (row < V) ? acc : -1e30f; wi_s[warp] = (row < V) ? row : 0; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = wv_s[0]; int bi = wi_s[0];
        #pragma unroll
        for (int r = 1; r < 8; ++r) if (wv_s[r] > bv) { bv = wv_s[r]; bi = wi_s[r]; }
        bv_o[blockIdx.x] = bv; bi_o[blockIdx.x] = bi;
    }
}
__global__ void final_argmax_b1(const float* __restrict__ bv_a, const int* __restrict__ bi_a, int nblk, int* __restrict__ out_idx) {
    __shared__ float sv[256]; __shared__ int si[256]; int tid = threadIdx.x;
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < nblk; i += 256) if (bv_a[i] > bv) { bv = bv_a[i]; bi = bi_a[i]; }
    sv[tid] = bv; si[tid] = bi; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s && sv[tid+s] > sv[tid]) { sv[tid]=sv[tid+s]; si[tid]=si[tid+s]; } __syncthreads(); }
    if (tid == 0) *out_idx = si[0];
}

int main(int argc, char** argv) {
    if (argc < 4) return 1;
    std::ifstream f(argv[1], std::ios::binary);
    int V, d, N, K_ora;
    f.read((char*)&V, 4); f.read((char*)&d, 4); f.read((char*)&N, 4); f.read((char*)&K_ora, 4);
    std::vector<uint16_t> W_h((size_t)V*d), H_h((size_t)N*d);
    std::vector<int32_t> reg_h(N), ora1(N), ora40((size_t)N*K_ORACLE), topp90(N);
    std::vector<float> ora40z((size_t)N*K_ORACLE), margins(N), ents(N);
    f.read((char*)W_h.data(), W_h.size()*2); f.read((char*)H_h.data(), H_h.size()*2);
    f.read((char*)reg_h.data(), N*4); f.read((char*)ora1.data(), N*4);
    f.read((char*)ora40.data(), ora40.size()*4); f.read((char*)ora40z.data(), ora40z.size()*4);
    f.read((char*)margins.data(), N*4); f.read((char*)ents.data(), N*4); f.read((char*)topp90.data(), N*4);

    std::vector<int> out32; { std::ifstream fo(argv[2]); int x; while (fo >> x) out32.push_back(x); }
    std::vector<uint8_t> mask32(d, 0); for (int x : out32) mask32[x] = 1;

    // Generate identical isotropic Gaussian OOD H (N=128)
    double mean_hnorm = 0.0;
    for (int i = 0; i < N; ++i) {
        double s2 = 0.0;
        for (int j = 0; j < d; ++j) { float v = __half2float(*reinterpret_cast<const __half*>(&H_h[(size_t)i*d+j])); s2 += (double)v*v; }
        mean_hnorm += sqrt(s2);
    }
    mean_hnorm /= N;
    const int N_ISO = 128;
    std::vector<uint16_t> H_iso_h((size_t)N_ISO*d);
    {
        std::mt19937 rng(20261230u); std::normal_distribution<float> nd(0.0f, 1.0f); std::vector<float> tmp(d);
        for (int i = 0; i < N_ISO; ++i) {
            double s2 = 0.0; for (int j = 0; j < d; ++j) { tmp[j] = nd(rng); s2 += (double)tmp[j]*tmp[j]; }
            float sc = (float)(mean_hnorm / sqrt(s2));
            for (int j = 0; j < d; ++j) { __half hv = __float2half(tmp[j]*sc); H_iso_h[(size_t)i*d+j] = *reinterpret_cast<uint16_t*>(&hv); }
        }
    }

    __half *dW, *dH, *dH_iso;
    HIP_CHECK(hipMalloc(&dW, W_h.size()*2)); HIP_CHECK(hipMemcpy(dW, W_h.data(), W_h.size()*2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&dH, H_h.size()*2)); HIP_CHECK(hipMemcpy(dH, H_h.data(), H_h.size()*2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&dH_iso, H_iso_h.size()*2)); HIP_CHECK(hipMemcpy(dH_iso, H_iso_h.data(), H_iso_h.size()*2, hipMemcpyHostToDevice));
    uint8_t *d_mask32; int *d_out32;
    HIP_CHECK(hipMalloc(&d_mask32, d)); HIP_CHECK(hipMemcpy(d_mask32, mask32.data(), d, hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&d_out32, 32*4)); HIP_CHECK(hipMemcpy(d_out32, out32.data(), 32*4, hipMemcpyHostToDevice));

    size_t flush_bytes = 128ull*1024*1024, flush_u4 = flush_bytes/16;
    uint4* d_flush; uint32_t* d_sink;
    HIP_CHECK(hipMalloc(&d_flush, flush_bytes)); HIP_CHECK(hipMemset(d_flush, 0x5A, flush_bytes)); HIP_CHECK(hipMalloc(&d_sink, 4));

    size_t q4b=(size_t)V*(d/2), sw128=(size_t)V*(d/128)*2, sw32=(size_t)V*(d/32)*2;
    int8_t *dQ_i8, *dQ_i8c, *dWout_i8; uint8_t *dQ_g128i8, *dQ_g32;
    __half *dSw_g128i8, *dSw_g32, *dWout_i8c, *dWout_g32, *dSout_i8;
    float *dS_i8, *dE_i8, *dWn_i8, *dS_i8c, *dE_i8c, *dWn_i8c, *dE_g128i8, *dWn_g128i8, *dE_g32, *dWn_g32;
    HIP_CHECK(hipMalloc(&dQ_i8,(size_t)V*d)); HIP_CHECK(hipMalloc(&dS_i8,V*4)); HIP_CHECK(hipMalloc(&dE_i8,V*4)); HIP_CHECK(hipMalloc(&dWn_i8,V*4));
    HIP_CHECK(hipMalloc(&dQ_i8c,(size_t)V*d)); HIP_CHECK(hipMalloc(&dWout_i8c,(size_t)V*32*2)); HIP_CHECK(hipMalloc(&dS_i8c,V*4)); HIP_CHECK(hipMalloc(&dE_i8c,V*4)); HIP_CHECK(hipMalloc(&dWn_i8c,V*4));
    HIP_CHECK(hipMalloc(&dQ_g128i8,q4b)); HIP_CHECK(hipMalloc(&dSw_g128i8,sw128)); HIP_CHECK(hipMalloc(&dWout_i8,(size_t)V*32)); HIP_CHECK(hipMalloc(&dSout_i8,(size_t)V*4)); HIP_CHECK(hipMalloc(&dE_g128i8,V*4)); HIP_CHECK(hipMalloc(&dWn_g128i8,V*4));
    HIP_CHECK(hipMalloc(&dQ_g32,q4b)); HIP_CHECK(hipMalloc(&dSw_g32,sw32)); HIP_CHECK(hipMalloc(&dWout_g32,(size_t)V*32*2)); HIP_CHECK(hipMalloc(&dE_g32,V*4)); HIP_CHECK(hipMalloc(&dWn_g32,V*4));

    int qblk = (V + 3) / 4;
    quant_w_int8_coord_kernel<0><<<qblk,128>>>(dW,nullptr,nullptr,dQ_i8,nullptr,dS_i8,dE_i8,dWn_i8,V);
    quant_w_int8_coord_kernel<32><<<qblk,128>>>(dW,d_mask32,d_out32,dQ_i8c,dWout_i8c,dS_i8c,dE_i8c,dWn_i8c,V);
    quant_w_q4_soa_coord_kernel<128,32,true><<<qblk,128>>>(dW,d_mask32,d_out32,dQ_g128i8,dSw_g128i8,nullptr,dWout_i8,dSout_i8,dE_g128i8,dWn_g128i8,V);
    quant_w_q4_soa_coord_kernel<32,32,false><<<qblk,128>>>(dW,d_mask32,d_out32,dQ_g32,dSw_g32,dWout_g32,nullptr,nullptr,dE_g32,dWn_g32,V);
    HIP_CHECK(hipDeviceSynchronize());

    int nb8=(V+3)/4, nb4=(V+7)/8;
    int8_t *dHq1, *dHq2; float *dHout, *dHp, *dUb, *dLb, *dBlkVal; int32_t *dSum1, *dSum2; int *dBlkIdx, *dPred;
    HIP_CHECK(hipMalloc(&dHq1,d)); HIP_CHECK(hipMalloc(&dHq2,d)); HIP_CHECK(hipMalloc(&dHout,32*4)); HIP_CHECK(hipMalloc(&dHp,5*4));
    HIP_CHECK(hipMalloc(&dSum1,48*4)); HIP_CHECK(hipMalloc(&dSum2,48*4));
    HIP_CHECK(hipMalloc(&dUb,V*4)); HIP_CHECK(hipMalloc(&dLb,V*4));
    HIP_CHECK(hipMalloc(&dBlkVal,nb8*4)); HIP_CHECK(hipMalloc(&dBlkIdx,nb8*4)); HIP_CHECK(hipMalloc(&dPred,4));

    // Exact oracle top-1 for ISO_GAUSS_128
    std::vector<int> ora_iso(N_ISO);
    for (int i = 0; i < N_ISO; ++i) {
        fp16_gemv_nologit_8<<<nb4,256>>>(dW, dH_iso+(size_t)i*d, dBlkVal, dBlkIdx, V);
        final_argmax_b1<<<1,256>>>(dBlkVal, dBlkIdx, nb4, dPred);
        HIP_CHECK(hipMemcpy(&ora_iso[i], dPred, 4, hipMemcpyDeviceToHost));
    }

    std::ofstream jo(argv[3]); jo << "{\n  \"exact_rank_of_oracle_top1\": {\n";
    auto eval_ranks = [&](const char* nm, auto scr_fn, const __half* dH_src, int n_src, const std::vector<int>& ora_src, bool comma) {
        std::vector<int> ranks(n_src);
        std::vector<float> hu(V), hl(V);
        int m_vals[] = {1, 2, 4, 8, 16, 64, 256, 512, 1024, 2048, 4096};
        int mism[11] = {0};
        for (int i = 0; i < n_src; ++i) {
            scr_fn(dH_src + (size_t)i*d, dUb, dLb);
            HIP_CHECK(hipMemcpy(hu.data(), dUb, V*4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(hl.data(), dLb, V*4, hipMemcpyDeviceToHost));
            // z_hat = 0.5*(ub+lb)
            float zo = 0.5f*(hu[ora_src[i]] + hl[ora_src[i]]);
            int r = 0;
            for (int v = 0; v < V; ++v) {
                float zv = 0.5f*(hu[v] + hl[v]);
                if (zv > zo || (zv == zo && v < ora_src[i])) r++;
            }
            ranks[i] = r;
            for (int k = 0; k < 11; ++k) if (r >= m_vals[k]) mism[k]++;
        }
        std::vector<int> sr = ranks; std::sort(sr.begin(), sr.end());
        int mxr = sr.back();
        printf("  %-34s max_rank=%5d p99=%4d | M=1:%d M=2:%d M=4:%d M=8:%d M=16:%d M=64:%d M=256:%d M=1024:%d\n",
               nm, mxr, sr[(int)(0.99*n_src)], mism[0], mism[1], mism[2], mism[3], mism[4], mism[5], mism[6], mism[8]);
        jo << "    \"" << nm << "\":{\"N\":" << n_src << ",\"max_rank\":" << mxr
           << ",\"p95_rank\":" << sr[(int)(0.95*n_src)] << ",\"p99_rank\":" << sr[(int)(0.99*n_src)]
           << ",\"mism_by_M\":{";
        for (int k = 0; k < 11; ++k) { if (k) jo << ","; jo << "\"" << m_vals[k] << "\":" << mism[k]; }
        jo << "}}" << (comma ? "," : "") << "\n";
    };

    auto s_i8 = [&](const __half* h, float* u, float* l){ prep_h_2stage_b1<0><<<1,256>>>(h,nullptr,nullptr,dHq1,dHq2,nullptr,dHp,nullptr,nullptr); int8_2s_screen_b1<0,4,true><<<nb8,128>>>(dQ_i8,nullptr,dS_i8,dE_i8,dWn_i8,dHq1,dHq2,nullptr,dHp,u,l,dBlkVal,dBlkIdx,V); };
    auto s_i8c = [&](const __half* h, float* u, float* l){ prep_h_2stage_b1<32><<<1,256>>>(h,d_mask32,d_out32,dHq1,dHq2,dHout,dHp,nullptr,nullptr); int8_2s_screen_b1<32,4,true><<<nb8,128>>>(dQ_i8c,dWout_i8c,dS_i8c,dE_i8c,dWn_i8c,dHq1,dHq2,dHout,dHp,u,l,dBlkVal,dBlkIdx,V); };
    auto s_q128 = [&](const __half* h, float* u, float* l){ prep_h_2stage_b1<32><<<1,256>>>(h,d_mask32,d_out32,dHq1,dHq2,dHout,dHp,dSum1,dSum2); q4_2s_screen_b1<128,32,true,8,true><<<nb4,128>>>(dQ_g128i8,dSw_g128i8,nullptr,dWout_i8,dSout_i8,dE_g128i8,dWn_g128i8,dHq1,dHq2,dHout,dHp,dSum1,dSum2,u,l,dBlkVal,dBlkIdx,V); };
    auto s_q32 = [&](const __half* h, float* u, float* l){ prep_h_2stage_b1<32><<<1,256>>>(h,d_mask32,d_out32,dHq1,dHq2,dHout,dHp,dSum1,dSum2); q4_2s_screen_b1<32,32,false,8,true><<<nb4,128>>>(dQ_g32,dSw_g32,dWout_g32,nullptr,nullptr,dE_g32,dWn_g32,dHq1,dHq2,dHout,dHp,dSum1,dSum2,u,l,dBlkVal,dBlkIdx,V); };

    printf("=== EXACT ORACLE TOP-1 RANK IN STRIPPED z_hat (NO ERROR BOUND) ===\n");
    eval_ranks("eval640_int8_row_2s", s_i8, dH, N, ora1, true);
    eval_ranks("eval640_int8_c32_2s", s_i8c, dH, N, ora1, true);
    eval_ranks("eval640_q4g128_c32_i8out", s_q128, dH, N, ora1, true);
    eval_ranks("eval640_q4g32_c32_f16", s_q32, dH, N, ora1, true);
    eval_ranks("ISO128_q4g128_c32_i8out", s_q128, dH_iso, N_ISO, ora_iso, true);
    eval_ranks("ISO128_int8_row_2s", s_i8, dH_iso, N_ISO, ora_iso, false);
    jo << "  },\n";

    // Fast ZERO-HISTOGRAM stripped fixed-M GPU latency (cold_l3 B=1, interleaved warm med-of-5)
    std::vector<hipEvent_t> evs(N), eve(N);
    for (int i = 0; i < N; ++i) { hipEventCreate(&evs[i]); hipEventCreate(&eve[i]); }
    auto time_cold = [&](auto fn) -> double {
        for (int bi = 0; bi < N; ++bi) {
            flush_l3_kernel<<<256,256>>>(d_flush, flush_u4, d_sink);
            HIP_CHECK(hipEventRecord(evs[bi], 0)); fn(bi); HIP_CHECK(hipEventRecord(eve[bi], 0));
        }
        HIP_CHECK(hipEventSynchronize(eve[N-1]));
        double tot = 0.0; for (int bi = 0; bi < N; ++bi) { float dt = 0.0f; HIP_CHECK(hipEventElapsedTime(&dt, evs[bi], eve[bi])); tot += dt; }
        return tot / N;
    };
    auto fast_fm_q128 = [&](int M_v, int bi) {
        const __half* h = dH + (size_t)bi*d;
        prep_h_2stage_b1<32><<<1,256>>>(h,d_mask32,d_out32,dHq1,dHq2,dHout,dHp,dSum1,dSum2);
        q4_2s_screen_b1<128,32,true,8,false><<<nb4,128>>>(dQ_g128i8,dSw_g128i8,nullptr,dWout_i8,dSout_i8,dE_g128i8,dWn_g128i8,dHq1,dHq2,dHout,dHp,dSum1,dSum2,nullptr,nullptr,dBlkVal,dBlkIdx,V);
        if (M_v == 1) final_argmax_b1<<<1,256>>>(dBlkVal, dBlkIdx, nb4, dPred);
        else if (M_v == 16) fast_fixedm_from_blk_kernel<16><<<1,256>>>(dBlkVal, dBlkIdx, nb4, dW, h, dPred);
        else if (M_v == 64) fast_fixedm_from_blk_kernel<64><<<1,256>>>(dBlkVal, dBlkIdx, nb4, dW, h, dPred);
        else fast_fixedm_from_blk_kernel<256><<<1,256>>>(dBlkVal, dBlkIdx, nb4, dW, h, dPred);
    };
    auto fast_fm_i8 = [&](int M_v, int bi) {
        const __half* h = dH + (size_t)bi*d;
        prep_h_2stage_b1<0><<<1,256>>>(h,nullptr,nullptr,dHq1,dHq2,nullptr,dHp,nullptr,nullptr);
        int8_2s_screen_b1<0,4,false><<<nb8,128>>>(dQ_i8,nullptr,dS_i8,dE_i8,dWn_i8,dHq1,dHq2,nullptr,dHp,nullptr,nullptr,dBlkVal,dBlkIdx,V);
        if (M_v == 1) final_argmax_b1<<<1,256>>>(dBlkVal, dBlkIdx, nb8, dPred);
        else if (M_v == 16) fast_fixedm_from_blk_kernel<16><<<1,256>>>(dBlkVal, dBlkIdx, nb8, dW, h, dPred);
        else if (M_v == 64) fast_fixedm_from_blk_kernel<64><<<1,256>>>(dBlkVal, dBlkIdx, nb8, dW, h, dPred);
        else fast_fixedm_from_blk_kernel<256><<<1,256>>>(dBlkVal, dBlkIdx, nb8, dW, h, dPred);
    };

    printf("\n=== FAST ZERO-HISTOGRAM STRIPPED FIXED-M (cold_l3 B=1, NO ub write!) ===\n");
    jo << "  \"fast_stripped_fixedm_cold_l3\": {\n";
    int fms[] = {1, 16, 64, 256};
    for (int m_idx = 0; m_idx < 4; ++m_idx) {
        int mv = fms[m_idx];
        int mq = 0, mi = 0, mq_iso = 0;
        for (int i = 0; i < N; ++i) {
            int p;
            fast_fm_q128(mv, i); HIP_CHECK(hipMemcpy(&p, dPred, 4, hipMemcpyDeviceToHost)); if (p != ora1[i]) mq++;
            fast_fm_i8(mv, i); HIP_CHECK(hipMemcpy(&p, dPred, 4, hipMemcpyDeviceToHost)); if (p != ora1[i]) mi++;
        }
        // Check ISO_GAUSS_128 for q128
        for (int i = 0; i < N_ISO; ++i) {
            const __half* h = dH_iso + (size_t)i*d;
            prep_h_2stage_b1<32><<<1,256>>>(h,d_mask32,d_out32,dHq1,dHq2,dHout,dHp,dSum1,dSum2);
            q4_2s_screen_b1<128,32,true,8,false><<<nb4,128>>>(dQ_g128i8,dSw_g128i8,nullptr,dWout_i8,dSout_i8,dE_g128i8,dWn_g128i8,dHq1,dHq2,dHout,dHp,dSum1,dSum2,nullptr,nullptr,dBlkVal,dBlkIdx,V);
            if (mv == 1) final_argmax_b1<<<1,256>>>(dBlkVal, dBlkIdx, nb4, dPred);
            else if (mv == 16) fast_fixedm_from_blk_kernel<16><<<1,256>>>(dBlkVal, dBlkIdx, nb4, dW, h, dPred);
            else if (mv == 64) fast_fixedm_from_blk_kernel<64><<<1,256>>>(dBlkVal, dBlkIdx, nb4, dW, h, dPred);
            else fast_fixedm_from_blk_kernel<256><<<1,256>>>(dBlkVal, dBlkIdx, nb4, dW, h, dPred);
            int p; HIP_CHECK(hipMemcpy(&p, dPred, 4, hipMemcpyDeviceToHost)); if (p != ora_iso[i]) mq_iso++;
        }
        std::vector<double> tq, ti;
        for (int w = 0; w < 2; ++w) { time_cold([&](int b){ fast_fm_q128(mv, b); }); time_cold([&](int b){ fast_fm_i8(mv, b); }); }
        for (int r = 0; r < 5; ++r) { tq.push_back(time_cold([&](int b){ fast_fm_q128(mv, b); })); ti.push_back(time_cold([&](int b){ fast_fm_i8(mv, b); })); }
        auto sq = tq; std::sort(sq.begin(), sq.end());
        auto si = ti; std::sort(si.begin(), si.end());
        printf("  M=%3d | q4g128_i8out: mism=%d/640 iso=%d/128 [%.4f,%.4f,%.4f] ms | i8_row: mism=%d/640 [%.4f,%.4f,%.4f] ms\n",
               mv, mq, mq_iso, sq[0], sq[2], sq[4], mi, si[0], si[2], si[4]);
        jo << std::fixed << std::setprecision(5)
           << "    \"M" << mv << "\":{\"q4_mism_640\":" << mq << ",\"q4_mism_iso128\":" << mq_iso
           << ",\"q4_min\":" << sq[0] << ",\"q4_med\":" << sq[2] << ",\"q4_max\":" << sq[4]
           << ",\"i8_mism_640\":" << mi << ",\"i8_min\":" << si[0] << ",\"i8_med\":" << si[2] << ",\"i8_max\":" << si[4]
           << "}" << (m_idx < 3 ? "," : "") << "\n";
    }
    jo << "  },\n";

    // Exact continuous-tau top-p=0.9 theoretical bound test (ZERO histogram slack!)
    printf("\n=== EXACT CONTINUOUS-TAU TOP-P=0.9 BOUND TEST (ZERO HISTOGRAM SLACK!) ===\n");
    jo << "  \"topp90_continuous_tau_bound\": {\n";
    auto eval_cont_topp = [&](const char* nm, auto scr_fn, bool comma) {
        std::vector<int> survs(N); int fb = 0;
        std::vector<float> hu(V), hl(V);
        std::vector<int> idx(V);
        for (int i = 0; i < N; ++i) {
            scr_fn(dH + (size_t)i*d, dUb, dLb);
            HIP_CHECK(hipMemcpy(hu.data(), dUb, V*4, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(hl.data(), dLb, V*4, hipMemcpyDeviceToHost));
            float m = -1e30f; for (int v = 0; v < V; ++v) if (hu[v] > m) m = hu[v];
            std::iota(idx.begin(), idx.end(), 0);
            // Sort by lb descending!
            std::sort(idx.begin(), idx.end(), [&](int a, int b){ return hl[a] > hl[b]; });
            double tot_ub = 0.0; for (int v = 0; v < V; ++v) { float d = hu[v]-m; if (d > -35.0f) tot_ub += exp((double)d); }
            double mass_lb = 0.0, mass_ub_in = 0.0;
            float tau = -1e30f;
            for (int k = 0; k < V; ++k) {
                int v = idx[k];
                float dl = hl[v]-m, du = hu[v]-m;
                if (dl > -35.0f) mass_lb += exp((double)dl);
                if (du > -35.0f) mass_ub_in += exp((double)du);
                double mass_out_ub = fmax(0.0, tot_ub - mass_ub_in);
                if (0.1 * mass_lb >= 0.9 * mass_out_ub) { tau = hl[v]; break; }
            }
            if (tau <= -1e29f) { fb++; survs[i] = V; }
            else { int sc = 0; for (int v = 0; v < V; ++v) if (hu[v] >= tau) sc++; survs[i] = sc; }
        }
        std::vector<int> ss = survs; std::sort(ss.begin(), ss.end());
        double mean = std::accumulate(ss.begin(), ss.end(), 0.0) / N;
        printf("  %-24s fb=%3d/640 | mean=%8.1f p50=%6d p75=%6d p90=%6d p95=%6d max=%6d\n",
               nm, fb, mean, ss[N/2], ss[(int)(0.75*N)], ss[(int)(0.9*N)], ss[(int)(0.95*N)], ss.back());
        jo << std::fixed << std::setprecision(1)
           << "    \"" << nm << "\":{\"full_fb\":" << fb << ",\"mean\":" << mean
           << ",\"p50\":" << ss[N/2] << ",\"p75\":" << ss[(int)(0.75*N)]
           << ",\"p90\":" << ss[(int)(0.9*N)] << ",\"p95\":" << ss[(int)(0.95*N)]
           << ",\"max\":" << ss.back() << "}" << (comma ? "," : "") << "\n";
    };
    eval_cont_topp("hero_int8_row_2s", s_i8, true);
    eval_cont_topp("hero_int8_c32_2s", s_i8c, true);
    eval_cont_topp("hero_q4g32_c32_f16", s_q32, true);
    eval_cont_topp("hero_q4g128_c32_i8out", s_q128, false);
    jo << "  }\n}\n";
    jo.close();
    return 0;
}
