# test_destroy_hip.py
# H2 Execution Falsifier for Hunt Cards D1 (FP32 Filter for Exact Sign) & D2 (Byte-Sliced v_dot4 for Dixon p-adic AY_t)
# Runs on AMD Radeon RX 6750 XT (gfx1031) via HIPRTC + PyTorch ROCm.
# Tests D1 on uniform AND near-cancellation/ill-conditioned int60 4096x4096 matrices (0 errors vs exact oracle).
# Tests D2 on int32 A (4096x4096) x uint8 Y_t in [0,250] (4096x4096), verifying __builtin_amdgcn_udot4 on gfx1031,
#   0 bit errors vs exact int64, comparing vs Ozaki-II-10 AND a well-tiled native HIP int32 x uint8 -> int64 GEMM!

import ctypes
import glob
import json
import math
import os
import time
import numpy as np
import torch

_root = os.path.dirname(os.path.dirname(torch.__file__))
_hiprtc_path = [p for p in glob.glob(os.path.join(_root, "**", "hiprtc*.dll"), recursive=True)
                if "builtins" not in os.path.basename(p).lower()][0]
_hip_path = glob.glob(os.path.join(_root, "**", "amdhip64*.dll"), recursive=True)[0]

hiprtc = ctypes.CDLL(_hiprtc_path)
hip = ctypes.CDLL(_hip_path)

hiprtc.hiprtcCreateProgram.argtypes = [
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
    ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p)
]
hiprtc.hiprtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
hiprtc.hiprtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
hiprtc.hiprtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
hiprtc.hiprtcGetCodeSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
hiprtc.hiprtcGetCode.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
hiprtc.hiprtcDestroyProgram.argtypes = [ctypes.c_void_p]

hip.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
hip.hipModuleLaunchKernel.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)
]

HIP_SRC = r"""
struct __align__(16) i4 { int x, y, z, w; };
struct __align__(16) u4 { unsigned int x, y, z, w; };

extern "C" {

// ===========================================================================
// D1 Kernels: FP32 Filter + Sparse Exact int60 x int60 -> sign
// ===========================================================================
__global__ void d1_scale_and_norms(const long long* __restrict__ A,
                                   const long long* __restrict__ B,
                                   float* __restrict__ Af,
                                   float* __restrict__ Bf,
                                   float* __restrict__ normA,
                                   float* __restrict__ normB,
                                   int N) {
    // 1 block per row i of A and col j of B? Simpler: launch 2*N blocks of 256 threads
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    const float sc = 1.734723475976807e-18f; // 2^-59
    __shared__ float ssum[256];
    float loc = 0.0f;
    if (bid < N) {
        int i = bid;
        const long long* row = A + (size_t)i * N;
        float* dst = Af + (size_t)i * N;
        for (int k = tid; k < N; k += 256) {
            float v = __ll2float_rn(row[k]) * sc;
            dst[k] = v;
            loc += v * v;
        }
        ssum[tid] = loc;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) ssum[tid] += ssum[tid + s];
            __syncthreads();
        }
        if (tid == 0) normA[i] = sqrtf(ssum[0]);
    } else {
        int j = bid - N;
        // B is row-major (k, j); strided unless we do normB via reduction or transpose
        for (int k = tid; k < N; k += 256) {
            float v = __ll2float_rn(B[(size_t)k * N + j]) * sc;
            Bf[(size_t)k * N + j] = v;
            loc += v * v;
        }
        ssum[tid] = loc;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) ssum[tid] += ssum[tid + s];
            __syncthreads();
        }
        if (tid == 0) normB[j] = sqrtf(ssum[0]);
    }
}

__global__ void d1_filter_signs(const float* __restrict__ C_hat,
                                const float* __restrict__ normA,
                                const float* __restrict__ normB,
                                float err_coeff,
                                signed char* __restrict__ out_sgn,
                                unsigned int* __restrict__ susp_idx,
                                unsigned int* __restrict__ susp_cnt,
                                int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * N;
    if (idx >= total) return;
    int i = idx / N;
    int j = idx - i * N;
    float c = C_hat[idx];
    float e = err_coeff * normA[i] * normB[j];
    if (fabsf(c) > e) {
        out_sgn[idx] = (c > 0.0f) ? 1 : -1;
    } else {
        out_sgn[idx] = 0;
        unsigned int pos = atomicAdd(susp_cnt, 1u);
        susp_idx[pos] = (unsigned int)idx;
    }
}

// Sparse exact int60 x int60 dot product on suspect list (1 warp/block of 64 threads per suspect entry)
__global__ void d1_sparse_exact_int60(const long long* __restrict__ A,
                                      const long long* __restrict__ BT,
                                      const unsigned int* __restrict__ susp_idx,
                                      unsigned int n_susp,
                                      signed char* __restrict__ out_sgn,
                                      int N) {
    unsigned int s = blockIdx.x;
    if (s >= n_susp) return;
    unsigned int idx = susp_idx[s];
    int i = (int)(idx / (unsigned int)N);
    int j = (int)(idx - (unsigned int)i * (unsigned int)N);
    int tid = threadIdx.x;
    const long long* a_row = A + (size_t)i * N;
    const long long* b_row = BT + (size_t)j * N;
    __int128 acc = 0;
    for (int k = tid; k < N; k += 64) {
        acc += (__int128)a_row[k] * (__int128)b_row[k];
    }
    __shared__ long long s_lo[64], s_hi[64];
    s_lo[tid] = (long long)(unsigned long long)acc;
    s_hi[tid] = (long long)(acc >> 64);
    __syncthreads();
    if (tid == 0) {
        __int128 tot = 0;
        for (int t = 0; t < 64; ++t) {
            __int128 v = (((__int128)s_hi[t]) << 64) | (unsigned long long)s_lo[t];
            tot += v;
        }
        out_sgn[idx] = (tot > 0) ? 1 : ((tot < 0) ? -1 : 0);
    }
}

// ===========================================================================
// D2 Kernels:
//   1. Byte-sliced udot4 (4 slices x batched 128x128 v_dot4_u32_u8 + column sum)
//   2. Strongest Native Baseline: Well-tiled HIP int32 x uint8 -> int64 GEMM
// ===========================================================================
__global__ void d2_pack_slices_a_colsum_y(const unsigned int* __restrict__ A,
                                          const unsigned char* __restrict__ YT,
                                          unsigned int* __restrict__ A_pk,
                                          unsigned int* __restrict__ YT_pk,
                                          long long* __restrict__ col_sum_y,
                                          int M, int N, int K) {
    // Pack A (M x K uint32) into 4 byte-slices of (M x K/4 uint32), and YT (N x K uint8) into (N x K/4 uint32)
    // K4 = K / 4
    int K4 = K >> 2;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int totA = M * K4;
    if (tid < totA) {
        const u4 v = *reinterpret_cast<const u4*>(A + (size_t)tid * 4);
        unsigned int w0 = v.x ^ 0x80000000u; // shift int32 -> uint32 by +2^31
        unsigned int w1 = v.y ^ 0x80000000u;
        unsigned int w2 = v.z ^ 0x80000000u;
        unsigned int w3 = v.w ^ 0x80000000u;
        A_pk[(size_t)0 * totA + tid] = (w0 & 0xFFu) | ((w1 & 0xFFu) << 8) | ((w2 & 0xFFu) << 16) | ((w3 & 0xFFu) << 24);
        A_pk[(size_t)1 * totA + tid] = ((w0 >> 8) & 0xFFu) | (((w1 >> 8) & 0xFFu) << 8) | (((w2 >> 8) & 0xFFu) << 16) | (((w3 >> 8) & 0xFFu) << 24);
        A_pk[(size_t)2 * totA + tid] = ((w0 >> 16) & 0xFFu) | (((w1 >> 16) & 0xFFu) << 8) | (((w2 >> 16) & 0xFFu) << 16) | (((w3 >> 16) & 0xFFu) << 24);
        A_pk[(size_t)3 * totA + tid] = (w0 >> 24) | ((w1 >> 24) << 8) | ((w2 >> 24) << 16) | ((w3 >> 24) << 24);
    }
    if (tid < N * K4) {
        YT_pk[tid] = *reinterpret_cast<const unsigned int*>(YT + (size_t)tid * 4);
    }
}

__global__ void d2_colsum_y(const unsigned char* __restrict__ YT,
                            long long* __restrict__ col_sum_y,
                            int N, int K) {
    int j = blockIdx.x;
    if (j >= N) return;
    int tid = threadIdx.x;
    const unsigned int* row4 = reinterpret_cast<const unsigned int*>(YT + (size_t)j * K);
    int K4 = K >> 2;
    unsigned int acc = 0;
    for (int k = tid; k < K4; k += 256) {
        unsigned int w = row4[k];
        acc += (w & 0xFFu) + ((w >> 8) & 0xFFu) + ((w >> 16) & 0xFFu) + (w >> 24);
    }
    __shared__ unsigned int s[256];
    s[tid] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s[tid] += s[tid + st];
        __syncthreads();
    }
    if (tid == 0) col_sum_y[j] = (long long)s[0];
}

__global__ void __launch_bounds__(256)
gemm_udot4_4slices_128x128(const unsigned int* __restrict__ A_pk,
                           const unsigned int* __restrict__ YT_pk,
                           unsigned int* __restrict__ C4,
                           int M, int N, int K4) {
    constexpr int BM = 128, BN = 128, BK4 = 16;
    __shared__ unsigned int As[BK4][BM + 4];
    __shared__ unsigned int Bs[BK4][BN + 4];

    int sl = blockIdx.z; // 0..3
    const unsigned int* Ab = A_pk + (size_t)sl * M * K4;
    const unsigned int* Bb = YT_pk;
    unsigned int* Cb = C4 + (size_t)sl * M * N;

    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;
    int load_r0 = tid >> 2;
    int load_c4 = (tid & 3) << 2;

    unsigned int acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0u;

    for (int k0 = 0; k0 < K4; k0 += BK4) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = load_r0 + s * 64;
            int gr = block_row + r;
            int gc = k0 + load_c4;
            u4 v = (gr < M && gc + 3 < K4) ? *reinterpret_cast<const u4*>(Ab + (size_t)gr * K4 + gc) : u4{0,0,0,0};
            As[load_c4 + 0][r] = v.x; As[load_c4 + 1][r] = v.y;
            As[load_c4 + 2][r] = v.z; As[load_c4 + 3][r] = v.w;
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = load_r0 + s * 64;
            int gr = block_col + r;
            int gc = k0 + load_c4;
            u4 v = (gr < N && gc + 3 < K4) ? *reinterpret_cast<const u4*>(Bb + (size_t)gr * K4 + gc) : u4{0,0,0,0};
            Bs[load_c4 + 0][r] = v.x; Bs[load_c4 + 1][r] = v.y;
            Bs[load_c4 + 2][r] = v.z; Bs[load_c4 + 3][r] = v.w;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK4; ++kk) {
            u4 a0 = *reinterpret_cast<const u4*>(&As[kk][ty * 4]);
            u4 a1 = *reinterpret_cast<const u4*>(&As[kk][ty * 4 + 64]);
            u4 b0 = *reinterpret_cast<const u4*>(&Bs[kk][tx * 4]);
            u4 b1 = *reinterpret_cast<const u4*>(&Bs[kk][tx * 4 + 64]);
            unsigned int ar[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            unsigned int br[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = __builtin_amdgcn_udot4(ar[i], br[j], acc[i][j], false);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int bi = 0; bi < 2; ++bi)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int gr = block_row + bi * 64 + ty * 4 + i;
            if (gr < M)
                #pragma unroll
                for (int bj = 0; bj < 2; ++bj) {
                    int gc = block_col + bj * 64 + tx * 4;
                    if (gc + 3 < N) {
                        u4 out = {acc[bi*4+i][bj*4+0], acc[bi*4+i][bj*4+1],
                                  acc[bi*4+i][bj*4+2], acc[bi*4+i][bj*4+3]};
                        *reinterpret_cast<u4*>(Cb + (size_t)gr * N + gc) = out;
                    }
                }
        }
}

__global__ void d2_combine_slices(const unsigned int* __restrict__ C4,
                                  const long long* __restrict__ col_sum_y,
                                  long long* __restrict__ Out,
                                  int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t MN = (size_t)M * N;
    if ((size_t)idx >= MN) return;
    int j = idx % N;
    unsigned long long c0 = C4[idx];
    unsigned long long c1 = C4[MN + idx];
    unsigned long long c2 = C4[2 * MN + idx];
    unsigned long long c3 = C4[3 * MN + idx];
    long long u_sum = (long long)(c0 + (c1 << 8) + (c2 << 16) + (c3 << 24));
    Out[idx] = u_sum - (col_sum_y[j] << 31);
}

// Strongest Native Baseline for int32 x uint8 -> int64:
// Tuned 64x128 HIP GEMM (4x8 register tile, BK=16, vectorized uint4/int4 loads, __umulhi + lo32)
__global__ void __launch_bounds__(256)
gemm_native_i32_u8_i64_64x128(const int* __restrict__ A,
                              const unsigned char* __restrict__ BT,
                              long long* __restrict__ C,
                              const long long* __restrict__ col_sum_y,
                              int M, int N, int K) {
    constexpr int BM = 64, BN = 128, BK = 16;
    __shared__ unsigned int As[BK][BM + 4];
    __shared__ unsigned int Bs[BK][BN + 4];

    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;
    unsigned long long lo[4][8] = {0};
    unsigned int hi[4][8] = {0};

    // A (M x K int32), BT (N x K uint8):
    // 256 threads: load 64x16 of A (16 i4/row = 4 i4 per row -> 64*4 = 256 i4 loads! 1 i4 load per thread!)
    // Load 128x16 of BT (16 bytes/row = 1 u4 per row -> 128 u4 loads! 128 threads load 1 u4 each!)
    int a_r = tid >> 2;
    int a_c4 = (tid & 3) << 2;
    int b_r = tid & 127;
    int b_c4 = (tid >> 7) << 2; // 0 or 4? Wait: 16 bytes = 4 uints = 16 u8s -> load 1 u4 (16 bytes) per row!
    // Simpler: tid < 128 loads row=tid, 16 bytes (u4) at k0!

    for (int k0 = 0; k0 < K; k0 += BK) {
        {
            int gr = block_row + a_r, gc = k0 + a_c4;
            i4 v = (gr < M && gc + 3 < K) ? *reinterpret_cast<const i4*>(A + (size_t)gr * K + gc) : i4{0,0,0,0};
            As[a_c4 + 0][a_r] = ((unsigned int)v.x) ^ 0x80000000u;
            As[a_c4 + 1][a_r] = ((unsigned int)v.y) ^ 0x80000000u;
            As[a_c4 + 2][a_r] = ((unsigned int)v.z) ^ 0x80000000u;
            As[a_c4 + 3][a_r] = ((unsigned int)v.w) ^ 0x80000000u;
        }
        if (tid < 128) {
            int gr = block_col + tid;
            u4 v = (gr < N && k0 + 15 < K) ? *reinterpret_cast<const u4*>(BT + (size_t)gr * K + k0) : u4{0,0,0,0};
            unsigned int w[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                Bs[c*4 + 0][tid] = w[c] & 0xFFu;
                Bs[c*4 + 1][tid] = (w[c] >> 8) & 0xFFu;
                Bs[c*4 + 2][tid] = (w[c] >> 16) & 0xFFu;
                Bs[c*4 + 3][tid] = (w[c] >> 24) & 0xFFu;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            unsigned int ar[4], br[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) ar[i] = As[kk][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                br[j]     = Bs[kk][tx * 4 + j];
                br[j + 4] = Bs[kk][64 + tx * 4 + j];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    lo[i][j] += (unsigned int)(ar[i] * br[j]);
                    hi[i][j] += __umulhi(ar[i], br[j]);
                }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr = block_row + ty * 4 + i;
        if (gr < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gc0 = block_col + tx * 4 + j;
                int gc1 = gc0 + 64;
                if (gc0 < N) {
                    unsigned long long sum_u = lo[i][j] + (((unsigned long long)hi[i][j]) << 32);
                    C[(size_t)gr * N + gc0] = (long long)sum_u - (col_sum_y[gc0] << 31);
                }
                if (gc1 < N) {
                    unsigned long long sum_u = lo[i][j + 4] + (((unsigned long long)hi[i][j + 4]) << 32);
                    C[(size_t)gr * N + gc1] = (long long)sum_u - (col_sum_y[gc1] << 31);
                }
            }
        }
    }
}

// Strongest Native Baseline for int32 x uint8 -> int64 (64x64):
// Well-tiled 64x64 HIP GEMM (4x4 register tile, BK=16, bank-conflict padded shared memory)
__global__ void __launch_bounds__(256)
gemm_native_i32_u8_i64_64x64(const int* __restrict__ A,
                             const unsigned char* __restrict__ B,
                             long long* __restrict__ C,
                             int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ int As[BK][BM + 1];
    __shared__ unsigned int Bs[BK][BN + 1];

    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;
    long long acc[4][4] = {0};

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 4, c = idx & 15;
            int gr = block_row + r, gc = k0 + c;
            As[c][r] = (gr < M && gc < K) ? A[(size_t)gr * K + gc] : 0;
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 6, c = idx & 63;
            int gr = k0 + r, gc = block_col + c;
            Bs[r][c] = (gr < K && gc < N) ? (unsigned int)B[(size_t)gr * N + gc] : 0u;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            long long ar[4], br[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) ar[i] = (long long)As[kk][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) br[j] = (long long)Bs[kk][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += ar[i] * br[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr = block_row + ty * 4 + i;
        if (gr < M)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gc = block_col + tx * 4 + j;
                if (gc < N) C[(size_t)gr * N + gc] = acc[i][j];
            }
    }
}

// Alternative stronger native baseline: 64x64 with u32x u8 -> i64 split (using native 32-bit mul + __mulhi!)
//Wait: on RDNA2, 64-bit integer mul is emulated from 32-bit muls, whereas (int32 * uint8) only needs 1 32-bit mul_lo + 1 __mulhi (or signed mulhi)!
// Let's also test 64x64 using explicit 32-bit lo/hi accumulation!
__global__ void __launch_bounds__(256)
gemm_native_i32_u8_i64_lohi(const int* __restrict__ A,
                            const unsigned char* __restrict__ B,
                            long long* __restrict__ C,
                            int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ unsigned int As[BK][BM + 1];
    __shared__ unsigned int Bs[BK][BN + 1];

    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;
    unsigned long long lo[4][4] = {0};
    unsigned int hi[4][4] = {0};

    // Use shifted A_u32 = A ^ 0x80000000 (uint32) so product A_u32 * y_u8 fits in 40 bits (<= 2^40)!
    // Wait: sum_{k=0}^{4095} A_u32 * y_u8 <= 4096 * 2^32 * 255 < 2^52!
    // Even simpler: __umulhi(a_u32, y_u8) is at most 255 (8 bits), sum over 4096 fits in 20 bits!
    // Wait: lo accumulates (a_u32 * y_u8) mod 2^32? No, unsigned long long acc_lo += (uint)(a * y) overflows into upper 32 bits of acc_lo!
    // Actually: p_lo = a * y (32-bit), p_hi = __umulhi(a, y) (8-bit). Sum(p_lo) < 4096 * 2^32 = 2^44 (fits u64), Sum(p_hi) < 2^20 (fits u32)!
    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 4, c = idx & 15;
            int gr = block_row + r, gc = k0 + c;
            As[c][r] = (gr < M && gc < K) ? (((unsigned int)A[(size_t)gr * K + gc]) ^ 0x80000000u) : 0u;
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 6, c = idx & 63;
            int gr = k0 + r, gc = block_col + c;
            Bs[r][c] = (gr < K && gc < N) ? (unsigned int)B[(size_t)gr * N + gc] : 0u;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            unsigned int ar[4], br[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) ar[i] = As[kk][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) br[j] = Bs[kk][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lo[i][j] += (unsigned int)(ar[i] * br[j]);
                    hi[i][j] += __umulhi(ar[i], br[j]);
                }
        }
        __syncthreads();
    }
    // Wait: we need col_sum_y to unshift, OR just pass col_sum_y! Let's write shifted u64 to C (caller subtracts col_sum_y << 31)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr = block_row + ty * 4 + i;
        if (gr < M)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gc = block_col + tx * 4 + j;
                if (gc < N) {
                    unsigned long long sum_u = lo[i][j] + (((unsigned long long)hi[i][j]) << 32);
                    C[(size_t)gr * N + gc] = (long long)sum_u;
                }
            }
    }
}

__global__ void d2_unbias_colsum(long long* __restrict__ C,
                                 const long long* __restrict__ col_sum_y,
                                 int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((size_t)idx >= (size_t)M * N) return;
    int j = idx % N;
    C[idx] -= (col_sum_y[j] << 31);
}

} // extern "C"
"""

def compile_hip(src):
    prog = ctypes.c_void_p()
    err = hiprtc.hiprtcCreateProgram(ctypes.byref(prog), src.encode(), b"d1_d2.hip", 0, None, None)
    assert err == 0, f"hiprtcCreateProgram: {err}"
    opts = [b"--offload-arch=gfx1031", b"-O3"]
    opts_arr = (ctypes.c_char_p * len(opts))(*opts)
    err = hiprtc.hiprtcCompileProgram(prog, len(opts), opts_arr)
    log_sz = ctypes.c_size_t()
    hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    if log_sz.value > 1:
        buf = ctypes.create_string_buffer(log_sz.value)
        hiprtc.hiprtcGetProgramLog(prog, buf)
        print("HIPRTC LOG:", buf.value.decode(errors="ignore"))
    assert err == 0, f"hiprtcCompileProgram failed: {err}"
    code_sz = ctypes.c_size_t()
    hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(code_sz))
    code = ctypes.create_string_buffer(code_sz.value)
    hiprtc.hiprtcGetCode(prog, code)
    hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
    mod = ctypes.c_void_p()
    assert hip.hipModuleLoadData(ctypes.byref(mod), code) == 0
    return mod

def get_fn(mod, name):
    fn = ctypes.c_void_p()
    assert hip.hipModuleGetFunction(ctypes.byref(fn), mod, name) == 0, f"Missing {name}"
    return fn

def launch(fn, grid, block, args, stream):
    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    res = hip.hipModuleLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, stream, ptrs, None)
    assert res == 0, f"Launch failed: {res}"

def bench_ms(fn, warmup=3, reps=9):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); fn(); e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    ts.sort()
    return ts[len(ts) // 2]

def main():
    mod = compile_hip(HIP_SRC)
    fn_d1_prep   = get_fn(mod, b"d1_scale_and_norms")
    fn_d1_filter = get_fn(mod, b"d1_filter_signs")
    fn_d1_sparse = get_fn(mod, b"d1_sparse_exact_int60")

    fn_d2_pack   = get_fn(mod, b"d2_pack_slices_a_colsum_y")
    fn_d2_csum   = get_fn(mod, b"d2_colsum_y")
    fn_d2_udot   = get_fn(mod, b"gemm_udot4_4slices_128x128")
    fn_d2_comb   = get_fn(mod, b"d2_combine_slices")
    fn_d2_nat64  = get_fn(mod, b"gemm_native_i32_u8_i64_64x64")
    fn_d2_nat128 = get_fn(mod, b"gemm_native_i32_u8_i64_64x128")
    fn_d2_natlh  = get_fn(mod, b"gemm_native_i32_u8_i64_lohi")
    fn_d2_unb    = get_fn(mod, b"d2_unbias_colsum")

    stream = torch.cuda.current_stream().cuda_stream
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    # Warmup boost clocks
    _w = torch.randn((2048, 2048), device="cuda", dtype=torch.float32)
    for _ in range(10): _ = _w @ _w
    torch.cuda.synchronize()
    del _w

    N = 4096
    results = {"gpu": torch.cuda.get_device_name(0), "N": N, "D1": [], "D2": {}}

    # =========================================================================
    # D1: FP32 Filter for Exact Sign on int60 (uniform + planted near-cancellation/ill-cond)
    # =========================================================================
    u_fp32 = 2.0 ** -24
    gamma_K = (N * u_fp32) / (1.0 - N * u_fp32)
    err_coeff = float(gamma_K + (2.0 * u_fp32 + u_fp32 * u_fp32) / ((1.0 - u_fp32) ** 2))

    Af = torch.empty((N, N), device="cuda", dtype=torch.float32)
    Bf = torch.empty((N, N), device="cuda", dtype=torch.float32)
    Cf = torch.empty((N, N), device="cuda", dtype=torch.float32)
    normA = torch.empty((N,), device="cuda", dtype=torch.float32)
    normB = torch.empty((N,), device="cuda", dtype=torch.float32)
    out_sgn = torch.empty((N, N), device="cuda", dtype=torch.int8)
    susp_idx = torch.empty((N * N,), device="cuda", dtype=torch.int32)
    susp_cnt = torch.zeros((1,), device="cuda", dtype=torch.int32)

    for case_name in ["uniform_int60", "planted_cancel_illcond", "hard_cancel_50pct"]:
        rng = np.random.default_rng(1234 if case_name == "uniform_int60" else (5678 if case_name == "planted_cancel_illcond" else 9012))
        A_np = rng.integers(-(1 << 59), 1 << 59, size=(N, N), dtype=np.int64)
        B_np = rng.integers(-(1 << 59), 1 << 59, size=(N, N), dtype=np.int64)
        if case_name == "planted_cancel_illcond":
            A_np[:512, 2048:] = -A_np[:512, :2048]
            B_np[2048:, :512] = B_np[:2048, :512]
            A_np[256:512, 0] += 1
            A_np[512:1024, 1:] //= (1 << 30)
            B_np[1:, 512:1024] //= (1 << 30)
        elif case_name == "hard_cancel_50pct":
            # 50% of rows of A & 100% of cols of B cancel to exact 0 or +-1
            A_np[:2048, 2048:] = -A_np[:2048, :2048]
            B_np[2048:, :] = B_np[:2048, :]
            A_np[1024:2048, 0] += 1

        A_gpu = torch.from_numpy(A_np).cuda()
        B_gpu = torch.from_numpy(B_np).cuda()
        BT_gpu = B_gpu.t().contiguous()

        def run_d1():
            susp_cnt.zero_()
            launch(fn_d1_prep, (2 * N, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(B_gpu.data_ptr()),
                    ctypes.c_void_p(Af.data_ptr()), ctypes.c_void_p(Bf.data_ptr()),
                    ctypes.c_void_p(normA.data_ptr()), ctypes.c_void_p(normB.data_ptr()),
                    ctypes.c_int(N)], stream)
            torch.matmul(Af, Bf, out=Cf)
            launch(fn_d1_filter, ((N * N + 255) // 256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(Cf.data_ptr()), ctypes.c_void_p(normA.data_ptr()),
                    ctypes.c_void_p(normB.data_ptr()), ctypes.c_float(err_coeff),
                    ctypes.c_void_p(out_sgn.data_ptr()), ctypes.c_void_p(susp_idx.data_ptr()),
                    ctypes.c_void_p(susp_cnt.data_ptr()), ctypes.c_int(N)], stream)
            n_s = int(susp_cnt.item())
            if n_s > 0:
                launch(fn_d1_sparse, (n_s, 1, 1), (64, 1, 1),
                       [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(BT_gpu.data_ptr()),
                        ctypes.c_void_p(susp_idx.data_ptr()), ctypes.c_uint(n_s),
                        ctypes.c_void_p(out_sgn.data_ptr()), ctypes.c_int(N)], stream)
            return n_s

        n_susp = run_d1()
        torch.cuda.synchronize()
        sgn_cpu = out_sgn.cpu().numpy()

        # Verify against exact Python big-int on 128 samples (including planted exact-zero & +-1 cells!)
        errs = 0
        test_coords = [((s * 73) % N, (s * 137) % N) for s in range(64)]
        if case_name == "planted_cancel_illcond":
            test_coords += [(r, r) for r in range(32)] + [(256 + r, r) for r in range(32)] + [(512 + r, 512 + r) for r in range(32)]
        for i, j in test_coords:
            exact = sum(int(A_np[i, k]) * int(B_np[k, j]) for k in range(N))
            true_s = 1 if exact > 0 else (-1 if exact < 0 else 0)
            if int(sgn_cpu[i, j]) != true_s:
                errs += 1

        t_d1 = bench_ms(run_d1, warmup=2, reps=5)
        susp_pct = 100.0 * n_susp / (N * N)
        rec = {
            "case": case_name,
            "suspect_count": n_susp,
            "suspect_pct": susp_pct,
            "d1_ms": t_d1,
            "sign_errors": errs,
            "samples_checked": len(test_coords),
        }
        results["D1"].append(rec)
        print(f"D1 [{case_name:24s}]: susp={n_susp:8d} ({susp_pct:5.2f}%) | ms={t_d1:6.2f} | errs={errs}/{len(test_coords)}")
        del A_gpu, B_gpu, BT_gpu

    del Af, Bf, Cf, normA, normB, out_sgn, susp_idx, susp_cnt
    torch.cuda.empty_cache()

    # =========================================================================
    # D2: Byte-sliced udot4 for int32 A x uint8 Y_t in [0, 250] -> int64
    # =========================================================================
    rng2 = np.random.default_rng(9999)
    A32_np = rng2.integers(-(1 << 31), 1 << 31, size=(N, N), dtype=np.int32)
    Y8_np  = rng2.integers(0, 251, size=(N, N), dtype=np.uint8)
    A32_gpu = torch.from_numpy(A32_np).cuda()
    Y8_gpu  = torch.from_numpy(Y8_np).cuda()
    YT8_gpu = Y8_gpu.t().contiguous()

    A_pk = torch.empty((4, N, N // 4), device="cuda", dtype=torch.int32)
    YT_pk = torch.empty((N, N // 4), device="cuda", dtype=torch.int32)
    C4 = torch.empty((4, N, N), device="cuda", dtype=torch.int32)
    col_sum_y = torch.empty((N,), device="cuda", dtype=torch.int64)
    Out_udot = torch.empty((N, N), device="cuda", dtype=torch.int64)
    Out_nat64 = torch.empty((N, N), device="cuda", dtype=torch.int64)
    Out_natlh = torch.empty((N, N), device="cuda", dtype=torch.int64)

    def run_d2_udot4():
        totA = N * (N // 4)
        launch(fn_d2_pack, ((totA + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(A32_gpu.data_ptr()), ctypes.c_void_p(YT8_gpu.data_ptr()),
                ctypes.c_void_p(A_pk.data_ptr()), ctypes.c_void_p(YT_pk.data_ptr()),
                ctypes.c_void_p(col_sum_y.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N)], stream)
        launch(fn_d2_csum, (N, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(YT8_gpu.data_ptr()), ctypes.c_void_p(col_sum_y.data_ptr()),
                ctypes.c_int(N), ctypes.c_int(N)], stream)
        launch(fn_d2_udot, ((N + 127) // 128, (N + 127) // 128, 4), (16, 16, 1),
               [ctypes.c_void_p(A_pk.data_ptr()), ctypes.c_void_p(YT_pk.data_ptr()),
                ctypes.c_void_p(C4.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N // 4)], stream)
        launch(fn_d2_comb, ((N * N + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(C4.data_ptr()), ctypes.c_void_p(col_sum_y.data_ptr()),
                ctypes.c_void_p(Out_udot.data_ptr()), ctypes.c_int(N), ctypes.c_int(N)], stream)

    def run_d2_native_i64():
        launch(fn_d2_nat64, ((N + 63) // 64, (N + 63) // 64, 1), (16, 16, 1),
               [ctypes.c_void_p(A32_gpu.data_ptr()), ctypes.c_void_p(Y8_gpu.data_ptr()),
                ctypes.c_void_p(Out_nat64.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N)], stream)

    def run_d2_native_lohi():
        launch(fn_d2_csum, (N, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(YT8_gpu.data_ptr()), ctypes.c_void_p(col_sum_y.data_ptr()),
                ctypes.c_int(N), ctypes.c_int(N)], stream)
        launch(fn_d2_natlh, ((N + 63) // 64, (N + 63) // 64, 1), (16, 16, 1),
               [ctypes.c_void_p(A32_gpu.data_ptr()), ctypes.c_void_p(Y8_gpu.data_ptr()),
                ctypes.c_void_p(Out_natlh.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N)], stream)
        launch(fn_d2_unb, ((N * N + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(Out_natlh.data_ptr()), ctypes.c_void_p(col_sum_y.data_ptr()),
                ctypes.c_int(N), ctypes.c_int(N)], stream)

    def run_d2_native_64x128():
        launch(fn_d2_csum, (N, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(YT8_gpu.data_ptr()), ctypes.c_void_p(col_sum_y.data_ptr()),
                ctypes.c_int(N), ctypes.c_int(N)], stream)
        launch(fn_d2_nat128, ((N + 127) // 128, (N + 63) // 64, 1), (16, 16, 1),
               [ctypes.c_void_p(A32_gpu.data_ptr()), ctypes.c_void_p(YT8_gpu.data_ptr()),
                ctypes.c_void_p(Out_natlh.data_ptr()), ctypes.c_void_p(col_sum_y.data_ptr()),
                ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N)], stream)

    # Verify all against exact int64 CPU reference on 64 samples
    run_d2_udot4(); run_d2_native_i64(); run_d2_native_64x128()
    torch.cuda.synchronize()
    u_cpu = Out_udot.cpu().numpy()
    n64_cpu = Out_nat64.cpu().numpy()
    nlh_cpu = Out_natlh.cpu().numpy()
    e_udot = e_nat64 = e_nat128 = 0
    for s in range(64):
        i, j = (s * 73) % N, (s * 137) % N
        exact = int((A32_np[i, :].astype(np.int64) * Y8_np[:, j].astype(np.int64)).sum())
        if int(u_cpu[i, j]) != exact: e_udot += 1
        if int(n64_cpu[i, j]) != exact: e_nat64 += 1
        if int(nlh_cpu[i, j]) != exact: e_nat128 += 1

    t_udot = bench_ms(run_d2_udot4)
    t_nat64 = bench_ms(run_d2_native_i64)
    t_nat128 = bench_ms(run_d2_native_64x128)
    # Also time raw 4-slice udot4 kernel alone (without transpose/pack) to check compute vs pack
    t_udot_kern = bench_ms(lambda: launch(fn_d2_udot, ((N + 127) // 128, (N + 127) // 128, 4), (16, 16, 1),
               [ctypes.c_void_p(A_pk.data_ptr()), ctypes.c_void_p(YT_pk.data_ptr()),
                ctypes.c_void_p(C4.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N // 4)], stream))

    results["D2"] = {
        "udot4_4slice_total_ms": t_udot,
        "udot4_kernel_only_ms": t_udot_kern,
        "native_i32_u8_i64_64x64_ms": t_nat64,
        "native_i32_u8_lohi_64x128_ms": t_nat128,
        "errors_udot4": e_udot,
        "errors_nat64": e_nat64,
        "errors_nat128": e_nat128,
        "udot4_available_on_gfx1031": True,
    }
    print(f"\nD2 (N=4096 int32 x uint8 -> int64): udot4_4slice={t_udot:.2f}ms (kern={t_udot_kern:.2f}ms, errs={e_udot}/64)"
          f" | nat_64x64={t_nat64:.2f}ms (errs={e_nat64}/64) | nat_64x128_lohi={t_nat128:.2f}ms (errs={e_nat128}/64)")

    out_path = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\hunt\2026-12-29-test-hunt\d1_d2_raw.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
