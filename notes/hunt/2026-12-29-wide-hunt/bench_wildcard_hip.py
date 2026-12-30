# bench_wildcard_hip.py
# H2 Execution Falsifier for Wide-Hunt Draw #5 Card W1:
#   Byte-Rotated v_dot4 M31 DFT / RS Encoding on AMD Radeon RX 6750 XT (gfx1031)
# Computes y[b, i] = sum_{t=0}^{K-1} a[b, t] * w[i, t] mod (2^31 - 1)
#   B = 16384, K = 64, M = 256, random < M31 = 2^31 - 1 (+ edge inputs M31-1, 0, 1!)
# Compares:
#   1. Card W1: Byte-rotated __builtin_amdgcn_udot4 (4 uint32 accumulators, zero mid-fold!)
#   2. Baseline A: Well-tiled native mul_lo/hi_u32 (exact 64-bit accum, single final fold)
#   3. Baseline B: Well-tiled 2-limb mul_u32_u24 (exact uint32 16+15 split)

import ctypes
import glob
import json
import os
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
struct __align__(16) u4 { unsigned int x, y, z, w; };

__device__ __forceinline__ unsigned int fold_m31(unsigned long long s) {
    // s can be up to ~2^63 -> two 31-bit folds guarantee result in [0, M31]
    const unsigned int M31 = 0x7FFFFFFFu;
    unsigned long long lo = s & M31;
    unsigned long long hi = s >> 31;
    s = lo + hi;
    s = (s & M31) + (s >> 31);
    s = (s & M31) + (s >> 31);
    unsigned int r = (unsigned int)s;
    return (r == M31) ? 0u : r;
}

__device__ __forceinline__ unsigned int rotl31(unsigned int x, int s) {
    return ((x << s) | (x >> (31 - s))) & 0x7FFFFFFFu;
}

extern "C" {

// Pre-pack W (M x K uint32) into W_m[4][M][K] where W_m[m][i][t] packs byte m of rotl31(w, 8*j) for j=0..3
__global__ void pack_w_dot4(const unsigned int* __restrict__ W,
                            unsigned int* __restrict__ W_pk,
                            int M, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = M * K;
    if (idx >= tot) return;
    unsigned int w = W[idx];
    unsigned int r0 = w;
    unsigned int r1 = rotl31(w, 8);
    unsigned int r2 = rotl31(w, 16);
    unsigned int r3 = rotl31(w, 24);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int sh = m * 8;
        unsigned int d0 = (r0 >> sh) & 0xFFu;
        unsigned int d1 = (r1 >> sh) & 0xFFu;
        unsigned int d2 = (r2 >> sh) & 0xFFu;
        unsigned int d3 = (r3 >> sh) & 0xFFu;
        // Store interleaved as W_pk[idx * 4 + m] OR plane-major W_pk[m * tot + idx]
        W_pk[(size_t)m * tot + idx] = d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);
    }
}

// ============================================================================
// Card W1: Byte-Rotated v_dot4_u32_u8 M31 GEMM (BM=64, BN=64, BK=64)
// Since K=64 is fixed and small, load the entire A tile (64x64) or chunk BK=16!
// Let's use 128x64 or 64x64 with 256 threads (4x4 outputs/thread) and BK=32!
// ============================================================================
__global__ void __launch_bounds__(256)
m31_udot4_64x64(const unsigned int* __restrict__ A,
                const unsigned int* __restrict__ W_pk,
                unsigned int* __restrict__ Y,
                int B, int M, int K) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ unsigned int As[BK][BM + 1];
    __shared__ unsigned int Ws[4][BK][BN + 1];

    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int brow = blockIdx.y * BM, bcol = blockIdx.x * BN;

    unsigned int acc0[4][4] = {0};
    unsigned int acc1[4][4] = {0};
    unsigned int acc2[4][4] = {0};
    unsigned int acc3[4][4] = {0};

    size_t MK = (size_t)M * K;
    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load A: 64 rows x 16 cols = 1024 uints -> 4 loads/thread
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 4, c = idx & 15;
            As[c][r] = A[(size_t)(brow + r) * K + (k0 + c)];
        }
        // Load W_pk: 4 planes x 64 rows x 16 cols
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 4, c = idx & 15;
            size_t off = (size_t)(bcol + r) * K + (k0 + c);
            Ws[0][c][r] = W_pk[0 * MK + off];
            Ws[1][c][r] = W_pk[1 * MK + off];
            Ws[2][c][r] = W_pk[2 * MK + off];
            Ws[3][c][r] = W_pk[3 * MK + off];
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            unsigned int ar[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) ar[i] = As[kk][ty * 4 + i];
            unsigned int w0[4], w1[4], w2[4], w3[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                w0[j] = Ws[0][kk][tx * 4 + j];
                w1[j] = Ws[1][kk][tx * 4 + j];
                w2[j] = Ws[2][kk][tx * 4 + j];
                w3[j] = Ws[3][kk][tx * 4 + j];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc0[i][j] = __builtin_amdgcn_udot4(ar[i], w0[j], acc0[i][j], false);
                    acc1[i][j] = __builtin_amdgcn_udot4(ar[i], w1[j], acc1[i][j], false);
                    acc2[i][j] = __builtin_amdgcn_udot4(ar[i], w2[j], acc2[i][j], false);
                    acc3[i][j] = __builtin_amdgcn_udot4(ar[i], w3[j], acc3[i][j], false);
                }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr = brow + ty * 4 + i;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int gc = bcol + tx * 4 + j;
            unsigned long long sum = (unsigned long long)acc0[i][j]
                                   + ((unsigned long long)acc1[i][j] << 8)
                                   + ((unsigned long long)acc2[i][j] << 16)
                                   + ((unsigned long long)acc3[i][j] << 24);
            Y[(size_t)gr * M + gc] = fold_m31(sum);
        }
    }
}

// ============================================================================
// Card W1 (optimized 64x128 tile? Or 128x64 with u4 loads & 4x8 reg tile)
// ============================================================================
__global__ void __launch_bounds__(256)
m31_udot4_128x64(const unsigned int* __restrict__ A,
                 const unsigned int* __restrict__ W_pk,
                 unsigned int* __restrict__ Y,
                 int B, int M, int K) {
    constexpr int BM = 128, BN = 64, BK = 16;
    __shared__ unsigned int As[BK][BM + 4];
    __shared__ unsigned int Ws[4][BK][BN + 4];

    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int brow = blockIdx.y * BM, bcol = blockIdx.x * BN;
    int a_r = tid >> 2, a_c4 = (tid & 3) << 2;

    unsigned int acc0[8][4] = {0}, acc1[8][4] = {0}, acc2[8][4] = {0}, acc3[8][4] = {0};
    size_t MK = (size_t)M * K;
    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = a_r + s * 64;
            u4 v = *reinterpret_cast<const u4*>(A + (size_t)(brow + r) * K + (k0 + a_c4));
            As[a_c4+0][r] = v.x; As[a_c4+1][r] = v.y; As[a_c4+2][r] = v.z; As[a_c4+3][r] = v.w;
        }
        {
            u4 v0 = *reinterpret_cast<const u4*>(W_pk + 0*MK + (size_t)(bcol + a_r)*K + (k0 + a_c4));
            u4 v1 = *reinterpret_cast<const u4*>(W_pk + 1*MK + (size_t)(bcol + a_r)*K + (k0 + a_c4));
            u4 v2 = *reinterpret_cast<const u4*>(W_pk + 2*MK + (size_t)(bcol + a_r)*K + (k0 + a_c4));
            u4 v3 = *reinterpret_cast<const u4*>(W_pk + 3*MK + (size_t)(bcol + a_r)*K + (k0 + a_c4));
            Ws[0][a_c4+0][a_r]=v0.x; Ws[0][a_c4+1][a_r]=v0.y; Ws[0][a_c4+2][a_r]=v0.z; Ws[0][a_c4+3][a_r]=v0.w;
            Ws[1][a_c4+0][a_r]=v1.x; Ws[1][a_c4+1][a_r]=v1.y; Ws[1][a_c4+2][a_r]=v1.z; Ws[1][a_c4+3][a_r]=v1.w;
            Ws[2][a_c4+0][a_r]=v2.x; Ws[2][a_c4+1][a_r]=v2.y; Ws[2][a_c4+2][a_r]=v2.z; Ws[2][a_c4+3][a_r]=v2.w;
            Ws[3][a_c4+0][a_r]=v3.x; Ws[3][a_c4+1][a_r]=v3.y; Ws[3][a_c4+2][a_r]=v3.z; Ws[3][a_c4+3][a_r]=v3.w;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            u4 a0 = *reinterpret_cast<const u4*>(&As[kk][ty * 4]);
            u4 a1 = *reinterpret_cast<const u4*>(&As[kk][ty * 4 + 64]);
            unsigned int ar[8] = {a0.x,a0.y,a0.z,a0.w, a1.x,a1.y,a1.z,a1.w};
            u4 w0 = *reinterpret_cast<const u4*>(&Ws[0][kk][tx * 4]);
            u4 w1 = *reinterpret_cast<const u4*>(&Ws[1][kk][tx * 4]);
            u4 w2 = *reinterpret_cast<const u4*>(&Ws[2][kk][tx * 4]);
            u4 w3 = *reinterpret_cast<const u4*>(&Ws[3][kk][tx * 4]);
            unsigned int br0[4]={w0.x,w0.y,w0.z,w0.w}, br1[4]={w1.x,w1.y,w1.z,w1.w};
            unsigned int br2[4]={w2.x,w2.y,w2.z,w2.w}, br3[4]={w3.x,w3.y,w3.z,w3.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc0[i][j] = __builtin_amdgcn_udot4(ar[i], br0[j], acc0[i][j], false);
                    acc1[i][j] = __builtin_amdgcn_udot4(ar[i], br1[j], acc1[i][j], false);
                    acc2[i][j] = __builtin_amdgcn_udot4(ar[i], br2[j], acc2[i][j], false);
                    acc3[i][j] = __builtin_amdgcn_udot4(ar[i], br3[j], acc3[i][j], false);
                }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int bi = 0; bi < 2; ++bi)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int gr = brow + bi * 64 + ty * 4 + i;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gc = bcol + tx * 4 + j;
                int ii = bi * 4 + i;
                unsigned long long sum = (unsigned long long)acc0[ii][j]
                                       + ((unsigned long long)acc1[ii][j] << 8)
                                       + ((unsigned long long)acc2[ii][j] << 16)
                                       + ((unsigned long long)acc3[ii][j] << 24);
                Y[(size_t)gr * M + gc] = fold_m31(sum);
            }
        }
}

// ============================================================================
// Baseline A: Well-tiled mul_lo/hi_u32 (exact 64-bit accum, 128x64 tile!)
// ============================================================================
__global__ void __launch_bounds__(256)
m31_mul_lohi_128x64(const unsigned int* __restrict__ A,
                    const unsigned int* __restrict__ W,
                    unsigned int* __restrict__ Y,
                    int B, int M, int K) {
    constexpr int BM = 128, BN = 64, BK = 16;
    __shared__ unsigned int As[BK][BM + 4];
    __shared__ unsigned int Ws[BK][BN + 4];

    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int brow = blockIdx.y * BM, bcol = blockIdx.x * BN;
    int a_r = tid >> 2, a_c4 = (tid & 3) << 2;

    unsigned long long alo[8][4] = {0};
    unsigned long long ahi[8][4] = {0};

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = a_r + s * 64;
            u4 v = *reinterpret_cast<const u4*>(A + (size_t)(brow + r) * K + (k0 + a_c4));
            As[a_c4+0][r] = v.x; As[a_c4+1][r] = v.y; As[a_c4+2][r] = v.z; As[a_c4+3][r] = v.w;
        }
        {
            u4 v = *reinterpret_cast<const u4*>(W + (size_t)(bcol + a_r) * K + (k0 + a_c4));
            Ws[a_c4+0][a_r]=v.x; Ws[a_c4+1][a_r]=v.y; Ws[a_c4+2][a_r]=v.z; Ws[a_c4+3][a_r]=v.w;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            u4 a0 = *reinterpret_cast<const u4*>(&As[kk][ty * 4]);
            u4 a1 = *reinterpret_cast<const u4*>(&As[kk][ty * 4 + 64]);
            unsigned int ar[8] = {a0.x,a0.y,a0.z,a0.w, a1.x,a1.y,a1.z,a1.w};
            u4 w0 = *reinterpret_cast<const u4*>(&Ws[kk][tx * 4]);
            unsigned int br[4] = {w0.x,w0.y,w0.z,w0.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned int p_lo = ar[i] * br[j];
                    unsigned int p_hi = __umulhi(ar[i], br[j]);
                    alo[i][j] += p_lo;
                    ahi[i][j] += p_hi;
                }
        }
        __syncthreads();
    }
    // Use exact 32-bit fold on (alo mod M31) + 2*(ahi mod M31) (since 2^32 == 2 mod M31)
    #pragma unroll
    for (int bi = 0; bi < 2; ++bi)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int gr = brow + bi * 64 + ty * 4 + i;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gc = bcol + tx * 4 + j;
                int ii = bi * 4 + i;
                unsigned long long s = (unsigned long long)fold_m31(alo[ii][j])
                                     + 2ULL * (unsigned long long)fold_m31(ahi[ii][j]);
                Y[(size_t)gr * M + gc] = fold_m31(s);
            }
        }
}

// Baseline A2: Ultra-fast exact mul_lo/hi_u32 with 32-bit Barrett/M31 per-step fold?
// Even faster native baseline: accumulate lo in uint64_t and hi in uint32_t with fold inside BK=4!
// Wait: max(a_hi_prod) < 2^30 -> 3 products < 3 * 2^30 < 2^32.
// With K=64, simplest & fastest genuine HIP baseline: use 128-bit or unsigned int lo+hi w/ 2-term chunk?
// Actually v_mad_u64_u32 exists on gfx1031! Let's add it as Baseline A2!
__global__ void __launch_bounds__(256)
m31_mul_lohi_u64_128x64(const unsigned int* __restrict__ A,
                        const unsigned int* __restrict__ W,
                        unsigned int* __restrict__ Y,
                        int B, int M, int K) {
    constexpr int BM = 128, BN = 64, BK = 16;
    __shared__ unsigned int As[BK][BM + 4];
    __shared__ unsigned int Ws[BK][BN + 4];
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int brow = blockIdx.y * BM, bcol = blockIdx.x * BN;
    int a_r = tid >> 2, a_c4 = (tid & 3) << 2;
    unsigned long long lo[8][4] = {0};
    unsigned long long hi[8][4] = {0}; // 16-bit chunk carry? Keep uint64_t hi for exactness; fold every 16 via uint32 if desired
    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = a_r + s * 64;
            u4 v = *reinterpret_cast<const u4*>(A + (size_t)(brow + r) * K + (k0 + a_c4));
            As[a_c4+0][r] = v.x; As[a_c4+1][r] = v.y; As[a_c4+2][r] = v.z; As[a_c4+3][r] = v.w;
        }
        {
            u4 v = *reinterpret_cast<const u4*>(W + (size_t)(bcol + a_r) * K + (k0 + a_c4));
            Ws[a_c4+0][a_r]=v.x; Ws[a_c4+1][a_r]=v.y; Ws[a_c4+2][a_r]=v.z; Ws[a_c4+3][a_r]=v.w;
        }
        __syncthreads();
        // Split each K=16 into 4 chunks of 4; in each chunk accumulate lo/hi in uint32? No, 4*2^30 = 2^32 overflows!
        // Use uint64_t sum of (a*b) mod 2^64 (wait: 64 * 2^62 = 2^68, overflows uint64 by 4 bits).
        // So fold (s & M31) + (s >> 31) every 4 terms? Even cheaper: 2 accumulators s0, s1 (32 terms each -> 2^67 still overflows).
        // 4-step chunk: 4 * (2^31-1)^2 < 4 * 2^62 = 2^64!! (STRICTLY < 2^64! Fits uint64_t with ZERO carry!)
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            unsigned long long chunk[8][4] = {0};
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                int k = c * 4 + kk;
                u4 a0 = *reinterpret_cast<const u4*>(&As[k][ty * 4]);
                u4 a1 = *reinterpret_cast<const u4*>(&As[k][ty * 4 + 64]);
                unsigned int ar[8] = {a0.x,a0.y,a0.z,a0.w, a1.x,a1.y,a1.z,a1.w};
                u4 w0 = *reinterpret_cast<const u4*>(&Ws[k][tx * 4]);
                unsigned int br[4] = {w0.x,w0.y,w0.z,w0.w};
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        chunk[i][j] += (unsigned long long)ar[i] * (unsigned long long)br[j];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned int f = fold_m31(chunk[i][j]);
                    lo[i][j] += f;
                }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int bi = 0; bi < 2; ++bi)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int gr = brow + bi * 64 + ty * 4 + i;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gc = bcol + tx * 4 + j;
                Y[(size_t)gr * M + gc] = fold_m31(lo[bi*4+i][j]);
            }
        }
}

// ============================================================================
// Baseline B: Well-tiled 2-limb mul_u32_u24 (split w into 16+15 bits, use __mul24!)
// On RDNA2 (gfx1031), v_mul_u32_u24 is FULL-rate 32-bit!
// w = w_lo + w_hi * 2^16 (w_lo < 2^16, w_hi < 2^15).
// Split a = a_lo + a_hi * 2^16 (a_lo < 2^16, a_hi < 2^15).
// Then a*w = (a_lo*w_lo) + (a_lo*w_hi + a_hi*w_lo)*2^16 + (a_hi*w_hi)*2^32
// With 2^31 == 1: (a_hi*w_hi)*2^32 == 2*(a_hi*w_hi) mod M31!
// And each product <= 2^32 - 2^17; sum over K=64 fits in 38 bits! Use 2x24 -> wait: 2x16+15 fits in u24!
// Even better: 4 full-rate __mul24 ops per term, ZERO __umulhi!
// ============================================================================
__global__ void __launch_bounds__(256)
m31_mul24_128x64(const unsigned int* __restrict__ A,
                 const unsigned int* __restrict__ W,
                 unsigned int* __restrict__ Y,
                 int B, int M, int K) {
    constexpr int BM = 128, BN = 64, BK = 16;
    __shared__ unsigned int Alo[BK][BM + 4], Ahi[BK][BM + 4];
    __shared__ unsigned int Wlo[BK][BN + 4], Whi[BK][BN + 4];

    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int brow = blockIdx.y * BM, bcol = blockIdx.x * BN;
    int a_r = tid >> 2, a_c4 = (tid & 3) << 2;

    unsigned int s0[8][4] = {0}, s1[8][4] = {0}, s2[8][4] = {0};
    // Wait: max(a_lo * w_lo) = (2^16-1)^2 < 2^32; K=64 -> sum < 2^38! So reduce/carry every 16 steps OR accumulate u32 + periodic carry!
    // Even simpler: for K=64, mid = a_lo*w_hi + a_hi*w_lo < 2 * 2^31 = 2^32 -> max sum < 2^38!
    // Accumulate in uint32_t inside BK=16? No, 16 * 2^32 = 2^36!
    // Split at 15+16? Still > 2^32 after 16 steps.
    // Instead: fold into uint64_t every 16 steps (or use 16-step inner sum of u32 for a_hi*w_hi < 2^30 -> 16*2^30=2^34).
    // Wait: if we do 2*15-bit? 30 bits -> 16 terms = 2^34. Better: accumulate in uint64_t directly? No, on RDNA2 uint64 add is 2 ops (v_add_co + v_add_co_ci).
    // Use __mul24 + v_add_co_u32 + v_addc_co_u32 (64-bit add, 2 full-rate VALU ops):
    unsigned long long acc0[8][4] = {0}, acc1[8][4] = {0}, acc2[8][4] = {0};
    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = a_r + s * 64;
            u4 v = *reinterpret_cast<const u4*>(A + (size_t)(brow + r) * K + (k0 + a_c4));
            unsigned int x[4] = {v.x,v.y,v.z,v.w};
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                Alo[a_c4+c][r] = x[c] & 0xFFFFu;
                Ahi[a_c4+c][r] = x[c] >> 16;
            }
        }
        {
            u4 v = *reinterpret_cast<const u4*>(W + (size_t)(bcol + a_r) * K + (k0 + a_c4));
            unsigned int x[4] = {v.x,v.y,v.z,v.w};
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                Wlo[a_c4+c][a_r] = x[c] & 0xFFFFu;
                Whi[a_c4+c][a_r] = x[c] >> 16;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            unsigned int al[8], ah[8], wl[4], wh[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                al[i]   = Alo[kk][ty*4+i];    ah[i]   = Ahi[kk][ty*4+i];
                al[i+4] = Alo[kk][ty*4+64+i]; ah[i+4] = Ahi[kk][ty*4+64+i];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wl[j] = Wlo[kk][tx*4+j]; wh[j] = Whi[kk][tx*4+j];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc0[i][j] += (unsigned int)(al[i] * wl[j]);
                    acc1[i][j] += (unsigned int)(al[i] * wh[j]);
                    acc1[i][j] += (unsigned int)(ah[i] * wl[j]);
                    acc2[i][j] += (unsigned int)(ah[i] * wh[j]);
                }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int bi = 0; bi < 2; ++bi)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int gr = brow + bi * 64 + ty * 4 + i;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gc = bcol + tx * 4 + j;
                int ii = bi * 4 + i;
                unsigned long long s = fold_m31(acc0[ii][j])
                                     + fold_m31(acc1[ii][j] << 16)
                                     + 2ULL * fold_m31(acc2[ii][j]);
                // Wait: acc1 << 16 could overflow uint64 if acc1 >= 2^48; max acc1 = 64 * 2 * 2^31 = 2^38 -> <<16 is 2^54 (SAFE!)
                Y[(size_t)gr * M + gc] = fold_m31(s);
            }
        }
}

// Note: also test an ultra-lean 2-limb mul24 kernel using 2-limb 16+15 split where we fold ONLY with uint32
// and periodic carry? No, let's also write a 128x64 mul_lohi where lo/hi is accumulated directly in u32+u32?
// Wait: max(a*w) < 2^62. With 64 terms, sum <= 2^68. Using 2x2-word (__umulhi + add with carry) takes 4 ops!
// On RDNA2, m31_udot4_128x64 uses 4 full-rate udot4 ops = 4 ops/term! Let's measure ALL THREE honestly!
} // extern "C"
"""

def compile_hip(src):
    prog = ctypes.c_void_p()
    assert hiprtc.hiprtcCreateProgram(ctypes.byref(prog), src.encode(), b"w1.hip", 0, None, None) == 0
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

def bench_ms(fn, warmup=5, reps=15):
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
    fn_pack  = get_fn(mod, b"pack_w_dot4")
    fn_ud64  = get_fn(mod, b"m31_udot4_64x64")
    fn_ud128 = get_fn(mod, b"m31_udot4_128x64")
    fn_lohi  = get_fn(mod, b"m31_mul_lohi_128x64")
    fn_lohi2 = get_fn(mod, b"m31_mul_lohi_u64_128x64")
    fn_m24   = get_fn(mod, b"m31_mul24_128x64")

    stream = torch.cuda.current_stream().cuda_stream
    M31 = (1 << 31) - 1
    B, K, M = 16384, 64, 256
    rng = np.random.default_rng(20261229)
    A_np = rng.integers(0, M31, size=(B, K), dtype=np.uint32)
    W_np = rng.integers(0, M31, size=(M, K), dtype=np.uint32)
    # Plant extreme edge rows/cols (ALL M31-1, 0, 1) to test overflow & reduction exactness!
    A_np[0, :] = M31 - 1
    W_np[0, :] = M31 - 1
    A_np[1, :] = 0
    W_np[1, :] = 1
    A_np[2, ::2] = M31 - 1; A_np[2, 1::2] = 0x7FFFFFFE

    A_g = torch.from_numpy(A_np.view(np.int32)).cuda()
    W_g = torch.from_numpy(W_np.view(np.int32)).cuda()
    W_pk = torch.empty((4, M, K), device="cuda", dtype=torch.int32)
    Y_ud64  = torch.empty((B, M), device="cuda", dtype=torch.int32)
    Y_ud128 = torch.empty((B, M), device="cuda", dtype=torch.int32)
    Y_lohi  = torch.empty((B, M), device="cuda", dtype=torch.int32)
    Y_lohi2 = torch.empty((B, M), device="cuda", dtype=torch.int32)
    Y_m24   = torch.empty((B, M), device="cuda", dtype=torch.int32)

    launch(fn_pack, ((M * K + 255) // 256, 1, 1), (256, 1, 1),
           [ctypes.c_void_p(W_g.data_ptr()), ctypes.c_void_p(W_pk.data_ptr()), ctypes.c_int(M), ctypes.c_int(K)], stream)
    run_ud64  = lambda: launch(fn_ud64,  (M // 64, B // 64, 1),  (16, 16, 1), [ctypes.c_void_p(A_g.data_ptr()), ctypes.c_void_p(W_pk.data_ptr()), ctypes.c_void_p(Y_ud64.data_ptr()),  ctypes.c_int(B), ctypes.c_int(M), ctypes.c_int(K)], stream)
    run_ud128 = lambda: launch(fn_ud128, (M // 64, B // 128, 1), (16, 16, 1), [ctypes.c_void_p(A_g.data_ptr()), ctypes.c_void_p(W_pk.data_ptr()), ctypes.c_void_p(Y_ud128.data_ptr()), ctypes.c_int(B), ctypes.c_int(M), ctypes.c_int(K)], stream)
    run_lohi  = lambda: launch(fn_lohi,  (M // 64, B // 128, 1), (16, 16, 1), [ctypes.c_void_p(A_g.data_ptr()), ctypes.c_void_p(W_g.data_ptr()),  ctypes.c_void_p(Y_lohi.data_ptr()),  ctypes.c_int(B), ctypes.c_int(M), ctypes.c_int(K)], stream)
    run_lohi2 = lambda: launch(fn_lohi2, (M // 64, B // 128, 1), (16, 16, 1), [ctypes.c_void_p(A_g.data_ptr()), ctypes.c_void_p(W_g.data_ptr()),  ctypes.c_void_p(Y_lohi2.data_ptr()), ctypes.c_int(B), ctypes.c_int(M), ctypes.c_int(K)], stream)
    run_m24   = lambda: launch(fn_m24,   (M // 64, B // 128, 1), (16, 16, 1), [ctypes.c_void_p(A_g.data_ptr()), ctypes.c_void_p(W_g.data_ptr()),  ctypes.c_void_p(Y_m24.data_ptr()),   ctypes.c_int(B), ctypes.c_int(M), ctypes.c_int(K)], stream)

    # Exact verification against CPU uint64_t / Python int reference
    run_ud64(); run_ud128(); run_lohi(); run_lohi2(); run_m24()
    torch.cuda.synchronize()
    checks = {}
    for name, ten in [("udot4_64x64", Y_ud64), ("udot4_128x64", Y_ud128), ("mul_lohi_128x64", Y_lohi), ("mul_lohi_chunk4", Y_lohi2), ("mul24_128x64", Y_m24)]:
        cpu = ten.cpu().numpy().view(np.uint32)
        errs = 0
        for b in [0, 1, 2, 3, 17, 127, 512, 8191, 16383]:
            for i in [0, 1, 2, 13, 63, 128, 255]:
                exact = sum(int(A_np[b, t]) * int(W_np[i, t]) for t in range(K)) % M31
                if int(cpu[b, i]) != exact:
                    errs += 1
        checks[name] = errs

    ref_full = Y_lohi.cpu().numpy().view(np.uint32)
    diff_full = {
        "udot4_64x64_vs_lohi":  int(np.sum(Y_ud64.cpu().numpy().view(np.uint32)  != ref_full)),
        "udot4_128x64_vs_lohi": int(np.sum(Y_ud128.cpu().numpy().view(np.uint32) != ref_full)),
        "mul_lohi_chunk4_vs_lohi": int(np.sum(Y_lohi2.cpu().numpy().view(np.uint32) != ref_full)),
        "mul24_128x64_vs_lohi": int(np.sum(Y_m24.cpu().numpy().view(np.uint32)   != ref_full)),
    }

    t_ud64  = bench_ms(run_ud64)
    t_ud128 = bench_ms(run_ud128)
    t_lohi  = bench_ms(run_lohi)
    t_lohi2 = bench_ms(run_lohi2)
    t_m24   = bench_ms(run_m24)
    t_pack  = bench_ms(lambda: launch(fn_pack, ((M * K + 255) // 256, 1, 1), (256, 1, 1),
                      [ctypes.c_void_p(W_g.data_ptr()), ctypes.c_void_p(W_pk.data_ptr()), ctypes.c_int(M), ctypes.c_int(K)], stream))

    best_base = min(t_lohi, t_lohi2, t_m24)
    best_udot = min(t_ud64, t_ud128)
    res = {
        "gpu": torch.cuda.get_device_name(0),
        "B": B, "K": K, "M": M,
        "pack_w_ms": t_pack,
        "udot4_64x64_ms": t_ud64,
        "udot4_128x64_ms": t_ud128,
        "mul_lohi_128x64_ms": t_lohi,
        "mul_lohi_chunk4_ms": t_lohi2,
        "mul24_128x64_ms": t_m24,
        "speedup_vs_best_base": best_base / best_udot,
        "sample_errors": checks,
        "full_4M_diffs_vs_lohi": diff_full,
    }
    print(f"=== W1: Byte-Rotated v_dot4 M31 GEMM on {res['gpu']} (B={B}, K={K}, M={M}) ===")
    print(f"  pack_w          : {t_pack:.4f} ms")
    print(f"  udot4_64x64     : {t_ud64:.4f} ms | sample_errs={checks['udot4_64x64']} | diff_4M={diff_full['udot4_64x64_vs_lohi']}")
    print(f"  udot4_128x64    : {t_ud128:.4f} ms | sample_errs={checks['udot4_128x64']} | diff_4M={diff_full['udot4_128x64_vs_lohi']}")
    print(f"  mul_lohi_128x64 : {t_lohi:.4f} ms | sample_errs={checks['mul_lohi_128x64']}")
    print(f"  mul_lohi_chunk4 : {t_lohi2:.4f} ms | sample_errs={checks['mul_lohi_chunk4']} | diff_4M={diff_full['mul_lohi_chunk4_vs_lohi']}")
    print(f"  mul24_128x64    : {t_m24:.4f} ms | sample_errs={checks['mul24_128x64']} | diff_4M={diff_full['mul24_128x64_vs_lohi']}")
    print(f"  Best udot4 / Best baseline = {res['speedup_vs_best_base']:.3f}x")

    out = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\hunt\2026-12-29-wide-hunt\wildcard_hip_raw.json"
    with open(out, "w") as f: json.dump(res, f, indent=2)
    print("Saved:", out)

if __name__ == "__main__":
    main()
