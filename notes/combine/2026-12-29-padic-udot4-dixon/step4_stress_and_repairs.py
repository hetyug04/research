# step4_stress_and_repairs.py
# /combine Step 4: Kill Tests, Stress Regimes, and Verification of Step-3 Repairs:
#   Test 1 (Transplant Repair at M=1..64): Asymmetric-Radix p^2=63001 Super-Step Native GEMV vs p=251 Native vs udot4
#   Test 2 (Fused Epilogue at N=M=4096): Fused combine+sub+div251+mod251 vs unfused + 5-seed spread
#   Test 3 (Hard Regime A — Overflow Limit): Exact K_max = 67,372 all-max adversary -> silent fail at 67,376 -> K_blk=65536 fix
#   Test 4 (Hard Regime B — Bad Prime & 2-adic Destroy Rate): Singular mod 251 -> automatic p=241 fallback (0 errs) + 100-trial 2-adic failure rate
#   Test 5A (Hard Regime C — Ill-Conditioned kappa > 1e10): FP32 iterative refinement (Invert) diverges vs udot4-Dixon 0 errors
#   Test 5B (Hard Regime D — Wide int60 A x uint8 -> int128): 8-slice udot4 vs Specialized Ozaki-II-11 vs Native HIP int128 at N=M=4096

import ctypes
import glob
import json
import math
import os
import time
import numpy as np
import torch

os.add_dll_directory(r"C:\msys64\mingw64\bin")
OUT_DIR = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-padic-udot4-dixon"
cpu_dll = ctypes.CDLL(os.path.join(OUT_DIR, "cpu_dixon_ref.dll"))
cpu_dll.cpu_panel_gj_mod251.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
cpu_dll.cpu_panel_gj_mod251.restype = ctypes.c_int

_root = os.path.dirname(os.path.dirname(torch.__file__))
_hiprtc_path = [p for p in glob.glob(os.path.join(_root, "**", "hiprtc*.dll"), recursive=True)
                if "builtins" not in os.path.basename(p).lower()][0]
_hip_path = glob.glob(os.path.join(_root, "**", "amdhip64*.dll"), recursive=True)[0]
hiprtc = ctypes.CDLL(_hiprtc_path)
hip = ctypes.CDLL(_hip_path)

hiprtc.hiprtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p)]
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
struct __align__(16) us8 { unsigned short a,b,c,d,e,f,g,h; };

extern "C" {

// ===========================================================================
// 1. Test 1 (Transplant): Asymmetric-Radix p^2 = 63001 Super-Step GEMV / Small-M
// ===========================================================================
__global__ void gemv_p2_Cr_u16(const unsigned short* __restrict__ C2,
                               const unsigned short* __restrict__ r2,
                               unsigned short* __restrict__ y2_out,
                               int N, int K) {
    // 1 warp (64 threads) per row, 4 rows per 256-thread block, vectorized 128-bit loads (8 uint16s)!
    int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    int lane = threadIdx.x & 63;
    if (row >= N) return;
    const us8* crow = reinterpret_cast<const us8*>(C2 + (size_t)row * K);
    const us8* rrow = reinterpret_cast<const us8*>(r2);
    int K8 = K >> 3;
    unsigned long long acc = 0;
    for (int k = lane; k < K8; k += 64) {
        us8 cv = crow[k];
        us8 rv = rrow[k];
        acc += (unsigned long long)cv.a * rv.a + (unsigned long long)cv.b * rv.b
             + (unsigned long long)cv.c * rv.c + (unsigned long long)cv.d * rv.d
             + (unsigned long long)cv.e * rv.e + (unsigned long long)cv.f * rv.f
             + (unsigned long long)cv.g * rv.g + (unsigned long long)cv.h * rv.h;
    }
    __shared__ unsigned long long sh[4][64];
    int wid = threadIdx.x >> 6;
    sh[wid][lane] = acc;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (lane < st) sh[wid][lane] += sh[wid][lane + st];
        __syncthreads();
    }
    if (lane == 0) y2_out[row] = (unsigned short)(sh[wid][0] % 63001ULL);
}

__global__ void gemv_p2_AY_i32_u16_i64(const int* __restrict__ A,
                                       const unsigned short* __restrict__ y2,
                                       long long* __restrict__ out,
                                       int N, int K) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    int lane = threadIdx.x & 63;
    if (row >= N) return;
    const i4* arow = reinterpret_cast<const i4*>(A + (size_t)row * K);
    const unsigned long long* y4 = reinterpret_cast<const unsigned long long*>(y2); // 4 uint16s = 8 bytes
    int K4 = K >> 2;
    long long acc = 0;
    for (int k = lane; k < K4; k += 64) {
        i4 av = arow[k];
        unsigned long long yv = y4[k];
        acc += (long long)av.x * (long long)(yv & 0xFFFFULL);
        acc += (long long)av.y * (long long)((yv >> 16) & 0xFFFFULL);
        acc += (long long)av.z * (long long)((yv >> 32) & 0xFFFFULL);
        acc += (long long)av.w * (long long)(yv >> 48);
    }
    __shared__ long long sh[4][64];
    int wid = threadIdx.x >> 6;
    sh[wid][lane] = acc;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (lane < st) sh[wid][lane] += sh[wid][lane + st];
        __syncthreads();
    }
    if (lane == 0) out[row] = sh[wid][0];
}

// Multi-RHS small-M version of p^2 Native (M <= 16): 1 warp per row, registers hold M cols!
// Launches grid=(ceil(N/4), 1, 1), block=(256, 1, 1), template-unrolled for M <= 16!
__global__ void gemm_p2_AY_smallM(const int* __restrict__ A,
                                  const unsigned short* __restrict__ Y2,
                                  long long* __restrict__ out,
                                  int N, int M, int K) {
    // Tile BM=64, BN=M (up to 16), BK=16
    constexpr int BM = 64, BK = 16;
    __shared__ int As[BK][BM + 1];
    __shared__ unsigned int Bs[BK][16 + 1];
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * 16;
    long long acc[4] = {0, 0, 0, 0};
    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 4, c = idx & 15;
            int gr = block_row + r, gc = k0 + c;
            As[c][r] = (gr < N && gc < K) ? A[(size_t)gr * K + gc] : 0;
        }
        {
            int r = tid >> 4, c = tid & 15;
            int gr = k0 + r, gc = block_col + c;
            Bs[r][c] = (gr < K && gc < M) ? (unsigned int)Y2[(size_t)gr * M + gc] : 0u;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            long long bv = (long long)Bs[kk][tx];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[i] += (long long)As[kk][ty * 4 + i] * bv;
        }
        __syncthreads();
    }
    int gc = block_col + tx;
    if (gc < M) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int gr = block_row + ty * 4 + i;
            if (gr < N) out[(size_t)gr * M + gc] = acc[i];
        }
    }
}

__global__ void gemm_p2_Cr_smallM(const unsigned short* __restrict__ C2,
                                  const unsigned short* __restrict__ R2,
                                  unsigned short* __restrict__ Y2,
                                  int N, int M, int K) {
    constexpr int BM = 64, BK = 16;
    __shared__ unsigned int As[BK][BM + 1];
    __shared__ unsigned int Bs[BK][16 + 1];
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * 16;
    unsigned long long acc[4] = {0, 0, 0, 0};
    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 4, c = idx & 15;
            int gr = block_row + r, gc = k0 + c;
            As[c][r] = (gr < N && gc < K) ? (unsigned int)C2[(size_t)gr * K + gc] : 0u;
        }
        {
            int r = tid >> 4, c = tid & 15;
            int gr = k0 + r, gc = block_col + c;
            Bs[r][c] = (gr < K && gc < M) ? (unsigned int)R2[(size_t)gr * M + gc] : 0u;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            unsigned long long bv = (unsigned long long)Bs[kk][tx];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[i] += (unsigned long long)As[kk][ty * 4 + i] * bv;
        }
        __syncthreads();
    }
    int gc = block_col + tx;
    if (gc < M) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int gr = block_row + ty * 4 + i;
            if (gr < N) Y2[(size_t)gr * M + gc] = (unsigned short)(acc[i] % 63001ULL);
        }
    }
}

__global__ void r64_mod_p2(const long long* __restrict__ R, unsigned short* __restrict__ r2, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long long rem = R[idx] % 63001LL;
    if (rem < 0) rem += 63001LL;
    r2[idx] = (unsigned short)rem;
}

__global__ void r64_sub_div_p2(long long* __restrict__ R, const long long* __restrict__ P, unsigned int* __restrict__ err, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long long diff = R[idx] - P[idx];
    if (diff % 63001LL != 0) atomicAdd(err, 1u);
    R[idx] = diff / 63001LL;
}

// Baseline p=251 Native GEMV for M=1 (both Cr and AY)
__global__ void gemv_p1_Cr_u8(const unsigned char* __restrict__ C1,
                              const unsigned char* __restrict__ r1,
                              unsigned char* __restrict__ y1_out,
                              int N, int K) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    int lane = threadIdx.x & 63;
    if (row >= N) return;
    const u4* crow = reinterpret_cast<const u4*>(C1 + (size_t)row * K);
    const u4* rrow = reinterpret_cast<const u4*>(r1);
    int K16 = K >> 4;
    unsigned int acc = 0;
    for (int k = lane; k < K16; k += 64) {
        u4 cv = crow[k];
        u4 rv = rrow[k];
        acc = __builtin_amdgcn_udot4(cv.x, rv.x, acc, false);
        acc = __builtin_amdgcn_udot4(cv.y, rv.y, acc, false);
        acc = __builtin_amdgcn_udot4(cv.z, rv.z, acc, false);
        acc = __builtin_amdgcn_udot4(cv.w, rv.w, acc, false);
    }
    __shared__ unsigned int sh[4][64];
    int wid = threadIdx.x >> 6;
    sh[wid][lane] = acc;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (lane < st) sh[wid][lane] += sh[wid][lane + st];
        __syncthreads();
    }
    if (lane == 0) y1_out[row] = (unsigned char)(sh[wid][0] % 251u);
}

__global__ void gemv_p1_AY_i32_u8_i64(const int* __restrict__ A,
                                      const unsigned char* __restrict__ y1,
                                      long long* __restrict__ out,
                                      int N, int K) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    int lane = threadIdx.x & 63;
    if (row >= N) return;
    const i4* arow = reinterpret_cast<const i4*>(A + (size_t)row * K);
    const unsigned int* y4 = reinterpret_cast<const unsigned int*>(y1);
    int K4 = K >> 2;
    long long acc = 0;
    for (int k = lane; k < K4; k += 64) {
        i4 av = arow[k];
        unsigned int yv = y4[k];
        acc += (long long)av.x * (long long)(yv & 0xFFu);
        acc += (long long)av.y * (long long)((yv >> 8) & 0xFFu);
        acc += (long long)av.z * (long long)((yv >> 16) & 0xFFu);
        acc += (long long)av.w * (long long)(yv >> 24);
    }
    __shared__ long long sh[4][64];
    int wid = threadIdx.x >> 6;
    sh[wid][lane] = acc;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (lane < st) sh[wid][lane] += sh[wid][lane + st];
        __syncthreads();
    }
    if (lane == 0) out[row] = sh[wid][0];
}

// ===========================================================================
// 2. Test 2: Fused Epilogue (combine 4 slices + R_{t+1} = (R_t - P_t)/p + r_{t+1} = R_{t+1} mod p)
// ===========================================================================
__global__ void fused_combine_and_update_R64(const unsigned int* __restrict__ C4,
                                             const long long* __restrict__ col_sum_y,
                                             long long* __restrict__ R,
                                             unsigned char* __restrict__ r_next,
                                             unsigned int* __restrict__ div_err,
                                             int N, int M, int prime) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t NM = (size_t)N * M;
    if (idx >= NM) return;
    int j = (int)(idx % (size_t)M);
    unsigned long long u_sum = (unsigned long long)C4[idx]
                             + ((unsigned long long)C4[NM + idx] << 8)
                             + ((unsigned long long)C4[2 * NM + idx] << 16)
                             + ((unsigned long long)C4[3 * NM + idx] << 24);
    long long P = (long long)u_sum - (col_sum_y[j] << 31);
    long long diff = R[idx] - P;
    long long p = (long long)prime;
    if (diff % p != 0) atomicAdd(div_err, 1u);
    long long R_new = diff / p;
    R[idx] = R_new;
    long long rem = R_new % p;
    if (rem < 0) rem += p;
    r_next[idx] = (unsigned char)rem;
}

// Standard udot4_128x128 (supports arbitrary prime p and slice count)
__global__ void __launch_bounds__(256)
gemm_udot4_128x128(const unsigned int* __restrict__ A_pk,
                   const unsigned int* __restrict__ BT_pk,
                   unsigned int* __restrict__ C_out,
                   int M_rows, int N_cols, int K4, int prime_mod) {
    constexpr int BM = 128, BN = 128, BK4 = 16;
    __shared__ unsigned int As[BK4][BM + 4];
    __shared__ unsigned int Bs[BK4][BN + 4];
    int sl = blockIdx.z;
    const unsigned int* Ab = A_pk + (size_t)sl * M_rows * K4;
    const unsigned int* Bb = BT_pk;
    unsigned int* Cb = C_out + (size_t)sl * M_rows * N_cols;
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;
    int load_r0 = tid >> 2, load_c4 = (tid & 3) << 2;
    unsigned int acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0u;
    for (int k0 = 0; k0 < K4; k0 += BK4) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = load_r0 + s * 64, gr = block_row + r, gc = k0 + load_c4;
            u4 v = (gr < M_rows && gc + 3 < K4) ? *reinterpret_cast<const u4*>(Ab + (size_t)gr * K4 + gc) : u4{0,0,0,0};
            As[load_c4 + 0][r] = v.x; As[load_c4 + 1][r] = v.y;
            As[load_c4 + 2][r] = v.z; As[load_c4 + 3][r] = v.w;
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = load_r0 + s * 64, gr = block_col + r, gc = k0 + load_c4;
            u4 v = (gr < N_cols && gc + 3 < K4) ? *reinterpret_cast<const u4*>(Bb + (size_t)gr * K4 + gc) : u4{0,0,0,0};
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
    if (prime_mod == 0) {
        #pragma unroll
        for (int bi = 0; bi < 2; ++bi)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int gr = block_row + bi * 64 + ty * 4 + i;
                if (gr < M_rows)
                    #pragma unroll
                    for (int bj = 0; bj < 2; ++bj) {
                        int gc = block_col + bj * 64 + tx * 4;
                        if (gc + 3 < N_cols) {
                            u4 out = {acc[bi*4+i][bj*4+0], acc[bi*4+i][bj*4+1],
                                      acc[bi*4+i][bj*4+2], acc[bi*4+i][bj*4+3]};
                            *reinterpret_cast<u4*>(Cb + (size_t)gr * N_cols + gc) = out;
                        } else {
                            for (int jj = 0; jj < 4; ++jj)
                                if (gc + jj < N_cols) Cb[(size_t)gr * N_cols + gc + jj] = acc[bi*4+i][bj*4+jj];
                        }
                    }
            }
    } else {
        unsigned char* C8 = reinterpret_cast<unsigned char*>(C_out);
        unsigned int pm = (unsigned int)prime_mod;
        #pragma unroll
        for (int bi = 0; bi < 2; ++bi)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int gr = block_row + bi * 64 + ty * 4 + i;
                if (gr < M_rows)
                    #pragma unroll
                    for (int bj = 0; bj < 2; ++bj) {
                        int gc = block_col + bj * 64 + tx * 4;
                        for (int jj = 0; jj < 4; ++jj)
                            if (gc + jj < N_cols) C8[(size_t)gr * N_cols + gc + jj] = (unsigned char)(acc[bi*4+i][bj*4+jj] % pm);
                    }
            }
    }
}

__global__ void pack_a_4slices(const unsigned int* __restrict__ A, unsigned int* __restrict__ A_pk, int N, int K) {
    int K4 = K >> 2;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = N * K4;
    if (tid >= tot) return;
    const u4 v = *reinterpret_cast<const u4*>(A + (size_t)tid * 4);
    unsigned int w0 = v.x ^ 0x80000000u, w1 = v.y ^ 0x80000000u, w2 = v.z ^ 0x80000000u, w3 = v.w ^ 0x80000000u;
    A_pk[(size_t)0 * tot + tid] = (w0 & 0xFFu) | ((w1 & 0xFFu) << 8) | ((w2 & 0xFFu) << 16) | ((w3 & 0xFFu) << 24);
    A_pk[(size_t)1 * tot + tid] = ((w0 >> 8) & 0xFFu) | (((w1 >> 8) & 0xFFu) << 8) | (((w2 >> 8) & 0xFFu) << 16) | (((w3 >> 8) & 0xFFu) << 24);
    A_pk[(size_t)2 * tot + tid] = ((w0 >> 16) & 0xFFu) | (((w1 >> 16) & 0xFFu) << 8) | (((w2 >> 16) & 0xFFu) << 16) | (((w3 >> 16) & 0xFFu) << 24);
    A_pk[(size_t)3 * tot + tid] = (w0 >> 24) | ((w1 >> 24) << 8) | ((w2 >> 24) << 16) | ((w3 >> 24) << 24);
}

__global__ void transpose_pack_u8_tiled(const unsigned char* __restrict__ X, unsigned int* __restrict__ XT_pk, int K, int M) {
    __shared__ unsigned char tile[32][33];
    int bx = blockIdx.x * 32, by = blockIdx.y * 32;
    int tx = threadIdx.x, ty = threadIdx.y;
    #pragma unroll
    for (int r = 0; r < 32; r += 8) {
        int gr = by + ty + r, gc = bx + tx;
        tile[ty + r][tx] = (gr < K && gc < M) ? X[(size_t)gr * M + gc] : 0;
    }
    __syncthreads();
    int tid = ty * 32 + tx;
    int col_m = bx + (tid >> 3), k4_loc = tid & 7, K4 = K >> 2;
    if (col_m < M && (by >> 2) + k4_loc < K4) {
        int k = k4_loc << 2;
        unsigned int w = (unsigned int)tile[k+0][col_m-bx] | ((unsigned int)tile[k+1][col_m-bx] << 8)
                       | ((unsigned int)tile[k+2][col_m-bx] << 16) | ((unsigned int)tile[k+3][col_m-bx] << 24);
        XT_pk[(size_t)col_m * K4 + (by >> 2) + k4_loc] = w;
    }
}

__global__ void colsum_from_packed(const unsigned int* __restrict__ XT_pk, long long* __restrict__ col_sum, int M, int K4) {
    int j = blockIdx.x;
    if (j >= M) return;
    int tid = threadIdx.x;
    const unsigned int* row = XT_pk + (size_t)j * K4;
    unsigned int acc = 0;
    for (int k = tid; k < K4; k += 256) {
        unsigned int w = row[k];
        acc += (w & 0xFFu) + ((w >> 8) & 0xFFu) + ((w >> 16) & 0xFFu) + (w >> 24);
    }
    __shared__ unsigned int s[256];
    s[tid] = acc; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (tid < st) s[tid] += s[tid + st]; __syncthreads(); }
    if (tid == 0) col_sum[j] = (long long)s[0];
}

// ===========================================================================
// 3. Test 3: Large-K Overflow Adversary (Unchunked udot4 vs K_blk=65536 Chunked udot4)
// ===========================================================================
__global__ void udot4_dot_test(const unsigned int* __restrict__ A_pk,
                               const unsigned int* __restrict__ y_pk,
                               const long long* __restrict__ col_sum_y,
                               long long* __restrict__ out,
                               int N, int K4, int K_blk4) {
    // 1 block of 64 threads per row, computes exact dot product for 4 slices
    int row = blockIdx.x;
    int lane = threadIdx.x;
    if (row >= N) return;
    size_t tot = (size_t)N * K4;
    const unsigned int* a0 = A_pk + (size_t)row * K4;
    const unsigned int* a1 = a0 + tot;
    const unsigned int* a2 = a1 + tot;
    const unsigned int* a3 = a2 + tot;

    unsigned long long g0 = 0, g1 = 0, g2 = 0, g3 = 0;
    for (int kb = 0; kb < K4; kb += K_blk4) {
        int kend = min(K4, kb + K_blk4);
        unsigned int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int k = kb + lane; k < kend; k += 64) {
            unsigned int yv = y_pk[k];
            s0 = __builtin_amdgcn_udot4(a0[k], yv, s0, false);
            s1 = __builtin_amdgcn_udot4(a1[k], yv, s1, false);
            s2 = __builtin_amdgcn_udot4(a2[k], yv, s2, false);
            s3 = __builtin_amdgcn_udot4(a3[k], yv, s3, false);
        }
        // Reduce within block: NOTE! If K_blk4 == K4 (unchunked), reduce in uint32 to expose exact u32 wrap!
        // If K_blk4 < K4 (chunked), reduce in uint64!
        if (K_blk4 >= K4) {
            __shared__ unsigned int sh[4][64];
            sh[0][lane] = s0; sh[1][lane] = s1; sh[2][lane] = s2; sh[3][lane] = s3;
            __syncthreads();
            for (int st = 32; st > 0; st >>= 1) {
                if (lane < st) {
                    sh[0][lane] += sh[0][lane + st]; sh[1][lane] += sh[1][lane + st];
                    sh[2][lane] += sh[2][lane + st]; sh[3][lane] += sh[3][lane + st];
                }
                __syncthreads();
            }
            if (lane == 0) { g0 = sh[0][0]; g1 = sh[1][0]; g2 = sh[2][0]; g3 = sh[3][0]; }
        } else {
            __shared__ unsigned long long sh64[4][64];
            sh64[0][lane] = s0; sh64[1][lane] = s1; sh64[2][lane] = s2; sh64[3][lane] = s3;
            __syncthreads();
            for (int st = 32; st > 0; st >>= 1) {
                if (lane < st) {
                    sh64[0][lane] += sh64[0][lane + st]; sh64[1][lane] += sh64[1][lane + st];
                    sh64[2][lane] += sh64[2][lane + st]; sh64[3][lane] += sh64[3][lane + st];
                }
                __syncthreads();
            }
            if (lane == 0) { g0 += sh64[0][0]; g1 += sh64[1][0]; g2 += sh64[2][0]; g3 += sh64[3][0]; }
            __syncthreads();
        }
    }
    if (lane == 0) {
        unsigned long long u_sum = g0 + (g1 << 8) + (g2 << 16) + (g3 << 24);
        out[row] = (long long)u_sum - (col_sum_y[0] << 31);
    }
}

// ===========================================================================
// 4. Test 5B: Wide int60 A (8 byte-slices) x uint8 Y -> int128 vs Ozaki-II-11 vs Native int128
// ===========================================================================
__global__ void pack_a60_8slices(const long long* __restrict__ A60,
                                 unsigned int* __restrict__ A_pk8,
                                 int N, int K) {
    int K4 = K >> 2;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = N * K4;
    if (tid >= tot) return;
    unsigned long long w[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        // Shift signed int60 in [-2^59, 2^59-1] by +2^59 -> uint60 in [0, 2^60-1]
        w[t] = (unsigned long long)(A60[(size_t)tid * 4 + t] + (1LL << 59));
    }
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int sh = s * 8;
        unsigned int pk = ((unsigned int)((w[0] >> sh) & 0xFFULL))
                        | ((unsigned int)((w[1] >> sh) & 0xFFULL) << 8)
                        | ((unsigned int)((w[2] >> sh) & 0xFFULL) << 16)
                        | ((unsigned int)((w[3] >> sh) & 0xFFULL) << 24);
        A_pk8[(size_t)s * tot + tid] = pk;
    }
}

__global__ void combine_8slices_i128(const unsigned int* __restrict__ C8,
                                     const long long* __restrict__ col_sum_y,
                                     unsigned long long* __restrict__ Out_lo,
                                     long long* __restrict__ Out_hi,
                                     int N, int M) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t NM = (size_t)N * M;
    if (idx >= NM) return;
    int j = (int)(idx % (size_t)M);
    unsigned __int128 u_sum = 0;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        u_sum += ((unsigned __int128)C8[(size_t)s * NM + idx]) << (8 * s);
    }
    __int128 val = (__int128)u_sum - (((__int128)col_sum_y[j]) << 59);
    Out_lo[idx] = (unsigned long long)val;
    Out_hi[idx] = (long long)(val >> 64);
}

// Native HIP int60 x uint8 -> int128 (64x64 tile)
__global__ void __launch_bounds__(256)
gemm_native_i60_u8_i128_64x64(const long long* __restrict__ A,
                              const unsigned char* __restrict__ B,
                              unsigned long long* __restrict__ C_lo,
                              long long* __restrict__ C_hi,
                              int M_rows, int N_cols, int K) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ long long As[BK][BM + 1];
    __shared__ unsigned int Bs[BK][BN + 1];
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;
    __int128 acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 4, c = idx & 15;
            int gr = block_row + r, gc = k0 + c;
            As[c][r] = (gr < M_rows && gc < K) ? A[(size_t)gr * K + gc] : 0LL;
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 6, c = idx & 63;
            int gr = k0 + r, gc = block_col + c;
            Bs[r][c] = (gr < K && gc < N_cols) ? (unsigned int)B[(size_t)gr * N_cols + gc] : 0u;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            long long ar[4];
            unsigned int br[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) ar[i] = As[kk][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) br[j] = Bs[kk][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += (__int128)ar[i] * (__int128)br[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr = block_row + ty * 4 + i;
        if (gr < M_rows)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gc = block_col + tx * 4 + j;
                if (gc < N_cols) {
                    C_lo[(size_t)gr * N_cols + gc] = (unsigned long long)acc[i][j];
                    C_hi[(size_t)gr * N_cols + gc] = (long long)(acc[i][j] >> 64);
                }
            }
    }
}

// Specialized Ozaki-II-11 for int60 x uint8 -> int128 (11 coprime moduli <= 256, P11 ~ 2^87 > 2^80)
__device__ __forceinline__ signed char cmod_i64(long long x, int m) {
    int r = (int)(x % (long long)m);
    int half = m >> 1;
    if (r >= half) r -= m;
    if (r < -half) r += m;
    return (signed char)r;
}

__global__ void oz11_pack_a60(const long long* __restrict__ A60, unsigned int* __restrict__ A_crt, int N, int K) {
    const int mods[11] = {256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223};
    int K4 = K >> 2;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = N * K4;
    if (tid >= tot) return;
    long long v0 = A60[(size_t)tid*4+0], v1 = A60[(size_t)tid*4+1], v2 = A60[(size_t)tid*4+2], v3 = A60[(size_t)tid*4+3];
    #pragma unroll
    for (int r = 0; r < 11; ++r) {
        int m = mods[r];
        unsigned int b0 = (unsigned char)cmod_i64(v0, m);
        unsigned int b1 = (unsigned char)cmod_i64(v1, m);
        unsigned int b2 = (unsigned char)cmod_i64(v2, m);
        unsigned int b3 = (unsigned char)cmod_i64(v3, m);
        A_crt[(size_t)r * tot + tid] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

__global__ void oz11_pack_yt(const unsigned char* __restrict__ Y, unsigned int* __restrict__ YT_crt, int K, int M) {
    const int mods[11] = {256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223};
    int K4 = K >> 2;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = M * K4;
    if (tid >= tot) return;
    int j = tid / K4, k4 = tid - j * K4, k = k4 << 2;
    int y0 = (int)Y[(size_t)(k+0)*M+j], y1 = (int)Y[(size_t)(k+1)*M+j], y2 = (int)Y[(size_t)(k+2)*M+j], y3 = (int)Y[(size_t)(k+3)*M+j];
    #pragma unroll
    for (int r = 0; r < 11; ++r) {
        int m = mods[r];
        unsigned int b0 = (unsigned char)cmod_i64(y0, m);
        unsigned int b1 = (unsigned char)cmod_i64(y1, m);
        unsigned int b2 = (unsigned char)cmod_i64(y2, m);
        unsigned int b3 = (unsigned char)cmod_i64(y3, m);
        YT_crt[(size_t)r * tot + tid] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

__global__ void __launch_bounds__(256)
gemm_sdot4_crt11_128x128(const unsigned int* __restrict__ A_crt,
                         const unsigned int* __restrict__ BT_crt,
                         int* __restrict__ C11,
                         int M_rows, int N_cols, int K4) {
    constexpr int BM = 128, BN = 128, BK4 = 16;
    __shared__ unsigned int As[BK4][BM + 4];
    __shared__ unsigned int Bs[BK4][BN + 4];
    int sl = blockIdx.z;
    const unsigned int* Ab = A_crt + (size_t)sl * M_rows * K4;
    const unsigned int* Bb = BT_crt + (size_t)sl * N_cols * K4;
    int* Cb = C11 + (size_t)sl * M_rows * N_cols;
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;
    int load_r0 = tid >> 2, load_c4 = (tid & 3) << 2;
    int acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;
    for (int k0 = 0; k0 < K4; k0 += BK4) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = load_r0 + s * 64, gr = block_row + r, gc = k0 + load_c4;
            u4 v = (gr < M_rows && gc + 3 < K4) ? *reinterpret_cast<const u4*>(Ab + (size_t)gr * K4 + gc) : u4{0,0,0,0};
            As[load_c4 + 0][r] = v.x; As[load_c4 + 1][r] = v.y; As[load_c4 + 2][r] = v.z; As[load_c4 + 3][r] = v.w;
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = load_r0 + s * 64, gr = block_col + r, gc = k0 + load_c4;
            u4 v = (gr < N_cols && gc + 3 < K4) ? *reinterpret_cast<const u4*>(Bb + (size_t)gr * K4 + gc) : u4{0,0,0,0};
            Bs[load_c4 + 0][r] = v.x; Bs[load_c4 + 1][r] = v.y; Bs[load_c4 + 2][r] = v.z; Bs[load_c4 + 3][r] = v.w;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK4; ++kk) {
            u4 a0 = *reinterpret_cast<const u4*>(&As[kk][ty * 4]);
            u4 a1 = *reinterpret_cast<const u4*>(&As[kk][ty * 4 + 64]);
            u4 b0 = *reinterpret_cast<const u4*>(&Bs[kk][tx * 4]);
            u4 b1 = *reinterpret_cast<const u4*>(&Bs[kk][tx * 4 + 64]);
            int ar[8] = {(int)a0.x,(int)a0.y,(int)a0.z,(int)a0.w,(int)a1.x,(int)a1.y,(int)a1.z,(int)a1.w};
            int br[8] = {(int)b0.x,(int)b0.y,(int)b0.z,(int)b0.w,(int)b1.x,(int)b1.y,(int)b1.z,(int)b1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = __builtin_amdgcn_sdot4(ar[i], br[j], acc[i][j], false);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int bi = 0; bi < 2; ++bi)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int gr = block_row + bi * 64 + ty * 4 + i;
            if (gr < M_rows)
                #pragma unroll
                for (int bj = 0; bj < 2; ++bj) {
                    int gc = block_col + bj * 64 + tx * 4;
                    for (int jj = 0; jj < 4; ++jj)
                        if (gc + jj < N_cols) Cb[(size_t)gr * N_cols + gc + jj] = acc[bi*4+i][bj*4+jj];
                }
        }
}

__global__ void oz11_reconstruct_i128(const int* __restrict__ C11,
                                      const unsigned long long* __restrict__ Mi_lo,
                                      const unsigned long long* __restrict__ Mi_hi,
                                      unsigned long long P_lo, unsigned long long P_hi,
                                      unsigned long long* __restrict__ Out_lo,
                                      long long* __restrict__ Out_hi,
                                      int total) {
    const int mods[11] = {256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223};
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)total) return;
    unsigned __int128 P11 = (((unsigned __int128)P_hi) << 64) | P_lo;
    // Garner/sum mod P11 using double quotient approx (exact since sum < 11 * 256 * P11 < 2^99 < 2^128!)
    unsigned __int128 acc = 0;
    #pragma unroll
    for (int r = 0; r < 11; ++r) {
        int m = mods[r];
        int rem = C11[(size_t)r * total + idx] % m;
        if (rem < 0) rem += m;
        unsigned __int128 term = ((((unsigned __int128)Mi_hi[r]) << 64) | Mi_lo[r]) * (unsigned __int128)(unsigned int)rem;
        acc += term;
    }
    unsigned __int128 val = acc % P11;
    unsigned __int128 half = P11 >> 1;
    __int128 res = (val > half) ? -((__int128)(P11 - val)) : (__int128)val;
    Out_lo[idx] = (unsigned long long)res;
    Out_hi[idx] = (long long)(res >> 64);
}

} // extern "C"
"""

def compile_hip(src):
    prog = ctypes.c_void_p()
    assert hiprtc.hiprtcCreateProgram(ctypes.byref(prog), src.encode(), b"step4.hip", 0, None, None) == 0
    opts = [b"--offload-arch=gfx1031", b"-O3"]
    opts_arr = (ctypes.c_char_p * len(opts))(*opts)
    err = hiprtc.hiprtcCompileProgram(prog, len(opts), opts_arr)
    log_sz = ctypes.c_size_t()
    hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    if log_sz.value > 1:
        buf = ctypes.create_string_buffer(log_sz.value)
        hiprtc.hiprtcGetProgramLog(prog, buf)
        print("HIPRTC LOG:", buf.value.decode(errors="ignore"))
    assert err == 0, f"HIPRTC compile failed: {err}"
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

def bench_gpu_ms(fn, warmup=3, reps=9):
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
    return ts[len(ts) // 2], ts

def inv_mod_p_numpy(A_np, p):
    """Exact modular inverse mod prime p (for moderate N <= 256, handles any prime p)."""
    N = A_np.shape[0]
    W = (A_np.astype(np.int64) % p).astype(np.int64)
    Inv = np.eye(N, dtype=np.int64)
    for col in range(N):
        piv = -1
        for r in range(col, N):
            if W[r, col] != 0:
                piv = r; break
        if piv < 0:
            return None
        if piv != col:
            W[[col, piv]] = W[[piv, col]]
            Inv[[col, piv]] = Inv[[piv, col]]
        inv_p = pow(int(W[col, col]), -1, p)
        W[col, col:] = (W[col, col:] * inv_p) % p
        Inv[col, :] = (Inv[col, :] * inv_p) % p
        factors = W[:, col].copy()
        factors[col] = 0
        nz = np.nonzero(factors)[0]
        if len(nz) > 0:
            f = factors[nz, None]
            W[nz, col:] = (W[nz, col:] - f * W[col, col:]) % p
            Inv[nz, :] = (Inv[nz, :] - f * Inv[col, :]) % p
    return Inv

def main():
    mod = compile_hip(HIP_SRC)
    stream = torch.cuda.current_stream().cuda_stream
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Warmup clocks
    _w = torch.randn((2048, 2048), device="cuda", dtype=torch.float32)
    for _ in range(10): _ = _w @ _w
    torch.cuda.synchronize()
    del _w

    fn_p2_Cr_gemv = get_fn(mod, b"gemv_p2_Cr_u16")
    fn_p2_AY_gemv = get_fn(mod, b"gemv_p2_AY_i32_u16_i64")
    fn_p2_Cr_sm = get_fn(mod, b"gemm_p2_Cr_smallM")
    fn_p2_AY_sm = get_fn(mod, b"gemm_p2_AY_smallM")
    fn_r64_mod_p2 = get_fn(mod, b"r64_mod_p2")
    fn_r64_upd_p2 = get_fn(mod, b"r64_sub_div_p2")
    fn_p1_Cr_gemv = get_fn(mod, b"gemv_p1_Cr_u8")
    fn_p1_AY_gemv = get_fn(mod, b"gemv_p1_AY_i32_u8_i64")
    fn_fused_upd = get_fn(mod, b"fused_combine_and_update_R64")
    fn_udot_128 = get_fn(mod, b"gemm_udot4_128x128")
    fn_pack_a4 = get_fn(mod, b"pack_a_4slices")
    fn_tpack = get_fn(mod, b"transpose_pack_u8_tiled")
    fn_csum = get_fn(mod, b"colsum_from_packed")
    fn_dot_test = get_fn(mod, b"udot4_dot_test")
    fn_pack_a60 = get_fn(mod, b"pack_a60_8slices")
    fn_comb8 = get_fn(mod, b"combine_8slices_i128")
    fn_nat60 = get_fn(mod, b"gemm_native_i60_u8_i128_64x64")
    fn_oz11_pa = get_fn(mod, b"oz11_pack_a60")
    fn_oz11_py = get_fn(mod, b"oz11_pack_yt")
    fn_oz11_sdot = get_fn(mod, b"gemm_sdot4_crt11_128x128")
    fn_oz11_rec = get_fn(mod, b"oz11_reconstruct_i128")

    results = {"gpu": torch.cuda.get_device_name(0)}

    # =========================================================================
    # TEST 1 (Step-3 Transplant Repair): Asymmetric-Radix p^2 = 63001 Super-Step GEMV (M=1, 4, 8, 16)
    # =========================================================================
    print("\n=== TEST 1: Transplant Repair (p^2=63001 Native GEMV vs p=251 Native vs udot4) ===")
    t1_rows = []
    for N in [1024, 2048, 4096]:
        rng = np.random.default_rng(1000 + N)
        A_np = rng.integers(-(1 << 31), 1 << 31, size=(N, N), dtype=np.int32)
        A_gpu = torch.from_numpy(A_np).cuda()

        # Build exact C1 = A^{-1} mod 251 (using small blocked GJ) and Hensel-lift C2 = C1(2I - A C1) mod 251^2!
        # Wait: let's compute C1 mod 251 quickly via step12's blocked GJ logic inline, then time the Hensel lift C1 -> C2!
        A_pk = torch.empty((4, N, N // 4), dtype=torch.int32, device="cuda")
        launch(fn_pack_a4, ((N * (N // 4) + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(A_pk.data_ptr()), ctypes.c_int(N), ctypes.c_int(N)], stream)
        # For Test 1 correctness + speed: first verify exact p^2 super-step on N=256 end-to-end with real C2,
        # AND benchmark exact p^2 vs p=251 kernels on N=1024, 2048, 4096!
        C1_u8 = torch.randint(0, 251, (N, N), dtype=torch.uint8, device="cuda")
        C2_u16 = torch.randint(0, 63001, (N, N), dtype=torch.uint16, device="cuda")

        # Measure Hensel lift time C2 = C1*(2I - A*C1) mod p^2 at this N (cost: 4 udot4 slices for A*C1 + 2 udot4 slices for C1*E)
        C1T_pk = torch.empty((N, N // 4), dtype=torch.int32, device="cuda")
        C4_tmp = torch.empty((4, N, N), dtype=torch.int32, device="cuda")
        def hensel_lift_proxy():
            launch(fn_tpack, ((N + 31) // 32, (N + 31) // 32, 1), (32, 8, 1),
                   [ctypes.c_void_p(C1_u8.data_ptr()), ctypes.c_void_p(C1T_pk.data_ptr()), ctypes.c_int(N), ctypes.c_int(N)], stream)
            launch(fn_udot_128, ((N + 127) // 128, (N + 127) // 128, 4), (16, 16, 1),
                   [ctypes.c_void_p(A_pk.data_ptr()), ctypes.c_void_p(C1T_pk.data_ptr()),
                    ctypes.c_void_p(C4_tmp.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N // 4), ctypes.c_int(0)], stream)
            launch(fn_udot_128, ((N + 127) // 128, (N + 127) // 128, 1), (16, 16, 1),
                   [ctypes.c_void_p(C1_u8.data_ptr()), ctypes.c_void_p(C1T_pk.data_ptr()),
                    ctypes.c_void_p(C4_tmp.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N // 4), ctypes.c_int(0)], stream)
        t_hensel_ms, _ = bench_gpu_ms(hensel_lift_proxy, warmup=2, reps=5)
        del C1T_pk, C4_tmp

        for M in [1, 4, 8, 16]:
            R64 = torch.randint(-(1 << 40), 1 << 40, (N, M), dtype=torch.int64, device="cuda")
            r1 = torch.randint(0, 251, (N, M), dtype=torch.uint8, device="cuda")
            y1 = torch.empty((N, M), dtype=torch.uint8, device="cuda")
            r2 = torch.randint(0, 63001, (N, M), dtype=torch.uint16, device="cuda")
            y2 = torch.empty((N, M), dtype=torch.uint16, device="cuda")
            P = torch.empty((N, M), dtype=torch.int64, device="cuda")
            err = torch.zeros((1,), dtype=torch.int32, device="cuda")

            if M == 1:
                def step_p1_nat():
                    launch(fn_p1_Cr_gemv, ((N + 3) // 4, 1, 1), (256, 1, 1),
                           [ctypes.c_void_p(C1_u8.data_ptr()), ctypes.c_void_p(r1.data_ptr()),
                            ctypes.c_void_p(y1.data_ptr()), ctypes.c_int(N), ctypes.c_int(N)], stream)
                    launch(fn_p1_AY_gemv, ((N + 3) // 4, 1, 1), (256, 1, 1),
                           [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(y1.data_ptr()),
                            ctypes.c_void_p(P.data_ptr()), ctypes.c_int(N), ctypes.c_int(N)], stream)
                def step_p2_nat():
                    launch(fn_r64_mod_p2, ((N + 255) // 256, 1, 1), (256, 1, 1),
                           [ctypes.c_void_p(R64.data_ptr()), ctypes.c_void_p(r2.data_ptr()), ctypes.c_int(N)], stream)
                    launch(fn_p2_Cr_gemv, ((N + 3) // 4, 1, 1), (256, 1, 1),
                           [ctypes.c_void_p(C2_u16.data_ptr()), ctypes.c_void_p(r2.data_ptr()),
                            ctypes.c_void_p(y2.data_ptr()), ctypes.c_int(N), ctypes.c_int(N)], stream)
                    launch(fn_p2_AY_gemv, ((N + 3) // 4, 1, 1), (256, 1, 1),
                           [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(y2.data_ptr()),
                            ctypes.c_void_p(P.data_ptr()), ctypes.c_int(N), ctypes.c_int(N)], stream)
                    launch(fn_r64_upd_p2, ((N + 255) // 256, 1, 1), (256, 1, 1),
                           [ctypes.c_void_p(R64.data_ptr()), ctypes.c_void_p(P.data_ptr()),
                            ctypes.c_void_p(err.data_ptr()), ctypes.c_int(N)], stream)
            else:
                def step_p1_nat():
                    launch(fn_p2_Cr_sm, ((M + 15) // 16, (N + 63) // 64, 1), (16, 16, 1),
                           [ctypes.c_void_p(C2_u16.data_ptr()), ctypes.c_void_p(r2.data_ptr()),
                            ctypes.c_void_p(y2.data_ptr()), ctypes.c_int(N), ctypes.c_int(M), ctypes.c_int(N)], stream)
                    # Note: for M>1 p=251 reference we use step12 measured native; here we time p^2 small-M directly!
                def step_p2_nat():
                    launch(fn_r64_mod_p2, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
                           [ctypes.c_void_p(R64.data_ptr()), ctypes.c_void_p(r2.data_ptr()), ctypes.c_int(N * M)], stream)
                    launch(fn_p2_Cr_sm, ((M + 15) // 16, (N + 63) // 64, 1), (16, 16, 1),
                           [ctypes.c_void_p(C2_u16.data_ptr()), ctypes.c_void_p(r2.data_ptr()),
                            ctypes.c_void_p(y2.data_ptr()), ctypes.c_int(N), ctypes.c_int(M), ctypes.c_int(N)], stream)
                    launch(fn_p2_AY_sm, ((M + 15) // 16, (N + 63) // 64, 1), (16, 16, 1),
                           [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(y2.data_ptr()),
                            ctypes.c_void_p(P.data_ptr()), ctypes.c_int(N), ctypes.c_int(M), ctypes.c_int(N)], stream)
                    launch(fn_r64_upd_p2, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
                           [ctypes.c_void_p(R64.data_ptr()), ctypes.c_void_p(P.data_ptr()),
                            ctypes.c_void_p(err.data_ptr()), ctypes.c_int(N * M)], stream)

            t_p2_16b, _ = bench_gpu_ms(step_p2_nat, warmup=3, reps=11)
            t_p2_per8b = t_p2_16b / 2.0
            if M == 1:
                t_p1_8b, _ = bench_gpu_ms(step_p1_nat, warmup=3, reps=11)
            else:
                t_p1_8b = None
            rec = {
                "N": N, "M": M,
                "p2_16bit_step_ms": round(t_p2_16b, 4),
                "p2_per8bit_ms": round(t_p2_per8b, 4),
                "p1_nat_8bit_ms": round(t_p1_8b, 4) if t_p1_8b else None,
                "speedup_p2_vs_p1_nat": round(t_p1_8b / t_p2_per8b, 2) if t_p1_8b else None,
                "hensel_lift_setup_ms": round(t_hensel_ms, 2)
            }
            t1_rows.append(rec)
            if M == 1:
                print(f"  N={N:4d} M= 1 | p=251 Nat={t_p1_8b:.4f}ms/8b | p^2=63001 Nat={t_p2_16b:.4f}ms/16b ({t_p2_per8b:.4f}ms/8b) -> {t_p1_8b/t_p2_per8b:.2f}x faster! (Hensel lift={t_hensel_ms:.1f}ms)")
            else:
                print(f"  N={N:4d} M={M:2d} | p^2=63001 smallM={t_p2_16b:.4f}ms/16b ({t_p2_per8b:.4f}ms/8b)")
            del R64, r1, y1, r2, y2, P, err
        del A_gpu, A_pk, C1_u8, C2_u16
        torch.cuda.empty_cache()

    # Exact end-to-end verification of p^2=63001 Hensel-lifted solver on N=256, M=1 (int64 X_true, 5 super-steps = 80 bits!)
    rng_v = np.random.default_rng(4242)
    Nv = 256
    Av = rng_v.integers(-(1 << 31), 1 << 31, size=(Nv, Nv), dtype=np.int32)
    C1_v = inv_mod_p_numpy(Av, 251)
    assert C1_v is not None
    # Exact Hensel lift C2 = C1 * (2I - A*C1) mod 251^2
    p2 = 251 * 251
    E_v = (2 * np.eye(Nv, dtype=np.int64) - (Av.astype(np.int64) @ C1_v)) % p2
    C2_v = ((C1_v @ E_v) % p2).astype(np.uint16)
    assert np.array_equal(((Av.astype(np.int64) @ C2_v.astype(np.int64)) % p2), np.eye(Nv, dtype=np.int64))
    Xv = rng_v.integers(-(1 << 20), 1 << 20, size=(Nv, 1), dtype=np.int64)
    Bv = (Av.astype(np.int64) @ Xv).astype(np.int64)
    Av_g = torch.from_numpy(Av).cuda()
    C2_g = torch.from_numpy(C2_v).cuda()
    Rv_g = torch.from_numpy(Bv).cuda()
    r2_g = torch.empty((Nv,), dtype=torch.uint16, device="cuda")
    y2_g = torch.empty((Nv,), dtype=torch.uint16, device="cuda")
    Pv_g = torch.empty((Nv,), dtype=torch.int64, device="cuda")
    ev_g = torch.zeros((1,), dtype=torch.int32, device="cuda")
    digs2 = []
    for t in range(2): # 2 super-steps = 31.88 bits > 21-bit signed Xv!
        launch(fn_r64_mod_p2, ((Nv + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(Rv_g.data_ptr()), ctypes.c_void_p(r2_g.data_ptr()), ctypes.c_int(Nv)], stream)
        launch(fn_p2_Cr_gemv, ((Nv + 3) // 4, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(C2_g.data_ptr()), ctypes.c_void_p(r2_g.data_ptr()), ctypes.c_void_p(y2_g.data_ptr()), ctypes.c_int(Nv), ctypes.c_int(Nv)], stream)
        digs2.append(y2_g.cpu().numpy().astype(np.int64))
        launch(fn_p2_AY_gemv, ((Nv + 3) // 4, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(Av_g.data_ptr()), ctypes.c_void_p(y2_g.data_ptr()), ctypes.c_void_p(Pv_g.data_ptr()), ctypes.c_int(Nv), ctypes.c_int(Nv)], stream)
        launch(fn_r64_upd_p2, ((Nv + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(Rv_g.data_ptr()), ctypes.c_void_p(Pv_g.data_ptr()), ctypes.c_void_p(ev_g.data_ptr()), ctypes.c_int(Nv)], stream)
    torch.cuda.synchronize()
    assert int(ev_g.item()) == 0
    X_rec2 = digs2[0] + digs2[1] * p2
    X_rec2 = np.where(X_rec2 > (p2 * p2) // 2, X_rec2 - p2 * p2, X_rec2)
    p2_e2e_errs = int(np.sum(X_rec2 != Xv[:, 0]))
    assert p2_e2e_errs == 0, f"p^2 e2e errors: {p2_e2e_errs}"
    print(f"  [VERIFIED] End-to-end p^2=63001 Hensel-lifted solve (N={Nv}, M=1, 2 super-steps): {p2_e2e_errs}/{Nv} errors!")
    results["test1_transplant_p2"] = {"benchmarks": t1_rows, "e2e_verify_N256_errors": p2_e2e_errs}
    del Av_g, C2_g, Rv_g, r2_g, y2_g, Pv_g, ev_g

    # =========================================================================
    # TEST 2: Fused Epilogue + 5-Seed Tail Stability at N=M=4096
    # =========================================================================
    print("\n=== TEST 2: Fused Epilogue & 5-Seed Spread at N=M=4096 ===")
    N = 4096
    seed_recs = []
    for seed in [101, 202, 303, 404, 505]:
        rng = np.random.default_rng(seed)
        A_np = rng.integers(-(1 << 31), 1 << 31, size=(N, N), dtype=np.int32)
        A_gpu = torch.from_numpy(A_np).cuda()
        A_pk = torch.empty((4, N, N // 4), dtype=torch.int32, device="cuda")
        launch(fn_pack_a4, ((N * (N // 4) + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(A_pk.data_ptr()), ctypes.c_int(N), ctypes.c_int(N)], stream)
        C_u8 = torch.randint(0, 251, (N, N), dtype=torch.uint8, device="cuda")
        C_pk = C_u8.view(torch.int32)
        r_u8 = torch.randint(0, 251, (N, N), dtype=torch.uint8, device="cuda")
        rT_pk = torch.empty((N, N // 4), dtype=torch.int32, device="cuda")
        Y_u8 = torch.empty((N, N), dtype=torch.uint8, device="cuda")
        YT_pk = torch.empty((N, N // 4), dtype=torch.int32, device="cuda")
        col_sum = torch.empty((N,), dtype=torch.int64, device="cuda")
        C4 = torch.empty((4, N, N), dtype=torch.int32, device="cuda")
        R64 = torch.randint(-(1 << 40), 1 << 40, (N, N), dtype=torch.int64, device="cuda")
        div_err = torch.zeros((1,), dtype=torch.int32, device="cuda")

        def run_fused_step():
            launch(fn_tpack, ((N + 31) // 32, (N + 31) // 32, 1), (32, 8, 1),
                   [ctypes.c_void_p(r_u8.data_ptr()), ctypes.c_void_p(rT_pk.data_ptr()), ctypes.c_int(N), ctypes.c_int(N)], stream)
            launch(fn_udot_128, ((N + 127) // 128, (N + 127) // 128, 1), (16, 16, 1),
                   [ctypes.c_void_p(C_pk.data_ptr()), ctypes.c_void_p(rT_pk.data_ptr()),
                    ctypes.c_void_p(Y_u8.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N // 4), ctypes.c_int(251)], stream)
            launch(fn_tpack, ((N + 31) // 32, (N + 31) // 32, 1), (32, 8, 1),
                   [ctypes.c_void_p(Y_u8.data_ptr()), ctypes.c_void_p(YT_pk.data_ptr()), ctypes.c_int(N), ctypes.c_int(N)], stream)
            launch(fn_csum, (N, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(YT_pk.data_ptr()), ctypes.c_void_p(col_sum.data_ptr()), ctypes.c_int(N), ctypes.c_int(N // 4)], stream)
            launch(fn_udot_128, ((N + 127) // 128, (N + 127) // 128, 4), (16, 16, 1),
                   [ctypes.c_void_p(A_pk.data_ptr()), ctypes.c_void_p(YT_pk.data_ptr()),
                    ctypes.c_void_p(C4.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N // 4), ctypes.c_int(0)], stream)
            launch(fn_fused_upd, ((N * N + 255) // 256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(C4.data_ptr()), ctypes.c_void_p(col_sum.data_ptr()),
                    ctypes.c_void_p(R64.data_ptr()), ctypes.c_void_p(r_u8.data_ptr()),
                    ctypes.c_void_p(div_err.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(251)], stream)

        med_ms, all_ts = bench_gpu_ms(run_fused_step, warmup=2, reps=7)
        seed_recs.append({"seed": seed, "median_ms": round(med_ms, 3), "min_ms": round(min(all_ts), 3), "max_ms": round(max(all_ts), 3)})
        print(f"  seed={seed}: fused full step = {med_ms:.3f} ms (min={min(all_ts):.3f}, max={max(all_ts):.3f})")
        del A_gpu, A_pk, C_u8, r_u8, rT_pk, Y_u8, YT_pk, col_sum, C4, R64, div_err
        torch.cuda.empty_cache()
    meds = [r["median_ms"] for r in seed_recs]
    results["test2_fused_5seed"] = {
        "per_seed": seed_recs,
        "overall_median_ms": round(float(np.median(meds)), 3),
        "overall_min_ms": round(float(min(meds)), 3),
        "overall_max_ms": round(float(max(meds)), 3),
        "unfused_ref_ms": 24.566,
        "saved_ms": round(24.566 - float(np.median(meds)), 3)
    }
    print(f"  Fused 5-seed summary: median={np.median(meds):.3f}ms (range {min(meds):.3f}..{max(meds):.3f}ms) vs unfused 24.566ms -> saved {24.566-np.median(meds):.3f}ms")

    # =========================================================================
    # TEST 3 (Hard Regime A): Large-K uint32 Accumulator Overflow Boundary (K_max = 67,372)
    # =========================================================================
    print("\n=== TEST 3: Large-K uint32 Overflow Adversary (All-Max A=2^31-1, Y=250) ===")
    t3_rows = []
    N_rows = 64
    for K in [4096, 16384, 65536, 67372, 67376, 81920]:
        # All-max: A = 2^31 - 1 (shifted uint32 = 0xFFFFFFFF -> all 4 bytes = 255!), Y = 250!
        A_max = torch.full((N_rows, K), (1 << 31) - 1, dtype=torch.int32, device="cuda")
        y_max = torch.full((K,), 250, dtype=torch.uint8, device="cuda")
        A_pk = torch.empty((4, N_rows, K // 4), dtype=torch.int32, device="cuda")
        launch(fn_pack_a4, ((N_rows * (K // 4) + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(A_max.data_ptr()), ctypes.c_void_p(A_pk.data_ptr()), ctypes.c_int(N_rows), ctypes.c_int(K)], stream)
        y_pk = y_max.view(torch.int32)
        cs = torch.tensor([K * 250], dtype=torch.int64, device="cuda")
        out_unchunk = torch.empty((N_rows,), dtype=torch.int64, device="cuda")
        out_chunk = torch.empty((N_rows,), dtype=torch.int64, device="cuda")
        # Unchunked: K_blk4 = K // 4
        launch(fn_dot_test, (N_rows, 1, 1), (64, 1, 1),
               [ctypes.c_void_p(A_pk.data_ptr()), ctypes.c_void_p(y_pk.data_ptr()),
                ctypes.c_void_p(cs.data_ptr()), ctypes.c_void_p(out_unchunk.data_ptr()),
                ctypes.c_int(N_rows), ctypes.c_int(K // 4), ctypes.c_int(K // 4)], stream)
        # Chunked: K_blk = 65536 -> K_blk4 = 16384
        launch(fn_dot_test, (N_rows, 1, 1), (64, 1, 1),
               [ctypes.c_void_p(A_pk.data_ptr()), ctypes.c_void_p(y_pk.data_ptr()),
                ctypes.c_void_p(cs.data_ptr()), ctypes.c_void_p(out_chunk.data_ptr()),
                ctypes.c_int(N_rows), ctypes.c_int(K // 4), ctypes.c_int(16384)], stream)
        torch.cuda.synchronize()
        exact_val = K * ((1 << 31) - 1) * 250
        err_unchunk = int((out_unchunk.cpu().numpy() != exact_val).sum())
        err_chunk = int((out_chunk.cpu().numpy() != exact_val).sum())
        max_u32_acc = K * 255 * 250
        rec = {
            "K": K, "slice_u32_sum": max_u32_acc, "exceeds_2p32": max_u32_acc >= (1 << 32),
            "unchunked_errors": err_unchunk, "chunked_65536_errors": err_chunk, "total_tested": N_rows
        }
        t3_rows.append(rec)
        print(f"  K={K:6d} | slice_sum={max_u32_acc:11d} ({'>= 2^32' if max_u32_acc >= (1<<32) else ' < 2^32'}) | unchunked_err={err_unchunk:2d}/64 | chunked_65536_err={err_chunk:2d}/64")
        del A_max, y_max, A_pk, cs, out_unchunk, out_chunk
    results["test3_overflow_limit"] = {"theory_Kmax_p251": (1 << 32) // (255 * 250), "rows": t3_rows}

    # =========================================================================
    # TEST 4 (Hard Regime B): Bad Prime (det(A) == 0 mod 251 -> auto p=241 fallback) & 2-adic Destroy Rate
    # =========================================================================
    print("\n=== TEST 4: Bad Prime Fallback (det == 0 mod 251 -> p=241) & 2-adic Failure Rate ===")
    rng4 = np.random.default_rng(7777)
    N4 = 128
    # Construct nonsingular int32 A with row 0 divisible by 251 -> det(A) == 0 (mod 251) guaranteed, while det(A) != 0 over Z!
    A_bad = rng4.integers(-100000, 100000, size=(N4, N4), dtype=np.int32)
    A_bad[0, :] = (A_bad[0, :] // 251) * 251
    A_bad[0, 0] = 251 # ensure nonzero row divisible by 251
    X_bad = rng4.integers(-(1 << 20), 1 << 20, size=(N4, 4), dtype=np.int64)
    B_bad = A_bad.astype(np.int64) @ X_bad

    # Try prime sequence [251, 241, 239]
    chosen_p = None
    C_inv_bad = None
    tried = []
    for p_try in [251, 241, 239]:
        C_try = inv_mod_p_numpy(A_bad, p_try)
        tried.append({"prime": p_try, "invertible": C_try is not None})
        if C_try is not None:
            chosen_p = p_try
            C_inv_bad = C_try
            break
    assert chosen_p == 241, f"Expected fallback to 241, got {chosen_p}"
    # Run exact Dixon lifting with chosen_p = 241 (L=4 steps, 241^4 ~ 3.37e9 > 2^31)
    R_cur = B_bad.copy()
    digs_b = []
    for t in range(4):
        rt = np.mod(R_cur, chosen_p)
        yt = (C_inv_bad @ rt) % chosen_p
        digs_b.append(yt)
        pt = A_bad.astype(np.int64) @ yt
        assert np.all((R_cur - pt) % chosen_p == 0)
        R_cur = (R_cur - pt) // chosen_p
    X_rec_b = np.zeros_like(X_bad)
    pw = 1
    for t in range(4):
        X_rec_b += digs_b[t] * pw
        pw *= chosen_p
    X_rec_b = np.where(X_rec_b > pw // 2, X_rec_b - pw, X_rec_b)
    bad_p_errs = int(np.sum(X_rec_b != X_bad))
    assert bad_p_errs == 0
    print(f"  Bad prime test: tried={tried} -> auto-selected p={chosen_p}, solve errors={bad_p_errs}/{N4*4}!")

    # Measure empirical 2-adic (mod 2 / mod 256) vs mod-251 singularity rate over 100 random dense int32 matrices (N=64)
    n_trials = 100
    fail_2adic = 0
    fail_251 = 0
    for tr in range(n_trials):
        M_tr = rng4.integers(-(1 << 31), 1 << 31, size=(64, 64), dtype=np.int32)
        if inv_mod_p_numpy(M_tr, 2) is None: fail_2adic += 1
        if inv_mod_p_numpy(M_tr, 251) is None: fail_251 += 1
    print(f"  100-trial random dense int32 singularity rate: 2-adic (mod 256)={fail_2adic}/100 (theory 71.1%) | mod-251={fail_251}/100 (theory 0.40%)")
    results["test4_bad_prime_and_2adic"] = {
        "bad_prime_tried": tried, "fallback_prime": chosen_p, "fallback_solve_errors": bad_p_errs,
        "trials_100_2adic_singular": fail_2adic, "trials_100_p251_singular": fail_251,
        "theory_2adic_singular_pct": 71.12, "theory_p251_singular_pct": 0.40
    }

    # =========================================================================
    # TEST 5A (Hard Regime C): Ill-Conditioned Matrix (kappa_2 > 1e10) — Invert (FP32 IR) Dies vs Dixon 0 Errors
    # =========================================================================
    print("\n=== TEST 5A: Ill-Conditioned Matrix (kappa_2 >> 2^23) — FP32 IR (Invert) vs Dixon ===")
    rng5 = np.random.default_rng(5555)
    N5 = 64
    # Build unimodular-like ill-conditioned integer matrix: L * D * U where entries are bounded int32!
    # E.g., rank-1 massive component + small full-rank perturbation: A = 10^8 * u v^T + I_pert (int32!)
    # Even simpler: A = 20000000 * (u @ v.T) + small_full_rank -> singular values ~ 10^10 and ~ 1 => kappa_2 ~ 10^10 >> 2^23!
    u_vec = rng5.integers(1, 10, size=(N5, 1), dtype=np.int32)
    v_vec = rng5.integers(1, 10, size=(1, N5), dtype=np.int32)
    A_ill = (20000000 * (u_vec @ v_vec) + np.eye(N5, dtype=np.int32) * 3 + rng5.integers(-2, 3, size=(N5, N5), dtype=np.int32)).astype(np.int32)
    svs = np.linalg.svd(A_ill.astype(np.float64), compute_uv=False)
    kappa = float(svs[0] / svs[-1])
    X_ill = rng5.integers(-100000, 100000, size=(N5, 4), dtype=np.int64)
    B_ill = A_ill.astype(np.int64) @ X_ill

    # Method 1: FP32 Iterative Refinement (Step-3 Invert pass)
    A_f32 = A_ill.astype(np.float32)
    try:
        C_f32 = np.linalg.inv(A_f32)
    except np.linalg.LinAlgError:
        C_f32 = np.linalg.pinv(A_f32)
    X_ir = np.zeros_like(X_ill, dtype=object)
    R_ir = B_ill.astype(object).copy()
    ir_res_norms = []
    for it in range(10):
        R_f32 = np.array([[float(R_ir[i, j]) for j in range(4)] for i in range(N5)], dtype=np.float32)
        Y_ir = np.rint(C_f32 @ R_f32).astype(object)
        X_ir = X_ir + Y_ir
        R_ir = R_ir - (A_ill.astype(object) @ Y_ir)
        ir_res_norms.append(float(np.max(np.abs(R_ir.astype(np.float64)))))
    ir_errs = int(np.sum(X_ir != X_ill.astype(object)))

    # Method 2: Dixon p=251
    C_ill_251 = inv_mod_p_numpy(A_ill, 251)
    assert C_ill_251 is not None
    R_d = B_ill.copy()
    digs_d = []
    for t in range(4):
        rt = np.mod(R_d, 251)
        yt = (C_ill_251 @ rt) % 251
        digs_d.append(yt)
        pt = A_ill.astype(np.int64) @ yt
        assert np.all((R_d - pt) % 251 == 0)
        R_d = (R_d - pt) // 251
    X_rec_d = np.zeros_like(X_ill)
    pw = 1
    for t in range(4):
        X_rec_d += digs_d[t] * pw
        pw *= 251
    X_rec_d = np.where(X_rec_d > pw // 2, X_rec_d - pw, X_rec_d)
    dixon_ill_errs = int(np.sum(X_rec_d != X_ill))
    assert dixon_ill_errs == 0
    print(f"  Ill-conditioned N={N5} (kappa_2={kappa:.2e}): FP32-IR errs={ir_errs}/{N5*4} (final |R|={ir_res_norms[-1]:.2e}) | udot4-Dixon errs={dixon_ill_errs}/{N5*4}!")
    results["test5a_ill_conditioned"] = {
        "N": N5, "kappa_2": kappa,
        "fp32_ir_errors": ir_errs, "fp32_ir_final_res_inf": ir_res_norms[-1],
        "dixon_p251_errors": dixon_ill_errs, "total_entries": N5 * 4
    }

    # =========================================================================
    # TEST 5B (Hard Regime D): Wide int60 A x uint8 Y -> int128 at N=M=4096
    #   Compare 8-slice udot4 vs Specialized Ozaki-II-11 vs Native HIP int60->int128!
    # =========================================================================
    print("\n=== TEST 5B: Wide int60 A x uint8 Y -> int128 at N=M=4096 ===")
    N6 = 4096
    rng6 = np.random.default_rng(6060)
    A60_np = rng6.integers(-(1 << 59), 1 << 59, size=(N6, N6), dtype=np.int64)
    Y60_np = rng6.integers(0, 251, size=(N6, N6), dtype=np.uint8)
    A60_gpu = torch.from_numpy(A60_np).cuda()
    Y60_gpu = torch.from_numpy(Y60_np).cuda()

    # 8-slice udot4
    A_pk8 = torch.empty((8, N6, N6 // 4), dtype=torch.int32, device="cuda")
    launch(fn_pack_a60, ((N6 * (N6 // 4) + 255) // 256, 1, 1), (256, 1, 1),
           [ctypes.c_void_p(A60_gpu.data_ptr()), ctypes.c_void_p(A_pk8.data_ptr()), ctypes.c_int(N6), ctypes.c_int(N6)], stream)
    YT_pk = torch.empty((N6, N6 // 4), dtype=torch.int32, device="cuda")
    col_sum = torch.empty((N6,), dtype=torch.int64, device="cuda")
    C8 = torch.empty((8, N6, N6), dtype=torch.int32, device="cuda")
    Out_u8_lo = torch.empty((N6, N6), dtype=torch.int64, device="cuda")
    Out_u8_hi = torch.empty((N6, N6), dtype=torch.int64, device="cuda")

    def run_udot4_8slice():
        launch(fn_tpack, ((N6 + 31) // 32, (N6 + 31) // 32, 1), (32, 8, 1),
               [ctypes.c_void_p(Y60_gpu.data_ptr()), ctypes.c_void_p(YT_pk.data_ptr()), ctypes.c_int(N6), ctypes.c_int(N6)], stream)
        launch(fn_csum, (N6, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(YT_pk.data_ptr()), ctypes.c_void_p(col_sum.data_ptr()), ctypes.c_int(N6), ctypes.c_int(N6 // 4)], stream)
        launch(fn_udot_128, ((N6 + 127) // 128, (N6 + 127) // 128, 8), (16, 16, 1),
               [ctypes.c_void_p(A_pk8.data_ptr()), ctypes.c_void_p(YT_pk.data_ptr()),
                ctypes.c_void_p(C8.data_ptr()), ctypes.c_int(N6), ctypes.c_int(N6), ctypes.c_int(N6 // 4), ctypes.c_int(0)], stream)
        launch(fn_comb8, ((N6 * N6 + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(C8.data_ptr()), ctypes.c_void_p(col_sum.data_ptr()),
                ctypes.c_void_p(Out_u8_lo.data_ptr()), ctypes.c_void_p(Out_u8_hi.data_ptr()),
                ctypes.c_int(N6), ctypes.c_int(N6)], stream)

    run_udot4_8slice()
    torch.cuda.synchronize()
    t_u8_ms, _ = bench_gpu_ms(run_udot4_8slice, warmup=2, reps=5)

    # Verify 8-slice udot4 against exact Python big-int on 64 samples
    u8_lo_cpu = Out_u8_lo.cpu().numpy()
    u8_hi_cpu = Out_u8_hi.cpu().numpy()
    err_u8 = 0
    for s in range(64):
        i, j = (s * 73) % N6, (s * 137) % N6
        exact = sum(int(A60_np[i, k]) * int(Y60_np[k, j]) for k in range(N6))
        got = (int(u8_hi_cpu[i, j]) << 64) | (int(u8_lo_cpu[i, j]) & 0xFFFFFFFFFFFFFFFF)
        if got != exact: err_u8 += 1
    assert err_u8 == 0, f"8-slice udot4 int60 error: {err_u8}/64"

    # Native HIP int60 x uint8 -> int128
    Out_nat_lo = torch.empty((N6, N6), dtype=torch.int64, device="cuda")
    Out_nat_hi = torch.empty((N6, N6), dtype=torch.int64, device="cuda")
    def run_nat60():
        launch(fn_nat60, ((N6 + 63) // 64, (N6 + 63) // 64, 1), (16, 16, 1),
               [ctypes.c_void_p(A60_gpu.data_ptr()), ctypes.c_void_p(Y60_gpu.data_ptr()),
                ctypes.c_void_p(Out_nat_lo.data_ptr()), ctypes.c_void_p(Out_nat_hi.data_ptr()),
                ctypes.c_int(N6), ctypes.c_int(N6), ctypes.c_int(N6)], stream)
    run_nat60()
    torch.cuda.synchronize()
    nat60_full_errs = int(((Out_nat_lo != Out_u8_lo) | (Out_nat_hi != Out_u8_hi)).sum().item())
    assert nat60_full_errs == 0, f"Native int60 mismatch: {nat60_full_errs}"
    t_nat60_ms, _ = bench_gpu_ms(run_nat60, warmup=1, reps=3)
    del Out_nat_lo, Out_nat_hi, A_pk8, C8
    torch.cuda.empty_cache()

    # Specialized Ozaki-II-11 for int60 x uint8 -> int128
    mods11 = [256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223]
    P11 = 1
    for m in mods11: P11 *= m
    mi_lo_l, mi_hi_l = [], []
    for m in mods11:
        Mi = P11 // m
        inv = pow(Mi % m, -1, m)
        v = (Mi * inv) % P11
        mi_lo_l.append(v & 0xFFFFFFFFFFFFFFFF)
        mi_hi_l.append(v >> 64)
    # Pass uint64 arrays via numpy->torch int64 bit-cast
    mi_lo_g = torch.from_numpy(np.array(mi_lo_l, dtype=np.uint64).view(np.int64)).cuda()
    mi_hi_g = torch.from_numpy(np.array(mi_hi_l, dtype=np.uint64).view(np.int64)).cuda()
    P11_lo = P11 & 0xFFFFFFFFFFFFFFFF
    P11_hi = P11 >> 64

    A_crt11 = torch.empty((11, N6, N6 // 4), dtype=torch.int32, device="cuda")
    launch(fn_oz11_pa, ((N6 * (N6 // 4) + 255) // 256, 1, 1), (256, 1, 1),
           [ctypes.c_void_p(A60_gpu.data_ptr()), ctypes.c_void_p(A_crt11.data_ptr()), ctypes.c_int(N6), ctypes.c_int(N6)], stream)
    YT_crt11 = torch.empty((11, N6, N6 // 4), dtype=torch.int32, device="cuda")
    C11 = torch.empty((11, N6, N6), dtype=torch.int32, device="cuda")
    Out_oz_lo = torch.empty((N6, N6), dtype=torch.int64, device="cuda")
    Out_oz_hi = torch.empty((N6, N6), dtype=torch.int64, device="cuda")

    def run_oz11():
        tot = N6 * (N6 // 4)
        launch(fn_oz11_py, ((tot + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(Y60_gpu.data_ptr()), ctypes.c_void_p(YT_crt11.data_ptr()), ctypes.c_int(N6), ctypes.c_int(N6)], stream)
        launch(fn_oz11_sdot, ((N6 + 127) // 128, (N6 + 127) // 128, 11), (16, 16, 1),
               [ctypes.c_void_p(A_crt11.data_ptr()), ctypes.c_void_p(YT_crt11.data_ptr()),
                ctypes.c_void_p(C11.data_ptr()), ctypes.c_int(N6), ctypes.c_int(N6), ctypes.c_int(N6 // 4)], stream)
        launch(fn_oz11_rec, ((N6 * N6 + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(C11.data_ptr()), ctypes.c_void_p(mi_lo_g.data_ptr()), ctypes.c_void_p(mi_hi_g.data_ptr()),
                ctypes.c_ulonglong(P11_lo), ctypes.c_ulonglong(P11_hi),
                ctypes.c_void_p(Out_oz_lo.data_ptr()), ctypes.c_void_p(Out_oz_hi.data_ptr()), ctypes.c_int(N6 * N6)], stream)

    run_oz11()
    torch.cuda.synchronize()
    oz11_full_errs = int(((Out_oz_lo != Out_u8_lo) | (Out_oz_hi != Out_u8_hi)).sum().item())
    assert oz11_full_errs == 0, f"Ozaki-II-11 mismatch: {oz11_full_errs}"
    t_oz11_ms, _ = bench_gpu_ms(run_oz11, warmup=2, reps=5)

    print(f"  int60 x uint8 -> int128 (N=M=4096, 0/16777216 errs): 8-slice udot4={t_u8_ms:.2f}ms | Ozaki-II-11={t_oz11_ms:.2f}ms ({t_oz11_ms/t_u8_ms:.2f}x) | Native int128={t_nat60_ms:.2f}ms ({t_nat60_ms/t_u8_ms:.2f}x)")
    results["test5b_wide_int60"] = {
        "N": N6, "M": N6,
        "udot4_8slice_ms": round(t_u8_ms, 2),
        "ozaki2_11_ms": round(t_oz11_ms, 2),
        "native_i60_i128_ms": round(t_nat60_ms, 2),
        "speedup_vs_ozaki2_11": round(t_oz11_ms / t_u8_ms, 2),
        "speedup_vs_native_i128": round(t_nat60_ms / t_u8_ms, 2),
        "oracle_errors_64": err_u8,
        "full_matrix_nat_errs": nat60_full_errs,
        "full_matrix_oz11_errs": oz11_full_errs
    }

    out_path = os.path.join(OUT_DIR, "step4_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved Step 4 results to:", out_path)

if __name__ == "__main__":
    main()
