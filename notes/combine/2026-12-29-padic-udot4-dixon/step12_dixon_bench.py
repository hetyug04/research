# step12_dixon_bench.py
# /combine Step 1 & Step 2: End-to-End Exact Integer/Rational Linear System Solving (AX = B)
# via Dixon p-adic Lifting on AMD Radeon RX 6750 XT (gfx1031) vs Strongest Native Baselines:
#   - Method A: Byte-Sliced udot4 Dixon (p=251, adaptive tile, GPU blocked Gauss-Jordan inv)
#   - Method B: K-Blocked 4-Byte Exact FP32 rocBLAS sgemm Dixon (p=251)
#   - Method C: Tuned Native HIP int32 x uint8 -> int64 Dixon (adaptive GEMV / small-M / 64x64)
#   - Method D: Specialized Ozaki-II-7 INT8-CRT (v_dot4_i32_i8, 7 moduli for int32 x uint8 -> int64)
#   - Method E1: CPU 20T AVX2/OpenMP Dixon (p=251)
#   - Method E2: CPU 20T OpenBLAS FP64 Large-Prime Dixon (p=1048573 ~ 2^20, 20 bits/step, LinBox/FFLAS style)
#
# Full-matrix exact verification (0 bit errors across ALL N*M entries) + Rational solve (N=64, 128)
# with Wang's exact rational reconstruction verifying A @ U == d * B in Python big-ints!

import ctypes
import glob
import json
import math
import os
import time
import numpy as np
import torch

# Load MSYS2 OpenMP runtime + compiled CPU reference DLL
os.add_dll_directory(r"C:\msys64\mingw64\bin")
OUT_DIR = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-padic-udot4-dixon"
cpu_dll = ctypes.CDLL(os.path.join(OUT_DIR, "cpu_dixon_ref.dll"))
cpu_dll.cpu_gemm_i32_u8_i64.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
cpu_dll.cpu_gemm_u8_mod251.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
cpu_dll.cpu_inv_mod251.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
cpu_dll.cpu_inv_mod251.restype = ctypes.c_int
cpu_dll.cpu_panel_gj_mod251.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
cpu_dll.cpu_panel_gj_mod251.restype = ctypes.c_int

# Load HIPRTC + HIP runtime from PyTorch ROCm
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

extern "C" {

// ===========================================================================
// 1. Setup & Utility Kernels (A mod 251, A_pk 4-byte slices, Y pack + colsum)
// ===========================================================================
__global__ void mod251_i32_to_u8(const int* __restrict__ A, unsigned char* __restrict__ out, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r = A[idx] % 251;
    if (r < 0) r += 251;
    out[idx] = (unsigned char)r;
}

__global__ void pack_a_4slices(const unsigned int* __restrict__ A,
                               unsigned int* __restrict__ A_pk,
                               int N, int K) {
    int K4 = K >> 2;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = N * K4;
    if (tid >= tot) return;
    const u4 v = *reinterpret_cast<const u4*>(A + (size_t)tid * 4);
    unsigned int w0 = v.x ^ 0x80000000u;
    unsigned int w1 = v.y ^ 0x80000000u;
    unsigned int w2 = v.z ^ 0x80000000u;
    unsigned int w3 = v.w ^ 0x80000000u;
    A_pk[(size_t)0 * tot + tid] = (w0 & 0xFFu) | ((w1 & 0xFFu) << 8) | ((w2 & 0xFFu) << 16) | ((w3 & 0xFFu) << 24);
    A_pk[(size_t)1 * tot + tid] = ((w0 >> 8) & 0xFFu) | (((w1 >> 8) & 0xFFu) << 8) | (((w2 >> 8) & 0xFFu) << 16) | (((w3 >> 8) & 0xFFu) << 24);
    A_pk[(size_t)2 * tot + tid] = ((w0 >> 16) & 0xFFu) | (((w1 >> 16) & 0xFFu) << 8) | (((w2 >> 16) & 0xFFu) << 16) | (((w3 >> 16) & 0xFFu) << 24);
    A_pk[(size_t)3 * tot + tid] = (w0 >> 24) | ((w1 >> 24) << 8) | ((w2 >> 24) << 16) | ((w3 >> 24) << 24);
}

// Pack row-major uint8 X (K x M) -> transposed uint32 XT_pk (M x K/4) AND compute col_sum[0..M-1]
// Launch: grid=(M, 1, 1), block=(256, 1, 1) — fast for any M <= 4096!
__global__ void transpose_pack_u8_and_colsum(const unsigned char* __restrict__ X,
                                             unsigned int* __restrict__ XT_pk,
                                             long long* __restrict__ col_sum,
                                             int K, int M) {
    int j = blockIdx.x;
    if (j >= M) return;
    int tid = threadIdx.x;
    int K4 = K >> 2;
    unsigned int acc = 0;
    for (int k4 = tid; k4 < K4; k4 += 256) {
        int k = k4 << 2;
        unsigned int b0 = X[(size_t)(k + 0) * M + j];
        unsigned int b1 = X[(size_t)(k + 1) * M + j];
        unsigned int b2 = X[(size_t)(k + 2) * M + j];
        unsigned int b3 = X[(size_t)(k + 3) * M + j];
        XT_pk[(size_t)j * K4 + k4] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        acc += b0 + b1 + b2 + b3;
    }
    if (col_sum != nullptr) {
        __shared__ unsigned int s[256];
        s[tid] = acc;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) s[tid] += s[tid + st];
            __syncthreads();
        }
        if (tid == 0) col_sum[j] = (long long)s[0];
    }
}

// Fast tiled transpose+pack for large M (e.g. M >= 128): X (K x M uint8) -> XT_pk (M x K/4 uint32)
__global__ void transpose_pack_u8_tiled(const unsigned char* __restrict__ X,
                                        unsigned int* __restrict__ XT_pk,
                                        int K, int M) {
    __shared__ unsigned char tile[32][33];
    int bx = blockIdx.x * 32; // M col
    int by = blockIdx.y * 32; // K row
    int tx = threadIdx.x, ty = threadIdx.y; // 32 x 8 threads
    #pragma unroll
    for (int r = 0; r < 32; r += 8) {
        int gr = by + ty + r;
        int gc = bx + tx;
        tile[ty + r][tx] = (gr < K && gc < M) ? X[(size_t)gr * M + gc] : 0;
    }
    __syncthreads();
    // Write transposed: row = bx + ty*4.. , col4 = (by + tx*4)/4
    // Easier: tx in 0..7 (8 uint32s along K/4), ty in 0..31? We have blockDim=(32,8)=256 threads!
    int tid = ty * 32 + tx;
    int col_m = bx + (tid >> 3);    // 0..31
    int k4_loc = tid & 7;           // 0..7 -> k = k4_loc*4 .. +3
    int K4 = K >> 2;
    if (col_m < M && (by >> 2) + k4_loc < K4) {
        int k = k4_loc << 2;
        unsigned int w = (unsigned int)tile[k + 0][col_m - bx]
                       | ((unsigned int)tile[k + 1][col_m - bx] << 8)
                       | ((unsigned int)tile[k + 2][col_m - bx] << 16)
                       | ((unsigned int)tile[k + 3][col_m - bx] << 24);
        XT_pk[(size_t)col_m * K4 + (by >> 2) + k4_loc] = w;
    }
}

__global__ void colsum_from_packed(const unsigned int* __restrict__ XT_pk,
                                   long long* __restrict__ col_sum,
                                   int M, int K4) {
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
    s[tid] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s[tid] += s[tid + st];
        __syncthreads();
    }
    if (tid == 0) col_sum[j] = (long long)s[0];
}

// ===========================================================================
// 2. Blocked Gauss-Jordan Inversion Helpers (Pure GPU trailing updates + swaps)
// ===========================================================================
__global__ void apply_row_swaps_mod251(unsigned char* __restrict__ W,
                                       const int* __restrict__ piv,
                                       int N, int k0, int B) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    if (col >= k0 && col < k0 + B) return; // panel itself already swapped
    for (int j = 0; j < B; ++j) {
        int r0 = k0 + j;
        int pr = piv[j];
        if (pr != r0) {
            unsigned char tmp = W[(size_t)r0 * N + col];
            W[(size_t)r0 * N + col] = W[(size_t)pr * N + col];
            W[(size_t)pr * N + col] = tmp;
        }
    }
}

__global__ void gj_schur_update_mod251(unsigned char* __restrict__ W,
                                       const unsigned int* __restrict__ Prod,
                                       const unsigned char* __restrict__ T_panel,
                                       int N, int k0, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = N * N;
    if (idx >= tot) return;
    int r = idx / N;
    int c = idx - r * N;
    if (c >= k0 && c < k0 + B) {
        W[idx] = T_panel[(size_t)r * B + (c - k0)];
    } else if (r >= k0 && r < k0 + B) {
        W[idx] = (unsigned char)(Prod[idx] % 251u);
    } else {
        W[idx] = (unsigned char)(((unsigned int)W[idx] + Prod[idx]) % 251u);
    }
}

// ===========================================================================
// 3. udot4 GEMM Kernels (128x128 for large M, 64x16 for small M, GEMV for M=1)
// ===========================================================================
__global__ void __launch_bounds__(256)
gemm_udot4_128x128(const unsigned int* __restrict__ A_pk,
                   const unsigned int* __restrict__ BT_pk,
                   unsigned int* __restrict__ C_out,
                   int M_rows, int N_cols, int K4, int mod251_flag) {
    constexpr int BM = 128, BN = 128, BK4 = 16;
    __shared__ unsigned int As[BK4][BM + 4];
    __shared__ unsigned int Bs[BK4][BN + 4];

    int sl = blockIdx.z;
    const unsigned int* Ab = A_pk + (size_t)sl * M_rows * K4;
    const unsigned int* Bb = BT_pk;
    unsigned int* Cb = C_out + (size_t)sl * M_rows * N_cols;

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
            u4 v = (gr < M_rows && gc + 3 < K4) ? *reinterpret_cast<const u4*>(Ab + (size_t)gr * K4 + gc) : u4{0,0,0,0};
            As[load_c4 + 0][r] = v.x; As[load_c4 + 1][r] = v.y;
            As[load_c4 + 2][r] = v.z; As[load_c4 + 3][r] = v.w;
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = load_r0 + s * 64;
            int gr = block_col + r;
            int gc = k0 + load_c4;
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
    if (mod251_flag == 0) {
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
                            if (gc + jj < N_cols) C8[(size_t)gr * N_cols + gc + jj] = (unsigned char)(acc[bi*4+i][bj*4+jj] % 251u);
                    }
            }
    }
}

// Small-M udot4 GEMM: BM=64, BN=16, BK4=16 (16x16 threads, each computes 4x1 output). Zero wasted cols for M=16, 64!
__global__ void __launch_bounds__(256)
gemm_udot4_64x16(const unsigned int* __restrict__ A_pk,
                 const unsigned int* __restrict__ BT_pk,
                 unsigned int* __restrict__ C_out,
                 int M_rows, int N_cols, int K4, int mod251_flag) {
    constexpr int BM = 64, BN = 16, BK4 = 16;
    __shared__ unsigned int As[BK4][BM + 4];
    __shared__ unsigned int Bs[BK4][BN + 4];

    int sl = blockIdx.z;
    const unsigned int* Ab = A_pk + (size_t)sl * M_rows * K4;
    const unsigned int* Bb = BT_pk;
    unsigned int* Cb = C_out + (size_t)sl * M_rows * N_cols;

    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;
    int a_r = tid >> 2;
    int a_c4 = (tid & 3) << 2;

    unsigned int acc[4] = {0, 0, 0, 0};
    for (int k0 = 0; k0 < K4; k0 += BK4) {
        int gr = block_row + a_r, gc = k0 + a_c4;
        u4 va = (gr < M_rows && gc + 3 < K4) ? *reinterpret_cast<const u4*>(Ab + (size_t)gr * K4 + gc) : u4{0,0,0,0};
        As[a_c4 + 0][a_r] = va.x; As[a_c4 + 1][a_r] = va.y;
        As[a_c4 + 2][a_r] = va.z; As[a_c4 + 3][a_r] = va.w;

        if (tid < 64) {
            int br = tid >> 2; // 0..15
            int bc4 = (tid & 3) << 2;
            int bgr = block_col + br, bgc = k0 + bc4;
            u4 vb = (bgr < N_cols && bgc + 3 < K4) ? *reinterpret_cast<const u4*>(Bb + (size_t)bgr * K4 + bgc) : u4{0,0,0,0};
            Bs[bc4 + 0][br] = vb.x; Bs[bc4 + 1][br] = vb.y;
            Bs[bc4 + 2][br] = vb.z; Bs[bc4 + 3][br] = vb.w;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK4; ++kk) {
            unsigned int b = Bs[kk][tx];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[i] = __builtin_amdgcn_udot4(As[kk][ty * 4 + i], b, acc[i], false);
        }
        __syncthreads();
    }
    int gc = block_col + tx;
    if (gc < N_cols) {
        if (mod251_flag == 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int gr = block_row + ty * 4 + i;
                if (gr < M_rows) Cb[(size_t)gr * N_cols + gc] = acc[i];
            }
        } else {
            unsigned char* C8 = reinterpret_cast<unsigned char*>(C_out);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int gr = block_row + ty * 4 + i;
                if (gr < M_rows) C8[(size_t)gr * N_cols + gc] = (unsigned char)(acc[i] % 251u);
            }
        }
    }
}

// Fused M=1 GEMV for 4-slice udot4 -> int64 (1 block of 256 threads computes 4 rows = 1 warp/64 threads per row!)
__global__ void gemv_udot4_4slices_i64(const unsigned int* __restrict__ A_pk,
                                       const unsigned int* __restrict__ y_pk,
                                       const long long* __restrict__ col_sum_y,
                                       long long* __restrict__ out,
                                       int N, int K4) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    int lane = threadIdx.x & 63;
    if (row >= N) return;
    size_t tot = (size_t)N * K4;
    const unsigned int* a0 = A_pk + (size_t)row * K4;
    const unsigned int* a1 = a0 + tot;
    const unsigned int* a2 = a1 + tot;
    const unsigned int* a3 = a2 + tot;
    unsigned int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int k = lane; k < K4; k += 64) {
        unsigned int yv = y_pk[k];
        s0 = __builtin_amdgcn_udot4(a0[k], yv, s0, false);
        s1 = __builtin_amdgcn_udot4(a1[k], yv, s1, false);
        s2 = __builtin_amdgcn_udot4(a2[k], yv, s2, false);
        s3 = __builtin_amdgcn_udot4(a3[k], yv, s3, false);
    }
    __shared__ unsigned int sh[4][4][64];
    int wid = threadIdx.x >> 6;
    sh[wid][0][lane] = s0; sh[wid][1][lane] = s1;
    sh[wid][2][lane] = s2; sh[wid][3][lane] = s3;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (lane < st) {
            sh[wid][0][lane] += sh[wid][0][lane + st];
            sh[wid][1][lane] += sh[wid][1][lane + st];
            sh[wid][2][lane] += sh[wid][2][lane + st];
            sh[wid][3][lane] += sh[wid][3][lane + st];
        }
        __syncthreads();
    }
    if (lane == 0) {
        unsigned long long u_sum = (unsigned long long)sh[wid][0][0]
                                 + ((unsigned long long)sh[wid][1][0] << 8)
                                 + ((unsigned long long)sh[wid][2][0] << 16)
                                 + ((unsigned long long)sh[wid][3][0] << 24);
        out[row] = (long long)u_sum - (col_sum_y[0] << 31);
    }
}

// Fused M=1 GEMV for 1-slice udot4 mod 251 (C @ r_t mod 251)
__global__ void gemv_udot4_1slice_mod251(const unsigned int* __restrict__ C_pk,
                                         const unsigned int* __restrict__ r_pk,
                                         unsigned char* __restrict__ y_out,
                                         int N, int K4) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    int lane = threadIdx.x & 63;
    if (row >= N) return;
    const unsigned int* crow = C_pk + (size_t)row * K4;
    unsigned int acc = 0;
    for (int k = lane; k < K4; k += 64)
        acc = __builtin_amdgcn_udot4(crow[k], r_pk[k], acc, false);
    __shared__ unsigned int sh[4][64];
    int wid = threadIdx.x >> 6;
    sh[wid][lane] = acc;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (lane < st) sh[wid][lane] += sh[wid][lane + st];
        __syncthreads();
    }
    if (lane == 0) y_out[row] = (unsigned char)(sh[wid][0] % 251u);
}

// Combine 4 slices -> int64 P_t
__global__ void combine_4slices_i64(const unsigned int* __restrict__ C4,
                                    const long long* __restrict__ col_sum_y,
                                    long long* __restrict__ P_out,
                                    int N, int M) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t NM = (size_t)N * M;
    if (idx >= NM) return;
    int j = (int)(idx % (size_t)M);
    unsigned long long u_sum = (unsigned long long)C4[idx]
                             + ((unsigned long long)C4[NM + idx] << 8)
                             + ((unsigned long long)C4[2 * NM + idx] << 16)
                             + ((unsigned long long)C4[3 * NM + idx] << 24);
    P_out[idx] = (long long)u_sum - (col_sum_y[j] << 31);
}

// ===========================================================================
// 4. Residual Update & Exact Divisibility Verification (int128 R_t stored as lo/hi!)
// ===========================================================================
__global__ void r128_mod251(const unsigned long long* __restrict__ R_lo,
                            const long long* __restrict__ R_hi,
                            unsigned char* __restrict__ r_out,
                            int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    __int128 val = (((__int128)R_hi[idx]) << 64) | (unsigned long long)R_lo[idx];
    int rem = (int)(val % 251);
    if (rem < 0) rem += 251;
    r_out[idx] = (unsigned char)rem;
}

__global__ void r128_sub_div251(unsigned long long* __restrict__ R_lo,
                                long long* __restrict__ R_hi,
                                const long long* __restrict__ P,
                                unsigned int* __restrict__ div_err_cnt,
                                int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    __int128 val = (((__int128)R_hi[idx]) << 64) | (unsigned long long)R_lo[idx];
    __int128 diff = val - (__int128)P[idx];
    if ((int)(diff % 251) != 0) atomicAdd(div_err_cnt, 1u);
    __int128 nxt = diff / 251;
    R_lo[idx] = (unsigned long long)nxt;
    R_hi[idx] = (long long)(nxt >> 64);
}

// Fast int64 R_t update (used for standard int64 residual regime)
__global__ void r64_mod251(const long long* __restrict__ R,
                           unsigned char* __restrict__ r_out,
                           int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long long rem = R[idx] % 251LL;
    if (rem < 0) rem += 251LL;
    r_out[idx] = (unsigned char)rem;
}

__global__ void r64_sub_div251(long long* __restrict__ R,
                               const long long* __restrict__ P,
                               unsigned int* __restrict__ div_err_cnt,
                               int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long long diff = R[idx] - P[idx];
    if (diff % 251LL != 0) atomicAdd(div_err_cnt, 1u);
    R[idx] = diff / 251LL;
}

// ===========================================================================
// 5. Baseline C: Tuned Native HIP int32 x uint8 -> int64 (GEMV / 64x16 / 64x64)
// ===========================================================================
__global__ void gemv_native_i32_u8_i64(const int* __restrict__ A,
                                       const unsigned char* __restrict__ y,
                                       long long* __restrict__ out,
                                       int N, int K) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    int lane = threadIdx.x & 63;
    if (row >= N) return;
    const i4* arow = reinterpret_cast<const i4*>(A + (size_t)row * K);
    const unsigned int* y4 = reinterpret_cast<const unsigned int*>(y);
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

__global__ void __launch_bounds__(256)
gemm_native_i32_u8_i64_64x16(const int* __restrict__ A,
                             const unsigned char* __restrict__ B,
                             long long* __restrict__ C,
                             int M_rows, int N_cols, int K) {
    constexpr int BM = 64, BN = 16, BK = 16;
    __shared__ int As[BK][BM + 1];
    __shared__ unsigned int Bs[BK][BN + 1];
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;
    long long acc[4] = {0, 0, 0, 0};
    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 4, c = idx & 15;
            int gr = block_row + r, gc = k0 + c;
            As[c][r] = (gr < M_rows && gc < K) ? A[(size_t)gr * K + gc] : 0;
        }
        {
            int r = tid >> 4, c = tid & 15;
            int gr = k0 + r, gc = block_col + c;
            Bs[r][c] = (gr < K && gc < N_cols) ? (unsigned int)B[(size_t)gr * N_cols + gc] : 0u;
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
    if (gc < N_cols) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int gr = block_row + ty * 4 + i;
            if (gr < M_rows) C[(size_t)gr * N_cols + gc] = acc[i];
        }
    }
}

__global__ void __launch_bounds__(256)
gemm_native_i32_u8_i64_64x64(const int* __restrict__ A,
                             const unsigned char* __restrict__ B,
                             long long* __restrict__ C,
                             int M_rows, int N_cols, int K) {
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
            As[c][r] = (gr < M_rows && gc < K) ? A[(size_t)gr * K + gc] : 0;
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
        if (gr < M_rows)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gc = block_col + tx * 4 + j;
                if (gc < N_cols) C[(size_t)gr * N_cols + gc] = acc[i][j];
            }
    }
}

// ===========================================================================
// 6. Baseline D: Specialized Ozaki-II-7 INT8-CRT (7 coprime moduli <= 256)
//    Moduli: {256, 255, 253, 251, 247, 241, 239} -> P7 = 58925758645104000 (~2^55.71)
// ===========================================================================
__device__ __forceinline__ signed char cmod_i32(int x, int m) {
    int r = x % m;
    int half = m >> 1;
    if (r >= half) r -= m;
    if (r < -half) r += m;
    return (signed char)r;
}

__global__ void oz7_pack_a(const int* __restrict__ A,
                           unsigned int* __restrict__ A_crt,
                           int N, int K) {
    const int mods[7] = {256, 255, 253, 251, 247, 241, 239};
    int K4 = K >> 2;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = N * K4;
    if (tid >= tot) return;
    i4 v = *reinterpret_cast<const i4*>(A + (size_t)tid * 4);
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        int m = mods[r];
        unsigned int b0 = (unsigned char)cmod_i32(v.x, m);
        unsigned int b1 = (unsigned char)cmod_i32(v.y, m);
        unsigned int b2 = (unsigned char)cmod_i32(v.z, m);
        unsigned int b3 = (unsigned char)cmod_i32(v.w, m);
        A_crt[(size_t)r * tot + tid] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

__global__ void oz7_pack_yt(const unsigned char* __restrict__ Y,
                            unsigned int* __restrict__ YT_crt,
                            int K, int M) {
    const int mods[7] = {256, 255, 253, 251, 247, 241, 239};
    int K4 = K >> 2;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = M * K4;
    if (tid >= tot) return;
    int j = tid / K4;
    int k4 = tid - j * K4;
    int k = k4 << 2;
    int y0 = (int)Y[(size_t)(k + 0) * M + j];
    int y1 = (int)Y[(size_t)(k + 1) * M + j];
    int y2 = (int)Y[(size_t)(k + 2) * M + j];
    int y3 = (int)Y[(size_t)(k + 3) * M + j];
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        int m = mods[r];
        unsigned int b0 = (unsigned char)cmod_i32(y0, m);
        unsigned int b1 = (unsigned char)cmod_i32(y1, m);
        unsigned int b2 = (unsigned char)cmod_i32(y2, m);
        unsigned int b3 = (unsigned char)cmod_i32(y3, m);
        YT_crt[(size_t)r * tot + tid] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

__global__ void __launch_bounds__(256)
gemm_sdot4_crt7_128x128(const unsigned int* __restrict__ A_crt,
                        const unsigned int* __restrict__ BT_crt,
                        int* __restrict__ C7,
                        int M_rows, int N_cols, int K4) {
    constexpr int BM = 128, BN = 128, BK4 = 16;
    __shared__ unsigned int As[BK4][BM + 4];
    __shared__ unsigned int Bs[BK4][BN + 4];

    int sl = blockIdx.z; // 0..6
    const unsigned int* Ab = A_crt + (size_t)sl * M_rows * K4;
    const unsigned int* Bb = BT_crt + (size_t)sl * N_cols * K4;
    int* Cb = C7 + (size_t)sl * M_rows * N_cols;

    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;
    int load_r0 = tid >> 2;
    int load_c4 = (tid & 3) << 2;

    int acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0;

    for (int k0 = 0; k0 < K4; k0 += BK4) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = load_r0 + s * 64;
            int gr = block_row + r, gc = k0 + load_c4;
            u4 v = (gr < M_rows && gc + 3 < K4) ? *reinterpret_cast<const u4*>(Ab + (size_t)gr * K4 + gc) : u4{0,0,0,0};
            As[load_c4 + 0][r] = v.x; As[load_c4 + 1][r] = v.y;
            As[load_c4 + 2][r] = v.z; As[load_c4 + 3][r] = v.w;
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = load_r0 + s * 64;
            int gr = block_col + r, gc = k0 + load_c4;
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
            int ar[8] = {(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w, (int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
            int br[8] = {(int)b0.x, (int)b0.y, (int)b0.z, (int)b0.w, (int)b1.x, (int)b1.y, (int)b1.z, (int)b1.w};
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

__global__ void oz7_reconstruct_i64(const int* __restrict__ C7,
                                    const unsigned long long* __restrict__ Mi_invMi,
                                    unsigned long long P7,
                                    long long* __restrict__ Out,
                                    int total) {
    const int mods[7] = {256, 255, 253, 251, 247, 241, 239};
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)total) return;
    unsigned __int128 acc = 0;
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        int m = mods[r];
        int rem = C7[(size_t)r * total + idx] % m;
        if (rem < 0) rem += m;
        acc += (unsigned __int128)(unsigned long long)rem * (unsigned __int128)Mi_invMi[r];
    }
    unsigned long long val = (unsigned long long)(acc % (unsigned __int128)P7);
    unsigned long long half = P7 >> 1;
    Out[idx] = (val > half) ? (long long)(val - P7) : (long long)val;
}

// ===========================================================================
// 7. Baseline B: FP32-Split K-Blocked Exact rocBLAS Helper Kernels
// ===========================================================================
__global__ void fp32_unpack_a_4slices(const unsigned int* __restrict__ A,
                                      float* __restrict__ A_f32_4,
                                      int N, int K) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t NK = (size_t)N * K;
    if (idx >= NK) return;
    unsigned int w = A[idx] ^ 0x80000000u;
    A_f32_4[0 * NK + idx] = (float)((int)(w & 0xFFu) - 128);
    A_f32_4[1 * NK + idx] = (float)((int)((w >> 8) & 0xFFu) - 128);
    A_f32_4[2 * NK + idx] = (float)((int)((w >> 16) & 0xFFu) - 128);
    A_f32_4[3 * NK + idx] = (float)((int)(w >> 24) - 128);
}

__global__ void fp32_accum_exact_i64(const float* __restrict__ Cf,
                                     long long* __restrict__ Acc,
                                     int total, int zero_init) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long long v = __float2ll_rn(Cf[idx]);
    Acc[idx] = zero_init ? v : (Acc[idx] + v);
}

__global__ void fp32_combine_4slices_i64(const long long* __restrict__ Acc4,
                                         const long long* __restrict__ row_sum_a4,
                                         const long long* __restrict__ col_sum_yc,
                                         const long long* __restrict__ col_sum_y,
                                         long long* __restrict__ Out,
                                         int N, int M, int K) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t NM = (size_t)N * M;
    if (idx >= NM) return;
    int i = (int)(idx / (size_t)M);
    int j = (int)(idx - (size_t)i * M);
    long long yc = col_sum_yc[j]; // sum(y - 125)
    long long base = 128LL * 125LL * (long long)K + 128LL * yc;
    unsigned long long u_sum = 0;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        long long sl_val = Acc4[(size_t)s * NM + idx] + 125LL * row_sum_a4[(size_t)s * N + i] + base;
        u_sum += ((unsigned long long)sl_val) << (8 * s);
    }
    Out[idx] = (long long)u_sum - (col_sum_y[j] << 31);
}

// Exact B = A @ X_true in int128 via 4-byte A x 4-byte X (both shifted +2^31) using 16 slices or simple udot4
// Actually for X_true in [-2^31, 2^31-1]: write X_true = x0 + 256*x1 + 2^16*x2 + 2^24*x3 - 2^31, compute 4 exact A @ x_s (each fits int64!) and combine in int128!
__global__ void accum_b128_from_slice(unsigned long long* __restrict__ B_lo,
                                      long long* __restrict__ B_hi,
                                      const long long* __restrict__ P_slice,
                                      int shift_bits, int sign_mult, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    __int128 cur = (((__int128)B_hi[idx]) << 64) | (unsigned long long)B_lo[idx];
    __int128 term = ((__int128)P_slice[idx] * (__int128)sign_mult) << shift_bits;
    cur += term;
    B_lo[idx] = (unsigned long long)cur;
    B_hi[idx] = (long long)(cur >> 64);
}

} // extern "C"
"""

def compile_hip(src):
    prog = ctypes.c_void_p()
    assert hiprtc.hiprtcCreateProgram(ctypes.byref(prog), src.encode(), b"dixon.hip", 0, None, None) == 0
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

def bench_gpu_ms(fn, warmup=2, reps=5):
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

def bench_cpu_ms(fn, warmup=1, reps=3):
    for _ in range(warmup): fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2]

def wang_rational_recon(a, m):
    """Exact Wang's rational reconstruction: find (num, den) with num/den == a (mod m), |num|, den <= sqrt(m/2)."""
    bound = math.isqrt(m // 2)
    r0, r1 = m, a % m
    t0, t1 = 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if t1 < 0:
        r1, t1 = -r1, -t1
    if t1 == 0 or t1 > bound or math.gcd(abs(r1), t1) != 1:
        return None
    return r1, t1

class DixonGPU:
    def __init__(self, mod, stream):
        self.stream = stream
        self.fn_mod251 = get_fn(mod, b"mod251_i32_to_u8")
        self.fn_pack_a = get_fn(mod, b"pack_a_4slices")
        self.fn_tpack_cs = get_fn(mod, b"transpose_pack_u8_and_colsum")
        self.fn_tpack_tile = get_fn(mod, b"transpose_pack_u8_tiled")
        self.fn_cs_pk = get_fn(mod, b"colsum_from_packed")
        self.fn_swaps = get_fn(mod, b"apply_row_swaps_mod251")
        self.fn_gj_upd = get_fn(mod, b"gj_schur_update_mod251")
        self.fn_udot_128 = get_fn(mod, b"gemm_udot4_128x128")
        self.fn_udot_64x16 = get_fn(mod, b"gemm_udot4_64x16")
        self.fn_udot_gemv4 = get_fn(mod, b"gemv_udot4_4slices_i64")
        self.fn_udot_gemv1 = get_fn(mod, b"gemv_udot4_1slice_mod251")
        self.fn_comb4 = get_fn(mod, b"combine_4slices_i64")
        self.fn_r128_mod = get_fn(mod, b"r128_mod251")
        self.fn_r128_upd = get_fn(mod, b"r128_sub_div251")
        self.fn_r64_mod = get_fn(mod, b"r64_mod251")
        self.fn_r64_upd = get_fn(mod, b"r64_sub_div251")
        self.fn_nat_gemv = get_fn(mod, b"gemv_native_i32_u8_i64")
        self.fn_nat_64x16 = get_fn(mod, b"gemm_native_i32_u8_i64_64x16")
        self.fn_nat_64x64 = get_fn(mod, b"gemm_native_i32_u8_i64_64x64")
        self.fn_oz7_pack_a = get_fn(mod, b"oz7_pack_a")
        self.fn_oz7_pack_yt = get_fn(mod, b"oz7_pack_yt")
        self.fn_oz7_sdot = get_fn(mod, b"gemm_sdot4_crt7_128x128")
        self.fn_oz7_recon = get_fn(mod, b"oz7_reconstruct_i64")
        self.fn_fp32_unp_a = get_fn(mod, b"fp32_unpack_a_4slices")
        self.fn_fp32_acc = get_fn(mod, b"fp32_accum_exact_i64")
        self.fn_fp32_comb = get_fn(mod, b"fp32_combine_4slices_i64")
        self.fn_acc_b128 = get_fn(mod, b"accum_b128_from_slice")

        # Precompute Ozaki-II-7 CRT constants
        mods7 = [256, 255, 253, 251, 247, 241, 239]
        P7 = 1
        for m in mods7: P7 *= m
        self.P7 = P7
        mi_inv = []
        for m in mods7:
            Mi = P7 // m
            inv = pow(Mi % m, -1, m)
            mi_inv.append((Mi * inv) % P7)
        self.oz7_mi_inv = torch.tensor(mi_inv, dtype=torch.int64, device="cuda")

    def transpose_pack_u8(self, X_u8, XT_pk, col_sum, K, M):
        if M <= 64:
            launch(self.fn_tpack_cs, (M, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(X_u8.data_ptr()), ctypes.c_void_p(XT_pk.data_ptr()),
                    ctypes.c_void_p(col_sum.data_ptr() if col_sum is not None else 0),
                    ctypes.c_int(K), ctypes.c_int(M)], self.stream)
        else:
            launch(self.fn_tpack_tile, ((M + 31) // 32, (K + 31) // 32, 1), (32, 8, 1),
                   [ctypes.c_void_p(X_u8.data_ptr()), ctypes.c_void_p(XT_pk.data_ptr()),
                    ctypes.c_int(K), ctypes.c_int(M)], self.stream)
            if col_sum is not None:
                launch(self.fn_cs_pk, (M, 1, 1), (256, 1, 1),
                       [ctypes.c_void_p(XT_pk.data_ptr()), ctypes.c_void_p(col_sum.data_ptr()),
                        ctypes.c_int(M), ctypes.c_int(K // 4)], self.stream)

    def invert_mod251_blocked_gpu(self, A_gpu, B_panel=128):
        """Blocked Gauss-Jordan A^{-1} mod 251: CPU panel (B cols) + GPU udot4 Schur update."""
        N = A_gpu.shape[0]
        B = min(B_panel, N)
        W = torch.empty((N, N), dtype=torch.uint8, device="cuda")
        launch(self.fn_mod251, ((N * N + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(W.data_ptr()), ctypes.c_int(N * N)], self.stream)
        Prod = torch.empty((N, N), dtype=torch.int32, device="cuda")
        Z_piv_pk = torch.empty((N, B // 4), dtype=torch.int32, device="cuda")
        all_swaps = []
        piv_np = np.empty((B,), dtype=np.int32)
        for k0 in range(0, N, B):
            # Extract N x B panel to CPU
            P_cpu = W[:, k0:k0+B].contiguous().cpu().numpy()
            rc = cpu_dll.cpu_panel_gj_mod251(P_cpu.ctypes.data, piv_np.ctypes.data, N, B, k0)
            if rc != 0:
                return None # singular mod 251
            for j in range(B):
                if piv_np[j] != k0 + j:
                    all_swaps.append((k0 + j, int(piv_np[j])))
            T_gpu = torch.from_numpy(P_cpu).cuda()
            piv_gpu = torch.from_numpy(piv_np).cuda()
            # Apply row swaps to all other columns of W
            launch(self.fn_swaps, ((N + 255) // 256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(W.data_ptr()), ctypes.c_void_p(piv_gpu.data_ptr()),
                    ctypes.c_int(N), ctypes.c_int(k0), ctypes.c_int(B)], self.stream)
            # Extract pivot rows Z_piv = W[k0:k0+B, :] (B x N), transpose+pack to (N x B/4)
            Z_piv = W[k0:k0+B, :].contiguous()
            self.transpose_pack_u8(Z_piv, Z_piv_pk, None, B, N)
            # udot4 GEMM: T_gpu (N x B/4 uint32 view!) @ Z_piv_pk^T (B/4 x N) -> Prod (N x N)
            T_pk = T_gpu.view(torch.int32)
            launch(self.fn_udot_128, ((N + 127) // 128, (N + 127) // 128, 1), (16, 16, 1),
                   [ctypes.c_void_p(T_pk.data_ptr()), ctypes.c_void_p(Z_piv_pk.data_ptr()),
                    ctypes.c_void_p(Prod.data_ptr()), ctypes.c_int(N), ctypes.c_int(N),
                    ctypes.c_int(B // 4), ctypes.c_int(0)], self.stream)
            # Update W
            launch(self.fn_gj_upd, ((N * N + 255) // 256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(W.data_ptr()), ctypes.c_void_p(Prod.data_ptr()),
                    ctypes.c_void_p(T_gpu.data_ptr()), ctypes.c_int(N), ctypes.c_int(k0), ctypes.c_int(B)], self.stream)
        # Apply inverse column permutation (swaps in reverse order)
        col_idx = np.arange(N, dtype=np.int64)
        for a, b in reversed(all_swaps):
            col_idx[a], col_idx[b] = col_idx[b], col_idx[a]
        col_idx_gpu = torch.from_numpy(col_idx).cuda()
        C_inv = W.index_select(1, col_idx_gpu).contiguous()
        return C_inv

    def verify_inv_mod251(self, A_gpu, C_inv):
        N = A_gpu.shape[0]
        A251 = torch.empty((N, N), dtype=torch.uint8, device="cuda")
        launch(self.fn_mod251, ((N * N + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(A251.data_ptr()), ctypes.c_int(N * N)], self.stream)
        CT_pk = torch.empty((N, N // 4), dtype=torch.int32, device="cuda")
        self.transpose_pack_u8(C_inv, CT_pk, None, N, N)
        Chk = torch.empty((N, N), dtype=torch.uint8, device="cuda")
        launch(self.fn_udot_128, ((N + 127) // 128, (N + 127) // 128, 1), (16, 16, 1),
               [ctypes.c_void_p(A251.data_ptr()), ctypes.c_void_p(CT_pk.data_ptr()),
                ctypes.c_void_p(Chk.data_ptr()), ctypes.c_int(N), ctypes.c_int(N),
                ctypes.c_int(N // 4), ctypes.c_int(1)], self.stream)
        eye = torch.eye(N, dtype=torch.uint8, device="cuda")
        errs = int((Chk != eye).sum().item())
        return errs

    def udot4_AY(self, A_pk, Y_u8, YT_pk, col_sum, C4, P_out, N, M):
        self.transpose_pack_u8(Y_u8, YT_pk, col_sum, N, M)
        if M == 1:
            launch(self.fn_udot_gemv4, ((N + 3) // 4, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(A_pk.data_ptr()), ctypes.c_void_p(YT_pk.data_ptr()),
                    ctypes.c_void_p(col_sum.data_ptr()), ctypes.c_void_p(P_out.data_ptr()),
                    ctypes.c_int(N), ctypes.c_int(N // 4)], self.stream)
        elif M <= 64:
            launch(self.fn_udot_64x16, ((M + 15) // 16, (N + 63) // 64, 4), (16, 16, 1),
                   [ctypes.c_void_p(A_pk.data_ptr()), ctypes.c_void_p(YT_pk.data_ptr()),
                    ctypes.c_void_p(C4.data_ptr()), ctypes.c_int(N), ctypes.c_int(M),
                    ctypes.c_int(N // 4), ctypes.c_int(0)], self.stream)
            launch(self.fn_comb4, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(C4.data_ptr()), ctypes.c_void_p(col_sum.data_ptr()),
                    ctypes.c_void_p(P_out.data_ptr()), ctypes.c_int(N), ctypes.c_int(M)], self.stream)
        else:
            launch(self.fn_udot_128, ((M + 127) // 128, (N + 127) // 128, 4), (16, 16, 1),
                   [ctypes.c_void_p(A_pk.data_ptr()), ctypes.c_void_p(YT_pk.data_ptr()),
                    ctypes.c_void_p(C4.data_ptr()), ctypes.c_int(N), ctypes.c_int(M),
                    ctypes.c_int(N // 4), ctypes.c_int(0)], self.stream)
            launch(self.fn_comb4, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(C4.data_ptr()), ctypes.c_void_p(col_sum.data_ptr()),
                    ctypes.c_void_p(P_out.data_ptr()), ctypes.c_int(N), ctypes.c_int(M)], self.stream)

    def udot4_Cr(self, C_pk, r_u8, rT_pk, Y_out, N, M):
        self.transpose_pack_u8(r_u8, rT_pk, None, N, M)
        if M == 1:
            launch(self.fn_udot_gemv1, ((N + 3) // 4, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(C_pk.data_ptr()), ctypes.c_void_p(rT_pk.data_ptr()),
                    ctypes.c_void_p(Y_out.data_ptr()), ctypes.c_int(N), ctypes.c_int(N // 4)], self.stream)
        elif M <= 64:
            launch(self.fn_udot_64x16, ((M + 15) // 16, (N + 63) // 64, 1), (16, 16, 1),
                   [ctypes.c_void_p(C_pk.data_ptr()), ctypes.c_void_p(rT_pk.data_ptr()),
                    ctypes.c_void_p(Y_out.data_ptr()), ctypes.c_int(N), ctypes.c_int(M),
                    ctypes.c_int(N // 4), ctypes.c_int(1)], self.stream)
        else:
            launch(self.fn_udot_128, ((M + 127) // 128, (N + 127) // 128, 1), (16, 16, 1),
                   [ctypes.c_void_p(C_pk.data_ptr()), ctypes.c_void_p(rT_pk.data_ptr()),
                    ctypes.c_void_p(Y_out.data_ptr()), ctypes.c_int(N), ctypes.c_int(M),
                    ctypes.c_int(N // 4), ctypes.c_int(1)], self.stream)

    def native_AY(self, A_gpu, Y_u8, P_out, N, M):
        if M == 1:
            launch(self.fn_nat_gemv, ((N + 3) // 4, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(Y_u8.data_ptr()),
                    ctypes.c_void_p(P_out.data_ptr()), ctypes.c_int(N), ctypes.c_int(N)], self.stream)
        elif M <= 64:
            launch(self.fn_nat_64x16, ((M + 15) // 16, (N + 63) // 64, 1), (16, 16, 1),
                   [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(Y_u8.data_ptr()),
                    ctypes.c_void_p(P_out.data_ptr()), ctypes.c_int(N), ctypes.c_int(M), ctypes.c_int(N)], self.stream)
        else:
            launch(self.fn_nat_64x64, ((M + 63) // 64, (N + 63) // 64, 1), (16, 16, 1),
                   [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(Y_u8.data_ptr()),
                    ctypes.c_void_p(P_out.data_ptr()), ctypes.c_int(N), ctypes.c_int(M), ctypes.c_int(N)], self.stream)

    def exact_B128_from_X32(self, A_pk, X_i32, N, M):
        """Compute exact B = A @ X_i32 in int128 (lo, hi) using 4 exact A @ byte_slice calls."""
        X_u32 = (X_i32.to(torch.int64) + (1 << 31)) # wait: easier via bitwise on uint32 view!
        # Use torch int32 XOR -2^31
        X_sh = X_i32 ^ (-2147483648)
        B_lo = torch.zeros((N, M), dtype=torch.int64, device="cuda")
        B_hi = torch.zeros((N, M), dtype=torch.int64, device="cuda")
        YT_pk = torch.empty((M, N // 4), dtype=torch.int32, device="cuda")
        col_sum = torch.empty((M,), dtype=torch.int64, device="cuda")
        C4 = torch.empty((4, N, M), dtype=torch.int32, device="cuda")
        P_sl = torch.empty((N, M), dtype=torch.int64, device="cuda")
        for s in range(4):
            xs = ((X_sh >> (8 * s)) & 0xFF).to(torch.uint8).contiguous()
            self.udot4_AY(A_pk, xs, YT_pk, col_sum, C4, P_sl, N, M)
            launch(self.fn_acc_b128, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(B_lo.data_ptr()), ctypes.c_void_p(B_hi.data_ptr()),
                    ctypes.c_void_p(P_sl.data_ptr()), ctypes.c_int(8 * s), ctypes.c_int(1),
                    ctypes.c_int(N * M)], self.stream)
        # Subtract 2^31 * sum_k A[i, k] from every column j!
        # Wait: A @ (X + 2^31 * 1) = A @ X + 2^31 * (A @ 1)
        ones_u8 = torch.ones((N, 1), dtype=torch.uint8, device="cuda")
        yt1 = torch.empty((1, N // 4), dtype=torch.int32, device="cuda")
        cs1 = torch.empty((1,), dtype=torch.int64, device="cuda")
        c41 = torch.empty((4, N, 1), dtype=torch.int32, device="cuda")
        rowsum_A = torch.empty((N, 1), dtype=torch.int64, device="cuda")
        self.udot4_AY(A_pk, ones_u8, yt1, cs1, c41, rowsum_A, N, 1)
        rowsum_rep = rowsum_A.expand(N, M).contiguous()
        launch(self.fn_acc_b128, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(B_lo.data_ptr()), ctypes.c_void_p(B_hi.data_ptr()),
                ctypes.c_void_p(rowsum_rep.data_ptr()), ctypes.c_int(31), ctypes.c_int(-1),
                ctypes.c_int(N * M)], self.stream)
        return B_lo, B_hi

def run_rational_solve_test(dg, N_list=(64, 128)):
    """Full end-to-end exact rational linear system solve AX = B (arbitrary int32 A, int16 B)
    with Wang's rational reconstruction, verifying exact A @ U == d * B in Python big-ints!"""
    out = []
    for N in N_list:
        rng = np.random.default_rng(777 + N)
        # Use small-int A in [-100, 100] so Hadamard bound is moderate (~N*8 bits -> ~2N lifting steps),
        # making FULL rational reconstruction fast and 100% verifiable in seconds!
        A_np = rng.integers(-100, 101, size=(N, N), dtype=np.int32)
        B_np = rng.integers(-100, 101, size=(N, 4), dtype=np.int32)
        M = 4
        # Hadamard bound: |det(A)| <= (sqrt(N)*100)^N
        had_bits = N * math.log2(math.sqrt(N) * 100.0)
        # Need p^L > 2 * Had^2 -> L > (2*had_bits + 2) / log2(251)
        L = int(math.ceil((2.0 * had_bits + 16.0) / math.log2(251)))
        A_gpu = torch.from_numpy(A_np).cuda()
        t0 = time.perf_counter()
        C_inv = dg.invert_mod251_blocked_gpu(A_gpu, B_panel=min(64, N))
        assert C_inv is not None and dg.verify_inv_mod251(A_gpu, C_inv) == 0
        A_pk = torch.empty((4, N, N // 4), dtype=torch.int32, device="cuda")
        launch(dg.fn_pack_a, ((N * (N // 4) + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(A_pk.data_ptr()),
                ctypes.c_int(N), ctypes.c_int(N)], dg.stream)
        C_pk = C_inv.view(torch.int32)
        R = torch.from_numpy(B_np.astype(np.int64)).cuda()
        r_u8 = torch.empty((N, M), dtype=torch.uint8, device="cuda")
        rT_pk = torch.empty((M, N // 4), dtype=torch.int32, device="cuda")
        Y_u8 = torch.empty((N, M), dtype=torch.uint8, device="cuda")
        YT_pk = torch.empty((M, N // 4), dtype=torch.int32, device="cuda")
        col_sum = torch.empty((M,), dtype=torch.int64, device="cuda")
        C4 = torch.empty((4, N, M), dtype=torch.int32, device="cuda")
        P = torch.empty((N, M), dtype=torch.int64, device="cuda")
        div_err = torch.zeros((1,), dtype=torch.int32, device="cuda")
        digits = []
        for t in range(L):
            launch(dg.fn_r64_mod, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(R.data_ptr()), ctypes.c_void_p(r_u8.data_ptr()), ctypes.c_int(N * M)], dg.stream)
            dg.udot4_Cr(C_pk, r_u8, rT_pk, Y_u8, N, M)
            digits.append(Y_u8.cpu().numpy().copy())
            dg.udot4_AY(A_pk, Y_u8, YT_pk, col_sum, C4, P, N, M)
            launch(dg.fn_r64_upd, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(R.data_ptr()), ctypes.c_void_p(P.data_ptr()),
                    ctypes.c_void_p(div_err.data_ptr()), ctypes.c_int(N * M)], dg.stream)
        torch.cuda.synchronize()
        t_lift_ms = (time.perf_counter() - t0) * 1000.0
        assert int(div_err.item()) == 0, "Divisibility error in rational solve!"

        # Reconstruct exact rationals in Python big-ints and verify A @ X == B EXACTLY!
        t_rec0 = time.perf_counter()
        pL = 251 ** L
        # Horner's rule for X mod p^L
        X_mod = [[0] * M for _ in range(N)]
        for t in range(L - 1, -1, -1):
            dt = digits[t]
            for i in range(N):
                for j in range(M):
                    X_mod[i][j] = X_mod[i][j] * 251 + int(dt[i, j])
        # Wang rational reconstruction + exact verification of A @ (u/d) == B
        rat_errs = 0
        max_den_bits = 0
        for j in range(M):
            nums, dens = [], []
            for i in range(N):
                res = wang_rational_recon(X_mod[i][j], pL)
                if res is None:
                    rat_errs += 1
                    nums.append(0); dens.append(1)
                else:
                    nums.append(res[0]); dens.append(res[1])
                    max_den_bits = max(max_den_bits, res[1].bit_length())
            # Common denominator for column j (lcm of dens)
            lcm_d = 1
            for d in dens:
                lcm_d = math.lcm(lcm_d, d)
            U_col = [nums[i] * (lcm_d // dens[i]) for i in range(N)]
            for i in range(N):
                lhs = sum(int(A_np[i, k]) * U_col[k] for k in range(N))
                rhs = int(B_np[i, j]) * lcm_d
                if lhs != rhs:
                    rat_errs += 1
        t_rec_ms = (time.perf_counter() - t_rec0) * 1000.0
        rec = {
            "N": N, "M": M, "L_steps": L, "hadamard_bits": round(had_bits, 1),
            "max_den_bits": max_den_bits, "gpu_lift_ms": round(t_lift_ms, 2),
            "cpu_wang_recon_ms": round(t_rec_ms, 2),
            "exact_rational_errors": rat_errs, "total_entries_verified": N * M
        }
        out.append(rec)
        print(f"Rational Solve N={N:3d} M={M} L={L:3d}: lift={t_lift_ms:6.1f}ms, wang={t_rec_ms:6.1f}ms, max_den_bits={max_den_bits}, errs={rat_errs}/{N*M}")
    return out

def main():
    mod = compile_hip(HIP_SRC)
    stream = torch.cuda.current_stream().cuda_stream
    dg = DixonGPU(mod, stream)
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Warmup boost clocks
    _w = torch.randn((2048, 2048), device="cuda", dtype=torch.float32)
    for _ in range(10): _ = _w @ _w
    torch.cuda.synchronize()
    del _w

    results = {
        "gpu": torch.cuda.get_device_name(0),
        "cpu": "Intel Core i7-12700K (20T AVX2/OpenMP)",
        "rational_solves": [],
        "end_to_end_int32_solves": [],
        "per_step_matrix": [],
        "cpu_fp64_large_prime_ref": [],
    }

    # -------------------------------------------------------------------------
    # Part 1: Full End-to-End Exact Rational Solve (N=64, 128)
    # -------------------------------------------------------------------------
    print("\n=== Part 1: Full Exact Rational Solves (AX = B, Wang Reconstruction) ===")
    results["rational_solves"] = run_rational_solve_test(dg, N_list=(64, 128))

    # -------------------------------------------------------------------------
    # Part 2: End-to-End Exact int32 Solve (AX = B, L=5 steps, 100% full-matrix verification)
    #         + Stage-by-Stage Profiling + Strongest Baselines across N and M!
    # -------------------------------------------------------------------------
    print("\n=== Part 2: End-to-End Exact int32 Solves & Stage Profiling + All Baselines ===")
    test_grid = [
        (512,  [1, 16, 64, 512]),
        (1024, [1, 16, 64, 512, 1024]),
        (2048, [1, 16, 64, 512, 2048]),
        (4096, [1, 16, 64, 512, 4096]),
    ]

    for N, M_list in test_grid:
        rng = np.random.default_rng(2026 + N)
        A_np = rng.integers(-(1 << 31), 1 << 31, size=(N, N), dtype=np.int32)
        A_gpu = torch.from_numpy(A_np).cuda()

        # Stage 0: Blocked GPU modular inverse A^{-1} mod 251 + 1-time pack A_pk
        torch.cuda.synchronize()
        t_inv0 = time.perf_counter()
        C_inv = dg.invert_mod251_blocked_gpu(A_gpu, B_panel=128 if N >= 512 else 64)
        torch.cuda.synchronize()
        t_inv_gpu_ms = (time.perf_counter() - t_inv0) * 1000.0
        assert C_inv is not None, f"Singular A mod 251 at N={N}"
        inv_errs = dg.verify_inv_mod251(A_gpu, C_inv)
        assert inv_errs == 0, f"Inverse verification failed: {inv_errs}"
        C_pk = C_inv.view(torch.int32)
        C_np = C_inv.cpu().numpy()

        # Also time pure-CPU A^{-1} mod 251 for N <= 1024 (at 2048/4096 pure unblocked CPU GJ takes many seconds)
        t_inv_cpu_ms = None
        if N <= 1024:
            A251_np = np.mod(A_np.astype(np.int64), 251).astype(np.uint8)
            C_cpu_tmp = np.empty_like(A251_np)
            t0 = time.perf_counter()
            rc = cpu_dll.cpu_inv_mod251(A251_np.ctypes.data, C_cpu_tmp.ctypes.data, N)
            t_inv_cpu_ms = (time.perf_counter() - t0) * 1000.0
            assert rc == 0 and np.array_equal(C_cpu_tmp, C_np)

        # Pack A_pk once
        A_pk = torch.empty((4, N, N // 4), dtype=torch.int32, device="cuda")
        t_pack_a_ms = bench_gpu_ms(lambda: launch(dg.fn_pack_a, ((N * (N // 4) + 255) // 256, 1, 1), (256, 1, 1),
                                                  [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(A_pk.data_ptr()),
                                                   ctypes.c_int(N), ctypes.c_int(N)], stream), warmup=1, reps=3)

        # Setup FP32-split baseline A slices (4 x N x N float32 + row sums) ONCE
        A_f32_4 = torch.empty((4, N, N), dtype=torch.float32, device="cuda")
        launch(dg.fn_fp32_unp_a, ((N * N + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(A_f32_4.data_ptr()),
                ctypes.c_int(N), ctypes.c_int(N)], stream)
        row_sum_a4 = A_f32_4.sum(dim=2, dtype=torch.int64).contiguous() # (4, N)
        C_f32 = (C_inv.to(torch.float32) - 125.0).contiguous()
        row_sum_c = C_f32.sum(dim=1, dtype=torch.int64).contiguous()

        # Setup Ozaki-II-7 baseline A_crt (7 x N x N/4) ONCE
        A_crt7 = torch.empty((7, N, N // 4), dtype=torch.int32, device="cuda")
        launch(dg.fn_oz7_pack_a, ((N * (N // 4) + 255) // 256, 1, 1), (256, 1, 1),
               [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(A_crt7.data_ptr()),
                ctypes.c_int(N), ctypes.c_int(N)], stream)

        print(f"\n--- N={N} | Stage 0: GPU Blocked Inv={t_inv_gpu_ms:.2f}ms (inv_errs=0), Pack_A={t_pack_a_ms:.2f}ms"
              + (f", CPU_Inv={t_inv_cpu_ms:.1f}ms" if t_inv_cpu_ms else "") + " ---")

        for M in M_list:
            # Generate exact int32 solution X_true (N x M) and exact int128 RHS B = A @ X_true
            X_true_np = rng.integers(-(1 << 31), 1 << 31, size=(N, M), dtype=np.int32)
            X_true_gpu = torch.from_numpy(X_true_np).cuda()
            B_lo, B_hi = dg.exact_B128_from_X32(A_pk, X_true_gpu, N, M)
            torch.cuda.synchronize()

            # Cross-check B against exact Python big-int on 16 random coordinates (independent oracle!)
            B_lo_cpu = B_lo.cpu().numpy()
            B_hi_cpu = B_hi.cpu().numpy()
            b_oracle_errs = 0
            for s in range(min(16, N * M)):
                ii = (s * 73) % N
                jj = (s * 137) % M
                exact_b = int(np.sum(A_np[ii, :].astype(object) * X_true_np[:, jj].astype(object)))
                got_b = (int(B_hi_cpu[ii, jj]) << 64) | (int(B_lo_cpu[ii, jj]) & 0xFFFFFFFFFFFFFFFF)
                if exact_b != got_b:
                    b_oracle_errs += 1
            assert b_oracle_errs == 0, f"B oracle mismatch at N={N}, M={M}!"

            # Workspaces
            r_u8 = torch.empty((N, M), dtype=torch.uint8, device="cuda")
            rT_pk = torch.empty((M, N // 4), dtype=torch.int32, device="cuda")
            Y_u8 = torch.empty((N, M), dtype=torch.uint8, device="cuda")
            YT_pk = torch.empty((M, N // 4), dtype=torch.int32, device="cuda")
            col_sum = torch.empty((M,), dtype=torch.int64, device="cuda")
            C4 = torch.empty((4, N, M), dtype=torch.int32, device="cuda")
            P_udot = torch.empty((N, M), dtype=torch.int64, device="cuda")
            P_nat = torch.empty((N, M), dtype=torch.int64, device="cuda")
            P_fp32 = torch.empty((N, M), dtype=torch.int64, device="cuda")
            P_oz7 = torch.empty((N, M), dtype=torch.int64, device="cuda")
            div_err = torch.zeros((1,), dtype=torch.int32, device="cuda")

            # --- Full End-to-End 5-Step Dixon Solve (int32 X_true, 251^5 > 2^39.8 > 2^32) ---
            L = 5
            R_lo = B_lo.clone()
            R_hi = B_hi.clone()
            div_err.zero_()
            Y_digits = []

            e_start = torch.cuda.Event(enable_timing=True)
            e_end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            e_start.record()
            for t in range(L):
                launch(dg.fn_r128_mod, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
                       [ctypes.c_void_p(R_lo.data_ptr()), ctypes.c_void_p(R_hi.data_ptr()),
                        ctypes.c_void_p(r_u8.data_ptr()), ctypes.c_int(N * M)], stream)
                dg.udot4_Cr(C_pk, r_u8, rT_pk, Y_u8, N, M)
                Y_digits.append(Y_u8.clone())
                dg.udot4_AY(A_pk, Y_u8, YT_pk, col_sum, C4, P_udot, N, M)
                launch(dg.fn_r128_upd, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
                       [ctypes.c_void_p(R_lo.data_ptr()), ctypes.c_void_p(R_hi.data_ptr()),
                        ctypes.c_void_p(P_udot.data_ptr()), ctypes.c_void_p(div_err.data_ptr()),
                        ctypes.c_int(N * M)], stream)
            e_end.record()
            torch.cuda.synchronize()
            t_e2e_lift_ms = e_start.elapsed_time(e_end)
            assert int(div_err.item()) == 0, f"Divisibility error at N={N}, M={M}!"

            # Reconstruct X on GPU in int64: sum_{t=0}^4 Y_t * 251^t, centered mod 251^5 -> int32!
            e_r0 = torch.cuda.Event(enable_timing=True)
            e_r1 = torch.cuda.Event(enable_timing=True)
            e_r0.record()
            X_rec = torch.zeros((N, M), dtype=torch.int64, device="cuda")
            p_pow = 1
            for t in range(L):
                X_rec.add_(Y_digits[t].to(torch.int64), alpha=p_pow)
                p_pow *= 251
            half_pL = p_pow // 2
            X_rec = torch.where(X_rec > half_pL, X_rec - p_pow, X_rec).to(torch.int32)
            e_r1.record()
            torch.cuda.synchronize()
            t_recon_ms = e_r0.elapsed_time(e_r1)
            full_solve_errs = int((X_rec != X_true_gpu).sum().item())
            assert full_solve_errs == 0, f"FULL MATRIX SOLVE ERROR: {full_solve_errs}/{N*M} at N={N}, M={M}!"
            del Y_digits, X_rec, R_lo, R_hi

            # --- Now benchmark EACH stage & EVERY baseline on the exact same (A, C, r_u8, Y_u8) ---
            # Verify P_nat, P_fp32, P_oz7 match P_udot bit-for-bit on ALL N*M entries!
            # 1. Stage timings for udot4-Dixon (steady-state int64 R_t + r_t + Cr + AY + upd)
            R64_tmp = torch.randint(-(1 << 40), 1 << 40, (N, M), dtype=torch.int64, device="cuda")
            t_s1_mod = bench_gpu_ms(lambda: launch(dg.fn_r64_mod, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
                                                   [ctypes.c_void_p(R64_tmp.data_ptr()), ctypes.c_void_p(r_u8.data_ptr()),
                                                    ctypes.c_int(N * M)], stream))
            t_s2_Cr_udot = bench_gpu_ms(lambda: dg.udot4_Cr(C_pk, r_u8, rT_pk, Y_u8, N, M))
            t_s3_AY_udot = bench_gpu_ms(lambda: dg.udot4_AY(A_pk, Y_u8, YT_pk, col_sum, C4, P_udot, N, M))
            # Time pure R64 update (without error check overhead skewing, div_err zeroed)
            t_s4_upd = bench_gpu_ms(lambda: launch(dg.fn_r64_upd, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
                                                   [ctypes.c_void_p(R64_tmp.data_ptr()), ctypes.c_void_p(P_udot.data_ptr()),
                                                    ctypes.c_void_p(div_err.data_ptr()), ctypes.c_int(N * M)], stream))
            t_step_udot = t_s1_mod + t_s2_Cr_udot + t_s3_AY_udot + t_s4_upd
            del R64_tmp

            # 2. Baseline C: Native HIP int32 x uint8 -> int64
            dg.native_AY(A_gpu, Y_u8, P_nat, N, M)
            torch.cuda.synchronize()
            nat_errs = int((P_nat != P_udot).sum().item())
            assert nat_errs == 0, f"Native HIP AY mismatch: {nat_errs}/{N*M}"
            t_AY_native = bench_gpu_ms(lambda: dg.native_AY(A_gpu, Y_u8, P_nat, N, M))

            # 3. Baseline B: K-Blocked 4-Byte Exact FP32 rocBLAS sgemm (for BOTH AY_t and Cr_t!)
            K_blk = 1024
            Acc4 = torch.empty((4, N, M), dtype=torch.int64, device="cuda")
            Cf_tmp = torch.empty((N, M), dtype=torch.float32, device="cuda")
            Y_f32 = torch.empty((N, M), dtype=torch.float32, device="cuda")
            col_sum_yc = torch.empty((M,), dtype=torch.int64, device="cuda")

            def run_fp32_AY():
                Y_f32.copy_(Y_u8).sub_(125.0)
                cs_y = Y_u8.sum(dim=0, dtype=torch.int64)
                cs_yc = cs_y - 125 * N
                for s in range(4):
                    Asl = A_f32_4[s]
                    acc_ptr = Acc4[s].data_ptr()
                    for k0 in range(0, N, K_blk):
                        k1 = min(N, k0 + K_blk)
                        torch.matmul(Asl[:, k0:k1], Y_f32[k0:k1, :], out=Cf_tmp)
                        launch(dg.fn_fp32_acc, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
                               [ctypes.c_void_p(Cf_tmp.data_ptr()), ctypes.c_void_p(acc_ptr),
                                ctypes.c_int(N * M), ctypes.c_int(1 if k0 == 0 else 0)], stream)
                launch(dg.fn_fp32_comb, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
                       [ctypes.c_void_p(Acc4.data_ptr()), ctypes.c_void_p(row_sum_a4.data_ptr()),
                        ctypes.c_void_p(cs_yc.data_ptr()), ctypes.c_void_p(cs_y.data_ptr()),
                        ctypes.c_void_p(P_fp32.data_ptr()), ctypes.c_int(N), ctypes.c_int(M), ctypes.c_int(N)], stream)

            def run_fp32_Cr():
                Y_f32.copy_(r_u8).sub_(125.0)
                cs_rc = r_u8.sum(dim=0, dtype=torch.int64) - 125 * N
                acc_ptr = Acc4[0].data_ptr()
                for k0 in range(0, N, K_blk):
                    k1 = min(N, k0 + K_blk)
                    torch.matmul(C_f32[:, k0:k1], Y_f32[k0:k1, :], out=Cf_tmp)
                    launch(dg.fn_fp32_acc, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
                           [ctypes.c_void_p(Cf_tmp.data_ptr()), ctypes.c_void_p(acc_ptr),
                            ctypes.c_int(N * M), ctypes.c_int(1 if k0 == 0 else 0)], stream)
                # Unbias: acc + 125*row_sum_c[:,None] + 125*cs_rc[None,:] + 125*125*N, mod 251
                _tmp = (Acc4[0] + 125 * row_sum_c[:, None] + 125 * cs_rc[None, :] + 125 * 125 * N) % 251
                return _tmp

            run_fp32_AY()
            torch.cuda.synchronize()
            fp32_errs = int((P_fp32 != P_udot).sum().item())
            assert fp32_errs == 0, f"FP32-split AY mismatch: {fp32_errs}/{N*M}"
            # Also verify FP32 Cr matches udot4 Cr!
            Y_chk = run_fp32_Cr().to(torch.uint8)
            dg.udot4_Cr(C_pk, r_u8, rT_pk, Y_u8, N, M)
            torch.cuda.synchronize()
            fp32_cr_errs = int((Y_chk != Y_u8).sum().item())
            assert fp32_cr_errs == 0, f"FP32-split Cr mismatch: {fp32_cr_errs}/{N*M}"

            t_AY_fp32 = bench_gpu_ms(run_fp32_AY)
            t_Cr_fp32 = bench_gpu_ms(run_fp32_Cr)
            del Acc4, Cf_tmp, Y_f32, col_sum_yc, Y_chk

            # 4. Baseline D: Specialized Ozaki-II-7 INT8-CRT (for M >= 64, or all M)
            YT_crt7 = torch.empty((7, M, N // 4), dtype=torch.int32, device="cuda")
            C7_tmp = torch.empty((7, N, M), dtype=torch.int32, device="cuda")
            def run_oz7_AY():
                tot_yt = M * (N // 4)
                launch(dg.fn_oz7_pack_yt, ((tot_yt + 255) // 256, 1, 1), (256, 1, 1),
                       [ctypes.c_void_p(Y_u8.data_ptr()), ctypes.c_void_p(YT_crt7.data_ptr()),
                        ctypes.c_int(N), ctypes.c_int(M)], stream)
                launch(dg.fn_oz7_sdot, ((M + 127) // 128, (N + 127) // 128, 7), (16, 16, 1),
                       [ctypes.c_void_p(A_crt7.data_ptr()), ctypes.c_void_p(YT_crt7.data_ptr()),
                        ctypes.c_void_p(C7_tmp.data_ptr()), ctypes.c_int(N), ctypes.c_int(M),
                        ctypes.c_int(N // 4)], stream)
                launch(dg.fn_oz7_recon, ((N * M + 255) // 256, 1, 1), (256, 1, 1),
                       [ctypes.c_void_p(C7_tmp.data_ptr()), ctypes.c_void_p(dg.oz7_mi_inv.data_ptr()),
                        ctypes.c_ulonglong(dg.P7), ctypes.c_void_p(P_oz7.data_ptr()),
                        ctypes.c_int(N * M)], stream)

            run_oz7_AY()
            torch.cuda.synchronize()
            oz7_errs = int((P_oz7 != P_udot).sum().item())
            assert oz7_errs == 0, f"Ozaki-II-7 AY mismatch: {oz7_errs}/{N*M}"
            t_AY_oz7 = bench_gpu_ms(run_oz7_AY)
            del YT_crt7, C7_tmp

            # 5. Baseline E1: CPU 20T AVX2/OpenMP (p=251)
            Y_cpu = Y_u8.cpu().numpy()
            r_cpu = r_u8.cpu().numpy()
            P_cpu = np.empty((N, M), dtype=np.int64)
            Y_cpu_out = np.empty((N, M), dtype=np.uint8)
            t_AY_cpu = None
            t_Cr_cpu = None
            # Run CPU on all small/medium shapes, and skip only massive (N=4096, M=4096) if it takes > 10s (time 1 rep!)
            reps_cpu = 3 if (N * N * M <= 4096 * 4096 * 64) else 1
            warm_cpu = 1 if reps_cpu == 3 else 0
            t_AY_cpu = bench_cpu_ms(lambda: cpu_dll.cpu_gemm_i32_u8_i64(A_np.ctypes.data, Y_cpu.ctypes.data, P_cpu.ctypes.data, N, M, N), warmup=warm_cpu, reps=reps_cpu)
            t_Cr_cpu = bench_cpu_ms(lambda: cpu_dll.cpu_gemm_u8_mod251(C_np.ctypes.data, r_cpu.ctypes.data, Y_cpu_out.ctypes.data, N, M, N), warmup=warm_cpu, reps=reps_cpu)
            cpu_errs = int(np.sum(P_cpu != P_udot.cpu().numpy()))
            assert cpu_errs == 0, f"CPU AVX2 AY mismatch: {cpu_errs}"

            # 6. Baseline E2: CPU 20T OpenBLAS FP64 Large-Prime Dixon (p=1048573 ~ 2^20, 20 bits/step)
            # Per 20-bit step: 1 FP64 dgemm (C @ r) + 2 FP64 dgemms (A_lo @ Y + A_hi @ Y) = 3 FP64 dgemms!
            # Normalize to per-8-bits (x 7.9715 / 20.0) for direct apples-to-apples comparison!
            t_cpu_fp64_per8bits = None
            if M in (1, 16, 64, 512, N):
                A_f64 = A_np.astype(np.float64)
                Y_f64 = Y_cpu.astype(np.float64)
                t_1dgemm = bench_cpu_ms(lambda: A_f64 @ Y_f64, warmup=1 if N*M <= 4096*512 else 0, reps=3 if N*M <= 4096*512 else 1)
                t_cpu_fp64_20bit_step = 3.0 * t_1dgemm
                t_cpu_fp64_per8bits = t_cpu_fp64_20bit_step * (math.log2(251) / 20.0)
                del A_f64, Y_f64

            row = {
                "N": N, "M": M,
                "stage0_inv_gpu_ms": round(t_inv_gpu_ms, 3),
                "stage0_pack_a_ms": round(t_pack_a_ms, 3),
                "e2e_5step_lift_ms": round(t_e2e_lift_ms, 3),
                "e2e_5step_recon_ms": round(t_recon_ms, 3),
                "e2e_5step_total_with_inv_ms": round(t_inv_gpu_ms + t_pack_a_ms + t_e2e_lift_ms + t_recon_ms, 3),
                "full_matrix_solve_errors": full_solve_errs,
                "stage_ms": {
                    "s1_mod251": round(t_s1_mod, 4),
                    "s2_Cr_udot4": round(t_s2_Cr_udot, 4),
                    "s3_AY_udot4": round(t_s3_AY_udot, 4),
                    "s4_R_update": round(t_s4_upd, 4),
                    "total_step_udot4": round(t_step_udot, 4),
                },
                "AY_ms": {
                    "udot4": round(t_s3_AY_udot, 4),
                    "fp32_rocblas_kblk": round(t_AY_fp32, 4),
                    "native_hip": round(t_AY_native, 4),
                    "ozaki2_7": round(t_AY_oz7, 4),
                    "cpu_20t_avx2": round(t_AY_cpu, 4),
                },
                "full_step_ms": {
                    "udot4": round(t_step_udot, 4),
                    "fp32_rocblas_kblk": round(t_s1_mod + t_Cr_fp32 + t_AY_fp32 + t_s4_upd, 4),
                    "native_hip_plus_udotCr": round(t_s1_mod + t_s2_Cr_udot + t_AY_native + t_s4_upd, 4),
                    "ozaki2_7_plus_udotCr": round(t_s1_mod + t_s2_Cr_udot + t_AY_oz7 + t_s4_upd, 4),
                    "cpu_20t_avx2_p251": round(t_Cr_cpu + t_AY_cpu, 4),
                    "cpu_20t_openblas_fp64_per8b": round(t_cpu_fp64_per8bits, 4) if t_cpu_fp64_per8bits else None,
                },
                "speedup_step_udot4_vs": {
                    "fp32_rocblas": round((t_s1_mod + t_Cr_fp32 + t_AY_fp32 + t_s4_upd) / t_step_udot, 2),
                    "native_hip": round((t_s1_mod + t_s2_Cr_udot + t_AY_native + t_s4_upd) / t_step_udot, 2),
                    "ozaki2_7": round((t_s1_mod + t_s2_Cr_udot + t_AY_oz7 + t_s4_upd) / t_step_udot, 2),
                    "cpu_avx2_p251": round((t_Cr_cpu + t_AY_cpu) / t_step_udot, 2),
                    "cpu_fp64_p20_per8b": round(t_cpu_fp64_per8bits / t_step_udot, 2) if t_cpu_fp64_per8bits else None,
                }
            }
            results["per_step_matrix"].append(row)
            print(f"  N={N:4d} M={M:4d} | 5-step err=0/{N*M} | step(ms): udot4={t_step_udot:7.3f} "
                  f"[s1={t_s1_mod:.2f} Cr={t_s2_Cr_udot:.2f} AY={t_s3_AY_udot:.2f} upd={t_s4_upd:.2f}] | "
                  f"FP32={row['full_step_ms']['fp32_rocblas_kblk']:7.2f} ({row['speedup_step_udot4_vs']['fp32_rocblas']:4.2f}x) | "
                  f"Nat={row['full_step_ms']['native_hip_plus_udotCr']:7.2f} ({row['speedup_step_udot4_vs']['native_hip']:4.2f}x) | "
                  f"Oz7={row['full_step_ms']['ozaki2_7_plus_udotCr']:7.2f} ({row['speedup_step_udot4_vs']['ozaki2_7']:4.2f}x) | "
                  f"CPU_AVX2={row['full_step_ms']['cpu_20t_avx2_p251']:7.2f} | CPU_FP64/8b={row['full_step_ms']['cpu_20t_openblas_fp64_per8b']:7.2f}")

            del r_u8, rT_pk, Y_u8, YT_pk, col_sum, C4, P_udot, P_nat, P_fp32, P_oz7, B_lo, B_hi, X_true_gpu
            torch.cuda.empty_cache()

        del A_gpu, A_pk, C_inv, A_f32_4, row_sum_a4, C_f32, row_sum_c, A_crt7
        torch.cuda.empty_cache()

    out_path = os.path.join(OUT_DIR, "step12_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved Step 1+2 results to:", out_path)

if __name__ == "__main__":
    main()
