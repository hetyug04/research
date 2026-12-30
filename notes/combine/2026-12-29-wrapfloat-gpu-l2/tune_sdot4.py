# tune_sdot4.py
# Tune HIPRTC v_dot4_i32_i8 (sdot4) GEMM and fused 4-byte udot4 exact GEMM on RX 6750 XT (gfx1031)
# Also probe if rocblas_gemm_ex supports i8->i32 on gfx1031.

import ctypes
import glob
import json
import os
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

HIP_TUNE_SRC = r"""
struct __align__(16) i4 { int x, y, z, w; };

extern "C" {

// Kernel 1: 128x128 tile, 16x16 threads (8x8 reg tile), BK4=16 (64 int8 along K),
// vectorized int4 global loads + double-buffered register prefetch from LDS!
// A_pk: [batch, M, K4] int32 (each int32 = 4 int8 along K)
// BT_pk: [batch, N, K4] int32 (transposed B, each int32 = 4 int8 along K)
// C: [batch, M, N] int32
__global__ void __launch_bounds__(256)
gemm_sdot4_128x128_vec4(const int* __restrict__ A_pk,
                        const int* __restrict__ BT_pk,
                        int* __restrict__ C,
                        int M, int N, int K4) {
    constexpr int BM = 128, BN = 128, BK4 = 16; // 64 int8 per tile!
    __shared__ int As[BK4][BM + 4];
    __shared__ int Bs[BK4][BN + 4];

    int batch = blockIdx.z;
    const int* Ab = A_pk + (size_t)batch * M * K4;
    const int* Bb = BT_pk + (size_t)batch * N * K4;
    int* Cb = C + (size_t)batch * M * N;

    int tx = threadIdx.x; // 0..15
    int ty = threadIdx.y; // 0..15
    int tid = ty * 16 + tx; // 0..255
    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    // 128 x 16 ints = 2048 ints = 512 int4s -> 2 int4 loads per thread!
    int load_r0 = tid >> 2;         // 0..63
    int load_c4 = (tid & 3) << 2;   // 0, 4, 8, 12

    int acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0;

    for (int k0 = 0; k0 < K4; k0 += BK4) {
        // Vectorized int4 load of A (2 rows per thread)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = load_r0 + s * 64;
            int gr = block_row + r;
            int gc = k0 + load_c4;
            i4 v = {0, 0, 0, 0};
            if (gr < M && gc + 3 < K4) {
                v = *reinterpret_cast<const i4*>(Ab + (size_t)gr * K4 + gc);
            } else if (gr < M) {
                if (gc + 0 < K4) v.x = Ab[(size_t)gr * K4 + gc + 0];
                if (gc + 1 < K4) v.y = Ab[(size_t)gr * K4 + gc + 1];
                if (gc + 2 < K4) v.z = Ab[(size_t)gr * K4 + gc + 2];
                if (gc + 3 < K4) v.w = Ab[(size_t)gr * K4 + gc + 3];
            }
            As[load_c4 + 0][r] = v.x;
            As[load_c4 + 1][r] = v.y;
            As[load_c4 + 2][r] = v.z;
            As[load_c4 + 3][r] = v.w;
        }
        // Vectorized int4 load of BT (2 rows per thread)
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = load_r0 + s * 64;
            int gr = block_col + r;
            int gc = k0 + load_c4;
            i4 v = {0, 0, 0, 0};
            if (gr < N && gc + 3 < K4) {
                v = *reinterpret_cast<const i4*>(Bb + (size_t)gr * K4 + gc);
            } else if (gr < N) {
                if (gc + 0 < K4) v.x = Bb[(size_t)gr * K4 + gc + 0];
                if (gc + 1 < K4) v.y = Bb[(size_t)gr * K4 + gc + 1];
                if (gc + 2 < K4) v.z = Bb[(size_t)gr * K4 + gc + 2];
                if (gc + 3 < K4) v.w = Bb[(size_t)gr * K4 + gc + 3];
            }
            Bs[load_c4 + 0][r] = v.x;
            Bs[load_c4 + 1][r] = v.y;
            Bs[load_c4 + 2][r] = v.z;
            Bs[load_c4 + 3][r] = v.w;
        }
        __syncthreads();

        // Use 2x4 strided thread layout (ty*4 + 0..3 and ty*4 + 64..67) for bank-conflict-free ds_read_b128!
        #pragma unroll
        for (int kk = 0; kk < BK4; ++kk) {
            i4 a0 = *reinterpret_cast<const i4*>(&As[kk][ty * 4]);
            i4 a1 = *reinterpret_cast<const i4*>(&As[kk][ty * 4 + 64]);
            i4 b0 = *reinterpret_cast<const i4*>(&Bs[kk][tx * 4]);
            i4 b1 = *reinterpret_cast<const i4*>(&Bs[kk][tx * 4 + 64]);
            int ar[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            int br[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = __builtin_amdgcn_sdot4(ar[i], br[j], acc[i][j], false);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int gr = block_row + bi * 64 + ty * 4 + i;
            if (gr < M) {
                #pragma unroll
                for (int bj = 0; bj < 2; ++bj) {
                    int gc = block_col + bj * 64 + tx * 4;
                    if (gc + 3 < N) {
                        i4 out = {acc[bi*4+i][bj*4+0], acc[bi*4+i][bj*4+1],
                                  acc[bi*4+i][bj*4+2], acc[bi*4+i][bj*4+3]};
                        *reinterpret_cast<i4*>(Cb + (size_t)gr * N + gc) = out;
                    } else {
                        for (int j = 0; j < 4; ++j)
                            if (gc + j < N) Cb[(size_t)gr * N + gc + j] = acc[bi*4+i][bj*4+j];
                    }
                }
            }
        }
    }
}

// Kernel 2: 64x128 tile, 16x16 threads (4x8 = 32 acc VGPRs -> higher occupancy!), BK4=16, vec4 loads + ds_read_b128
__global__ void __launch_bounds__(256)
gemm_sdot4_64x128_vec4(const int* __restrict__ A_pk,
                       const int* __restrict__ BT_pk,
                       int* __restrict__ C,
                       int M, int N, int K4) {
    constexpr int BM = 64, BN = 128, BK4 = 16;
    __shared__ int As[BK4][BM + 4];
    __shared__ int Bs[BK4][BN + 4];

    int batch = blockIdx.z;
    const int* Ab = A_pk + (size_t)batch * M * K4;
    const int* Bb = BT_pk + (size_t)batch * N * K4;
    int* Cb = C + (size_t)batch * M * N;

    int tx = threadIdx.x; // 0..15
    int ty = threadIdx.y; // 0..15
    int tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    int load_r0 = tid >> 2;         // 0..63
    int load_c4 = (tid & 3) << 2;   // 0, 4, 8, 12

    int acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0;

    for (int k0 = 0; k0 < K4; k0 += BK4) {
        // 1 int4 load of A per thread
        {
            int r = load_r0;
            int gr = block_row + r;
            int gc = k0 + load_c4;
            i4 v = (gr < M && gc + 3 < K4)
                ? *reinterpret_cast<const i4*>(Ab + (size_t)gr * K4 + gc)
                : i4{0, 0, 0, 0};
            As[load_c4 + 0][r] = v.x;
            As[load_c4 + 1][r] = v.y;
            As[load_c4 + 2][r] = v.z;
            As[load_c4 + 3][r] = v.w;
        }
        // 2 int4 loads of BT per thread
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = load_r0 + s * 64;
            int gr = block_col + r;
            int gc = k0 + load_c4;
            i4 v = (gr < N && gc + 3 < K4)
                ? *reinterpret_cast<const i4*>(Bb + (size_t)gr * K4 + gc)
                : i4{0, 0, 0, 0};
            Bs[load_c4 + 0][r] = v.x;
            Bs[load_c4 + 1][r] = v.y;
            Bs[load_c4 + 2][r] = v.z;
            Bs[load_c4 + 3][r] = v.w;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK4; ++kk) {
            i4 a0 = *reinterpret_cast<const i4*>(&As[kk][ty * 4]);
            i4 b0 = *reinterpret_cast<const i4*>(&Bs[kk][tx * 4]);
            i4 b1 = *reinterpret_cast<const i4*>(&Bs[kk][tx * 4 + 64]);
            int ar[4] = {a0.x, a0.y, a0.z, a0.w};
            int br[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = __builtin_amdgcn_sdot4(ar[i], br[j], acc[i][j], false);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr = block_row + ty * 4 + i;
        if (gr < M) {
            #pragma unroll
            for (int bj = 0; bj < 2; ++bj) {
                int gc = block_col + bj * 64 + tx * 4;
                if (gc + 3 < N) {
                    i4 out = {acc[i][bj*4+0], acc[i][bj*4+1], acc[i][bj*4+2], acc[i][bj*4+3]};
                    *reinterpret_cast<i4*>(Cb + (size_t)gr * N + gc) = out;
                }
            }
        }
    }
}

// Kernel 3: Double-buffered LDS 64x128 (overlaps global loads with sdot4 math!)
__global__ void __launch_bounds__(256)
gemm_sdot4_64x128_dbuf(const int* __restrict__ A_pk,
                       const int* __restrict__ BT_pk,
                       int* __restrict__ C,
                       int M, int N, int K4) {
    constexpr int BM = 64, BN = 128, BK4 = 16;
    __shared__ int As[2][BK4][BM + 4];
    __shared__ int Bs[2][BK4][BN + 4];

    int batch = blockIdx.z;
    const int* Ab = A_pk + (size_t)batch * M * K4;
    const int* Bb = BT_pk + (size_t)batch * N * K4;
    int* Cb = C + (size_t)batch * M * N;

    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;
    int load_r0 = tid >> 2;
    int load_c4 = (tid & 3) << 2;

    int acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0;

    // Preload tile 0
    {
        int grA = block_row + load_r0;
        i4 vA = (grA < M && load_c4 + 3 < K4) ? *reinterpret_cast<const i4*>(Ab + (size_t)grA * K4 + load_c4) : i4{0,0,0,0};
        As[0][load_c4+0][load_r0] = vA.x; As[0][load_c4+1][load_r0] = vA.y;
        As[0][load_c4+2][load_r0] = vA.z; As[0][load_c4+3][load_r0] = vA.w;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = load_r0 + s * 64;
            int grB = block_col + r;
            i4 vB = (grB < N && load_c4 + 3 < K4) ? *reinterpret_cast<const i4*>(Bb + (size_t)grB * K4 + load_c4) : i4{0,0,0,0};
            Bs[0][load_c4+0][r] = vB.x; Bs[0][load_c4+1][r] = vB.y;
            Bs[0][load_c4+2][r] = vB.z; Bs[0][load_c4+3][r] = vB.w;
        }
    }
    __syncthreads();

    int cur = 0;
    for (int k0 = 0; k0 < K4; k0 += BK4) {
        int nxt = cur ^ 1;
        i4 vA_nxt = {0,0,0,0}, vB0_nxt = {0,0,0,0}, vB1_nxt = {0,0,0,0};
        int k_nxt = k0 + BK4;
        if (k_nxt < K4) {
            int grA = block_row + load_r0;
            if (grA < M && k_nxt + load_c4 + 3 < K4)
                vA_nxt = *reinterpret_cast<const i4*>(Ab + (size_t)grA * K4 + k_nxt + load_c4);
            int grB0 = block_col + load_r0;
            if (grB0 < N && k_nxt + load_c4 + 3 < K4)
                vB0_nxt = *reinterpret_cast<const i4*>(Bb + (size_t)grB0 * K4 + k_nxt + load_c4);
            int grB1 = block_col + load_r0 + 64;
            if (grB1 < N && k_nxt + load_c4 + 3 < K4)
                vB1_nxt = *reinterpret_cast<const i4*>(Bb + (size_t)grB1 * K4 + k_nxt + load_c4);
        }

        #pragma unroll
        for (int kk = 0; kk < BK4; ++kk) {
            i4 a0 = *reinterpret_cast<const i4*>(&As[cur][kk][ty * 4]);
            i4 b0 = *reinterpret_cast<const i4*>(&Bs[cur][kk][tx * 4]);
            i4 b1 = *reinterpret_cast<const i4*>(&Bs[cur][kk][tx * 4 + 64]);
            int ar[4] = {a0.x, a0.y, a0.z, a0.w};
            int br[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = __builtin_amdgcn_sdot4(ar[i], br[j], acc[i][j], false);
        }

        if (k_nxt < K4) {
            As[nxt][load_c4+0][load_r0] = vA_nxt.x; As[nxt][load_c4+1][load_r0] = vA_nxt.y;
            As[nxt][load_c4+2][load_r0] = vA_nxt.z; As[nxt][load_c4+3][load_r0] = vA_nxt.w;
            Bs[nxt][load_c4+0][load_r0] = vB0_nxt.x; Bs[nxt][load_c4+1][load_r0] = vB0_nxt.y;
            Bs[nxt][load_c4+2][load_r0] = vB0_nxt.z; Bs[nxt][load_c4+3][load_r0] = vB0_nxt.w;
            Bs[nxt][load_c4+0][load_r0+64] = vB1_nxt.x; Bs[nxt][load_c4+1][load_r0+64] = vB1_nxt.y;
            Bs[nxt][load_c4+2][load_r0+64] = vB1_nxt.z; Bs[nxt][load_c4+3][load_r0+64] = vB1_nxt.w;
        }
        __syncthreads();
        cur = nxt;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr = block_row + ty * 4 + i;
        if (gr < M) {
            #pragma unroll
            for (int bj = 0; bj < 2; ++bj) {
                int gc = block_col + bj * 64 + tx * 4;
                if (gc + 3 < N) {
                    i4 out = {acc[i][bj*4+0], acc[i][bj*4+1], acc[i][bj*4+2], acc[i][bj*4+3]};
                    *reinterpret_cast<i4*>(Cb + (size_t)gr * N + gc) = out;
                }
            }
        }
    }
}

// Kernel 4: Fused 4-byte udot4 Exact uint32 x uint32 -> uint96 (7 diagonal uint32 accumulators!)
// No CRT needed! Loads unsigned-shifted A_bytes[4, M, K4] and BT_bytes[4, N, K4]
//Wait: even simpler, reads raw A (MxK) and BT (NxK) directly, transposes bytes in LDS!
// Tile 32x32, 16x16 threads (2x2 output per thread -> 2*2*7 = 28 uint32 acc VGPRs!), BK=16 (4 groups of 4!)
__global__ void __launch_bounds__(256)
gemm_exact_udot4_fused(const unsigned int* __restrict__ A,
                       const unsigned int* __restrict__ BT,
                       unsigned long long* __restrict__ OutLo,
                       unsigned long long* __restrict__ OutHi,
                       int M, int N, int K) {
    constexpr int BM = 32, BN = 32, BK = 16; // 4 udot4 steps per tile
    // Store packed 4-byte-across-k words in LDS: [4 k-groups][4 byte-planes][32 rows]
    __shared__ unsigned int As[4][4][BM + 1];
    __shared__ unsigned int Bs[4][4][BN + 1];

    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;

    unsigned int d[2][2][7];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int p = 0; p < 7; ++p)
                d[i][j][p] = 0u;

    // 32 rows * 4 k-groups = 128 groups of 4 uint32s; 256 threads -> first 128 load A, next 128 load BT!
    int is_b = tid >> 7;        // 0 for A, 1 for BT
    int lid = tid & 127;        // 0..127
    int row = lid >> 2;         // 0..31
    int kg  = lid & 3;          // 0..3 (which group of 4 along K)

    for (int k0 = 0; k0 < K; k0 += BK) {
        int gr = (is_b ? block_col : block_row) + row;
        int gk = k0 + kg * 4;
        const unsigned int* src = is_b ? BT : A;
        int lim = is_b ? N : M;
        unsigned int w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        if (gr < lim && gk + 3 < K) {
            i4 raw = *reinterpret_cast<const i4*>(src + (size_t)gr * K + gk);
            w0 = ((unsigned int)raw.x) ^ 0x80000000u;
            w1 = ((unsigned int)raw.y) ^ 0x80000000u;
            w2 = ((unsigned int)raw.z) ^ 0x80000000u;
            w3 = ((unsigned int)raw.w) ^ 0x80000000u;
        }
        // Transpose 4x4 bytes so byte plane p packs byte p of (w0, w1, w2, w3)!
        unsigned int b0 = (w0 & 0xFFu) | ((w1 & 0xFFu) << 8) | ((w2 & 0xFFu) << 16) | ((w3 & 0xFFu) << 24);
        unsigned int b1 = ((w0 >> 8) & 0xFFu) | (((w1 >> 8) & 0xFFu) << 8) | (((w2 >> 8) & 0xFFu) << 16) | (((w3 >> 8) & 0xFFu) << 24);
        unsigned int b2 = ((w0 >> 16) & 0xFFu) | (((w1 >> 16) & 0xFFu) << 8) | (((w2 >> 16) & 0xFFu) << 16) | (((w3 >> 16) & 0xFFu) << 24);
        unsigned int b3 = (w0 >> 24) | ((w1 >> 24) << 8) | ((w2 >> 24) << 16) | ((w3 >> 24) << 24);
        if (!is_b) {
            As[kg][0][row] = b0; As[kg][1][row] = b1; As[kg][2][row] = b2; As[kg][3][row] = b3;
        } else {
            Bs[kg][0][row] = b0; Bs[kg][1][row] = b1; Bs[kg][2][row] = b2; Bs[kg][3][row] = b3;
        }
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            unsigned int a[2][4], b[2][4];
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int p = 0; p < 4; ++p)
                    a[i][p] = As[g][p][ty * 2 + i];
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    b[j][q] = Bs[g][q][tx * 2 + j];

            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            d[i][j][p + q] = __builtin_amdgcn_udot4(a[i][p], b[j][q], d[i][j][p + q], false);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Recombine 7 uint32 diagonals d[0..6] (at shifts 0,8,16,24,32,40,48) into unsigned 128-bit (lo, hi)
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int gr = block_row + ty * 2 + i;
        if (gr < M) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int gc = block_col + tx * 2 + j;
                if (gc < N) {
                    unsigned __int128 sum = 0;
                    #pragma unroll
                    for (int p = 0; p < 7; ++p) {
                        sum += ((unsigned __int128)d[i][j][p]) << (8 * p);
                    }
                    size_t idx = (size_t)gr * N + gc;
                    OutLo[idx] = (unsigned long long)sum;
                    OutHi[idx] = (unsigned long long)(sum >> 64);
                }
            }
        }
    }
}

} // extern "C"
"""

def compile_hip(src: str):
    prog = ctypes.c_void_p()
    assert hiprtc.hiprtcCreateProgram(ctypes.byref(prog), src.encode(), b"tune.hip", 0, None, None) == 0
    opts = (ctypes.c_char_p * 1)(b"-O3")
    err = hiprtc.hiprtcCompileProgram(prog, 1, opts)
    if err != 0:
        sz = ctypes.c_size_t()
        hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(sz))
        log = ctypes.create_string_buffer(sz.value)
        hiprtc.hiprtcGetProgramLog(prog, log)
        raise RuntimeError(f"compile err {err}:\n{log.value.decode()}")
    sz = ctypes.c_size_t()
    hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(sz))
    code = ctypes.create_string_buffer(sz.value)
    hiprtc.hiprtcGetCode(prog, code)
    hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
    mod = ctypes.c_void_p()
    assert hip.hipModuleLoadData(ctypes.byref(mod), code) == 0
    return mod

def get_fn(mod, name: bytes):
    fn = ctypes.c_void_p()
    assert hip.hipModuleGetFunction(ctypes.byref(fn), mod, name) == 0
    return fn

def bench(fn, warmup=3, reps=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    ts.sort()
    return ts[len(ts) // 2]

def main():
    mod = compile_hip(HIP_TUNE_SRC)
    fn_128 = get_fn(mod, b"gemm_sdot4_128x128_vec4")
    fn_64_128 = get_fn(mod, b"gemm_sdot4_64x128_vec4")
    fn_dbuf = get_fn(mod, b"gemm_sdot4_64x128_dbuf")
    fn_fused = get_fn(mod, b"gemm_exact_udot4_fused")
    stream = torch.cuda.current_stream().cuda_stream

    # Warmup clocks
    _w = torch.randn((2048, 2048), device="cuda", dtype=torch.float32)
    for _ in range(10):
        _ = _w @ _w
    torch.cuda.synchronize()
    del _w

    N = 4096
    ops = 2.0 * (N ** 3) / 1e9

    # Single GEMM test (batch=1) + correctness at N=1024
    for sz in [1024, 4096]:
        o = 2.0 * (sz ** 3) / 1e9
        Ai8 = torch.randint(-128, 128, (1, sz, sz), device="cuda", dtype=torch.int8)
        Bi8 = torch.randint(-128, 128, (1, sz, sz), device="cuda", dtype=torch.int8)
        A_pk = Ai8.view(torch.int32).contiguous()
        BT_pk = Bi8.transpose(1, 2).contiguous().view(torch.int32).contiguous()
        C = torch.empty((1, sz, sz), device="cuda", dtype=torch.int32)

        def run_s(fn, bm, bn, batch=1):
            a_p = ctypes.c_void_p(A_pk.data_ptr())
            b_p = ctypes.c_void_p(BT_pk.data_ptr())
            c_p = ctypes.c_void_p(C.data_ptr())
            mc, nc, kc = ctypes.c_int(sz), ctypes.c_int(sz), ctypes.c_int(sz // 4)
            args = (ctypes.c_void_p * 6)(
                ctypes.addressof(a_p), ctypes.addressof(b_p), ctypes.addressof(c_p),
                ctypes.addressof(mc), ctypes.addressof(nc), ctypes.addressof(kc)
            )
            assert hip.hipModuleLaunchKernel(fn, (sz + bn - 1) // bn, (sz + bm - 1) // bm, batch,
                                             16, 16, 1, 0, ctypes.c_void_p(stream), args, None) == 0

        if sz == 1024:
            ref = (Ai8[0].to(torch.float64) @ Bi8[0].to(torch.float64)).to(torch.int64)
            for name, fn, bm, bn in [("128x128_vec4", fn_128, 128, 128),
                                     ("64x128_vec4", fn_64_128, 64, 128),
                                     ("64x128_dbuf", fn_dbuf, 64, 128)]:
                C.zero_()
                run_s(fn, bm, bn)
                torch.cuda.synchronize()
                err = (C[0].to(torch.int64) - ref).abs().max().item()
                print(f"Verify {name} N=1024: max_err={err}")

        t128 = bench(lambda: run_s(fn_128, 128, 128))
        t64_128 = bench(lambda: run_s(fn_64_128, 64, 128))
        tdbuf = bench(lambda: run_s(fn_dbuf, 64, 128))
        print(f"N={sz} single sdot4: 128x128={t128:.3f}ms ({o/t128:.2f} TOPS)"
              f" | 64x128={t64_128:.3f}ms ({o/t64_128:.2f} TOPS)"
              f" | dbuf={tdbuf:.3f}ms ({o/tdbuf:.2f} TOPS)")
        del Ai8, Bi8, A_pk, BT_pk, C

    # Test batched 10x sdot4 at N=4096
    B_cnt = 10
    A10 = torch.randint(-128, 128, (B_cnt, N, N), device="cuda", dtype=torch.int8).view(torch.int32).contiguous()
    BT10 = torch.randint(-128, 128, (B_cnt, N, N), device="cuda", dtype=torch.int8).view(torch.int32).contiguous()
    C10 = torch.empty((B_cnt, N, N), device="cuda", dtype=torch.int32)
    def run_b(fn, bm, bn):
        a_p = ctypes.c_void_p(A10.data_ptr())
        b_p = ctypes.c_void_p(BT10.data_ptr())
        c_p = ctypes.c_void_p(C10.data_ptr())
        mc, nc, kc = ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N // 4)
        args = (ctypes.c_void_p * 6)(
            ctypes.addressof(a_p), ctypes.addressof(b_p), ctypes.addressof(c_p),
            ctypes.addressof(mc), ctypes.addressof(nc), ctypes.addressof(kc)
        )
        assert hip.hipModuleLaunchKernel(fn, (N + bn - 1) // bn, (N + bm - 1) // bm, B_cnt,
                                         16, 16, 1, 0, ctypes.c_void_p(stream), args, None) == 0
    tb128 = bench(lambda: run_b(fn_128, 128, 128))
    tb64_128 = bench(lambda: run_b(fn_64_128, 64, 128))
    tbdbuf = bench(lambda: run_b(fn_dbuf, 64, 128))
    print(f"N=4096 BATCH=10 sdot4: 128x128={tb128:.2f}ms ({10*ops/tb128:.2f} TOPS, {tb128/10:.2f}ms/gemm)"
          f" | 64x128={tb64_128:.2f}ms ({10*ops/tb64_128:.2f} TOPS, {tb64_128/10:.2f}ms/gemm)"
          f" | dbuf={tbdbuf:.2f}ms ({10*ops/tbdbuf:.2f} TOPS, {tbdbuf/10:.2f}ms/gemm)")
    del A10, BT10, C10

    # Test Fused 4-byte udot4 exact int32->int128 at N=1024 (verify!) and N=4096
    for sz in [1024, 4096]:
        o = 2.0 * (sz ** 3) / 1e9
        A = torch.randint(-2**31, 2**31, (sz, sz), device="cuda", dtype=torch.int32)
        B = torch.randint(-2**31, 2**31, (sz, sz), device="cuda", dtype=torch.int32)
        BT = B.t().contiguous()
        OutLo = torch.empty((sz, sz), device="cuda", dtype=torch.int64)
        OutHi = torch.empty((sz, sz), device="cuda", dtype=torch.int64)
        def run_f():
            a_p = ctypes.c_void_p(A.data_ptr())
            b_p = ctypes.c_void_p(BT.data_ptr())
            lo_p = ctypes.c_void_p(OutLo.data_ptr())
            hi_p = ctypes.c_void_p(OutHi.data_ptr())
            mc, nc, kc = ctypes.c_int(sz), ctypes.c_int(sz), ctypes.c_int(sz)
            args = (ctypes.c_void_p * 7)(
                ctypes.addressof(a_p), ctypes.addressof(b_p), ctypes.addressof(lo_p), ctypes.addressof(hi_p),
                ctypes.addressof(mc), ctypes.addressof(nc), ctypes.addressof(kc)
            )
            assert hip.hipModuleLaunchKernel(fn_fused, (sz + 31) // 32, (sz + 31) // 32, 1,
                                             16, 16, 1, 0, ctypes.c_void_p(stream), args, None) == 0
        if sz == 1024:
            run_f()
            torch.cuda.synchronize()
            A_np = A.cpu().numpy()
            B_np = B.cpu().numpy()
            lo_np = OutLo.cpu().numpy().view(int)
            import numpy as np
            lo_u = OutLo.cpu().numpy().view(np.uint64)
            hi_u = OutHi.cpu().numpy().view(np.uint64)
            row_s = (A_np.astype(np.int64) + (1 << 31)).sum(axis=1)
            col_s = (B_np.astype(np.int64) + (1 << 31)).sum(axis=0)
            errs = 0
            for s in range(32):
                i, j = (s * 31) % sz, (s * 73) % sz
                exact = sum(int(A_np[i, k]) * int(B_np[k, j]) for k in range(sz))
                u128 = (int(hi_u[i, j]) << 64) + int(lo_u[i, j])
                val = u128 - ((int(row_s[i]) + int(col_s[j])) << 31) + (sz << 62)
                if val != exact:
                    errs += 1
            print(f"Verify fused_udot4_exact N=1024: errs={errs}/32")
        tf = bench(run_f)
        print(f"N={sz} Fused 4-byte udot4 exact: {tf:.3f}ms ({o/tf:.3f} TOPS)")

if __name__ == "__main__":
    main()
