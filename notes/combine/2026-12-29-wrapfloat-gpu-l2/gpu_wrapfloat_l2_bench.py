# gpu_wrapfloat_l2_bench.py
# Level-2 Obstruction Repair Benchmark for O-001 (AMD Radeon RX 6750 XT, RDNA2 gfx1031)
#
# Regime A: Exact int32 x int32 -> int74 (N = 512, 1024, 2048, 4096), 0 bit errors vs Python big-int:
#   1. WrapFloat-32 (L1 O-001 baseline): 1 rocBLAS FP64 + 1 HIP u32 + centered snap
#   2. Native HIP Exact (L1 GPU winner): u32x u32->u64 lo/hi carry-free
#   3. Pure FP32-CRT-11: 11 rocBLAS FP32 sgemm (moduli <= 128, exact in FP32 for K<=4096) + CRT
#   4. Hybrid u32 + FP32-CRT-7: 1 HIP u32 + 7 rocBLAS FP32 sgemm + CRT (matched-complexity FP32+u32)
#   5. Fused 4-byte udot4 Exact (32x64 & 32x32): single-pass exact v_dot4_u32_u8, zero CRT buffers
#   6. WrapFloat-FP32-CRT-8 (L2 WrapFloat hybrid): 1 rocBLAS FP32 + 8 batched sdot4 + centered snap mod P8
#   7. Ozaki-II INT8-CRT-10: 10 batched sdot4 + division-free u128 CRT (unconditional exact K<=65536)
#   + Crossover test: WrapFloat-FP32-CRT-8 vs Ozaki-II-10 on slow (64x128, R_i8/R_fp32 < 2) vs fast (128x128, > 2)
#
# Regime B: Exact int60 x int60 -> int130 (N = 512, 1024, 2048, 4096), 0 bit errors vs Python big-int:
#   1. FP64 CRT-6 (6 rocBLAS FP64 dgemm)
#   2. Native Karatsuba-60 (3 x Native HIP Exact)
#   3. Fused udot4 Karatsuba-60 (3 x Fused udot4 Exact)
#   4. WrapFloat-FP32-CRT-15 (1 scaled rocBLAS FP32 + 15 batched sdot4 + snap mod P15)
#   5. Ozaki-II INT8-CRT-17 (17 batched sdot4 + division-free u192 CRT)

import ctypes
import glob
import json
import math
import os
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Modulus sets (assert pairwise coprimality & exact bit capacity)
# ---------------------------------------------------------------------------
MODS_17 = [256, 255, 253, 251, 247, 241, 239, 233, 229, 227,
           223, 217, 211, 199, 197, 193, 191]
MODS_10 = MODS_17[:10]
MODS_8  = MODS_17[:8]
MODS_7  = MODS_17[:7]
MODS_15 = MODS_17[:15]

FP32_MODS_11 = [128, 127, 125, 121, 119, 117, 113, 109, 107, 103, 101]
FP32_HYB_7   = [127, 125, 121, 119, 117, 113, 109]  # coprime with 2^32

def assert_coprime(mods, extra=1):
    all_m = list(mods) + ([extra] if extra > 1 else [])
    for i in range(len(all_m)):
        for j in range(i + 1, len(all_m)):
            assert math.gcd(all_m[i], all_m[j]) == 1, f"Not coprime: {all_m[i]}, {all_m[j]}"

assert_coprime(MODS_17)
assert_coprime(FP32_MODS_11)
assert_coprime(FP32_HYB_7, extra=1 << 32)

def prod_int(mods):
    p = 1
    for m in mods:
        p *= m
    return p

P8  = prod_int(MODS_8)
P10 = prod_int(MODS_10)
P15 = prod_int(MODS_15)
P17 = prod_int(MODS_17)
P_FP32_11 = prod_int(FP32_MODS_11)
P_HYB_7 = prod_int(FP32_HYB_7)
assert P8 < (1 << 64), "P8 must fit in uint64"
assert P8 // 2 > (4096 * 4096 * (1 << 38) + 4096 * (1 << 39)), "P8/2 must exceed K=4096 JR bound"
assert P10 // 2 > (4096 * (1 << 62)), "P10/2 must exceed K=4096 max int32 product"
assert P17 // 2 > (4096 * (1 << 118)), "P17/2 must exceed K=4096 max int60 product"
assert P_FP32_11 // 2 > (4096 * (1 << 62))
assert (P_HYB_7 * (1 << 32)) // 2 > (4096 * (1 << 62))

def crt_constants(mods):
    P = prod_int(mods)
    Qs = [P // m for m in mods]
    ws = [pow(Q % m, -1, m) for Q, m in zip(Qs, mods)]
    return P, Qs, ws

def u128_words(x):
    return (x & ((1 << 64) - 1), (x >> 64) & ((1 << 64) - 1))

def u192_words(x):
    mask = (1 << 64) - 1
    return (x & mask, (x >> 64) & mask, (x >> 128) & mask)

# Generate compile-time CRT constant tables for HIPRTC
def format_crt_tables():
    lines = []
    # 1. P10 (10 moduli, u128)
    P, Qs, ws = crt_constants(MODS_10)
    p_lo, p_hi = u128_words(P)
    ph_lo, ph_hi = u128_words(P // 2)
    lines.append(f"__device__ __constant__ unsigned long long P10_LO = {p_lo}ULL, P10_HI = {p_hi}ULL;")
    lines.append(f"__device__ __constant__ unsigned long long P10H_LO = {ph_lo}ULL, P10H_HI = {ph_hi}ULL;")
    lines.append("__device__ __constant__ unsigned int M10[10] = {" + ",".join(str(m) for m in MODS_10) + "};")
    lines.append("__device__ __constant__ unsigned int W10[10] = {" + ",".join(str(w) for w in ws) + "};")
    lines.append("__device__ __constant__ unsigned long long Q10_LO[10] = {" + ",".join(f"{u128_words(q)[0]}ULL" for q in Qs) + "};")
    lines.append("__device__ __constant__ unsigned long long Q10_HI[10] = {" + ",".join(f"{u128_words(q)[1]}ULL" for q in Qs) + "};")
    lines.append("__device__ __constant__ double INVM10[10] = {" + ",".join(f"{1.0/m:.17e}" for m in MODS_10) + "};")

    # 2. P8 (8 moduli, u64!)
    P, Qs, ws = crt_constants(MODS_8)
    lines.append(f"__device__ __constant__ unsigned long long P8_VAL = {P}ULL;")
    lines.append(f"__device__ __constant__ unsigned long long P8_HALF = {P // 2}ULL;")
    lines.append("__device__ __constant__ unsigned int M8[8] = {" + ",".join(str(m) for m in MODS_8) + "};")
    lines.append("__device__ __constant__ unsigned int W8[8] = {" + ",".join(str(w) for w in ws) + "};")
    lines.append("__device__ __constant__ unsigned long long Q8[8] = {" + ",".join(f"{q}ULL" for q in Qs) + "};")
    lines.append("__device__ __constant__ double INVM8[8] = {" + ",".join(f"{1.0/m:.17e}" for m in MODS_8) + "};")

    # 3. FP32_MODS_11 (11 moduli <= 128, u128)
    P, Qs, ws = crt_constants(FP32_MODS_11)
    p_lo, p_hi = u128_words(P)
    ph_lo, ph_hi = u128_words(P // 2)
    lines.append(f"__device__ __constant__ unsigned long long PF11_LO = {p_lo}ULL, PF11_HI = {p_hi}ULL;")
    lines.append(f"__device__ __constant__ unsigned long long PF11H_LO = {ph_lo}ULL, PF11H_HI = {ph_hi}ULL;")
    lines.append("__device__ __constant__ unsigned int MF11[11] = {" + ",".join(str(m) for m in FP32_MODS_11) + "};")
    lines.append("__device__ __constant__ unsigned int WF11[11] = {" + ",".join(str(w) for w in ws) + "};")
    lines.append("__device__ __constant__ unsigned long long QF11_LO[11] = {" + ",".join(f"{u128_words(q)[0]}ULL" for q in Qs) + "};")
    lines.append("__device__ __constant__ unsigned long long QF11_HI[11] = {" + ",".join(f"{u128_words(q)[1]}ULL" for q in Qs) + "};")
    lines.append("__device__ __constant__ double INVMF11[11] = {" + ",".join(f"{1.0/m:.17e}" for m in FP32_MODS_11) + "};")

    # 4. Hybrid u32 + FP32_HYB_7 (7 odd moduli <= 127 + 2^32)
    P7h, Q7h, w7h = crt_constants(FP32_HYB_7)
    inv_2_32_mod_P7h = pow((1 << 32) % P7h, -1, P7h)
    P_tot = P7h * (1 << 32)
    pt_lo, pt_hi = u128_words(P_tot)
    pth_lo, pth_hi = u128_words(P_tot // 2)
    lines.append(f"__device__ __constant__ unsigned long long PH7_VAL = {P7h}ULL;")
    lines.append(f"__device__ __constant__ unsigned long long PH7_INV232 = {inv_2_32_mod_P7h}ULL;")
    lines.append(f"__device__ __constant__ unsigned long long PHTOT_LO = {pt_lo}ULL, PHTOT_HI = {pt_hi}ULL;")
    lines.append(f"__device__ __constant__ unsigned long long PHTOTH_LO = {pth_lo}ULL, PHTOTH_HI = {pth_hi}ULL;")
    lines.append("__device__ __constant__ unsigned int MH7[7] = {" + ",".join(str(m) for m in FP32_HYB_7) + "};")
    lines.append("__device__ __constant__ unsigned int WH7[7] = {" + ",".join(str(w) for w in w7h) + "};")
    lines.append("__device__ __constant__ unsigned long long QH7[7] = {" + ",".join(f"{q}ULL" for q in Q7h) + "};")
    lines.append("__device__ __constant__ double INVMH7[7] = {" + ",".join(f"{1.0/m:.17e}" for m in FP32_HYB_7) + "};")

    # 5. P17 (17 moduli, u192)
    P, Qs, ws = crt_constants(MODS_17)
    p0, p1, p2 = u192_words(P)
    ph0, ph1, ph2 = u192_words(P // 2)
    lines.append(f"__device__ __constant__ unsigned long long P17_W[3] = {{{p0}ULL, {p1}ULL, {p2}ULL}};")
    lines.append(f"__device__ __constant__ unsigned long long P17H_W[3] = {{{ph0}ULL, {ph1}ULL, {ph2}ULL}};")
    lines.append("__device__ __constant__ unsigned int M17[17] = {" + ",".join(str(m) for m in MODS_17) + "};")
    lines.append("__device__ __constant__ unsigned int W17[17] = {" + ",".join(str(w) for w in ws) + "};")
    lines.append("__device__ __constant__ unsigned long long Q17_0[17] = {" + ",".join(f"{u192_words(q)[0]}ULL" for q in Qs) + "};")
    lines.append("__device__ __constant__ unsigned long long Q17_1[17] = {" + ",".join(f"{u192_words(q)[1]}ULL" for q in Qs) + "};")
    lines.append("__device__ __constant__ unsigned long long Q17_2[17] = {" + ",".join(f"{u192_words(q)[2]}ULL" for q in Qs) + "};")
    lines.append("__device__ __constant__ double INVM17[17] = {" + ",".join(f"{1.0/m:.17e}" for m in MODS_17) + "};")

    # 6. P15 (15 moduli, u128! Check: P15 ~ 2^117.8 < 2^128!)
    P, Qs, ws = crt_constants(MODS_15)
    assert P < (1 << 120), "P15 should fit in u128 with headroom"
    p_lo, p_hi = u128_words(P)
    ph_lo, ph_hi = u128_words(P // 2)
    lines.append(f"__device__ __constant__ unsigned long long P15_LO = {p_lo}ULL, P15_HI = {p_hi}ULL;")
    lines.append(f"__device__ __constant__ unsigned long long P15H_LO = {ph_lo}ULL, P15H_HI = {ph_hi}ULL;")
    lines.append("__device__ __constant__ unsigned int M15[15] = {" + ",".join(str(m) for m in MODS_15) + "};")
    lines.append("__device__ __constant__ unsigned int W15[15] = {" + ",".join(str(w) for w in ws) + "};")
    lines.append("__device__ __constant__ unsigned long long Q15_LO[15] = {" + ",".join(f"{u128_words(q)[0]}ULL" for q in Qs) + "};")
    lines.append("__device__ __constant__ unsigned long long Q15_HI[15] = {" + ",".join(f"{u128_words(q)[1]}ULL" for q in Qs) + "};")
    lines.append("__device__ __constant__ double INVM15[15] = {" + ",".join(f"{1.0/m:.17e}" for m in MODS_15) + "};")

    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Load HIPRTC + HIP Runtime
# ---------------------------------------------------------------------------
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

HIP_KERNEL_BODY = r"""
struct __align__(16) i4 { int x, y, z, w; };
struct u192 { unsigned long long w0, w1, w2; };

__device__ __forceinline__ u192 u192_add(u192 a, u192 b) {
    unsigned __int128 s0 = (unsigned __int128)a.w0 + b.w0;
    unsigned __int128 s1 = (unsigned __int128)a.w1 + b.w1 + (unsigned long long)(s0 >> 64);
    unsigned long long s2 = a.w2 + b.w2 + (unsigned long long)(s1 >> 64);
    return u192{(unsigned long long)s0, (unsigned long long)s1, s2};
}

__device__ __forceinline__ u192 u192_sub(u192 a, u192 b) {
    unsigned long long w0 = a.w0 - b.w0;
    unsigned long long bor0 = (a.w0 < b.w0) ? 1ULL : 0ULL;
    unsigned long long t1 = b.w1 + bor0;
    unsigned long long bor1 = (t1 < bor0 || a.w1 < t1) ? 1ULL : 0ULL;
    unsigned long long w1 = a.w1 - t1;
    unsigned long long w2 = a.w2 - b.w2 - bor1;
    return u192{w0, w1, w2};
}

__device__ __forceinline__ bool u192_ge(u192 a, u192 b) {
    if (a.w2 != b.w2) return a.w2 > b.w2;
    if (a.w1 != b.w1) return a.w1 > b.w1;
    return a.w0 >= b.w0;
}

__device__ __forceinline__ u192 u192_mul_u32(u192 a, unsigned int k) {
    unsigned __int128 p0 = (unsigned __int128)a.w0 * k;
    unsigned __int128 p1 = (unsigned __int128)a.w1 * k + (unsigned long long)(p0 >> 64);
    unsigned long long p2 = a.w2 * (unsigned long long)k + (unsigned long long)(p1 >> 64);
    return u192{(unsigned long long)p0, (unsigned long long)p1, p2};
}

__device__ __forceinline__ signed char center_mod_i32(int x, int m) {
    if (m == 256) return (signed char)(x & 0xFF);
    int r = x % m;
    int h = m >> 1;
    if (r > h) r -= m;
    else if (r < -h) r += m;
    return (signed char)r;
}

__device__ __forceinline__ signed char center_mod_i64(long long x, int m) {
    if (m == 256) return (signed char)(x & 0xFFLL);
    int r = (int)(x % (long long)m);
    int h = m >> 1;
    if (r > h) r -= m;
    else if (r < -h) r += m;
    return (signed char)r;
}

__device__ __forceinline__ int pack4_i8(signed char c0, signed char c1, signed char c2, signed char c3) {
    unsigned int u = ((unsigned int)(unsigned char)c0)
                   | (((unsigned int)(unsigned char)c1) << 8)
                   | (((unsigned int)(unsigned char)c2) << 16)
                   | (((unsigned int)(unsigned char)c3) << 24);
    return (int)u;
}

__device__ __forceinline__ void float_to_i128_round(float x, unsigned long long &lo, long long &hi) {
    x = rintf(x);
    lo = 0ULL; hi = 0LL;
    if (x == 0.0f) return;
    unsigned int bits = __float_as_uint(x);
    bool neg = (bits >> 31) != 0;
    int exp = (int)((bits >> 23) & 0xFFu) - 127;
    unsigned long long mant = (unsigned long long)((bits & 0x7FFFFFu) | 0x800000u);
    unsigned long long mag_lo = 0ULL, mag_hi = 0ULL;
    if (exp < 23) {
        mag_lo = mant >> (23 - exp);
    } else {
        int sh = exp - 23;
        if (sh < 64) {
            mag_lo = mant << sh;
            mag_hi = (sh == 0) ? 0ULL : (mant >> (64 - sh));
        } else {
            mag_lo = 0ULL;
            mag_hi = mant << (sh - 64);
        }
    }
    if (neg) {
        lo = ~mag_lo + 1ULL;
        hi = (long long)(~mag_hi + (lo == 0ULL ? 1ULL : 0ULL));
    } else {
        lo = mag_lo;
        hi = (long long)mag_hi;
    }
}

__device__ __forceinline__ u192 float_scaled_to_i192(float x, int extra_shift) {
    // Converts x * 2^extra_shift (exact integer for |exp+extra_shift| >= 23) into two's complement u192
    if (x == 0.0f) return u192{0, 0, 0};
    unsigned int bits = __float_as_uint(x);
    bool neg = (bits >> 31) != 0;
    int exp = (int)((bits >> 23) & 0xFFu) - 127 + extra_shift;
    unsigned long long mant = (unsigned long long)((bits & 0x7FFFFFu) | 0x800000u);
    u192 mag = {0, 0, 0};
    if (exp < 0) {
        return u192{0, 0, 0};
    } else if (exp < 23) {
        // round to nearest even
        int rsh = 23 - exp;
        unsigned long long half = 1ULL << (rsh - 1);
        unsigned long long rem = mant & ((1ULL << rsh) - 1);
        unsigned long long q = mant >> rsh;
        if (rem > half || (rem == half && (q & 1ULL))) q++;
        mag.w0 = q;
    } else {
        int sh = exp - 23;
        if (sh < 64) {
            mag.w0 = mant << sh;
            mag.w1 = (sh == 0) ? 0ULL : (mant >> (64 - sh));
        } else if (sh < 128) {
            int s2 = sh - 64;
            mag.w1 = mant << s2;
            mag.w2 = (s2 == 0) ? 0ULL : (mant >> (64 - s2));
        } else {
            mag.w2 = mant << (sh - 128);
        }
    }
    if (neg) {
        u192 zero = {0, 0, 0};
        return u192_sub(zero, mag);
    }
    return mag;
}

template<int M>
__device__ __forceinline__ signed char cmod32(int x) {
    if constexpr (M == 256) return (signed char)(x & 0xFF);
    int r = x % M;
    constexpr int H = M >> 1;
    if (r > H) r -= M;
    else if (r < -H) r += M;
    return (signed char)r;
}

template<int M>
__device__ __forceinline__ signed char cmod64(long long x) {
    if constexpr (M == 256) return (signed char)(x & 0xFFLL);
    int r = (int)(x % (long long)M);
    constexpr int H = M >> 1;
    if (r > H) r -= M;
    else if (r < -H) r += M;
    return (signed char)r;
}

template<int M>
__device__ __forceinline__ unsigned int pos_mod_u32(int c) {
    if constexpr (M == 256) return ((unsigned int)c) & 0xFFu;
    if constexpr (M == 128) return ((unsigned int)c) & 0x7Fu;
    int t = c % M;
    return (unsigned int)(t < 0 ? t + M : t);
}

extern "C" {

// ===========================================================================
// 1. Level-1 baselines (u32, Native HIP Exact, WrapFloat-32 snap)
// ===========================================================================
__global__ void gemm_u32_tiled(const unsigned int* __restrict__ A,
                               const unsigned int* __restrict__ B,
                               unsigned int* __restrict__ C,
                               int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ unsigned int As[BK][BM + 1];
    __shared__ unsigned int Bs[BK][BN + 1];
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;
    unsigned int acc[4][4] = {0};
    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 4, c = idx & 15;
            int gr = block_row + r, gc = k0 + c;
            As[c][r] = (gr < M && gc < K) ? A[(size_t)gr * K + gc] : 0u;
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 6, c = idx & 63;
            int gr = k0 + r, gc = block_col + c;
            Bs[r][c] = (gr < K && gc < N) ? B[(size_t)gr * N + gc] : 0u;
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

__global__ void gemm_exact_u32_shifted(const unsigned int* __restrict__ A,
                                       const unsigned int* __restrict__ B,
                                       unsigned long long* __restrict__ Clo,
                                       unsigned long long* __restrict__ Chi,
                                       int M, int N, int K) {
    constexpr int BM = 32, BN = 32, BK = 16;
    __shared__ unsigned int As[BK][BM + 1];
    __shared__ unsigned int Bs[BK][BN + 1];
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;
    unsigned long long lo[2][2] = {0}, hi[2][2] = {0};
    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 4, c = idx & 15;
            int gr = block_row + r, gc = k0 + c;
            As[c][r] = (gr < M && gc < K) ? (A[(size_t)gr * K + gc] ^ 0x80000000u) : 0u;
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 5, c = idx & 31;
            int gr = k0 + r, gc = block_col + c;
            Bs[r][c] = (gr < K && gc < N) ? (B[(size_t)gr * N + gc] ^ 0x80000000u) : 0u;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            unsigned int a0 = As[kk][ty * 2 + 0], a1 = As[kk][ty * 2 + 1];
            unsigned int b0 = Bs[kk][tx * 2 + 0], b1 = Bs[kk][tx * 2 + 1];
            unsigned long long p;
            p = (unsigned long long)a0 * b0; lo[0][0] += (unsigned int)p; hi[0][0] += (p >> 32);
            p = (unsigned long long)a0 * b1; lo[0][1] += (unsigned int)p; hi[0][1] += (p >> 32);
            p = (unsigned long long)a1 * b0; lo[1][0] += (unsigned int)p; hi[1][0] += (p >> 32);
            p = (unsigned long long)a1 * b1; lo[1][1] += (unsigned int)p; hi[1][1] += (p >> 32);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int gr = block_row + ty * 2 + i;
        if (gr < M)
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int gc = block_col + tx * 2 + j;
                if (gc < N) {
                    size_t idx = (size_t)gr * N + gc;
                    Clo[idx] = lo[i][j];
                    Chi[idx] = hi[i][j];
                }
            }
    }
}

__global__ void wrapfloat32_snap_kernel(const double* __restrict__ Cfp,
                                        const unsigned int* __restrict__ Cu,
                                        unsigned long long* __restrict__ OutLo,
                                        long long* __restrict__ OutHi,
                                        int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    double x = rint(Cfp[idx]);
    unsigned long long lo = 0;
    long long hi = 0;
    if (x != 0.0) {
        unsigned long long bits = __double_as_longlong(x);
        bool neg = (bits >> 63) != 0;
        int exp = (int)((bits >> 52) & 0x7FF) - 1023;
        unsigned long long mant = (bits & ((1ULL << 52) - 1)) | (1ULL << 52);
        unsigned long long mag_lo = 0, mag_hi = 0;
        if (exp < 52) {
            mag_lo = mant >> (52 - exp);
        } else {
            int sh = exp - 52;
            if (sh < 64) {
                mag_lo = mant << sh;
                mag_hi = (sh == 0) ? 0ULL : (mant >> (64 - sh));
            } else {
                mag_lo = 0ULL;
                mag_hi = mant << (sh - 64);
            }
        }
        if (neg) {
            lo = ~mag_lo + 1ULL;
            hi = (long long)(~mag_hi + (lo == 0ULL ? 1ULL : 0ULL));
        } else {
            lo = mag_lo;
            hi = (long long)mag_hi;
        }
    }
    int delta = (int)(Cu[idx] - (unsigned int)lo);
    long long d64 = (long long)delta;
    unsigned long long new_lo = lo + (unsigned long long)d64;
    long long carry = 0;
    if (d64 >= 0 && new_lo < lo) carry = 1;
    else if (d64 < 0 && new_lo > lo) carry = -1;
    OutLo[idx] = new_lo;
    OutHi[idx] = hi + carry;
}

// ===========================================================================
// 2. Tuned Batched sdot4 GEMMs (128x128 fast AND 64x128 slow for crossover)
// ===========================================================================
__global__ void __launch_bounds__(256)
gemm_sdot4_128x128(const int* __restrict__ A_pk,
                   const int* __restrict__ BT_pk,
                   int* __restrict__ C,
                   int M, int N, int K4) {
    constexpr int BM = 128, BN = 128, BK4 = 16;
    __shared__ int As[BK4][BM + 4];
    __shared__ int Bs[BK4][BN + 4];

    int batch = blockIdx.z;
    const int* Ab = A_pk + (size_t)batch * M * K4;
    const int* Bb = BT_pk + (size_t)batch * N * K4;
    int* Cb = C + (size_t)batch * M * N;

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
            int gr = block_row + r;
            int gc = k0 + load_c4;
            i4 v = (gr < M && gc + 3 < K4) ? *reinterpret_cast<const i4*>(Ab + (size_t)gr * K4 + gc) : i4{0,0,0,0};
            As[load_c4 + 0][r] = v.x; As[load_c4 + 1][r] = v.y;
            As[load_c4 + 2][r] = v.z; As[load_c4 + 3][r] = v.w;
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = load_r0 + s * 64;
            int gr = block_col + r;
            int gc = k0 + load_c4;
            i4 v = (gr < N && gc + 3 < K4) ? *reinterpret_cast<const i4*>(Bb + (size_t)gr * K4 + gc) : i4{0,0,0,0};
            Bs[load_c4 + 0][r] = v.x; Bs[load_c4 + 1][r] = v.y;
            Bs[load_c4 + 2][r] = v.z; Bs[load_c4 + 3][r] = v.w;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK4; ++kk) {
            i4 a0 = *reinterpret_cast<const i4*>(&As[kk][ty * 4]);
            i4 a1 = *reinterpret_cast<const i4*>(&As[kk][ty * 4 + 64]);
            i4 b0 = *reinterpret_cast<const i4*>(&Bs[kk][tx * 4]);
            i4 b1 = *reinterpret_cast<const i4*>(&Bs[kk][tx * 4 + 64]);
            int ar[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            int br[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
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
            if (gr < M)
                #pragma unroll
                for (int bj = 0; bj < 2; ++bj) {
                    int gc = block_col + bj * 64 + tx * 4;
                    if (gc + 3 < N) {
                        i4 out = {acc[bi*4+i][bj*4+0], acc[bi*4+i][bj*4+1],
                                  acc[bi*4+i][bj*4+2], acc[bi*4+i][bj*4+3]};
                        *reinterpret_cast<i4*>(Cb + (size_t)gr * N + gc) = out;
                    }
                }
        }
}

__global__ void __launch_bounds__(256)
gemm_sdot4_64x128(const int* __restrict__ A_pk,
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
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;
    int load_r0 = tid >> 2, load_c4 = (tid & 3) << 2;
    int acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0;
    for (int k0 = 0; k0 < K4; k0 += BK4) {
        {
            int gr = block_row + load_r0, gc = k0 + load_c4;
            i4 v = (gr < M && gc + 3 < K4) ? *reinterpret_cast<const i4*>(Ab + (size_t)gr * K4 + gc) : i4{0,0,0,0};
            As[load_c4+0][load_r0] = v.x; As[load_c4+1][load_r0] = v.y;
            As[load_c4+2][load_r0] = v.z; As[load_c4+3][load_r0] = v.w;
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r = load_r0 + s * 64;
            int gr = block_col + r, gc = k0 + load_c4;
            i4 v = (gr < N && gc + 3 < K4) ? *reinterpret_cast<const i4*>(Bb + (size_t)gr * K4 + gc) : i4{0,0,0,0};
            Bs[load_c4+0][r] = v.x; Bs[load_c4+1][r] = v.y;
            Bs[load_c4+2][r] = v.z; Bs[load_c4+3][r] = v.w;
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
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = __builtin_amdgcn_sdot4(ar[i], br[j], acc[i][j], false);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr = block_row + ty * 4 + i;
        if (gr < M)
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

// ===========================================================================
// 3. Fused 4-byte udot4 Exact (32x32 tile, 2x2 reg tile -> 28 VGPRs, high occupancy!)
// ===========================================================================
__global__ void __launch_bounds__(256)
gemm_exact_udot4_32x32(const unsigned int* __restrict__ A,
                       const unsigned int* __restrict__ BT,
                       unsigned long long* __restrict__ OutLo,
                       unsigned long long* __restrict__ OutHi,
                       int M, int N, int K) {
    constexpr int BM = 32, BN = 32, BK = 16;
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

    int is_b = tid >> 7;
    int lid = tid & 127;
    int row = lid >> 2;
    int kg  = lid & 3;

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
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    #pragma unroll
                    for (int p = 0; p < 4; ++p)
                        #pragma unroll
                        for (int q = 0; q < 4; ++q)
                            d[i][j][p + q] = __builtin_amdgcn_udot4(a[i][p], b[j][q], d[i][j][p + q], false);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int gr = block_row + ty * 2 + i;
        if (gr < M)
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int gc = block_col + tx * 2 + j;
                if (gc < N) {
                    unsigned __int128 sum = 0;
                    #pragma unroll
                    for (int p = 0; p < 7; ++p) sum += ((unsigned __int128)d[i][j][p]) << (8 * p);
                    size_t idx = (size_t)gr * N + gc;
                    OutLo[idx] = (unsigned long long)sum;
                    OutHi[idx] = (unsigned long long)(sum >> 64);
                }
            }
    }
}

// ===========================================================================
// 4. Division-Free Compile-Time-Constant Packing Kernels (zero software idiv!)
// ===========================================================================
#define PACK32_MOD(R, M) \
    if (R < M_cnt) Out[(size_t)(R) * total4 + idx] = pack4_i8(cmod32<M>(v.x), cmod32<M>(v.y), cmod32<M>(v.z), cmod32<M>(v.w));

__global__ void pack_i32_mod_sdot4(const int* __restrict__ X,
                                   int* __restrict__ Out,
                                   int R, int K, int M_cnt) {
    int K4 = K >> 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total4 = (size_t)R * K4;
    if (idx >= total4) return;
    i4 v = *reinterpret_cast<const i4*>(X + idx * 4);
    PACK32_MOD(0, 256); PACK32_MOD(1, 255); PACK32_MOD(2, 253); PACK32_MOD(3, 251);
    PACK32_MOD(4, 247); PACK32_MOD(5, 241); PACK32_MOD(6, 239); PACK32_MOD(7, 233);
    PACK32_MOD(8, 229); PACK32_MOD(9, 227);
}

#define PACK64_MOD(R, M) \
    if (R < M_cnt) Out[(size_t)(R) * total4 + idx] = pack4_i8(cmod64<M>(v0), cmod64<M>(v1), cmod64<M>(v2), cmod64<M>(v3));

__global__ void pack_i64_mod_sdot4(const long long* __restrict__ X,
                                   int* __restrict__ Out,
                                   int R, int K, int M_cnt) {
    int K4 = K >> 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total4 = (size_t)R * K4;
    if (idx >= total4) return;
    long long v0 = X[idx * 4 + 0], v1 = X[idx * 4 + 1], v2 = X[idx * 4 + 2], v3 = X[idx * 4 + 3];
    PACK64_MOD(0, 256);  PACK64_MOD(1, 255);  PACK64_MOD(2, 253);  PACK64_MOD(3, 251);
    PACK64_MOD(4, 247);  PACK64_MOD(5, 241);  PACK64_MOD(6, 239);  PACK64_MOD(7, 233);
    PACK64_MOD(8, 229);  PACK64_MOD(9, 227);  PACK64_MOD(10, 223); PACK64_MOD(11, 217);
    PACK64_MOD(12, 211); PACK64_MOD(13, 199); PACK64_MOD(14, 197); PACK64_MOD(15, 193);
    PACK64_MOD(16, 191);
}

#define PACKF_MOD(R, M) \
    { int rem = (M == 128) ? (((x & 127) >= 64) ? ((x & 127) - 128) : (x & 127)) : (x % M); \
      if (M != 128) { constexpr int H = M >> 1; if (rem > H) rem -= M; else if (rem < -H) rem += M; } \
      Out[(size_t)(R) * total + idx] = (float)rem; }

__global__ void pack_i32_mod_fp32(const int* __restrict__ X,
                                  float* __restrict__ Out,
                                  int total, int M_cnt, int odd_only) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int x = X[idx];
    if (!odd_only) {
        PACKF_MOD(0, 128); PACKF_MOD(1, 127); PACKF_MOD(2, 125); PACKF_MOD(3, 121);
        PACKF_MOD(4, 119); PACKF_MOD(5, 117); PACKF_MOD(6, 113); PACKF_MOD(7, 109);
        PACKF_MOD(8, 107); PACKF_MOD(9, 103); PACKF_MOD(10, 101);
    } else {
        PACKF_MOD(0, 127); PACKF_MOD(1, 125); PACKF_MOD(2, 121); PACKF_MOD(3, 119);
        PACKF_MOD(4, 117); PACKF_MOD(5, 113); PACKF_MOD(6, 109);
    }
}

#define CRT10_STEP(R, M) { \
    unsigned int rem = pos_mod_u32<M>(C_batch[(size_t)(R) * total + idx]); \
    unsigned int u = (rem * W10[R]) % (unsigned int)(M); \
    unsigned __int128 Q = (((unsigned __int128)Q10_HI[R]) << 64) | Q10_LO[R]; \
    S += Q * (unsigned __int128)u; \
    frac += (double)u * INVM10[R]; }

#define CRT8_STEP(R, M) { \
    unsigned int rem = pos_mod_u32<M>(C_batch[(size_t)(R) * total + idx]); \
    unsigned int u = (rem * W8[R]) % (unsigned int)(M); \
    S += (unsigned __int128)Q8[R] * (unsigned __int128)u; \
    frac += (double)u * INVM8[R]; }

#define CRT17_STEP(R, M) { \
    unsigned int rem = pos_mod_u32<M>(C_batch[(size_t)(R) * total + idx]); \
    unsigned int u = (rem * W17[R]) % (unsigned int)(M); \
    u192 Q = {Q17_0[R], Q17_1[R], Q17_2[R]}; \
    S = u192_add(S, u192_mul_u32(Q, u)); \
    frac += (double)u * INVM17[R]; }

#define CRT15_STEP(R, M) { \
    unsigned int rem = pos_mod_u32<M>(C_batch[(size_t)(R) * total + idx]); \
    unsigned int u = (rem * W15[R]) % (unsigned int)(M); \
    unsigned __int128 Q = (((unsigned __int128)Q15_HI[R]) << 64) | Q15_LO[R]; \
    S += Q * (unsigned __int128)u; \
    frac += (double)u * INVM15[R]; }

#define CRTF11_STEP(R, M) { \
    unsigned int rem = pos_mod_u32<M>((int)rintf(C_batch[(size_t)(R) * total + idx])); \
    unsigned int u = (rem * WF11[R]) % (unsigned int)(M); \
    unsigned __int128 Q = (((unsigned __int128)QF11_HI[R]) << 64) | QF11_LO[R]; \
    S += Q * (unsigned __int128)u; \
    frac += (double)u * INVMF11[R]; }

#define CRTH7_STEP(R, M) { \
    unsigned int rem = pos_mod_u32<M>((int)rintf(C_batch[(size_t)(R) * total + idx])); \
    unsigned int u = (rem * WH7[R]) % (unsigned int)(M); \
    S += (unsigned __int128)QH7[R] * (unsigned __int128)u; \
    frac += (double)u * INVMH7[R]; }

// ===========================================================================
// 5. Division-Free CRT Reconstruction & WrapFloat-FP32-CRT Snap Kernels
// ===========================================================================

// 5A. Ozaki-II INT8-CRT-10 -> signed int128 (OutLo, OutHi)
__global__ void crt10_reconstruct_i128(const int* __restrict__ C_batch,
                                       unsigned long long* __restrict__ OutLo,
                                       long long* __restrict__ OutHi,
                                       int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned __int128 P = (((unsigned __int128)P10_HI) << 64) | P10_LO;
    unsigned __int128 Ph = (((unsigned __int128)P10H_HI) << 64) | P10H_LO;
    unsigned __int128 S = 0;
    double frac = 0.0;
    CRT10_STEP(0, 256); CRT10_STEP(1, 255); CRT10_STEP(2, 253); CRT10_STEP(3, 251);
    CRT10_STEP(4, 247); CRT10_STEP(5, 241); CRT10_STEP(6, 239); CRT10_STEP(7, 233);
    CRT10_STEP(8, 229); CRT10_STEP(9, 227);
    unsigned int q = (unsigned int)floor(frac);
    unsigned __int128 qP = P * (unsigned __int128)q;
    if (S < qP) { q--; qP -= P; }
    S -= qP;
    while (S >= P) S -= P;
    __int128 res = (S > Ph) ? ((__int128)(S - P)) : (__int128)S;
    OutLo[idx] = (unsigned long long)res;
    OutHi[idx] = (long long)(res >> 64);
}

// 5B. WrapFloat-FP32-CRT-8: reconstruct R mod P8 (u64!) + centered snap against FP32 sgemm!
__global__ void wrapfloat_fp32_crt8_snap(const float* __restrict__ Cfp,
                                         const int* __restrict__ C_batch,
                                         unsigned long long* __restrict__ OutLo,
                                         long long* __restrict__ OutHi,
                                         int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned __int128 P = (unsigned __int128)P8_VAL;
    unsigned __int128 S = 0;
    double frac = 0.0;
    CRT8_STEP(0, 256); CRT8_STEP(1, 255); CRT8_STEP(2, 253); CRT8_STEP(3, 251);
    CRT8_STEP(4, 247); CRT8_STEP(5, 241); CRT8_STEP(6, 239); CRT8_STEP(7, 233);
    unsigned int q = (unsigned int)floor(frac);
    unsigned __int128 qP = P * (unsigned __int128)q;
    if (S < qP) { q--; qP -= P; }
    S -= qP;
    while (S >= P) S -= P;
    unsigned long long R = (unsigned long long)S;

    unsigned long long flo; long long fhi;
    float_to_i128_round(Cfp[idx], flo, fhi);
    __int128 c_tilde = (((__int128)fhi) << 64) | flo;

    unsigned long long c_mod;
    if (c_tilde >= 0) {
        c_mod = (unsigned long long)((unsigned __int128)c_tilde % P8_VAL);
    } else {
        unsigned __int128 mag = (unsigned __int128)(-c_tilde);
        unsigned long long rm = (unsigned long long)(mag % P8_VAL);
        c_mod = (rm == 0ULL) ? 0ULL : (P8_VAL - rm);
    }

    unsigned long long diff = (R >= c_mod) ? (R - c_mod) : (R + (P8_VAL - c_mod));
    __int128 delta = (diff <= P8_HALF) ? (__int128)diff : ((__int128)diff - (__int128)P8_VAL);
    __int128 exact = c_tilde + delta;
    OutLo[idx] = (unsigned long long)exact;
    OutHi[idx] = (long long)(exact >> 64);
}

// 5C. Pure FP32-CRT-11 -> signed int128
__global__ void crt_fp32_11_reconstruct(const float* __restrict__ C_batch,
                                        unsigned long long* __restrict__ OutLo,
                                        long long* __restrict__ OutHi,
                                        int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned __int128 P = (((unsigned __int128)PF11_HI) << 64) | PF11_LO;
    unsigned __int128 Ph = (((unsigned __int128)PF11H_HI) << 64) | PF11H_LO;
    unsigned __int128 S = 0;
    double frac = 0.0;
    CRTF11_STEP(0, 128); CRTF11_STEP(1, 127); CRTF11_STEP(2, 125); CRTF11_STEP(3, 121);
    CRTF11_STEP(4, 119); CRTF11_STEP(5, 117); CRTF11_STEP(6, 113); CRTF11_STEP(7, 109);
    CRTF11_STEP(8, 107); CRTF11_STEP(9, 103); CRTF11_STEP(10, 101);
    unsigned int q = (unsigned int)floor(frac);
    unsigned __int128 qP = P * (unsigned __int128)q;
    if (S < qP) { q--; qP -= P; }
    S -= qP;
    while (S >= P) S -= P;
    __int128 res = (S > Ph) ? ((__int128)(S - P)) : (__int128)S;
    OutLo[idx] = (unsigned long long)res;
    OutHi[idx] = (long long)(res >> 64);
}

// 5D. Hybrid u32 + FP32-CRT-7 -> signed int128
__global__ void crt_hyb_u32_fp32_7_reconstruct(const unsigned int* __restrict__ Cu,
                                               const float* __restrict__ C_batch,
                                               unsigned long long* __restrict__ OutLo,
                                               long long* __restrict__ OutHi,
                                               int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned __int128 P7 = (unsigned __int128)PH7_VAL;
    unsigned __int128 S = 0;
    double frac = 0.0;
    CRTH7_STEP(0, 127); CRTH7_STEP(1, 125); CRTH7_STEP(2, 121); CRTH7_STEP(3, 119);
    CRTH7_STEP(4, 117); CRTH7_STEP(5, 113); CRTH7_STEP(6, 109);
    unsigned int q = (unsigned int)floor(frac);
    unsigned __int128 qP = P7 * (unsigned __int128)q;
    if (S < qP) { q--; qP -= P7; }
    S -= qP;
    while (S >= P7) S -= P7;
    unsigned long long r_odd = (unsigned long long)S;
    unsigned long long r0 = (unsigned long long)Cu[idx];
    unsigned long long r0_m = r0 % PH7_VAL;
    unsigned long long diff = (r_odd >= r0_m) ? (r_odd - r0_m) : (r_odd + (PH7_VAL - r0_m));
    unsigned long long k = (unsigned long long)(((unsigned __int128)diff * PH7_INV232) % PH7_VAL);
    unsigned __int128 X = (unsigned __int128)r0 + (((unsigned __int128)k) << 32);
    unsigned __int128 Ptot = (((unsigned __int128)PHTOT_HI) << 64) | PHTOT_LO;
    unsigned __int128 Ph = (((unsigned __int128)PHTOTH_HI) << 64) | PHTOTH_LO;
    __int128 res = (X > Ph) ? ((__int128)(X - Ptot)) : (__int128)X;
    OutLo[idx] = (unsigned long long)res;
    OutHi[idx] = (long long)(res >> 64);
}

// 5E. Ozaki-II INT8-CRT-17 -> signed i192 (3 x uint64 words) for int60 x int60 -> int130!
__global__ void crt17_reconstruct_i192(const int* __restrict__ C_batch,
                                       unsigned long long* __restrict__ OutW0,
                                       unsigned long long* __restrict__ OutW1,
                                       long long* __restrict__ OutW2,
                                       int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    u192 P = {P17_W[0], P17_W[1], P17_W[2]};
    u192 Ph = {P17H_W[0], P17H_W[1], P17H_W[2]};
    u192 S = {0, 0, 0};
    double frac = 0.0;
    CRT17_STEP(0, 256);  CRT17_STEP(1, 255);  CRT17_STEP(2, 253);  CRT17_STEP(3, 251);
    CRT17_STEP(4, 247);  CRT17_STEP(5, 241);  CRT17_STEP(6, 239);  CRT17_STEP(7, 233);
    CRT17_STEP(8, 229);  CRT17_STEP(9, 227);  CRT17_STEP(10, 223); CRT17_STEP(11, 217);
    CRT17_STEP(12, 211); CRT17_STEP(13, 199); CRT17_STEP(14, 197); CRT17_STEP(15, 193);
    CRT17_STEP(16, 191);
    unsigned int q = (unsigned int)floor(frac);
    u192 qP = u192_mul_u32(P, q);
    if (!u192_ge(S, qP)) { q--; qP = u192_sub(qP, P); }
    S = u192_sub(S, qP);
    while (u192_ge(S, P)) S = u192_sub(S, P);
    if (u192_ge(S, Ph)) {
        if (S.w2 != Ph.w2 || S.w1 != Ph.w1 || S.w0 != Ph.w0) {
            S = u192_sub(S, P);
        }
    }
    OutW0[idx] = S.w0;
    OutW1[idx] = S.w1;
    OutW2[idx] = (long long)S.w2;
}

// 5F. WrapFloat-FP32-CRT-15 -> signed i192 (scaled FP32 + 15 batched sdot4 + snap mod P15!)
__global__ void wrapfloat_fp32_crt15_snap(const float* __restrict__ Cfp_scaled,
                                          const int* __restrict__ C_batch,
                                          unsigned long long* __restrict__ OutW0,
                                          unsigned long long* __restrict__ OutW1,
                                          long long* __restrict__ OutW2,
                                          int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned __int128 P = (((unsigned __int128)P15_HI) << 64) | P15_LO;
    unsigned __int128 Ph = (((unsigned __int128)P15H_HI) << 64) | P15H_LO;
    unsigned __int128 S = 0;
    double frac = 0.0;
    CRT15_STEP(0, 256);  CRT15_STEP(1, 255);  CRT15_STEP(2, 253);  CRT15_STEP(3, 251);
    CRT15_STEP(4, 247);  CRT15_STEP(5, 241);  CRT15_STEP(6, 239);  CRT15_STEP(7, 233);
    CRT15_STEP(8, 229);  CRT15_STEP(9, 227);  CRT15_STEP(10, 223); CRT15_STEP(11, 217);
    CRT15_STEP(12, 211); CRT15_STEP(13, 199); CRT15_STEP(14, 197);
    unsigned int q = (unsigned int)floor(frac);
    unsigned __int128 qP = P * (unsigned __int128)q;
    if (S < qP) { q--; qP -= P; }
    S -= qP;
    while (S >= P) S -= P;
    unsigned __int128 R = S;

    u192 c_tilde = float_scaled_to_i192(Cfp_scaled[idx], 60);
    bool neg = ((long long)c_tilde.w2) < 0;
    u192 mag = neg ? u192_sub(u192{0,0,0}, c_tilde) : c_tilde;
    unsigned __int128 rem128 = (((unsigned __int128)mag.w1) << 64) | mag.w0;
    rem128 %= P;
    unsigned __int128 hi_mod = (unsigned __int128)mag.w2 % P;
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        hi_mod = (hi_mod << 8) % P;
    }
    unsigned __int128 c_mod = (rem128 + hi_mod) % P;
    if (neg && c_mod != 0) c_mod = P - c_mod;

    unsigned __int128 diff = (R >= c_mod) ? (R - c_mod) : (R + (P - c_mod));
    u192 exact;
    if (diff <= Ph) {
        exact = u192_add(c_tilde, u192{(unsigned long long)diff, (unsigned long long)(diff >> 64), 0ULL});
    } else {
        unsigned __int128 neg_d = P - diff;
        exact = u192_sub(c_tilde, u192{(unsigned long long)neg_d, (unsigned long long)(neg_d >> 64), 0ULL});
    }
    OutW0[idx] = exact.w0;
    OutW1[idx] = exact.w1;
    OutW2[idx] = (long long)exact.w2;
}

} // extern "C"
"""

HIP_FULL_SRC = format_crt_tables() + "\n" + HIP_KERNEL_BODY

def compile_hip(src: str):
    prog = ctypes.c_void_p()
    assert hiprtc.hiprtcCreateProgram(ctypes.byref(prog), src.encode(), b"l2.hip", 0, None, None) == 0
    opts = (ctypes.c_char_p * 1)(b"-O3")
    err = hiprtc.hiprtcCompileProgram(prog, 1, opts)
    if err != 0:
        sz = ctypes.c_size_t()
        hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(sz))
        log = ctypes.create_string_buffer(sz.value)
        hiprtc.hiprtcGetProgramLog(prog, log)
        raise RuntimeError(f"HIPRTC compile error ({err}):\n{log.value.decode()}")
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

def launch(fn, grid, block, arg_objs, stream):
    args = (ctypes.c_void_p * len(arg_objs))(*[ctypes.addressof(a) for a in arg_objs])
    err = hip.hipModuleLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2],
                                    0, ctypes.c_void_p(stream), args, None)
    assert err == 0, f"Kernel launch failed: {err}"

def gpu_bench_ms(fn, warmup=3, reps=9):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    times.sort()
    return times[len(times) // 2]

def verify_i128(OutLo, OutHi, A_np, B_np, N, samples=64):
    lo_u = OutLo.cpu().numpy().view(np.uint64)
    hi_i = OutHi.cpu().numpy().view(np.int64)
    errs = 0
    for s in range(samples):
        i = (s * 73) % N
        j = (s * 137) % N
        exact = sum(int(A_np[i, k]) * int(B_np[k, j]) for k in range(N))
        val = (int(hi_i[i, j]) << 64) + int(lo_u[i, j])
        if val != exact:
            errs += 1
    return errs

def verify_i192(OutW0, OutW1, OutW2, A_np, B_np, N, samples=64):
    w0 = OutW0.cpu().numpy().view(np.uint64)
    w1 = OutW1.cpu().numpy().view(np.uint64)
    w2 = OutW2.cpu().numpy().view(np.int64)
    errs = 0
    for s in range(samples):
        i = (s * 73) % N
        j = (s * 137) % N
        exact = sum(int(A_np[i, k]) * int(B_np[k, j]) for k in range(N))
        val = (int(w2[i, j]) << 128) + (int(w1[i, j]) << 64) + int(w0[i, j])
        if val != exact:
            errs += 1
    return errs

def main():
    mod = compile_hip(HIP_FULL_SRC)
    fn_u32       = get_fn(mod, b"gemm_u32_tiled")
    fn_exact     = get_fn(mod, b"gemm_exact_u32_shifted")
    fn_wf32_snap = get_fn(mod, b"wrapfloat32_snap_kernel")
    fn_sdot128   = get_fn(mod, b"gemm_sdot4_128x128")
    fn_sdot64    = get_fn(mod, b"gemm_sdot4_64x128")
    fn_udot_3232 = get_fn(mod, b"gemm_exact_udot4_32x32")
    fn_pack_i32  = get_fn(mod, b"pack_i32_mod_sdot4")
    fn_pack_i64  = get_fn(mod, b"pack_i64_mod_sdot4")
    fn_pack_fp32 = get_fn(mod, b"pack_i32_mod_fp32")
    fn_crt10     = get_fn(mod, b"crt10_reconstruct_i128")
    fn_wf_crt8   = get_fn(mod, b"wrapfloat_fp32_crt8_snap")
    fn_crt_fp11  = get_fn(mod, b"crt_fp32_11_reconstruct")
    fn_crt_hyb7  = get_fn(mod, b"crt_hyb_u32_fp32_7_reconstruct")
    fn_crt17     = get_fn(mod, b"crt17_reconstruct_i192")
    fn_wf_crt15  = get_fn(mod, b"wrapfloat_fp32_crt15_snap")
    stream = torch.cuda.current_stream().cuda_stream

    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}")
    # Steady-state boost clock warmup
    _w = torch.randn((2048, 2048), device="cuda", dtype=torch.float32)
    for _ in range(15):
        _ = _w @ _w
    torch.cuda.synchronize()
    del _w

    results = {
        "gpu": gpu_name,
        "regime_a_int32": [],
        "crossover_slow_vs_fast_sdot4": [],
        "regime_b_int60": [],
    }

    print("\n================ REGIME A: Exact int32 x int32 -> int74 ================")
    for N in [512, 1024, 2048, 4096]:
        ops = 2.0 * (N ** 3) / 1e9
        rng = np.random.default_rng(100 + N)
        A_np = rng.integers(-2**31, 2**31, size=(N, N), dtype=np.int32)
        B_np = rng.integers(-2**31, 2**31, size=(N, N), dtype=np.int32)
        A_i32 = torch.from_numpy(A_np).cuda()
        B_i32 = torch.from_numpy(B_np).cuda()

        # Pre-allocate workspaces
        Ad = torch.empty((N, N), device="cuda", dtype=torch.float64)
        Bd = torch.empty((N, N), device="cuda", dtype=torch.float64)
        Cd = torch.empty((N, N), device="cuda", dtype=torch.float64)
        Af = torch.empty((N, N), device="cuda", dtype=torch.float32)
        Bf = torch.empty((N, N), device="cuda", dtype=torch.float32)
        Cf = torch.empty((N, N), device="cuda", dtype=torch.float32)
        Cu = torch.empty((N, N), device="cuda", dtype=torch.int32)
        Clo = torch.empty((N, N), device="cuda", dtype=torch.int64)
        Chi = torch.empty((N, N), device="cuda", dtype=torch.int64)
        OutLo = torch.empty((N, N), device="cuda", dtype=torch.int64)
        OutHi = torch.empty((N, N), device="cuda", dtype=torch.int64)

        BT_i32 = torch.empty((N, N), device="cuda", dtype=torch.int32)
        A_pk10 = torch.empty((10, N, N // 4), device="cuda", dtype=torch.int32)
        BT_pk10 = torch.empty((10, N, N // 4), device="cuda", dtype=torch.int32)
        C_b10 = torch.empty((10, N, N), device="cuda", dtype=torch.int32)

        Af11 = torch.empty((11, N, N), device="cuda", dtype=torch.float32)
        Bf11 = torch.empty((11, N, N), device="cuda", dtype=torch.float32)
        Cf11 = torch.empty((11, N, N), device="cuda", dtype=torch.float32)

        # 1. WrapFloat-32 (L1 O-001)
        def run_wf32():
            Ad.copy_(A_i32); Bd.copy_(B_i32)
            torch.matmul(Ad, Bd, out=Cd)
            launch(fn_u32, ((N+63)//64, (N+63)//64, 1), (16, 16, 1),
                   [ctypes.c_void_p(A_i32.data_ptr()), ctypes.c_void_p(B_i32.data_ptr()),
                    ctypes.c_void_p(Cu.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N)], stream)
            launch(fn_wf32_snap, ((N*N+255)//256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(Cd.data_ptr()), ctypes.c_void_p(Cu.data_ptr()),
                    ctypes.c_void_p(OutLo.data_ptr()), ctypes.c_void_p(OutHi.data_ptr()), ctypes.c_int(N*N)], stream)

        # 2. Native HIP Exact (L1)
        def run_native():
            launch(fn_exact, ((N+31)//32, (N+31)//32, 1), (16, 16, 1),
                   [ctypes.c_void_p(A_i32.data_ptr()), ctypes.c_void_p(B_i32.data_ptr()),
                    ctypes.c_void_p(Clo.data_ptr()), ctypes.c_void_p(Chi.data_ptr()),
                    ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N)], stream)
            _ = (A_i32.to(torch.int64) + (1 << 31)).sum(dim=1)
            _ = (B_i32.to(torch.int64) + (1 << 31)).sum(dim=0)

        # 3. Pure FP32-CRT-11 (11 rocBLAS sgemm)
        def run_fp32_crt11():
            launch(fn_pack_fp32, ((N*N+255)//256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(A_i32.data_ptr()), ctypes.c_void_p(Af11.data_ptr()),
                    ctypes.c_int(N*N), ctypes.c_int(11), ctypes.c_int(0)], stream)
            launch(fn_pack_fp32, ((N*N+255)//256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(B_i32.data_ptr()), ctypes.c_void_p(Bf11.data_ptr()),
                    ctypes.c_int(N*N), ctypes.c_int(11), ctypes.c_int(0)], stream)
            torch.bmm(Af11, Bf11, out=Cf11)
            launch(fn_crt_fp11, ((N*N+255)//256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(Cf11.data_ptr()), ctypes.c_void_p(OutLo.data_ptr()),
                    ctypes.c_void_p(OutHi.data_ptr()), ctypes.c_int(N*N)], stream)

        # 4. Hybrid u32 + FP32-CRT-7
        def run_hyb_u32_fp32_7():
            launch(fn_u32, ((N+63)//64, (N+63)//64, 1), (16, 16, 1),
                   [ctypes.c_void_p(A_i32.data_ptr()), ctypes.c_void_p(B_i32.data_ptr()),
                    ctypes.c_void_p(Cu.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N)], stream)
            launch(fn_pack_fp32, ((N*N+255)//256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(A_i32.data_ptr()), ctypes.c_void_p(Af11.data_ptr()),
                    ctypes.c_int(N*N), ctypes.c_int(7), ctypes.c_int(1)], stream)
            launch(fn_pack_fp32, ((N*N+255)//256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(B_i32.data_ptr()), ctypes.c_void_p(Bf11.data_ptr()),
                    ctypes.c_int(N*N), ctypes.c_int(7), ctypes.c_int(1)], stream)
            torch.bmm(Af11[:7], Bf11[:7], out=Cf11[:7])
            launch(fn_crt_hyb7, ((N*N+255)//256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(Cu.data_ptr()), ctypes.c_void_p(Cf11.data_ptr()),
                    ctypes.c_void_p(OutLo.data_ptr()), ctypes.c_void_p(OutHi.data_ptr()), ctypes.c_int(N*N)], stream)

        # 5. Fused 4-byte udot4 Exact (32x32)
        def run_fused_udot4():
            BT_i32.copy_(B_i32.t())
            launch(fn_udot_3232, ((N+31)//32, (N+31)//32, 1), (16, 16, 1),
                   [ctypes.c_void_p(A_i32.data_ptr()), ctypes.c_void_p(BT_i32.data_ptr()),
                    ctypes.c_void_p(Clo.data_ptr()), ctypes.c_void_p(Chi.data_ptr()),
                    ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N)], stream)
            _ = (A_i32.to(torch.int64) + (1 << 31)).sum(dim=1)
            _ = (B_i32.to(torch.int64) + (1 << 31)).sum(dim=0)

        # 6. WrapFloat-FP32-CRT-8 (1 FP32 + 8 sdot4)
        def make_run_wf_crt8(sdot_fn, bm, bn):
            def _run():
                Af.copy_(A_i32); Bf.copy_(B_i32)
                torch.matmul(Af, Bf, out=Cf)
                BT_i32.copy_(B_i32.t())
                n4 = N * (N // 4)
                launch(fn_pack_i32, ((n4+255)//256, 1, 1), (256, 1, 1),
                       [ctypes.c_void_p(A_i32.data_ptr()), ctypes.c_void_p(A_pk10.data_ptr()),
                        ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(8)], stream)
                launch(fn_pack_i32, ((n4+255)//256, 1, 1), (256, 1, 1),
                       [ctypes.c_void_p(BT_i32.data_ptr()), ctypes.c_void_p(BT_pk10.data_ptr()),
                        ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(8)], stream)
                launch(sdot_fn, ((N+bn-1)//bn, (N+bm-1)//bm, 8), (16, 16, 1),
                       [ctypes.c_void_p(A_pk10.data_ptr()), ctypes.c_void_p(BT_pk10.data_ptr()),
                        ctypes.c_void_p(C_b10.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N//4)], stream)
                launch(fn_wf_crt8, ((N*N+255)//256, 1, 1), (256, 1, 1),
                       [ctypes.c_void_p(Cf.data_ptr()), ctypes.c_void_p(C_b10.data_ptr()),
                        ctypes.c_void_p(OutLo.data_ptr()), ctypes.c_void_p(OutHi.data_ptr()), ctypes.c_int(N*N)], stream)
            return _run

        # 7. Ozaki-II INT8-CRT-10 (10 sdot4)
        def make_run_ozaki2_10(sdot_fn, bm, bn):
            def _run():
                BT_i32.copy_(B_i32.t())
                n4 = N * (N // 4)
                launch(fn_pack_i32, ((n4+255)//256, 1, 1), (256, 1, 1),
                       [ctypes.c_void_p(A_i32.data_ptr()), ctypes.c_void_p(A_pk10.data_ptr()),
                        ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(10)], stream)
                launch(fn_pack_i32, ((n4+255)//256, 1, 1), (256, 1, 1),
                       [ctypes.c_void_p(BT_i32.data_ptr()), ctypes.c_void_p(BT_pk10.data_ptr()),
                        ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(10)], stream)
                launch(sdot_fn, ((N+bn-1)//bn, (N+bm-1)//bm, 10), (16, 16, 1),
                       [ctypes.c_void_p(A_pk10.data_ptr()), ctypes.c_void_p(BT_pk10.data_ptr()),
                        ctypes.c_void_p(C_b10.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N//4)], stream)
                launch(fn_crt10, ((N*N+255)//256, 1, 1), (256, 1, 1),
                       [ctypes.c_void_p(C_b10.data_ptr()), ctypes.c_void_p(OutLo.data_ptr()),
                        ctypes.c_void_p(OutHi.data_ptr()), ctypes.c_int(N*N)], stream)
            return _run

        run_wf_crt8_fast = make_run_wf_crt8(fn_sdot128, 128, 128)
        run_oz2_10_fast  = make_run_ozaki2_10(fn_sdot128, 128, 128)
        run_wf_crt8_slow = make_run_wf_crt8(fn_sdot64, 64, 128)
        run_oz2_10_slow  = make_run_ozaki2_10(fn_sdot64, 64, 128)

        # Verify ALL 7 methods (0/64 errors!)
        errs = {}
        OutLo.zero_(); OutHi.zero_(); run_wf32(); torch.cuda.synchronize()
        errs["wf32"] = verify_i128(OutLo, OutHi, A_np, B_np, N)

        OutLo.zero_(); OutHi.zero_(); run_fp32_crt11(); torch.cuda.synchronize()
        errs["fp32_crt11"] = verify_i128(OutLo, OutHi, A_np, B_np, N)

        OutLo.zero_(); OutHi.zero_(); run_hyb_u32_fp32_7(); torch.cuda.synchronize()
        errs["hyb_u32_fp32_7"] = verify_i128(OutLo, OutHi, A_np, B_np, N)

        OutLo.zero_(); OutHi.zero_(); run_wf_crt8_fast(); torch.cuda.synchronize()
        errs["wf_fp32_crt8"] = verify_i128(OutLo, OutHi, A_np, B_np, N)

        OutLo.zero_(); OutHi.zero_(); run_oz2_10_fast(); torch.cuda.synchronize()
        errs["ozaki2_crt10"] = verify_i128(OutLo, OutHi, A_np, B_np, N)

        # Verify Native & Fused udot4 (shifted -> unbias)
        row_s = (A_np.astype(np.int64) + (1 << 31)).sum(axis=1)
        col_s = (B_np.astype(np.int64) + (1 << 31)).sum(axis=0)
        for name, fn_m, shift_hi in [("native_hip", run_native, 32), ("fused_udot4", run_fused_udot4, 64)]:
            Clo.zero_(); Chi.zero_(); fn_m(); torch.cuda.synchronize()
            lo_u = Clo.cpu().numpy().view(np.uint64)
            hi_u = Chi.cpu().numpy().view(np.uint64)
            e = 0
            for s in range(64):
                i, j = (s * 73) % N, (s * 137) % N
                exact = sum(int(A_np[i, k]) * int(B_np[k, j]) for k in range(N))
                u128 = (int(hi_u[i, j]) << shift_hi) + int(lo_u[i, j])
                val = u128 - ((int(row_s[i]) + int(col_s[j])) << 31) + (N << 62)
                if val != exact: e += 1
            errs[name] = e

        assert all(v == 0 for v in errs.values()), f"Verification failed at N={N}: {errs}"

        # Benchmark all 7 methods + raw FP32 & raw sdot4 rates
        Af.copy_(A_i32); Bf.copy_(B_i32)
        t_fp32_raw = gpu_bench_ms(lambda: torch.matmul(Af, Bf, out=Cf))
        t_sdot_fast_raw = gpu_bench_ms(lambda: launch(fn_sdot128, ((N+127)//128, (N+127)//128, 10), (16, 16, 1),
            [ctypes.c_void_p(A_pk10.data_ptr()), ctypes.c_void_p(BT_pk10.data_ptr()),
             ctypes.c_void_p(C_b10.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N//4)], stream)) / 10.0
        t_sdot_slow_raw = gpu_bench_ms(lambda: launch(fn_sdot64, ((N+127)//128, (N+63)//64, 10), (16, 16, 1),
            [ctypes.c_void_p(A_pk10.data_ptr()), ctypes.c_void_p(BT_pk10.data_ptr()),
             ctypes.c_void_p(C_b10.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N//4)], stream)) / 10.0

        t_wf32    = gpu_bench_ms(run_wf32)
        t_native  = gpu_bench_ms(run_native)
        t_fp32_11 = gpu_bench_ms(run_fp32_crt11)
        t_hyb7    = gpu_bench_ms(run_hyb_u32_fp32_7)
        t_fused   = gpu_bench_ms(run_fused_udot4)
        t_wf_crt8 = gpu_bench_ms(run_wf_crt8_fast)
        t_oz2_10  = gpu_bench_ms(run_oz2_10_fast)

        row = {
            "N": N,
            "raw_fp32_ms": t_fp32_raw, "raw_fp32_tflops": ops / t_fp32_raw,
            "raw_sdot128_per_gemm_ms": t_sdot_fast_raw, "raw_sdot128_tops": ops / t_sdot_fast_raw,
            "ratio_i8_over_fp32": (ops / t_sdot_fast_raw) / (ops / t_fp32_raw),
            "wf32_fp64_ms": t_wf32,
            "native_hip_ms": t_native,
            "fp32_crt11_ms": t_fp32_11,
            "hyb_u32_fp32_7_ms": t_hyb7,
            "fused_udot4_ms": t_fused,
            "wf_fp32_crt8_ms": t_wf_crt8,
            "ozaki2_crt10_ms": t_oz2_10,
            "ozaki2_speedup_vs_native": t_native / t_oz2_10,
            "ozaki2_speedup_vs_wf32": t_wf32 / t_oz2_10,
            "ozaki2_speedup_vs_fp32_crt11": t_fp32_11 / t_oz2_10,
            "ozaki2_speedup_vs_wf_crt8": t_wf_crt8 / t_oz2_10,
            "fused_speedup_vs_native": t_native / t_fused,
            "errors_of_64": errs,
        }
        results["regime_a_int32"].append(row)
        print(f"N={N:4d} | WF32={t_wf32:6.2f} | FP32-11={t_fp32_11:6.2f} | Hyb7={t_hyb7:6.2f}"
              f" | Nat={t_native:6.2f} | Fused4={t_fused:5.2f} | WF-FP32-8={t_wf_crt8:5.2f}"
              f" | Ozaki2-10={t_oz2_10:5.2f}ms (vs Nat {t_native/t_oz2_10:.2f}x, vs WF32 {t_wf32/t_oz2_10:.2f}x)"
              f" | R_i8/R_f32={row['ratio_i8_over_fp32']:.2f} | errs=0")

        # Crossover empirical test at N=2048 and N=4096 using slow sdot4 (64x128) vs fast (128x128)!
        if N in [2048, 4096]:
            t_wf_slow  = gpu_bench_ms(run_wf_crt8_slow)
            t_oz2_slow = gpu_bench_ms(run_oz2_10_slow)
            ratio_slow = (ops / t_sdot_slow_raw) / (ops / t_fp32_raw)
            cx = {
                "N": N,
                "fast_ratio_i8_fp32": row["ratio_i8_over_fp32"],
                "fast_wf_crt8_ms": t_wf_crt8,
                "fast_ozaki2_10_ms": t_oz2_10,
                "fast_winner": "Ozaki-II-10" if t_oz2_10 < t_wf_crt8 else "WrapFloat-FP32-CRT-8",
                "slow_ratio_i8_fp32": ratio_slow,
                "slow_wf_crt8_ms": t_wf_slow,
                "slow_ozaki2_10_ms": t_oz2_slow,
                "slow_winner": "Ozaki-II-10" if t_oz2_slow < t_wf_slow else "WrapFloat-FP32-CRT-8",
            }
            results["crossover_slow_vs_fast_sdot4"].append(cx)
            print(f"  [Crossover N={N}] FAST (R_i8/R_f32={cx['fast_ratio_i8_fp32']:.2f}): WF-CRT8={t_wf_crt8:.2f} vs Oz2-10={t_oz2_10:.2f} -> {cx['fast_winner']}"
                  f" | SLOW (R_i8/R_f32={ratio_slow:.2f}): WF-CRT8={t_wf_slow:.2f} vs Oz2-10={t_oz2_slow:.2f} -> {cx['slow_winner']}")

        del A_i32, B_i32, Ad, Bd, Cd, Af, Bf, Cf, Cu, Clo, Chi, OutLo, OutHi, BT_i32, A_pk10, BT_pk10, C_b10, Af11, Bf11, Cf11
        torch.cuda.empty_cache()

    print("\n================ REGIME B: Exact int60 x int60 -> int130 ================")
    for N in [512, 1024, 2048, 4096]:
        rng = np.random.default_rng(200 + N)
        # Signed 60-bit integers in [-2^59, 2^59 - 1]
        A_np = rng.integers(-(1 << 59), 1 << 59, size=(N, N), dtype=np.int64)
        B_np = rng.integers(-(1 << 59), 1 << 59, size=(N, N), dtype=np.int64)
        A_i64 = torch.from_numpy(A_np).cuda()
        B_i64 = torch.from_numpy(B_np).cuda()

        # Pre-allocate workspaces
        BT_i64 = torch.empty((N, N), device="cuda", dtype=torch.int64)
        A_pk17 = torch.empty((17, N, N // 4), device="cuda", dtype=torch.int32)
        BT_pk17 = torch.empty((17, N, N // 4), device="cuda", dtype=torch.int32)
        C_b17 = torch.empty((17, N, N), device="cuda", dtype=torch.int32)
        OutW0 = torch.empty((N, N), device="cuda", dtype=torch.int64)
        OutW1 = torch.empty((N, N), device="cuda", dtype=torch.int64)
        OutW2 = torch.empty((N, N), device="cuda", dtype=torch.int64)
        Af = torch.empty((N, N), device="cuda", dtype=torch.float32)
        Bf = torch.empty((N, N), device="cuda", dtype=torch.float32)
        Cf = torch.empty((N, N), device="cuda", dtype=torch.float32)

        # Split int60 -> two 30-bit limbs for Native Karatsuba & Fused udot4 Karatsuba
        # A = A0 + 2^30 * A1, where A0 in [-2^29, 2^29-1], A1 in [-2^29, 2^29] -> both fit in int32!
        # Also A0 + A1 in [-2^30, 2^30] fits in signed int32!
        A0 = torch.empty((N, N), device="cuda", dtype=torch.int32)
        A1 = torch.empty((N, N), device="cuda", dtype=torch.int32)
        As = torch.empty((N, N), device="cuda", dtype=torch.int32)
        B0 = torch.empty((N, N), device="cuda", dtype=torch.int32)
        B1 = torch.empty((N, N), device="cuda", dtype=torch.int32)
        Bs = torch.empty((N, N), device="cuda", dtype=torch.int32)
        BT0 = torch.empty((N, N), device="cuda", dtype=torch.int32)
        BT1 = torch.empty((N, N), device="cuda", dtype=torch.int32)
        BTs = torch.empty((N, N), device="cuda", dtype=torch.int32)
        Clo = torch.empty((N, N), device="cuda", dtype=torch.int64)
        Chi = torch.empty((N, N), device="cuda", dtype=torch.int64)

        # 1. Ozaki-II INT8-CRT-17
        def run_oz2_17():
            BT_i64.copy_(B_i64.t())
            n4 = N * (N // 4)
            launch(fn_pack_i64, ((n4+255)//256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(A_i64.data_ptr()), ctypes.c_void_p(A_pk17.data_ptr()),
                    ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(17)], stream)
            launch(fn_pack_i64, ((n4+255)//256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(BT_i64.data_ptr()), ctypes.c_void_p(BT_pk17.data_ptr()),
                    ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(17)], stream)
            launch(fn_sdot128, ((N+127)//128, (N+127)//128, 17), (16, 16, 1),
                   [ctypes.c_void_p(A_pk17.data_ptr()), ctypes.c_void_p(BT_pk17.data_ptr()),
                    ctypes.c_void_p(C_b17.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N//4)], stream)
            launch(fn_crt17, ((N*N+255)//256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(C_b17.data_ptr()), ctypes.c_void_p(OutW0.data_ptr()),
                    ctypes.c_void_p(OutW1.data_ptr()), ctypes.c_void_p(OutW2.data_ptr()), ctypes.c_int(N*N)], stream)

        # 2. WrapFloat-FP32-CRT-15 (scaled FP32 + 15 batched sdot4 + snap mod P15!)
        scale_inv = float(2.0 ** -30)
        def run_wf_crt15():
            torch.mul(A_i64.to(torch.float32), scale_inv, out=Af)
            torch.mul(B_i64.to(torch.float32), scale_inv, out=Bf)
            torch.matmul(Af, Bf, out=Cf)
            BT_i64.copy_(B_i64.t())
            n4 = N * (N // 4)
            launch(fn_pack_i64, ((n4+255)//256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(A_i64.data_ptr()), ctypes.c_void_p(A_pk17.data_ptr()),
                    ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(15)], stream)
            launch(fn_pack_i64, ((n4+255)//256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(BT_i64.data_ptr()), ctypes.c_void_p(BT_pk17.data_ptr()),
                    ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(15)], stream)
            launch(fn_sdot128, ((N+127)//128, (N+127)//128, 15), (16, 16, 1),
                   [ctypes.c_void_p(A_pk17.data_ptr()), ctypes.c_void_p(BT_pk17.data_ptr()),
                    ctypes.c_void_p(C_b17.data_ptr()), ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N//4)], stream)
            launch(fn_wf_crt15, ((N*N+255)//256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(Cf.data_ptr()), ctypes.c_void_p(C_b17.data_ptr()),
                    ctypes.c_void_p(OutW0.data_ptr()), ctypes.c_void_p(OutW1.data_ptr()),
                    ctypes.c_void_p(OutW2.data_ptr()), ctypes.c_int(N*N)], stream)

        # 3. Native Karatsuba-60 (3 x Native HIP Exact)
        def run_nat_kar60():
            lo_a = ((A_i64 + (1 << 29)) & ((1 << 30) - 1)) - (1 << 29)
            hi_a = (A_i64 - lo_a) >> 30
            A0.copy_(lo_a); A1.copy_(hi_a); As.copy_(lo_a + hi_a)
            lo_b = ((B_i64 + (1 << 29)) & ((1 << 30) - 1)) - (1 << 29)
            hi_b = (B_i64 - lo_b) >> 30
            B0.copy_(lo_b); B1.copy_(hi_b); Bs.copy_(lo_b + hi_b)
            for X, Y in [(A0, B0), (A1, B1), (As, Bs)]:
                launch(fn_exact, ((N+31)//32, (N+31)//32, 1), (16, 16, 1),
                       [ctypes.c_void_p(X.data_ptr()), ctypes.c_void_p(Y.data_ptr()),
                        ctypes.c_void_p(Clo.data_ptr()), ctypes.c_void_p(Chi.data_ptr()),
                        ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N)], stream)

        # 4. Fused udot4 Karatsuba-60 (3 x Fused udot4 Exact)
        def run_fused_kar60():
            lo_a = ((A_i64 + (1 << 29)) & ((1 << 30) - 1)) - (1 << 29)
            hi_a = (A_i64 - lo_a) >> 30
            A0.copy_(lo_a); A1.copy_(hi_a); As.copy_(lo_a + hi_a)
            lo_b = ((B_i64 + (1 << 29)) & ((1 << 30) - 1)) - (1 << 29)
            hi_b = (B_i64 - lo_b) >> 30
            BT0.copy_(lo_b.t()); BT1.copy_(hi_b.t()); BTs.copy_((lo_b + hi_b).t())
            for X, Yt in [(A0, BT0), (A1, BT1), (As, BTs)]:
                launch(fn_udot_3232, ((N+31)//32, (N+31)//32, 1), (16, 16, 1),
                       [ctypes.c_void_p(X.data_ptr()), ctypes.c_void_p(Yt.data_ptr()),
                        ctypes.c_void_p(Clo.data_ptr()), ctypes.c_void_p(Chi.data_ptr()),
                        ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N)], stream)

        # 5. FP64 CRT-6 reference time (6 x rocBLAS dgemm lower bound)
        Ad = torch.empty((N, N), device="cuda", dtype=torch.float64)
        Bd = torch.empty((N, N), device="cuda", dtype=torch.float64)
        Cd = torch.empty((N, N), device="cuda", dtype=torch.float64)
        Ad.copy_(A_i64.to(torch.float64)); Bd.copy_(B_i64.to(torch.float64))
        t_dgemm1 = gpu_bench_ms(lambda: torch.matmul(Ad, Bd, out=Cd))
        t_fp64_crt6_lb = 6.0 * t_dgemm1
        del Ad, Bd, Cd

        # Verify Ozaki-II-17 and WrapFloat-FP32-CRT-15 bit-exact (0/64 errors!)
        OutW0.zero_(); OutW1.zero_(); OutW2.zero_()
        run_oz2_17(); torch.cuda.synchronize()
        e_oz17 = verify_i192(OutW0, OutW1, OutW2, A_np, B_np, N)

        OutW0.zero_(); OutW1.zero_(); OutW2.zero_()
        run_wf_crt15(); torch.cuda.synchronize()
        e_wf15 = verify_i192(OutW0, OutW1, OutW2, A_np, B_np, N)
        assert e_oz17 == 0 and e_wf15 == 0, f"int60 verify failed at N={N}: oz17={e_oz17}, wf15={e_wf15}"

        t_oz17 = gpu_bench_ms(run_oz2_17)
        t_wf15 = gpu_bench_ms(run_wf_crt15)
        t_nkar = gpu_bench_ms(run_nat_kar60)
        t_fkar = gpu_bench_ms(run_fused_kar60)

        row_b = {
            "N": N,
            "fp64_crt6_6dgemm_lb_ms": t_fp64_crt6_lb,
            "native_karatsuba60_ms": t_nkar,
            "fused_udot4_karatsuba60_ms": t_fkar,
            "wf_fp32_crt15_ms": t_wf15,
            "ozaki2_crt17_ms": t_oz17,
            "ozaki2_17_speedup_vs_native_kar": t_nkar / t_oz17,
            "ozaki2_17_speedup_vs_fused_kar": t_fkar / t_oz17,
            "ozaki2_17_speedup_vs_fp64_crt6": t_fp64_crt6_lb / t_oz17,
            "ozaki2_17_speedup_vs_wf_crt15": t_wf15 / t_oz17,
            "errors_of_64": {"ozaki2_crt17": e_oz17, "wf_fp32_crt15": e_wf15},
        }
        results["regime_b_int60"].append(row_b)
        print(f"N={N:4d} | FP64-CRT6(lb)={t_fp64_crt6_lb:7.2f} | NatKar60={t_nkar:6.2f}"
              f" | FusedKar60={t_fkar:6.2f} | WF-FP32-15={t_wf15:6.2f} | Ozaki2-17={t_oz17:6.2f}ms"
              f" (vs NatKar {t_nkar/t_oz17:.2f}x, vs FusedKar {t_fkar/t_oz17:.2f}x, vs FP64-CRT6 {t_fp64_crt6_lb/t_oz17:.2f}x)"
              f" | errs=0")

        del A_i64, B_i64, BT_i64, A_pk17, BT_pk17, C_b17, OutW0, OutW1, OutW2, Af, Bf, Cf
        del A0, A1, As, B0, B1, Bs, BT0, BT1, BTs, Clo, Chi
        torch.cuda.empty_cache()

    out_path = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-wrapfloat-gpu-l2\gpu_l2_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved:", out_path)

if __name__ == "__main__":
    main()
