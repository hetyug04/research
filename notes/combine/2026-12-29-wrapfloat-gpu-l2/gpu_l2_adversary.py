# gpu_l2_adversary.py
# Adversarial & Break-Point Verification Suite for Level-2 O-001 Repair on AMD RX 6750 XT
# Tests:
#   1. random_signed
#   2. all_max (A_ik = -2^31, B_kj = -2^31 -> C_ij = K * 2^62)
#   3. catastrophic_cancel (true C_ij == 0 exactly via canceling full-range halves)
#   4. coherent_input_quant (A_ik = B_kj = 2^31 - 64 -> max FP32 input rounding error)
#   5. coherent_fma_rounding (exact sequential FP32 FMA adversary forcing O(K^2) drift)
# Across K in [512, 1024, 2048, 4096, 8192, 16384] comparing:
#   - Ozaki-II INT8-CRT-10 (unconditional exact K <= 65536)
#   - Ozaki-II INT8-CRT-9  (breaks on all_max for K >= 512; survives random!)
#   - WrapFloat-FP32-CRT-8 (worst-case exact K <= 4096; breaks on coherent_fma at K=16384!)
#   - WrapFloat-FP32-CRT-7 (survives random at K=4096; breaks on coherent_fma at K=1024!)
#   - Fused 4-byte udot4 Exact (unconditional exact K <= 16384)

import ctypes
import glob
import json
import math
import os
import struct
import numpy as np
import torch

MODS_10 = [256, 255, 253, 251, 247, 241, 239, 233, 229, 227]
MODS_9  = MODS_10[:9]
MODS_8  = MODS_10[:8]
MODS_7  = MODS_10[:7]

def prod_int(mods):
    p = 1
    for m in mods: p *= m
    return p

def crt_reconstruct_py(residues, mods):
    P = prod_int(mods)
    S = 0
    for c, m in zip(residues, mods):
        Q = P // m
        w = pow(Q % m, -1, m)
        S += ((c % m) * w % m) * Q
    S %= P
    return S

def wrapfloat_snap_py(c_fp32_val, R_mod_P, P):
    # Exact IEEE-754 float -> exact integer
    c_tilde = int(round(float(np.float32(c_fp32_val))))
    c_mod = c_tilde % P
    diff = (R_mod_P - c_mod) % P
    if diff > P // 2:
        diff -= P
    return c_tilde + diff

# Load HIPRTC + HIP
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
    ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)
]

ADV_HIP_SRC = r"""
struct __align__(16) i4 { int x, y, z, w; };
__device__ __constant__ unsigned int M10[10] = {256, 255, 253, 251, 247, 241, 239, 233, 229, 227};

__device__ __forceinline__ signed char center_mod_i32(int x, int m) {
    if (m == 256) return (signed char)(x & 0xFF);
    int r = x % m;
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

extern "C" {

__global__ void pack_i32_mod_sdot4(const int* __restrict__ X, int* __restrict__ Out, int R, int K, int M_cnt) {
    int K4 = K >> 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total4 = (size_t)R * K4;
    if (idx >= total4) return;
    i4 v = *reinterpret_cast<const i4*>(X + idx * 4);
    for (int r = 0; r < M_cnt; ++r) {
        int m = (int)M10[r];
        Out[(size_t)r * total4 + idx] = pack4_i8(
            center_mod_i32(v.x, m), center_mod_i32(v.y, m),
            center_mod_i32(v.z, m), center_mod_i32(v.w, m));
    }
}

__global__ void gemm_sdot4_rect(const int* __restrict__ A_pk, const int* __restrict__ BT_pk,
                                int* __restrict__ C, int M, int N, int K4) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.z;
    if (r >= M || c >= N) return;
    const int* a = A_pk + ((size_t)b * M + r) * K4;
    const int* bt = BT_pk + ((size_t)b * N + c) * K4;
    int acc = 0;
    for (int k = 0; k < K4; ++k) {
        acc = __builtin_amdgcn_sdot4(a[k], bt[k], acc, false);
    }
    C[((size_t)b * M + r) * N + c] = acc;
}

// Sequential FP32 FMA dot product on GPU (exact IEEE-754 fmaf, matching worst-case sequential FMA schedule)
__global__ void gemm_fp32_seq_fma(const float* __restrict__ A, const float* __restrict__ B,
                                  float* __restrict__ C, int M, int N, int K) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M || c >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc = fmaf(A[(size_t)r * K + k], B[(size_t)k * N + c], acc);
    }
    C[(size_t)r * N + c] = acc;
}

__global__ void gemm_exact_udot4_rect(const unsigned int* __restrict__ A, const unsigned int* __restrict__ BT,
                                      unsigned long long* __restrict__ OutLo, unsigned long long* __restrict__ OutHi,
                                      int M, int N, int K) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M || c >= N) return;
    unsigned int d[7] = {0,0,0,0,0,0,0};
    const unsigned int* ar = A + (size_t)r * K;
    const unsigned int* br = BT + (size_t)c * K;
    for (int k = 0; k < K; k += 4) {
        unsigned int aw[4], bw[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            aw[t] = ar[k + t] ^ 0x80000000u;
            bw[t] = br[k + t] ^ 0x80000000u;
        }
        unsigned int ap[4], bp[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            ap[p] = ((aw[0] >> (8*p)) & 0xFFu) | (((aw[1] >> (8*p)) & 0xFFu) << 8)
                  | (((aw[2] >> (8*p)) & 0xFFu) << 16) | (((aw[3] >> (8*p)) & 0xFFu) << 24);
            bp[p] = ((bw[0] >> (8*p)) & 0xFFu) | (((bw[1] >> (8*p)) & 0xFFu) << 8)
                  | (((bw[2] >> (8*p)) & 0xFFu) << 16) | (((bw[3] >> (8*p)) & 0xFFu) << 24);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p)
            #pragma unroll
            for (int q = 0; q < 4; ++q)
                d[p + q] = __builtin_amdgcn_udot4(ap[p], bp[q], d[p + q], false);
    }
    unsigned __int128 sum = 0;
    #pragma unroll
    for (int p = 0; p < 7; ++p) sum += ((unsigned __int128)d[p]) << (8 * p);
    OutLo[(size_t)r * N + c] = (unsigned long long)sum;
    OutHi[(size_t)r * N + c] = (unsigned long long)(sum >> 64);
}

} // extern "C"
"""

def compile_hip(src):
    prog = ctypes.c_void_p()
    assert hiprtc.hiprtcCreateProgram(ctypes.byref(prog), src.encode(), b"adv.hip", 0, None, None) == 0
    opts = (ctypes.c_char_p * 1)(b"-O3")
    err = hiprtc.hiprtcCompileProgram(prog, 1, opts)
    if err != 0:
        sz = ctypes.c_size_t()
        hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(sz))
        log = ctypes.create_string_buffer(sz.value)
        hiprtc.hiprtcGetProgramLog(prog, log)
        raise RuntimeError(log.value.decode())
    sz = ctypes.c_size_t()
    hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(sz))
    code = ctypes.create_string_buffer(sz.value)
    hiprtc.hiprtcGetCode(prog, code)
    hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
    mod = ctypes.c_void_p()
    assert hip.hipModuleLoadData(ctypes.byref(mod), code) == 0
    return mod

def get_fn(mod, name):
    fn = ctypes.c_void_p()
    assert hip.hipModuleGetFunction(ctypes.byref(fn), mod, name) == 0
    return fn

def launch(fn, grid, block, arg_objs, stream):
    args = (ctypes.c_void_p * len(arg_objs))(*[ctypes.addressof(a) for a in arg_objs])
    assert hip.hipModuleLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2],
                                     0, ctypes.c_void_p(stream), args, None) == 0

def ulp_f32(x: float) -> float:
    f = np.float32(abs(x))
    if f == 0.0:
        return 0.0
    nxt = np.nextafter(f, np.float32(np.inf))
    return float(nxt) - float(f)

def build_coherent_fma_vectors(K: int):
    # Construct int32 vectors a[0..K-1], b[0..K-1] where a_k = -2^31 (exact in FP32!),
    # and b_k is chosen (exact in FP32, multiple of 256!) so that each sequential FMA
    # acc = fmaf(fl(a_k), fl(b_k), acc) rounds STRICTLY UP by ~(1/2 ulp(acc))!
    # Wait: a_k = -2^31 = -2^31, b_k in [-2^31, 0] -> product p_k = a_k * b_k > 0!
    a = np.full(K, -2**31, dtype=np.int32)
    b = np.empty(K, dtype=np.int32)
    s = np.float32(0.0)
    a0 = np.float32(-2.0**31)
    for k in range(K):
        # We want p_k = (-2^31) * b_k near 2^62 (so b_k near -2^31),
        # specifically such that s + p_k lands just ABOVE a half-ulp midpoint of s + 2^62
        # (so IEEE-754 round-to-nearest-even rounds UP by almost +0.5 ulp!).
        # Candidate base: b_base = -2^31 + 2^23 (so b_k is exact in FP32 and near -2^31)
        s_f = float(s)
        target_sum = s_f + (2.0 ** 62)
        u = ulp_f32(target_sum)
        if u <= 2.0 ** 39:
            # First few steps where ulp is smaller than b_k step 2^39: just use -2^31
            bk = -2**31
        else:
            # Step in product when changing b_k by 256 (1 FP32 ulp of 2^31) is 2^31 * 256 = 2^39.
            # We want (s_f + p_k) mod u = 0.5 * u + small_pos (rounds UP by ~0.5*u!)
            # Choose p_k near 2^62 - u:
            p_base = (2.0 ** 62) - u
            rem = (s_f + p_base) % u
            need = (0.5 * u - rem) % u
            # Add +2^39 (1 FP32 step in b_k) above exact midpoint so it strictly rounds UP!
            p_want = p_base + need + (2.0 ** 39)
            if p_want > (2.0 ** 62):
                p_want -= u
            # Convert p_want = (-2^31) * bk -> bk = -round(p_want / 2^31) aligned to 256
            bk_raw = -int(round(p_want / (2.0 ** 31)))
            bk = max(-2**31, min(-2**30, (bk_raw // 256) * 256))
            # Verify direction: try bk, bk-256, bk+256 to maximize (fl(s + a0*bk) - (s + a0*bk))!
            best_bk = bk
            best_err = -1e100
            for cand in [bk - 512, bk - 256, bk, bk + 256, bk + 512]:
                if cand < -2**31 or cand > 2**31 - 256:
                    continue
                cand_f = np.float32(cand)
                exact_next = s_f + float(a0) * float(cand_f)
                fl_next = float(np.float32(exact_next))
                err = fl_next - exact_next
                if err > best_err:
                    best_err = err
                    best_bk = cand
            bk = best_bk
        b[k] = np.int32(bk)
        s = np.float32(float(s) + float(a0) * float(np.float32(bk)))
    return a, b

def main():
    mod = compile_hip(ADV_HIP_SRC)
    fn_pack  = get_fn(mod, b"pack_i32_mod_sdot4")
    fn_sdot  = get_fn(mod, b"gemm_sdot4_rect")
    fn_seqf  = get_fn(mod, b"gemm_fp32_seq_fma")
    fn_udot  = get_fn(mod, b"gemm_exact_udot4_rect")
    stream = torch.cuda.current_stream().cuda_stream

    P10 = prod_int(MODS_10)
    P9  = prod_int(MODS_9)
    P8  = prod_int(MODS_8)
    P7  = prod_int(MODS_7)

    M_sz, N_sz = 32, 32  # 1024 outputs per adversary, full check on 32 targeted entries!
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "moduli_half_bounds": {
            "P7_half": P7 // 2,
            "P8_half": P8 // 2,
            "P9_half": P9 // 2,
            "P10_half": P10 // 2,
        },
        "tests": []
    }

    for K in [512, 1024, 2048, 4096, 8192, 16384]:
        rng = np.random.default_rng(777 + K)
        # Build all 5 adversarial matrix pairs
        a_coh, b_coh = build_coherent_fma_vectors(K)
        A_coh = np.tile(a_coh[None, :], (M_sz, 1))
        B_coh = np.tile(b_coh[:, None], (1, N_sz))

        half = K // 2
        A_can = rng.integers(-2**31, 2**31, size=(M_sz, K), dtype=np.int32)
        B_can = rng.integers(-2**31, 2**31, size=(K, N_sz), dtype=np.int32)
        A_can[:, half:] = A_can[:, :half]
        B_can[half:, :] = -B_can[:half, :]
        # Avoid -(-2^31) int32 overflow in cancellation pair
        mask_min = (B_can[:half, :] == -2**31)
        B_can[:half, :][mask_min] = -(2**31 - 1)
        B_can[half:, :][mask_min] = +(2**31 - 1)

        cases = [
            ("random_signed", rng.integers(-2**31, 2**31, size=(M_sz, K), dtype=np.int32),
                              rng.integers(-2**31, 2**31, size=(K, N_sz), dtype=np.int32)),
            ("all_max",       np.full((M_sz, K), -2**31, dtype=np.int32),
                              np.full((K, N_sz), -2**31, dtype=np.int32)),
            ("catastrophic_cancel", A_can, B_can),
            ("coherent_input_quant", np.full((M_sz, K), 2**31 - 64, dtype=np.int32),
                                     np.full((K, N_sz), 2**31 - 64, dtype=np.int32)),
            ("coherent_fma_seq", A_coh, B_coh),
        ]

        for name, A_np, B_np in cases:
            A_gpu = torch.from_numpy(A_np).cuda()
            B_gpu = torch.from_numpy(B_np).cuda()
            BT_gpu = B_gpu.t().contiguous()
            Af = A_gpu.to(torch.float32)
            Bf = B_gpu.to(torch.float32)

            # 1. rocBLAS FP32 AND sequential FMA FP32
            C_roc = Af @ Bf
            C_seq = torch.empty((M_sz, N_sz), device="cuda", dtype=torch.float32)
            launch(fn_seqf, ((N_sz+15)//16, (M_sz+15)//16, 1), (16, 16, 1),
                   [ctypes.c_void_p(Af.data_ptr()), ctypes.c_void_p(Bf.data_ptr()),
                    ctypes.c_void_p(C_seq.data_ptr()), ctypes.c_int(M_sz), ctypes.c_int(N_sz), ctypes.c_int(K)], stream)

            # 2. 10-modulus sdot4 residues on GPU
            A_pk = torch.empty((10, M_sz, K // 4), device="cuda", dtype=torch.int32)
            BT_pk = torch.empty((10, N_sz, K // 4), device="cuda", dtype=torch.int32)
            C_b = torch.empty((10, M_sz, N_sz), device="cuda", dtype=torch.int32)
            n4A = M_sz * (K // 4)
            n4B = N_sz * (K // 4)
            launch(fn_pack, ((n4A+255)//256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(A_pk.data_ptr()),
                    ctypes.c_int(M_sz), ctypes.c_int(K), ctypes.c_int(10)], stream)
            launch(fn_pack, ((n4B+255)//256, 1, 1), (256, 1, 1),
                   [ctypes.c_void_p(BT_gpu.data_ptr()), ctypes.c_void_p(BT_pk.data_ptr()),
                    ctypes.c_int(N_sz), ctypes.c_int(K), ctypes.c_int(10)], stream)
            launch(fn_sdot, ((N_sz+15)//16, (M_sz+15)//16, 10), (16, 16, 1),
                   [ctypes.c_void_p(A_pk.data_ptr()), ctypes.c_void_p(BT_pk.data_ptr()),
                    ctypes.c_void_p(C_b.data_ptr()), ctypes.c_int(M_sz), ctypes.c_int(N_sz), ctypes.c_int(K // 4)], stream)

            # 3. Fused 4-byte udot4 exact on GPU
            OutLo = torch.empty((M_sz, N_sz), device="cuda", dtype=torch.int64)
            OutHi = torch.empty((M_sz, N_sz), device="cuda", dtype=torch.int64)
            launch(fn_udot, ((N_sz+15)//16, (M_sz+15)//16, 1), (16, 16, 1),
                   [ctypes.c_void_p(A_gpu.data_ptr()), ctypes.c_void_p(BT_gpu.data_ptr()),
                    ctypes.c_void_p(OutLo.data_ptr()), ctypes.c_void_p(OutHi.data_ptr()),
                    ctypes.c_int(M_sz), ctypes.c_int(N_sz), ctypes.c_int(K)], stream)
            torch.cuda.synchronize()

            C_roc_np = C_roc.cpu().numpy()
            C_seq_np = C_seq.cpu().numpy()
            C_b_np   = C_b.cpu().numpy()
            lo_u     = OutLo.cpu().numpy().view(np.uint64)
            hi_u     = OutHi.cpu().numpy().view(np.uint64)
            row_s    = (A_np.astype(np.int64) + (1 << 31)).sum(axis=1)
            col_s    = (B_np.astype(np.int64) + (1 << 31)).sum(axis=0)

            # Check 16 entries against exact Python big-int
            e_oz10 = e_oz9 = e_udot = 0
            e_wf8_roc = e_wf8_seq = e_wf7_roc = e_wf7_seq = 0
            max_err_roc = 0
            max_err_seq = 0

            for s in range(16):
                i = (s * 7) % M_sz
                j = (s * 11) % N_sz
                exact = sum(int(A_np[i, k]) * int(B_np[k, j]) for k in range(K))
                res10 = [int(C_b_np[r, i, j]) for r in range(10)]

                # Ozaki-II-10 & Ozaki-II-9
                v10 = crt_reconstruct_py(res10, MODS_10)
                if v10 > P10 // 2: v10 -= P10
                if v10 != exact: e_oz10 += 1

                v9 = crt_reconstruct_py(res10[:9], MODS_9)
                if v9 > P9 // 2: v9 -= P9
                if v9 != exact: e_oz9 += 1

                # WrapFloat-FP32-CRT-8 & CRT-7 (using BOTH rocBLAS FP32 and sequential FMA FP32!)
                R8 = crt_reconstruct_py(res10[:8], MODS_8)
                R7 = crt_reconstruct_py(res10[:7], MODS_7)
                c_roc_i = int(round(float(C_roc_np[i, j])))
                c_seq_i = int(round(float(C_seq_np[i, j])))
                max_err_roc = max(max_err_roc, abs(c_roc_i - exact))
                max_err_seq = max(max_err_seq, abs(c_seq_i - exact))

                if wrapfloat_snap_py(C_roc_np[i, j], R8, P8) != exact: e_wf8_roc += 1
                if wrapfloat_snap_py(C_seq_np[i, j], R8, P8) != exact: e_wf8_seq += 1
                if wrapfloat_snap_py(C_roc_np[i, j], R7, P7) != exact: e_wf7_roc += 1
                if wrapfloat_snap_py(C_seq_np[i, j], R7, P7) != exact: e_wf7_seq += 1

                # Fused udot4
                u128 = (int(hi_u[i, j]) << 64) + int(lo_u[i, j])
                v_u = u128 - ((int(row_s[i]) + int(col_s[j])) << 31) + (K << 62)
                if v_u != exact: e_udot += 1

            rec = {
                "K": K, "adversary": name,
                "max_fp32_err_rocblas": max_err_roc,
                "max_fp32_err_seq_fma": max_err_seq,
                "ratio_seq_over_P7_half": max_err_seq / (P7 // 2),
                "ratio_seq_over_P8_half": max_err_seq / (P8 // 2),
                "errs_of_16": {
                    "ozaki2_10": e_oz10,
                    "ozaki2_9": e_oz9,
                    "fused_udot4": e_udot,
                    "wf_fp32_crt8_rocblas": e_wf8_roc,
                    "wf_fp32_crt8_seq_fma": e_wf8_seq,
                    "wf_fp32_crt7_rocblas": e_wf7_roc,
                    "wf_fp32_crt7_seq_fma": e_wf7_seq,
                }
            }
            report["tests"].append(rec)
            print(f"K={K:5d} | {name:20s} | err_seq/P7h={rec['ratio_seq_over_P7_half']:7.3f} err_seq/P8h={rec['ratio_seq_over_P8_half']:6.3f}"
                  f" | errs(oz10/oz9/udot/wf8r/wf8s/wf7r/wf7s)="
                  f"{e_oz10}/{e_oz9}/{e_udot}/{e_wf8_roc}/{e_wf8_seq}/{e_wf7_roc}/{e_wf7_seq}")

    out_path = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-wrapfloat-gpu-l2\gpu_l2_adversary.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
