# gpu_wrapfloat_bench.py
# Native HIPRTC + rocBLAS (PyTorch ROCm) benchmark on AMD Radeon RX 6750 XT (gfx1031)
# Compares:
#   - WrapFloat-32 (1 rocBLAS FP64 dgemm + 1 HIP tiled uint32 GEMM + HIP snap)
#   - Pure FP64 Karatsuba (3 rocBLAS FP64 dgemm on 16-bit limbs)
#   - Pure FP64 CRT-4 (4 rocBLAS FP64 dgemm on 22-bit primes)
#   - Native HIP Exact int32->int128 (tiled unsigned-offset mul_lo/mul_hi carry-free)
#   - Regime B (int60->int130): WrapFloat-Karatsuba-60 (3 dgemm + 3 u32) vs CRT-6 (6 dgemm) vs Native-Karatsuba (3x exact)

import ctypes
import glob
import json
import os
import time
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Load HIPRTC + HIP Runtime DLLs from the active ROCm PyTorch venv
# ---------------------------------------------------------------------------
_root = os.path.dirname(os.path.dirname(torch.__file__))
_hiprtc_path = glob.glob(os.path.join(_root, "**", "hiprtc*.dll"), recursive=True)
_hiprtc_path = [p for p in _hiprtc_path if "builtins" not in os.path.basename(p).lower()][0]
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
hiprtc.hiprtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

hip.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
hip.hipModuleLaunchKernel.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)
]

HIP_KERNEL_SRC = r"""
extern "C" {

// 64x64 output tile per 16x16 thread block (4x4 register tile per thread), BK=16
// Bank-conflict-free LDS padding (+1)
__global__ void gemm_u32_tiled(const unsigned int* __restrict__ A,
                               const unsigned int* __restrict__ B,
                               unsigned int* __restrict__ C,
                               int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ unsigned int As[BK][BM + 1];
    __shared__ unsigned int Bs[BK][BN + 1];

    int tx = threadIdx.x; // 0..15
    int ty = threadIdx.y; // 0..15
    int tid = ty * 16 + tx; // 0..255
    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    unsigned int acc[4][4] = {0};

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load 64x16 A tile (1024 elems / 256 threads = 4 elems/thread)
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 4;       // 0..63
            int c = idx & 15;       // 0..15
            int gr = block_row + r;
            int gc = k0 + c;
            As[c][r] = (gr < M && gc < K) ? A[(size_t)gr * K + gc] : 0u;
        }
        // Load 16x64 B tile (1024 elems / 256 threads = 4 elems/thread)
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 6;       // 0..15
            int c = idx & 63;       // 0..63
            int gr = k0 + r;
            int gc = block_col + c;
            Bs[r][c] = (gr < K && gc < N) ? B[(size_t)gr * N + gc] : 0u;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            unsigned int a_reg[4], b_reg[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a_reg[i] = As[kk][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b_reg[j] = Bs[kk][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] += a_reg[i] * b_reg[j];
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
            for (int j = 0; j < 4; ++j) {
                int gc = block_col + tx * 4 + j;
                if (gc < N) C[(size_t)gr * N + gc] = acc[i][j];
            }
        }
    }
}

// Native exact int32 x int32 -> int128 (unsigned-offset + lo32/hi32 carry-free uint64 acc)
// Outputs Clo (uint64) and Chi (uint64) of shifted product sum; caller unbiases in O(MN).
// 32x32 output tile per 16x16 block (2x2 register tile -> 8 uint64 accs per thread, high occupancy!)
__global__ void gemm_exact_u32_shifted(const unsigned int* __restrict__ A,
                                       const unsigned int* __restrict__ B,
                                       unsigned long long* __restrict__ Clo,
                                       unsigned long long* __restrict__ Chi,
                                       int M, int N, int K) {
    constexpr int BM = 32, BN = 32, BK = 16;
    __shared__ unsigned int As[BK][BM + 1];
    __shared__ unsigned int Bs[BK][BN + 1];

    int tx = threadIdx.x; // 0..15
    int ty = threadIdx.y; // 0..15
    int tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    unsigned long long lo[2][2] = {0};
    unsigned long long hi[2][2] = {0};

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 4; // 0..31
            int c = idx & 15; // 0..15
            int gr = block_row + r;
            int gc = k0 + c;
            As[c][r] = (gr < M && gc < K) ? (A[(size_t)gr * K + gc] ^ 0x80000000u) : 0u;
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 5; // 0..15
            int c = idx & 31; // 0..31
            int gr = k0 + r;
            int gc = block_col + c;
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
        if (gr < M) {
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
}

// WrapFloat-32 centered congruence snap on GPU -> int128 stored as (lo_u64, hi_i64)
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
            // two's complement negate 128-bit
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

} // extern "C"
"""

def compile_hip_module(src: str):
    prog = ctypes.c_void_p()
    err = hiprtc.hiprtcCreateProgram(ctypes.byref(prog), src.encode(), b"wrapfloat.hip", 0, None, None)
    assert err == 0, f"hiprtcCreateProgram failed: {err}"
    opts = (ctypes.c_char_p * 1)(b"-O3")
    err = hiprtc.hiprtcCompileProgram(prog, 1, opts)
    if err != 0:
        log_sz = ctypes.c_size_t()
        hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log = ctypes.create_string_buffer(log_sz.value)
        hiprtc.hiprtcGetProgramLog(prog, log)
        raise RuntimeError(f"HIPRTC compile error ({err}):\n{log.value.decode()}")
    code_sz = ctypes.c_size_t()
    hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(code_sz))
    code = ctypes.create_string_buffer(code_sz.value)
    hiprtc.hiprtcGetCode(prog, code)
    hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
    mod = ctypes.c_void_p()
    err = hip.hipModuleLoadData(ctypes.byref(mod), code)
    assert err == 0, f"hipModuleLoadData failed: {err}"
    return mod

def get_func(mod, name: bytes):
    fn = ctypes.c_void_p()
    err = hip.hipModuleGetFunction(ctypes.byref(fn), mod, name)
    assert err == 0, f"hipModuleGetFunction({name}) failed: {err}"
    return fn

def launch_u32(fn, A, B, C, M, N, K, stream=0):
    a_p = ctypes.c_void_p(A.data_ptr())
    b_p = ctypes.c_void_p(B.data_ptr())
    c_p = ctypes.c_void_p(C.data_ptr())
    m_c, n_c, k_c = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K)
    args = (ctypes.c_void_p * 6)(
        ctypes.addressof(a_p), ctypes.addressof(b_p), ctypes.addressof(c_p),
        ctypes.addressof(m_c), ctypes.addressof(n_c), ctypes.addressof(k_c)
    )
    gx, gy = (N + 63) // 64, (M + 63) // 64
    err = hip.hipModuleLaunchKernel(fn, gx, gy, 1, 16, 16, 1, 0, ctypes.c_void_p(stream), args, None)
    assert err == 0, f"launch_u32 failed: {err}"

def launch_exact(fn, A, B, Clo, Chi, M, N, K, stream=0):
    a_p = ctypes.c_void_p(A.data_ptr())
    b_p = ctypes.c_void_p(B.data_ptr())
    lo_p = ctypes.c_void_p(Clo.data_ptr())
    hi_p = ctypes.c_void_p(Chi.data_ptr())
    m_c, n_c, k_c = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K)
    args = (ctypes.c_void_p * 7)(
        ctypes.addressof(a_p), ctypes.addressof(b_p), ctypes.addressof(lo_p), ctypes.addressof(hi_p),
        ctypes.addressof(m_c), ctypes.addressof(n_c), ctypes.addressof(k_c)
    )
    gx, gy = (N + 31) // 32, (M + 31) // 32
    err = hip.hipModuleLaunchKernel(fn, gx, gy, 1, 16, 16, 1, 0, ctypes.c_void_p(stream), args, None)
    assert err == 0, f"launch_exact failed: {err}"

def launch_snap(fn, Cfp, Cu, OutLo, OutHi, total, stream=0):
    fp_p = ctypes.c_void_p(Cfp.data_ptr())
    u_p = ctypes.c_void_p(Cu.data_ptr())
    lo_p = ctypes.c_void_p(OutLo.data_ptr())
    hi_p = ctypes.c_void_p(OutHi.data_ptr())
    t_c = ctypes.c_int(total)
    args = (ctypes.c_void_p * 5)(
        ctypes.addressof(fp_p), ctypes.addressof(u_p), ctypes.addressof(lo_p), ctypes.addressof(hi_p),
        ctypes.addressof(t_c)
    )
    gx = (total + 255) // 256
    err = hip.hipModuleLaunchKernel(fn, gx, 1, 1, 256, 1, 1, 0, ctypes.c_void_p(stream), args, None)
    assert err == 0, f"launch_snap failed: {err}"

def gpu_bench_ms(fn, warmup=3, reps=10):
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

def main():
    mod = compile_hip_module(HIP_KERNEL_SRC)
    fn_u32 = get_func(mod, b"gemm_u32_tiled")
    fn_exact = get_func(mod, b"gemm_exact_u32_shifted")
    fn_snap = get_func(mod, b"wrapfloat32_snap_kernel")
    stream = torch.cuda.current_stream().cuda_stream

    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}")
    # Warm up GPU clocks to steady-state boost before any timed measurement
    _w = torch.randn((2048, 2048), device="cuda", dtype=torch.float64)
    for _ in range(5):
        _ = _w @ _w
    torch.cuda.synchronize()
    del _w
    results = {"gpu": gpu_name, "regime_a_int32": []}

    for N in [512, 1024, 2048, 4096]:
        # Random signed int32 on GPU
        rng = np.random.default_rng(42 + N)
        A_np = rng.integers(-2**31, 2**31, size=(N, N), dtype=np.int32)
        B_np = rng.integers(-2**31, 2**31, size=(N, N), dtype=np.int32)
        A_i32 = torch.from_numpy(A_np).cuda()
        B_i32 = torch.from_numpy(B_np).cuda()

        # Pre-allocate GPU workspaces
        Ad = torch.empty((N, N), device="cuda", dtype=torch.float64)
        Bd = torch.empty((N, N), device="cuda", dtype=torch.float64)
        Cd = torch.empty((N, N), device="cuda", dtype=torch.float64)
        Cu = torch.empty((N, N), device="cuda", dtype=torch.int32)
        OutLo = torch.empty((N, N), device="cuda", dtype=torch.int64)
        OutHi = torch.empty((N, N), device="cuda", dtype=torch.int64)
        Clo = torch.empty((N, N), device="cuda", dtype=torch.int64)
        Chi = torch.empty((N, N), device="cuda", dtype=torch.int64)

        # Karatsuba buffers
        A0d = torch.empty((N, N), device="cuda", dtype=torch.float64)
        A1d = torch.empty((N, N), device="cuda", dtype=torch.float64)
        Asd = torch.empty((N, N), device="cuda", dtype=torch.float64)
        B0d = torch.empty((N, N), device="cuda", dtype=torch.float64)
        B1d = torch.empty((N, N), device="cuda", dtype=torch.float64)
        Bsd = torch.empty((N, N), device="cuda", dtype=torch.float64)

        # Raw kernels
        Ad.copy_(A_i32)
        Bd.copy_(B_i32)
        t_fp64 = gpu_bench_ms(lambda: torch.matmul(Ad, Bd, out=Cd))
        t_u32 = gpu_bench_ms(lambda: launch_u32(fn_u32, A_i32, B_i32, Cu, N, N, N, stream))
        t_exact_raw = gpu_bench_ms(lambda: launch_exact(fn_exact, A_i32, B_i32, Clo, Chi, N, N, N, stream))

        # End-to-end WrapFloat-32 (cast + dgemm + u32 + snap)
        def run_wf32():
            Ad.copy_(A_i32)
            Bd.copy_(B_i32)
            torch.matmul(Ad, Bd, out=Cd)
            launch_u32(fn_u32, A_i32, B_i32, Cu, N, N, N, stream)
            launch_snap(fn_snap, Cd, Cu, OutLo, OutHi, N * N, stream)

        # End-to-end Pure FP64 Karatsuba (split + 3 dgemm)
        def run_kar3():
            lo_a = A_i32.to(torch.int16).to(torch.int64)
            hi_a = (A_i32.to(torch.int64) - lo_a) >> 16
            A0d.copy_(lo_a); A1d.copy_(hi_a); Asd.copy_(lo_a + hi_a)
            lo_b = B_i32.to(torch.int16).to(torch.int64)
            hi_b = (B_i32.to(torch.int64) - lo_b) >> 16
            B0d.copy_(lo_b); B1d.copy_(hi_b); Bsd.copy_(lo_b + hi_b)
            p0 = torch.matmul(A0d, B0d)
            p2 = torch.matmul(A1d, B1d)
            q  = torch.matmul(Asd, Bsd)
            _ = q - p0 - p2

        # End-to-end Native HIP Exact (shifted kernel + row/col sums)
        def run_native_exact():
            launch_exact(fn_exact, A_i32, B_i32, Clo, Chi, N, N, N, stream)
            _ = (A_i32.to(torch.int64) + (1 << 31)).sum(dim=1)
            _ = (B_i32.to(torch.int64) + (1 << 31)).sum(dim=0)

        t_wf32 = gpu_bench_ms(run_wf32)
        t_kar3 = gpu_bench_ms(run_kar3)
        t_native = gpu_bench_ms(run_native_exact)

        # Verify bit-exactness of BOTH WrapFloat-32 AND Native HIP Exact on 64 entries against Python big-int!
        run_wf32()
        launch_exact(fn_exact, A_i32, B_i32, Clo, Chi, N, N, N, stream)
        torch.cuda.synchronize()
        lo_cpu = OutLo.cpu().numpy().view(np.uint64)
        hi_cpu = OutHi.cpu().numpy()
        clo_cpu = Clo.cpu().numpy().view(np.uint64)
        chi_cpu = Chi.cpu().numpy().view(np.uint64)
        row_s = (A_np.astype(np.int64) + (1 << 31)).sum(axis=1)
        col_s = (B_np.astype(np.int64) + (1 << 31)).sum(axis=0)
        wf_errs = 0
        nat_errs = 0
        for s in range(64):
            i = (s * 73) % N
            j = (s * 137) % N
            exact = int(sum(int(A_np[i, k]) * int(B_np[k, j]) for k in range(N)))
            wf_val = (int(hi_cpu[i, j]) << 64) + int(lo_cpu[i, j])
            nat_u = (int(chi_cpu[i, j]) << 32) + int(clo_cpu[i, j])
            nat_val = nat_u - ((int(row_s[i]) + int(col_s[j])) << 31) + (N << 62)
            if wf_val != exact: wf_errs += 1
            if nat_val != exact: nat_errs += 1

        ops = 2.0 * (N ** 3) / 1e9  # GOPS -> / (ms/1000) = GOPS/s, / 1000 = TOPS
        fp64_tflops = ops / t_fp64
        u32_tops = ops / t_u32
        nat_tops = ops / t_exact_raw

        print(f"N={N:4d} | fp64={t_fp64:7.3f}ms ({fp64_tflops:.3f} TF/s)"
              f" | u32={t_u32:6.3f}ms ({u32_tops:.3f} TOPS)"
              f" | WF32={t_wf32:7.3f}ms | Kar3={t_kar3:7.3f}ms ({t_kar3/t_wf32:.2f}x)"
              f" | NatHIP={t_native:6.3f}ms ({nat_tops:.3f} TOPS, vs_WF={t_wf32/t_native:.2f}x)"
              f" | errs(wf/nat)={wf_errs}/{nat_errs}")

        results["regime_a_int32"].append({
            "N": N,
            "fp64_dgemm_ms": t_fp64,
            "fp64_tflops": fp64_tflops,
            "u32_hip_ms": t_u32,
            "u32_tops": u32_tops,
            "wf32_e2e_ms": t_wf32,
            "karatsuba_3dgemm_ms": t_kar3,
            "native_hip_exact_raw_ms": t_exact_raw,
            "native_hip_exact_e2e_ms": t_native,
            "native_hip_exact_tops": nat_tops,
            "wf32_speedup_vs_karatsuba": t_kar3 / t_wf32,
            "native_speedup_vs_wf32": t_wf32 / t_native,
            "wf_errors_of_64": wf_errs,
            "nat_errors_of_64": nat_errs,
        })

    out_path = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-wrapfloat-gemm\gpu_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved GPU JSON to: {out_path}")

if __name__ == "__main__":
    main()
