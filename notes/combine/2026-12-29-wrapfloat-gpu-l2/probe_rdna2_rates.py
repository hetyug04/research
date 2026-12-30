# probe_rdna2_rates.py
# Measure raw compute throughput of ALL candidate primitives on AMD RX 6750 XT (gfx1031):
#   1. rocBLAS FP64 (dgemm)
#   2. rocBLAS FP32 (sgemm)
#   3. rocBLAS FP16 (hgemm)
#   4. torch._int_mm (rocBLAS int8 -> int32, if supported on ROCm/gfx1031)
#   5. HIPRTC tiled int8 -> int32 using __builtin_amdgcn_sdot4 (v_dot4_i32_i8)
#   6. HIPRTC tiled uint8 -> uint32 using __builtin_amdgcn_udot4 (v_dot4_u32_u8)
#   7. HIPRTC tiled uint24 -> uint32 using __builtin_amdgcn_mul_u24 / v_mad_u32_u24
#   8. HIPRTC tiled uint32 (from L1) & Native HIP exact int32->int128 (from L1)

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

HIP_PROBE_SRC = r"""
extern "C" {

// 64x64 output tile, 16x16 threads (4x4 register tile), BK=64 (16 uint32 packed 4xint8!)
// A is M x (K/4) of packed int32 (4 consecutive signed int8 along K)
// B is N x (K/4) of packed int32 (transposed B^T so 4 consecutive signed int8 along K!)
__global__ void gemm_sdot4_tiled(const int* __restrict__ A_pk,
                                 const int* __restrict__ BT_pk,
                                 int* __restrict__ C,
                                 int M, int N, int K4) {
    constexpr int BM = 64, BN = 64, BK4 = 16; // BK = 64 int8 elements
    __shared__ int As[BK4][BM + 1];
    __shared__ int Bs[BK4][BN + 1];

    int tx = threadIdx.x; // 0..15
    int ty = threadIdx.y; // 0..15
    int tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    int acc[4][4] = {0};

    for (int k0 = 0; k0 < K4; k0 += BK4) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 4; // 0..63
            int c = idx & 15; // 0..15
            int gr = block_row + r;
            int gc = k0 + c;
            As[c][r] = (gr < M && gc < K4) ? A_pk[(size_t)gr * K4 + gc] : 0;
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 4; // 0..63 (col of B = row of BT)
            int c = idx & 15; // 0..15 (k4)
            int gr = block_col + r;
            int gc = k0 + c;
            Bs[c][r] = (gr < N && gc < K4) ? BT_pk[(size_t)gr * K4 + gc] : 0;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK4; ++kk) {
            int a_reg[4], b_reg[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a_reg[i] = As[kk][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b_reg[j] = Bs[kk][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = __builtin_amdgcn_sdot4(a_reg[i], b_reg[j], acc[i][j], false);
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

// Same kernel with 128x128 tile (8x8 register tile per thread, 16x16 threads) for higher compute/LDS ratio!
__global__ void gemm_sdot4_128x128(const int* __restrict__ A_pk,
                                   const int* __restrict__ BT_pk,
                                   int* __restrict__ C,
                                   int M, int N, int K4) {
    constexpr int BM = 128, BN = 128, BK4 = 8; // BK = 32 int8 elements
    __shared__ int As[BK4][BM + 1];
    __shared__ int Bs[BK4][BN + 1];

    int tx = threadIdx.x; // 0..15
    int ty = threadIdx.y; // 0..15
    int tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    int acc[8][8] = {0};

    for (int k0 = 0; k0 < K4; k0 += BK4) {
        // 128 * 8 = 1024 ints / 256 threads = 4 ints/thread
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 3; // 0..127
            int c = idx & 7;  // 0..7
            int gr = block_row + r;
            int gc = k0 + c;
            As[c][r] = (gr < M && gc < K4) ? A_pk[(size_t)gr * K4 + gc] : 0;
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 256;
            int r = idx >> 3; // 0..127
            int c = idx & 7;  // 0..7
            int gr = block_col + r;
            int gc = k0 + c;
            Bs[c][r] = (gr < N && gc < K4) ? BT_pk[(size_t)gr * K4 + gc] : 0;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK4; ++kk) {
            int a_reg[8], b_reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) a_reg[i] = As[kk][ty * 8 + i];
            #pragma unroll
            for (int j = 0; j < 8; ++j) b_reg[j] = Bs[kk][tx * 8 + j];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = __builtin_amdgcn_sdot4(a_reg[i], b_reg[j], acc[i][j], false);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gr = block_row + ty * 8 + i;
        if (gr < M) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int gc = block_col + tx * 8 + j;
                if (gc < N) C[(size_t)gr * N + gc] = acc[i][j];
            }
        }
    }
}

// 64x64 tiled uint24 GEMM using __mul24 (v_mad_u32_u24)
__global__ void gemm_u24_tiled(const unsigned int* __restrict__ A,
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
            unsigned int a_reg[4], b_reg[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a_reg[i] = As[kk][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b_reg[j] = Bs[kk][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] += __umul24(a_reg[i], b_reg[j]);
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

} // extern "C"
"""

def compile_hip(src: str):
    prog = ctypes.c_void_p()
    err = hiprtc.hiprtcCreateProgram(ctypes.byref(prog), src.encode(), b"probe.hip", 0, None, None)
    assert err == 0, f"create failed: {err}"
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
    mod = compile_hip(HIP_PROBE_SRC)
    fn_sdot64 = get_fn(mod, b"gemm_sdot4_tiled")
    fn_sdot128 = get_fn(mod, b"gemm_sdot4_128x128")
    fn_u24 = get_fn(mod, b"gemm_u24_tiled")
    stream = torch.cuda.current_stream().cuda_stream

    print("GPU:", torch.cuda.get_device_name(0))
    # Clock warmup
    _w = torch.randn((2048, 2048), device="cuda", dtype=torch.float32)
    for _ in range(10):
        _ = _w @ _w
    torch.cuda.synchronize()
    del _w

    out = {"gpu": torch.cuda.get_device_name(0), "sizes": []}
    for N in [1024, 2048, 4096]:
        ops = 2.0 * (N ** 3) / 1e9  # GOPS -> /ms = TOPS
        Af64 = torch.randn((N, N), device="cuda", dtype=torch.float64)
        Bf64 = torch.randn((N, N), device="cuda", dtype=torch.float64)
        Cf64 = torch.empty((N, N), device="cuda", dtype=torch.float64)
        t_f64 = bench(lambda: torch.matmul(Af64, Bf64, out=Cf64))
        del Af64, Bf64, Cf64

        Af32 = torch.randn((N, N), device="cuda", dtype=torch.float32)
        Bf32 = torch.randn((N, N), device="cuda", dtype=torch.float32)
        Cf32 = torch.empty((N, N), device="cuda", dtype=torch.float32)
        t_f32 = bench(lambda: torch.matmul(Af32, Bf32, out=Cf32))
        del Af32, Bf32, Cf32

        Af16 = torch.randn((N, N), device="cuda", dtype=torch.float16)
        Bf16 = torch.randn((N, N), device="cuda", dtype=torch.float16)
        Cf16 = torch.empty((N, N), device="cuda", dtype=torch.float16)
        t_f16 = bench(lambda: torch.matmul(Af16, Bf16, out=Cf16))
        del Af16, Bf16, Cf16

        # Test torch._int_mm
        Ai8 = torch.randint(-64, 64, (N, N), device="cuda", dtype=torch.int8)
        Bi8 = torch.randint(-64, 64, (N, N), device="cuda", dtype=torch.int8)
        t_int_mm = None
        try:
            _c = torch._int_mm(Ai8, Bi8)
            torch.cuda.synchronize()
            t_int_mm = bench(lambda: torch._int_mm(Ai8, Bi8))
        except Exception as e:
            print(f"torch._int_mm not supported: {e}")

        # Verify + bench HIP sdot4 kernels
        A_pk = Ai8.view(torch.int32).contiguous()
        BT_pk = Bi8.t().contiguous().view(torch.int32).contiguous()
        Ci32 = torch.empty((N, N), device="cuda", dtype=torch.int32)

        def run_k(fn, bm, bn, k_arg):
            a_p = ctypes.c_void_p(A_pk.data_ptr())
            b_p = ctypes.c_void_p(BT_pk.data_ptr())
            c_p = ctypes.c_void_p(Ci32.data_ptr())
            mc, nc, kc = ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(k_arg)
            args = (ctypes.c_void_p * 6)(
                ctypes.addressof(a_p), ctypes.addressof(b_p), ctypes.addressof(c_p),
                ctypes.addressof(mc), ctypes.addressof(nc), ctypes.addressof(kc)
            )
            assert hip.hipModuleLaunchKernel(fn, (N + bn - 1) // bn, (N + bm - 1) // bm, 1,
                                             16, 16, 1, 0, ctypes.c_void_p(stream), args, None) == 0

        # Quick exactness check of sdot4_128x128 on N=1024
        if N == 1024:
            run_k(fn_sdot128, 128, 128, N // 4)
            torch.cuda.synchronize()
            ref = (Ai8.to(torch.float64) @ Bi8.to(torch.float64)).to(torch.int64)
            err = (Ci32.to(torch.int64) - ref).abs().max().item()
            print(f"  sdot4_128x128 max error vs exact = {err}")

        t_sdot64 = bench(lambda: run_k(fn_sdot64, 64, 64, N // 4))
        t_sdot128 = bench(lambda: run_k(fn_sdot128, 128, 128, N // 4))

        # Bench u24
        Au = torch.randint(0, 1000, (N, N), device="cuda", dtype=torch.int32)
        Bu = torch.randint(0, 1000, (N, N), device="cuda", dtype=torch.int32)
        Cu = torch.empty((N, N), device="cuda", dtype=torch.int32)
        def run_u24():
            a_p = ctypes.c_void_p(Au.data_ptr())
            b_p = ctypes.c_void_p(Bu.data_ptr())
            c_p = ctypes.c_void_p(Cu.data_ptr())
            mc, nc, kc = ctypes.c_int(N), ctypes.c_int(N), ctypes.c_int(N)
            args = (ctypes.c_void_p * 6)(
                ctypes.addressof(a_p), ctypes.addressof(b_p), ctypes.addressof(c_p),
                ctypes.addressof(mc), ctypes.addressof(nc), ctypes.addressof(kc)
            )
            assert hip.hipModuleLaunchKernel(fn_u24, (N + 63) // 64, (N + 63) // 64, 1,
                                             16, 16, 1, 0, ctypes.c_void_p(stream), args, None) == 0
        t_u24 = bench(run_u24)

        row = {
            "N": N,
            "fp64_ms": t_f64, "fp64_tflops": ops / t_f64,
            "fp32_ms": t_f32, "fp32_tflops": ops / t_f32,
            "fp16_ms": t_f16, "fp16_tflops": ops / t_f16,
            "torch_int_mm_ms": t_int_mm, "torch_int_mm_tops": (ops / t_int_mm) if t_int_mm else None,
            "hip_sdot4_64_ms": t_sdot64, "hip_sdot4_64_tops": ops / t_sdot64,
            "hip_sdot4_128_ms": t_sdot128, "hip_sdot4_128_tops": ops / t_sdot128,
            "hip_u24_64_ms": t_u24, "hip_u24_64_tops": ops / t_u24,
        }
        out["sizes"].append(row)
        print(f"N={N:4d} | fp64={ops/t_f64:5.2f} TF ({t_f64:6.2f}ms)"
              f" | fp32={ops/t_f32:5.2f} TF ({t_f32:5.2f}ms)"
              f" | fp16={ops/t_f16:5.2f} TF ({t_f16:5.2f}ms)"
              f" | sdot64={ops/t_sdot64:5.2f} TOPS ({t_sdot64:5.2f}ms)"
              f" | sdot128={ops/t_sdot128:5.2f} TOPS ({t_sdot128:5.2f}ms)"
              f" | u24={ops/t_u24:5.2f} TOPS ({t_u24:5.2f}ms)"
              + (f" | _int_mm={ops/t_int_mm:5.2f} TOPS ({t_int_mm:5.2f}ms)" if t_int_mm else ""))

    path = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-wrapfloat-gpu-l2\rdna2_rates.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("Saved:", path)

if __name__ == "__main__":
    main()
