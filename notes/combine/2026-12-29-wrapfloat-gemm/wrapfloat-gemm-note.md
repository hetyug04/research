---
date: 2026-12-29
operation: WrapFloat exact wide-integer GEMM (parallel wraparound uint32/uint64 GEMM + unsplit FP64 dgemm + centered congruence snap, plus Karatsuba multi-GEMM extension for int60 -> int130)
constraints: Bit-exact wide integer matrix products C = A*B on real x86-64 AVX2+FMA3 CPU (i7-12700K, OpenBLAS 0.3.28) and consumer GPU (AMD RX 6750 XT, rocBLAS + HIPRTC); pre-allocated workspaces; apples-to-apples against hand-tuned AVX2/HIP native exact integer GEMM, FP64 Karatsuba, Pure FP64 CRT, and Hybrid CRT controls
borrowed_from: Vernier/interferometric phase unwrapping & 2-adic/Archimedean strong approximation (combining an exact modulo-2^w 2-adic residue with an approximate real/FP64 valuation via 1D nearest-coset snapping; scalar cousin: Shoup/Harvey floating-point quotient + mod-2^64 reduction)
applied_to: Exact wide-integer GEMM (int32 x int32 -> int74, int48 x int48 -> int106, int60 x int60 -> int130)
break_point: (1) Numerical: silent ±2^w wrap failure when FP64 rounding error |e_ij| >= 2^(w-1) — measured at b=38 (all_positive) / b=40 (random_signed, catastrophic_cancel) for K=1024 on WrapFloat-32, b=54 (all_positive) on WrapFloat-64, and K=4096 (exact coherent-rounding adversary, theory sqrt(3)*2048 ≈ 3547) on sequential FMA int32; fixed for arbitrary K via O(MK+KN) Cauchy-Schwarz certificate + K-chunking (K_blk=2048). (2) Hardware: loses whenever native exact integer throughput exceeds the harmonic threshold R_exact > (R_fp64 * R_u32)/(R_fp64 + R_u32) — confirmed on AMD RX 6750 XT (1/16-rate FP64) where Native HIP exact int32->int128 beats WrapFloat-32 by 2.16x–2.19x, and on CPU for tiny N <= 256 due to cast/thread-pool overhead.
status: worked
---

# WrapFloat: Exact Wide-Integer GEMM via Parallel Error Cancellation

## 1. Anchor & Residual Shape
Exact integer GEMM $C = AB$ for signed `int32` ($|A_{ik}|, |B_{kj}| \le 2^{31}$) produces outputs up to $K \cdot 2^{62}$ (74 bits at $K=1024$), overflowing both `int64` (63 bits) and IEEE-754 `double` (53-bit significand).

- **Residual of unsplit FP64 `dgemm`** (`cpu_results.json`, `N=1024`, random `int32`): **1,048,552 / 1,048,576 entries (99.998%) are inexact**, with max absolute error up to `1.72e19` (rounding destroys the bottom ~17–21 LSBs). Under catastrophic cancellation where true $C_{ij} \equiv 0$, FP64 produces non-zero noise up to `5.24e5` on 820/1024 entries (`b=32, K=1024`).
- **Residual of hardware `uint32` GEMM**: exact modulo $2^{32}$ (0 LSB error), but destroys all bits $\ge 32$.
- **Strongest cheap in-field fixes** tested under identical thread counts and pre-allocated workspaces:
  1. **Pure FP64 2-limb Karatsuba** (`3× OpenBLAS dgemm` on balanced 16-bit limbs; exact up to $K \le 2^{20}$).
  2. **Pure FP64 CRT** (FFLAS-FFPACK / Ozaki-II style: `4× dgemm` for `int32`, `5× dgemm` for `int48`, `6× dgemm` for `int60` using 22-bit primes).
  3. **Hand-tuned AVX2 / HIP Native Exact `int32 → int128`** (unsigned-offset `a^0x80000000`, `vpmuludq`/64-bit mul split into carry-free `lo32`/`hi32` `uint64` accumulators, plus a 7-step batched signed `vpmuldq` `6×8` kernel for 30/31-bit Karatsuba limbs on `int60`).
  4. **Matched-complexity Hybrid CRT control** (`1 u32 + 2 dgemm` for `int32`; `1 u64 + 3 dgemm` for `int60` — zero FP64 rounding risk).

## 2. Borrowed Operator: Centered Congruence Snap
Combining the exact 2-adic residue $R_{ij} = C_{ij} \bmod 2^w$ ($w \in \{32, 64\}$) with the approximate Archimedean valuation $\hat{C}_{ij} = \text{dgemm}(A, B)_{ij} = C_{ij} + e_{ij}$ requires zero floating-point subtraction:

```cpp
__int128 c_tilde = double_to_int128_round(c_fp64);   // exact IEEE-754 mantissa unpack
int32_t  delta   = (int32_t)(r_u32 - (uint32_t)c_tilde); // centered diff in [-2^31, 2^31-1]
__int128 c_exact = c_tilde + (__int128)delta;
```

This recovers $C_{ij}$ **bit-exactly iff** $-2^{w-1} \le C_{ij} - \tilde{C}_{ij} \le 2^{w-1} - 1$ (guaranteed when $|e_{ij}| < 2^{w-1}$).

- **Multi-GEMM extension (`int60 × int60 → int130`)**: A single `(uint32, FP64)` or `(uint64, FP64)` pair cannot cover 130 bits (fundamental capacity $\le w + 52$ bits). Splitting `int60` into two balanced 30-bit limbs $A = A_0 + 2^{30} A_1$ and running Karatsuba (`3× WrapFloat-32` = `3 dgemm + 3 u32`) recovers exact 130-bit products using bit-shifts instead of `% p` divisions and Garner reconstruction.
- **Zero-cost runtime certification & arbitrary-$K$ fix**: By Jeannerod–Rump (2013) + Cauchy–Schwarz, $|e_{ij}| \le (K-1) 2^{-53} \|A_{i,:}\|_2 \|B_{:,j}\|_2$, checked in $O(MK + KN)$ (`0.68 ms` at `N=1024, T=12`, certifying `bound/2^31 = 0.091 < 1`). For any $K > 2048$ (or uncertified inputs), $K$-chunking (`K_blk = 2048`) accumulates exact `__int128` partial blocks with **zero extra GEMMs**.

## 3. Verified Results

### 3A. Raw Kernel Throughput on Intel Core i7-12700K (`N=1024`, `cpu_results.json`)
| Threads | OpenBLAS `dgemm` | AVX2 `u32` (`6×16`) | AVX2 `u64` (`3×8`) | AVX2 Native Exact `i32→i128` |
|---:|---:|---:|---:|---:|
| 1 | 37.84 ms (56.7 GF/s) | 43.74 ms (49.1 GOPS) | 176.61 ms (12.2 GOPS) | 168.27 ms (12.8 GOPS) |
| 8 | 8.02 ms (267.7 GF/s) | 9.50 ms (226.1 GOPS) | 37.46 ms (57.3 GOPS) | 29.35 ms (73.2 GOPS) |
| 12 | **7.40 ms (290.1 GF/s)** | **7.43 ms (289.0 GOPS)** | 26.61 ms (80.7 GOPS) | 25.44 ms (84.4 GOPS) |

Our hand-tuned AVX2 `uint32` microkernel reaches **99.6% of OpenBLAS `dgemm`** at 12 threads, while native exact `int32→int128` is **3.44× slower** due to 4-lane `vpmuludq` + `lo/hi` carry splitting.

### 3B. CPU End-to-End Benchmarks (Pre-allocated Workspaces, `0` Errors Across All Methods, `cpu_results_v2.json`)

**Regime A: Exact `int32 × int32 → int74` (`T=12` threads, median ms)**
| $N$ | `WrapFloat-32` (seq / par) | Native AVX2 Exact | FP64 Karatsuba (`3d`) | Hybrid CRT (`1u32+2d`) | Pure FP64 CRT (`4d`) | Speedup vs Nat / Kar / CRT4 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.914 / 0.914 | **0.614** | 1.108 | 1.432 | 2.332 | 0.67× / 1.21× / 2.55× |
| 512 | 2.941 / **2.765** | 3.232 | 5.460 | 6.182 | 8.995 | 1.10× / 1.86× / 3.06× |
| 1024 | 16.907 / **16.527** | 20.561 | 27.404 | 29.296 | 41.659 | **1.22× / 1.62× / 2.46×** |
| 2048 | **124.510** / 129.222 | 165.295 | 205.313 | 194.887 | 283.742 | **1.33× / 1.65× / 2.28×** |

*(At `T=8, N=2048`, concurrent `WF32_par = 130.89 ms` beats `WF32_seq = 148.86 ms`, `NatAVX2 = 187.85 ms` (`1.44×`), `Kar3 = 205.78 ms` (`1.57×`), and `CRT4 = 332.46 ms` (`2.54×`).)*

**Regime B: Exact `int60 × int60 → int130` (median ms)**
| Config | `WF-Kar60` (`3d+3u32`) | Batched AVX2 Nat-Kar (`3×`) | Hybrid CRT (`1u64+3d`) | Pure FP64 CRT (`6d`) | `WF-Kar60` vs Nat / HCRT / CRT6 |
|---|---:|---:|---:|---:|---:|
| `T=1, N=512` | **32.057** | 43.379 | 53.772 | 58.817 | **1.35× / 1.68× / 1.83×** |
| `T=8, N=1024` | **50.591** | 64.150 | 62.721 | 72.359 | **1.27× / 1.24× / 1.43×** |
| `T=12, N=256` | 2.575 | **1.879** | 2.610 | 3.722 | 0.73× / 1.01× / 1.45× |
| `T=12, N=1024` | **47.081** | 52.523 | 59.170 | 66.889 | **1.12× / 1.26× / 1.42×** |

**Regime C: Exact `int48 × int48 → int106` (`WrapFloat-64`: `1 dgemm + 1 u64` vs `CRT-5`)**
- `T=12, N=512`: **`5.384 ms`** vs `10.094 ms` (**`1.88×`** faster, `0` errors).
- `T=12, N=1024`: **`34.468 ms`** vs `55.921 ms` (**`1.62×`** faster, `0` errors).

### 3C. Hardware Asymmetry Reversal on Consumer GPU (AMD RX 6750 XT, 1/16-Rate FP64, `gpu_results.json`)
| $N$ | `rocBLAS FP64` | `HIP u32` | `WrapFloat-32` | `FP64 Kar3` (`3d`) | `Native HIP Exact` | `WF32` vs `Kar3` | `Native` vs `WF32` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.356 ms (0.75 TF/s) | 0.159 ms (1.69 TOPS) | 0.571 ms | 1.351 ms | **0.326 ms** (1.24 TOPS) | **2.37×** | **1.75×** |
| 1024 | 2.684 ms (0.80 TF/s) | 0.879 ms (2.44 TOPS) | 3.680 ms | 8.812 ms | **1.684 ms** (1.45 TOPS) | **2.39×** | **2.19×** |
| 2048 | 21.116 ms (0.81 TF/s) | 6.798 ms (2.53 TOPS) | 28.599 ms | 66.775 ms | **13.175 ms** (1.36 TOPS) | **2.33×** | **2.17×** |
| 4096 | 169.279 ms (0.81 TF/s) | 54.179 ms (2.54 TOPS) | 227.250 ms | 520.596 ms | **105.347 ms** (1.37 TOPS) | **2.29×** | **2.16×** |

*(0/64 errors for both `WF32` and `NatHIP` at every size.)*

**Exact Hardware Regime Law**: Ignoring $O(N^2)$ overhead, `WrapFloat-32` is strictly the fastest exact method iff
$$R_{\text{u32}} > \frac{1}{2} R_{\text{fp64}} \qquad \text{AND} \qquad R_{\text{exact}} < \frac{R_{\text{fp64}}\, R_{\text{u32}}}{R_{\text{fp64}} + R_{\text{u32}}}.$$
- **i7-12700K (CPU)**: harmonic threshold $= 144.8\text{ GOPS} > R_{\text{exact}} = 84.4\text{ GOPS}$ $\implies$ **`WrapFloat-32` wins**.
- **RX 6750 XT (1/16 FP64 GPU)**: harmonic threshold $= 0.615\text{ TOPS} < R_{\text{exact}} = 1.366\text{ TOPS}$ $\implies$ **Native HIP exact wins by `2.16×`** (theory predicts `2.22×`).

## 4. Empirical Break Points (`cpu_results.json`, `cpu_results_v2.json`, `adversary_results.json`)
1. **Bit-width sweep (`K=1024`, `WrapFloat-32`)**:
   - `all_positive`: exact through `b=36` (`|e|/2^31 = 0.232`); **breaks at `b=38`** (`365/1024` silent fails, `|e|/2^31 = 3.66`).
   - `random_signed`: exact through `b=38` (`|e|/2^31 = 0.130`); **breaks at `b=40`** (`103/1024` silent fails, `|e|/2^31 = 2.09`).
   - `catastrophic_cancel` ($C_{ij} \equiv 0$): exact through `b=38` (`|e|/2^31 = 1.000`, knife-edge); **breaks at `b=40`** (`830/1024` fails, `|e|/2^31 = 16.0`).
2. **Bit-width sweep (`K=1024`, `WrapFloat-64`)**:
   - `all_positive`: exact through `b=53` (`|e|/2^63 = 0.880`); **breaks at `b=54`** (`345/1024` silent fails, `|e|/2^63 = 3.46`, where `double` input cast loses LSBs).
3. **Exact Coherent-Rounding Adversary (`int32`, `adversary_results.json`)**:
   - Choosing $a_k = 2^{31}-1$ and $b_k \equiv \frac{1}{2}\text{ulp}(s_k) - 1 \pmod{\text{ulp}(s_k)}$ forces every sequential FMA to round strictly UP by $\frac{1}{2}\text{ulp} - 1$, hitting exact $\frac{1}{3}$ of the Jeannerod–Rump bound ($O(K^2)$):
     - `K=2048`: `e/2^31 = 0.3332` (exact)
     - `K=3072`: `e/2^31 = 0.8327` (exact)
     - **`K=4096`: `e/2^31 = 1.3327` → SILENT FAIL** (exact theoretical threshold $\sqrt{3}\cdot 2048 \approx 3547$)
     - `K=16384`: `e/2^31 = 21.3244` → SILENT FAIL
   - **`K`-chunking (`K_blk = 2048`)** restores **`[EXACT]`** across the entire sweep (`K = 512..16384`).

## 5. Simplification & Artifacts
- **Core surviving principle**: You do not need multi-prime CRT or quadratic limb-splitting when your hardware provides fast FP64 + fast modular `uint32`/`uint64` GEMM and slow wide-exact integer MACs. One 2-adic channel + one Archimedean channel + a 3-instruction centered snap + an $O(N^2)$ Cauchy–Schwarz certificate (with `K_blk=2048` chunking) suffices.
- **Saved runnable code & raw outputs** in `C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-wrapfloat-gemm\`:
  - `wrapfloat_bench.cpp` / `cpu_results.json` (raw kernel throughput + initial sweep + `WrapFloat-32` bit-width/cancellation sweep)
  - `wrapfloat_bench_v2.cpp` / `cpu_results_v2.json` (pre-allocated workspaces, concurrent parallel WF32, batched native AVX2 Karatsuba, Cauchy–Schwarz certificate, `WrapFloat-64` break-point sweep)
  - `adversary_test.cpp` / `adversary_results.json` (exact $O(K^2)$ coherent-rounding adversary + `K_blk=2048` chunking proof)
  - `gpu_wrapfloat_bench.py` / `gpu_results.json` (AMD RX 6750 XT clock-warmed rocBLAS + HIPRTC benchmark)
