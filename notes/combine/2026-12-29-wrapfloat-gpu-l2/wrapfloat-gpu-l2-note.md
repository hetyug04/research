---
date: 2026-12-29
operation: Level-2 O-001 repair on FP64-poor consumer GPU — Exact bits-per-cycle crossover law & head-to-head benchmark of WrapFloat-FP32-CRT, Ozaki-II (INT8-CRT via RDNA2 v_dot4_i32_i8), Fused 4-byte udot4 Exact, Pure FP32-CRT-11, and Hybrid u32+FP32-CRT-7
constraints: Bit-exact int32 x int32 -> int74 and int60 x int60 -> int130 on AMD Radeon RX 6750 XT (RDNA2 gfx1031, 1/16-rate FP64, no Tensor Cores, rocBLAS + HIPRTC); pre-allocated workspaces; clock-warmed medians; 0/64 errors vs Python big-int on every size and 0/16 on 5 adversarial distributions up to K=16384
borrowed_from: Residue Number System (RNS) / Chinese Remainder Theorem over hardware INT8 dot-product units (Ozaki Scheme II, Ozaki–Uchino–Imamura 2025) combined with WrapFloat centered congruence snapping modulo composite CRT product P_M < 2^64
applied_to: Repairing O-001 (WrapFloat-32's 2.16x loss to Native HIP Exact on FP64-poor consumer GPUs)
break_point: (1) Pure FP32 + u32 impossibility on RDNA2: FP32-CRT-11 (135.50 ms) and Hybrid u32+FP32-CRT-7 (152.36 ms) both lose to Native HIP Exact (104.86 ms) because R_fp32 = 11.49 TFLOPS < 11 * R_exact = 15.1 TOPS. (2) WrapFloat-FP32-CRT vs Ozaki-II crossover: 24-bit FP32 input quantization caps savings at <= 2 INT8-CRT moduli (<= 23 bits < 3 * 7.91 bits), so WrapFloat-FP32-CRT beats Ozaki-II iff R_i8 / R_fp32 < 2 — verified directly at N=4096 (fast sdot4 R_i8/R_fp32 = 2.74 -> Ozaki-II-10 wins 61.34 vs 66.07 ms; slow sdot4 R_i8/R_fp32 = 1.83 -> flips to WrapFloat-FP32-CRT-8 79.90 vs 83.42 ms). (3) Adversarial break points: WrapFloat-FP32-CRT-7 breaks silently on coherent FP32 FMA rounding at K=1024 (err/P7h = 3.239), WrapFloat-FP32-CRT-8 breaks at K=16384 (err/P8h = 3.578, theory K=8682), Ozaki-II-9 breaks on all_max at K=512 (theory K=340); Ozaki-II-10 has 0 errors across all 5 adversaries through K=16384 (exact through K <= 65536).
status: worked (O-001 repaired 1.71x–3.07x vs Native HIP Exact via Ozaki-II INT8-CRT; WrapFloat-FP32-CRT proven suboptimal whenever R_i8/R_fp32 >= 2)
---

# Level-2 Repair of `O-001`: Exact Wide-Integer GEMM on FP64-Poor Consumer GPUs

## 1. Target Obstruction & Pre-Run Throughput Laws
Level 1 (`O-001`) proved that `WrapFloat-32` (`1 FP64 dgemm + 1 HIP u32`) loses **`2.16×`** to `Native HIP Exact` (`227.3 ms` vs `105.3 ms` at `N=4096`) on the 1/16-rate FP64 **AMD Radeon RX 6750 XT** (`gfx1031`, no Tensor Cores).

Measuring raw RDNA2 compute rates (`rdna2_rates.json`, `N=4096`) exposes the exact hardware hierarchy:
- `rocBLAS FP64`: `0.81 TFLOPS` (`169.25 ms`) — `0.24 guaranteed bits/ms`
- `HIP u32` (`v_mul_lo_u32`): `2.54 TOPS` (`54.18 ms`) — `0.59 bits/ms`
- `HIP u24` (`v_mad_u32_u24`): `4.45 TOPS` (`30.87 ms`) — `0.32 bits/ms` (10-bit CRT)
- `rocBLAS FP32`: `10.86–11.49 TFLOPS` (`11.96–12.66 ms`) — `0.95–1.74 bits/ms`
- `rocBLAS FP16`: `20.35 TFLOPS` (`6.75 ms`) — `≤1.48 bits/ms` (11-bit mantissa; coherent FMA = 0 bits)
- **Custom HIPRTC `v_dot4_i32_i8` (`sdot4_128x128`)**: **`31.46–34.65 TOPS`** (`4.06–4.37 ms/gemm`, 4× FP32 peak; `torch._int_mm` / `hipblasLt` unsupported on `gfx1031`) — **`1.81 bits/ms` unconditionally exact!**

### Pre-Run Impossibility & Crossover Theorems
1. **No pure-FP32 or FP32+`u32` estimator beats `Native HIP Exact` on RDNA2:**
   - Split-FP32 (Ozaki-I) paired with `u32` must keep every slice pair with top bit $\ge 57 - \log_2 K$ exact in FP32 ($b_p + b_q \le 26 - \log_2 K$), forcing $\ge 10$ `sgemm`s + `u32` ($\ge 174\text{ ms}$).
   - Pure FP32-CRT (FFLAS-FFPACK style, 11 pairwise coprime moduli $\le 128$ with $4096 \cdot 64^2 = 2^{24}$ exact in FP32) beats `Native HIP Exact` iff $R_{\text{fp32}} > 11 R_{\text{exact}} = 15.1\text{ TFLOPS}$, which fails on RX 6750 XT (`11.49 TFLOPS`).
   - Hybrid `u32` + FP32-CRT-7 (`1 u32 + 7 sgemm`, coprime with $2^{32}$) takes `54.2 + 7 × 12.0 ≈ 138 ms+`, also losing to `Native HIP Exact`.
2. **`WrapFloat-FP32-CRT` vs `Ozaki-II` (`INT8-CRT`) Crossover Law:**
   - For any integer bit-width $b \ge 24$, rounding inputs to IEEE-754 FP32 (24-bit mantissa) incurs input error $\le 2 K \cdot 2^{2b-25}$, capping `1 × FP32 sgemm` at $\le 23\text{ guaranteed bits} < 3 \times 7.91 = 23.73\text{ bits}$. Thus `1 × FP32 sgemm` can save **at most $\Delta M = 2$ `INT8-CRT` moduli** (proven worst-case exact up to $K \le 4096$ via $P_8 / 2 = 6.871 \times 10^{18} > 4.614 \times 10^{18}$ Jeannerod–Rump bound).
   - Therefore, `WrapFloat-FP32-CRT` (`1 FP32 + (M-2) INT8`) beats pure `Ozaki-II` (`M INT8`) **iff**:
     $$\frac{R_{\text{i8}}}{R_{\text{fp32}}} < 2.$$
   - Note that **INT4 (`v_dot8_i32_i4`) cannot run CRT** for `int32`: the Chebyshev capacity of all pairwise coprime moduli $\le 16$ is $\log_2(16\cdot 15\cdot 13\cdot 11\cdot 7) = 17.87\text{ bits} \ll 74\text{ bits}$, and 8-nibble schoolbook needs $64/8 = 8.0\text{ cyc/MAC}$ (2× slower than 4-byte `udot4` and 3.2× slower than `Ozaki-II-10`).

## 2. Prior-Art Accounting (Canonical Formulas)
- **Ozaki Scheme II (`Ozaki-II`)** *(Ozaki, Uchino, Imamura, Apr 2025; `GEMMul8`)*: Multi-modular CRT over `INT8 × INT8 → INT32` GEMMs with pairwise coprime moduli $m_r \le 256$ and floating-point quotient reduction $q = \lfloor \sum_r u_r / m_r \rfloor$. Our `Ozaki-II-10` (`{256, 255, 253, 251, 247, 241, 239, 233, 229, 227}`, $P_{10} \approx 2^{79.24}$) and `Ozaki-II-17` (extended to `191`, $P_{17} \approx 2^{132.95}$ in `u192`) are direct RDNA2 HIPRTC `v_dot4_i32_i8` implementations of Ozaki-II for exact wide-integer GEMM (credited explicitly, not renamed).
- **FFLAS-FFPACK** *(Dumas, Gautier, Pernet)*: Exact modular GEMM in floating-point with delayed reduction + CRT; tested here as `Pure FP32-CRT-11` (`{128, 127, 125, 121, 119, 117, 113, 109, 107, 103, 101}`) and `FP64 CRT-6`.
- **`WrapFloat-FP32-CRT-8` / `-15`**: Level-2 generalization of Level-1 `WrapFloat` replacing `(FP64, 2^32)` with `(FP32, P_8)` ($P_8 = 1.374 \times 10^{19} < 2^{64}$, `1 FP32 + 8 sdot4 + centered congruence snap mod P_8`).
- **`Fused 4-byte udot4 Exact`**: Single-pass base-$2^8$ schoolbook kernel using 16 `v_dot4_u32_u8` instructions per 4 `int32` MACs into 7 carry-free `uint32` diagonals (exact up to $K \le 16,384$, zero CRT buffers/moduli).

## 3. Verified GPU Results (`gpu_l2_results.json`, `0/64` Errors Across All Methods)

### 3A. Regime A: Exact `int32 × int32 → int74` (median ms, pre-allocated workspaces)
| $N$ | `WF32` (L1) | `Hyb u32+FP32-7` | `FP32-CRT-11` | `NatHIP` (L1) | `Fused udot4` | `WF-FP32-CRT-8` | **`Ozaki-II-10`** | `Oz2` vs `Nat` / `FP32` / `WF32` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.57 | 0.68 | 0.64 | 0.35 | 0.30 | 0.31 | **0.21** | **1.63× / 2.99× / 2.67×** |
| 1024 | 3.71 | 2.78 | 2.32 | 1.71 | 1.30 | 1.32 | **1.09** | **1.58× / 2.14× / 3.42×** |
| 2048 | 28.50 | 21.41 | 20.22 | 13.44 | 10.32 | 9.09 | **8.29** | **1.62× / 2.44× / 3.44×** |
| 4096 | 226.16 | 152.36 | 135.50 | 104.86 | 75.97 | 66.07 | **61.34** | **1.71× / 2.21× / 3.69×** |

### 3B. Direct Verification of the `R_i8 / R_fp32 < 2` Crossover Flip (`N=4096`)
| Kernel Regime | Measured $R_{\text{i8}} / R_{\text{fp32}}$ | `WrapFloat-FP32-CRT-8` | `Ozaki-II-10` | Winner (Predicted vs Observed) |
|---|---:|---:|---:|---|
| Fast `sdot4` (`128×128`, `31.46 TOPS`) | **2.74 (> 2)** | 66.07 ms | **61.34 ms** | `Ozaki-II-10` / **`Ozaki-II-10`** |
| Slow `sdot4` (`64×128`, `21.02 TOPS`) | **1.83 (< 2)** | **79.90 ms** | 83.42 ms | `WF-FP32-CRT-8` / **`WF-FP32-CRT-8`** |

### 3C. Regime B: Exact `int60 × int60 → int130` (median ms, `0/64` errors)
| $N$ | `FP64 CRT-6` (6d lb) | `Native Kar-60` | `Fused udot4 Kar-60` | `WF-FP32-CRT-15` | **`Ozaki-II-17`** | `Oz2-17` vs `NatKar` / `FusedKar` / `FP64-6` |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 2.21 | 0.83 | 0.73 | 0.61 | **0.35** | **2.34× / 2.06× / 6.24×** |
| 1024 | 16.86 | 5.50 | 4.31 | 2.54 | **1.94** | **2.83× / 2.22× / 8.68×** |
| 2048 | 127.85 | 40.40 | 30.52 | 16.16 | **12.80** | **3.16× / 2.38× / 9.99×** |
| 4096 | 1019.70 | 314.06 | 244.70 | 104.96 | **102.22** | **3.07× / 2.39× / 9.98×** |

## 4. Adversarial Break-Point Verification (`gpu_l2_adversary.json`)
Tested 5 adversarial distributions (`random_signed`, `all_max`, `catastrophic_cancel` $C \equiv 0$, `coherent_input_quant` $A=B=2^{31}-64$, and exact $O(K^2)$ `coherent_fma_seq`) across $K \in \{512, 1024, 2048, 4096, 8192, 16384\}$:
- **`Ozaki-II-10`** & **`Fused 4-byte udot4`**: **`0/16` errors** on ALL 5 adversaries across ALL $K \le 16,384$ (`Ozaki-II-10` is exact through $K \le 65,536$).
- **`Ozaki-II-9`**: `0/16` on `random_signed` and `catastrophic_cancel`, **silently fails `16/16` on `all_max` from `K=512`** (exact capacity $K_{\max} = \lfloor P_9 / 2^{63} \rfloor = 339$).
- **`WrapFloat-FP32-CRT-7`**: `0/16` on random/cancel/all_max, **silently fails `16/16` on `coherent_fma_seq` from `K=1024`** (`err_seq/P7h`: `0.805 → 3.239 → 12.994 → 52.053 → 208.365 → 833.764`, exact $4.00\times$ quadratic $O(K^2)$ scaling).
- **`WrapFloat-FP32-CRT-8`**: `0/16` on ALL 5 adversaries through `K=4096` (`err_seq/P8h = 0.223`, matching exact $\frac{1}{3}$ Jeannerod–Rump theory `0.2237`) and `K=8192` (`0.894`), **silently fails `16/16` at `K=16384`** (`err_seq/P8h = 3.578`, exact break $K \approx 8659$) on **both** `rocBLAS FP32` and sequential FMA.

## 5. Simplification & Hardware Regime Decision
On FP64-poor consumer GPUs with `INT8→INT32` dot-product units (`R_i8 / R_fp32 > 2`), **discard `WrapFloat` entirely** and use pure **`Ozaki-II` (`INT8-CRT`)**: it delivers `1.71×` speedup on `int32→int74` (`3.69×` over L1 `WrapFloat-32`) and `3.07×` on `int60→int130` (`9.98×` over `FP64 CRT-6`) with **zero floating-point rounding risk** through $K \le 65,536$. Keep `WrapFloat-32` (`L-001`) only for balanced FP64+INT32 hardware lacking fast INT8 (`i7-12700K` CPU), or `WrapFloat-FP32-CRT` in the narrow `R_i8 / R_fp32 < 2` regime.

### Saved Artifacts (`C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-wrapfloat-gpu-l2\`)
- `probe_rdna2_rates.py` / `rdna2_rates.json` (raw RDNA2 compute rates across FP64/FP32/FP16/sdot4/u24)
- `tune_sdot4.py` (kernel tuning showing `33.82 TOPS` single / `30.70 TOPS` batched `sdot4_128x128`)
- `gpu_wrapfloat_l2_bench.py` / `gpu_l2_results.json` (Regime A `int32→int74` 7-way benchmark + crossover flip + Regime B `int60→int130` 5-way benchmark)
- `gpu_l2_adversary.py` / `gpu_l2_adversary.json` (5-adversary break-point verification across $K = 512..16384$)
