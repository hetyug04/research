---
date: 2026-12-29
operation: combine (stress-test of Wide-Hunt Survivor #3 P1)
constraints: 3D periodic 7-pt FD Helmholtz (64³=262k, 128³=2.1M DOFs), AMD RX 6750 XT (gfx1031, 12 GB VRAM, 1/16 FP64 rate, no bf16), true unpreconditioned complex128 PDE residual ||(H0+V)u-f||/||f|| <= 1e-8, 2 FFTs/mv matrix-free
borrowed_from: Poincaré upper-half-plane Chebyshev center (hyperbolic geometry) + Peaceman-Rachford / Dyadic Factored Cesàro-mean ergodic splitting (monotone operators) + Wilkinson mixed-precision iterative refinement
applied_to: Unitary scattering Cayley / rational-CBS preconditioner for high-contrast passive 3D Helmholtz (n in [1,4] & [1,6], lossy and strictly lossless interior with boundary sponge)
break_point: (1) Cayley itself is exact diagonal-similarity equivalent (2.94e-16) to CBS-unit (Jakobsen 2026, arXiv:2604.20282) — NOT new. (2) Poincaré+α=0.95 stalls on strictly lossless interior (Im n=0). (3) Dyadic Cesàro K=7 stalls on extreme lossless resonances (64³ n∈[1,6] Im=0: rr=1.23e-4 at 8k mv; 128³ Im=0: rr=1.89e-5 at 6k mv), where Cayley-BiCGSTAB wins. (4) Smooth lossless media favor plain Cayley α=0.5. (5) At 128³ k0=24, complex64 inner stalls at ~1.25e-4, requiring inner_tol=1e-3 (o=3 outer FP64 refinements).
status: worked
run_id: 2026-12-29-helmholtz-cayley-3d
---

# 3D High-Contrast Helmholtz: Cayley / CBS Audit, Poincaré Center & Dyadic Cesàro

## 1. Anchor & 3D Sparse LU Wall (`step1_lu_wall.json`)
- Verified matrix-free 3D FFT Laplacian, Cayley identity, and true Osnabrugge (2016) CBS-16 identity against `scipy.sparse.linalg.spsolve` on `16³`, `20³`, `24³` (`op_err <= 5.0e-16`, `cay_err <= 1.0e-14`, `cbs_err <= 9.8e-15`).
- 3D sparse LU scaling: `16³`: `3,323.5 ms` → `20³`: `17,290.9 ms` → `24³`: `35,178.8 ms` (**`time ~ N^5.88`**; extrapolated `64³`: **3.5 h**, `128³`: **8.7 days**).
- RX 6750 XT 3D FFT+IFFT pair latency (`step2_64_baseline.json`): `64³` `c64=0.080 ms`, `c128=0.163 ms`; `128³` `c64=0.641 ms`, `c128=1.700 ms`.

## 2. Algebraic Audit & H2 Bug Correction (`step0_algebra_audit.py`)
- **H2 bug caught:** `verify_p1_p2.py` used `gamma_bare = iV/ε` (giving `ρ=1.049 > 1` at `ε=1.05 Vmax`), causing the fake `2.7e101` CBS blow-up. True Osnabrugge (2016) uses `γ_osn = (i/ε)(V − iε) = 1 + iV/ε` (`||M_osn||_2 = 0.9986, ρ=0.99836` lossless at `ε=1.05 Vmax`), which **converges** (`1440 mv / 502.7 ms` at `64³` lossy) and diverges only for `ε < max|V|` (`||M_osn||_2 = 4.95` at `ε=0.40 Vmax`).
- **Exact relabeling rejection:** `I − S_0 R_V = 2iε A_+^{-1}(H_0 + V)B_+^{-1}` is **exact diagonal-similarity equivalent** (`2.94e-16`) to left-preconditioned `CBS-unit` (`γ_unit = 2iε/(V + iε)`), matching `Cayley_gmres` within `0–2 mv` across all `ε_ratio ∈ [0.10, 2.50]`. This unitary Cayley representation is already published (**Jakobsen 2026, arXiv:2604.20282**; rational split family of **Vettenburg & Vellekoop 2022, arXiv:2207.14222**).
- **Real GPU sync-wall discovery:** Naïve Python GMRES(30) `.item()` MGS syncs ran at `2.585 ms/mv` (`9.3×` overhead vs `0.279 ms/mv` pure FP operator). Even vectorized CGS2-GMRES(30) ran at `2.21 ms/mv`; **BiCGSTAB** (`~0.75 ms/mv`, 2 syncs/iter) is the strongest Krylov control on RX 6750 XT.

## 3. Step-3 Isolated Passes (`Invert` / `Destroy` / `Transplant`) & Attribution
Three zero-shared-context `Gemini Helium (High)` passes produced 5 concrete hypotheses; Step 4a/4b tested all 5 against matched controls (`SL_right_bicg`, `CBS16_fp`, `CBS16_bicg`, `Cayley_fp05`, `Cayley_bicg`):

| Hypothesis | Verdict | Evidence (exact `complex128` PDE `relres <= 1e-8`) |
|---|---|---|
| **Destroy-1:** Poincaré UHP minimax center `(c*, ε*)` + over-relaxation `α=0.95` | **SURVIVED (Lossy)** | Zero extra FLOPs. `64³` lossy `n∈[1,4]+0.05i`: `1240→800 mv` at `α=0.50`, **`440 mv / 137.4 ms`** at `α=0.95` (`3.66×` faster than `CBS16_fp`, `6.17×` than `SL_right_bicg`). |
| **Invert-1:** Dyadic Factored Cesàro–Cayley `∏_{k=0}^{K-1} ½(I + T^{2^k})` (`K=7`) | **SURVIVED (Lossless)** | Matched-`eps` (`0.45 Vmax`) `64³` lossless `n∈[1,4]`: `Cayley_fp(0.5/0.85)` stalled at `1.2e-4 / 7.9e-5` (3k mv), **`I1_Cesaro(K=7)` hit `9.81e-9` in `1905 mv / 439.9 ms`** (`1.98×` faster than `Cayley_bicg` `871.5 ms`). Only stable because `‖T‖₂ ≤ 1`. |
| **Destroy-2:** `c64` inner + `c128` outer refinement | **SURVIVED (Systems)** | `64³` lossy: **`75.8 ms`** (`1.76×` vs FP64). `128³` lossy (`2.1M` DOFs): **`566.0 ms`** (`3.81e-10` exact FP64 residual) with `inner_tol=1e-3` (avoids `~1.25e-4` `c64` floor at `k0=24`). |
| **Transplant-1:** Cyclic-Impedance PR | **KILLED** | `580 mv / 236.6 ms` beaten `1.66×` by static `α=0.85` at same Poincaré center (`480 mv / 142.9 ms`). |
| **Transplant-2:** `σ`-Split Cayley | **KILLED** | `1260–1300 mv` (worse than `σ=0` `1240 mv`); cancels on resonant modes. |
| **Invert-2:** Gauge-Switched / Background `k0²` | **KILLED** | Gauge switch stalled (`1.37e-3`); static `k0²_bg` beaten by Poincaré (lossy) and Euclidean (lossless). |

## 4. Key Verified Tables (`step4a_ablation_64.json`, `step4b_stress_and_128.json`, `step4c_128_mp_fixed.json`)

### `64³` (`262,144` DOFs, pure `complex128`)
- **Lossy `n∈[1,4]+0.05i` (3 seeds: 42 / 43 / 44):**
  - `SL_right_bicg`: `1097/2043/1015 mv` (`805/1444/856 ms`)
  - `CBS16_fp(1.05)`: `1440/1440/1300 mv` (`509/555/447 ms`)
  - `CBS16_bicg(1.05)`: `675/777/685 mv` (`502/726/505 ms`)
  - `Cayley_fp(0.50)`: `1240/1400/1080 mv` (`380/435/320 ms`)
  - `Cayley_bicg`: `433/481/363 mv` (`313/393/289 ms`)
  - **`D1_Poinc_fp(0.95)`**: **`440/600/440 mv` (`137/203/129 ms`)** — **3/3 wins** (`2.73–3.72×` vs `CBS16_fp`, `5.88–7.11×` vs `SL_right_bicg`, `1.94–2.28×` vs `Cayley_bicg`).
- **Extreme `n∈[1,6]+0.05i`:** `D1_Poinc_fp(0.95)` **`860 mv / 290.8 ms`** vs `CBS16_fp` `1740 / 651.5 ms` (`2.24×`), `Cayley_fp05` `2660 / 807.3 ms` (`2.78×`), `Cayley_bicg` `1145 / 783.3 ms` (`2.69×`), `SL_right_bicg` FAIL (`6.65e-2`).
- **Marmousi-like `layered_n4_lossy`:** `D1_Poinc_fp(0.95)` **`400 mv / 118.8 ms`** (#1).
- **Wavenumber scaling (`32³→48³→64³→96³`, fixed PPW, `k0=8→12→16→24`):**
  - Lossy: `D1_Poinc_fp(0.95)` = **`380 → 420 → 440 → 480 mv`** (`1.26×` growth across `27×` DOFs!) vs `CBS16_fp` `840→1200→1440→1540 mv`.
  - Lossless (`Im=0`): **`I1_Cesaro(K=7)`** = **`1666 → 2794 → 1905 → 2476 mv` (`4/4` pass)** vs `CBS16_fp` (`2340→FAIL→FAIL→FAIL`), `Cayley_fp05` (`1720→3860→FAIL→FAIL`), `D1_Poinc_fp095` (`2880→FAIL→FAIL→FAIL`).

### `128³` (`2,097,152` DOFs, `k0=24`, RX 6750 XT)
- **Lossy `n∈[1,4]+0.05i` pure `complex128`:**
  - `CBS16_fp`: `1560 mv / 5846.2 ms` (`8.53e-9`)
  - `Cayley_fp05`: `1300 mv / 4088.3 ms` (`9.73e-9`)
  - `Cayley_bicg`: `517 mv / 2303.8 ms` (`6.07e-9`)
  - **`D1_Poinc_fp(0.95)`**: **`480 mv / 1577.3 ms`** (`6.84e-9`) — **`3.71×` vs `CBS16_fp`, `2.59×` vs `Cayley_fp05`, `1.46×` vs `Cayley_bicg`**.
- **Lossy `n∈[1,4]+0.05i` mixed-precision (`c64` inner `inner_tol=1e-3` → exact `c128` PDE residual `<= 1e-8`):**
  - `SL_right_bicg_MP` (Step 4b): `3426 mv / 7118.9 ms` (`3.35e-10`)
  - `CBS16_fp_MP` (4b/4c): `1580 mv / 1799.6 ms` (`o=2`) / `1780 mv / 2753.1 ms` (`o=3`)
  - `Cayley_bicg_MP`: `1036 mv / 1848.2 ms` (`7.21e-10`)
  - `Cayley_fp05_MP`: `1480 mv / 1434.7 ms` (`7.43e-10`)
  - **`D1_Poinc_fp095_MP`**: **`560 mv (o=3) / 566.0 ms`** (`3.81e-10`) — **`12.6×` vs `SL_right_bicg_MP`, `10.3×` vs `CBS16_fp` FP64, `3.18×` vs best `CBS16_fp_MP`, `3.27×` vs `Cayley_bicg_MP`**.
- **Honest Break Points:**
  - `128³` lossless (`n∈[1,4], Im=0`, MP `6k mv`): `Cayley_bicg_MP` passes (`5999 mv / 9827.0 ms, 6.34e-9`); `I1_Cesaro_K7_MP` stalls at `1.89e-5` (still `28×` better than `CBS16_fp_MP` `5.28e-4`).
  - `64³` extreme lossless (`n∈[1,6], Im=0`, `8k mv`): `Cayley_bicg` passes (`4059 mv / 2913.8 ms`, `1.82×` vs `CBS16_bicg` `5310.6 ms`); `I1_Cesaro_K7/K8` stall at `1.23e-4 / 6.74e-5`.
  - `64³` weak sponge (`amp=0.5`, lossless): `CBS16_bicg` (`2075 mv / 1582.8 ms`) & `Cayley_bicg` (`2543 mv / 1876.3 ms`) pass; `I1_Cesaro_K7` misses narrowly (`1.11e-8` at `4k mv`).
  - `64³` smooth lossless (`randsm_n4_lossless`): `Cayley_fp05` (`340 mv / 101.8 ms`) beats `I1_Cesaro_K7` (`825 mv / 191.2 ms`) and `SL_right_bicg` (`313 mv / 220.8 ms`).

## 5. Simplest Actionable Rule
1. **Do NOT relabel Cayley as new** (exact diagonal-similarity twin of `CBS-unit`, Jakobsen 2026).
2. **Lossy passive 3D Helmholtz (`Im n > 0`):** use **Poincaré UHP `(c*, ε*)` + `α=0.95` Cayley fixed-point** (zero syncs, 1 buffer; `c64` inner `inner_tol=1e-3` + `c128` iterative refinement).
3. **Moderately resonant lossless interior (`Im n = 0`, sponge boundary):** use **Dyadic Factored Cesàro–Cayley (`K=7`)** for zero-sync GPU speed.
4. **Extreme lossless / weak-sponge resonances (`n∈[1,6], Im=0`, `128³ Im=0`):** switch to **BiCGSTAB on Cayley** (`O(1)` memory, 2 syncs/iter).

## Artifacts
- `step0_algebra_audit.py`
- `step1_lu_wall_and_verify.py`, `step1_lu_wall.json`
- `step2_gpu_3d_bench.py`, `step2_64_baseline.json`
- `step4a_ablation_64.py`, `step4a_ablation_64.json`
- `step4b_stress_and_128.py`, `step4b_stress_and_128.json`
- `step4c_fix_128_mp.py`, `step4c_128_mp_fixed.json`
