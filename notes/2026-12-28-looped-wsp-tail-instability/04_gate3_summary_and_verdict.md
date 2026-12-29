# Gate 3 Verdict & Summary: `looped-wsp-tail-instability`

- **Date:** 2026-12-28
- **Hardware:** Colab NVIDIA L4 (23.66 GB VRAM; `fp32` SDPA forward scans gated by `fp64` parity + pure `fp64` PC, clean-tail, `λ_FT`, Arnoldi, and BPTT)
- **Elapsed Wall-Clock:** **12.34 min** (well within the `<= 20 min` hard cap)
- **Blind Gate 3 Forensic Verdict (Claude Opus 5.5, medium effort):** **`KILL (NO-TAIL-EFFECT)`**

---

## 1. Frozen Instrument Gates (All Passed)

| Gate | Frozen Spec | Observed | Status |
|---|---|---|---|
| PC(a) `test[0:64]` `K=360` `fp64` | `A >= 0.95`, `0` NaN | `1.0000`, `0` NaN | **PASS** |
| Clean tail `test[0:32]` `fp64` (`ΔK ∈ {0,25,75,150,250}`) | `A >= 0.95`, `0` NaN | `1.0000` at all 5 `ΔK`s, `0` NaN | **PASS** |
| PC(b) `Full-Dense` `eps_50(150)` | `<= 3e-5` | `med = 2.038e-5` (max `2.301e-5`) | **PASS** |
| `fp64` JVP/VJP transpose parity | `< 1e-10` | **`3.201e-18`** | **PASS** |
| `fp32`-vs-`fp64` parity (`s=0`, 3 arms, 5 `ΔK`s) | `<= 0.0625` | `max = 0.0312` (`FD`), `0.0000` (`CD`), `0.0000` (`SO`) | **PASS** |
| Within-arm split-half reliability (`ΔK=150`) | `med <= 0.30` dex | `0.0174` (`FD`), `0.0269` (`CD`), `0.0166` (`SO`) dex | **PASS** |
| Coord-mask assertion (`max\|δ[coord_mask]\| == 0`) | hard `assert == 0.0` | Enforced in `sample_normalized_direction` & `apply_delta` (confirmed in source; not printed to stdout — D1) | **PASS (source-verified)** |
| Wall-clock budget | `<= 20 min` | **12.34 min** | **PASS** |

---

## 2. Main Quantitative Results (6 CPU PCG64 Seeds, `test[0:32]`)

| Arm (Active Perturbed Params) | `med eps_50(ΔK=0)` | `med eps_50(ΔK=150)` | `med eps_50(ΔK=250)` | `med Γ_r (0/250)` (`n>=3×`) | `p` (vs `Γ_r=1`) | `med λ_FT` (`fp64`) | `med ρ_arn` (`fp64`) | `med Γ_g` (`fp64`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`θ*_β` (clean)** | — | — | — | — | — | `+0.0268` | `1.0000` | `1.75×` |
| **`Full-Dense` (`13,076`)** | `2.26e-5` | `2.04e-5` | `1.54e-5` | **`1.60×`** (`0/6`) | `0.03125` | `+0.0275` | `1.0624` | **`2.48 × 10^7`** |
| **`Coord-Decoupled` (`10,043`)** | `5.87e-5`* | `3.22e-5` | `2.58e-5` | **`2.24×`** (`0/6`) | `0.03125` | `+0.0168` | `1.0176` | **`7.57 × 10^6`** |
| **`Support-Only` (`530` active nnz)** | `2.33e-5` | `2.33e-5` | `2.33e-5` | **`1.00×`** (`0/6`) | `1.000` | `+0.0268` | `1.00005` | **`1.75×`** |

*\*Note: 3/6 `Coord-Decoupled` `eps_50(0)` values hit the `7.50e-5` grid edge (lower bounds); the 3 uncensored seeds give `Γ_r = 2.05, 2.16, 2.04×` (`< 3×`). `Support-Only` has 530 active nonzero params (932 total minus 402 in inactive `emb.row/col[30:128]` rows).*

### Why **`KILL (NO-TAIL-EFFECT)`**
- The `~1.5–2.3 × 10^-5` perturbation cliff is **already present at exact convergence `ΔK = 0` (`R_conv = 220–240`)** (`Full-Dense med eps_50(0) = 2.26e-5`), NOT primarily created by idle post-convergence tail loops.
- Idle loops (`ΔK = 0 → 250`) erode the static radius by only **`1.60×`** in `Full-Dense` (`max 2.16×`, **`0/6 >= 3.0×`**) and **`2.24×`** in `Coord-Decoupled` (`0/6 >= 3.0×`), failing the frozen `>= 3.0×` minimum effect.
- Meanwhile, `λ_FT > 0` (`+0.0268`) already holds at the completely clean, stable `θ*_β`, so positive `λ_FT` alone cannot explain the cliff.

---

## 3. Three Lessons Learned

1. **Always check whether the baseline `θ*` satisfies your mechanistic indicator before freezing it:** Clean `θ*_β` itself has `λ_FT = +0.0268` (`e^{150λ} ≈ 56×`) despite `100%` accuracy through `ΔK = 250` and `Arnoldi ρ = 1.0000` (non-normal transient growth along readout-null directions). Future dynamical indicators should be normalized relative to clean `θ*`.
2. **Log every runtime assertion and realized normalization explicitly to stdout/JSON:** Even though `max|δ[coord_mask]| == 0.0` was enforced by hard `assert` in code and `Support-Only` had `530` active nonzeros (excluding `392+` inactive `emb[30:128]` entries), printing realized `d_rel` and `max_leak` explicitly makes blind audits 100% self-contained.
3. **Distinguish static accuracy radius (`eps_50`) from BPTT gradient stability (`Γ_g`):** While idle loops erode `eps_50` by only `1.6×–2.2×` (killing the radius hypothesis), they amplify BPTT gradients by **`10^7×`** on off-support perturbations (`Full-Dense` and `Coord-Decoupled`) while leaving `Support-Only` at **`1.75×`** — pointing to a bimodal threshold-exit mechanism rather than smooth Lyapunov decay.

---

## 4. Harvested Anomalies (Logged to `ANOMALIES.md`)

1. **Structural-Zero Tail Drift & `10^7×` BPTT Tipping vs. Exact `Support-Only` Invariance (A1/A4):** `Support-Only` (530 active nonzeros, 0 structural zeros perturbed) has **exact `Γ_r = 1.000×` on `6/6` seeds** and **`Γ_g = 1.75×`**, whereas perturbing structural zeros even with all coordinate channels `{1,2,3}` masked (`Coord-Decoupled`) yields monotone tail erosion (`12/12` FD+CD seeds, `p = 0.03125`) and `10^7×` bimodal BPTT explosions upon loss tipping.
2. **Coordinate-Dim `{1,2,3}` Fragility at Convergence (A2):** Masking `{1,2,3}` + `emb.row/col` widens `eps_50(0)` by `>= 2.6×` and `eps_50(250)` by `1.56×` (`6/6` seeds, `p = 0.03125`) at matched global `d_rel`.
3. **Positive `λ_FT = +0.0268` at Clean Fixed Point `θ*_β` (A3):** Non-normal tangent growth orthogonal to readout argmax.
