# Surgical Retry Report (v3.1): `looped-wsp-basin-probe-v3`

- **Date:** 2026-12-27
- **Spec:** `gate2_spec_v3_1.md` (pure `fp64`, parallel Colab L4 Part A + Local RX 6750 XT Part B; post-Claude v3 audit)
- **Elapsed Wall-Clock:** Part A **13.21 min** (Colab L4) || Part B **22.40 min** (Local RX 6750 XT; breached 20 min target by 2.4 min)
- **Blind Gate 3 Forensic Verdict (Claude Opus 5.5, medium effort):** **`INSTRUMENT-FAIL`** *(protocol limit: 1 surgical retry exhausted → stop this Arm B Hessian instrument; re-enter Gate 0 only on a distinct mechanism/anomaly)*

---

## 1. Frozen Gates Summary (Observed vs Spec)

| Gate | Frozen Spec | Observed | Status |
|---|---|---|---|
| PC(a) `A_maze(theta*_beta)` (`test[0:64]`, `fp64`) | `>= 0.95`, `0` NaN, split-half `<= 0.10` | `1.0000`, `L=1.108e-6`, `0` NaN, split-half `0.000` | **PASS** |
| PC(b) Depth-scaled random init (`15` steps, `fp64`) | finite `t=0`, `A_15 <= 0.05`, `0` NaN | `L: 1.666 -> 1.960`, `A_15 = 0.000`, `0` NaN | **PASS** |
| Cross-device `fp64` parity (`theta*_beta` & `theta*_beta + eps*_0`) | `< 1e-10` | `4e-22` (`cal`) and `0.000e+00` (`eps*_0`) | **PASS** |
| `K=25` `fp64` HVP precision gate (`eps*_0`) | `rel_err < 1e-3`, `0` NaN | `4.511e-9`, `0` NaN | **PASS** |
| `K=360` Lanczos on `theta*_beta` (`h=1e-9`, `m=20`) | `ritz_res < 0.05` | `lam_max = 407.65`, **`ritz_res = 0.00223`** | **PASS** |
| Arm B `eps*_s` bisection band (`6` seeds) | `A_0 in [0.40, 0.70]` | `s3` landed at **`0.2812`** (and `d_cal_0/eps*` up to `1.212`) | **FAIL (code bug)** |
| Arm B `K=360` Lanczos on `eps*_0,1` (reported) | convergent linear operator | `ritz_res = 0.44 / 0.99`, `h=1e-10 vs 1e-9` diff `108% / 100%` | **INVALID** |
| **6-Seed Reliability (§8)** | `>= 5/6` same class & `SE(R) <= 0.10` | Best (`AdamW 1e-8`): **4/6** (`2` Improved, `4` Non-Rec); `SE(R)=0.0176` | **FAIL (KC 10)** |
| Runtime cap (§13) | `<= 20 min` | `22.40 min` (Part B) | **BREACH** |

---

## 2. Settled Scientific Findings

### A. Arm A (`eps = 0` at `theta*_beta`, `pure fp64`, `K=360`) — Clean Null Result
- Exact `theta*_beta` sits inside a **smooth, locally attractive micro-basin** (`lam_max = 407.65`, `ritz_res = 0.00223`).
- Curvature-safe **SGD** (`lr = 1e-3, 2.5e-3`, `lr*lam = 0.41, 1.02 < 2`) preserves **100%** accuracy and reduces CE by >2× (`1.108e-6 -> 6.21e-7, 4.84e-7`). `SGD lr = 1e-2` (`lr*lam = 4.08 > 2`) diverges — exact classical `2/lam` boundary.
- Sub-stability **AdamW** (`lr = 1e-9, 1e-8`, `eps = 1e-12`) preserves **100%** accuracy and monotonically lowers CE (`1.108e-6 -> 1.105e-6, 1.085e-6`).
- `AdamW lr = 1e-6` (`d_rel = 1.457e-5`) drops to `0%` (`L = 0.037`), **completely explained by the directional static null** at the exact same `d_rel`: `-sign(g)`, `+v_top`, and `-v_top` all hit `0%` with **27–45× worse loss** (`L = 1.30, 1.02, 1.68`), while random `rel` seed 100 stays at `93.8%` (`L = 3.13e-4`).

### B. Arm B (`eps*_s ~ 1.5e-5`, 6 seeds, `pure fp64`) — Why the Rim Broke the Instrument
- At `eps*_0 = 1.5e-5`, `K=25` FD-HVP is smooth to `4.51e-9`, but at `K=360` the finite-difference operator is **no longer linear/smooth even at `h = 1e-10`** (`108%` h-dependence), making Hessian-anchored SGD LRs (`2.5e-17`) degenerate (`d_move ~ 1e-12`) on 5/6 seeds while **still exploding to `||g|| = 4.6e20` on seed 1**!
- `AdamW` across `{1e-8, 1e-7, 1e-6, 1e-5}` shows monotone superlinear harm on `s0` (`rho = 1.09, 5.97, 54.9, 340`) and mixed marginal behavior at `1e-8` across 6 seeds (`mean_R = +0.026`, `mean_rho = 0.946`, `2` improved / `4` non-recovered, moving only `1.2%` of `eps*`).

---

## 3. Three Lessons Learned (v3.1)

1. **A `K=25` HVP gate does not certify `K=360` smoothness in looped transformers:** Depth-dependent non-smoothness creates piecewise kinks smaller than `h=1e-10` at `K=360` even when `K=25` matches exact `fp64` autograd to `4.5e-9`.
2. **Never use an un-gated Lanczos estimate to anchor an optimizer sweep:** Even in pure `fp64`, a non-smooth cliff yields `lam ~ 4e15` with `108%` step-size sensitivity, anchoring SGD at `2.5e-17` (a no-op on 5 seeds, yet still blowing up on a single `10^20`-gradient batch on seed 1).
3. **Bisect directly on realized `d_rel` and hard-fail out-of-band seeds:** Accepting `A_0 = 0.281` on seed 3 without raising an error created an avoidable protocol deviation.

---

## 4. Recommended Next Research Arc (New Gate 0 Entry)

Stop retrying Arm B Hessian curvature at `K=360`. The sharpest, highest-leverage new Gate 0 question synthesized across v2 + v3.1 anomalies (`A2` + `v3 Anomaly 1/4`) is:
- **Post-Convergence Tail Instability (`K - R_conv`):** Does the `10^13×` curvature wall, `K=360` HVP incoherence, and `1.5e-5` basin cliff vanish when the loop terminates at `K = R_conv` (or with loop-depth curriculum / per-step supervision / negative ReLU bias margin `b1 -= delta`), directly separating **idle-tail fixed-point instability** from **algorithmic BPTT credit assignment**?
