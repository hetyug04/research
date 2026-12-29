<!-- auditor: claude (effort=medium) -->

# Gate 3 Blind Forensic Verdict: LoopedWSP Maze-Hard Stage-A Probe

**Verdict: INSTRUMENT-FAIL.** The frozen seed-agreement gate fails (0.469 against a 0.10 limit). The curvature-safe SGD null is also degenerate, because its learning rate comes from Lanczos estimates that never converged. The random-init control and the LMC barrier are NaN artifacts.

I worked only from the material you pasted. The `run_probe.py` excerpt cuts off inside `lanczos_top_eig`, so I could not see the code for the Lanczos tail, `static_matched_A`, the reliability calculation or the GD loop. Items that depend on that code are marked *unverified*.

---

## 1. Instrument

### Positive control and competence (spec item 4)

| Check | Spec | Observed | Status |
|---|---|---|---|
| `A_maze(θ*)` on test[0:64] | ≥ 0.95 | 1.0000, 0 NaN | PASS |
| `A_maze(θ*_β)`, `L_CE` | ≥ 0.95, < 1e-3 | 1.0000, 1.191e-06 | PASS |
| fp32 vs fp64 max logit diff (n=16) | < 1e-2 | **0.000e+00** exactly | PASS, but suspicious (see bug B1) |
| Converged-maze argmax match | 100% | 64/64 converged, R_conv 220/224/254, match 1.0 | PASS |
| Random-init AdamW gives 0% | 0% | 0% | **PASS only vacuously.** Logits are NaN at t=0 (`nan=144000`), every prediction is class 0, and the parameters never move (`d_rel` stays at 2.294e-08, which is just the fp32 cast floor). This is a forward overflow, not a failing optimizer. |

### Numerical gates at the frozen tolerance (spec item 8)

| Gate | Spec | Max observed | Status |
|---|---|---|---|
| ag32 vs ag64 HVP, K=25 | < 1e-2 | 3.123e-06 | PASS |
| fd32 vs fd64 HVP, K=25 | < 1e-2 | 3.295e-05 | PASS |
| Clean-point NaN/Inf (θ*, θ*_β, static eps ≤ eps*) | 0 | 0 in every static row | PASS |
| fd64 vs ag64 at ReLU kinks | report only | **2.056e-01** | Reported. The finite-difference HVP misses the true Hessian by about 20% even at K=25. |
| Lanczos Ritz residual | report only | 0.35 / 0.11 / 0.26 at K=25; **1.00 / 3.76 / NaN** at K=360 | Reported. Every K=360 eigenvalue is unconverged or overflowed. |

### Reliability (spec item 5)

- **Split-half:** |A_h1 − A_h2| = 0.000. PASS.
- **Seed ΔA:** 0.4688 > 0.10. **FAIL.** Seed 0 goes 0.4375 → 0.094 (ΔA = −0.344). Seed 1 goes 0.8125 → 0.000 (ΔA = −0.812).
  - Part of this is a floor effect: both runs end near zero, so ΔA mostly reflects the different starting accuracy.
  - The starting points themselves differ a lot. At eps* the static per-seed accuracy is 0.44, 0.81 and 1.0. The gate is frozen, so it fails as written.
- **Seed λ ratio:** reported NaN because seed 1 overflowed at K=360. The spec says to compute it "when finite". At K=25 the ratio is 113974 / 101936 = 1.12, which passes, but the code did not fall back to it (*unverified*).

Under KC 9, a seed-agreement failure means **INSTRUMENT-FAIL**.

### Deviations from `gate2_spec_v2.md`

1. **Lanczos at K=360 did not produce usable eigenvalues.**
   - θ*_β: ritz_res = 1.00, λ = 1.6e15.
   - eps seed 0: ritz_res = 3.76.
   - eps seed 1: overflowed after 3 of the 12 specified steps.
   - So the spec's "12-step λ_max at K=360 for 2 seeds" was not met.
2. **The curvature-safe SGD learning rates are computed from those bad eigenvalues.**
   - The formula was applied literally: `lr_global = 6.2e-16`, `lr_local = 1.6e-12`.
   - `cal_eps0_sgd_safe` moves `d_rel` from 7.087173330134483e-11 to 7.08717333013451e-11, a change of about 3e-26. It is a no-op.
   - KILL clause 10(a), "SGD stays within 25 pp", is therefore satisfied only because nothing moved. The null was not tested.
3. **The LMC barrier against θ_GD cannot be evaluated.** The endpoint is the NaN random init, giving `barrier = inf`.
4. **The λ branch of the ≥10× pathology test (KC 10b/11b) cannot be evaluated**, because no K=360 λ is trustworthy.
   - The gradient branch can be evaluated, but it is ill-posed. The baseline is the gradient at an exact minimum (‖g‖ = 0.0136), so almost any perturbed point clears 10×.
5. **The depth sweep ran on a B=4 batch.** A_maze only takes values in {0, 0.25, 0.5, 0.75, 1}. The spec does not say which split or n to use. A `theta_raw` point was also added; that one is harmless.
6. **The K=25 HVP gate and K=25 λ are in a pre-convergence regime.** At K=25, θ*_β has loss 1.85 and A=0. Comparing K=360 against K=25 therefore compares different operating regimes, not a solution against a shallow solution.
7. **Runtime was 16.41 min against an 11.7 min estimate** (about 40% over). This is within the 20 min cap.
8. **"Best LR" in KC 10b is ambiguous.**
   - Among AdamW runs it is 1e-6. Under that reading SIGNAL 11(b) would fire: CE rises, A drops, and ‖g‖ is ≥10× higher.
   - Among all runs it is `sgd_local`. Under that reading the KILL/INCONCLUSIVE-BUDGET clause fires: L₁₅ = 0.72·L₀ and A rises.
   - The spec allows both readings.

### Bugs and edge cases in `run_probe.py`

- **B1. Updates smaller than fp32 resolution are silently dropped.**
  - Parameters are held in fp32 (`make_params`). For |w| ≈ 65 (emb.row/col, Wq scale ≈ 61–65), one fp32 unit in the last place (ULP) is about 7.6e-6.
  - AdamW at lr 1e-6 takes per-coordinate steps of about 1e-6. That is below half a ULP, so those weights barely move or do not move at all. The tiny SGD steps are the same.
  - In `grad_diff_hvp_vec`, the probe `h·v` is about 1e-4/√13076 ≈ 8.7e-7 per coordinate. It is added in fp32, so it rounds to zero on roughly 3,220 of the 13,076 active coordinates.
  - Net effect: GD and the fp32 FD-HVP effectively act on a subspace.
  - Related: the exactly-zero fp32/fp64 logit difference is plausible, since θ* gives exact integer-like logits (max 3.0 raw, 45.0 calibrated). But fp32/fp64 agreement was only ever checked at θ*, never at eps*, which is where it matters (see A4).
- **B2. `d_rel` compares fp32 parameters to an fp64 reference.** That leaves a 7.09e-11 floor at t=0. It is harmless at these scales but should be subtracted out.
- **B3. `max_logit` stops updating after the first NaN batch,** because it is gated on the cumulative `nan_count == 0`. It under-reports.
- **B4. The overflow flag is inconsistent.** `cal_eps0_adamw_1e-4` at t=5 has `grad_norm_last = inf` but `overflow = False`. The flag appears to trigger on NaN loss only, not on Inf gradients (*unverified*).
- **B5. `static_matched_A` disagrees with the static scan.**
  - At d_rel = 1.29e-5 it reports 0.547. Interpolating the scan curve (1.0 at 1e-5, 0.75 mean at 1.5e-5) gives about 0.86.
  - At d_rel = 1.494e-5 it reports 0.406. That equals the 3-seed mean at eps = 2e-5, not at 1.5e-5.
  - The lookup appears to draw fresh seeds or map to the wrong grid bin (*unverified*). Either way, with per-seed spread of about 0.3–0.6, this null carries large sampling error.
- **B6. FD-HVP uses an absolute step `h` along a unit vector in parameter space whose scales span about 600×** (0.10 to 65). Its curvature is dominated by the small-scale tensors, and the learning rate derived from it is in those same unpreconditioned units.
- **B7. The reliability code did not fall back to the finite K=25 λ ratio** (*unverified*).

---

## 2. Effects against the minimum effects, KCs and strongest null

- **Clause (a), SGD.** Not tested (deviation 2).
- **Clause (a), AdamW.** The literal criterion fires: `cal_eps0_adamw_1e-6` ends at A=0.0 against a matched static value of 0.547, a 54.7 pp gap, which exceeds 25 pp. **The null still explains this.**
  - At an exact minimum the gradient is tiny, so Adam's bias-corrected first step is about lr·sign(g). The step norm is lr·√n ≈ 1.14e-4 no matter how small the gradient is.
  - The best possible first-order gain is lr·‖g‖₁ ≤ 1e-6 × 1.56 ≈ 1.6e-6.
  - Even with the gentle K=25 curvature (λ ≈ 1e5), the quadratic penalty is 0.5 × 1e5 × (1.14e-4)² ≈ 6.5e-4. That is about 400× the gain and about 550× the total loss.
  - Stability for Adam would need lr ≲ 2‖g‖₁/(λn) ≈ 2.4e-9 at K=25 curvature, and lower at K=360.
  - So the sweep floor of 1e-6 never got below the stability threshold. The "small-LR AdamW below the basin radius" arm of the strongest null was not actually reached.
  - The matched static null also uses random directions. A sign-gradient direction is expected to load onto sharp directions, so losing more than random noise at the same radius is the generic behaviour of a sharp, anisotropic minimum. It is not by itself evidence of pathology.
- **Clause (b), at eps*.** AdamW 1e-6 degrades on both seeds. `sgd_local` improves: CE goes 9.10e-3 → 6.57e-3, A goes 0.4375 → 0.5625. The outcome flips with the reading of "best LR", and the ≥10× gradient gate is ill-posed (deviation 4).

---

## 3. Verdict: INSTRUMENT-FAIL

The hypothesis was not tested, for these reasons:

1. The frozen seed-agreement gate fails (0.469 > 0.10).
2. The curvature-safe SGD null is a no-op, because its learning rate comes from K=360 Lanczos with ritz_res ≥ 1 or overflow.
3. The AdamW sweep never went below Adam's step-size stability floor.
4. The random-init control and the LMC barrier are NaN artifacts.

**Cheapest instrument that could test the hypothesis.** Same model, same n, about 15 min. These changes would need a re-frozen v3 spec.

1. **Curvature estimate:** compute λ with the *autograd* HVP (it passed the gate) instead of finite differences. Use power iteration or ≥30-step Lanczos at K=360. Require ritz_res < 0.05 and fail the instrument otherwise.
2. **Replace the single derived SGD learning rate** with a sweep: lr ∈ {1e-14, 1e-12, 1e-10, 1e-8}. Do the same for Adam: lr ∈ {1e-9, 1e-8, 1e-7}.
3. **Seed handling:** use ≥6 perturbation seeds. Either choose a per-seed eps so A₀ matches, or define agreement on the fraction of lost accuracy recovered.
4. **Matched-radius null:** add a static perturbation along sign(∇L) and along the top eigenvector at matched d_rel, alongside the random rel/iso perturbations.
5. **Random-init control:** use a scaled init that gives a finite forward at K=360.
6. **Precision:** run the eps* GD and eval in fp64, or at minimum check fp32 against fp64 at eps* (see A4).

---

## 4. Anomaly harvest

Log these in ANOMALIES.md as new standalone questions, not as rescues of this hypothesis.

- **A1. Directed ejection below the random-noise cliff.**
  - Raw: AdamW 1e-6 at t=5 has d_rel = 5.1e-6 and A = 0.125.
  - Null survived: static rel noise at 3e-6 and at 1e-5 gives A = 1.0 on all 3 seeds. Iso noise at an equivalent d_rel (iso eps ≈ 1.1e-6, since d_rel ≈ 4.53 × iso eps) also gives 1.0. The LMC path on the lr 1e-3 run is already at A = 0 by α = 0.01 (d_rel ≈ 1e-5).
  - Question: what is the anisotropy ratio of θ*'s basin, i.e. radius along sign(g) or the top eigenvector versus radius along random directions?
- **A2. The damage is done after the maze is solved.**
  - Raw, depth sweep at K=220: the eps* points match θ*_β (A 0.5 against 0.5; ‖g‖ 109.6 / 109.0 against 109.1). At K=360 they diverge.
  - Raw, ‖g‖/L at K=360: θ*_β 1.1e4, eps seed 0 3.3e6, eps seed 1 1.2e7.
  - Nulls survived: replicated on both seeds, and still present after normalizing by loss.
  - R_conv is 220–254, so the divergence develops during the loops after the maze is already solved.
  - Question: is the solved state a linearly unstable fixed point of the loop map once perturbed? Does the damage scale with K − R_conv?
- **A3. Most ReLU pre-activations sit exactly at zero.**
  - Raw: f_dead is 0.998 at K=5 for θ*. Under a 1.5e-5 rel perturbation it drops to 0.72 / 0.75. That implies roughly 55% of units have pre-activation exactly 0, with half flipping positive.
  - Nulls survived: both seeds, and the readout-scale null (raw and calibrated f_dead are identical to all printed digits).
  - This is consistent with the 20% fd-versus-autograd kink jump.
  - Question: does shifting the bias margin (b1 −= δ) preserve the solution? How much of the function depends on these exact zeros?
- **A4. ULP-scale steps move CE and accuracy at eps*.**
  - Raw: SGD at lr 6e-16 changes d_rel by about 1e-12 and CE by ±2%. SGD at lr 1.6e-12 lowers CE by 28% and raises A by 12.5 pp while moving d_rel by only about 2e-9.
  - Null survived: the lr 6e-16 run acts as a noise floor of ±2%, and the 28% change exceeds it. The lr 6e-16 run (`cal_eps0_sgd_safe`) is exactly deterministic at θ*_β, so the eps* wobble is not eval noise. This is a single seed.
  - Question: at eps*, does fp32 rounding decide which mazes succeed? How does fp32 compare with fp64 there?
- **A5. The static basin radius depends heavily on direction.**
  - Raw: perturbation seed 2 stays at A = 1.0 through rel 2e-5, while seeds 0 and 1 are at 0.03 and 0.19.
  - This was replicated across 3 eps levels.
  - Question: which tensors or components does the basin radius depend on?

---

## 5. Strongest positive observation

From the exact solution, AdamW at the smallest swept learning rate (1e-6) reduces exact-match accuracy from 100% to 12.5% within 5 steps. At that point d_rel is 5.1e-6. Random rel and iso perturbations of the same size leave 100% intact on every seed. Every larger learning rate, and the raw θ*, eject as well.

Taken together with A2, the observation is a real, steep, direction-specific cliff that GD finds. It has not been separated from the ordinary explanation: Adam's step-size floor combined with a sharp, anisotropic minimum.
