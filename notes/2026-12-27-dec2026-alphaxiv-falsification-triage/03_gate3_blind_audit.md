<!-- auditor: claude (effort=high) -->

# Forensic Audit: `dec2026-alphaxiv-falsification-triage` / axis-4 (Gate 3 probe)

**Bottom line:** The verdict is **INSTRUMENT-FAIL**, because KC1's split-half reliability gate failed at every reading of the statistic (0.14–0.20 against a 0.70 requirement). Separately, no arm escaped the no-learning floor. 2S-WM's own 95% CI excludes the frozen 0.30 floor, so rerunning at this scale cannot produce a SIGNAL.

---

## 1. Instrument audit

### Gate table (frozen tolerance vs. max/worst observed)

| Gate | Frozen spec | Observed | Status |
|---|---|---|---|
| Oracle S* range | [1.6, 2.0] | 1.7073 | PASS |
| \|S*_MC − S*\|/S* | ≤ 0.05 | 0.0369 (uses 74% of tolerance) | PASS |
| NaN/Inf | 0 throughout | none reported (checked only at end of each stage, see A5) | PASS (weaker check than specified) |
| Encoder param parity | ±0% | 232,592 for all 3 arms | PASS |
| Total-update parity 2S-WM vs Joint | 12.5k = 12.5k | 2,500 + 10,000 vs 0 + 12,500 | PASS |
| Stage-2 parity 2S-WM vs RF | 10k = 10k | 10,000 vs 10,000 | PASS |
| D3: S_norm ≤ 1.05 (leak sentinel) | ≤ 1.05 | max 0.1807 | PASS |
| D4: future-noise leakage | zero | max \|corr(x, ξ)\| 0.0351 eval / 0.0207 train / 0.008 MC | PASS (at the level expected from null correlations) |
| Positive control | t-CI LB > 0, perm p < 0.05 | LB 0.453, p 0.0078 | PASS |
| Competence (high-SNR) | S_norm ≥ 0.80 | 0.8146 / 0.8381 (worst seed clears by 0.015) | PASS |
| **Reliability (split-half r)** | **≥ 0.70** | **arm-demeaned 0.144; pooled 0.200; per-arm 0.517 / −0.039 / 0.110** | **FAIL** |
| Budget | ≤ 30 min | 22.88 min | PASS |

The reliability failure does not depend on how the statistic is read:
- Pooled (the spec's literal "across all 24 runs"): 0.200.
- Arm-demeaned (the D5/D6 reading): 0.144.
- Spearman-Brown corrected to full length: 0.33 pooled, 0.25 arm-demeaned, 0.68 for the best single arm. All are below 0.70.
- The best per-arm value (2S-WM, r = 0.517) has a Fisher 95% CI of [−0.30, 0.90] at n = 8, so it carries almost no information.

### Mechanism of the reliability failure

- **Eval noise per run.** With 50 episodes (50 "years"), the per-run Sharpe standard error is about 1/√50 = 0.141 Sharpe, or 0.083 in S_norm.
- **Paired differences are pure eval noise.** If eval noise were the only source of variance, the paired-difference SD would be √2 · 0.083 = 0.117. The observed SDs are 0.115 (2S − Joint) and 0.126 (2S − RF). Essentially all seed-to-seed variance in the primary contrasts is eval sampling noise.
- **Little true variation between seeds.** Subtracting eval noise from the observed spread leaves a true between-seed SD of about 0.06 Sharpe for 2S-WM and 0.08 for Joint. For RF it is about 0, because RF's observed spread (0.102) is smaller than eval noise alone (0.141).

### Hygiene checks (D1–D6)

- **D3/D4:**
  - The analytic oracle applies `np.clip` to actions. With opt_scale 0.5, the action SD is about 0.33, so the clip rarely binds.
  - The reward noise ξ is drawn independently and never enters x, so there is no leakage by construction.
  - The empirical max \|corr\| matches what chance produces for the null correlation maximum: about 0.030–0.035 at n ≈ 12.6k, and about 0.021 at n = 25k.
- **D5/D6 (common random numbers and split-half):**
  - Determinism works. Joint presets 2 and 3 produced nearly identical runs.
  - Pairing gives no variance reduction for the learned arms. The cross-seed correlation is about +0.23 for 2S vs Joint and about −0.41 for 2S vs RF. In the positive control, by contrast, pairing is strong.
  - Within-arm and arm-demeaned r were both logged.
- **D2:** The ridge probe is fit on episodes 1–25 and scored on held-out episodes 26–50. Features are unstandardized with λ = 1, which is negligible at n ≈ 6.3k.
- **D1:** All 3 preset validation scores were logged.

### Every deviation and defect

**A. Deviations from the frozen spec.** The JSON field `"deviations": []` is incorrect; it should list at least A1–A4.

1. **Calibration followed neither registered path.** The spec allowed either a "3×2 batched" run or a sequential fallback. The log shows 3 presets run one after another at about 234 s each, which is 11.7 min against a 5 min budget. The fallback's 200-update throughput pilot (part of the KC3 clause) was never logged. Running all 3 presets is covered by the approved D1 check; running them sequentially without the pilot is not.
2. **"L2 1e-4" is implemented as AdamW decoupled weight decay.** Under Adam, decoupled decay is not L2 regularization.
3. **Weight-decay asymmetry.** In the Joint arm, the Q-networks sit in `critic_params` with `weight_decay=lambda_wd`. In 2S-WM and RF, the critics get `weight_decay=0.0`. The size is negligible, but it breaks parity.
4. **Asymmetry in the actor/critic heads.**
   - Joint's actor and critics receive 12.5k updates; the other arms' heads receive 10k.
   - The ingest interval is 4 for Joint vs 3 for the others, so the buffer fills at about 6.0k vs about 4.5k updates.
   - This complies with the spec's update counts and favors the null, so it is conservative.
5. **The NaN/Inf check is not "throughout".**
   - It runs only on end-of-stage losses, final weights, and the eval forward pass.
   - `port_r` is never checked.
6. **The reliability statistic differs from the spec's wording.** The spec says "across all 24 runs" (pooled). The code gates on the arm-demeaned value, which D5/D6 approved. Both fail, so the outcome is unchanged.
7. **The spec contradicts itself on runtime.** The header says 24 min; line 14 says 17 min. Actual runtime was 22.88 min. Calibration ran 2.3× over its budget.

**B. Design defects in the spec itself.**

8. **The reliability gate measures heterogeneity between seeds, not whether the metric is valid.**
   - An algorithm with zero seed variance scores r ≈ 0 at any eval budget. The deterministic Kalman positive-control policy would fail it.
   - RF, whose true between-seed variance is about 0, would fail at any N.
   - This is recorded as a defect, not a rescue. The gate was frozen and it failed.
9. **Underpowered at the minimum effect even if reliability had passed.**
   - With the observed SE of 0.041, a true Δ of 0.12 gives a noncentrality of about 2.9. Power at df = 7 is about 0.7.
   - Power is lower once all three KC2 conditions must hold jointly.
10. **The positive control is not representative.**
    - Its gap (0.54 Sharpe) is 2.7× the minimum effect (0.20 Sharpe).
    - The Kalman and degraded-Kalman policies share most of their action variance: their paired-difference SD is 0.103 Sharpe, against 0.176 per policy. The learned arms' paired-difference SD is about 0.20 Sharpe.
    - So the control certifies that the pipeline is correct. It does not show sensitivity at the minimum effect under learned-arm noise.
11. **The competence regime is not matched to the test regime.**
    - S* is 17.8 at high SNR vs 1.7 at low SNR.
    - Vanilla E2E is not one of the three arms after the line-8b swap.
    - The margin is thin.
12. **The JEPA pretext task is close to degenerate.**
    - `obs` and `next_obs` share 11 of 12 frames, including their observation noise η.
    - The predictor can minimize the loss by shift-predicting the shared frames, without denoising anything. Only the single new frame carries information about the latent dynamics.
    - This follows from the spec's own "next-latent" design.
13. **The λ_wd preset axis does nothing.**
    - AdamW shrinks weights by lr·wd per step. Over 12.5k steps that totals about 0.04% at wd = 1e-4 and 0.37% at wd = 1e-3. For 2S-WM Stage 1 it is 0.0075%.
    - Presets 2 and 3 produced nearly the same results: validation S_norm differs by 0.0015 / 0.0008, and R² by 0.0005.
    - The effective grid therefore has 2 presets, and the spec's "L2" is a no-op in both arms.
14. **γ = 0.95 on action-independent transitions.**
    - Actions do not affect the next state here, so the decision-relevant part of Q is myopic.
    - Bootstrapping adds a state-value nuisance term about 1/(1−γ) = 20× larger than the advantage.
    - The competence pass shows this is not fatal on its own. At low SNR it plausibly worsens the noisy readout. This is a hypothesis, not something the run demonstrates.
15. **The S_norm ≤ 1.05 leakage sentinel raises false alarms.**
    - The exact Kalman policy on seed 17 scores 2.0053 / 1.7073 = 1.175.
    - An honest agent at oracle level would breach the threshold in about 30% of runs.
    - It did not bind here.
16. **A ceiling control is missing.** No arm runs SAC on the exact Kalman features at low SNR. Without it, the failure cannot be attributed to the encoder vs the RL head (see anomaly A1).

**C. Not verifiable from the excerpt.**

17. **`evaluate_arm_batched` has no visible `@torch.no_grad()`.**
    - It calls `.cpu().numpy()` on outputs of modules that track gradients; the actor parameters always require grad. That call would raise an error.
    - So either the caller wraps the function (not shown), or the excerpt is not the code that actually ran.
18. **Many pieces are not shown:**
    - The construction of C. The scalar Kalman filter's r = σx² assumes CᵀC = I. The data corroborate this: positive-control Kalman Sharpe is 1.672 vs 1.707 analytic, a −0.6 SE gap.
    - The MC oracle's sample size.
    - How eval sets are built, i.e. whether eval episodes are shared across arms per seed.
    - The parity-check code, `sharpe_from_returns`, the SIGReg constants, the degraded positive-control policy, the split-half code, and the `Batched*` modules.

---

## 2. Effect vs. minimum effect and nulls

| Contrast | Observed Δ | Minimum effect | 95% t-CI | Two-sided permutation p | Seeds favoring 2S-WM | Reading |
|---|---|---|---|---|---|---|
| 2S − Joint (S_norm) | +0.070 | +0.12 | [−0.026, +0.167] | 0.141 | 7/8 | Below the minimum; CI covers both 0 and 0.12, so inconclusive |
| 2S − RF (S_norm) | +0.033 | +0.06 | [−0.072, +0.139] | 0.492 | 5/8 | The freeze-only null fully explains it |
| 2S − Static (Sharpe) | +0.113 | LB > 0 | [−0.015, +0.241] | 0.078 | 6/8 | Fails the primary test; bootstrap [0.014, 0.210] is secondary only |
| Floor: 2S-WM mean S_norm | 0.066 | ≥ 0.30 | [−0.009, +0.141] | — | — | **0.30 excluded** |

- **Joint-Reg-E2E is itself at the floor.** Its S_norm is −0.004, about the same as static. Beating Joint is therefore about the same as beating nothing.
- **The three arms cannot be told apart at this noise level.** Joint, RF, and Static are statistically indistinguishable from each other and from 2S-WM.
- **If KC1 had passed, all 9 KC2 checks would still fail.** The run would have been a KILL on KC2 (a), (b), and (c).
- **The floor failure does not depend on the reliability failure.** The floor test is about the mean level, which is estimated without bias under eval noise. The reliability gate is about ranking seeds.

---

## 3. Verdict: **INSTRUMENT-FAIL**

**Why.** KC1's reliability gate failed, which halts the run under the frozen rules. More fundamentally, the hypothesis was not tested:
- Every arm sits at S_norm ≤ 0.07, against an oracle of 1.0 and a floor of 0.30.
- The between-arm differences are the same size as the 50-episode eval noise.

**Cheapest instrument that could test it.** All of the following needs a new pre-registered Gate-2 spec; none of it amends this run.

1. **Oracle-feature SAC ceiling (about 3 min).**
   - Run the identical SAC head on the exact Kalman ẑ (4-d, frozen) at low SNR, 8 seeds, 10k updates, with the same buffer.
   - Evaluate on at least 1,000 episodes.
   - This one arm decides whether S_norm ≥ 0.30 is reachable by any encoder with 25k transitions.
2. **If the ceiling is below about 0.5, the scale is wrong.**
   - Recalibrate SNR or buffer size using the ceiling arm alone, for example σ_r ∈ {1.0, 0.5, 0.3} at about 2 min each.
   - Target a ceiling around 0.6–0.8, with Joint not saturated.
3. **If the ceiling is about 0.5 or higher, rerun the three arms.**
   - Fix the Joint preset at (1.0, 1e-4) and skip the 11.7-min calibration.
   - Raise N_EVAL_EPS to about 1,500–2,000, which divides eval-noise variance by 30–40. Generate eval data in chunks; 2,000 episodes is about 1.5 GB per seed in fp32.
   - Total about 12 min.
   - Separately, re-specify the reliability gate prospectively in terms of per-run eval SE or the ICC of paired differences (see B8).

---

## 4. Anomaly harvest

These patterns surprised me and survived at least one null. Log them as **new questions**, not as rescues.

- **A1. Readout efficiency collapses at low SNR.**
  - For a linear readout at low SNR (α² ≪ σ_r²), S_norm ≈ corr(a, ẑ). The probe therefore implies a ceiling of √R²: 0.39 for 2S-WM, 0.54 for Joint, 0.15 for RF.
  - Realized S_norm is 0.066 (17% of ceiling), −0.004 (about 0%), and 0.033 (22%).
  - At high SNR, the competence run realizes 0.83 against a 0.77 ceiling, about 107%. The approximation is looser there.
  - The gaps are more than 10 SE, so they survive the eval-noise null; they also survive the random-encoder null.
  - **Question:** Is the low-SNR failure in the reward-driven readout rather than the encoder? The oracle-feature SAC arm tests this.
- **A2. Decodability is not usability.**
  - Joint encoders decode the Kalman posterior better than 2S-WM on 7/8 seeds: ΔR² = −0.132, t-CI [−0.187, −0.077], permutation p = 0.0156.
  - Yet Joint's Sharpe is about 0, and below 2S-WM's on 7/8 seeds.
  - The R² difference survives the paired null. The Sharpe ordering does not (p = 0.14).
  - This is confounded: Joint received 5× more JEPA-gradient steps (12.5k vs 2.5k) plus critic gradients.
- **A3. Stage-1 features beat random on 8/8 seeds but stay weak in absolute terms.**
  - Every 2S-WM seed beats every RF seed: the minimum 2S-WM R² (0.062) exceeds the maximum RF R² (0.034). Permutation p = 0.0078, the minimum attainable.
  - But R² is only 0.156, even though the rank-4 signal subspace should be easy to find linearly: the per-dimension spike ratio 1/2.25 is far above the √(64/25k) ≈ 0.05 detection threshold.
  - **Question:** Does the 11/12-frame target overlap (B12) push JEPA toward encoding persistent noise?
- **A4. A 10× change in λ_wd had no effect (already explained).** The two presets differ by about 0.001, where about 0.12 would be expected if their noise were independent. CRN determinism plus negligible AdamW shrinkage explains this, so log it as defect B13, not as an open question.

These did **not** survive a null, so do not log them as findings:
- 2S-WM > Joint on 7/8 seeds (permutation p = 0.14; sign test p = 0.07).
- 2S-WM's per-arm split-half r of 0.52 (p ≈ 0.19).
- RF's spread being smaller than eval noise (χ²₇ p ≈ 0.18).
- MC and positive-control Kalman estimates both coming in below the analytic S* (−0.6 SE).
- Joint dropping from 0.095 on validation to −0.004 on test (consistent with winner's curse and noise).

---

## 5. Strongest positive observation

2S-WM is the only arm with any evidence of skill above the floor:
- It ranks first on Sharpe and beats Joint on 7/8 seeds (+0.070 S_norm, about +0.12 Sharpe; one-sided permutation p = 0.070).
- Against the static floor, its bootstrap CI is [+0.014, +0.210] with one-sided permutation p = 0.039.

All of this rests on secondary or one-sided statistics. None of it meets the frozen primary criteria.

The supporting results are statistically more robust:
- Stage-1 features carry Kalman-decodable signal on 8/8 seeds above random initialization (p = 0.0078).
- On the instrument side, the inference pipeline is accurate: the positive control recovered a 0.5394 gap against an analytic 0.5404, a 0.2% error.
