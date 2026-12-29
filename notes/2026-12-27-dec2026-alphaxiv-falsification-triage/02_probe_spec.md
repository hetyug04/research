# Gate 2 Bounded Probe Spec: `dec2026-alphaxiv-falsification-triage` (2026-12-27)

- **Overall Gate 1 Verdict:** `READY_FOR_AUDIT`
- **Winner Axis:** `axis-4-low-snr-two-stage-regularization`
- **Target Hardware:** Colab L4 (24GB, fp32)
- **Estimated Probe Time:** 24 min
- **Cross-Family Audit Status:** `REVISED_AFTER_BLOCK`

## Final Probe Spec (<=15 Lines)
```text
1. Task & Oracle: Calibrated low-SNR exogenous latent-factor Merton/LQG portfolio MDP (zero-mean 4D VAR(1) z_t with rho=0.75 and zero unconditional drift so best constant allocation in [-1,1]^4 has analytic S_static=0, noisy obs x_t in R^64 stacked over window W=12, action a_t in [-1,1]^4, T=252 steps/ep; exact Kalman-Bayes oracle Sharpe S* calibrated in [1.6, 2.0]).
2. Architecture & Parity: Identical 3-layer MLP encoder (~230K params, d_z=16, fp32) + SAC actor/twin-critics across all 3 arms (2S-WM, Joint-Reg-E2E, Random-Frozen); identical 25k exogenous transition buffer (matching arXiv:2606.10448), batch=256, 16 vec envs; 12.5k total gradient updates for 2S-WM (2.5k Stage-1 + 10k Stage-2 SAC) and Joint-Reg-E2E, and 0 Stage-1 + 10k Stage-2 SAC updates for Random-Frozen.
3. Hypothesis & Min Effect: Two-Stage Frozen Predictive World-Model (2S-WM: 2.5k Stage-1 EMA-target JEPA next-latent prediction + SIGReg lambda=0.1 + L2 1e-4, then encoder frozen for 10k Stage-2 SAC) beats Joint-Reg-E2E by Delta_S_norm >= +0.12 (~+0.20 Sharpe, >=65% of arXiv:2606.10448's +0.31 FPQC-SAC gap) via RL-gradient decoupling, beats Random-Frozen by Delta_S_norm_RF >= +0.06 (ruling out freeze-only regularization), clears absolute floor mean S_norm(2S-WM) >= 0.30, and beats analytic S_static.
4. Metric Formula: Out-of-sample annualized Sharpe S = sqrt(252)*mean(r)/(std(r)+1e-8); oracle-normalized S_norm = S/S*; paired seed-k effects: Delta_S_norm = mean_k(S_norm_2SWM(k) - S_norm_JointRegE2E(k)), Delta_S_norm_RF = mean_k(S_norm_2SWM(k) - S_norm_RandomFrozen(k)), and Delta_S_static = mean_k(S_2SWM(k) - S_static).
5. Positive Control (Pipeline, Non-Circular): Run the analytic Kalman policy vs. a degraded Kalman policy (posterior mean + calibrated noise, true gap >= +0.20 Sharpe) through the identical 50-episode eval and primary paired-CI code across the 8 seeds; primary 95% paired t-CI must recover the gap with LB > 0 (and exact permutation p < 0.05).
6. Competence Check (n=50): On a matched high-SNR regime (10x lower obs/reward noise, 2 seeds), Vanilla E2E SAC must achieve S_norm >= 0.80 (>=80% of exact Kalman-Bayes oracle S*) across n=50 held-out episodes.
7. Reliability Check: Split the 50 held-out eval episodes into disjoint 25/25 halves across all 24 low-SNR runs (3 arms x 8 seeds); require split-half Pearson r(S_Half1, S_Half2) >= 0.70.
8. Decisive Nulls (Joint-Reg-E2E & Random-Frozen): (a) Joint-Reg-E2E: identical encoder/data/12.5k updates trained jointly with SAC + matched JEPA + SIGReg(0.1) + L2, best of 3 presets (lambda_aux, lambda_wd) in {(0.1,1e-4),(1.0,1e-4),(1.0,1e-3)} on 2 separate val seeds (drop (0.1,1e-4) under sequential fallback); (b) Random-Frozen: random-init frozen encoder (0 Stage-1) + 10k Stage-2 SAC on the same 8 seeds, replacing Vanilla-E2E. (Defer FinRL 6-asset, spectral decay, PPO to Gate 4.)
9. Sample Size & Inference: n=8 paired test seeds (resampling unit = seed), 50 fixed held-out episodes (12,600 return steps) per run; primary inference = exact paired sign-flip permutation test (2^8=256 flips, min two-sided p=0.0078, alpha=0.05) + 95% paired t-interval (df=7); 10,000-resample paired percentile bootstrap reported as secondary only.
10. Frozen Numerical Gates: fp32 throughout; 0 NaN/Inf in weights/losses/returns; analytic vs. MC Kalman oracle |S*_MC - S*|/S* <= 0.05; exact +/-0% encoder param parity across all 3 arms, +/-0% total update parity (12.5k) between 2S-WM and Joint-Reg-E2E, and 10k Stage-2 SAC parity between 2S-WM and Random-Frozen.
11. KC1 (Instrument): Any numerical gate fail, high-SNR S_norm < 0.80, split-half r < 0.70, or Kalman vs. degraded-Kalman Positive Control primary t-CI LB <= 0 (or exact perm p >= 0.05) => INSTRUMENT-FAIL (halt).
12. KC2 (Effect / Null): Fail if (a) Delta_S_norm < +0.12 or paired t-CI LB <= 0 or exact perm p >= 0.05 => KILL (regularization/auxiliary-loss artifact); (b) Delta_S_norm_RF < +0.06 or paired t-CI LB <= 0 or exact perm p >= 0.05 => KILL (FREEZE-ONLY); or (c) mean S_norm(2S-WM) < 0.30 or Delta_S_static paired t-CI LB <= 0 or exact perm p >= 0.05 => KILL (floor/no-learning fail).
13. KC3 (Budget): Wall-clock exceeds 30 min cap (hard halt at 1.5x = 36 min), or sequential-fallback 200-update throughput pilot projects >28 min => STOP (cost).
14. Runtime Estimate (Colab L4 24GB fp32, Total = 17 min, seed-batched via stack_module_state+vmap or batched linear layers): (a) Setup + Kalman oracle/pos-ctrl + high-SNR competence (2 seeds): 4 min; (b) Joint-Reg-E2E calibration (3 presets x 2 val seeds batched; sequential fallback: 2 presets after 200-update pilot): 5 min; (c) Main 3-arm x 8-seed seed-batched runs (1 batched run/arm): 6 min; (d) Held-out eval, split-half r, perm/t-CI/bootstrap & log: 2 min.
```

## Cross-Family Adversarial Audit Raw Report
<!-- auditor: claude (effort=high) -->

## Instrument check

| Component | Present? | Valid? |
|---|---|---|
| **Positive control** (§5) | Yes | **Circular.** It gates on the treatment arm itself (2S-WM > Vanilla). It never shows that the 8-seed × 50-episode instrument can detect a known 0.20-Sharpe gap from an independent source. It also mislabels a negative treatment result as INSTRUMENT-FAIL (KC1). |
| **Competence check** (§6) | Yes | Partial. It shows the SAC pipeline works at high SNR. It does not show that any arm extracts low-SNR latent signal within 25k transitions, which is the prerequisite the claim depends on. |
| **Reliability check** (§7) | Yes | Weak but acceptable. Pooled Pearson across 3 arms is inflated by between-arm spread. It also measures only eval-episode noise, not seed noise. |

**Is the model competent at the prerequisite at this scale?** This is unverified. 25k transitions is about 99 episodes. The input is 768-dim. Per-step SNR is about S*/√252 ≈ 0.11–0.13. At that SNR a 230K-param encoder trained through critic gradients will very likely overfit noise. This regime is exactly where the most likely artifact lives.

## Single most likely false-positive artifact

**Freezing works as a capacity regularizer, not as a predictive world model.** With ~99 episodes of near-noise rewards, any arm that stops critic gradients from reaching the 230K-param encoder will beat an arm that lets them through. That holds even if the frozen features carry no latent-factor information. Joint-Reg-E2E controls for the presence of the auxiliary loss. It does not control for freezing.

**Cheapest null:** a random-init frozen encoder (same architecture, 0 Stage-1 updates, 10k Stage-2 SAC updates). It is cheaper than any existing arm because there is no encoder backward pass.

---

## BLOCK-PROBE list (3)

**B1. Freeze-as-regularizer confound is untested** (random-frozen is deferred to Gate 4, but it is the decisive null).
- **Fix (narrowing swap):** Replace the Vanilla-E2E arm with a Random-Frozen arm on the same 8 seeds. Vanilla is a strictly weaker null than Joint-Reg, and as a positive control it is circular, so dropping it costs no interpretability.
- Add to KC2: 2S-WM − RandomFrozen must have Δ_S_norm ≥ +0.06 and paired CI LB > 0. Otherwise the result is "FREEZE-ONLY", not a world-model win.
- Replace §5 with a free pipeline positive control: run the analytic Kalman policy and a degraded Kalman policy (posterior mean plus calibrated noise, true gap ≥ 0.20 Sharpe) through the same eval and CI code on the same 50 episodes. The CI must recover the gap with LB > 0.
- **Runtime:** about −1 to −2 min net, since a frozen-random run takes ~38s vs ~57s for a Vanilla run.

**B2. "Less-bad" artifact: there is no absolute floor.** Δ_S_norm ≥ 0.12 can be satisfied when 2S-WM ≈ 0.05 and Joint-Reg ≈ −0.07. That outcome is two non-learners, one of them overfit, and it says nothing about latent inference. The spec also never states the unconditional drift, so a static or buy-and-hold allocation might score non-trivially with no timing at all.
- **Fix:** Pre-register two conditions:
  - mean S_norm(2S-WM) ≥ 0.30;
  - paired CI LB of S_2SWM − S_static > 0, where S_static is the best constant allocation within the same [−1,1]⁴ box, computed analytically.
- If the latent is zero-mean, S_static ≈ 0. State this in the spec.
- **Runtime:** ~5 s.

**B3. Percentile bootstrap at n=8 undercovers.** Effective coverage is roughly 88–90%, which makes the one-sided false-positive rate about twice nominal. The CI-LB > 0 kill rule is the main false-positive guard, so this matters directly.
- **Fix:** Use an exact paired sign-flip permutation test (2⁸ = 256 flips, minimum two-sided p = 0.0078) together with a paired t-interval (df = 7) as the primary inference. Keep the bootstrap as a secondary report.
- **Runtime:** ~0 s.

## DEFER list (Gate 4, or free hygiene to adopt now)

- **D1. Joint-Reg preset selection on 2 val seeds is close to random at this SNR.** That risks a mistuned null and an inflated Δ. Free now: log the val scores for all 3 presets. If the top two are within one val-SE, flag it in the writeup.
- **D2. Linear-probe R² of encoder features onto the Kalman posterior mean** for 2S-WM, Joint-Reg and Random-Frozen. This is ridge regression on held-out data and takes seconds. It is the direct mechanism check for "RL-gradient decoupling": Joint R² < 2S-WM R² supports the claim. Recommended, free, not required for a positive result.
- **D3. Oracle S* must be computed under the same [−1,1]⁴ clip as the policies.** Otherwise S_norm is capped below 1 and the high-SNR 0.80 gate can produce false INSTRUMENT-FAILs.
- **D4. Leakage sanity gate:** S_norm ≤ 1.05 for every run. Also assert that x_t contains no information about R_{t+1}. Free.
- **D5. Common random numbers:** use identical held-out return paths across arms within each seed, so eval noise cancels in the pairing. Free; confirm it is implemented.
- **D6. Split-half r:** compute it within each arm (or on arm-demeaned scores). Pooled-across-arms r is inflated.
- **D7. Relabel KC1:** after B1 there is no circular positive control. If any retained gate depends on treatment performance, route its failure to KC2, not to INSTRUMENT-FAIL.
- **D8.** FinRL 6-asset, spectral decay, PPO, and the λ-sweep on 2S-WM all stay deferred, as specified.

## Runtime verdict: **OVER CAP as specified (~32–35 min realistic)**

- **Hardware is not the constraint.** The models are ~230K params at batch 256 in fp32. L4 fp32 throughput (~30 TFLOPS) is irrelevant here, and fp64 is irrelevant too: the 4-D Kalman/Riccati oracle runs on CPU numpy in milliseconds. VRAM use is ~77 MB for the buffer. Disk I/O is nil. Eval batches 50 episodes × 252 steps, so it takes under 1 s per run.
- **The real bottleneck is Python and kernel-launch overhead.** Eager PyTorch SAC (twin critics, actor, α, Polyak targets) typically runs at about 150–300 updates/s. The spec's 40 s/run implies ~312/s, which is optimistic. Joint-Reg also adds JEPA plus an EMA target every step, so it runs about 1.3× slower.
- **The estimate is internally inconsistent.** (b) budgets 6 Joint-Reg runs, the slowest arm, at 30 s each, while (c) budgets 40 s per run.

Realistic sequential eager estimate:

| Step | Time |
|---|---|
| Setup / imports / Colab attach | 2 min |
| High-SNR competence, 2 runs | ~2 min |
| Joint-Reg calibration, 6 × ~70 s | ~7 min |
| Main runs: Joint 8 × 70 s + Vanilla 8 × 57 s + 2S-WM 8 × 45 s | ~23 min |
| Eval, CIs, logging | ~1 min |
| **Total** | **~35 min** |

With the B1 swap, main runs drop to ~20 min and the total is ~32 min. That still exceeds the 30-min cap.

**Required cut:**
1. **Seed-batch training.** Stack the 8 seeds' parameters with `torch.func.stack_module_state` plus `vmap`, or use ensembled linear layers, and run one process per arm. Launch-bound workloads batch almost for free, so main runs drop to about 4–6 min.
2. **Fallback if seed-batching isn't feasible:** cut calibration to 2 presets, dropping (0.1, 1e-4) since it matches 2S-WM's Stage-1 weighting least well, and add a 200-update throughput pilot in setup. If the measured rate projects above 28 min, abort before the main runs.

Projected with fix 1 plus B1: about 15–18 min.

---

**Summary:** The probe is close. All three BLOCK fixes cost ≤ 0 runtime. The swap (B1) removes the decisive confound, and B2/B3 close the cheap false-positive paths. Runtime needs seed-batching or a measured-throughput abort gate to stay under 30 min.

`VERDICT: BLOCK`

