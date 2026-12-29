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
