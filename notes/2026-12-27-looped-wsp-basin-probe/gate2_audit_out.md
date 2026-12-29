<!-- auditor: claude (effort=medium) -->

# Review: LoopedWSP Maze-Hard local-basin probe

## 1. Instrument check

| Element | Present? | Verdict |
|---|---|---|
| Positive control (a): θ* gives ≥95% A_maze, fp32 matches fp64 argmax | Yes | Good. It is the right prerequisite. fp32 drift over 360 loops with tensor norms around 841 is a real risk, and this gate tests it. "Converged mazes" is undefined (minor). |
| Positive control (b): random-init AdamW, 25 steps, gives 0% | Yes, but useless | It cannot fail and tells you nothing about this hypothesis. It costs about 3.3 min. **Cut it.** |
| Competence check | Yes | n=64 at ≥0.95 is adequate. Competence at this scale is the paper's claim, and PC(a) verifies it directly. |
| Reliability check | Yes, but badly designed | Pearson r on curves that sit constant at 100% is undefined (zero variance). In the KILL scenario it returns NaN and so INSTRUMENT-FAIL. It does not create false positives, so it is DEFER, but fix it cheaply (see DEFER list). |

## 2. Most likely false positive and cheapest null

**Artifact: AdamW's normalized step at a near-zero-gradient minimum.**

At θ*_β the loss is below 1e-3, so per-element gradients sit near Adam's ε. Adam then takes steps of about lr per parameter, in mostly noise-driven directions, regardless of curvature. Over 15 steps at lr=1e-3, tensors with RMS around 1 (W2, out) move about 1.5% relative. That equals static rel-noise ε of about 1e-2, which your own scan may show is already destructive.

So "ejection" can be fully explained by "the optimizer injected noise larger than the static fragility radius." That is not basin pathology.

**Cheapest null (≈0 extra cost):**
- Log the per-tensor relative displacement ‖θ_t − θ*_β‖/‖θ*_β‖ for each GD run.
- Compare A(θ_GD) against static-scan A at the matched relative radius.
- Ejection counts only if GD does at least 25 pp worse than random perturbation at the same radius, or if the event also occurs under curvature-safe SGD (lr = 1/λ_max(θ*_β)).

## 3. Objections

### BLOCK-PROBE (3)

**B1. The ejection arm is confounded with optimizer step size and LR choice.**
- Problem: a fixed SGD grid (1e-5, 1e-4) is not tied to λ_max. If lr > 2/λ_max, ejection is textbook overshoot. If lr ≪ 1/λ, nothing moves. AdamW ejection is the artifact described in §2.
- Fix (narrows scope):
  - Replace the SGD grid with a single lr = 1/λ_max(θ*_β, K=360), using the Lanczos estimate computed first.
  - Count AdamW ejection only after the matched-radius comparison against the static scan.
  - SIGNAL-by-ejection requires either the SGD run or matched-radius-excess AdamW.
- Cost: about 0 (reuses Lanczos and the static scan, and removes one SGD LR).

**B2. The non-recovery arm is confounded with step budget.**
- Problem: 15 steps × B=4 = 60 mazes at small LR, with exact-match over about 900 tokens. "Less than 50% recovered" is close to guaranteed even in a perfectly benign convex basin. It measures slow convergence, not pathology.
- Fix (narrows scope): non-recovery counts only if CE does not decrease (L_15 ≥ 0.9·L_0 under the best LR) or if A falls further. If CE is falling, label the run "inconclusive (budget)", not SIGNAL.
- Also choose the perturbation ε from the static scan so that A_0 lands in 20–80%. The fixed {1e-4, 1e-3} may land at 100% or 0%, making the arm vacuous.
- Cost: 0. Ad-hoc ε selection is free because the scan runs first.

**B3. The pathology qualifier has no baseline and is trivially satisfied.**
- Problem: an exact algorithmic BFS-style looped solution almost certainly runs with hard attention, so f_sat > 95% likely holds at θ* itself. "≥10× gradient/curvature" has no stated reference.
- Fix (narrows scope):
  - Pathology = ‖g‖ or λ_max at the perturbed or GD point ≥ 10× the value at θ*_β, at the same K and on the same mazes. Alternatively, a growth ratio K=360/K=25 that is ≥10× larger than θ*_β's own ratio.
  - Demote f_sat and f_dead to reported-only, not trigger criteria.
- Cost: 0. θ*_β is already measured.

### DEFER (Gate 4)

- **Reliability metric:** replace Pearson r on curves with an agreement rule: |ΔA_seed1 − ΔA_seed2| ≤ 10 pp, and λ_max within 2× across seeds. Constant curves break r.
- **FD-HVP gate as written fails by construction.** With h=1e-4 along a unit vector over 19,936 dimensions, per-entry perturbations are about 7e-7 against entries up to about 841. That is below fp32 resolution, so the gate reports INSTRUMENT-FAIL spuriously. Run it at K=25 with per-tensor relative h (about 1e-3·RMS), or in fp64. This is mandatory for feasibility but does not affect positive interpretability.
- **12-step Lanczos Ritz residual < 5e-2** may not converge in fp32 for a clustered top spectrum. Report the residual and do not gate on it, or allow 20 iterations at K=25 only.
- **Raw-θ* runs (4):** they demonstrate the calibration artifact, which the null already removes. Not needed for a positive result.
- **WD contrast and iso-noise contrast (2 runs).**
- **LMC barrier:** compute only for runs that eject (at most 2).
- **out.W ×15 calibration:** "identical recurrent dynamics" holds only if the readout is not fed back into the loop. Confirm this from the code in the dry-run.
- "Converged mazes" in PC(a) needs a definition.
- The full depth sweep across 7 K values with Lanczos at each; keep gradient norms across K, which are cheap.

## 4. Runtime sanity check: the spec does not fit

**Throughput model.** The measured 4.2 s/step at B=8, K=350 is about 10× slower than FLOP-bound. Rough count: about 100 MFLOP/loop/sample, about 1.2 TFLOP per step including recompute, against roughly 3–5 effective TFLOPS on RDNA2 fp32. So the run is launch- or overhead-bound across about 360 loops × many small kernels, and **B=4 will cost about the same, roughly 4 s/step.** The spec's 7.5 min for 210 GD steps implies 2.1 s/step, which assumes linear-in-B scaling that will not happen.

| Item | Spec | Realistic |
|---|---|---|
| 14 GD runs × 15 steps (210 steps) | 7.5 min | ~14 min, plus per-checkpoint evals ~1–2 min |
| Random-init PC (50 steps) | 3.0 | ~3.3 |
| Lanczos: 12 HVP × 7 K × 2 seeds (Σ K ≈ 2.2× K=360) | 3.0 incl. FD | ~9 min if double-backward even fits |
| Remaining items | ~1.3 | ~3 |
| **Total** | **14.8** | **~30 min. Over the cap.** |

**VRAM.** Attention probabilities are 4×900×900×4 B ≈ 13 MB per loop per sample. At B=4 and K=360 that is about 19 GB without checkpointing, so per-loop checkpointing is mandatory for GD. That part is fine: hidden states are about 180 MB.

The problem is **autograd HVP** (create_graph through checkpoint, which needs `use_reentrant=False`). It retains the recomputed backward graph across all 360 loops, roughly 5–15 GB even at B=1, which means **likely OOM on 12 GB.**

Fix: use a gradient-difference HVP, Hv ≈ [g(θ+hv) − g(θ−hv)]/2h with per-tensor relative h. It needs only first-order memory and costs 2 steps per HVP. Validate it against autograd HVP at K=25 only.

**Disk I/O.** Negligible: the 19,936-param npz plus about 64 CSV rows.

**Required cuts and revised budget (≈4 s/step):**

| Item | Min |
|---|---|
| Dry-run, including a readout feedback check | 1.0 |
| PC(a): fp32 on test[0:64], fp64 on 16 mazes | 1.5 |
| Static ε-scan: 8 ε × 3 seeds × 32 mazes, forward only | 1.0 |
| Lanczos at θ*_β, K=360: 12 grad-diff HVPs (needed for SGD LR) | 1.6 |
| GD at θ*_β, ε=0: AdamW {1e-4, 1e-3} + SGD 1/λ = 3 runs × 15 steps | 3.0 |
| GD at θ*_β + ε* (from scan): best AdamW × 2 seeds + SGD 1/λ = 3 runs | 3.0 |
| Evals at t ∈ {0, 5, 10, 15} on 32 mazes | 0.6 |
| Lanczos at the perturbed or GD point, K=360; both points at K=25; ‖g‖ across 7 K | 2.3 |
| FD and autograd HVP gate at K=25 | 0.2 |
| LMC barrier, ejecting runs only | 0.7 |
| **Total** | **≈15 min** |

Removed: random-init PC, 4 raw-θ* runs, 2 contrast runs, the second perturbation ε, and the full-K Lanczos sweep.

## Output

**BLOCK-PROBE:**
- **B1:** Ejection is confounded with Adam's noise-step size and an LR not tied to λ_max. Fix: SGD lr = 1/λ_max plus a matched-radius comparison with the static scan. Cost ≈0.
- **B2:** Non-recovery is confounded with the 15-step budget. Fix: require CE non-decrease, and pick ε* from the scan. Cost 0.
- **B3:** The pathology trigger has no baseline, and f_sat is trivially true at θ*. Fix: ≥10× relative to θ*_β at the same K, with f_sat reported only. Cost 0.

**DEFER:** reliability metric (use agreement, not r), FD-gate precision fix, Lanczos residual gating, raw-θ* runs, WD and iso contrasts, LMC on non-ejecting runs, full-K Lanczos sweep, readout-feedback assumption, "converged" definition.

**Runtime verdict:** As specified it takes about 30 min, not 14.8. The step cost is overhead-bound and does not scale with B, and autograd HVP at K=360 likely OOMs. The cut plan above comes to about 15 min with a grad-difference HVP.

**BLOCK.** It becomes APPROVE once B1–B3 are adopted and the cut plan is applied. All three fixes are zero-cost narrowings.
