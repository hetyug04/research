<!-- auditor: claude (effort=medium) -->

# Gate 3 v3 Review: Surgical Retry Probe

## 1. Instrument check: are the 6 prior defects fixed?

| Prior defect | Status | Remaining loophole |
|---|---|---|
| Pure fp64 | **Fixed.** | None, as long as the fp32 A4 diagnostic never feeds a gate. |
| Converged K=360 Lanczos | **Fixed at θ\*_β only.** | The FD-HVP accuracy gate is at K=25, but the eigenvalues used are at K=360. Lanczos at eps\*_0,1 uses h=1e-10, has no gate, and its λ_max feeds SIGNAL 12(b). One mitigating point: a Ritz value is a lower bound on the true λ_max, so an amplification ratio is conservative in the numerator. → DEFER |
| Explicit LR sweeps | **Fixed in Arm A** (it brackets 1/λ = 2.45e-3). **Not fixed in Arm B** (see BLOCK-1). | The Arm B grid cannot reach the perturbation it is meant to undo. |
| 6 seeds, matched A_0 | **Fixed.** | The reliability gate's two classes do not cover every outcome. ρ<0.90 with −0.10 ≤ R<0 falls in neither class, which creates a small spurious INSTRUMENT-FAIL path. → DEFER |
| Directional static nulls | **Fixed.** −sign(g) is exactly the direction of Adam's first step, which is the right null. | Random-rel noise and d_rel should be masked to the 13,076 active parameters. Otherwise the random null spends radius on dead embedding rows. → DEFER |
| Finite depth-scaled init | **Fixed.** | PC(b) demands "A_maze = 0%" as a pass condition. Rephrase it as "≤ chance, finite". → DEFER |

## 2. Single most likely false positive: Arm B's LR grid makes SIGNAL 12(b) close to guaranteed

The SGD grid {1e-14 … 1e-8} tops out **5.5 orders of magnitude below** the measured stability LR at θ\*_β (2.45e-3). Here is how far each optimizer can actually move:

- **SGD:** lr·T·‖g‖ = 1e-8 · 15 · ‖g‖ ≈ 1e-7‖g‖.
- **AdamW at 1e-7:** this is sign-like, so at most about 1.5e-6 per coordinate, or ~1.7e-4 total over √13076 coordinates.

An eps\*_s that drops A_maze to 0.4–0.7 is almost certainly a relative perturbation of order 1e-2 or larger. Neither optimizer can travel even a small fraction of that distance.

The consequences chain together:
1. ρ_s ≈ 1.00 on all 6 seeds.
2. The reliability gate passes trivially, because the non-recovery is perfectly consistent and SE(R) ≈ 0.
3. The ‖g‖/L amplification clause (an OR branch) is easy to satisfy between a CE=1e-6 point and a CE=O(1) point.
4. The result is SIGNAL.

That is exactly the step-size artifact the KILL clause exists to exclude. The reliability gate does not catch it; it actually rewards it.

**Cheapest fix (no extra runs):**
- Anchor the Arm B grid to the measured λ_max(eps\*_0) from the Colab Lanczos run:
  - SGD lr ∈ {0.1, 0.5, 1, 2}/λ_max(eps\*_0)
  - AdamW ∈ {1e-6, 1e-5, 1e-4, 1e-3}
- Add a **reachability precondition** to 12(b): the best-LR run must satisfy ‖θ_15 − θ_0‖ ≥ 0.1·‖eps\*_s‖, **or** the top LR in the grid must diverge (a proven bracket). If neither holds, the outcome is INCONCLUSIVE, not SIGNAL.

## 3. Objections

### BLOCK-PROBE (3)

1. **Arm B LR grid is unreachable, giving a near-certain false SIGNAL.** This is §2 above. Fix: λ-anchored grid plus the reachability/bracket precondition.
2. **Runtime blows the 20-minute cap, and Part A has a cross-device data dependency.** Details are in §4. On top of the timing problem, the spec says "identical seeds", but CUDA and ROCm device RNGs produce different noise vectors. Colab therefore cannot regenerate eps\*_0,1 from a seed and scale.
   - Fix: generate all ε vectors with a CPU `torch.Generator`.
   - Local bisects s=0,1 **first** and writes `eps_s.pt` plus its scale to a shared Drive path.
   - Extend the parity gate to L(θ\*_β + eps\*_0) on both devices.
3. **The AdamW "sub-stability" label contradicts the spec's own bound.** The spec states the Adam stability bound as ~2.4e-9, but KC 11(a) and 12(a) define "sub-stability" as lr ≤ 1e-8, which is 4× above that bound. AdamW's ε is also unspecified. At θ\*_β, |g| is tiny, so the effective step is lr/(√v+ε) and the bound depends entirely on ε.
   - Fix: freeze ε (e.g. 1e-12, stated explicitly).
   - Restate the bound as lr·λ_max/(√v̂+ε) < 2 using measured v̂ at step 1, or just use lr ≤ 1e-9 in the KC.
   - The −sign(g) null partly protects 12(a), but the label must be self-consistent.

### DEFER (Gate 4)

- Add an FD-HVP self-consistency check at eps\*_0 for K=360: h=1e-10 vs h=1e-9 on v_top, relative error < 1e-2, at the cost of one extra HVP. Mark eps\* λ_max as a lower bound in the report.
- The ‖g‖/L amplification branch is weak at a CE≈1e-6 reference point. Prefer λ_max amplification only, or compare against a matched-loss reference.
- Reliability gate gap: assign ρ<0.90 with −0.10 ≤ R<0 to a class.
- Mask d_rel and random noise to the active parameters.
- PC(b) wording: change "=0%" to "≤ chance".
- The LMC barrier θ\*_β → θ_GD (15-step random-init) will trivially show a huge barrier and says nothing about the hypothesis. Drop it from the probe to recover about 3.6 minutes.
- Selecting by "strictly lowest L_te(15)" among near-identical tiny-LR runs is selecting on noise. This becomes moot once BLOCK-1 is fixed.

## 4. Runtime verdict: FAIL as written

Your measurements show linear scaling (B=1 2.54s, B=4 9.94s), so **Colab B=2 ≈ 5.0 s/step**. Evaluating test[0:32] costs 4×5.37 ≈ 21.5s on Colab and 4×2.38 ≈ 9.5s locally.

**Colab Part A**

| Item | Spec | Realistic |
|---|---|---|
| PC(a) + K=25 gate | 1.0m | ~1.0m ✓ |
| Rand-init GD | 1.8m | ~2.0m ✓ |
| Lanczos ×3 (20 HVP × 2 grads × 2.54s = 102s each) | 3.2m | **5.1m** |
| Arm A, 8 runs × (75s + 21.5s eval) + t=0 eval | 5.5m | **13.2m** |
| Directional nulls, 9 evals × 21.5s **per ejecting run** | | ~3.2m each; ~26m if all 8 eject |
| 10-pt LMC | (1.5m combined with nulls) | ~3.6m |
| **Total** | 13.0m | **~28m with one ejecting run** |

The eps\*_0,1 Lanczos runs also cannot start until local bisection has finished and the vectors have been transferred.

**Local Part B**

| Item | Spec | Realistic |
|---|---|---|
| Bisection, 6 seeds × ~6 evals × 9.5s | 2.8m | **5.7m** |
| s=0 sweep, 7 × 45s | 5.0m | 5.3m |
| Replicates, 10 × 45s | 6.7m | 7.5m |
| **Total** | 14.5m | **~18.5m**, no slack |

**Fix to fit within 20 minutes:**
- Run Arm A at **B=1** on Colab, which roughly halves step cost.
- Cut Arm A to 6 runs: SGD {1e-3, 2.5e-3, 1e-2}, AdamW {1e-9, 1e-8, 1e-6}. That is ≈ 6×60s ≈ 6m.
- Run directional nulls only for the **first KC-relevant ejecting run**, with 5 evals: −sign(g), ±v_top, 2 random. That is ≈ 1.8m.
- Drop LMC.
- Order Colab work as PC → Arm A → (eps\*_0,1 now available) → Lanczos. That comes to ≈ 1 + 2 + 6 + 1.8 + 5.1 ≈ **16m**.
- Locally, bisect s=0,1 first and push them to Drive at about 2 minutes in. Warm-start s≥1 bisection from eps\*_0's scale (3–4 evals per seed) to bring bisection to ≈ 3.5m, making Part B ≈ **16.5m**.
- Wall-clock ≈ 17m. This is tight but within the cap.

## Verdict: **BLOCK**

All three blockers are cheap edits that add no compute:
1. λ-anchored Arm B grid plus the reachability precondition.
2. CPU-RNG ε files with eps-point parity, plus the reordered and trimmed budget.
3. Freeze AdamW ε and make the "sub-stability" threshold self-consistent.

With those changes, I would approve v3.1 without another full audit.
