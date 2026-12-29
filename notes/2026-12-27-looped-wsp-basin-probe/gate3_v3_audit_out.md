<!-- auditor: claude (effort=medium) -->

# Gate 3 Blind Forensic Verdict: Surgical Retry v3.1

**Scope:** I audited only the pasted raw artifacts: Part A JSON, the extended parity / AdamW-1e-6 null JSON, the Part B stdout, `arm_b_runs.csv`, and `run_probe_v3_local.py:140-360`. I did not see the Part A source, `sample_unit_rel_noise`, `eval_model`'s head, or the constants (`ADAM_EPS`, `KEYS`, `CKPT_CHUNK`). Anything that depends on them is marked *unverified*. I recomputed every summary statistic (mean ρ, mean R, SE(R), class counts, R for s1 SGD) from the CSV, and all match the log.

---

## 1. Instrument: every gate, observed vs. frozen spec

| Gate (spec §) | Spec | Observed (worst case) | Result |
|---|---|---|---|
| PC(a) A_maze (§4) | ≥ 0.95 | 1.000 (n=64; cls_counts sum = 57,600 = 64×900 ✓) | PASS |
| PC(a) NaN/Inf | 0 | 0 | PASS |
| PC(a) split-half | ≤ 0.10 | 0.000 | PASS |
| PC(a) L_CE sanity | ≈ 1.11e-6 | 1.108e-6 | PASS |
| PC(b) rand-init t=0 finite | 0 NaN | L_0 = 1.666, finite | PASS |
| PC(b) A_15 | ≤ 0.05 | 0.000, nan_15 = 0, overflow = False | PASS (see dev. 14) |
| Parity θ*_β, test[0:8] | < 1e-10 | ≈ 4e-22 (1.1064735613661686e-06 vs 1.106473561366169e-06) | PASS |
| Parity θ*_β+ε*_0 | < 1e-10 | 0.0 (bitwise identical, 9.766338677906689e-03) | PASS (see anomaly 6) |
| K=25 HVP gate at ε*_0 | rel err < 1e-3, 0 NaN | 4.511e-9, nan = 0 | PASS |
| K=360 Lanczos θ*_β | ritz_res < 0.05 | 0.00223; Rayleigh 407.6508 vs T-eig 407.6500 (self-consistent) | PASS |
| Clean t=0 evals (§9) | 0 NaN | All Arm A/B t=0 evals finite | PASS |
| **Reliability (§8)** | ≥ 5/6 same class AND SE(R) ≤ 0.10 | Best = AdamW 1e-8 (mean ρ 0.9456). **2 Improved (s1, s3) / 4 Non-Rec (s0, s2, s4, s5) → agree 4/6**; SE(R) = 0.0176 | **FAIL** |
| *Reported, not gated:* Lanczos ε*_0 | ritz_res (report) | **0.4405**; h-consistency rel **1.077** | Invalid measurement |
| *Reported, not gated:* Lanczos ε*_1 | ritz_res (report) | **0.9925**; h-consistency rel **0.9996** | Invalid measurement |
| Runtime (§13) | hard cap ≤ 20 min | **Part B 22.40 min** (3.72 + 1.86 + 7.65 + 9.12); Part A 13.21 min → wall-clock 22.4 min | **BREACH** |

### Deviations from `gate2_spec_v3_1.md`

1. **Runtime cap breached:** 22.40 min against a ≤ 20 min hard cap (the spec estimated ~16.5). The Arm B sweep (7.65 min) and replicates (9.12 min) are each roughly 2× the implied budget.
2. **Seed 3 violates the A_0 bracket:** A_0 = 0.28125, outside [0.40, 0.70] (§7). `bisect_eps_seed` (`run_probe_v3_local.py:301-309`) runs 3 refinement tries and then returns an out-of-band ε* with no failure flag. The run proceeded silently. This is a code bug.
3. **The bisection searches on test[0:16], not test[0:32]** (`:268, :287-298`). The acceptance window is 0.43–0.67 on 16 mazes, and only the final check uses 32. This differs from §7.
4. **ε*_s does not equal the realized d_rel.** The ratio d_cal_0/ε* is 0.996, 1.007, 0.942, **1.212**, 0.987, 1.021 for s0–s5. The "matched ε" is therefore not the actual radius; s3 sits 21% further out, which partly explains its low A_0. `sample_unit_rel_noise` is not shown, so I cannot locate the normalization mismatch.
5. **The Arm B SGD grid was anchored to an invalid λ.** lam_eps0 = 4.05e15 comes from a Lanczos with ritz_res 0.44. On top of that, the T-matrix top eigenvalue (9.62e15) and the Rayleigh quotient (4.05e15) disagree by 2.4×, and the h=1e-10 vs h=1e-9 runs disagree by 108%. The FD-HVP operator is not a consistent linear operator at ε*_0, K=360. The resulting SGD LRs (2.5e-17 to 4.9e-16) produce d_move ≤ 3.3e-11, which is about 2e-6·ε*. **The SGD arm never left θ_0.** Its top grid LR (2.0×) has ρ = 1.0004 and does not diverge, so the SGD bracket fails on its own terms.
6. **The KC12(b) "≥ 10× λ_max amplification" condition (~1e13×) rests on these invalid Lanczos runs.** It cannot be counted as evidence.
7. **The K=25 HVP gate does not certify the K=360 FD-HVP.** At ε*_0 it passes at 4.5e-9 while K=360 Lanczos at the same point is incoherent. This is a structural gap in the spec, not a code bug.
8. **The Arm A directional null fired on a non-KC-relevant run.** It ran on SGD 1e-2 (lr·λ = 4.08, classical divergence), not on a curvature-safe run. At d_rel = 190, all 5 nulls are NaN with A = 0, which tells us nothing. The supplementary AdamW-1e-6 null at d_rel 1.457e-5 is an out-of-spec addition, and it is the useful one.
9. **Arm B AdamW selection landed on the grid floor (1e-8).** Every s0 AdamW LR worsened L_te (ρ = 1.085, 5.97, 54.9, 340), so the optimum may lie below the grid and the bracket is open at the bottom. "Best" here means "least harmful."
10. **Aggregates are outlier-dominated.** SGD mean ρ = inf and mean_dmove_over_eps = 3.4e6, both driven by the single s1 divergence. Median ρ for SGD is about 1.000. The final selection (AdamW) is unaffected.
11. **NaN reporting artifacts in `eval_model`.**
    - When logits are NaN, A_tok = 0.37604167498648167. This is the argmax-default class frequency, and the identical value appears in SGD 1e-2, all 5 of its nulls, and s1 SGD.
    - `max_logit_15` is reported as 0.0 in the same cases.
    - Both should be NaN or invalid, not numbers.
12. **Naming bug in `lanczos64`** (`:252-263`). The returned `lam_abs_max` is |Rayleigh(v)|, while `lam_max` is T's top eigenvalue, and `idx_abs` selects by |eig|. On a consistent operator these agree (θ*_β does). At ε*_0 they don't, which is a symptom of deviation 5.
13. **fp32 A_0 diagnostic** is logged as `nan` for s2–s5. The spec only requires s0 and s1, so these mean "not computed," but the label is misleading.
14. **PC(b) passes on the letter but is not a competence demo.** 15 AdamW steps raise L from 1.666 to 1.960 and grad norm from 133 to 2,338. A_15 ≤ 0.05 is satisfied trivially.
15. **Unverified items:**
    - `ADAM_EPS = 1e-12`.
    - The h used for the θ*_β Lanczos (spec says 1e-9; the code default is 1e-10).
    - Which data slice the Lanczos used (B=1, test or train).
    - The active-param masking inside `sample_unit_rel_noise`.
    - Any Part A code.
16. **Train-batch reuse:** `b0 = step*B % len(X_tr)` means every Arm B run trains on the same 30 train mazes. This is deterministic, which is good for comparability, but all seeds see the same batch-level gradient pathologies (see anomaly 2).

---

## 2. Effects vs. KCs and nulls

**Arm A (ε=0)**
- Curvature-safe SGD 1e-3 (lr·λ = 0.41): ΔA = 0, L falls 1.108e-6 → 6.2e-7.
- Sub-stability AdamW 1e-9 (ratio 0.84): ΔA = 0.
- **KC11(a)'s first clause is satisfied.** KC12(a) is not met: no curvature-safe run loses anything.
- The ejecting runs both match nulls:
  - SGD 1e-2 sits at lr·λ_cal = 4.08 > 2. This is textbook quadratic instability. The survivor at 2.5e-3 (lr·λ = 1.02 < 2) agrees.
  - AdamW 1e-6 (A goes 1.0 → 0, L = 0.037) is matched or exceeded by the static null at the same d_rel. −sign(g), +v_top, and −v_top all give A = 0 with L of 1.30, 1.02, and 1.68, which is **27–45× worse loss than the trained trajectory**. The gap is 0 pp, so the directional static curvature null fully explains the ejection.

**Arm B (ε*_s)**
- Best overall is AdamW 1e-8: mean ρ = 0.946, mean R = +0.026.
- KC11(b) fails (ρ ≥ 0.90). KC12(b), read literally, would fire: ρ ≥ 0.90, the bracket precondition is met through AdamW 1e-5's ρ = 340 > 1.5, and the "amplification" is ≥ 10×.
- That literal reading collapses under the reach/bracket null. The selected LR moves d_move ≈ 2e-7, which is **0.012·ε***, 8× below the 0.1·ε* reachability bar. The next grid LR (1e-7) does reach 0.15·ε*, and it degrades (ρ = 5.97).
- The grid has no LR that both moves meaningfully and does not eject. Arm A's AdamW null shows that sign-like displacement at this radius is statically destructive, so this pattern is what the directional curvature null predicts. No directional null was run at Arm B radii, so this is inferred, not measured.
- The SGD arm is uninformative by construction (deviation 5).

---

## 3. Verdict: **INSTRUMENT-FAIL**

The hypothesis was not tested to frozen standard. Three independent reasons:

1. **The §8 reliability gate failed**, which is a KC10 trigger. For the overall-best optimizer (AdamW 1e-8), only 4/6 seeds share a class (2 Improved, 4 Non-Recovered). SE(R) = 0.018 passes, but the class-agreement requirement does not.
2. **The Arm B precondition is broken.** Seed 3's A_0 = 0.281 is outside [0.40, 0.70] and was not caught. ε* is also not the realized radius (up to 21% off).
3. **The Arm B curvature instrument is invalid** (ritz_res 0.44 and 0.99, h-consistency around 100%). Both the SGD LR anchor and the KC12(b) amplification clause depend on it. In addition, the runtime hard cap was breached (22.4 > 20 min).

KC12(b) is met on paper, but it requires "instrument passes" and depends on the invalid λ_eps, so it does not count.

For context only, not as a verdict: **Arm A stands as a clean null result.** Curvature-safe runs lose 0 pp, and the one ejection is matched with a 0 pp gap by −sign(g)/±v_top. If Arm B were repaired and still gave nothing, the result would be KILL.

**Minimum fixes before a retry:**
- Hard-fail the bisection when A_0 is out of band, and bisect on realized d_rel rather than ε.
- Gate the ε-point Lanczos (ritz_res < 0.05 and h-consistency < 0.1). Otherwise anchor the SGD grid to λ_cal or to a measured train-batch gradient scale.
- Extend the AdamW grid below 1e-8.
- Add a matched-d_move directional null in Arm B.
- Bring the runtime under the cap.

---

## 4. Anomaly harvest (surprising patterns that survived at least one null)

1. **s1 SGD diverged at lr = 2.47e-17.** Here lr·λ_eps1 ≈ 0.012 and lr·λ_cal ≈ 1e-14, so every curvature estimate calls this run safe. Yet grad norm went from 3.4e4 to **4.6e20**, d_move reached 337, and the run overflowed.
   - On the same batches, AdamW (scale-invariant) survived even with g_last = 2.3e8.
   - *Survives* the curvature-safe-SGD null. The most likely explanation is that some train batch at the s1 point has an intrinsically enormous K=360 BPTT gradient that SGD takes raw and Adam normalizes away. Per-step g logs are needed to confirm.
2. **Same train batch, matched radius and test loss, 7 orders of magnitude apart in gradient.** At step 1, g = 4.2e5 (s0) vs 0.011 (s5), with L_0 of 9.0e-3 vs 1.07e-2. At θ*_β (Arm A), g = 0.0136. *Survives* the radius/calibration null. Caveat: Arm A uses B=1 on train[0] and Arm B uses B=2 on train[0:2], so the θ*_β comparison is not batch-matched.
3. **A tiny random perturbation destroys maze accuracy while token accuracy stays high.** At d_rel ≈ 1.5e-5, A_maze drops from 1.0 to about 0.3–0.7 while A_tok stays ≥ 0.997. Two random directions at the same radius give A = 0.9375 and 0.031.
   - *Survives* the calibration null: out.W×15 cannot change argmax.
   - Failures are a handful of sparse tokens per maze, consistent with K=360 loop sensitivity.
4. **The FD-HVP behaves well at K=25 and incoherently at K=360 on the same ε*_0 point.** At K=25 the relative error is 4.5e-9; at K=360 the 2.4× Ritz/Rayleigh gap and 108% h-dependence appear. *Survives* the fp64-precision null, since precision is clean at K=25. This points to depth-dependent non-smoothness rather than roundoff.
5. **On s0, Arm B AdamW harm is monotone and superlinear in LR** (ρ = 1.09, 5.97, 54.9, 340). There is no recovering window at any LR. This survives the too-small-step null, because 1e-7 and above reach the radius. It probably does *not* survive the directional static null (by analogy with Arm A), but that null was not measured.
6. **Bitwise-identical cross-device loss at ε*_0** (CUDA L4 vs ROCm), while θ*_β differs at the ULP level. It is not a gate failure, but I'd confirm that `parity_colab_eps0_L` was computed independently on Colab rather than copied from the local log.

---

## 5. Strongest observations

- **Strongest positive (for the hypothesis):** Anomaly 1. A curvature-safe SGD run at lr·λ ≈ 0.012 explodes from ε*_1, with gradient growth of about 1e16× within 15 steps. Quadratic curvature cannot explain this. It is a single seed, but it is the only observation in the data that a static-curvature account does not cover.
- **Strongest null-explaining:** The Arm A AdamW-1e-6 ejection is fully reproduced by static displacements at the exact matched d_rel. −sign(g), +v_top, and −v_top all give A = 0 with L of 1.02–1.68, against L = 0.037 for the trained trajectory. Meanwhile, a random direction at the same radius keeps A = 0.94. Ejection is directional static curvature, which is exactly the null. Arm A SGD backs this up: it is stable at lr·λ = 1.02 and diverges at 4.08, the classical 2/λ boundary.
