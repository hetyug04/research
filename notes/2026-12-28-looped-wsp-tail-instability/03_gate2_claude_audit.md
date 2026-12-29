<!-- auditor: claude (effort=medium) -->

# Gate 2 Review: LoopedWSP Maze-Hard Tail-Instability Probe

## Instrument check (Q1)

| Component | Status | Problem |
|---|---|---|
| Positive control | Partial | PC(b) compares against `‖g(θ*_β)‖`. At calibrated θ* with `out.W *= 15`, loss is about 0, so this denominator is about 0 and the 10³× check passes trivially. PC(b) never confirms that Full-Dense has a ΔK effect (Γ_r ≥ 3), and that is the effect every arm is compared against. |
| Competence | Partial | PC(a) is clean, but it does not specify K. Clean θ* is never required to stay ≥ 0.95 at ΔK = 250, i.e. K ≈ 504, which is past every prior measurement. |
| Reliability | Weak | Split-half r ≥ 0.70 pooled across 18 (arm, seed) curves is driven by between-arm variance (Support-Only vs Full-Dense differ by orders of magnitude). It passes trivially and says nothing about within-arm reliability. PC(a) split-half at A = 1.00 is also vacuous. |
| Numerical gate | Fragile | JVP/VJP parity is fine at 1 step. The Arnoldi residual < 1e-2 gate is the main **spurious INSTRUMENT-FAIL** risk (B2). |
| Bracketing | Fragile | A 5-point grid "centered on each arm's window" cannot bracket both eps_50(0) and eps_50(250) when the ratio is large. Unbracketed counts as INSTRUMENT-FAIL, so the instrument fails exactly when the effect is strongest (B3). |

## Single most likely artifact (Q2)

**An incomplete Coord-Decoupled mask leaves a residual leakage path, which produces a false SIGNAL.**

The hand-listed mask (`W1, Wv, out.W, Wo, W2, b2, emb`) omits:
- `Wq` / `Wk` rows reading dims 1:3. Logit perturbations scale with values up to about 1682 and pass through softmax, which is the most sensitive path in the model.
- Any layer beyond L0.
- Norm gain/bias on dims 1:3, if the model has any norm.
- The nonzero entries that touch dims 1:3.

Any one of these keeps the ~1682-magnitude channel coupled to noise. The cliff then survives under the "strongest null" and gets read as intrinsic instability.

**Cheapest fix (free):** define the mask by rule, not by list. Zero noise on **every entry of every tensor whose input or output index is in {1,2,3}**, across all layers, including Wq/Wk, norm params and nonzero entries. Then assert `max|δ[mask]| == 0` for every tensor before each pass.

If the model has a LayerNorm whose statistics include dims 1:3, masking weights cannot remove that coupling. State this explicitly as an uncontrolled path. Do not add an arm for it.

---

## BLOCK-PROBE (3)

**B1. Coord-Decoupled mask completeness** (described above). It costs 0 s and directly decides whether SIGNAL can be interpreted.

**B2. ρ(J_fp) is incoherent as a SIGNAL criterion and fragile as a gate.**
- **Not a fixed point.** For perturbed θ, `h(R_conv)` from the clean run is not a fixed point of f_θ. ρ of a one-step Jacobian at an arbitrary state is not a stability statement.
- **Threshold inconsistency.** 1.005^150 ≈ 2.1, which cannot produce the required Γ_g ≥ 10×. Sustained 10× over 150 steps needs a per-step rate of about 1.0155 or more.
- **Mixed mazes.** With B = 2, J is block-diagonal, so Ritz values from the two mazes interleave.
- **Spurious fail risk.** A 20-step Arnoldi run on a 31.5k-dim non-normal J with complex, clustered outer eigenvalues will often miss the residual < 1e-2 target.

**Fix (narrows scope):**
- Demote Arnoldi ρ to a reported diagnostic and remove the residual gate from INSTRUMENT-FAIL.
- Replace the ρ criterion with the finite-time tangent growth rate over the actual tail, λ_FT = (1/150)·log‖J_{R+150}⋯J_{R+1} v‖, computed by chained JVP. Run B = 1 per maze and renormalize each step.
- Gate SIGNAL on λ_FT > 0, consistent with Γ_g.
- Normalize JVP/VJP parity by `‖u‖·‖Jv‖` instead of `|uᵀJv|`. Random u, v in 31.5k dims make `uᵀJv` near-cancelling and trip 1e-10.

**B3. Decision table and grid produce a false KILL or a spurious FAIL.**
- **KILL misattributes "no tail effect" to coordinate leakage.** "Median Γ_r < 3 under Coord-Decoupled" fires KILL even when Full-Dense also has Γ_r < 3. The region "Γ_r ≥ 3 but the growth criterion fails" has no defined outcome.
  - **Fix:** replace PC(b)'s ~0-denominator gradient check with **Full-Dense median Γ_r ≥ 3**, and treat failure as NO-TAIL-EFFECT, a third outcome distinct from KILL.
  - **Fix:** add an explicit INCONCLUSIVE cell. KILL then requires Full-Dense Γ_r ≥ 3 and Coord-Decoupled Γ_r < 3.
- **Bracketing.** Set each arm's targeted grid to span `[eps_50(250)/2, 2·eps_50(0)]` from the s=0 coarse scan.
  - **Fix:** treat one-sided censoring as a bound, not as INSTRUMENT-FAIL. If eps_50(0) is censored high, Γ_r has a valid lower bound, which is conservative for SIGNAL. For KILL, a censored value gives INCONCLUSIVE.
- **Clean tail check.** Add an eps = 0 row and gate clean A ≥ 0.95 at every ΔK. This is free because it reuses the same pass.

## DEFER (Gate 4)

- **Effectively 6/6 seeds.** With an exact two-sided sign-flip test at n = 6, any single negative seed gives p ≥ 4/64 = 0.0625. "≥ 5/6 seeds" is therefore redundant, and SIGNAL in practice requires all six seeds positive. State this; no fix is needed now.
- **Seeds-only resampling.** Seeds are the only resampling unit, and the 16 mazes are fixed. Maze heterogeneity is not inferred over.
- **Convergence-delay confound at ΔK = 0.** A perturbed model may converge after the clean R_conv(i). That lowers eps_50(0), which biases toward KILL. Report eps_50(25)/eps_50(250) alongside the main ratio as a cheap check; it is already read out.
- **Reliability metric.** Replace pooled split-half r with a within-arm, per-ΔK statistic.
- **Support-Only.** Keep its dual normalization as reporting only, not inference.
- **Calibration scope.** Whether `out.W *= 15` itself sets the cliff scale, and generalization beyond this checkpoint and task.

---

## Runtime verdict (Q4)

**The 31,500-dim state is not the runtime problem.** One JVP costs one forward-mode step, roughly 2–3× a forward step. That is about 5 ms at B = 2, from 6.29 s / (16 × 480) ≈ 0.82 ms per maze-step.
- Arnoldi plus parity: about 25 JVPs per point, plus about 0.4 s to reach h*, across 19 points, comes to ~10 s. The 0.6 min estimate is generous.
- The B2 replacement adds 150 chained JVPs × 19 points ≈ 15 s.
- **Do not materialize J.** A dense 31,500² fp64 matrix is 7.9 GB. Run the 20×20 Hessenberg `eig` on CPU.

| Item | Spec | Realistic |
|---|---|---|
| Scan passes (99 × ~6.6 s to K = 504) | 10.7 m | 10.9 m |
| Auto-extensions (unbudgeted, up to 15 × 2 pts) | 0 | 0–3.3 m |
| Union-span grid (B3) | n/a | +0–1.5 m |
| BPTT, 57 × 2.5 s | 2.4 m | **2.4 m only if the 2.4 s calibration was at K ≥ 404**. Otherwise, check memory: 900² fp64 attention per head per step × ~400 steps × B = 2 is about 5 GB per head, which risks OOM or needs checkpointing (~2×). |
| Overhead (warm-up, I/O, PC(a)) | 0.5 m | ~1 m |
| **Total** | 14.2 m | **~15–19 m** |

This fits under the 20 m cap, but with little margin. To recover about 0.8 m, drop ΔK = 75 from BPTT, since the decision only needs ΔK = 0 and 150. Also confirm the BPTT calibration K before launching.

---

## Verdict: **BLOCK**

All three blocks are narrowing or free fixes with no new arms and under 1 minute of added runtime:
1. Rule-based coordinate mask with an assertion.
2. Replace the ρ gate with λ_FT over the tail.
3. Full-Dense Γ_r ≥ 3 as the positive control, an INCONCLUSIVE cell, censoring as a bound, and a clean-tail row.

With these patches the spec is approvable as written.
