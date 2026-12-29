<!-- auditor: claude (effort=medium) -->

# Gate 3 Blind Forensic Verdict: `looped-wsp-tail-instability`

**Verdict: KILL (NO-TAIL-EFFECT)**

The Full-Dense arm has median Γ_r = 1.60×. Zero of six seeds reach 3.0×, and the maximum is 2.16×. Under the frozen KC 11, this kills the hypothesis. A small, real tail effect exists, but it is below the pre-registered minimum effect. It must not be salvaged.

---

## 1. Instrument audit

### Frozen gates: observed vs. spec

| Gate | Spec | Max / worst observed | Status |
|---|---|---|---|
| PC(a) `test[0:64]` K=360 fp64 | A ≥ 0.95, 0 NaN | A = 1.0000, nan = 0 | PASS |
| Clean tail `test[0:32]` fp64, all 5 ΔK | A ≥ 0.95, 0 NaN | min A = 1.0000 at every ΔK, nan = 0 | PASS |
| Full-Dense PC(b) eps₅₀(150) | ≤ 3e-5 | max 2.301e-5 (s=5); median 2.038e-5; coarse s=0 8.269e-6 | PASS (0.11 dex margin at worst seed) |
| JVP/VJP transpose parity fp64 | < 1e-10 | 3.201e-18 | PASS |
| fp32-vs-fp64 parity (s=0, 3 arms, 5 ΔK) | ≤ 0.0625 | 0.0312 (Full-Dense, ΔK=150; one maze of 32 flipped); CD and SO 0.0000 | PASS |
| Split-half reliability at ΔK=150 | median ≤ 0.30 dex | FD median 0.0174 (max 0.082); CD median 0.0269 (max 0.050) | PASS |
| `max\|δ[coord_mask]\| == 0` | must be 0 | **Not logged anywhere** | UNVERIFIED |
| NaN: λ_FT JVPs and BPTT | 0 | all `nan=False` | PASS |
| NaN: "all eps ≤ eps₅₀ evals" | 0 | **Not logged** in the coarse or union-span scans | UNVERIFIED |
| Bracketing | union-span `[eps₅₀(250)/2, 2·eps₅₀(0)]` | every row labelled `(b)`; see deviations D3 and D4 | PASS as labelled, labels suspect for CD |
| Wall-clock | ≤ 20 min hard cap | 12.34 min | PASS (but overran the v2.1 estimate of 7.5–9.0 min by 37–65%) |

Every logged gate passes at its frozen tolerance. Two KC 10 gates cannot be confirmed from stdout (D1). The KILL depends only on the Full-Dense arm, which does not depend on the coordinate mask. It would still fall to INSTRUMENT-FAIL if the mask assertion was not actually enforced.

### Deviations and subtleties

**D1. Coordinate-mask assertion not evidenced.**
- KC 10 lists `max|δ[coord_mask]| > 0` as an INSTRUMENT-FAIL trigger, but the log never prints it.
- If it was a hard `assert`, then the run completing implies it passed. That needs confirmation from source, which is outside this blind audit.
- The active count of 10,043 matches the amendment.

**D2. Support-Only perturbs 530 parameters, not the frozen 932.**
- The spec says 13,076 − 12,144 structural zeros = 932 nonzero weights. The log header says `'Support-Only': 530`.
- The Support-Only contrast therefore does not match the spec. It is a reported-only arm, so this does not change the verdict, but every Support-Only number below is off-spec.
- The spec also required Support-Only to be reported "at matched global d_rel AND eps_entry". Only one eps is logged.

**D3. The union-span formula was not applied as frozen.**

| Arm | Logged span | Frozen formula would give | Factors actually used |
|---|---|---|---|
| Full-Dense | [2.19e-6, 4.33e-5] | [2.74e-6, 3.46e-5] | ÷2.5 / ×2.5 |
| Coord-Decoupled | [3.00e-6, 4.33e-5] | — | ÷2.5 / ×2.5 |
| Support-Only | [7.05e-6, 7.05e-5] | — | ÷2.5 / ×4 |

The spans are wider than frozen. That is conservative for bracketing, but it is still a deviation.

**D4. Coord-Decoupled eps₅₀(0) is probably censored high but labelled `bracketed`.**
- s=2 and s=3 both give exactly 7.500e-5 for ΔK=0 and ΔK=25. s=5 gives 7.500e-5 at ΔK=25 and 7.780e-5 at ΔK=0.
- An identical value repeated to four significant figures is a grid-edge signature.
- These values also exceed the logged CD union upper bound of 4.33e-5. So the grid actually used is not the logged one.
- Per spec, these Γ_r values (2.43, 2.38, 2.33) should be treated as lower bounds. The `st_dK0_list` status flags are therefore unreliable for CD.

**D5. The coarse-scan eps₅₀ estimator is internally inconsistent and appears to snap to grid points.**
- 1.732e-5 is the geometric mean of 1e-5 and 3e-5. Full-Dense and Coord-Decoupled both report eps₅₀(0) = 1.732e-5, and CD reports eps₅₀(0) = eps₅₀(150) = 1.732e-5.
- The parity stage evaluates directly at these points, and the results contradict them:
  - CD at 1.732e-5 gives A(0) = 1.0 and A(150) = 0.0. These cannot both be 50% crossings.
  - FD at its "eps₅₀(150)" = 8.269e-6 gives A(150) = 0.94, not ≈ 0.5.
- The same seed (s=0) gives different eps₅₀ values across stages:

| s=0, Full-Dense | Coarse | Union-span |
|---|---|---|
| eps₅₀(0) | 1.732e-5 | 1.492e-5 |
| eps₅₀(250) | 5.477e-6 | 7.506e-6 (0.14 dex apart) |
| Γ_r | **3.16×** | 1.99× |

- A residual inconsistency remains even in the union-span stage. Union gives CD s=0 eps₅₀(25) = 1.730e-5, yet direct evaluation at 1.732e-5 gives A(25) = 0.906. This suggests the noise realization or the d_rel rescaling differs between stages.
- The split-half gate checks reproducibility across maze subsets, not across estimator runs. So it does not catch this.

**D6. The parity gate was evaluated at the wrong eps.**
- The frozen gate says "at eps₅₀(150)". Because of D5, it ran at the miscomputed coarse values.
- It still sampled transition-region accuracies (FD A from 1.0 to 0.31; CD from 1.0 to 0), so it remains informative.
- The amendment's pre-run claim of "0.0000 acc diff" did not hold exactly: 0.0312 was observed at FD ΔK=150.

**D7. Seed s=0 was re-scanned on the union-span grid.**
- §9 implies s=0 comes from the coarse scan and the union grid covers s=1..5.
- This does not affect the verdict. Substituting coarse s=0 (Γ_r = 3.16×) gives FD Γ_r = {3.16, 1.69, 1.37, 1.51, 2.16, 1.28}, whose median is still **1.60×**.

**D8. BPTT used a common K, not per-maze K_i.**
- The θ* row shows K = 226 → 376 for B=2, while `train[0:2]` has R_conv = [226, 220].
- Maze 1 is therefore read out at ΔK = 6 and ΔK = 156, not 0 and 150. This is minor.

**D9. Only 4 mazes were cross-checked for R_conv.**
- The log shows `run_grid match=4/4`. §3 requires R_conv via `run_grid.solve` for every maze.
- Observed max R_conv is 240 (spec said 220–254), so the forward horizon is about 490, not 504. Benign.

**D10. Split-half partition for n=32 is unstated.**
- The spec defines halves as `test[0:8]` vs `test[8:16]`, with n=16. The amendment raised n to 32 without redefining the halves.

**D11. Realized d_rel per arm is never logged.**
- "Matched exact global active d_rel" cannot be verified.
- Arms with different supports receive very different per-entry noise at matched d_rel. This is a confound for any cross-arm radius comparison, including A2 below.

**D12. Benign warnings.**
- The `torch.jit.script` FutureWarning and the cuBLAS "no current CUDA context" warning are benign. Neither produced NaN.

**D13. Runtime accounting.**
- The listed stages sum to 10.66 min. About 1.7 min (R_conv, PC, clean tail, JVP gate) is unitemized.

---

## 2. Effects vs. frozen KCs

| Metric | Full-Dense | Coord-Decoupled | Support-Only (off-spec, D2) |
|---|---|---|---|
| Γ_r per seed | 1.99, 1.69, 1.37, 1.51, 2.16, 1.28 | 2.05, 2.16, ≥2.43, ≥2.38, 2.04, ≥2.33 | 1.00 ×6 |
| **median Γ_r** | **1.60×** | **2.24×** | **1.00×** |
| n(Γ_r ≥ 3.0) | **0/6** | **0/6** | 0/6 |
| eps₅₀(25)/eps₅₀(250), median | 1.54× | 2.19× | 1.00× |
| λ_FT > 0 | 6/6 (median 0.0275) | 6/6 (median 0.0168) | 6/6 (median 0.0268) |
| Γ_g, median | 2.5e7 (5/6 ≥ 10) | 7.6e6 (4/6 ≥ 10) | 1.75 |

The 25/250 ratio is close to Γ_r in every arm. So the drop happens after ΔK=25 and is not a convergence-delay artifact.

**KC 10 (INSTRUMENT-FAIL): not triggered** by any logged gate, subject to D1.

**KC 11, NO-TAIL-EFFECT: triggered.**
- The instrument passes, and Full-Dense median Γ_r = 1.60× < 3.0×.
- This is robust to estimator choice (D7) and to bracketing. The largest FD eps₅₀(0) is 3.33e-5, below every plausible grid ceiling, with no repeated edge values. So the kill does not depend on a censored bound, and the INCONCLUSIVE escape clause does not apply.

**KC 11, COORD-LEAKAGE: not applicable.** It requires Full-Dense median Γ_r ≥ 3.0× as a precondition.

**KC 12, SIGNAL: fails twice.**
- Full-Dense is below 3×.
- Coord-Decoupled has 0/6 seeds ≥ 3×. The three uncensored CD seeds (2.05, 2.16, 2.04) are below 3× regardless of how censoring is resolved on the other three.

**KC 12, INCONCLUSIVE: not triggered.**
- CD does not clear 3×.
- The KILL relies on uncensored Full-Dense radii.

**Note on the reported p-values.** `p_signflip_log_Gamma_r = 0.03125` for FD and CD tests Γ_r > 1, not the frozen Γ_r ≥ 3. It shows the sub-threshold effect is systematic. It is not evidence for the hypothesis.

---

## 3. Verdict

**KILL (NO-TAIL-EFFECT).** The perturbation cliff is already present at convergence: Full-Dense median eps₅₀(0) = 2.26e-5, within about 1.5× of the ~1.5e-5 anchor. Idle loops erode the radius by only 1.3–2.2×, never reaching the frozen 3× minimum effect.

Caveat: this is conditional on confirming that the coordinate-mask runtime assertion (D1) was a hard assert. Fixing the coarse estimator (D5) and the Support-Only support (D2) is needed before any follow-up reuses this harness.

---

## 4. Anomaly harvest

These are new standalone questions only, not rescues. Each one survived at least one null.

**A1. Tail erosion appears only when structural zeros are perturbed.**
- Full-Dense and Coord-Decoupled both perturb structural zeros. Both show monotone eps₅₀ decline with ΔK on 12/12 seeds, with Γ_r > 1 at p = 0.03125 in each arm.
- Support-Only (nonzeros only) is exactly ΔK-invariant. eps₅₀ is identical to four significant figures across all five ΔK on all six seeds, and A = 0.375 is flat at every ΔK in both fp32 and fp64.
- Survives: the coordinate null (CD shows it) and the Support-Only contrast.
- Question: do perturbations of structurally-zero weights open slow drift modes that nonzero-weight perturbations do not?
- Confound: D2 (530 vs. 932 parameters) and D11 (per-entry scale differs across arms).

**A2. Coordinate dims {1,2,3} are disproportionately fragile.**
- At matched global d_rel, removing coordinate noise makes the model more robust. CD/FD eps₅₀(250) ratio has median 1.56×, 6/6 > 1, p = 0.03125. At ΔK=0 the CD median is about 2.6× larger (a lower bound, given censoring).
- Survives: the paired sign-flip null.
- Question: how much of the 1.5e-5 cliff, measured at convergence, is coordinate-channel sensitivity, independent of tail dynamics?
- Confound: D11.

**A3. Positive λ_FT at a perfectly stable fixed point.**
- Clean θ*_β has λ_FT = +0.0268 (e^{150λ} ≈ 56), Arnoldi ρ = 1.0000, A = 1.0 through ΔK = 250, and Γ_g = 1.75.
- Support-Only reproduces λ_FT = 0.0268 to three digits while failing at ΔK=0.
- Survives: the Support-Only null.
- Question: is there an exactly neutral or slowly growing mode that the readout argmax ignores, such as norm growth in a normalization-free residual stream with `out.W *= 15`?
- Design lesson: as frozen, the λ_FT > 0 criterion does not discriminate. The healthy model satisfies it.

**A4. Γ_g is bimodal and tracks train-loss tipping, not λ_FT.**
- Γ_g ≫ 10 (about 1e5–1e8) exactly when the train loss at ΔK=150 rises at least 1000× (from about 1e-6 to 1e-2 or more). Γ_g ≈ 1.5–2 (matching θ*'s 1.75) when it does not: FD s=5, CD s=0, CD s=2.
- λ_FT does not predict which group a seed falls into. For example, FD s=3 has λ = 0.016 and Γ_g = 1.4e7, while CD s=0 has λ = 0.013 and Γ_g = 1.5.
- Survives: the coordinate null (the pattern appears in both FD and CD) and the Support-Only null (no tipping, so Γ_g stays near θ*).
- Question: is "K=360 gradient explosion" a threshold or basin-exit phenomenon rather than smooth Lyapunov growth?

**A5. Accuracy is very steep in ΔK at fixed eps.**
- CD s=0 at 1.732e-5: A goes 1.0 → 0.906 → 0.125 → 0 → 0 across ΔK 0 / 25 / 75 / 150 / 250.
- FD s=0 at 8.27e-6: A goes 1.0, 1.0, 1.0, 0.94, 0.31.
- Large accuracy swings coexist with radius ratios below 3× because the psychometric curve is very steep in eps.
- Survives: the coordinate null. It is absent under Support-Only.
- Question: what is the slope of A versus log-eps, and why is it so steep?
- To be clear, this does not alter the frozen Γ_r verdict.

**Excluded (did not survive any null):** FD s=2 has an outlier λ_FT = 0.113 and Γ_g = 4.4e9, while its loss is already saturated at about 0.94 at ΔK=0. That is gradient explosion without any loss change, but it is a single seed. Also excluded: Arnoldi ρ up to 1.078 alongside λ_FT ≈ 0.013 (1.078¹⁵⁰ ≈ 8e4 growth would be expected). The 1-step Arnoldi estimate is a crude Rayleigh-quotient value, so this is an instrument note.

---

## 5. Strongest observations

**Strongest positive (for the hypothesis):**
- A real tail effect exists and is not coordinate leakage. eps₅₀ falls monotonically with ΔK on 12/12 FD and CD seeds, with p = 0.03125 in each arm.
- The effect is slightly larger under the Coord-Decoupled null (median 2.24× vs. 1.60×; CD higher on 5/6 paired seeds).
- Both arms show λ_FT > 0 on 6/6 seeds and median Γ_g ≥ 7.6e6.

**Strongest falsifying:**
- Full-Dense Γ_r never exceeds 2.16× (median 1.60×, 0/6 ≥ 3×). This holds under every estimator variant, including the inflated coarse s=0 value.
- The cliff is already present at R_conv (FD median eps₅₀(0) = 2.26e-5).
- The supporting λ_FT > 0 criterion is met equally by the unperturbed, perfectly stable θ*_β, so it carries no causal weight.
