# Adversarial audit: Combine #1 (dLLM parallel unmasking)

## 1. Code and evaluator bugs, asymmetries, and mismatches with the note

- **The "frozen from dev" claim is false for `dob_lecam`.** The dev screen only ran η=0.80 and η=1.20 for Le Cam. The held-out `dob_lecam` uses η=1.00, γ_min=0.08 and c_min=0.18, a setting that was never screened on dev. `dob_lc_rbp_fast` was not screened either.
- **The "matched ~35 NFE" ablation was designed after looking at test.** `verify_final.py` reads `heldout_gsm8k_96.json` and then adds new arms. `space_fast` (τ=0.20, r=3) never existed on dev and is a badly tuned straw man. All four headline McNemar results come from arms picked after seeing test results.
- **η>1 breaks the certificate.** At η=1.1 and η=1.2, the rule allows a load above γ/2, even under the assumed kernel. Both headline "fast" operating points are therefore uncertified by the note's own lemma.
- **The note hides a result that contradicts it.** `dob_lc_rbp_fast` scores 31/96 at 35.04 NFE, identical to `dob_lecam_fast` (31/96 at 35.05). That arm is missing from the note's table, and the claim that "RBP hurts −3.1%" ignores it. It also shows that κ_dh is close to inert. So every ±3-problem difference inside the Dobrushin family is noise.
- **The Le Cam overlap is contaminated by the tail term.** `min(tail_i, tail_j)` treats all mass outside the top 16 as one shared symbol. Two uncertain sites then get a high O_ij regardless of what tokens they predict. In practice O_ij acts as a second uncertainty penalty, not a phase-swap detector.
- **NFE is confounded with when EOS appears.** EOS fill only happens at block boundaries, and any committed EOS truncates the output. An arm's NFE partly measures how early it commits EOS. Nobody compared `gen_len` across arms.
- **The FP16 noise floor is unmeasured.** The active sub-batch changes from arm to arm, so the numerics differ, which can flip near-tied argmaxes. There are no repeated runs.
- **Dev timing is wrong.** The aux timer in `exp_dev_screen.py` has no `synchronize()`, so dev aux numbers include asynchronous GPU forward time. The JSON dump's `wall_s` and `aux_ms` fields are `None` because of a key mismatch, so the note's wall-clock and aux figures were never cross-checked.
- **There is no multiplicity correction.** The study has 14+ arms and about 20 paired tests.
- **The graders are symmetric** (last-number fallback, first `####` match) and the dev/test indices don't overlap. That part is fine.

## 2. Baseline fairness and missing cheap controls

- **Weak baselines carried to MBPP.** `conf_0.35` and `conf_0.40` run Fast-dLLM far outside its design regime (τ≈0.9) and are the weakest controls. Only those were carried to MBPP. `margin_0.25` and `cos_nms` were dropped there.
- **Against the strongest cheap control, nothing is significant.** Pooled `dob_lecam` vs `space_r4_t25` is +6.9%, p=0.117.
- **Single operating points don't support Pareto claims.** Every method needs a sweep across ≥4 thresholds.
- **Missing cheap controls:**
  - Margin-ordered spacing with the same c_min and γ_min (the most important one).
  - The Fast-dLLM factor rule, (n+1)(1−c_(n)) < f.
  - EB-Sampler (entropy-bounded).
  - Top-k fixed parallel at matched NFE.
  - Dilated unmasking schedules (DUS).
- **What the Dobrushin rule actually reduces to:** greedy selection in margin order, a soft exclusion radius r ≈ ξ·ln((1−c_j)/(ηγ_i/2)), and much lower admission floors (c ≥ 0.16–0.20, versus τ = 0.25–0.40 for the baselines). A boring "margin-ordered spacing, low floor, high-confidence exemption" control could plausibly explain most of the gain.

## 3. Attribution and prior art

- **What does the work:** margin ordering, uncertainty-weighted distance repulsion, and low floors. The (1−c_j)·e^(−d/4) kernel is a hand-set prior, not an estimated Dobrushin interdependence matrix. "Certificate" and "Comparison Theorem" are branding, not proof.
- **Le Cam is not established.** At the same η, Le Cam can only make selection stricter, since it multiplies K by ≥1. The note's claim of "11–12% fewer NFE than `dob_only`" comes from looser η and lower floors, not from Le Cam. At matched settings (`dob_only_fast` vs `dob_lecam_fast`) the gap is 28 vs 31, p≈0.69. That is threshold tuning plus noise.
- **Closest prior art:**
  - Fast-dLLM (threshold and factor rules).
  - EB-Sampler (error-bounded parallel unmasking).
  - DUS (non-adjacent dilated planning). This is the closest match to the distance-repulsion idea.
  - Margin-based adaptive ordering (Kim et al., 2025).
  - LLaDA low-confidence remasking.

## 4. Verdict: REAL_BUT_NARROW

- **What holds:** the gain over aggressive confidence thresholding is real and consistent across tasks (pooled p<0.001).
- **What doesn't:** attribution to Dobrushin or Le Cam is unsupported, the "certified" framing fails at the reported η values, and no method recovers `conf_0.60` accuracy on GSM8K (31 vs 38).

**Single killer test before scaling to 7B/8B:** a structure ablation inside the same code path. Run `dob_only` against a variant with emit ≡ const and cap ≡ const, keeping the same margin ordering, c_min/γ_min floors and ξ kernel.

- Sweep both across ≥5 η values to trace full accuracy–NFE curves.
- Use fresh data: GSM8K `ds[128:628]` and the full MBPP test set, with 3 batch-order repeats.
- Include the Fast-dLLM factor rule and EB-Sampler curves.
- **Decision rule:** if the Dobrushin structure beats that boring control by less than 2 points of area under the curve at matched NFE, drop the Dobrushin/Le Cam story and ship "margin-ordered soft spacing."