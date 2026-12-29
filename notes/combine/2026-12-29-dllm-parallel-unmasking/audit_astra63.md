# Verdict: REAL_BUT_NARROW

The reported advantage over aggressive confidence thresholding is credible. **The mathematical certificate is unjustified, the Le Cam contribution is unproven, and the strongest cheap alternative remains untested.** I would not scale yet.

## 1. Code & evaluator audit

| Finding | Assessment |
|---|---|
| Block indexing | Correct. Prompt-relative offsets, active-batch slicing, simultaneous commits and original-index restoration are consistent. |
| Dobrushin admission | Correctly checks incoming and outgoing cumulative loads. Greedy maximal among eligible candidates, not maximum-cardinality. |
| Tie-breaking | `torch.topk(k=16)` versus `k=2` can select different tied tokens. FP16 makes this relevant. Default `np.argsort` is unstable. Standardize both. |
| Fallback | Confidence/spacing/cosine use maximum confidence; Dobrushin uses maximum effective margin. This is an uncontrolled advantage or disadvantage. |
| Mask prediction | Mask token is never suppressed. Predicting it can prevent progress indefinitely. No iteration guard. |
| EOS | Completes the current block after EOS, skips subsequent blocks. Consequently `192/avg_nfe` is **not measured speedup against an equivalent sequential decoder**. Premature termination can inflate apparent speed. |
| Block remainder | Floor division silently leaves trailing masks when generation length isn't divisible by block size. Inactive here. |
| Le Cam complexity | Broadcast tensors are `(M,M,K,K)`: **O(M²K²)**, not claimed O(M²K). Tail aggregation can invent overlap between disjoint tails. Unit tests reproduce the approximation, not full-distribution overlap. |

**Grading defects:**

- GSM8K accepts the first formatted answer or arbitrary last number, including intermediate calculations. Numeric tolerance is not literal exact match.
- MBPP exposes one scored assertion. Uniform across arms, but not fully hidden-test evaluation. Unsandboxed generated Python executes with host privileges; successful premature exit can falsely pass. Dummy GSM predictions remain in MBPP records.
- Automated dump contains `None` for recomputation, indices and timing. It confirms aggregate counts, **not independent verification** of grading, pairing or timing.

**Split hygiene:** Indices are disjoint, but both GSM subsets come from the official test split. More seriously, fast configurations use floors `.07/.16`, absent from the supplied dev sweep (`.08/.18`). Standard Le Cam η=1.0 without RBP is also absent. The original harness prioritizes RBP comparisons; subsequent ablations reuse those 96 examples. Frozen-before-test provenance is unsubstantiated. Multiple comparisons are uncorrected; cross-file pairing assumes identical ordering.

## 2. Baseline fairness

Confidence and margin thresholds are implemented honestly. Spacing and cosine are weaker controls:

- Both prioritize confidence rather than margin.
- Spacing completely exempts high-confidence emitters; cosine lets them block moderate candidates.
- Neither inherits Dobrushin's dual eligibility thresholds.
- `space_fast` costs 30.54 versus 35.05 NFE—not matched.
- MBPP omits margin and cosine entirely, contradicting the conclusion claiming superiority across both tasks.

Missing controls: **margin-ordered adaptive spacing**, Fast-dLLM factor-based thresholding, EB-Sampler entropy budgeting, fixed top-k confidence/margin, and maximum-pairwise rather than cumulative load.

Yes, ordinary adaptive spacing could explain most of the gain. Even existing pooled spacing loses by only 6.9 points (`p=.117`).

## 3. Attribution and prior art

The TV margin lemma is valid. **The proposed perturbation bound is not established.** No measured conditional influence coefficients, compatible joint distribution, or proof connects `(1−c_j)exp(−d/4)` to actual posterior displacement. Expected emitter uncertainty does not certify realized updates. Moreover, η≥1 defeats the strict half-margin guarantee.

The likely mechanism is margin prioritization plus confidence-adaptive spatial exclusion.

Le Cam changes η and sometimes eligibility floors simultaneously. Matched-fast improvement is three GSM answers (`p=.69`). RBP-fast actually ties Le Cam-fast at 31/96, omitted from the main table.

Closest conceptual overlaps: Fast-dLLM adaptive parallel decoding, EB-Sampler uncertainty budgeting, LLaDA-style confidence scheduling and CLEAN-style collision detection. Novelty remains unverified.

## 4. Single killer test

**Preregister a fresh, paired GSM8K evaluation on ≥1,000 untouched problems at 35±0.5 mean NFE.**

Compare margin-ordered spacing, maximum-pairwise load, cumulative `dob_only`, and `dob_lecam`, using identical eligibility, fallback, deterministic ties, equal dev-tuning budgets and measured wall time.

Require cumulative packing to significantly beat the strongest cheap control with a positive paired 95% lower confidence bound. Require Le Cam to independently improve that frontier.

**If adaptive spacing ties, abandon the certificate narrative and keep the simpler decoder.**