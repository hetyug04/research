---
date: 2026-12-29
run: combine-v2
fresh: true
operation: Estimate small-cluster probability centroids with a shared target
constraints: k=256; real 20NG; fixed 3/5 nominal assignment epochs; no test tuning
borrowed_from: Language-model Dirichlet interpolation and weighted-estimator reliability
applied_to: Bregman e-means held-out KL
break_point: Normalized document vectors are not multinomial token counts; ESS is not independent sample size
status: worked
---

# Centroid regularization at fixed assignment budget

This is an implemented comparison on the supplied real 20 Newsgroups split, not a proposal. All results below are from our reimplementation on the same data, not copied from paper tables. Hyperparameters were frozen using validation only before any test objective was computed.

## Main result

At **T=3**, validation selected **ess_16**. Median test KL is **2.718483**, versus original **2.823425** (-3.72%) and tuned Sculley **2.776552** (-2.09%). It wins 10/10 and 10/10 paired seeds, respectively.

At **T=5**, validation selected **ess_16**. Median test KL is **2.718094**, versus original **2.831651** (-4.01%) and tuned Sculley **2.783426** (-2.35%). It wins 10/10 and 10/10 paired seeds, respectively.

## Full comparison

Medians across evaluation seeds 10–19. Lower is better. Times exclude objective evaluation and artifact writing, include common preprocessing and training.

| Budget | Method (validation selection) | Train KL | Val KL | Test KL | Train seconds |
|---|---|---:|---:|---:|---:|
| 3 | original: original | 2.320786 | 2.833972 | 2.823425 | 1.021 |
| 3 | tuned_ema: ema_a0.125_f0 | 2.360264 | 2.796645 | 2.786678 | 0.996 |
| 3 | tuned_sculley: sculley_b512_r1 | 2.314402 | 2.786173 | 2.776552 | 0.804 |
| 3 | fixed: fixed_0.3 | 2.328547 | 2.744064 | 2.726631 | 1.516 |
| 3 | posthoc: post_16 | 2.407854 | 2.759261 | 2.747730 | 1.056 |
| 3 | adaptive: ess_16 | 2.298846 | 2.728677 | 2.718483 | 1.428 |
| 5 | original: original | 2.339594 | 2.836144 | 2.831651 | 0.964 |
| 5 | tuned_ema: ema_a0.125_f0 | 2.342327 | 2.806543 | 2.794786 | 0.972 |
| 5 | tuned_sculley: sculley_b1024_r1 | 2.321591 | 2.794218 | 2.783426 | 0.805 |
| 5 | fixed: fixed_0.3 | 2.330292 | 2.742847 | 2.725990 | 1.292 |
| 5 | posthoc: post_16 | 2.426534 | 2.764231 | 2.750462 | 0.971 |
| 5 | adaptive: ess_16 | 2.316287 | 2.731053 | 2.718094 | 1.197 |

## Paired uncertainty

Paired two-sided Wilcoxon tests concern initialization variability on this fixed data split. They are not independent-dataset replication. The exploratory 95% bootstrap interval resamples both initialization seeds and held-out documents independently; it is descriptive, not a prespecified confirmatory guarantee.

| Budget | Adaptive minus comparator | Mean paired KL delta | Wins | Wilcoxon p | Two-axis bootstrap 95% interval |
|---|---|---:|---:|---:|---|
| 3 | original | -0.104198 | 10/10 | 0.001953 | [-0.111603, -0.097031] |
| 3 | tuned_ema | -0.067029 | 10/10 | 0.001953 | [-0.074418, -0.059403] |
| 3 | tuned_sculley | -0.058185 | 10/10 | 0.001953 | [-0.064366, -0.052131] |
| 3 | fixed | -0.008099 | 9/10 | 0.003906 | [-0.013152, -0.002996] |
| 3 | posthoc | -0.027685 | 10/10 | 0.001953 | [-0.032666, -0.022550] |
| 5 | original | -0.109655 | 10/10 | 0.001953 | [-0.118247, -0.100895] |
| 5 | tuned_ema | -0.075359 | 10/10 | 0.001953 | [-0.082168, -0.068716] |
| 5 | tuned_sculley | -0.065590 | 10/10 | 0.001953 | [-0.072921, -0.058528] |
| 5 | fixed | -0.007015 | 9/10 | 0.005859 | [-0.012393, -0.001505] |
| 5 | posthoc | -0.032328 | 10/10 | 0.001953 | [-0.039442, -0.025498] |

## What changed

The selected algorithm keeps the paper's mini-batch assignments, moving raw sums/counts, cosine schedule, donor-split revival, k, data, and assignment budget. It changes the probability-vector estimator used for subsequent assignments and final output:

    c_j = (r_j mu_j + tau g) / (r_j + tau)

Here g is the training-document mean and mu_j the raw moving centroid. For ESS weighting, r_j=W_j^2/Q_j with Q_j updated by (1-alpha)^2 Q_j + alpha^2 n_j. Finalization uses last-pass document counts for r_j. tau is selected only on validation. Small cells are pulled more strongly toward the shared target. The prior is not repeatedly added to the raw statistics.

This has an exact fixed-cell penalized-KL interpretation, derived in [evidence.md](evidence.md). It is not claimed to be a literal Dirichlet posterior for already-smoothed normalized documents, or a novel smoothing principle. Weighted ESS is only a reliability scale here, because document reuse and data-dependent assignments violate independence.

## Did the borrowed mechanism add anything?

T=3: adaptive vs tuned step/finalization: -2.45%; vs fixed online interpolation: -0.30%; vs post-hoc-only shrinkage: -1.06%. These controls isolate standard optimization tuning, adaptive reliability weighting, and changing assignments during training.

T=5: adaptive vs tuned step/finalization: -2.74%; vs fixed online interpolation: -0.29%; vs post-hoc-only shrinkage: -1.18%. These controls isolate standard optimization tuning, adaptive reliability weighting, and changing assignments during training.

## Budget and cost

Every method uses exactly **35,328 training assignments at T=3** and **56,320 at T=5**, each scored against 256 centers. These follow the paper's floor(n/B) nominal-pass convention. The Sculley batch alternatives are given the same row budget, with partial closing batches when necessary. There is no extra assignment pass, extra center, smaller k, test-time ensemble, or test-set fitting.

The shared-target reduction costs O(nd), and centroid blending O(kd) per update; weighted reliability adds O(k) state. All fits in this shared implementation include the corpus-mean computation and squared-weight diagnostics, so these are practical shared-code timings, not optimized-Faiss overhead measurements. Two BLAS threads were used.
At T=3, median adaptive/original training-time ratio is 1.399x.
At T=5, median adaptive/original training-time ratio is 1.241x.
tuning_cost.json: 213.7 seconds wall time.
evaluation_cost.json: 199.4 seconds wall time.

Tuning costs **180 fits** across 30 settings, 3 tuning seeds and 2 budgets; final evaluation uses **120 fits** across 6 selected families and 10 seeds at each budget. The adaptive family and tuned-EMA family each have 8 settings; Sculley has 6. This search cost is additional to each final model's fixed training budget.

## Limits

- One real dataset and reconstructed split only. The paper's exact split/RNG seeds and code were unavailable, so this is a paper-recipe reproduction with specified implementation choices, not bit-for-bit replication.
- Tuning used 3 seeds; final comparisons use 10 different seeds. No test result was used to change a setting.
- Revival and repeated-pass weight histories complicate any ESS interpretation. Empirical results support this update on this case, not a general theorem.
- This result improves held-out quantization distortion, not a measured downstream task or semantic clustering quality.
- No new superiority over Lloyd@25 is inferred from copied paper results; the fair-budget comparisons are against the rerun original and simple baselines here.

## Artifacts and sources

- [Experiment code](experiment.py), [protocol/reproduction instructions](README.md), [frozen selections](selection.json), [all validation scores](tuning.json), [per-seed results](results.json), [summary](summary.json), [evidence and derivation](evidence.md).
- Original: [Bregman e-means](https://www.alphaxiv.org/abs/2612.bregman-e-means-mini-batch-clustering), supplied PDF Algorithm 1 and Appendices B/C.
- Borrowed estimator: [MacKay & Bauman Peto, A hierarchical Dirichlet language model](https://www.cs.toronto.edu/pub/gh/MacKay%2BPeto-1995.pdf), equations 21–24.
- Home-field overlap: [Zhong & Ghosh, Generative Model-based Document Clustering](https://www.ideal.ece.utexas.edu/pdfs/52.pdf), section 3.2.

## Additional diagnostics and interpretation

The selected update also lowers training KL (T=3: 2.320786 to 2.298846; T=5: 2.339594 to 2.316287). It is therefore not merely exchanging worse training fit for lower test error. Changing centroids during training changes the assignment trajectory. Median donor-revival counts fall from 741.5 to 26 at T=3 and from 758 to 18.5 at T=5. These are observations, not a causal decomposition of the improvement.

At revival the implementation halves donor W and quarters Q for each child, preserving donor W^2/Q as a heuristic reliability scale. The exact squared-weight identity holds between revivals; after perturbed donor splitting it is not the literal ESS of newly observed real documents. The blend remains the exact minimizer of r KL(mu || c) + tau KL(g || c) regardless of that history interpretation.

This establishes a gain at equal assignment-work budget. It does not establish a gain at an equal wall-clock deadline: measured runtime overhead is about 40% at T=3 and 24% at T=5.
