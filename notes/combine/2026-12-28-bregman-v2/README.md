# Reproduce the fresh combine-v2 experiment

Use the Python environment containing NumPy, SciPy and threadpoolctl. No GPU or external service is used. All inputs and outputs are local to this directory.

```powershell
python experiment.py check
python experiment.py tune
python experiment.py evaluate
```

`check` validates the KL score identity, grouped sums, data shape/smoothing, and the original implementation's output domain. `tune` reads only the train and val NPZ entries; it writes all candidate scores and then freezes selection.json. `evaluate` reads that selection, trains seeds 10–19, then evaluates on test; it never changes a hyperparameter. It also writes centroids and per-test-document losses.

## Faithful recipe and specified reconstruction choices

- Original Appendix C constants, not current Faiss defaults.
- k=256, 2,000 dimensions, all 11,920 training rows and 1,500-row validation/test sets; inputs already smoothed once at lambda=0.1. No input transformation is repeated.
- Initial centroids: 256 distinct random training rows; same initialization and per-epoch data permutation for every method at a given seed. Separate deterministic donor RNG, because different methods produce different revival counts.
- B(T=3)=512, alpha0=0.3094502447, 23 full batches/pass, 35,328 total assignment rows.
- B(T=5)=1024, alpha0=0.5627444438, 11 full batches/pass, 56,320 total assignment rows.
- Fresh permutation each pass; unused epoch tail is omitted as in floor(n/B). These are 2.964 and 4.725 actual data-equivalent passes, respectively. The source calls them nominal epochs.
- Sculley candidates use B_law/4, B_law, 4 B_law, with/without revival. To enforce the same assignment budget as the original recipe, each uses the same number of rows/pass, with a partial closing batch if needed. This is an explicit equal-budget adaptation, not a claim of exact original authors' code reproduction. Sculley revival uses an EMA of incoming batch counts with the same cosine rate, while centroids themselves use cumulative sums/counts.
- Revival checks every five updates for mass <0.1 mean; donors drawn proportional to live mass, excluding the current dead set. Split perturbation alternates +/-1/128 by coordinate; each child/donor gets half the donor mass, projected to the simplex. Both changed centers' final-pass histories are cleared. These are specified choices where the paper's prose leaves implementation details underspecified.
- Original returns last-pass empirical centroids; an empty final history retains its EMA centroid. Final statistics are accumulated before a revival and then cleared for changed centers.
- Float32 assignment centroids/matrix products; float64 sufficient sums/counts and validation/test generalized KL. The latter includes the tiny mass correction from float32 row-sum rounding and agrees with probability-simplex KL up to this rounding.
- Two BLAS threads; no parallel training jobs.

## Hyperparameter selection

Every candidate is evaluated on validation across training seeds 0,1,2. One configuration per family is selected by median validation KL, separately for T=3 and T=5. Test evaluation uses disjoint training seeds 10–19. The validation set itself remains the same; there is no new split tuned to the result.

- Original: no tuning.
- Tuned EMA: peak-step multipliers 1/8,1/4,1/2,1, crossed with retaining EMA/final-pass average (8 configurations).
- Tuned Sculley: 3 batch sizes crossed with revival off/on (6 configurations).
- Adaptive regularization: ESS or pass-scaled EMA mass, tau in 1,4,16,64 (8 configurations).
- Fixed online interpolation: target weights .1,.3,.5 (3 configurations).
- Post-hoc-only regularization: tau in 1,4,16,64 (4 configurations).

There are 30 configurations including original, 3 tuning seeds, and 2 budgets: 180 fits for selection. Six selected families x 10 evaluation seeds x 2 budgets = 120 final fits. Tuning cost is extra and reported separately; per-model training assignment budget is fixed. The original configuration is duplicated in the tuned-EMA grid deliberately for selection bookkeeping.

## Runtime and extra computation

The training-corpus mean g costs one O(nd) reduction, not an additional k-way assignment pass. The current shared implementation computes it in every fit, including controls, and keeps squared-weight diagnostics in every fit. Regularization adds O(kd) blending at each update and finalization plus O(k) weight-mass tracking. Runtime is the measured shared implementation, not a claim about optimized production Faiss overhead. No extra assignment pass, extra centroids, test-time ensemble, label access, or dimensionality change is used.

## Provenance limits

The paper does not provide exact original split/RNG seeds in the supplied text; the real data file reconstructs the stated preprocessing using split seed 42. Its SHA256 is f14be9d036db1bae3a0d20648249482659c89af9c343a6a025922e69cdbf683f. The original paper's reported test values are context, not substituted into this comparison. Every reported comparison is rerun on this same supplied split.

Reliability on revival: W is halved and Q quartered for each split center, preserving donor W^2/Q. This is specified heuristic inheritance, not a count of independently observed documents; after perturbation only the regularized-centroid minimizer identity is exact.
