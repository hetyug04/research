---
date: 2026-12-29
run: combine-v2
fresh: true
operation: Estimate many probability-vector centroids from small assigned document sets
constraints: k=256; 2000 dimensions; real 20NG; fixed 3/5 nominal assignment epochs; validation-only selection
borrowed_from: Hierarchical language-model interpolation and weighted-estimator reliability
applied_to: Bregman e-means small-cluster held-out KL
break_point: Smoothed normalized document vectors are not independent integer token counts
status: worked
scout_model: gpt-6-luna
scout_reasoning_effort: high
---

# Evidence ledger (fresh v2)

Four read-only scouts were launched in two pairs: Bayesian statistics, coding/language models, filtering/control, and home-field overlap/artifacts. All used gpt-6-luna / high, fork_turns=none. They did not code, run calculations, choose the method, or inspect prior vault notes. Selection, equations, implementation, and experiment execution were done by the main agent. No prior experiments were read.

## Checked primary sources

1. Original: [Shivhare et al., Bregman e-means](https://www.alphaxiv.org/abs/2612.bregman-e-means-mini-batch-clustering). Supplied paper.pdf and paper.txt used for Algorithm 1 and Appendices B/C. The live record was checked. The paper reports small-cell generalization failure and superior tuned cumulative averaging in this regime. Exact authors' split and implementation seeds were not located; our split is the supplied reconstructed seed-42 split, not a claimed bit-for-bit replication.
2. [MacKay and Bauman Peto (1995), A hierarchical Dirichlet language model](https://www.cs.toronto.edu/pub/gh/MacKay%2BPeto-1995.pdf), equations 21–24. Main agent opened the full primary PDF and checked the equations. Group/context predictive probabilities interpolate empirical frequencies with a shared target, with weight alpha/(group count + alpha). Their exact Bayesian assumptions do not transfer to already-normalized smoothed document histograms; here the same algebra is used as a penalized-centroid estimator. We use the training document mean as target, not their evidence-estimated hierarchy.
3. [Zhong and Ghosh, Generative Model-based Document Clustering: A Comparative Study](https://www.ideal.ece.utexas.edu/pdfs/52.pdf), sections 3.2 and equation 11. Main agent checked the primary source: smoothed multinomial cluster models and their relationship to KL clustering are established. Corpus-directed regularization is not claimed novel.
4. [Faiss current base.py](https://github.com/facebookresearch/faiss/blob/main/contrib/e_means/base.py) was checked. Its current scaling constants differ from the supplied paper. This run uses the paper's constants and mass-based revival, not mutable current defaults.

## Outside angles not adopted literally

- Bayesian scout: Dirichlet posterior prediction is (count + tau target)/(total + tau). Token counts and document-level compositions have different statistical units. No fabricated token counts are inferred from the available histograms.
- Coding scout: Good–Turing and Kneser–Ney require count-of-counts/continuation statistics. Input smoothing destroys a straightforward seen/unseen interpretation, so these are not used.
- Filtering scout: exponential-history mass W and squared-weight sum Q give W^2/Q. This is an iid, equal-variance weighted-mean variance-equivalent count, not a literal count of distinct independent documents. Repeated epochs and assignment selection violate that interpretation. It is used only as a validation-calibrated reliability scale.
- Overlap scout: no original code artifact or exact split seed found. It identified standard multinomial smoothing and noted that Sculley's 2010 algorithm uses cumulative means; the target paper adapts this to Bregman assignments and validation-tuned revival/batch size. Our baseline is explicitly that adaptation.

## Transfer worked out by the main agent

Let mu_j be a cluster's weighted mean, W_j=sum_i w_i, Q_j=sum_i w_i^2, and g the mean training document distribution. For any positive chosen evidence scale r_j, use

    c_j = (r_j mu_j + tau g) / (r_j + tau).

This is the unique simplex minimizer of

    (r_j/W_j) sum_i w_i KL(x_i || c_j) + tau KL(g || c_j),

because all c-dependent terms are minus sum_v [r_j mu_jv + tau g_v] log c_jv. A Lagrange multiplier for sum_v c_jv=1 yields the expression directly. The target is on the same once-smoothed simplex as the observations. No second input smoothing is applied.

Two reliability choices are compared, not assumed equivalent:

- ESS: r_j=W_j^2/Q_j, where Q <- (1-alpha)^2 Q + alpha^2 n_batch.
- Pass-scaled mass: r_j=W_j * (rows_per_pass / batch_size).

Final-pass exact counts replace r_j during finalization. A fixed interpolation coefficient and post-hoc-only count-adaptive shrinkage provide simpler controls. These controls distinguish adaptive weighting from ordinary smoothing, and changing training assignments from only changing returned centers.

The online algorithm retains separate raw sufficient statistics; it does NOT repeatedly add the prior to those statistics. Assignments use the regularized centroids. Donor splits operate on raw means, and the regularizer is reapplied afterward. Finalization also uses the regularized estimator, or retains the last EMA centroid if its final history is empty.

The original unregularized fixed-cell optimum is intentionally changed. There is no claim of monotone decrease of the original training objective, convergence with changing assignments, an exact Bayesian posterior for documents, or novelty.

Revival detail: the implementation halves donor W and quarters donor Q for each child, inheriting the donor's reliability scale. Because revival perturbs the raw centroid, this is heuristic reliability inheritance, not the exact ESS of a fresh set of real assigned documents. The squared-weight identity applies between revivals. Independently of history semantics, the returned blend exactly minimizes r_j KL(mu_j || c_j) + tau KL(g || c_j).
