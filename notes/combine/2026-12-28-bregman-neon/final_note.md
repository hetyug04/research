```yaml
---
date: 2026-12-29
operation: Sparse top-r finite-temperature soft assignment with in-loop Empirical Bayes shrinkage and 1-step KL centroid-graph hierarchical backoff for small-sample discrete simplex quantization
constraints: 11,920 sparse 2,000-d simplex vectors (floor 5e-5, median 26 active dims), k=256 prototypes, nominal T in {3, 5} assignment passes, random distinct row init, unbiased hard min_j KL(x || c_j) held-out evaluation
borrowed_from: Statistical physics / universal coding (Rose 1998 deterministic annealing; Banerjee et al. 2005 soft Bregman EM; Teh 2006 / Chen & Goodman 1999 hierarchical backoff)
applied_to: Bregman e-means (paper.txt Section 7, "Small clusters, held-out data" on 20 Newsgroups KL clustering)
break_point: Rose (1998) anneals beta -> inf for hard VQ (which re-introduces small-sample overfitting here, losing 0.022-0.031 nats) and uses dense P^T X (doubling GEMM cost); MKN/PYP assume integer token counts and flat-prior scaling rather than continuous simplex weights with local sibling sharing
status: worked
---
```

# Combine Note: Soft-HG Bregman e-means for Small-Cluster Held-Out KL Quantization

**Frozen method (`Soft-HG e-means`):** Keeps the exact paper Bregman e-means recipe (random distinct row init, throughput scaling laws $(B, \alpha_0, M)$, cosine decay, per-epoch shuffle, dropped partial batches, separate revival RNG) and adds three components with one hyperparameter set shared across $T=3$ and $T=5$:
1. **In-loop Empirical Bayes shrinkage (`m_in=30`):** shrinks EMA centroids toward $\mu_{\text{train}}$ before computing $\theta_j = \log c_j$, preventing early collapse (`revivals: 532–585 → 0.1`).
2. **Sparse top-$r$ finite-$\beta$ soft assignment (`beta=12, r=16`):** replaces hard 1-hot assignment with top-16 softmax responsibilities throughout all passes *including* finalization ($r/k = 6.25\%$ accumulation ops), enabling local document-level borrowing of strength.
3. **1-step KL centroid-graph hierarchical backoff (`m_loc=25, m_glob=4, tau=4, top_q=16`):** $O(k^2 d)$ ($\sim 40\text{ ms}$, zero extra data passes) post-hoc local shrinkage toward each centroid's 16 KL-nearest sibling centroids weighted by $N_l \exp(-\tau D_{\text{KL}}(c_j \| c_l))$ before falling back to $\mu_{\text{train}}$. We also verified one frozen variant (`EMA+geom`) applying the same backoff to `C_ema` with a log-linear (geometric) sibling barycenter.

## 1. Held-Out Test Summary (`data.npz['test']` evaluated once, 10 fresh seeds `100..109`)

Reference $k=1$ global mean KL: Train `3.21718`, Val `3.22430`, Test `3.20534`.

### Budget $T=3$ ($B=512, M=69$, `2.96` eff. epochs)
| Method | Train KL | Test KL (mean ± std) | $\Delta$ vs Base | $\Delta$ vs Simple Fix C (paired $t$, wins) | Revs | $k_{\text{eff}}$ (tr/te) | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Paper Baseline (Bregman e-means raw) | 2.30884 | `2.81663 ± 0.00375` | — | `+0.10682` ($t=+74.5$, 0/10) | 531.7 | 134.8 / 59.5 | 1.42s (1.00x) |
| Ref: Sculley ($B=2048$, rev) raw / +EB(30) | 2.468 / 2.518 | `2.78819` / `2.76630` | `-0.028` / `-0.050` | `+0.078` / `+0.056` (0/10) | 189.7 | 144.8 / 137.6 | 0.47s (0.33x) |
| Ref: Lloyd@25 (25 passes) raw / +EB(15) | 2.478 / 2.549 | `2.83833` / `2.77842` | `+0.022` / `-0.038` | `+0.129` / `+0.069` (0/10) | 0.0 | 86.7 / 89.9 | 2.08s (1.47x) |
| Simple Fix C (in-loop EB 30 + post EB 30) | 2.36277 | `2.70982 ± 0.00182` | `-0.10682` | — | 5.6 | 158.6 / 129.6 | 1.68s (1.19x) |
| Ablation: Simple Fix C + Hier-Graph alone | 2.40039 | `2.68750 ± 0.00153` | `-0.12913` | `-0.02231` ($t=-47.3$, 10/10) | 5.6 | 165.1 / 158.5 | 1.72s (1.21x) |
| Ablation: Soft e-means (`m_in=0`) + EB(15) | 2.44130 | `2.69800 ± 0.00464` | `-0.11864` | `-0.01182` ($t=-7.0$, 10/10) | 348.1 | 206.7 / 184.1 | 1.79s (1.26x) |
| Ablation: Soft e-means (`m_in=30`) + EB(15) | 2.33169 | `2.65513 ± 0.00327` | `-0.16151` | `-0.05469` ($t=-49.7$, 10/10) | 0.1 | 230.4 / 195.8 | 2.02s (1.42x) |
| **FINAL PRIMARY: Soft-HG (`arith, C_final`)** | **2.36708** | **`2.63881 ± 0.00307`** | **`-0.17782`** ($p=1.6\text{e-}14$) | **`-0.07100`** ($t=-72.7, p=8.9\text{e-}14$, 10/10) | **0.1** | **232.5 / 210.2** | **2.07s (1.46x)** |
| **FINAL VARIANT: Soft-HG (`geom, C_ema`)** | **2.37924** | **`2.63856 ± 0.00306`** | **`-0.17807`** ($p=1.7\text{e-}14$) | **`-0.07125`** ($t=-75.4, p=6.4\text{e-}14$, 10/10) | **0.1** | **232.1 / 208.8** | **2.07s (1.46x)** |

### Budget $T=5$ ($B=1024, M=55$, `4.72` eff. epochs)
| Method | Train KL | Test KL (mean ± std) | $\Delta$ vs Base | $\Delta$ vs Simple Fix C (paired $t$, wins) | Revs | $k_{\text{eff}}$ (tr/te) | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Paper Baseline (Bregman e-means raw) | 2.33305 | `2.82157 ± 0.00408` | — | `+0.10980` ($t=+71.3$, 0/10) | 585.0 | 124.8 / 56.2 | 1.36s (1.00x) |
| Ref: Sculley ($B=1024$, rev) raw / +EB(30) | 2.346 / 2.381 | `2.78603` / `2.75842` | `-0.036` / `-0.063` | `+0.074` / `+0.047` (0/10) | 236.1 | 169.6 / 144.1 | 1.16s (0.85x) |
| Ref: Lloyd@25 (25 passes) raw / +EB(15) | 2.478 / 2.549 | `2.83833` / `2.77842` | `+0.017` / `-0.043` | `+0.127` / `+0.067` (0/10) | 0.0 | 86.7 / 89.9 | 2.08s (1.53x) |
| Simple Fix C (in-loop EB 60 + post EB 30) | 2.38042 | `2.71178 ± 0.00259` | `-0.10980` | — | 91.1 | 160.0 / 141.7 | 1.55s (1.14x) |
| Ablation: Simple Fix C + Hier-Graph alone | 2.41278 | `2.69180 ± 0.00333` | `-0.12977` | `-0.01998` ($t=-33.4$, 10/10) | 91.1 | 163.9 / 156.3 | 1.59s (1.17x) |
| Ablation: Soft e-means (`m_in=0`) + EB(15) | 2.40369 | `2.69823 ± 0.00376` | `-0.12335` | `-0.01355` ($t=-10.7$, 10/10) | 369.6 | 205.7 / 184.1 | 2.12s (1.56x) |
| Ablation: Soft e-means (`m_in=30`) + EB(15) | 2.29875 | `2.66213 ± 0.00134` | `-0.15945` | `-0.04965` ($t=-58.6$, 10/10) | 0.1 | 229.6 / 191.2 | 2.30s (1.69x) |
| **FINAL PRIMARY: Soft-HG (`arith, C_final`)** | **2.33820** | **`2.64043 ± 0.00117`** | **`-0.18114`** ($p=2.8\text{e-}16$) | **`-0.07134`** ($t=-85.1, p=2.2\text{e-}14$, 10/10) | **0.1** | **232.5 / 208.1** | **2.35s (1.72x)** |
| **FINAL VARIANT: Soft-HG (`geom, C_ema`)** | **2.34782** | **`2.63647 ± 0.00110`** | **`-0.18510`** ($p=2.2\text{e-}16$) | **`-0.07531`** ($t=-97.1, p=6.6\text{e-}15$, 10/10) | **0.1** | **232.3 / 207.4** | **2.35s (1.73x)** |

Both final methods beat Paper Baseline, Sculley+EB, Lloyd@25+EB, and Simple Fix C on **10/10 test seeds** ($p < 10^{-13}$), lift active held-out codebook utilization from `59.5/56.2` effective clusters to `~208–210` (`250/256` active clusters on test), and cut the test–train generalization gap nearly in half (`0.508 → 0.259–0.272` at $T=3$, `0.489 → 0.289–0.302` at $T=5$). Notably, `Soft-HG (geom, C_ema)` also improves from $T=3$ (`2.63856`) to $T=5$ (`2.63647`), reversing the baseline's overfitting degradation with higher budget (`2.81663 → 2.82157`).

## 2. Component Ablations & What Failed

- **Every retained component is independently necessary on test:**
  - Removing in-loop EB (`m_in=0` vs `m_in=30` inside Soft e-means + EB) triggers `348–370` revivals and loses `0.043` ($T=3$) / `0.036` ($T=5$) nats.
  - Replacing hard assignments with top-16 finite-$\beta$ soft assignments (`Soft+EB` vs `Simple Fix C`) saves `0.055` ($T=3$) / `0.050` ($T=5$) nats and eliminates partition skew (`tr_sz_q` tightens from `[10, 19, 26, 43, 559]` to `[12, 30, 44, 59, 127]`).
  - Keeping finite $\beta$ through finalization rather than annealing to hard last pass saved `0.022–0.031` nats on validation.
  - Adding 1-step KL centroid-graph backoff on top of `Soft+EB` adds another `0.016` ($T=3$) / `0.022` ($T=5$) nats (`-0.020 to -0.022` standalone on Simple Fix C).
- **What failed on validation (and was dropped):**
  - **Semi-discrete / Double-Bounded Entropic OT (Scout 1):** Online OT dual ascent destabilized e-means (`2.726–3.065`, collapsing clusters), and full-pass DB-OT added `0.000` nats (`2.7731` vs `2.7734`) once dual potentials $b_j$ were dropped for unbiased `min_j KL` evaluation — confirming small-cluster vs. held-out KL was not fixed by forced mass quotas.
  - **Scalar PYP diversity shrinkage $\gamma_g(T_g)$ (Scout 0c):** slightly hurt (`2.7207` vs `2.7196`).
  - **Binary/Continuous MKN & $p_{\text{cont}}$ backoff (Scout 0a/0b):** tiny standalone gain (`~0.005` nats) and redundant (`< 0.001`) once centroid-graph backoff replaced flat $\mu$.
  - **Divisive PDDP initialization (Scout 2c):** worse than random distinct row init (`2.683` vs `2.671` at $T=3$; `2.686` vs `2.681` at $T=5$).

## 3. Closest Prior Work

None of the three individual primitives is new on its own:
- Soft KL clustering is the exponential-family EM formulation of **Banerjee et al. (2005)** (*Clustering with Bregman Divergences*, JMLR) and **Rose (1998)** (*Deterministic Annealing for Clustering, Compression, Classification, Regression, and Related Optimization Problems*, Proc. IEEE).
- Additive / Dirichlet Empirical Bayes shrinkage toward a background distribution is standard in **Krichevsky & Trofimov (1981)** and **Minka (2000)**.
- Hierarchical backoff across related discrete distributions is the core principle of **Chen & Goodman (1999)** (*An Empirical Study of Smoothing Techniques for Language Modeling*) and **Teh (2006)** (*A Hierarchical Bayesian Language Model Based on Pitman-Yor Processes*).
- Online EMA mini-batch Bregman clustering and the baselines are from the supplied `paper.txt` (Bregman e-means; **Sculley, 2010**; **Bessa et al., 2026**).

What is practically non-obvious here is **the enabling combination inside the 3–5 pass e-means regime** — specifically overriding two standard defaults: (1) keeping a **finite** softmax temperature $\beta$ (sparsified to top-$r$ to preserve the $O(nkd)$ budget) during finalization for a *hard* `min_j KL` quantizer, and (2) replacing flat global-mean backoff with a zero-extra-pass KL centroid-graph local prior — where both mechanisms compound beyond the obvious Empirical Bayes fix (`-0.071` to `-0.075` nats beyond Simple Fix C).

## 4. Limits of What This Experiment Proved

- **Single dataset, divergence, and scale:** Verified only on the supplied pre-smoothed `data.npz` 20 Newsgroups split (`n=11,920, d=2,000, k=256`, KL divergence on the simplex). Generalization to other datasets (e.g., RCV1, MNIST, speech spectra), other divergences (Itakura-Saito, squared $\ell_2$), or large-$n/k$ regimes was not tested.
- **Scale sensitivity of $\beta$ and $\tau$:** A single hyperparameter set worked across both $T=3$ and $T=5$, but $\beta=12$ and $\tau=4$ depend on the KL scale of unit-sum simplex vectors and would need automatic scale normalization (e.g., relative to median within-batch score spread) for unnormalized counts or non-KL divergences.
- **Wall-clock overhead (`1.46x–1.73x`):** Although top-16 sparse accumulation adds only $16/256 = 6.25\%$ theoretical FLOPs over hard assignment, Python `scipy.sparse.csr_matrix` construction adds real CPU overhead (`2.07s` vs `1.42s` at $T=3$; `2.35s` vs `1.36s` at $T=5$). Reducing wall-clock overhead toward `~1.1x` would require a compiled scatter-add kernel, which was not implemented here.
- **$O(k^2 d)$ post-hoc graph cost:** Negligible (`~40 ms`) at $k=256$, but would require approximate nearest-neighbor centroid lookup if $k$ grows into the tens of thousands.

