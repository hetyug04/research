---
date: 2026-12-29
operation: Compressing streaming key-value vector blocks under a shared cross-channel entry budget for unknown typical and rare sharp future softmax queries
constraints: Strictly training-free (zero learned weights), strictly causal (64-token lookahead only), exact cross-head budget sum_r E_r <= nH/R (E_r >= 1) at R=8 and R=16, fixed (k_tilde, v_tilde, beta) entry interface
borrowed_from: Empirical-Bayes lag-drift shrinkage (StatMech/Statistics) + Output-weighted Spectral-Tail Water-Filling (Approximation Theory/Kernel Quadrature) + Baseband Pre-RoPE Demodulation (Array Signal Processing) + Quality-Diversity FASTGREEDY MAP-DPP (Randomized NLA/DPPs) + Ridge-Anchored Positive Quadrature (Kernel Quadrature)
applied_to: Training-free causal streaming KV-cache compression on frozen SmolLM2-135M (WikiText-103 long-context LM KL + hidden short-fact retrieval under arXiv:2612.33628 framework)
break_point: (1) Trace-normalizing the attention response Gram wipes out the 64x Herfindahl sharpness signal across heads; (2) column-norm Pivoted Cholesky picks dense cluster centers instead of isolated needles; (3) unbounded positive quadrature (w_min<1) suppresses unqueried needles and (4) fitted (beta, v_tilde) can overshoot on sudden topic shifts on held-out text
status: worked
---

# Training-Free Causal Streaming KV Compression via Empirical-Bayes Spectral-DPP & Needle-Safe Quadrature

## 1. Problem & Verified Baseline Failure

Under the exact causal streaming framework of `arXiv:2612.33628` (*Keep What Will Be Read, Merge What Does Not Conflict*, Xu 2026) on frozen `HuggingFaceTB/SmolLM2-135M` (`L=30` layers, `9` Q heads, `3` KV heads, `H=90` total KV heads, `d=64`, RoPE + GQA):

- Keep the first `4` sink tokens and last `W=128` local-window tokens exact.
- Process text in `n=64`-token blocks; compress block `b` immediately after `64` lookahead tokens (`chunk b+1`) are read, using **zero** future queries or training.
- Enforce exact cross-head entry budget $\sum_{r=1}^{90} E_r \le B = 64 \times 90 / R$ with $E_r \ge 1$ ($B=720$ at $R=8$; $B=360$ at $R=16$), each entry storing $(\tilde{k}, \tilde{v}, \beta)$.
- Verified `R=1` identity check in [kv_harness.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-causal-kv-compression/code/kv_harness.py): max logit diff $1.18\times 10^{-4}$, $\text{KL}\times 10^3 = 0.000007$, top-1 agreement $100.00\%$.

**Measured baseline failure on `val`** (10 WikiText-103 `validation` passages of 1028 tokens; 8 disjoint WikiText haystacks × 4 hidden facts = 32 queries; full-cache retrieval = $90.6\%$, $\bar{p}=0.798$; code in [baselines.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-causal-kv-compression/code/baselines.py)):

1. **Catastrophic retrieval collapse under attention-history baselines:** `h2o_evict_uniform` ($R=8$: LM KL `79.8`, RetRec `3.1%`, RetP `0.002`), `paper_s_evict_global` (LM KL `81.4`, RetRec `3.1%`), `snapkv_evict_global` (LM KL `111.3`, RetRec `0.0%`), and the direct training-free conflict-group proxy of `arXiv:2612.33628` (`paper_proxy_conflict_read`: LM KL `86.5`, RetRec `0.0%`).
2. **Severe LM–retrieval Pareto trade-off in query-agnostic baselines:** `expected_attn_uniform` (Devoto et al. 2025) and `compactor_lev_uniform` (Chari & Van Durme 2025) raise $R=8$ retrieval to `21.9%` (`RetP 0.046–0.050`), but degrade LM KL by +28% to +50% (`101.9` and `120.1`).
3. **Training-free merging hurts vs. eviction:** `tome_key_merge_uniform` (`188.3`) and `paper_proxy_conflict_read` (`86.5`) are strictly worse than pure eviction (`79.8–81.4`).

**Empirical diagnosis ([diagnose_failures.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-causal-kv-compression/code/diagnose_failures.py)):**
- *Why retrieval collapses:* On the #1 retrieval head (`L=18 KV=2`, mean fact attention `0.796`), hidden fact tokens sit at median rank **36/64** in lookahead attention, while local-heavy low-rank heads (`L=0 KV=2`, effective key rank `3.6`, lookahead mass `0.30`) steal global budget from long-range retrieval heads (`L=20–24`, lookahead mass `0.06–0.10`, lookahead-vs-future token correlation only `0.19–0.37`). Yet unqueried fact tokens stand out at write time by key ridge-leverage (ranks `2–15/64`) and output-space norm $\|W_O v_t\|$.
- *Why naive merging hurts:* Replacing a block with a post-RoPE centroid and $\beta = \log|S|$ causes a measured **$-1.97$ nat mean (up to $-8.02$ nat) Jensen underestimation** of the true log-partition function $\log\sum_t e^{\tau q^\top k_t}$ plus destructive RoPE phase cancellation.

---

## 2. Cross-Field Synthesis & Break Points

Four read-only scouts (Statistical Mechanics/Rate-Distortion, Coresets/Experimental Design/DPPs, Signal/Array Processing, and an independent first-principles scout) surfaced complementary mechanisms. Matching objects and testing each directly on `val` exposed exact break points and produced **`QEB-DPP-Quad`** (and its zero-value-modification eviction core **`QEB-DPP-Evict`**) in [qeb_dpp_quad.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-causal-kv-compression/code/qeb_dpp_quad.py):

1. **Empirical-Bayes Lag-Drift Shrunk Query Prior** (*StatMech / Empirical Bayes*; Ledoit & Wolf 2004): From each KV head's causal window queries $Q_{\text{win}}=[Q_{b}, Q_{b+1}]$ (plus causal streaming EMA over strictly earlier blocks), estimate lag persistence $\rho_r = \text{clip}(\cos(\bar q_b, \bar q_{b+1}), 0, 1)$, shrink $\mu_{\text{eb}}=\rho_r \bar q$ and $\Sigma_{\text{eb}} = (1-\lambda)S + \lambda \frac{\operatorname{tr}(S)}{d}I + (1-\rho_r^2)\bar q \bar q^\top + \frac{1}{2}(\bar q_{b+1}-\bar q_b)(\bar q_{b+1}-\bar q_b)^\top$, and augment real lookahead queries with antithetic Cholesky draws to form probe bank $\Theta_r$. Prevents overfitting on drifting (`corr ~ 0.2`) heads.
2. **Un-Normalized Output-Weighted Spectral-Tail Water-Filling** (*Approximation Theory / Kernel Quadrature*; Hayakawa, Oberhauser & Lyons 2022): Form the $64\times 64$ PSD output-weighted attention-response Gram matrix in common residual-stream units $M_{O,r}=\frac{1}{g}\sum_{m\in Q(r)} W_{O,m}^\top W_{O,m} / \|h\|^2$:
   $$C_r = \max(\alpha_{\text{blk},r}, 0.04)^{0.5}\,(A_w^\top A_w) \odot \left(V_r M_{O,r} V_r^\top + \gamma_r^2 \mathbf{1}\mathbf{1}^\top\right), \quad \gamma_r^2 = \mathbb{E}_{\Theta_r}\!\left[\|W_O y_r(q)\|^2/\|h\|^2\right].$$
   Reserve $E_r \ge 1$ per head and award the remaining $B-90$ entries globally to the $(B-90)$ largest non-leading eigenvalues across all 90 heads (exact integer optimum, no per-head cap).
   - *Break points resolved:* (a) Normalizing $\operatorname{tr}(A_w^\top A_w)$ destroyed the 64× Herfindahl sharpness signal $\mathbb{E}[\sum_t A_{q,t}^2]$ separating sharp retrieval heads from diffuse heads (fixing it dropped `val` KL from `83.7` to `51–55`). (b) An artificial `max_per_head=24` cap clipped top retrieval head `L=18 KV=2`; removing the cap (`cap=64`) automatically routes `18–35` entries to retrieval heads `L=18, 23, 24`—mirroring `arXiv:2612.33628` Fig. 2(b) without any training. (c) `mass_power=0.5` matches the empirical sublinear decay from local mass to far-future mass, preventing retrieval-head starvation at tight $R=16$.
3. **Baseband Pre-RoPE Demodulation + Quality-Diversity Greedy MAP-DPP** (*Array Signal Processing* + *Randomized NLA / DPPs*; Chen, Zhang & Zhou 2018; Drineas, Kannan & Mahoney 2006): Compute key ridge-leverage $\ell_t$ and RBF repulsion kernel $S$ on **pre-RoPE keys** $K_{\text{pre}}$ (removing deterministic positional phase rotation jitter), combine normalized observed reads (lookahead $s_{\max}$ + Expected Attention) with query-agnostic $\sqrt{\ell_t}\|W_O v_t\|/\|h\|$ ($\alpha_{\text{cov}}=0.5$), and select $E_r$ exact landmarks via Numba `FASTGREEDY` incremental-Cholesky MAP-DPP.
   - *Break points resolved:* (a) Column-norm Pivoted Cholesky ($\|R_{:,j}\|^2/R_{jj}$) selected dense bulk centers and collapsed retrieval to `0%`, whereas MAP-DPP geometric repulsion deterministically surfaces isolated high-leverage facts once redundant clusters saturate. (b) Token surprisal ($I_t=-\log p(x_t|x_{<t})$) was **falsified** on `val`: boosting by $c_I=1.5$ degraded both LM KL (`70.1 -> 90.8`) and retrieval (`0.142 -> 0.086`) by starving low-surprisal induction-trigger tokens (`for`, `is`) in favor of noisy rare WikiText tokens.
4. **Needle-Safe Ridge-Anchored Positive Quadrature** (*Kernel Quadrature / Attention Matching*; Zweiger et al. 2026 + *Radar CLEAN* isolation guard): Keep **exact post-RoPE keys** $\tilde{k}_e = k_{i_e}$ (zero RoPE cancellation). Solve a Nesterov box-QP for $w_e = e^{\beta_e} \in [1, 20]$ anchored at $w=1$ ($\beta=0$) and ridge-anchored LS for $\tilde{V}$ anchored at $V_Y$ ($\lambda_w=\lambda_v=0.4$), snap low-probe-mass isolated needles strictly to $(\beta_e=0, \tilde{v}_e=v_{i_e})$, and enforce a per-head $W_O$-distortion safeguard against pure eviction.
   - *Break points resolved:* (a) Allowing $w_{\min}=0.5$ let bulk probes assign negative $\beta_e<0$ to unqueried needles; enforcing $w_{\min}=1.0$ eliminates needle suppression. (b) Fitting $\beta$ alone without $\tilde{V}$ (`beta_only`) was worse than pure eviction on `val` (`57.8 vs 55.4` at $R=8$; `91.0 vs 88.5` at $R=16$)—joint $(\beta, \tilde{V})$ fitting is an enabling combination. (c) Alternative `Impulse + 1 Quenched Stein-Hermite Background` matched LM KL at $R=8$ (`50.7`) but broke down at $R=16$ (`91.6`, `RetP 0.088`) because sacrificing 1 of $E_r\approx 4$ slots to a merged centroid loses 25% of exact landmarks.

---

## 3. Validation Ablations (`val`, 10 LM Passages + 32 Retrieval Queries)

Leave-one-out component ablations from frozen `QEB-DPP-Quad` (`mp=0.5`, [val_ablations.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-causal-kv-compression/code/val_ablations.json)) vs. baselines ([val_baselines.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-causal-kv-compression/code/val_baselines.json)):

| Variant (`val`) | $R=8$ LM KL $\downarrow$ | $R=8$ Agree | $R=8$ RetRec / RetP | $R=16$ LM KL $\downarrow$ | $R=16$ Agree | $R=16$ RetRec / RetP |
|---|---:|---:|---:|---:|---:|---:|
| Full Cache (`R=1`) | 0.0 | 100.0% | 90.6% / 0.798 | 0.0 | 100.0% | 90.6% / 0.798 |
| `h2o_evict_uniform` (best LM base) | 79.8 ± 8.7 | 88.1% | 3.1% / 0.002 | 103.3 ± 11.5 | 86.4% | 0.0% / 0.001 |
| `paper_proxy_conflict_read` | 86.5 ± 9.7 | 87.7% | 0.0% / 0.001 | 106.4 ± 10.9 | 85.9% | 0.0% / 0.001 |
| `expected_attn_uniform` (best Ret base) | 101.9 ± 11.5 | 86.6% | 21.9% / 0.050 | 127.9 ± 13.1 | 84.9% | 9.4% / 0.007 |
| **`QEB-DPP-Quad` (frozen full)** | **47.6 ± 4.8** | **89.1%** | **46.9% / 0.335** | **80.9 ± 7.8** | **86.5%** | **37.5% / 0.197** |
| `- Spectral-Tail` (uniform alloc) | 85.5 ± 10.6 | 87.9% | 9.4% / 0.008 | 114.1 ± 13.1 | 85.5% | 0.0% / 0.001 |
| `- DPP` (top-$k$ on same $q$) | 55.1 ± 6.1 | 88.1% | 56.2% / 0.340 | 87.2 ± 9.1 | 86.6% | 21.9% / 0.092 |
| `- EB Prior` (real lookahead $Q$ only) | 57.2 ± 5.9 | 88.6% | 46.9% / 0.255 | 88.3 ± 9.8 | 86.3% | 21.9% / 0.062 |
| `- Baseband` (post-RoPE lev & kernel) | 47.5 ± 4.6 | 89.0% | 43.8% / 0.329 | 83.4 ± 9.1 | 86.7% | 37.5% / 0.143 |
| `- Quadrature` (`QEB-DPP-Evict`) | 55.4 ± 5.3 | 87.9% | 46.9% / 0.346 | 88.5 ± 8.9 | 85.8% | 34.4% / 0.186 |
| `- ValueFit` ($\beta$-only quadrature) | 57.8 ± 5.5 | 87.4% | 46.9% / 0.358 | 91.0 ± 8.8 | 85.5% | 40.6% / 0.181 |
| `ALT: Imp+QuenchedBG` | 50.7 ± 4.7 | 88.9% | 53.1% / 0.305 | 91.6 ± 8.4 | 86.2% | 31.2% / 0.088 |

Every component contributes monotonically at tight $R=16$, and 4 of 5 contribute heavily at $R=8$ (baseband demodulation gives a modest retrieval lift at $R=8$ and $+38\%$ `RetP` / $-3\%$ KL at $R=16$).

---

## 4. Final Held-Out `test` Results (Frozen Single Shot)

Strictly disjoint `test` split touched once ([run_test_final.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-causal-kv-compression/code/run_test_final.py), [test_results_final.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-causal-kv-compression/code/test_results_final.json)): **20 WikiText-103 `test` passages** (15,440 next-token predictions/rate) + **16 disjoint `test` haystacks × 4 facts = 64 disjoint queries** (full-cache `RetRec = 90.6%`, `RetP = 0.676`; streaming forward = `121.7 ms/blk` on CPU).

### Main Held-Out Table

| Method (`test`) | $R=8$ LM KL $\downarrow$ | $R=8$ Agree | $R=8$ RetRec / RetP | $R=16$ LM KL $\downarrow$ | $R=16$ Agree | $R=16$ RetRec / RetP | CPU Overhead |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full Cache (`R=1`) | 0.0 | 100.0% | 90.6% / 0.676 | 0.0 | 100.0% | 90.6% / 0.676 | 0.0 ms/blk |
| `h2o_evict_uniform` | 130.9 ± 31.8 | 86.5% | 1.6% / 0.001 | 160.6 ± 33.4 | 84.8% | 0.0% / 0.001 | 4.1 ms/blk |
| `paper_s_evict_global` | 127.7 ± 28.7 | 86.6% | 3.1% / 0.003 | 148.9 ± 30.0 | 84.7% | 0.0% / 0.001 | 8.7 ms/blk |
| `paper_proxy_conflict` | 130.7 ± 29.4 | 86.9% | 0.0% / 0.001 | 153.4 ± 31.9 | 85.6% | 0.0% / 0.001 | 62.4 ms/blk |
| `expected_attn_uniform` | 156.7 ± 30.5 | 85.4% | 17.2% / 0.042 | 192.7 ± 33.4 | 83.6% | 6.2% / 0.016 | 11.6 ms/blk |
| `compactor_lev_uniform` | 174.6 ± 26.6 | 83.2% | 10.9% / 0.033 | 215.8 ± 30.7 | 81.5% | 6.2% / 0.010 | 14.6 ms/blk |
| `tome_key_merge_uniform` | 256.8 ± 34.7 | 81.2% | 0.0% / 0.001 | 278.9 ± 35.2 | 80.4% | 0.0% / 0.001 | 46.8 ms/blk |
| **`QEB-DPP-Evict` (frozen)** | **70.0 ± 11.4** | 88.0% | **53.1% / 0.307** | **120.3 ± 21.7** | 85.1% | **29.7% / 0.111** | **31.2 ms/blk** |
| **`QEB-DPP-Quad` (frozen)** | **69.4 ± 12.7** | **88.7%** | **50.0% / 0.285** | **118.0 ± 22.5** | **85.8%** | **26.6% / 0.070** | **47.7 ms/blk** |

### Paired Bootstrap Comparisons on Held-Out `test` (10,000 Resamples over 20 Passages / 64 Queries)

| Comparison | Rate | Paired LM KL $\Delta$ [95% CI] (% / wins) | Paired RetRec $\Delta$ [95% CI] | Paired RetP $\Delta$ [95% CI] |
|---|---:|---:|---:|---:|
| `QEB-DPP-Quad` vs `h2o_evict_uniform` | 8× | **$-61.5$ [$-104.7, -33.2$]** ($-47.0\%$, **20/20**) | **$+48.4$pp [$+35.9, +60.9$]** | **$+0.284$ [$+0.210, +0.360$]** |
| `QEB-DPP-Quad` vs `paper_proxy_conflict` | 8× | **$-61.3$ [$-99.0, -35.2$]** ($-46.9\%$, **20/20**) | **$+50.0$pp [$+37.5, +62.5$]** | **$+0.284$ [$+0.211, +0.361$]** |
| `QEB-DPP-Quad` vs `expected_attn_uniform` | 8× | **$-87.2$ [$-126.6, -57.9$]** ($-55.7\%$, **20/20**) | **$+32.8$pp [$+18.8, +46.9$]** | **$+0.243$ [$+0.170, +0.320$]** |
| `QEB-DPP-Quad` vs `compactor_lev_uniform` | 8× | **$-105.2$ [$-136.9, -80.8$]** ($-60.2\%$, **20/20**) | **$+39.1$pp [$+26.6, +51.6$]** | **$+0.252$ [$+0.181, +0.325$]** |
| `QEB-DPP-Quad` vs `QEB-DPP-Evict` | 8× | $-0.6$ [$-3.0, +2.5$] ($-0.8\%$, 12/20; Agree $+0.62$pp, 15/20) | $-3.1$pp [$-9.4, +3.1$] | $-0.022$ [$-0.057, +0.013$] |
| `QEB-DPP-Quad` vs `h2o_evict_uniform` | 16× | **$-42.6$ [$-67.5, -23.9$]** ($-26.5\%$, **19/20**) | **$+26.6$pp [$+15.6, +37.5$]** | **$+0.069$ [$+0.034, +0.111$]** |
| `QEB-DPP-Quad` vs `expected_attn_uniform` | 16× | **$-74.7$ [$-100.9, -52.9$]** ($-38.8\%$, **20/20**) | **$+20.3$pp [$+9.4, +31.2$]** | **$+0.054$ [$+0.015, +0.098$]** |
| `QEB-DPP-Evict` vs `expected_attn_uniform` | 16× | **$-72.4$ [$-99.5, -49.7$]** ($-37.6\%$, **20/20**) | **$+23.4$pp [$+12.5, +34.4$]** | **$+0.095$ [$+0.052, +0.145$]** |
| `QEB-DPP-Quad` vs `QEB-DPP-Evict` | 16× | $-2.3$ [$-4.8, +0.5$] ($-1.9\%$, 14/20; Agree $+0.79$pp, 16/20) | $-3.1$pp [$-7.8, +0.0$] | $-0.041$ [$-0.074, -0.018$] |

Notice that at **16× compression**, both frozen `QEB-DPP` variants (`RetRec 26.6–29.7%`, `RetP 0.070–0.111`) recall **more facts** than **any** established training-free baseline recalls at **8× compression** (`17.2% / 0.042`).

---

## 5. Closest Prior Work & Honest Limits

- **Closest home-field work:** *Expected Attention* (Devoto et al. 2025) fits a query Gaussian for closed-form eviction; *Compactor* (Chari & Van Durme 2025) uses key leverage scores for query-agnostic eviction; *Fast KV Compaction via Attention Matching* (Zweiger et al. 2026) fits $\exp(\beta)$ via NNLS and values via LS on probe queries; *ECM* (Li et al. 2026) and *GRKV* (Peng et al. 2026) preserve exact keys while regressing values; `arXiv:2612.33628` learns a write-time neural scorer + conflict groups + merger. Our combination integrates Empirical-Bayes lag-drift shrinkage, un-normalized output-weighted Spectral-Tail Water-Filling across all layers/heads, pre-RoPE baseband Quality-Diversity MAP-DPP, and ridge-anchored needle-safe quadrature into one strictly causal training-free pipeline.
- **Honest limits & nuances:**
  1. **`QEB-DPP-Quad` vs. `QEB-DPP-Evict` on held-out `test`:** While `QEB-DPP-Quad` beat `QEB-DPP-Evict` decisively on `val` KL (`-7.8` at $R=8$, `-7.6` at $R=16$) and won on held-out `test` Top-1 Agreement (`15/20` and `16/20` passages) and median KL (`62.6 vs 64.2` at $R=8$; `98.5 vs 104.2` at $R=16$), 1–2 topic-shift outlier passages (`+22.1` at $R=8$; `+10.8, +11.1` at $R=16$) made the mean KL gain non-significant on `test`, and `QEB-DPP-Evict` retained slightly higher retrieval probability at $R=16$ (`0.111 vs 0.070`) at lower compute (`31 ms/blk` vs `48 ms/blk`). Thus **~90% of the breakthrough over baselines comes from `QEB-DPP` (Empirical-Bayes Spectral-Tail + Baseband MAP-DPP)**, with `+Quad` offering a modest agreement/median-KL upgrade at a small retrieval/outlier trade-off.
  2. **Overhead & raggedness:** `31–48 ms/blk` on CPU is ~25–39% of SmolLM2-135M's `122 ms/blk` streaming forward pass (dominated by `90 × (64×64)` batched `eigvalsh` and `cholesky`); cross-layer budget sharing requires waiting for all layers to finish a block and produces ragged per-head caches (same systems caveat as `arXiv:2612.33628`).
  3. **Scale & retrieval ceiling:** Tested on 135M base LM at 1028-token contexts; even at $R=8$, training-free retrieval (`50–53%`) remains well below full-cache (`90.6%`) and learned write-time scorers (`arXiv:2612.33628`), because an unqueried rare fact with ordinary value norm and ordinary baseband leverage remains fundamentally harder to predict causally without trained semantic weights.
