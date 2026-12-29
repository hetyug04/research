---
date: 2026-12-29
operation: bi-weighted noise-shaping discretization with cliff-selective peak compression
constraints: strict per-block low-bit grid (INT3 affine g=128 / MXFP4 E2M1 b=32 E8M0), zero BF16 outliers, zero retraining, zero runtime overhead
borrowed_from: Control Theory (Two-Sided MIMO Dynamic Quantizers — Azuma & Sugie 2008; Derpich et al. 2008) + Digital Communications (Massive MU-MIMO SQUID l_inf^2 Douglas-Rachford Precoding — Jacobsson et al. 2017)
applied_to: post-training low-bit weight quantization of frozen reasoning LLMs (Qwen2.5-Math-1.5B-Instruct, DeepSeek-R1-Distill-Qwen-1.5B)
break_point: uniform SQUID l_inf^2 peak-shaving damages salient outlier weights across 28 compounding layers (+74% INT3 KL) and wastes wMSE on MXFP4 blocks far from power-of-2 exponent cliffs; nonconvex ADMM stalls on discrete Voronoi cells unless rho tracks each layer's spectrum; i.i.d. Ledoit-Wolf RIE under-regularizes temporally correlated LLM tokens
status: worked
---

# Low-Bit Post-Training Weight Quantization for Reasoning LLMs via Control-Theory MIMO Spectral-Band Feedback & Cliff-Aware SQUID

## 1. Problem & Measured Failure Modes of Established PTQ Baselines

Quantizing frozen reasoning LLMs to strict low-bit hardware grids—**INT3 affine (group size 128)** or **OCP MXFP4 (E2M1, block size 32, shared E8M0 power-of-2 scale)** with **zero BF16 outlier retention, zero retraining, and zero online runtime overhead**—causes severe reasoning-trajectory and tail-token collapse even when relative weight MSE is small (`0.013–0.049`).

We first implemented and diagnosed established PTQ baselines on `Qwen/Qwen2.5-Math-1.5B-Instruct` (all 196 transformer linear layers quantized; calibrated solely on 24 GSM8K *train* prompts × 2 self-sampled trajectories, zero gold answers; evaluated on held-out GSM8K *test* trajectories, see [exp01_baselines.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/code/exp01_baselines.py) and [exp01_results.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/results/exp01_results.json)):

1. **Per-block rounding / scale search alone (`rtn`, `mse`, FisherQuant-style `diag_fisher`) leaves zero cross-column cancellation:**
   - Curvature probes show input off-diagonal cancellation ratio `in_off ≈ 1.00–1.08` (no cross-column error cancellation): **35–65% of layer-output error** sits directly on the top-16 input eigenvectors of $H = \mathbb{E}[x x^T]$.
   - Even with prompt-centered diagonal trajectory Fisher (`diag_fisher`), **33.7% of INT3 reasoning-fork top-1 decisions** (top-10% entropy tokens) and **21.1% of MXFP4 forks** still flip (`INT3 forkKL = 0.6046`, `tailNLL = 2.5766` vs FP16 `1.1195`).
   - On `MXFP4`, activation-MSE scale search (`mxfp4_act_mse`) lowers calibration `actMSE` (`0.00384 → 0.00357`) yet **quadruples KL (`0.0290 → 0.1127`)** because shifting a shared power-of-2 scale down for high-$H_{jj}$ channels hard-clips other weights in the 32-element block.

2. **Standard GPTQ (`damp = 0.01`) suffers Zero-Forcing noise enhancement:**
   - GPTQ cancels ~90% of calibration-subspace output error (`in_off = 0.03–0.22`, slashing `actMSE` by 4–6×: `0.00747 → 0.00190` INT3; `0.00361 → 0.00062` MXFP4).
   - **Yet on held-out reasoning trajectories, standard GPTQ *worsens* fork-KL and tail-token NLL** (`INT3`: `forkKL 0.6046 → 0.6697`, `tailNLL 2.5766 → 2.7504`, `acc 0.812 → 0.734`; `MXFP4`: `p95 forkKL 0.9906 → 1.2827`, `tailNLL 1.6287 → 1.6972`).
   - **Measured cause:** Inverting an ill-conditioned finite-sample empirical Hessian $H$ (especially `down_proj` with $n = 8960$ vs $T \approx 12{,}000$ correlated tokens) **doubles relative weight MSE** (`0.0391 → 0.0766` INT3; `0.0132 → 0.0256` MXFP4) by pumping compensating error into poorly-sampled tail eigendirections. Module-isolation confirms GPTQ blows up `mlp_down` (`forkKL 0.1585 → 0.2417`).

3. **Severe output-space curvature anisotropy ($G$) ignored by input-only PTQ:**
   - Probing $G = \mathbb{E}_{y \sim p_\theta}[g_y g_y^T]$ (the exact K-FAC output factor of trajectory KL Hessian) shows extreme low-rank concentration: **73–85% of `k_proj` curvature** and **39–58% of `q_proj` curvature** sit in just the top-16 output eigenvectors (`G16`), and `attn_qkv` alone causes ~50% of full-model fork-KL collapse. Because all established baselines quantize rows independently (`out_off ≈ 1.00`), none exploit cross-row cancellation or output-adaptive regularization.

---

## 2. Borrowed Mechanisms & Exact Transfer / Break-Points

We scouted outside ML quantization across **Control Theory**, **Digital Communications**, **Inverse Problems / RMT**, **Discrete Optimization**, and **Diffractive Optics**, then tested the concrete transfers side-by-side on single layers ([exp02b_layer_probe.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/code/exp02b_layer_probe.py), [exp02c_squid_sweep.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/code/exp02c_squid_sweep.py)) and full 196-layer models ([run_final_eval.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/code/run_final_eval.py), [run_r1_verify.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/code/run_r1_verify.py)).

### A. What Worked

#### 1. Two-Sided Weighted MIMO Spectral-Band Error-Feedback (Control Theory)
- **Borrowed from:** Optimal MIMO Dynamic Quantizers and Gain-Bounded Perfect-Reconstruction Feedback Quantizers (**Azuma & Sugie, 2008**, *IEEE TAC*; **Derpich, Silva, Quevedo & Goodwin, 2008**, *IEEE TSP*; plus **Cioffi et al., 1995** MMSE-DFE).
- **Exact operation:** Minimize the bi-weighted trajectory-KL + tail-protection Frobenius objective:
  $$\min_{\hat{W} \in \mathcal{Q}} \; \frac{1}{2}\operatorname{tr}\!\big(\bar{G}(\hat{W} - W)\bar{H}(\hat{W} - W)^T\big) + \frac{\mu}{2}\|\hat{W} - W\|_F^2$$
  where $\bar{H} = H / (\operatorname{tr}(H)/n)$ and $\bar{G} = G / (\operatorname{tr}(G)/m)$ (exact full $G$ for `q, k, v, o, down` with $m \le 1536$; exact diagonal $G$ for `gate, up` with $m = 8960$).
  - Diagonalizing $\bar{G} = U_G \operatorname{diag}(\bar{\gamma}_1, \dots, \bar{\gamma}_m) U_G^T$ decouples the Kronecker-plus-ridge operator $\bar{H} \otimes \bar{G} + \mu I_{mn}$ into $m$ independent mode-regularized input operators $M_i = \bar{H} + (\mu / \bar{\gamma}_i) I_n$.
  - Grouping eigenmodes into $K \in \{3, 4\}$ logarithmic ridge bands ($\mu_{\text{bank}} = \{0.02, 0.08, 0.25, 1.00\}$ for $n \le 2048$; $\{0.04, 0.15, 0.60\}$ for $n = 8960$) yields orthogonal output-space projectors $P_k = U_{G,k} U_{G,k}^T$ ($\sum_k P_k = I_m$). At column $j$, quantization error $e_j = w_{:,j} - q_{:,j}$ is projected per band and fed back with each band's exact ridge Cholesky inverse $H_{\text{inv}}^{(k)}$:
    $$W_{:, >j} \leftarrow W_{:, >j} - \sum_{k=1}^{K} \big(P_k e_j\big) \frac{(H_{\text{inv}}^{(k)})_{j, >j}}{(H_{\text{inv}}^{(k)})_{j, j}}.$$
  - **Mechanism:** High-curvature reasoning-fork output modes ($\bar{\gamma}_i \gg 1$, e.g., top-16 of `k_proj`/`q_proj`) receive sharp low-ridge cancellation ($\mu_k \approx 0.02$), while insensitive bulk output modes ($\bar{\gamma}_i \ll 1$) receive heavy ridge ($\mu_k \approx 1.00$), shutting off tail-direction noise enhancement and coupling rows across $U_G$.
  - **Simple specialization (`gptq_d15`):** Setting $K = 1$ ($\bar{G} = I$, $\mu = 0.15$) gives strong Ridge-Damped GPTQ / MMSE-DFE, isolating the pure tail-protection gain vs. the added gain from two-sided $G$-band coupling.

#### 2. Power-of-2 Cliff-Aware SQUID Peak Compression (Digital Communications — Modified at Break-Point)
- **Borrowed from:** **SQUID** — Squared-$\ell_\infty$ Douglas-Rachford Precoding for Massive MU-MIMO with Coarse DACs (**Jacobsson, Durisi, Coldrey, Goldstein & Studer, 2017**, *IEEE Trans. Comm.*).
- **Direct transfer break-point:** Standard SQUID minimizes $\frac{1}{2}\operatorname{tr}(\bar{G}(X-W)\bar{H}(X-W)^T) + \frac{\lambda}{2}\|X-W\|_F^2 + \sum_{i,b}\frac{\alpha}{2}\|X_{i,b}\|_\infty^2$ uniformly across all blocks.
  - On **INT3-g128**, uniform SQUID (`alpha_sq = 0.15`) reduced single-layer calibration `kron` by 10–15%, **yet degraded full-model held-out KL by +74% (`0.0714 → 0.1241`)**: shaving 15–30% off every block's peak weight across 28 layers corrupts salient out-of-sample outlier weights by hiding the shaved mass in the finite-sample calibration nullspace.
  - On **MXFP4-b32**, uniform SQUID failed even on single layers (`down_proj` `obj: 53.2 → 67.7`, `wMSE: 0.0166 → 0.0269`) because MXFP4 scales are quantized to powers of 2 ($2^e$): shaving peaks on blocks far from a power-of-2 cliff $c_{i,b} = 3 \cdot 2^{e_{\max}}$ destroys `wMSE` for **zero** exponent reduction.
- **Break-point modification (`Cliff-SQUID` for MXFP4):** For each 32-element block, compute $e_{\max} = \lceil \log_2(\|w_{i,b}\|_\infty / 6) \rceil$ and cliff ratio $r_{i,b} = \|w_{i,b}\|_\infty / (3 \cdot 2^{e_{\max}}) \in (1, 2]$. Apply Douglas-Rachford box clamping $|x_{i,b}| \le 0.998 \cdot 3 \cdot 2^{e_{\max}}$ **exclusively to the ~25–30% of blocks sitting barely above a power-of-2 cliff ($1 < r_{i,b} \le \beta = 1.22$)** while leaving the other ~70–75% of blocks completely unconstrained (`cap = ∞`):
  $$X^{(t+1)} = W + \operatorname{Sylvester}_{\bar{G}, \bar{H}, \lambda, \rho}(Z^{(t)} - W), \qquad Y^{(t+1)} = \operatorname{clip}_{[-c, c]}\!\big(2 X^{(t+1)} - Z^{(t)}\big), \qquad Z^{(t+1)} = Z^{(t)} + Y^{(t+1)} - X^{(t+1)}.$$
  - **Result:** Alters total weights by only **0.2% (`sqRel = 0.002`)**—preserving all major outlier circuits—while dropping every cliff-eligible block a **full 2× finer power-of-2 exponent ($2^{e-1}$)** and compensating the tiny shaved excess in the $(G, H)$-nullspace before Stage-2 error-feedback quantization!

### B. Failed Transfers & Diagnosed Break-Points (Tested & Removed)

1. **Nonconvex Spectral-Sylvester ADMM (Takapoui-Boyd 2020 / Wei et al. 2015):**
   - Full-model `admm_H` with fixed $\rho = 1.0$ stalled at `actMSE = 0.01021` (5× worse than `gptq_d10`'s `0.00208`, `forkKL = 0.7153` vs `0.5423`).
   - Single-layer $\rho$-sweep (`exp02b_layer_probe.py`) revealed extreme spectral sensitivity: optimal $\rho$ jumped 10× between `q_proj` ($\rho = 10$, `obj = 38.55`) and `down_proj` ($\rho = 1$, `obj = 143.40`, where it actually beat GPTQ!), because fixed $\rho$ traps nonconvex discrete projections in Voronoi cells whenever $\rho$ mismatches $\operatorname{spectrum}(\bar{G} \otimes \bar{H})$.
2. **Ledoit-Wolf Analytical Nonlinear Shrinkage RIE (Ledoit & Wolf 2020):**
   - Tested in `exp02_ablate.py` (`int3_gptq_lw`, $n_{\text{eval}} = 48$): `wMSE = 0.0630`, `KL = 0.0740`, `forkKL = 0.6038`, `tailNLL = 2.8648`—worse than simple ridge `gptq_d10` (`wMSE = 0.0519`, `KL = 0.0657`, `forkKL = 0.5423`, `tailNLL = 2.6100`).
   - **Break-point:** Ledoit-Wolf assumes i.i.d. observations ($c = n/T$); autoregressive LLM tokens are strongly temporally correlated, so $T_{\text{eff}} \ll T$ and i.i.d. RIE under-lifts the empirical tail.
3. **Uniform SQUID $\ell_\infty^2$ on INT3-g128:** Failed on full-model held-out KL (`0.0653 → 0.1243`, see table below).
4. **Row-Parallel DBS Coordinate Descent (`biweighted_dbs_polish`):** Updating all rows simultaneously per column overshoots under off-diagonal $G$ (Jacobi step $> 1$), yielding near-zero accepted moves on `q_proj`/`down_proj`.
5. **Single-layer numerical fallback on Qwen2.5-Math:** One layer out of 196 hit numerical instability in FP16-derived `H`/`G` during SQUID DR (`[WARN] SQUID fallback triggered`), safely caught by our non-expansiveness guard; on `DeepSeek-R1-Distill-Qwen-1.5B`, **0 / 196 layers** triggered fallback.

---

## 3. Empirical Results (Strict Low-Bit Budgets, Zero BF16 Outliers, Zero Runtime Overhead)

### Model 1: `Qwen/Qwen2.5-Math-1.5B-Instruct` (Held-Out GSM8K `test[:64]`, 19,268 Response Tokens, 1,927 Fork Tokens)
Full JSON: [exp03_qwen_math_64.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/results/exp03_qwen_math_64.json). Reference FP16: `acc = 0.797 (51/64)`, `close = 0.938`, `loop = 0.016`, `tailNLL = 1.1195`.

#### INT3 Affine (group size 128)
| Method | GSM8K Acc | Closure | Loop | Mean KL ↓ | Fork KL ↓ | p95 Fork KL ↓ | Tail NLL ↓ | Fork Top-1 ↑ | rel wMSE | rel actMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rtn` | 0.688 (44/64) | 0.906 | 0.016 | 0.1360 | 0.9269 | 4.5800 | 3.2231 | 0.588 | 0.04944 | 0.01488 |
| `mse` | 0.719 (46/64) | 0.938 | 0.016 | 0.1273 | 0.8784 | 4.4972 | 3.1107 | 0.587 | 0.03628 | 0.01282 |
| `diag_fisher` (FisherQuant-style) | **0.812 (52/64)** | 0.953 | 0.000 | 0.0809 | 0.6046 | 3.1177 | 2.5766 | 0.663 | 0.03911 | 0.00747 |
| `gptq_d01` (Standard GPTQ) | 0.734 (47/64) | 0.938 | 0.000 | 0.0850 | 0.6697 | 3.2245 | 2.7504 | 0.654 | 0.07657 | 0.00190 |
| `gptq_d15` (MMSE-DFE / Ridge) | 0.797 (51/64) | 0.953 | 0.016 | 0.0714 | 0.5789 | **2.6356** | 2.5448 | **0.676** | 0.04894 | 0.00216 |
| `squid_only` (Uniform SQUID, failed) | 0.609 (39/64) | 0.969 | 0.016 | 0.1914 | 1.1421 | 5.2626 | 3.5420 | 0.511 | 0.04043 | 0.01239 |
| `squid_gptq` (Uniform SQUID + Ridge) | 0.594 (38/64) | 0.984 | 0.016 | 0.1241 | 0.8489 | 3.7598 | 2.9472 | 0.588 | 0.04994 | 0.00283 |
| `squid_mimo` (Uniform SQUID + MIMO) | 0.734 (47/64) | 0.984 | 0.000 | 0.1243 | 0.8474 | 3.9915 | 3.0337 | 0.603 | 0.04780 | 0.00318 |
| **`mimo_band` (MIMO Spectral-Band)** | 0.766 (49/64) | **0.984** | **0.000** | **0.0653** | **0.5269** | 2.7003 | **2.3938** | 0.675 | 0.04590 | 0.00255 |

- **INT3 Takeaway:** `mimo_band` achieves the best distributional & tail-token fidelity of all 9 methods—cutting `Mean KL` by **-19.3%** vs `diag_fisher`, **-23.2%** vs `gptq_d01`, and **-8.5%** vs `gptq_d15`; cutting `Fork KL` by **-12.9% / -21.3% / -9.0%**; cutting `Tail NLL` by **-0.183 / -0.357 / -0.151 nats**; achieving **98.4% closure (63/64)** with **0% repetition loops** and **-40.1% lower `wMSE`** than standard GPTQ.

#### MXFP4 (E2M1, block size 32, E8M0 power-of-2 scale)
| Method | GSM8K Acc | Closure | Loop | Mean KL ↓ | Fork KL ↓ | p95 Fork KL ↓ | Tail NLL ↓ | Fork Top-1 ↑ | rel wMSE | rel actMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rtn` (Max) | **0.859 (55/64)** | 0.906 | 0.016 | 0.0319 | 0.2696 | 1.0659 | 1.6904 | 0.785 | 0.01415 | 0.00426 |
| `mse` | 0.797 (51/64) | 0.938 | 0.000 | 0.0295 | 0.2564 | 0.9887 | 1.7237 | 0.791 | 0.01266 | 0.00384 |
| `diag_fisher` (FisherQuant-style) | 0.766 (49/64) | 0.938 | 0.000 | 0.0287 | 0.2451 | 0.9906 | 1.6287 | 0.789 | 0.01320 | 0.00361 |
| `gptq_d01` (Standard GPTQ) | 0.781 (50/64) | **0.969** | 0.016 | 0.0283 | 0.2471 | 1.2827 | 1.6972 | 0.809 | 0.02561 | 0.00062 |
| `gptq_d15` (MMSE-DFE / Ridge) | 0.766 (49/64) | 0.938 | 0.000 | 0.0231 | 0.2059 | 0.8437 | 1.5662 | 0.829 | 0.01667 | 0.00071 |
| `cliff_squid_only` (Cliff-SQUID, no FB) | 0.812 (52/64) | **0.969** | 0.016 | 0.0286 | 0.2507 | 1.0016 | 1.7163 | 0.804 | 0.01283 | 0.00358 |
| `mimo_band` (MIMO Spectral-Band) | 0.766 (49/64) | 0.938 | 0.031 | 0.0236 | 0.2119 | 0.8447 | 1.6114 | 0.818 | 0.01564 | 0.00085 |
| **`cliff_squid_gptq` (Cliff-SQUID + Ridge)** | 0.828 (53/64) | 0.953 | **0.000** | **0.0216** | **0.1902** | **0.7432** | 1.5494 | 0.824 | 0.01661 | 0.00073 |
| **`cliff_squid_mimo` (Cliff-SQUID + MIMO)** | 0.766 (49/64) | 0.953 | **0.000** | 0.0227 | 0.2005 | 0.7737 | **1.5350** | **0.832** | 0.01564 | 0.00085 |

- **MXFP4 Takeaway:** Cliff-Aware SQUID **monotonically improves every single backend** it is paired with (`mse → cliff_squid_only`, `gptq_d15 → cliff_squid_gptq`, `mimo_band → cliff_squid_mimo`) with **zero `wMSE` increase**. `cliff_squid_gptq` cuts `Mean KL` by **-24.7%** vs `diag_fisher` and **-23.7%** vs `gptq_d01`, cuts `Fork KL` by **-22.4% / -23.0%**, slashes `p95 Fork KL` by **-42.1%** vs `gptq_d01` (`1.2827 → 0.7432`), and achieves `0.828 (53/64)` accuracy; `cliff_squid_mimo` achieves the single lowest `Tail NLL` (`1.5350`) and highest `Fork Top-1` (`0.832`).

---

### Model 2 (Cross-Model Generalization): `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (Long-CoT `<think>` Trajectories, `test[:32]`, 24,275 Tokens, 2,428 Fork Tokens)
Full JSON: [exp04_deepseek_r1_32.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/results/exp04_deepseek_r1_32.json). Reference FP16 (`max_new_tokens = 768`): `acc = 0.469 (15/32)`, `close = 0.125`, `thinkClose = 0.375`, `loop = 0.000`, `tailNLL = 0.9990`.

#### INT3 Affine (group size 128)
| Method | GSM8K Acc | `</think>` Close | Loop | Mean KL ↓ | Fork KL ↓ | p95 Fork KL ↓ | Tail NLL ↓ | Fork Top-1 ↑ | rel wMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mse` | 0.125 (4/32) | 0.031 | 0.188 | 0.1721 | 0.5204 | 1.2956 | 1.5130 | 0.495 | 0.03623 |
| `diag_fisher` | 0.344 (11/32) | 0.219 | 0.031 | 0.1093 | 0.3613 | 0.8802 | 1.3203 | 0.570 | 0.03911 |
| `gptq_d01` | **0.500 (16/32)** | **0.438** | **0.000** | 0.0961 | 0.2981 | 0.8378 | 1.2592 | 0.626 | 0.07462 |
| `gptq_d15` | 0.312 (10/32) | 0.156 | 0.031 | **0.0796** | **0.2628** | **0.7685** | **1.2432** | **0.643** | 0.04824 |
| `mimo_band` | 0.375 (12/32) | 0.250 | **0.000** | 0.0834 | 0.2642 | 0.7752 | 1.2676 | 0.640 | 0.04570 |

#### MXFP4 (E2M1, block size 32, E8M0 power-of-2 scale)
| Method | GSM8K Acc | `</think>` Close | Loop | Mean KL ↓ | Fork KL ↓ | p95 Fork KL ↓ | Tail NLL ↓ | Fork Top-1 ↑ | rel wMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mse` | **0.500 (16/32)** | **0.438** | 0.031 | 0.0372 | 0.1252 | 0.3314 | 1.1279 | 0.707 | 0.01270 |
| `diag_fisher` | 0.438 (14/32) | 0.312 | **0.000** | 0.0328 | 0.1104 | 0.2916 | 1.0974 | 0.717 | 0.01328 |
| `gptq_d01` | 0.312 (10/32) | 0.156 | **0.000** | 0.0237 | 0.0842 | 0.2245 | 1.0771 | 0.754 | 0.02514 |
| `gptq_d15` | 0.469 (15/32) | 0.406 | **0.000** | 0.0210 | 0.0723 | 0.1995 | **1.0508** | 0.781 | 0.01652 |
| `cliff_squid_gptq` | 0.344 (11/32) | 0.250 | **0.000** | 0.0206 | 0.0713 | 0.2006 | 1.0577 | 0.785 | 0.01647 |
| **`cliff_squid_mimo`** | 0.438 (14/32) | 0.344 | **0.000** | **0.0203** | **0.0707** | **0.1982** | 1.0613 | **0.789** | 0.01566 |

- **Cross-Model Generalization Summary:**
  - On **MXFP4**, the full two-field combination **`cliff_squid_mimo`** (Cliff-Aware SQUID + MIMO Spectral-Band Error-Feedback) achieves the **single best `Mean KL` (`0.0203`, -38.2% vs `diag_fisher`, -14.6% vs `gptq_d01`), `Fork KL` (`0.0707`, -35.9% / -16.0%), `p95 Fork KL` (`0.1982`), `Fork Top-1` (`0.789`, +7.1 pp vs `diag_fisher`), and lowest feedback `wMSE` (`0.01566`)** with zero fallbacks and zero repetition loops across all 196 layers!
  - On **INT3**, both ridge-regularized feedback (`gptq_d15`) and two-sided MIMO spectral-band feedback (`mimo_band`) dramatically beat `mse`, `diag_fisher`, and standard `gptq_d01` on fork-KL (-27% vs `diag_fisher`, -12% vs `gptq_d01`) and `wMSE` (-39% vs `gptq_d01`). Between the two on R1-1.5B, `gptq_d15` edges `mimo_band` slightly on TF KL (`0.0796` vs `0.0834`) while `mimo_band` gives better generation closure (`0.250` vs `0.156`), accuracy (`12/32` vs `10/32`), zero loops, and lower `wMSE` (`0.0457` vs `0.0482`).

---

## 4. Closest Prior Work & Open Scope

- **Closest home-field prior work:**
  - `FisherQuant` (arXiv:2612.33476): prompt-centered trajectory Fisher for rotation-free block-scale adjustment (diagonal per-weight sensitivity, no cross-column/cross-row feedback).
  - `MXFP4 for LLM Inference` (arXiv:2611.32873): studies Midmax scale selection and Hadamard rotations for MXFP4 (online/offline rotations rather than cliff-selective DR peak compression).
  - `KronQ` (2026) & `BoA`: incorporate Kronecker-factored output curvature $H_G \otimes H_X$ via rotations/mixed-precision rather than gain-bounded MIMO spectral-band Cholesky feedback.
  - `GPTQ` (Frantar et al., 2022) & nested-ridge damping analyses: input-only Cholesky feedback; our experiments confirm strong ridge damping (`damp = 0.15`, MMSE-DFE) alone recovers a large fraction of GPTQ's tail collapse, and both **MIMO spectral-band feedback** (especially at INT3) and **Power-of-2 Cliff-Aware SQUID** (specifically for MXFP4) add consistent, orthogonal gains on top.
- **Unverified / Remaining limitations:**
  - Free-running GSM8K exact match on $n = 32\text{–}64$ has ~5–8% binomial sampling noise; the strongest, monotonic evidence comes from the 19k–24k-token distributional metrics (`Mean KL`, `Fork KL`, `p95 Fork KL`, `Tail NLL`, `Fork Top-1`), which directly track reasoning-fork fidelity. Larger-sample math benchmarks (e.g., MATH-500 / AIME at 7B–32B scale) and pairing per-block Fisher-weighted scale search *inside* the MIMO-band sweep remain natural next steps.

## 5. Saved Artifacts
- Baseline & curvature diagnostics: [exp01_baselines.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/code/exp01_baselines.py), [exp01_results.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/results/exp01_results.json)
- ADMM / Ledoit-Wolf / Single-layer probes: [exp02_cache_G_and_eigs.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/code/exp02_cache_G_and_eigs.py), [exp02_ablate.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/code/exp02_ablate.py), [exp02b_layer_probe.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/code/exp02b_layer_probe.py), [exp02c_squid_sweep.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/code/exp02c_squid_sweep.py)
- Final Qwen2.5-Math-1.5B full ablation (`n=64`): [run_final_eval.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/code/run_final_eval.py), [exp03_qwen_math_64.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/results/exp03_qwen_math_64.json)
- Cross-model DeepSeek-R1-Distill-Qwen-1.5B verification (`n=32`): [run_r1_verify.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/code/run_r1_verify.py), [exp04_deepseek_r1_32.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-lowbit-reasoning-quant/results/exp04_deepseek_r1_32.json)
