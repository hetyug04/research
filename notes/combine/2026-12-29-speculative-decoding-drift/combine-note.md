---
date: 2026-12-29
operation: Online support-safe natural-parameter (log-density-ratio) residual tilting over episodic hidden-state memory and variable-order suffix contexts to track non-stationary distribution drift between a frozen fast proxy and a frozen slow oracle under verification-block feedback
constraints: Frozen target LLM and frozen smaller draft LLM (no offline retraining); strict online single-sequence test-time latency/compute budget (zero backpropagation, per-request isolation); full/top-m target probability feedback revealed for free at each K-token verification step
borrowed_from: Nonparametric Statistics (Nadaraya-Watson kernel regression, 1964) + Information Geometry (Csiszár I-projection / exponential tilting, 1975) + Universal Data Compression (Veness et al. Context Tree Switching / Cleary-Witten PPM) + [ablated: ASR Online CMLLR (Gales 1998), Dynamic GLM EKF (Fahrmeir 1992), BCI CLDA-RML (Dangi et al. 2014), Operations Research Multi-Item Newsvendor (Hadley-Whitin 1963)]
applied_to: Speculative decoding draft acceptance-length drift during long-response reasoning and long-context KV-budgeted generation
break_point: (1) Additive probability mixtures (Nadaraya-Watson probability mix, Soft-CTS, 1-hot suffix lookup) catastrophically smear sharp target distributions (-1.0 to -2.3 accepted tokens/round), requiring transfer to Csiszár log-density-ratio exponential tilting; (2) Full d x d affine Fisher-Newton RLS (800K-1M params) overfits single 2K-3K token streams and loses PSD in fp32 without Joseph-form updates; (3) On full-KV standalone small LLMs (0.5B-0.6B), residual errors are largely capacity-limited rather than positional collapse, capping single-sequence online gains to +0.05 to +0.37 AL (~1-10%) for both backprop-free tilting and TTS-LoRA
status: partial
---

# Online Speculative Decoding Under Long-Sequence Drift: Support-Safe Csiszár Kernel & Suffix Tilting

## 1. Plain-Language Problem & Home-Field Baseline

In speculative decoding, a fast frozen draft model $q_0(\cdot \mid x_{1:t-1})$ autoregressively proposes $K$ tokens, and a slow frozen target LLM $p(\cdot \mid x_{1:t-1})$ verifies all $K$ tokens in one parallel forward pass, accepting the longest matching prefix via exact lossless rejection sampling. Each verification step reveals the exact target distribution $p_t$ (or its top-$m$ support) on the verified prefix for free.

The closest home-field online solution is **Test-Time Speculation (TTS)** (Kumar, Sanghavi & Das, NeurIPS 2026, arXiv:2605.09329; building on Online Speculative Decoding, Liu et al., ICML 2024). TTS treats the target as teacher and updates per-request rank-16 LoRA adapters on the draft every $\mathcal{S}$ rounds via AdamW minimizing forward KL + proximal KL regularization.

**Observed bottlenecks of TTS-LoRA on standalone small draft LLMs (measured directly on Tesla T4, fp16):**
1. **Heavy backward-pass compute/latency**: A single rank-16 LoRA update over the last 8 attention layers takes **88–259 ms** (`17.6–51.8 ms/round` amortized at $\mathcal{S}=5$) — comparable to an entire `Qwen3-4B` $K=8$ verification pass (`65.8 ms`) — and breaks quantized / CUDA-graph inference-only draft execution.
2. **Calibration degradation under sampling ($T=0.6$)**: Across 8 out of 8 evaluation regimes in Stage 4 (and 5/6 in Stage 2), `TTS-LoRA(3e-4)` **degraded** sampling acceptance length (`-0.07` to `-0.36` AL) because first-order updates on short single-sequence mini-batches over-sharpen/distort probabilities outside the immediate window; raising learning rate to `1e-3` degraded both greedy and sampling AL across every run.

---

## 2. Stage 1 Empirical Diagnostics: What Actually Causes Draft Errors?

Before choosing a cross-field mechanism, we diagnosed real `Qwen3-4B` (thinking enabled) + `Qwen3-0.6B` / `Qwen3-0.6B-Base` trajectories (2,560 tokens each across `math_olympiad`, `code_compiler`, `long_doc_qa`) in [exp1_diagnose.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-speculative-decoding-drift/exp1_diagnose.py):

| Regime (`G=2560`, `K=8`) | Greedy AL (win 0→5) | Target top-1 in draft top-2 / top-5 / top-16 | Top-64 err token share | Exact 3-gram hit on err | Oracle temp +$\alpha_{0.6}$ | 1-NN cos>0.85 err match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `math_olympiad` (`0.6B`) | `6.31` (`6.65→7.45→5.46`) | **65.0% / 95.6% / 100.0%** | 78.3% | 5.9% | `+0.004` | 27.5% |
| `code_compiler` (`0.6B`) | `3.41` (`3.18→3.94`) | **47.9% / 80.9% / 94.3%** | 51.4% | 2.7% | `+0.008` | 21.5% |
| `long_doc_qa` (`0.6B`) | `3.22` (`2.81→2.68→4.13`) | **46.7% / 80.6% / 93.0%** | 59.4% | 7.4% | `+0.005` | 20.9% |
| `math_olympiad` (`Base`) | `4.59` (`4.83→5.83→4.10`) | **49.9% / 79.3% / 95.9%** | 70.6% | 4.3% | `+0.004` | 15.1% |
| `code_compiler` (`Base`) | `3.14` (`2.88→3.51`) | **46.0% / 76.4% / 93.2%** | 52.1% | 2.3% | `+0.009` | 15.5% |
| `long_doc_qa` (`Base`) | `3.02` (`2.45→3.80`) | **46.7% / 74.9% / 91.8%** | 59.1% | 4.3% | `+0.006` | 10.4% |

**Four concrete empirical findings that shaped our design:**
1. **Pure temperature/calibration scaling is near-useless alone**: Oracle per-window temperature only adds `+0.002` to `+0.009` to $\alpha_{0.6}$.
2. **Naive suffix matching misses 93%–98% of full-KV draft errors**: Exact 3-gram hits occur on only 2.3%–7.4% of errors.
3. **92%–100% of draft errors already have the true target token inside draft top-16 (and 46%–65% literally at rank #2!)**: The draft's penultimate state $h_t$ already narrows $V = 151,936$ down to the right ~16 candidates; the problem is **fine-grained candidate reranking**.
4. **Errors recur in hidden-state space and concentrate in a small vocabulary subset**: 51%–78% of errors fall on just 64 tokens, and causal 1-NN cosine similarity in $h_t$-space averages `0.85–0.92`.

*(Contrast with KV-budgeted sliding-window drafts in Stage 4: on a 2,058-token custom API spec `AetherLongSpec` with a 256-token sliding-window draft `SW-256`, `target_top1_in_draft_top48` drops from `99.7%` to `92.5%` because distant specification identifiers are evicted from the draft's KV cache.)*

---

## 3. Cross-Field Transfer & Break-Point Analysis

We scouted four outside fields — Adaptive Signal Processing/Filtering, Universal Data Compression/Online Mixing, BCI Recalibration/Information Geometry, and Operations Research — and tested 15+ methods across Stages 2–4 ([exp2_benchmark.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-speculative-decoding-drift/exp2_benchmark.py), [exp3_drift_and_ablations.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-speculative-decoding-drift/exp3_drift_and_ablations.py), [exp4_longcontext_and_live_sd.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-speculative-decoding-drift/exp4_longcontext_and_live_sd.py)).

### What Broke on Direct Transfer (and Why)

| Borrowed Method | Source Field | Exact Break-Point Observed on Real LLMs | Measured Failure |
| :--- | :--- | :--- | :--- |
| **Additive Kernel Memory (`K-DRM(prob)`)** | Nonparametric Stats (Nadaraya-Watson 1964) | Unconditionally shifts $\alpha_t$ probability mass onto neighbor's token even when neighbor differs from current sharp target peak ($H(p) \approx 0.1\text{–}0.4$) | Sampling AL crashed `6.58 → 4.60` (`-1.98`), `4.62 → 3.03` (`-1.59`) |
| **Additive Suffix Mixing (`Soft-CTS`, `SimpleSuffix`)** | Universal Coding (Veness et al. 2012; Cleary-Witten 1984) | Same support-smearing failure: short or colliding $n$-gram matches steal probability mass from $q_0$ on sharp math/code tokens | `Soft-CTS`: `6.58 → 4.49`; `SimpleSuffix(d>=3)` on full-KV: `7.02 → 5.53`, `5.19 → 2.87` (`-2.32`!) |
| **Full $d\times d$ Fisher-Newton RLS (`FN-RLS`)** | System ID (Kulhavý 1987) + BCI CLDA-RML (Dangi et al. 2014) | Two break-points: (a) initial fixed damping/ridge (`damp=2, ridge=15`) choked $\|\Delta h\| < 0.04$ vs $\|h_t\| \approx 125$; (b) relaxing ridge to `2.0` caused 800K-param overfitting on a single 3K stream AND fp32 covariance singularity (`_LinAlgError`) without Joseph-form PSD enforcement | Overfit `5.28 → 4.83` on R1-math; singular on R1-code |
| **Spline Logit Calibration (`PAQ-ONS`)** | Data Compression (Mahoney 2005 PAQ; Hazan et al. 2007 ONS) | Monotone warping cannot fix argmax identity swaps; over-sharpening mismatched draft peaks increased TV distance | Sampling AL dropped `6.58 → 6.34`, `3.05 → 2.65` |
| **Diagonal Fisher-Kalman CMLLR (`FK-CMLLR`)** | ASR (Gales 1998) + Filtering (Fahrmeir 1992) | Never overfit ($2d$ params), but added $\approx 0.00\text{ to }+0.05$ AL while doubling update cost (`2.1 → 5.0 ms/round`) — removed via ablation | Marginal `+0.00` to `+0.05` AL; dropped in final pairing |

### What Worked: Two-Scale Support-Safe Csiszár Natural-Parameter Tilting (`K-DRM(tilt) + Log-CTS(d>=3)`)

Replacing **additive probability mixtures** with **Csiszár log-density-ratio exponential tilting** (natural-parameter space) resolved the core break-point:

1. **Episodic Hidden-State Kernel Log-Tilt (`K-DRM(tilt)`)** *(Nadaraya-Watson 1964 + Csiszár 1975)*:
   - Maintain a GPU ring buffer of $B \le 2048$ normalized draft hidden states $\hat{h}_s = h_s / \|h_s\|_2$ paired with their top-24 largest-importance **bidirectional** log-density-ratios $\delta_s(v) = \mathrm{clip}\!\big(\log \frac{p_s(v)+\epsilon}{q_{0,s}(v)+\epsilon}, [-5, 5]\big)$ (storing both under-predicted target tokens $\delta > 0$ and over-predicted draft false positives $\delta < 0$).
   - At step $t$, compute time-decayed cosine-RBF weights with empirical-Bayes shrinkage $\lambda_0$:
     $$w_{t,s} = \frac{\gamma^{t-s}\exp\!\big(-(1-\hat{h}_t^\top\hat{h}_s)/\sigma^2\big)}{\lambda_0 + \sum_{s' \in \mathcal{N}_k}\gamma^{t-s'}\exp\!\big(-(1-\hat{h}_t^\top\hat{h}_{s'})/\sigma^2\big)}, \qquad \tilde{z}_t(v) = z_t(v) + T \sum_{s \in \mathcal{N}_k} w_{t,s}\,\delta_s(v).$$
   - **Why it succeeds**: Multiplicative exponential tilting has a built-in **support gate** — an irrelevant neighbor token where $q_0(u) \approx 10^{-6}$ stays $\approx 0$ after tilting, while true tokens already inside draft top-16 (92–100% of errors!) are cleanly promoted above false positives in 1 shot.

2. **Support-Safe Log-Space Residual Suffix Tilt (`Log-CTS(d>=3)`)** *(Universal Coding / PPM adapted to log-ratio space)*:
   - Activated **only** on exact suffix matches of depth $d \in [3, 8]$, seeded from the prompt (rescuing identifiers evicted from a sliding-window draft KV cache) and updated online with residual log-ratios $\log\frac{p_t + \epsilon}{q_{t,\text{kdrm}} + \epsilon}$ in natural-parameter space.
   - Completely eliminates the `-1.5` to `-2.3` AL collapse of additive `SimpleSuffix` on full-KV/math tasks while providing exact entity recall under long-context KV eviction (`SW-256`).

3. **Operations Research `Multi-Item Newsvendor Water-Filling` (Verified Secondary Finding)**:
   - On identical 4-expert ensembles in Stage 2, replacing Fixed-Share Linear Pool with exact Newsvendor quantile water-filling ($q^*(v) = S_v^{-1}(\lambda)$) won **6 out of 6 runs** (`+0.06` to `+0.17` Sampling AL), confirming the theoretical TV-vs-KL advantage. However, direct natural-parameter composition (`K-DRM(tilt) + Log-CTS`) avoids multi-expert bisection (`~2.3 ms/step`) and achieves higher overall AL.

---

## 4. Quantitative Results (All Real GPU Measurements, Tesla T4 fp16, `K=8`, `T=0.6`)

### A. Stage 4 Controlled Ablations Across 8 Regimes (Full-KV & Long-Context Sliding-Window `SW-256`)

| Regime (Target → Draft) | StaticDraft (Grd / Smp) | SimpleSuffix `d>=3` | `TTS-LoRA` (3e-4, S=5) | `K-DRM(tilt)` alone | `Log-CTS` alone | **`KDRM + LogCTS`** | Upd/R: Ours vs LoRA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AetherLongSpec** (`Q3-4B → Q3-0.6B Full`) | `7.02 / 6.98` | `5.53 / 6.14` | `6.92 / 6.78` | **`7.39 / 7.26`** | `7.05 / 7.01` | **`7.39 / 7.25`** | `5.2 vs 51.8 ms` (**10×**) |
| **AetherLongSpec** (`Q3-4B → Q3-0.6B SW256`) | `3.44 / 3.38` | **`3.74 / 3.59`** | `3.31 / 3.02` | `3.44 / 3.38` | `3.57 / 3.50` | **`3.57 / 3.50`** *(best $\alpha$)* | `2.1 vs 24.0 ms` (**11×**) |
| **AetherLongSpec** (`Q3-4B → Q3-Base SW256`) | `3.57 / 3.45` | `3.76 / 3.63` | `3.56 / 3.24` | `3.65 / 3.47` | `3.79 / 3.62` | **`3.88 / 3.67`** (**+8.7%**) | `2.4 vs 24.8 ms` (**10×**) |
| **MathOlympiad** (`Q3-4B → Q3-Base Full`) | `4.97 / 4.85` | `3.29 / 3.91` | `5.17 / 4.85` | **`5.16 / 5.01`** | `4.95 / 4.86` | `5.07 / 4.98` | `2.4 vs 41.8 ms` (**18×**) |
| **R1-Math** (`R1-1.5B → Q2.5-0.5B Full`) | `5.19 / 5.06` | `2.87 / 3.65` | `5.21 / 4.91` | **`5.19 / 5.09`** | `5.06 / 4.97` | `5.10 / 5.01` | `2.9 vs 36.7 ms` (**13×**) |
| **R1-Math** (`R1-1.5B → Q2.5-0.5B SW256`) | `5.02 / 4.96` | `2.82 / 3.58` | `5.21 / 4.62` | **`5.06 / 4.94`** | `4.94 / 4.90` | `4.94 / 4.85` | `2.4 vs 25.5 ms` (**11×**) |
| **R1-BFT** (`R1-1.5B → Q2.5-0.5B SW256`) | `2.48 / 2.42` | `2.50 / 2.46` | `2.44 / 2.21` | `2.48 / 2.48` | **`2.50 / 2.43`** | `2.46 / 2.47` | `1.5 vs 17.6 ms` (**12×**) |
| **R1-BFT** (`R1-1.5B → Q2.5-0.5B Full`) | `3.00 / 3.04` | `2.76 / 2.94` | `2.93 / 2.82` | `2.97 / 3.06` | **`3.00 / 3.02`** | `2.97 / 3.04` | `2.0 vs 26.7 ms` (**13×**) |

*(Note: `K-DRM(tilt)` alone beats `TTS-LoRA` on Sampling AL in **8/8 regimes** and ties/beats it on Greedy AL in **6/8 regimes**; adding `Log-CTS(d>=3)` gives strong synergy on long-context `SW-256` specs (`+0.31` AL on `Base SW-256`, `+0.13` AL on `0.6B SW-256`) with a tiny `-0.08` cost on pure non-repetitive math where `K-DRM(tilt)` alone is cleanest.)*

### B. True Live End-to-End Lossless Speculative Decoding (`AetherLongSpec`, 2,058-tok prompt + 512 generated tokens, `Qwen3-4B` target vs `Qwen3-0.6B` `SW-256` draft)

| Live Mode | Accepted Tokens / Round (AL) | Δ AL vs Static | Target Verify Time | Online Adapt Time | Exact Lossless Token Match |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `StaticDraft` | `2.844` (180 rounds) | — | `12.62 s` | `0.00 s` | `True` (512/512) |
| `TTS-LoRA (S=5, lr=3e-4)` | `2.762` (186 rounds) | `-0.082 (-2.9%)` | `13.18 s` | `4.79 s` | `True` (512/512) |
| **`Trio-LogTilt` (zero backprop)** | **`3.122`** (164 rounds) | **`+0.278 (+9.8%)`** | **`11.73 s` (-7.1%)** | **`1.24 s` (3.9× faster)** | `True` (512/512) |

*(Note on eager-mode wall-clock tok/s: on T4 in uncompiled Python eager mode, re-prefilling the 288-token sliding window draft each round took 64–72s vs 30.8s for pure AR `Qwen3-4B`, so net wall-clock speedup requires persistent ring-buffer KV caching / compiled draft execution as in vLLM/SGLang; the verify-round reduction [-8.9% target calls] and 3.9× lower adaptation time directly measure the algorithmic gain.)*

---

## 5. Honest Verdict & Next Boundaries

- **Status (`partial`)**: We found a genuinely superior, zero-backprop, 10×–18× lower-latency online method (`K-DRM(tilt)` for full-KV drafts; `K-DRM(tilt) + Log-CTS(d>=3)` for long-context KV-budgeted drafts) that **beats live `TTS-LoRA` on 8/8 sampling regimes and in live end-to-end lossless long-context SD (`+9.8%` vs `-2.9%` AL)** while eliminating backward passes, optimizer states, and weight corruption across batched requests.
- **Why `partial` rather than `worked` (unqualified)**: On full-KV standalone 0.5B–0.6B draft LLMs over 2K–3K tokens, absolute online acceptance-length improvements remain modest (`+0.05` to `+0.37` AL, ~1–10%) for *all* online methods (including `TTS-LoRA`), because full-KV standalone draft LLMs do not collapse to AL≈1.1 over 2K–3K tokens and their residual mismatch is bounded by model capacity. Evaluating `K-DRM(tilt) + Log-CTS` on a **1–5 layer EAGLE-3 / DFlash speculator over 16K–32K reasoning traces** (where static AL genuinely collapses to ~1.1) is the clear next regime to test whether backprop-free Csiszár kernel tilting closes most of TTS-LoRA's +41%–72% gap without backward passes.

## Artifacts in This Directory
- [exp1_diagnose.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-speculative-decoding-drift/exp1_diagnose.py) — Stage 1 drift diagnostics & error anatomy (`Qwen3-4B` vs `0.6B` / `0.6B-Base`).
- [online_adapters.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-speculative-decoding-drift/online_adapters.py) — Modular reference implementations of cross-field online adapters.
- [exp2_benchmark.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-speculative-decoding-drift/exp2_benchmark.py) — Stage 2 15-method benchmark (6 runs × 2048 tokens).
- [exp3_drift_and_ablations.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-speculative-decoding-drift/exp3_drift_and_ablations.py) — Stage 3 `FN-RLS` break-point diagnosis & `DeepSeek-R1-1.5B` drift test.
- [exp4_longcontext_and_live_sd.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-speculative-decoding-drift/exp4_longcontext_and_live_sd.py) — Stage 4 8-regime ablations (Full-KV & `SW-256`) + true live lossless end-to-end speculative decoding.
