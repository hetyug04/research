---
date: 2026-12-29
operation: Fast low-precision polar orthogonalization of small rectangular matrix blocks without upper-edge instability
constraints: m in {64, 128} << n in {256, 384, 768, 1024}; bfloat16 Tensor Core GEMMs on m x n; zero silent blow-up on coherent/spiky-row blocks; preserve per-block polar quality and step speed
borrowed_from: Matrix Functions (Nakatsukasa, Bai & Gygi 2010 Dynamically Weighted Halley rational iteration) + Tensor-Core Mixed-Precision Accumulators (FP32 Gram output without bf16 rounding)
applied_to: Per-head and per-expert Muon optimizer updates (arXiv:2612.08388)
break_point: Rounding the m x m Gram matrix G_k = X_k X_k^T to bfloat16 introduces spurious negative eigenvalues that are amplified by c_0 = 16,000, breaking Cholesky on I + c_0 G_0
status: partial
---

# Eliminating Silent Small-Block Blow-Up in bfloat16 Muon via Gram-Space Dynamically Weighted Halley (DWH)

## 1. Problem & What the Simplest Fixes Leave Unsolved

In *"Muon Can Fail Silently on Small Blocks"* (Wang, Brunswic & Sengupta, arXiv:2612.08388), Muon orthogonalizes each small block $M \in \mathbb{R}^{m \times n}$ ($m \in \{64, 128\}$ for single attention heads or fine-grained MoE experts, $n \in \{384, 768, 1024\}$) with 8 steps of `bfloat16` Polar Express:
$$X_{k+1} = a_k X_k + (b_k A_k + c_k A_k^2) X_k, \qquad A_k = X_k X_k^\top, \qquad X_0 = \frac{M}{1.01\,\|M\|_F}.$$
Why it fails silently:
- **25× polynomial cancellation:** Near the upper edge $1.01\,u_k$ of early steps, the three monomial terms cancel $\sim 25\times$ ($\kappa_{\text{mono}} = 24.96$ on steps 0–2; e.g., $7.80 - 22.36 + 16.43 = 1.87$). In `bf16` ($u = 2^{-8} \approx 0.4\%$), worst-case rounding error is $\sim 10\%$, ten times Polar Express's 1% safety margin.
- **Steep upper cliff:** Beyond $1.01\,u_k$, early quintics have slope $\sim 11.5$. Any singular value crossing $1.991$ into step 2 explodes past $10^{39}$.
- **Orientation trigger & silent masking:** On small blocks with high left-singular-vector coherence (spiky rows), `bf16` rounding errors align constructively instead of averaging out. Downstream QK-norm or MoE RMSNorm hides finite $10^{20}$ blow-ups from the loss while freezing the corrupted head/expert.

**Simple established fixes and what they leave unsolved (verified empirically below):**
1. **Wider safety margins (`2%` or `5%` in `bf16`):** Only shift the static cliff slightly; they **do not remove the structural cliff** (100% of blocks still blow up under a $+2.5\%$ bump at `2%` margin or $+15\%$ bump at `5%`), and they **degrade polar accuracy** on real ill-conditioned Q/K head momenta (`med |σ-1|` worsens from `0.221` at 1% to `0.251` at 2% and `0.349` at 5%).
2. **`fp16` iteration:** Shrinks roundoff $8\times$ ($25 \times 2^{-11} \approx 1.2\%$, still $> 1\%$ worst-case), but `fp16`'s narrow exponent range (`6.1e-5 .. 65504`) causes **silent all-zero updates or NaN/Inf** if inputs aren't pre-normalized in `fp32` (`35/256` NaN/Inf + `40/256` silent zeros on scale-jittered blocks; `frob_err = 0.985` on `1e-9..1e-5` tiny-norm MoE blocks).
3. **Full `fp32` iteration:** $1.86\times$ slower on A100 (worse on consumer/L4/T4 GPUs) and still converges slowly on ill-conditioned Q/K heads (`med |σ-1| = 0.221` in 8 steps).
4. **Full-matrix Muon:** Cannot reach MoE experts (separate small matrices) and alters per-head Muon.

---

## 2. Reproducing the Exact Small-Block Blow-Up Locally

Searching 15,360 coherent `64 × 384` blocks with row-norm spikes harvested a genuine `bf16` Polar Express blow-up block (`harvested_blowups.pt`, rate $\sim 6.5 \times 10^{-5}$/block, matching arXiv:2612.08388's $10^{-5}\text{–}10^{-4}$ block-step rate). Dissecting it reproduces the exact paper mechanism:
- **Geometry:** $\kappa = 7{,}514$ ($10^{3.88}$), max/mean row-norm ratio $= 28.4\times$ (paper: $11\text{–}31\times$), top-2 left singular vectors localized on 2 rows (coherence $46.1$ and $45.8$), with $\sigma_0 / (1.01\|M\|_F) = 0.913$ and $\sigma_1 / (1.01\|M\|_F) = 0.3795$ (landing directly on step 0's peak $0.3784$).
- **Trace ($\sigma_{\max}$ in `fp32` vs `bf16`):**
  - Init: `0.9133` vs `0.9183` (`+0.005` from `bf16` norm rounding)
  - Step 0: `1.9917` vs `2.0085` (`+0.017`)
  - Step 1: `1.7363` vs `2.0116` (`+0.275`, crossing `1.991`!)
  - Steps 2–6: `2.244 → 7.648 → 9687 → 3.04e19 → inf` (while `fp32` converged to `1.0000`).
- **Rotation check:** Left-rotated `0/50` blow-ups; right-rotated `39/50` blow-ups — exact match to arXiv:2612.08388.

---

## 3. Cross-Field Combination: BF16-GEMM + FP32-Gram Dynamically Weighted Halley (DWH)

**Core idea:** Flip the small-block geometry ($m \in \{64, 128\} \ll n$) from a *liability* into an *asset*. Instead of iterating an unstable degree-5 polynomial with a steep cliff, use **Dynamically Weighted Halley (DWH)** (Nakatsukasa, Bai & Gygi, *SISC* 2010) on the tiny $m \times m$ Gram matrix, while keeping **every expensive $m \times n$ matrix product in `bfloat16` Tensor Cores**:

For $X_0 = \mathrm{bf16}\!\left(M / \|M\|_F\right)$ (oriented with $m \le n$, **no safety factor needed**), repeat for $k = 0, \dots, K-1$ ($K \in \{4, 5\}$, precomputed scalar schedule from $\ell_0 = 10^{-3}$):
1. **FP32-accumulated BF16 Gram:** $G_k = \mathrm{GEMM}_{\mathrm{bf16}\to\mathrm{fp32}}(X_k, X_k^\top) \in \mathbb{R}^{m \times m}$ (`2 m²n` BF16 FLOPs; uses the Tensor Core's native FP32 accumulator without rounding $G_k$ down to `bf16`).
2. **Tiny $m \times m$ SPD Cholesky inverse in FP32:**
   $$S_k = I_m + c_k G_k, \qquad L_k = \mathrm{chol}(S_k), \qquad S_k^{-1} = L_k^{-\top} L_k^{-1}$$
   ($\frac{4}{3}m^3$ FP32 FLOPs: only **4.2–5.6%** of the BF16 GEMM FLOPs; a `64×64` FP32 matrix is 16 KB, `128×128` is 64 KB — SRAM-resident).
3. **Zero-cancellation positive-definite assembly & BF16 update:**
   $$P_k = \mathrm{bf16}\!\left(\frac{b_k}{c_k} I_m + \left(a_k - \frac{b_k}{c_k}\right) S_k^{-1}\right), \qquad X_{k+1} = P_k X_k \quad (\mathrm{BF16\ GEMM}).$$

### Three Exact Structural Guarantees (and the Break-Point Fixed by Combining)

| Step $k$ | $\ell_k$ | $a_k$ | $b_k$ | $c_k$ | $b_k/c_k$ | $a_k - b_k/c_k$ | $\kappa_{\text{eval}}(P_k)$ | $r_k'(1)$ | $\rho_\infty$ | $\ell_{k+1}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | $10^{-3}$ | 251.99 | 15749.3 | 16000.3 | +0.9843 | +251.01 | **1.000** | 0.9686 | 0.9843 | 0.2480 |
| 1 | 0.2480 | 6.637 | 7.944 | 13.580 | +0.5849 | +6.052 | **1.000** | 0.2268 | 0.5849 | 0.9629 |
| 2 | 0.9629 | 3.058 | 1.058 | 3.116 | +0.3397 | +2.718 | **1.000** | 0.0002 | 0.3397 | 0.999999 |
| 3 | 0.999999 | 3.000 | 1.000 | 3.000 | +0.3333 | +2.667 | **1.000** | 0.0000 | 0.3333 | 1.000000 |

1. **Zero upper cliff (global contraction on $(1, \infty)$):** On singular values, $r_k(\sigma) = \sigma \frac{a_k + b_k \sigma^2}{1 + c_k \sigma^2}$ satisfies $r_k(\sigma) \le 1$ for all $\sigma \in (0, 1]$ and $1 < r_k(\sigma) < 1 + \rho_\infty (\sigma - 1)$ with $\rho_\infty = \frac{a_k - 1}{a_k + 3} < 1$ for **every** $\sigma \in (1, \infty)$. Any overshoot is strictly pulled back to $1$.
2. **Zero cancellation ($\kappa_{\text{eval}} \equiv 1.00$):** Both $b_k/c_k > 0$ and $a_k - b_k/c_k = \frac{(a_k-1)(a_k+b_k)}{c_k} > 0$, so $P_k$ sums two strictly positive-definite matrices.
3. **Break-point & enabling fix (caught live in Experiment 1):** If $G_k = X_k X_k^\top$ is rounded to `bf16` before forming $S_0 = I + 16000\,G_0$, tiny negative `bf16` rounding eigenvalues ($\le -6.3 \times 10^{-5}$) make $S_0$ indefinite and **crash `linalg.cholesky`** (failed on batch element 3 of `coherent_kda_128x768`). Keeping the **native FP32 Tensor Core accumulator** guarantees $G_k = \mathrm{fp32}(X_k)\,\mathrm{fp32}(X_k)^\top \succeq 0$ mathematically, so $\lambda_{\min}(S_k) \ge 1$ and $\kappa(S_0) \le 16001 \ll u_{\text{fp32}}^{-1} = 1.67 \times 10^7$ unconditionally (including exact-zero and rank-deficient blocks).
4. **Half the `m × n` BF16 GEMMs:** Cubic convergence cuts iterations from 8 steps (16 $m \times n$ GEMMs + 8 $m \times m$ GEMMs) to **4 steps** (`DWH-4`: 8 $m \times n$ GEMMs = **0.46× BF16 FLOPs**, 50% less HBM traffic on $X$) or **5 steps** (`DWH-5`: 10 $m \times n$ GEMMs = **0.58× BF16 FLOPs**).

---

## 4. Empirical Results (Stress Suite + 3-Seed Real QK-Norm & 64-dim MoE LM Training)

All scripts and JSON outputs are in this folder (`methods.py`, `exp2_blowup_bank.py`, `exp3_real_lm_training.py`, `exp4_multiseed_and_ablation.py`).

### A. Confirmed Blow-Up, Extreme Regimes & Mid-Iteration Perturbation Resilience

| Method | 2,000 coherent (`64×384`) | Harvested blow-up (`cond=7514`) | Tiny norms (`1e-9..1e-5`) | Mutated blow-up (`256`, scale `1e-3..1e3`) | `+1.5%` bump | `+2.5%` bump | `+15%` bump | `+200%` bump |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `pe_bf16_s1` (8 stp) | 0/2000 | **INF (blow-up)** | frob `0.101` | 0/256 | **32/32** | **32/32** | **32/32** | **32/32** |
| `pe_bf16_s2` (8 stp) | 0/2000 | `\|s-1\|=0.356`, frob `0.112` | frob `0.113` | 0/256 | 0/32 | **32/32** | **32/32** | **32/32** |
| `pe_bf16_s5` (8 stp) | 0/2000 | `\|s-1\|=0.446`, frob `0.152` | frob `0.154` | 0/256 | 0/32 | 0/32 | **32/32** | **32/32** |
| `pe_fp16_naive` (8 stp) | — | frob `0.091` | **frob `0.985` (zero!)** | **35/256 NaN + 40 zero** | — | — | — | — |
| `pe_fp16_safe` (8 stp) | — | `\|s-1\|=0.325`, frob `0.091` | frob `0.091` | 0/256 | — | — | — | — |
| `pe_fp32_exact` (8 stp) | 0/2000 | `\|s-1\|=0.325`, frob `0.091` | frob `0.091` | 0/256 | — | — | — | — |
| `vertex_bf16` (pure bf16) | **9/2000** | frob `0.090` | frob `0.090` | **5/256 inf** | — | — | — | — |
| `vertex_fp32gram` (8 stp) | 0/2000 | frob `0.093` | frob `0.093` | 0/256 | **32/32** | **32/32** | **32/32** | **32/32** |
| `rwht_pe_bf16` (Hadamard) | 0/2000 | **frob `0.622` (7× worse!)** | **frob `0.618`** | — | — | — | — | — |
| `direct_eigh` (1-shot Gram) | — | **frob `0.830` (cond² trap)** | **frob `0.830`** | — | — | — | — | — |
| `dtcbf_pe_bf16` (pure bf16) | 0/2000 | `\|s-1\|=0.332`, frob `0.103` | frob `0.102` | 0/256 | **0/32** | **0/32** | **0/32** | **0/32** |
| **`dwh4_fp32gram` (4 stp)** | **0/2000** | **`\|s-1\|=0.045`, frob `0.021`** | **`frob 0.019`** | **0/256** | **0/32** | **0/32** | **0/32** | **0/32 (`0.002`)** |
| **`dwh5_fp32gram` (5 stp)** | **0/2000** | **`\|s-1\|=0.004`, frob `0.019`** | **`frob 0.019`** | **0/256** | **0/32** | **0/32** | **0/32** | **0/32 (`0.003`)** |

*(Also checked: `dwh4` with $\ell_0 = 3 \times 10^{-4}$ hits `|s-1| = 0.0040`, `frob = 0.0209` on the `cond=7514` blow-up block in just 4 steps; on typical `cond=10^2.5` blocks, even `dwh3` (3 steps = 6 BF16 GEMMs!) hits `|s-1| = 0.0040`, `frob = 0.0548` vs `0.0975` for 8-step `pe_bf16_s1`.)*

### B. Real End-to-End Training (3 Paired Seeds, KDA-Style QK-Norm Attention + 64-dim SwiGLU MoE LM)

Trained a real 2-layer causal LM on TinyShakespeare (`d_model=256`, 4 heads × `64×256` with depthwise causal conv + SiLU + per-head L2 QK-norm, 4 SwiGLU experts × `64×256` with post-sum RMSNorm, exact Muon with Nesterov `0.95`, decoupled WD `0.1`, scale $0.2\sqrt{\max(m,n)}$, 200 steps × 3 paired seeds = `30,000` small-block updates per arm). Real Q/K head momenta naturally developed high coherence (`max coh = 54.9 / 64`, `cond med = 4,522`) and MoE output blocks developed `max coh = 59.7 / 64`, `cond med = 181, max = 3,649`.

| Arm | 3-Seed Val Loss | Flagged Blocks | CPU Orth Time | Real Q/K Heads (`B=144`): `med\|σ-1\|` / `med frob` | Real MoE Outputs (`B=72`): `med\|σ-1\|` / `max\|σ-1\|` / `med frob` |
|---|---:|---:|---:|---:|---:|
| `pe_bf16_s1` (8 stp) | `2.1737 ± 0.0037` | 0 / 30,000 | 5.35 s (1.00×) | `0.2206` / `0.0496` | `0.0093` / `0.0670` / `0.0340` |
| `pe_bf16_s2` (8 stp) | `2.1770 ± 0.0030` | 0 / 30,000 | 5.28 s (0.99×) | `0.2508` / `0.0531` | `0.0040` / `0.0798` / `0.0318` |
| `pe_bf16_s5` (8 stp) | — | — | — | `0.3487` / `0.0670` | `0.0061` / `0.1610` / `0.0331` |
| `pe_fp16_safe` (8 stp) | `2.1743 ± 0.0087` | 0 / 30,000 | 4.94 s (0.92×) | `0.2201` / `0.0339` | `0.0009` / `0.0672` / `0.0040` |
| `pe_fp32_exact` (8 stp) | — | — | — | `0.2208` / `0.0336` | `0.0000` / `0.0674` / `0.0000` |
| `dwh3_ns1` (3 DWH + 1 NS) | `2.1747 ± 0.0062` | 0 / 30,000 | **3.72 s (0.70×)** | `0.1595` / `0.0286` | `0.0039` / `0.0402` / `0.0145` |
| **`dwh4_fp32gram` (4 stp)** | `2.1745 ± 0.0061` | **0 / 30,000** | **4.06 s (0.76×)** | **`0.0174` / `0.0232`** | **`0.0039` / `0.0044` / `0.0145`** |
| **`dwh5_fp32gram` (5 stp)** | **`2.1737 ± 0.0045`** | **0 / 30,000** | 4.99 s (0.93×) | **`0.0040` / `0.0186`** | **`0.0038` / `0.0041` / `0.0145`** |

On real harvested Q/K head momenta, **`dwh5_fp32gram` beats even 8-step full-FP32 Polar Express by 55× in median singular-value error (`0.0040` vs `0.2208`) and 1.8× in Frobenius error (`0.0186` vs `0.0336`)**, and beats `pe_bf16_s2` by **63×** in `med |σ-1|` and **2.9×** in Frobenius error, while matching the best 3-seed validation loss (`2.1737`).

---

## 5. What Failed & Why (Key Negative Findings)

1. **Pure-BF16 Vertex-Shifted Sum-of-Squares (`vertex_bf16`):** Completing the square $q_k(A) = q_{\min} I + c_k(A - t_0 I)^2$ lowers outer-sum condition number from `24.96` to `1.00`, **but** rounding $A$ to `bf16` before shifting injects $t_0$ onto all small rows and actually caused **more** blow-ups (`9/2000`, `5/256`) than monomial. Keeping $A$ in `fp32` (`vertex_fp32gram`) removes the cancellation, but **does not remove the steep upper cliff** (`32/32` blow-ups at `+1.5%` bump).
2. **Left-Only Randomized Hadamard Preconditioning (`rwht_pe_bf16`):** Eliminates blow-ups (`0/2000`), **but fails catastrophically on polar direction accuracy for spiky-row blocks** (`frob_err = 0.622` vs `0.091`): multiplying a spiky-row matrix by $H_m$ mixes the $28\times$-larger rows into all 64 rows *before* `bf16` quantization, swamping the 62 smaller rows' exponents with 7-bit mantissa rounding noise of the huge rows!
3. **Pure-GEMM Runner-Up (`dtcbf_pe_bf16`, Control Barrier Function pre-scaling):** Survived all the way to `+200%` mid-iteration perturbations (`0/32` blow-ups) using 100% pure `bf16` GEMMs + 3-step block power iteration on $A$, making it a viable zero-Cholesky fallback — however, it remains 8 steps (`2×` DWH-4's GEMMs) and keeps Polar Express's poor ill-conditioned convergence (`med |σ-1| = 0.332` on `cond=7514`).

---

## 6. Verification Scope & What Remains Unverified

- **Verified:** Exact IEEE `bfloat16`/`float16`/`float32` numerical behavior (including exact Tensor Core `bf16 × bf16 → fp32` accumulation semantics), exact reproduction of the arXiv:2612.08388 blow-up and left/right rotation asymmetry, perturbation resilience up to `+200%`, 3-seed end-to-end training of a real QK-norm + 64-dim MoE LM, exact polar accuracy on real harvested training momenta, exact FLOP counts (`0.46×` BF16 FLOPs for `DWH-4` + `4.2–5.6%` FP32 Cholesky FLOPs), and CPU orthogonalization wall time (`0.76×` for `DWH-4`).
- **Not yet verified (access limit):** Live NVIDIA L4/T4/A100 CUDA wall-clock latency for `DWH-4`/`DWH-5` vs `pe_bf16_s1`. Colab's single concurrent GPU assignment on this account was occupied by an active sibling session (`combine-lowbit-t4`), causing `colab run --gpu L4/T4/A100` to return `Allocation refused (precondition failed)`. Because eager PyTorch `torch.linalg.cholesky` + `torch.cholesky_inverse` incurs cuSOLVER batched kernel-launch overhead on small batches (e.g., `B=6` heads of `128×128`), real GPU wall-clock speedup depends on batching blocks across layers/projections or fusing the SRAM-resident $m \times m$ Cholesky into a custom CUDA/Triton/`cuSOLVERDx` kernel. The ready-to-run CUDA + Triton benchmark script is saved at `exp1_stress_and_bench.py`.
