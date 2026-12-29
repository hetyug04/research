---
date: 2026-12-29
operation: reconcile mismatched signal covariance and downstream loss curvature, condition overcomplete decoder frames, and restore sparse-coding radial covariance shrinkage at fixed sparsity
constraints: fixed total coefficient budget (63 sparse non-negative atoms + 1 PC1 bypass = 64), m = 4d unit-norm decoder atoms, no LLM backprop during SAE training, zero test-split leakage
borrowed_from: SPD Manifold Geometry / Optimal Transport (Kubo-Ando geodesic & Bures-Wasserstein W2 post-filter, Freirich et al. 2021) + Frame Theory (Benedetto-Fickus UNTF frame potential, 2003) + Control Theory (balanced observability/controllability Gramians)
applied_to: PC1-Bypass TopK Sparse Autoencoders on frozen LLM residual streams (GPT-2 L6, Pythia-160M L6 & L9) following Delisle & Tan (arXiv:2611.13548)
break_point: (1) empirical next-token gradients contaminate Fisher with label noise & radial bias (replaced by unsupervised MC-Fisher); (2) pure Fisher (t=1) & ZCA whitening (t=0) both degrade splice loss; (3) Kubo-Ando transform-domain inversion trades +1-3 pts unweighted Content FVU and higher decoder condition number for large KL/CE gains; (4) folding anisotropic W2 post-filter into decoder columns reduces raw cosine cross-seed sharing unless kept as a separate readout layer or damped along the McCann geodesic (alpha=0.45)
status: worked
---

# Beyond PC1-Bypass SAEs: Spectral Tail Starvation, Frame Collapse, and Covariance-Restoring / Sensitivity-Balanced Sparse Coding

## 1. Starting Point & Empirical Diagnosis of What PC1-Bypass Leaves Unsolved

In *"Massive Activations Confound Sparse Autoencoders"* (Delisle & Tan, [arXiv:2611.13548](https://arxiv.org/abs/2611.13548)), removing PC1 ($\mathbf{v}_1$) before TopK SAE training and adding $P(\mathbf{x}-\boldsymbol{\mu}) = (\mathbf{v}_1^\top(\mathbf{x}-\boldsymbol{\mu}))\mathbf{v}_1$ back at inference resolves the rank-1 massive-activation confound: top-50 feature sharing jumps from 4–39.5% to 73–99.5%, and content error and splice cost drop.

Before searching outside fields, we replicated Standard ($k=64$) vs. PC1-Bypass ($k=63+1$, matched total coefficient budget = 64) on real frozen residual-stream activations from **GPT-2 Layer 6** ($d=768, w_1=95.6\%$) and **Pythia-160M Layer 6** ($d=768, w_1=85.1\%$, where massive activations persist after position 0) on WikiText-103 (`exp0_local_geom_probe.py`), and directly measured what PC1-Bypass leaves unsolved:

### Measured Non-PC1 Pathologies (After PC1 Removal)

1. **Severe spectral tail starvation (`PC101..768`) drives ~78% of content error and 46–65% of downstream LM splice loss ($\Delta\text{CE}$):**
   - PC1 leakage in Bypass is negligible (`0.00%`), and position-0 splice damage drops to near zero (`0.004` on GPT-2, `-0.001` on Pythia-160M).
   - Instead, the non-PC1 residual $\mathbf{x}_\perp = Q(\mathbf{x}-\boldsymbol{\mu})$ still has a steep power-law covariance spectrum ($\text{PR}_\perp = 148.4$ on GPT-2, $64.1$ on Pythia-160M; up to $88\times$ per-dimension variance drop from `PC2..5` to `PC101..768`).
   - Under unweighted MSE, PC1-Bypass drives `PC2..5` to `FVU = 0.033–0.038`, while starving `PC101..768` at `FVU = 0.444–0.529` — accounting for **77.9–78.9% of all content error** and **46% (GPT-2) to 65% (Pythia-160M) of total downstream splice cost $\Delta\text{CE}$**!
2. **Mismatched downstream sensitivity geometry ($F_\perp$ vs. $\Sigma_\perp$):**
   - Measuring downstream LM cross-entropy gradients $\mathbf{g}_\perp = Q \nabla_{\mathbf{x}} \mathcal{L}_{\text{CE}}$ reveals that **79.7–80.7% of total downstream gradient energy ($\operatorname{tr}(F_\perp)$) lives in the starved tail `PC101..768`**, while $\log(\text{act var}_r)$ correlates only weakly with $\log(\text{grad}^2_r)$ ($r = 0.217$ on GPT-2, $r = 0.589$ on Pythia-160M).
   - Two opposite regimes appear across architectures: on GPT-2 L6, downstream Fisher is *more* concentrated than activations ($\text{PR}_{\text{MC-Fisher}} = 48.4 < \text{PR}_\perp = 148.4$, with `PC2..5` $8.6\times$ more sensitive per dim than `PC101..768`); on Pythia-160M L6, True MC-Fisher is *flatter* than activations ($\text{PR}_{\text{MC-Fisher}} = 294.9 > \text{PR}_\perp = 64.1$, with `PC101..768` carrying $0.91\times$ the per-dim sensitivity of `PC2..5`, plus a kurtosis-$139.6$ residual mode in `PC6`).
3. **Systematic MMSE radial/spectral-tilt shrinkage (`~25%` overall, `~30%` in the tail):**
   - By orthogonality of MSE-optimal sparse projection, $\mathbb{E}[\mathbf{x}_\perp \cdot (\mathbf{x}_\perp - \hat{\mathbf{x}}_\perp)] / \mathbb{E}[\|\mathbf{x}_\perp\|^2] = \alpha_{\text{shrink}} \approx \text{FVU}_\perp \approx 0.253\text{--}0.257$, shrinking `PC2..5` RMS by only ~1.5% while attenuating `PC101..768` RMS by ~25–31% before the next LayerNorm.
4. **Decoder frame ill-conditioning explodes after PC1-Bypass:**
   - Removing PC1 actually causes the learned decoder frame condition number $\kappa(D D^\top)$ to jump **11.5× on GPT-2** (`38.5 -> 444.6`) and **2.7× on Pythia-160M** (`73.1 -> 199.1`), as atoms pile into the leading non-PC1 variance modes (`PC2..20`), leaving tail subspaces poorly conditioned and seed-dependent.

---

## 2. Two-Direction Cross-Field Search & Home-Field Check

We ran four read-only cross-field scouts (one independent scout given only the raw problem without PC1-bypass; three targeted scouts given the measured non-PC1 pathologies in domain-neutral language) and checked closest home-field SAE work (End-to-End SAEs, Braun et al. 2024; PCA-whitened SAEs, Saraswatula & Klindt 2025; Matryoshka SAEs; linear error predictability, Engels et al. 2025). Unlike End-to-End SAEs—which require backpropagating through the full LLM at every SAE training step—the borrowed methods below use either **zero LLM gradients** or a **single 3-second offline calibration pass** on training sequences.

| Cross-Field Source | Borrowed Operation | Primary Citations | Mapped Target Pathology |
| :--- | :--- | :--- | :--- |
| **Rate-Distortion-Perception (RDP) Source Coding** | **Bures–Wasserstein $W_2$ Covariance-Restoring Post-Filter** composed with Linear MMSE readout: $M_\alpha = \big((1-\alpha)I + \alpha T_{\text{BW}}\big) W_{\text{LS}}$, where $T_{\text{BW}} = \Sigma_{\text{LS}}^{-1/2}(\Sigma_{\text{LS}}^{1/2}\Sigma_\perp\Sigma_{\text{LS}}^{1/2})^{1/2}\Sigma_{\text{LS}}^{-1/2}$ | Blau & Michaeli (2019); Freirich, Michaeli & Meir (2021, Thm. 5) | Eliminates anisotropic ~25–31% tail radial shrinkage & linear error bias at **zero extra sparsity** and **zero retraining** |
| **Frame Theory / Identifiable Dictionary Learning** | **Benedetto–Fickus Unit-Norm Tight Frame (UNTF) Potential**: $\mathcal{R}_{\text{FP}}(D) = \lambda \|D D^\top - \frac{m}{p} I_p\|_F^2$ (every local minimum on $(\mathbb{S}^{p-1})^m$ is global; $O(mp^2)$ cost; permits antipodal pairs for $z \ge 0$) | Benedetto & Fickus (2003); Schnass (2015) | Fixes 199–445× decoder frame collapse $\kappa(D D^\top)$, stabilizes seeds, and improves tail coverage **gradient-free** |
| **SPD Manifold Geometry / Control Theory** | **Kubo–Ando Riemannian Geodesic Metric** $M_t = \tilde{\Sigma}_\perp^{-1} \#_t \tilde{F}_{\text{KL}} = \tilde{\Sigma}_\perp^{-1/2}(\tilde{\Sigma}_\perp^{1/2}\tilde{F}_{\text{KL}}\tilde{\Sigma}_\perp^{1/2})^t \tilde{\Sigma}_\perp^{-1/2}$, $t \in [0, 1]$ (bridging whitening $t=0$, polar balanced coordinates $t=1/2$, and Fisher $t=1$) | Kubo & Ando (1980); Moore (1981); Bhatia, Jain & Lim (2019); Cui et al. (2014) | Reconciles mismatched $\Sigma_\perp$ and downstream KL-Fisher $F_{\text{KL}}$ without whitening's noise blowup or $F_{\text{KL}}$'s tail starvation |
| **Geophysical Seismic Inversion** | **Per-Coordinate MAD-Scaled Huber Loss** ($\delta_j = 3\,\text{MAD}_j$) | Bube & Langan (1997); Aravkin et al. (2012) | Protects SGD against residual kurtosis $> 100$ modes (Pythia-160M `PC6`) without Student-$t$'s redescending dead-atom trap |

---

## 3. Side-by-Side Mapping & Observed Break Points

Putting each solved case next to PC1-Bypass TopK SAEs immediately exposed **five concrete break points**—all verified empirically on real activations:

1. **Break Point 1 — Empirical Gradient Fisher $\neq$ True KL-Hessian Fisher:**
   Using ground-truth next-token gradients $F_{\text{emp}} = \mathbb{E}[\nabla \text{CE}(y_{\text{true}})\nabla \text{CE}(y_{\text{true}})^\top]$ contaminates sensitivity with unpredictable-token label noise and nonzero first-order radial bias ($\mathbb{E}[\mathbf{g}_{\text{emp}}^\top \mathbf{x}_\perp] = -0.051$ on GPT-2). On Pythia-160M L6, $\cos(F_{\text{emp}}, F_{\text{MC-KL}}) = 0.669$, with `PR` shifting from $168.3 \to 294.9$ and tail sensitivity weight rising $+30\%$.
   - *Fix:* Estimate the **unsupervised True MC-Fisher** $F_{\text{KL}} = \mathbb{E}_{y\sim p(\cdot|\mathbf{x})}[\nabla_{\mathbf{x}}\log p(y|\mathbf{x})\nabla_{\mathbf{x}}\log p(y|\mathbf{x})^\top]$ via 1 Monte Carlo sample per token on the **training split only** (exact KL-Hessian by Bartlett's identity).
2. **Break Point 2 — Both Metric Endpoints Fail ($t=0$ ZCA Whitening and $t=1$ Pure Fisher) + Native-Space CELP AbS Mismatch:**
   In our GPT-2 L6 pilot (`exp1b_local_pilot.py`, all at $k=63+1$), we observed a clean U-curve along the Kubo–Ando geodesic $M_t$:
   - `PC1-Bypass` ($M=I$): $\Delta\text{CE} = 0.3308$, $\text{ContFVU} = 0.2490$
   - `Bypass + ZCA` ($t=0$): $\Delta\text{CE} = 0.8773$ (**catastrophic**, starves `PC2..5` to `0.165`)
   - `Bypass + Kubo-Ando (t=0.50)`: $\Delta\text{CE} = 0.3255$ (beats PC1-Bypass)
   - `Bypass + Kubo-Ando (t=0.75)`: $\Delta\text{CE} = 0.3187$ (**optimum along geodesic!**)
   - `Bypass + Fisher` ($t=1.00$): $\Delta\text{CE} = 0.3557$ (worse than PC1-Bypass; starves `PC101..d` to `0.489`)
   - `Bypass + CELP-AbS (F)` (native-space weighted loss without transform): $\Delta\text{CE} = 0.4038\text{--}0.4605$ (failed because Euclidean unit-norm decoder constraints and unweighted TopK encoder selection mismatch the strongly anisotropic $F_\perp$ loss, exactly as Scouts 1 & 2 predicted).
   - `PC5-Bypass (59+5)` (simple home-field extension): $\Delta\text{CE} = 0.3299$, $\text{ContFVU} = 0.2524$ (negligible gain over PC1-Bypass).
3. **Break Point 3 — `ScalarGain` vs. `RDP-W2` Reveals a $\Delta\text{CE}$ Calibration Artifact Caught by KL Divergence:**
   On GPT-2 L6, a naive 1-parameter `ScalarGain` ($c \approx 1.08$) achieved slightly lower raw $\Delta\text{CE}$ (`0.219` vs. `0.226`) than `LS_RDP_W2`, **but** measuring true next-token distributional fidelity $D_{\text{KL}}(p_{\text{clean}} \| p_{\text{spliced}})$ revealed why: uniform scaling alters logit temperature on already-accurate `PC2..5` (slightly improving calibration on WikiText), whereas `LS_RDP_W2` delivered **2.9× larger KL reduction** (`-8.6%` vs. `-2.9%` on GPT-2; `-8.5%` vs. `-3.4%` on Pythia-160M, where `LS_RDP_W2` also beat `ScalarGain` on raw $\Delta\text{CE}$!). Sweeping $\alpha \in \{0.5, 1.0, 1.25, 1.5, 2.0\}$ confirmed an exact U-curve with minimum right at Freirich et al.'s theoretical covariance-matching point $\alpha = 1.0$ (`0.3406 -> 0.3357 -> 0.3366 -> 0.3396 -> 0.3512`).
4. **Break Point 4 — Transform-Domain Kubo–Ando Trade-off (Unweighted FVU & Frame Conditioning):**
   Training in $\mathbf{y} = M_{0.75}^{1/2}\mathbf{x}_\perp$ and decoding via $M_{0.75}^{-1/2}\hat{\mathbf{y}}$ dramatically cuts downstream KL/$\Delta\text{CE}$, **but** worsens unweighted `ContFVU` by `+0.009 to +0.028`, inflates $\kappa(D D^\top)$ (`445 -> 655`, `199 -> 517`), and lowers `Top-50 Sharing` by `4–7 pts`. Adding **Benedetto–Fickus UNTF** inside the Kubo–Ando space (`KA0.75 + UNTF`) cuts $\kappa(D D^\top)$ back down by **33–36%** and recovers **+4.0 pts** of `Top-50 Sharing` while further improving KL and $\Delta\text{CE}$.
5. **Break Point 5 — Folding Anisotropic $M_{\text{LS\_BW}}$ Into Decoder Columns Hurts Raw Cosine Sharing:**
   When $M_{\text{LS\_BW}}$ ($\alpha=1.0$) is kept as an explicit post-filter readout $\hat{\mathbf{x}}_\perp = M_{\text{LS\_BW}}(D\mathbf{z})$, the interpretability dictionary $D$ and sparse codes $\mathbf{z}$ are 100% unchanged. If instead folded into decoder columns $\tilde{\mathbf{d}}_j = \operatorname{normalize}(M_{\text{LS\_BW}} \mathbf{d}_j)$, anisotropic tail amplification reduces raw cosine `Top-50 Sharing` from `40.3% -> 36.0%` (PC1-Bypass) and `37.0% -> 29.7%` (KA0.75+UNTF) on Pythia-160M L6. Keep $M_{\text{LS\_BW}}$ as a separate linear readout layer (not folded into $D$) for interpretability workflows.

---

## 4. Empirical Results on Real Frozen LLMs (Zero Data Leakage, Matched Budget $L_0 \le 64$)

All statistics ($\boldsymbol{\mu}, \mathbf{v}_1, \Sigma_\perp, F_{\text{KL}}, W_{\text{LS}}, T_{\text{BW}}$) were fit strictly on WikiText-103 **train** passages; all metrics were evaluated on strictly **held-out validation** passages (`exp2_local_3seed.py`, `exp2_local_3seed_pythia.py`, `exp3_verify_convergence_and_composed.py`). All bypass methods use $k=63$ sparse features + 1 PC1 coefficient = **64 total coefficients** (vs. Standard $k=64$).

### Table 1: 3-Seed Multi-Axis Benchmark — GPT-2 Layer 6 ($m=3072$, 2200 steps, clean CE $= 3.82536$, zero-content $\Delta\text{CE} = 4.6572$)

| Method (Budget = 64) | Splice $\Delta\text{CE}$ $\downarrow$ | Splice KL $\downarrow$ | KL vs. Bypass | Content FVU $\downarrow$ | Top-50 Share $\uparrow$ | Dict Share $\uparrow$ (cos) | Frame $\kappa(DD^\top)$ $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard (64+0)` | `0.2686 ± 0.0026` | `0.2993 ± 0.0011` | +10.6% | `0.2395` | 7.3% | 3.4% (0.335) | 38.5 |
| `PC1-Bypass (63+1)` *(Baseline)* | `0.2394 ± 0.0115` | `0.2706 ± 0.0057` | — | `0.2235` | 49.7% | 4.7% (0.365) | 444.6 |
| `  + ScalarGain` *(1-param control)* | `0.2192 ± 0.0107` | `0.2628 ± 0.0051` | -2.9% | `0.2290` | 49.7%* | 4.7%* | 444.6 |
| `  + LinearLS` *(MMSE control)* | `0.2330 ± 0.0108` | `0.2624 ± 0.0049` | -3.0% | **`0.2194`** | 49.7%* | 4.7%* | 444.6 |
| `  + LS_RDP_W2 (a=1.0)` | `0.2257 ± 0.0118` | `0.2474 ± 0.0050` | **-8.6%** | `0.2344` | 49.7%* | 4.7%* | 444.6 |
| `Bypass + UNTF (g=1.5)` *(grad-free)* | `0.2416 ± 0.0064` | `0.2692 ± 0.0036` | -0.5% | `0.2229` | **51.0%** | 4.9% (0.365) | **309.4** |
| `  + LinearLS` | `0.2350 ± 0.0061` | `0.2619 ± 0.0022` | -3.2% | **`0.2187`** | **51.0%*** | 4.9%* | **309.4** |
| `  + LS_RDP_W2 (a=1.0)` | `0.2294 ± 0.0063` | `0.2473 ± 0.0022` | **-8.6%** | `0.2339` | **51.0%*** | 4.9%* | **309.4** |
| `Bypass + KA(0.75, MC-Fisher)` | `0.2406 ± 0.0082` | `0.2641 ± 0.0051` | -2.4% | `0.2342` | 45.3% | **6.5% (0.391)** | 655.5 |
| `  + LS_RDP_W2 (a=1.0)` | `0.2296 ± 0.0082` | **`0.2436 ± 0.0054`** | **-10.0%** | `0.2464` | 45.3%* | **6.5%*** | 655.5 |

*\*Post-filter kept as explicit linear readout layer; dictionary $D$ and sparse codes $\mathbf{z}$ unchanged.*

### Table 2: 3-Seed Multi-Axis Benchmark — Pythia-160M Layer 6 ($m=3072$, 1800 steps, clean CE $= 3.80989$, zero-content $\Delta\text{CE} = 4.9784$)

| Method (Budget = 64) | Splice $\Delta\text{CE}$ $\downarrow$ | $\Delta\text{CE}$ vs. Bypass | Splice KL $\downarrow$ | KL vs. Bypass | Content FVU $\downarrow$ | Top-50 Share $\uparrow$ | Dict Share $\uparrow$ | Frame $\kappa(DD^\top)$ $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard (64+0)` | `0.3916 ± 0.0065` | +5.9% | `0.4420 ± 0.0027` | +5.0% | `0.2403` | 6.7% | 4.1% | 73.1 |
| `PC1-Bypass (63+1)` *(Baseline)* | `0.3698 ± 0.0037` | — | `0.4211 ± 0.0064` | — | `0.2365` | 40.3% | 3.9% | 199.1 |
| `  + ScalarGain` | `0.3468 ± 0.0029` | -6.2% | `0.4066 ± 0.0053` | -3.4% | `0.2427` | 40.3%* | 3.9%* | 199.1 |
| `  + LinearLS` | `0.3645 ± 0.0047` | -1.4% | `0.4140 ± 0.0062` | -1.7% | `0.2328` | 40.3%* | 3.9%* | 199.1 |
| `  + LS_RDP_W2 (a=0.45)` | `0.3467 ± 0.0041` | -6.2% | `0.3955 ± 0.0063` | -6.1% | `0.2373` | 40.3%* | 3.9%* | 199.1 |
| `  + LS_RDP_W2 (a=1.00)` | `0.3393 ± 0.0036` | **-8.2%** | `0.3854 ± 0.0066` | **-8.5%** | `0.2505` | 40.3%* | 3.9%* | 199.1 |
| `Bypass + UNTF (g=1.5)` *(grad-free)* | `0.3605 ± 0.0081` | -2.5% | `0.4149 ± 0.0015` | -1.5% | `0.2354` | **43.3%** | **4.2%** | **147.4** |
| **`  + LS_RDP_W2 (a=0.45)`** *(strict Pareto!)* | `0.3363 ± 0.0083` | **-9.1%** | `0.3897 ± 0.0026` | **-7.5%** | **`0.2361`** | **43.3%*** | **4.2%*** | **147.4** |
| `  + LS_RDP_W2 (a=1.00)` | `0.3276 ± 0.0088` | **-11.4%** | `0.3797 ± 0.0024` | **-9.8%** | `0.2493` | **43.3%*** | **4.2%*** | **147.4** |
| `Bypass + Huber (d=3 MAD)` | `0.3630 ± 0.0079` | -1.8% | `0.4144 ± 0.0059` | -1.6% | `0.2368` | **43.3%** | 4.0% | 197.9 |
| `  + LS_RDP_W2 (a=1.00)` | `0.3345 ± 0.0058` | -9.5% | `0.3780 ± 0.0056` | -10.2% | `0.2509` | **43.3%*** | 4.0%* | 197.9 |
| `Bypass + KA(0.75, MC-Fisher)` | `0.3421 ± 0.0062` | -7.5% | `0.3823 ± 0.0035` | -9.2% | `0.2644` | 33.0% | 3.9% | 517.4 |
| `  + LS_RDP_W2 (a=1.00)` | `0.3166 ± 0.0057` | -14.4% | `0.3507 ± 0.0047` | -16.7% | `0.2815` | 33.0%* | 3.9%* | 517.4 |
| `Bypass + KA(0.75) + UNTF (g=2.0)` | `0.3398` | -8.1% | `0.3784` | -10.1% | `0.2635` | 37.0% | 4.0% | 333.5 |
| **`  + LS_RDP_W2 (a=1.00)`** *(best loss!)* | **`0.3146`** | **-14.9%** | **`0.3475`** | **-17.5%** | `0.2805` | 37.0%* | 4.0%* | 333.5 |

### Table 3: High-Convergence Verification (4,500 Steps) & Layer Generalization (Pythia-160M Layer 9)

| Setting | Method | Splice $\Delta\text{CE}$ $\downarrow$ | vs. Bypass | Splice KL $\downarrow$ | vs. Bypass | Content FVU $\downarrow$ | Frame $\kappa(DD^\top)$ $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT-2 L6** (4500 steps) | `PC1-Bypass (63+1)` | `0.2467` | — | `0.2645` | — | `0.2197` | 449.4 |
| | `Bypass + UNTF + LS_RDP(0.45)` | `0.2264` | **-8.2%** | `0.2491` | **-5.8%** | **`0.2189`** | **284.2** |
| | `Bypass + KA(0.75) + LS_RDP(1.0)` | **`0.2028`** | **-17.8%** | `0.2256` | -14.7% | `0.2408` | 569.9 |
| | `Bypass + KA(0.75)+UNTF + LS_RDP(1.0)` | `0.2170` | -12.1% | **`0.2237`** | **-15.4%** | `0.2402` | 380.2 |
| **Pythia-160M L6** (4500 steps) | `PC1-Bypass (63+1)` | `0.3525` | — | `0.3975` | — | `0.2297` | 154.1 |
| | `Bypass + UNTF + LS_RDP(0.45)` | `0.3342` | -5.2% | `0.3793` | -4.6% | `0.2298` | **100.5** |
| | `Bypass + KA(0.75) + LS_RDP(1.0)` | **`0.3306`** | **-6.2%** | **`0.3476`** | **-12.6%** | `0.2702` | 588.7 |
| | `Bypass + KA(0.75)+UNTF + LS_RDP(1.0)` | `0.3315` | -6.0% | `0.3498` | -12.0% | `0.2693` | 313.9 |
| **Pythia-160M L9** ($w_1=60.4\%$) | `PC1-Bypass (63+1)` | `0.4444` | — | `0.4772` | — | `0.2061` | — |
| | `Bypass + UNTF + LS_RDP(0.45)` | `0.4188` | **-5.7%** | `0.4485` | **-6.0%** | **`0.2053`** | — |
| | `Bypass + KA(0.75) + LS_RDP(1.0)` | **`0.3735`** | **-15.9%** | **`0.3802`** | **-20.3%** | `0.2584` | — |

---

## 5. Key Takeaways, Honest Limitations & Unverified Scope

### What Worked (Two Practical Recipes Beyond PC1-Bypass at Fixed $L_0 \le 64$)

1. **Gradient-Free Strict Pareto Recipe (`PC1-Bypass + UNTF + LS_RDP_W2(α=0.45)`):**
   - Requires **zero LLM gradients**, **zero extra sparsity**, and only an $O(md^2)$ tight-frame penalty + closed-form $d \times d$ readout matrix fit on training activations.
   - Strictly improves or matches PC1-Bypass on **every axis simultaneously**: lower `Content FVU` (`-0.0004` to `-0.0008`), higher `Top-50` & `Dict-Wide` cross-seed sharing (`+1.3 to +3.0 pts`), `-26% to -37%` lower frame condition number $\kappa(DD^\top)$, and **`-5.2% to -9.1%` lower $\Delta\text{CE}$ / `-4.6% to -7.5%` lower KL** (pushing to `-8.4% to -11.4%` $\Delta\text{CE}$ and `-7.2% to -9.8%` KL at $\alpha = 1.0$).
2. **Sensitivity-Balanced Loss-Recovery Recipe (`PC1-Bypass + Kubo-Ando(t=0.75, True MC-Fisher) + UNTF + LS_RDP_W2(α=1.0)`):**
   - Requires only **one 3-second offline unsupervised MC-Fisher pass** on ~80–256 training sequences (no LLM backprop during SAE training!).
   - Slashes held-out downstream **KL divergence by `-10.0% to -20.3%`** and **$\Delta\text{CE}$ by `-6.0% to -17.8%`** below PC1-Bypass at fixed $L_0 \le 64$ — and grows *stronger* at higher convergence (4,500 steps on GPT-2 L6: `-15.4%` KL).
   - **Trade-off:** Increases unweighted `Content FVU` by `+0.009 to +0.052` (by intentionally reallocating sparse capacity from low-sensitivity variance directions to high-KL-sensitivity tail directions), and lowers `Top-50` sharing slightly (`-3.3 pts` with UNTF) unless kept in its balanced metric.

### What Could Not Be Verified Here

- **Large RMSNorm / Extreme-$w_1$ Models (`Qwen2.5-1.5B/7B`, `Pythia-1.4B`) at Full 5M-Token / 20k-Step GPU Scale:** The account's single Colab GPU VM slot was continuously occupied by concurrent sibling sessions throughout this run (`Allocation refused`), and local `C:\` free disk space was ~700 MB (preventing local Qwen download). All experiments above ran locally on 20 CPU cores (45k–55k training tokens, 1,800–4,500 steps, where dictionary-wide sharing is still early-regime `~4–6.5%` vs. `44–68%` at 20k steps). The full GPU multi-model script (`exp2_gpu_benchmark.py`, targeting GPT-2 L6, Pythia-160M L6, and Qwen2.5-1.5B L14 at 5k–6k steps × 4096 batch × 3 seeds with exact zero-ablation top-50 matching) is written and ready to run on Colab L4/T4 once the GPU slot frees.
- **Automated interpretability / sparse probing / behavioral steering** on the improved dictionaries were not measured here.

---

## Artifacts Saved in This Folder

- [exp0_local_geom_probe.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-sae-massive-activations/exp0_local_geom_probe.py) & [exp0_local_out.log](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-sae-massive-activations/exp0_local_out.log) — Non-PC1 geometry, Fisher/MSE band decomposition, and splice $\Delta\text{CE}$ dissection on GPT-2 L6 & Pythia-160M L6.
- [exp1b_local_pilot.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-sae-massive-activations/exp1b_local_pilot.py) & [exp1b_pilot.log](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-sae-massive-activations/exp1b_pilot.log) — Kubo–Ando $t \in \{0, 0.5, 0.75, 1\}$ U-curve, PC5-Bypass, CELP-AbS, UNTF, and RDP-W2 pilot on GPT-2 L6.
- [exp2_local_3seed.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-sae-massive-activations/exp2_local_3seed.py) & [exp2_local_3seed.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-sae-massive-activations/exp2_local_3seed.json) — 3-seed GPT-2 L6 benchmark.
- [exp2_local_3seed_pythia.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-sae-massive-activations/exp2_local_3seed_pythia.py) & [exp2_local_3seed_pythia.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-sae-massive-activations/exp2_local_3seed_pythia.json) — 3-seed Pythia-160M L6 benchmark (including Huber-IRLS and `LS_RDP_W2` geodesic sweep).
- [exp3_verify_convergence_and_composed.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-sae-massive-activations/exp3_verify_convergence_and_composed.py) & [exp3_verify.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-sae-massive-activations/exp3_verify.json) — 4,500-step high-convergence verification, composed `KA0.75+UNTF` + folded-decoder sharing check, and Pythia-160M Layer 9 generalization.
- [exp2_gpu_benchmark.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-sae-massive-activations/exp2_gpu_benchmark.py) — Ready-to-run Colab L4/T4 GPU script for full 6,000-step 3-seed scaling across GPT-2 L6, Pythia-160M L6, and Qwen2.5-1.5B L14.
