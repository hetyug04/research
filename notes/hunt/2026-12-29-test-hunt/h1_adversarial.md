# Hunt H1-4: Adversarial / DP Cards

## Card 1: Min-Max Bandwidth-8 Batch Selection

**Problem:** Greedy `L=64` unmasking clusters `|i-j|<=8` flips on moderate-confidence tokens or wastes high-margin pairs via hard spacing.

**Core Identity:**
$$V(i,b,M)=\min_{x\in\{0,1\}}\Bigl[x\Bigl(\ell_i+\sum_{d=1}^{8}M_d\,w_{i,i-d}\Bigr)+V(i+1,b-x,\text{shift}(M,x))\Bigr]$$
where $w_{ij}=\frac{c_{ij}}{m_i}+\frac{c_{ji}}{m_j}$ bounds worst-case `|i-j|<=8` coupling over mask `M\in\{0,1\}^8`, solved via exact `O(Lk 2^8)` bitmask DP.

**Nearest Textbook Move & Delta:** Bounded-treewidth DP solves unweighted independent sets (`w=\infty`). Delta: `dobrushin_ratio_dist`-calibrated adversarial coupling (`0.7949` vs `0.5342` `inv_min_dist` AUROC in `probe_signals.json`) at fixed `b=k`.

**30s Executable Kill Test:** On 1,000 `L=64` blocks (`97/825` flips, `|i-j|<=8` coupling), compare exact DP vs margin-ordered soft spacing and Fast-dLLM factor rule at matched `k\in\{4,8,16\}`. Pass: `>=15%` fewer flips at matched margin in `<5s`.

## Card 2: Optimal-Stopping NFE Reservation Game

**Problem:** Fixed batching and Fast-dLLM's static `factor` ignore that anchor commits reduce neighbor coupling next step, over-committing moderate-confidence tokens early.

**Core Identity:**
$$V_t(m,D)=\min\Bigl\{C_{\text{flip}}\,p_{\text{flip}}(m,D),\;\lambda+\mathbb{E}\bigl[V_{t+1}(m',D')\mid m,D\bigr]\Bigr\}$$
where NFE shadow price $\lambda$ enforces horizon $T$, inducing a dynamic reservation threshold $m^*(D,t)$ via backward optimal-stopping DP.

**Nearest Textbook Move & Delta:** Pandora's Box stopping assumes independent options (`D=0`). Delta: `dobrushin_ratio_dist` (`0.7572` mod-AUROC) and `delta_H` (`0.6455`) transitions in `probe_signals.json`, replacing Fast-dLLM's static factor.

**30s Executable Kill Test:** Fit $p_{\text{flip}}(m,D)$ on `probe_signals.json` (`97/825` flips); dual-match NFE $T\in\{8,16\}$ (matched batch `L/T`) against margin-ordered soft spacing and Fast-dLLM factor rule. Pass: `>=20%` fewer flips at matched NFE in `<5s`.
