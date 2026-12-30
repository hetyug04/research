## Card 1: Subspace-Degree Whitening (Adaptive Arrays)

1. **Problem:** `FD-SON (r=32)` fixes GDN's correlated-key collapse (`eff_rank~5`) but runs `3.3×` slower (`382.5s` vs `115.3s`) from chunked SVD/Woodbury syncs.
2. **Core Identity:**
$$(\lambda I_d + C_t)^{-1} k = \sum_{j=0}^{m} \alpha_j(k) C_t^j k \in \mathcal{K}_{m+1}(C_t, k)$$
Whitening $C_t=\gamma C_{t-1}+k_t k_t^\top$ is exact in $m=\operatorname{rank}(C_t)$ steps (Multistage Wiener Filter).
3. **Nearest Textbook Move & Delta:** `Block-SMI` inverts $d{\times}d$; `FD-SON` runs chunked SVD. **Delta:** $m=7$ pure-GEMM CG/MSWF steps per chunk—zero SVD/`solve`.
4. **30s Executable Kill Test:** PyTorch (`d=256, M=256, T=1284`, cone $\sigma_i^2{\propto}i^{-2.5}{+}10^{-3}$, unit values, chunk `B=32`) vs `FD-SON` and `GDN` (<5s). **Pass:** recall within `0.02` of `FD-SON`, wall-time `<=1.35×` `GDN`.

## Card 2: Centered Polynomial Expansion (Randomized Linear Algebra)

1. **Problem:** `GDN`/`FD-SON` hit a rank-$d$ wall past $M=d$ (`0.221`/`0.513` recall at $M=384, d=256$); `FD-SON` also runs `3.3×` slower.
2. **Core Identity:**
$$\mathbb{E}\langle \bigstar_{j=1}^3 \mathcal{S}_j \tilde{k}_a,\; \bigstar_{j=1}^3 \mathcal{S}_j \tilde{k}_b \rangle = \langle \tilde{k}_a, \tilde{k}_b \rangle^3, \quad x \star y := \mathcal{F}^{-1}(\mathcal{F}x \odot \mathcal{F}y)$$
EMA-centering $\tilde{k}_t{=}\operatorname{norm}(k_t{-}\bar{k}_t)$ plus degree-3 CountSketch convolution (TensorSketch) shrinks cone correlation $\rho{\to}\rho^3$ and lifts rank to $D{>}d$.
3. **Nearest Textbook Move & Delta:** `FWHT-PQ-u8` uses discrete codebooks; `GDN` uses linear keys. **Delta:** differentiable $D{=}4d$ `fp8` (`1.0d²` bytes) delta state on TensorSketch keys—zero SVD/codebooks.
4. **30s Executable Kill Test:** PyTorch (`d=256, M=384, T=1924`, cone $\sigma_i^2{\propto}i^{-2.5}{+}10^{-3}$, unit values; `D=1024 fp8`) vs `FD-SON` and `GDN` (<10s). **Pass:** recall `>=0.80`, wall-time `<=1.4×` `GDN`.
