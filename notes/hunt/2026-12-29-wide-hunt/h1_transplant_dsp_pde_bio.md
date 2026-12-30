# Wide-Hunt H1 Draw #3 — `Transplant`

## Card 1 — Helmholtz PDE × Scattering Cayley Transform
- **Problem:** Solve 2D variable-coefficient Helmholtz $(H_0+V)u=f$ with high-contrast passive media ($\operatorname{Im}V\ge 0$) where iterative solvers stall.
- **Core Identity:** For any $\varepsilon>0$, with $A_\pm=H_0\pm i\varepsilon$, $B_\pm=V\pm i\varepsilon$: $A_+B_+-A_-B_-=2i\varepsilon(H_0+V)$. Setting $p=B_+u$ yields $(I-S_0R_V)p=2i\varepsilon A_+^{-1}f$, where $S_0=A_-A_+^{-1}$ is unitary ($\|S_0\|_2=1$) and $|R_V|=|B_-/B_+|\le 1$ unconditionally.
- **Nearest Textbook Move & Delta:** Shifted-Laplacian omits right $B_+^{-1}$; Convergent Born Series (CBS) requires $\varepsilon\ge\max|V|$. Delta: unconstrained $\varepsilon>0$ keeps eigenvalues inside $|z-1|\le 1$ at equal FFT cost.
- **30s Executable Kill Test:** $128\times128$ FD Helmholtz on $[0,1]^2$ ($k_0=20$, 12 inclusions $n\in[1,4]+0.05i$, sponge). Oracle: sparse LU (`spsolve`). Baselines: BiCGSTAB+Jacobi, tuned shifted-Laplacian GMRES(30), CBS. Pass: Cayley GMRES(30) $\ge 1.5\times$ faster than best baseline at relres $\le 10^{-8}$.

## Card 2 — Click Restoration × Coding-Theory Syndrome Lift
- **Problem:** Recover $K$ unknown clicks in an $N$-sample oversampled bandlimited signal $y=x+e$ ($R\ge2K$ stopband DFT bins).
- **Core Identity:** Stopband bins are exact syndromes $S_r=\text{DFT}(y)[k_0+r]=\sum_j e_j\alpha_j^r$ ($\alpha_j=\omega_N^{-\ell_j}$). Hankel matrix $H_{p,q}=S_{p+q}$ defines locator $\Lambda(z)=\prod(1-\alpha_jz)$ with roots at $\omega_N^{\ell_j}$; Forney's formula recovers $e_j$ directly.
- **Nearest Textbook Move & Delta:** Wolf/Marshall DFT codes use $O(KN)$ Chien search and unpivoted Berlekamp–Massey. Delta: one padded FFT evaluates $\Lambda$ on all roots; regularized Hankel solve handles $-80\text{ dB}$ leakage.
- **30s Executable Kill Test:** $N=4096$ harmonic chirp ($B=1024$), $K=16$ clicks (noiseless, $-80\text{ dB}$). Oracle: clean $x$. Baselines: FFT-OMP, L1-ADMM, MAD-median. Pass: err $\le10^{-8}$ or $\ge20\text{ dB}$ gain, $\ge3\times$ faster than OMP/ADMM.

## Card 3 — 3D Winding Number × Covering Group $\widetilde{U(1)}$
- **Problem:** Compute exact generalized winding number $w(p)=\frac{1}{4\pi}\sum_t\Omega_t(p)$ against large 3D triangle meshes where per-triangle `atan2` dominates.
- **Core Identity:** Per triangle, $z_t=D_t+iN_t$ (Van Oosterom–Strackee) satisfies $\arg z_t=\Omega_t/2\in(-\pi,\pi)$. Lift to monoid $(\mathbb{C}^\times/\mathbb{R}_{>0})\times\mathbb{Z}$: update $P\leftarrow Pz_t$ (rescaling every 16 triangles) and count branch wraps via `pos(z)=(z.im>0)||(z.im==0&&z.re<0)`: $k\mathrel{+}=(\text{pos}(P_{\text{old}})\land\text{pos}(z)\land\neg\text{pos}(P))-(\neg\text{pos}(P_{\text{old}})\land\neg\text{pos}(z)\land\text{pos}(P))$. Associative, SIMD-safe; $w=k+\arg(P)/(2\pi)$.
- **Nearest Textbook Move & Delta:** Jacobson (2013) calls `atan2` per triangle; Barill (2018) approximates far-field only. Delta: exact zero-`atan2` inner loop for open/closed meshes.
- **30s Executable Kill Test:** Bumpy torus-knot mesh ($T=131\text{k}$, closed+open), $Q=512$ queries, i7-12700K AVX2. Oracle: double `std::atan2` (`|Δw|≤1e-11`). Baselines: `-O3 -march=native` shared-norm `std::atan2` and AVX2 minimax-`atan2`. Pass: $\ge 1.8\times$ speedup over fastest baseline.
