# Gate 0 Triage Card & Gate 1 Literature Sweep: `looped-wsp-tail-instability`

- **Date:** 2026-12-28
- **Mode:** Novelty Mode (`discovery-gate` v2)
- **Origin:** Harvested from `ANOMALIES.md` (`looped-wsp-basin-probe` Anomaly A2: Post-Convergence Fixed-Point Instability `K > R_conv` + `v3` Anomaly 4: Depth-Induced Non-Smoothness + static `maze.npz` structural inspection showing `emb.row/col` puts `r^2+c^2 <= 1,682` exclusively in dims `[1,2,3]` disconnected from `L0.W1/Wv/out.W`, and `48/86` `b1==0` units are 24 scratchpad-clear pairs).

---

## Gate 0: Triage Card

- **Question (one sentence, standard terms):** In `LoopedWSP`'s exact 19,936-parameter normalization-free weight-tied Maze-Hard transformer (`arXiv:2612.41432`), is the `~1.5×10^-5` perturbation cliff and `K=360` BPTT gradient explosion causally driven by post-convergence fixed-point instability across idle tail iterations (`ΔK = K - R_conv` with `ρ(J_fp) > 1`), or is it a dense-perturbation coordinate-channel leakage artifact (`dims [1,2,3]` carrying `O(10^3)` positional norms into structural zero weights)?
- **If positive, it means / who cares:** Separates two fundamentally different failure modes of normalization-free looped algorithmic transformers—(1) *post-convergence dynamical instability* (fixable by halting at `R_conv` or contractive fixed-point damping) vs. (2) *channel-scale/off-support leakage* (fixable by isolating positional coordinate norms from residual state channels)—directly informing looped-transformer training, weight-space compilation, and test-time scaling (`HRM/TRM/FPRM/LoopedWSP`).
- **Instrument + scale where the model is competent at the prerequisite skill:** Exact `LoopedWSP/weights/networks/maze.npz` (`19,936` params, `13,076` active on 30×30 Maze-Hard) in pure `fp64` on local AMD RX 6750 XT (`0 CU`), already verified at `100%` exact-match on `test[0:64]` (`R_conv = 220–254`). Uses 1-step exact `fp64` autograd JVP power iteration for fixed-point Jacobian spectral radius `ρ(J_fp)` (no fragile 360-loop Hessian!), single-pass multi-`ΔK` static `eps_50(ΔK)` curves, and matched-`eps` BPTT gradient norms `‖g(ΔK)‖`.
- **Positive control:** (a) Exact `θ*_β` reproduces `100%` (`>= 95%`) on `test[0:64]` with `R_conv <= 260`; (b) Full-Dense perturbation at `ΔK = 150` (`K ≈ 380–400`) reproduces the `~1.5×10^-5` collapse cliff (`eps_50 <= 3e-5`) and `>= 10^3×` gradient explosion vs `θ*_β` observed in `arXiv:2612.41432` and our prior probe.
- **Infra fit:** **GREEN.** Pure `fp64` on local RX 6750 XT (`0 CU`), zero downloads (`LoopedWSP` + `maze-30x30-hard-1k` already local), `B=16 K=480` fwd-only measured at `6.29 s` (`0.88 GB` VRAM), 1-step JVP `< 0.05 s`.
- **Probe runtime estimate:** **~14.1 min** (hard cap `<= 20 min`).
- **Prior P(signal):** ~50% (both outcomes—genuine post-convergence `ρ(J_fp) > 1` instability OR `Coord-Decoupled` leakage kill—are sharp, publishable mechanistic answers!).

---

## Gate 1: De-Metaphorize & Literature (7 Live Searches)

### 1. Standard Terminology Restatement
- **Object:** Exact weight-tied, normalization-free, ReLU-MLP looped transformer block `h_{t+1} = f_θ(h_t)` (`d=35`, 4 heads, MLP 86) implementing discrete shortest-path wave propagation + backtracking to fixed point `h* = f_{θ*}(h*)` in `R_conv(x)` iterations.
- **Claims tested:** (H1) Perturbed fixed-point linear instability: under small parameter perturbation `θ = θ* + Δθ`, the 1-step state Jacobian `J_fp = ∂f_θ/∂h|_{h*}` acquires spectral radius `ρ(J_fp) > 1`, causing basin collapse radius `eps_50(ΔK)` to decay and BPTT gradient norm `‖g(ΔK)‖` to grow exponentially with idle post-convergence depth `ΔK = K - R_conv`. (Null / H0) Coordinate-channel scale leakage: the `10^-5` cliff and `ΔK` explosion are caused specifically by dense noise coupling `O(1682)` positional-encoding channels (`dims [1,2,3]`) into structural zero entries of `L0.W1, L0.Wv, L0.Wo, L0.W2, out.W`, and disappear once those coordinate-channel cross-weights are masked (`Coord-Decoupled`).

### 2. Closest Verified Papers (7 Live Web Searches)
1. **Elsayed et al. (Dec 2026, `arXiv:2612.41432`) — *Looped Weight-Space Programming* [VERIFIED]:** Introduces Maze-Hard 100% vs 0% GD, `ReLU(z) - ReLU(z-1)` state snapping with claimed `-0.5` / `+1.5` margins, and notes `λ = 1e-4` perturbation collapses accuracy `100% → 0%`. *Does not* separate algorithmic depth `R_conv` from idle post-convergence tail `K - R_conv`, does not compute `ρ(J_fp)`, and does not isolate coordinate-channel (`r^2+c^2 <= 1682`) leakage.
2. **Labovich (Apr 2026, `arXiv:2604.15259`) — *Stability and Generalization in Looped Transformers* [VERIFIED]:** Fixed-point stability framework (`ρ(J) < 1`, local attractivity, recall + outer normalization) for looped transformers. *Does not* analyze normalization-free weight-space-programmed algorithmic solutions or `K - R_conv` vs off-support channel leakage.
3. **Xiao & Li (Dec 2026, `arXiv:2612.33405`) — *When Looping Breaks Benign Overfitting* [VERIFIED]:** Separates dynamical instability (`ρ(J) >= 1`) from statistical "spectral sharpening" overthinking in trained looped models.
4. **Movahedi et al. (Jun 2026, `arXiv:2606.18206`) — *Fixed-Point Reasoners (FPRM)* & *SFPRM* (2026) [VERIFIED]:** Uses fixed-point convergence as adaptive halting + pre-norm/hypersphere damping to prevent extra-loop accuracy collapse ("InfiLoop" / latent overthinking).
5. **Fu et al. (May 2026, `arXiv:2605.18797`) — *Simply Stabilizing the Loop via Fully Looped Transformer (FLT)* [VERIFIED]:** Diagnoses gradient oscillation and residual explosion in trained looped transformers up to 12+ loops.
6. **Bai et al. (DEQ / Jacobian regularization / *STARS* 2026) [VERIFIED]:** Implicit differentiation `(I - J)^-1` explosion as `ρ(J) → 1` in weight-tied fixed-point layers.

### 3. Closest Paper Effect Size & Setup (Positive Control Anchor)
- **Parent baseline (`arXiv:2612.41432`):** Maze-Hard (`30×30`, shortest path `> 110`), exact `19,936`-param `maze.npz` achieves `100%` exact-match (`R_conv = 220–254`), collapsing `100% → 0%` at `10^-4` perturbation (our v2/v3 probes pinned exact `eps_50 ≈ 1.5×10^-5` at `K=360` with `10^5–10^6×` gradient surge).

### 4. Gate 1 Verdict: **`PROCEED`**
- **Open sub-question:** Prior 2026 fixed-point papers establish general `ρ(J) < 1` theory for *trained* looped transformers, while `LoopedWSP` qualitatively notes `10^-4` fragility. Neither decomposes `LoopedWSP`'s `1.5×10^-5` cliff and `K=360` BPTT explosion into (a) **post-convergence fixed-point tail growth (`ΔK = K - R_conv`, `ρ(J_fp) > 1`)** vs. (b) **coordinate-channel scale leakage (`dims [1,2,3]` carrying `r^2+c^2 <= 1682` into zero weights)**. A 14-minute pure-`fp64` probe on local RX 6750 XT cleanly settles both.
