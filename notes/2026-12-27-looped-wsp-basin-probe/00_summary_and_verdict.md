# Arc Report: `looped-wsp-basin-probe` (`axis-1-looped-opt-barrier`)

- **Date:** 2026-12-27
- **Paper:** *Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning* (Elsayed et al., `arXiv:2612.41432`)
- **Mode:** Novelty Mode (`discovery-gate` v2)
- **Hardware:** Local AMD Radeon RX 6750 XT (12 GB VRAM, ROCm PyTorch `fp32`, 0 CU)
- **Elapsed Probe Runtime:** **16.41 min** (strictly within the 20 min cap; dry-run 80s + calibration 37s)
- **Blind Gate 3 Forensic Verdict (Claude Opus 5.5, medium effort):** **`INSTRUMENT-FAIL`**

---

## 1. Summary of Frozen Gates vs. Observed Results

| Check / Gate | Frozen Spec (`gate2_spec_v2.md`) | Observed | Status |
|---|---|---|---|
| PC(a) `A_maze(theta*)` (`test[0:64]`, `fp32`, `K=360`) | `>= 0.95`, 0 NaN | `1.0000`, `L=0.8627`, 0 NaN | **PASS** |
| PC(a) `A_maze(theta*_beta)` (`out.W *= 15`) | `>= 0.95`, `L < 1e-3`, 0 NaN | `1.0000`, `L=1.191e-6`, 0 NaN | **PASS** |
| `fp32` vs `fp64` max logit diff (`n=16`) | `< 1e-2`, 100% argmax match | `0.000e+00`, 100% match (`64/64` converged, `R_conv` 220–254) | **PASS** |
| `K=25` HVP precision gate (`eps=2e-5`) | `ag32 vs ag64 < 1e-2`, `fd32 vs fd64 < 1e-2` | `3.123e-6`, `3.295e-5` (`fd64 vs ag64` kink = `0.206`) | **PASS** |
| PC(b) Random-init AdamW (`15` steps, `K=360`) | `0%` `A_maze` | `0%` vacuously — **forward NaN at `t=0`** (`nan=144000`, `d_rel` static) | **DEGENERATE** |
| Split-half reliability (`test[0:32]` vs `[32:64]`) | `|A_h1 - A_h2| <= 0.10` | `0.0000` | **PASS** |
| Seed-agreement reliability (`|Delta A_s0 - Delta A_s1|`) | `<= 0.10` | **`0.4688`** (`s0: 0.438->0.094`, `s1: 0.812->0.000`) | **FAIL (KC 9)** |
| `K=360` Lanczos `lambda_max` & curvature-safe SGD | Finite converged `lambda_max` -> `lr_sgd = 1/lambda_max` | Unconverged (`ritz_res = 1.00 / 3.76 / overflow`), `lr_sgd_global = 6.16e-16` (no-op: `Delta d_rel ~ 3e-26`) | **DEGENERATE** |
| Small-LR AdamW stability floor (`eps=0`) | Sweep below stability radius | `lr=1e-6` still `> 400x` above Adam stability threshold (`~2.4e-9` even at `K=25` `lam ~ 1e5`) | **UNDERSWEPT** |

---

## 2. Key Empirical Observations (Raw Data)

1. **Razor-Thin Static Basin Cliff (`static_scan.csv`):**
   - `rel` (active per-tensor RMS-matched): `100%` through `1e-5` (all 3 seeds) → `75.0%` (`[0.438, 0.812, 1.0]`) at `1.5e-5` → `40.6%` (`[0.031, 0.188, 1.0]`) at `2e-5` → `4.2%` at `3e-5` → `0%` at `>= 1e-4` (loss jumps from `1.19e-6` to `35–80` at `1e-4`, `1,578–4,128` at `3e-4`).
   - `iso`: `100%` at `1e-6` → `91.7%` at `3e-6` → `0%` at `>= 1e-5`.
2. **Directed Ejection Below Random-Noise Radius (`gd_trajectories.csv`):**
   - From exact `theta*_beta` (`L=1.19e-6`, `WD=0`), `AdamW lr=1e-6` drops `A_maze` from `100% -> 12.5%` in 5 steps (`d_rel = 5.13e-6`) and `0%` in 10 steps (`d_rel = 1.04e-5`), whereas random static perturbations at `d_rel = 1.0e-5` keep `100%` on all 3 seeds.
   - However, blind audit showed Adam's sign-step norm `lr * sqrt(13076) ~ 1.14e-4` still exceeds Adam's quadratic stability bound `2||g||_1 / (lambda * n) ~ 2.4e-9`, so this cannot yet separate genuine basin non-attractability from Adam's zero-gradient step-size floor.
   - Meanwhile, at `eps* = 1.5e-5` (seed 0), `SGD lr = 1.60e-12` actually *improved* `A_maze` (`0.438 -> 0.562`) and decreased CE by `28%` (`9.10e-3 -> 6.57e-3`) while moving `d_rel` by only `2e-9`.
3. **Post-Convergence Divergence (`depth_sweep.csv` — Anomaly A2):**
   - Up to `K = 220` (`R_conv = 220–254`), `theta*_beta` and `eps*` (both seeds) are nearly indistinguishable (`A = 0.50` vs `0.50`; `||g|| = 109.1` vs `109.6 / 109.0`).
   - Between `K = 220` and `K = 360` (idle loops *after* convergence), `||g||` at `theta*_beta` drops to `0.0136`, while at `eps*` it explodes to `1.26e5` (seed 0) and `2.18e4` (seed 1) — a `300x–1,100x` jump in `||g|| / L`, concentrated in `L0.attn` and `L0.mlp`.
4. **Exact-Zero ReLU Boundary (`depth_sweep.csv` — Anomaly A3):**
   - `f_dead` at `K=5` is `0.9982` at `theta*` and `theta*_beta`, dropping instantaneously to `0.722 / 0.751` at `eps_rel = 1.5e-5` (`~55%` of ReLU units sit at exact `0.0`).

---

## 3. Three Lessons Learned

1. **Never derive a null's SGD learning rate from an unvalidated Lanczos estimate:** Using `1 / lambda_max` when `ritz_res >= 1.0` silently turned the SGD null into a `6e-16` no-op. Always sweep an explicit log-grid of LRs alongside curvature estimates, and gate Lanczos convergence (`ritz_res < 0.05`) using exact autograd HVPs.
2. **Calculate Adam's stability floor `2||g||_1 / (lambda * n)` before freezing the LR sweep:** At a calibrated minimum (`L ~ 1e-6`), Adam's normalized sign-step norm is `lr * sqrt(d)` independent of `||g||`; `lr = 1e-6` is still orders of magnitude too large when `lambda >= 1e5`.
3. **In normalization-free looped networks, standard `1/sqrt(fan_in)` random init overflows forward `fp32` at `K=360`:** Any random-init control or LMC endpoint must use a depth-scaled initialization (e.g., residual branch scaling `1/sqrt(K)` or `1/K`) so `t=0` has finite logits and non-degenerate gradients.

---

## 4. Harvested Anomalies & Cheapest Next Step

Logged 4 standalone anomalies in `ANOMALIES.md`:
- **A2 (Highest Leverage):** Post-Convergence Fixed-Point Instability (`K > R_conv` divergence) — test directly as a new Gate 0 question: *Does linear stability / basin radius collapse exponentially with idle tail length `K - R_conv`?*
- **A1:** Directed ejection below random-noise cliff (anisotropy ratio along `sign(g)` / top eigvec vs random).
- **A3:** `~55%` exact-zero ReLU pre-activations (test `b1 -= delta` safety margin).
- **A4:** ULP-scale `fp32` sensitivity at `eps*` (test `fp64` GD at `lr in [1e-14, 1e-8]`).

If retrying this exact arc once (v3 spec, ~15 min): use autograd HVP power iteration (`ritz_res < 0.05`), explicit LR sweeps (`SGD 1e-14..1e-8`, `AdamW 1e-9..1e-7`), `fp64` at `eps*`, `>= 6` seeds with per-seed matched `A_0` (or recovery-fraction agreement), depth-scaled finite random init, and directional (`sign(g)`, top-eigvec) matched-radius static nulls.
