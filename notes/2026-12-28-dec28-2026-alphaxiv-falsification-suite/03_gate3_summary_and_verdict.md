# Gate 3 Summary & Blind Forensic Verdict: `bregman-ema-clustering-boundary` (2026-12-28)

## Blind Forensic Verdict
- **Audited Verdict (Codex, `effort=high`):** **`INSTRUMENT-FAIL (KC-1)`**
- **Reason:** The frozen spec (`02_probe_spec.md` line 10) prohibited numerical tolerance drift past `eps = 1e-6`. Both `v1` and `v2` scripts coded the boundary-batch divergence check at `< 1e-4` instead of `<= 1e-6`, and observed `max_abs_err = 5.817e-5` vs. direct `fp32` (`5.852e-5` vs. direct `fp64`) — **58.17× / 58.52× above `1e-6`** (relative error `~4.5e-6` at `D_KL_max = 13.08`; `256/256` exact argmin agreement).
- **Single Allowed Retry Status:** Spent (`v1` failed Stage 1b competence on coupon-collector seeding; `v2` fixed Stage 1b seeding via shared Bregman k-means++ and 64-bit Windows RSS). Per protocol, no third run is executed silently.

## Hardware & Deviation Audit Trail
- **Hardware substitution (disclosed pre-run):** Spec named Colab L4 CUDA `fp32`. Executed on **Local 20-core CPU (`PyTorch 2.11.0+cpu`, pure IEEE `fp32`, no TF32/fp16/autocast)** at the **exact full spec scale (`N=100,000, d=128, K=64, eps=1e-6`)** — NOT the `N=50k` RX fallback. Peak working set: `805.0 MB` (host RAM RSS, not VRAM).
- **Other spec deviations flagged by Codex:**
  1. Boundary check tolerance `< 1e-4` instead of `<= 1e-6`.
  2. Non-clustering steps (Dirichlet/Gamma sampling, k-means++ probability normalization, reference check, bootstrap) used NumPy/PyTorch `fp64`.
  3. Each EMA epoch processed `98,304` (`24 × 4096`) rows, dropping `1,696` shuffled remainder rows; final reassignment used all `100,000`.
  4. Generalized clamped KL (`-x + c`) used instead of literal `sum x log(x/c)` (equivalent for exact simplex rows, tiny `fp32` rounding residual possible).
  5. Pilot nonfinite count not wired into `pass_instrument`; 30-min cap projected rather than runtime-enforced.
  6. Note: Codex also remarked that the pasted script lacked the `"euc"` branch; verification of `probe_bregman_emeans_v2.py` on disk confirms `"euc"` is present in both `pair_dist_matrix`, `assign_points`, and `eval_full` (minor prompt-read discrepancy in auditor output, does not affect the valid `1e-6` tolerance failure).

## Stage-by-Stage KC Status & Timing (vs. 30-min Budget)

| Stage | Observed | Frozen Gate | Status |
|---|---|---|---|
| **Elapsed time** | `v1`: `11.63s` + `v2`: `27.57s` + audit `100s` (`~2.3 min`) | `≤ 30.0 min` | **GREEN** |
| **Stage 0: Boundary-batch `fp32` check** | `err_fp32 = 5.817e-5`, `err_fp64 = 5.852e-5`, `argmin = 256/256`, `nf = 0` | `≤ 1e-6` (code used `< 1e-4`) | **FAIL (KC-1)** |
| **Stage 0: Pilot (`seed=999`, sparse KL)** | Lloyd `D=0.84534`, EMA(`a=1.0`) `D=0.85308`, `ΔR = +0.00916`, `near_eps = 88.45%` | Timing/sanity | Diagnostic |
| **Stage 1a: Gaussian Pos-Ctrl (5 seeds)** | `mean ΔR = -0.20406` (EMA won `5/5`, range `[-0.22427, -0.14978]`, `nf = 0`) | `mean ΔR ≤ 0.0`, `nf = 0` | **PASS** |
| **Stage 1b: KL Competence (3 seeds, `v1`)** | Lloyd `75.97% / 77.19% / 85.67%`; EMA `100.00% × 3` (`nf = 0`) | `≥ 80%` each arm | **FAIL (v1 KC-1)** |
| **Stage 1b: KL Competence (3 seeds, `v2` k-means++)** | Lloyd `84.07% / 88.65% / 82.62%`; EMA `100.00% × 3` (`nf = 0`) | `≥ 80%` each arm | **PASS** |
| **Stage 2: Un-refitted Sparse KL (`10` seeds, `α₀=1.0`)** | `mean ΔR = -0.007505`, `sd = 0.01157`, `med = -0.00686`, `range = [-0.02194, +0.01812]`, `95% boot CI = [-0.013842, -0.000057]`, `dead = 0` all seeds, `EMA won 8/10`, `nf = 0` | Upper CI `< +0.15` → KC-2 | *(Preliminary KC-2; superseded by KC-1)* |
| **Stage 3: Null Tuning (`α₀ ∈ {0.05, 0.2, 0.5}`)** | **Not executed** (halted on preliminary KC-2) | — | Skipped |

## Strongest Empirical Observation & Harvested Anomaly
- **Empirical direction (unvalidated under strict `1e-6` tolerance):** On 10 paired sparse Dirichlet KL mixtures (`~88.5%` entries floored at `1e-6`, `B=4096`, `α₀=1.0`, 3 epochs vs. 30-iter Lloyd), un-refitted KL e-means had **lower** divergence than Lloyd on `8/10` seeds (`mean ΔR = -0.75%`, worst seed `+1.81%`, vs. hypothesized `+15%` degradation), with `0` dead clusters across all seeds.
- **Harvested Anomaly (logged in `ANOMALIES.md`):** On the 3 labeled well-separated KL competence seeds under shared unsupervised Bregman k-means++ seeding, EMA hit **`100.00%` accuracy on `3/3` seeds (`mean D = 0.2171`, `32.32%` lower than Lloyd)** while Lloyd reached only `84.07% / 88.65% / 82.62%` — despite **`0` dead clusters on seeds 200 and 201**. Next standalone Gate 0 question: isolate App. J.1 Fritzke revival vs. mini-batch stochasticity by toggling revival under identical init and batch order.

## Exact Artifact Links
- [02_probe_spec.md](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/2026-12-28-dec28-2026-alphaxiv-falsification-suite/02_probe_spec.md)
- [02b_gate2_spec_v2_retry.md](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/2026-12-28-dec28-2026-alphaxiv-falsification-suite/02b_gate2_spec_v2_retry.md)
- [probe_bregman_emeans.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/2026-12-28-dec28-2026-alphaxiv-falsification-suite/probe_bregman_emeans.py) / [gate3_v1_stdout.log](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/2026-12-28-dec28-2026-alphaxiv-falsification-suite/gate3_v1_stdout.log) / [gate3_v1_results.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/2026-12-28-dec28-2026-alphaxiv-falsification-suite/gate3_v1_results.json)
- [probe_bregman_emeans_v2.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/2026-12-28-dec28-2026-alphaxiv-falsification-suite/probe_bregman_emeans_v2.py) / [gate3_v2_stdout.log](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/2026-12-28-dec28-2026-alphaxiv-falsification-suite/gate3_v2_stdout.log) / [gate3_v2_results.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/2026-12-28-dec28-2026-alphaxiv-falsification-suite/gate3_v2_results.json)
- [04_gate3_blind_audit.md](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/2026-12-28-dec28-2026-alphaxiv-falsification-suite/04_gate3_blind_audit.md)
