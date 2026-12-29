# Gate 2 v2 Surgical Instrument Retry Note: `bregman-ema-clustering-boundary` (2026-12-28)

## v1 Failure Record (Preserved Verbatim)
- **Script:** `probe_bregman_emeans.py`
- **Logs:** `gate3_v1_stdout.log`, `gate3_v1_results.json`
- **Elapsed:** `11.63s` (vs. 30-min budget)
- **Result:** `KC-1 INSTRUMENT-FAIL` on Stage 1b (`kl_competence`).
  - Stage 0 Boundary-batch `fp32` check: **PASS** (`nonfinite=0`, `err_fp32=5.817e-5`, `err_fp64=5.852e-5`, `argmin32=1.0000`, `argmin64=1.0000`).
  - Stage 1a Positive Control (Gaussian, 5 seeds): **PASS** (`mean ΔR = -0.20406 <= 0.0`, `nonfinite=0`).
  - Stage 1b Competence Check (Well-Separated KL, 3 seeds, `>= 80%` Hungarian accuracy for BOTH Lloyd and EMA):
    - `s=200`: Lloyd `75.97%` (`dead=3`, `D=0.4104`) vs. EMA `100.00%` (`dead=0`, `rev=12`, `D=0.2171`)
    - `s=201`: Lloyd `77.19%` (`dead=1`, `D=0.4046`) vs. EMA `100.00%` (`dead=0`, `rev=14`, `D=0.2172`)
    - `s=202`: Lloyd `85.67%` (`dead=2`, `D=0.3254`) vs. EMA `100.00%` (`dead=0`, `rev=8`, `D=0.2171`)
  - Minor diagnostic bug: `peak_rss_mb = -1.0` (missing 64-bit `ctypes` `restype`/`argtypes` on Windows Python 3.13).

**Root Cause:** Under uniform random-vector seeding of `K=64` centroids across `64` balanced well-separated clusters, coupon-collector combinatorics seed only `~40` unique clusters (`64 * (1 - (63/64)^64) ≈ 40.6`). Vanilla batch Lloyd has no dead-cluster revival, so it merges unseeded clusters and hits a ~76%–86% ceiling, whereas e-means's App. J.1 revival recovers all 64 clusters at `100.00%`.

## Frozen v2 Surgical Instrument Fixes (Single Allowed Gate 3 Retry)
1. **Fix 1 — Competence Check Seeding ONLY (`Stage 1b`):** Replace uniform random-point seeding in Stage 1b (`kl_competence`) with label-free unsupervised **Bregman k-means++ seeding** (exact right-sided $D_{\text{KL}}$-proportional sampling on a seeded `8,192`-point subsample, shared identically across both Lloyd and EMA). All other stages (Stage 0 pilot, Stage 1a Gaussian pos-ctrl, Stage 2 un-refitted sparse Dirichlet KL, Stage 3 null tuning & confirmation) retain uniform random-point seeding, identical data generators, identical algorithms, identical seeds, and identical thresholds/kill criteria (`+0.15`, `+0.10`, `0.50`, `<= 0.0`, `>= 80%`).
2. **Fix 2 — 64-bit Windows Peak RSS:** Declare explicit `ctypes` `restype`/`argtypes` for `kernel32.GetCurrentProcess` and `psapi.GetProcessMemoryInfo` so `peak_rss_mb` reports actual peak working set size.

## Hardware & Precision Disclosure (Pre-Run)
- Spec named Colab L4 (24GB CUDA, PyTorch `fp32` only; disable TF32/fp16/autocast).
- Executed on **Local 20-core CPU (`PyTorch 2.11.0+cpu`, pure IEEE `fp32`, no TF32/fp16/autocast)** at the exact full spec scale (`N=100,000, d=128, K=64, eps=1e-6`) — NOT the `N=50k` RX fallback.
