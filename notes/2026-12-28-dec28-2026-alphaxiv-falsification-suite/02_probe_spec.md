# Gate 2 Bounded Probe Spec: `dec28-2026-alphaxiv-falsification-suite` (2026-12-28)

- **Overall Gate 1 Verdict:** `READY_FOR_AUDIT`
- **Winner Axis:** `bregman-ema-clustering-boundary`
- **Target Hardware:** Colab L4 (24GB, PyTorch fp32, <2GB VRAM; optional local RX 6750 XT fallback at N=50k)
- **Estimated Probe Time:** 25 min
- **Cross-Family Audit Status:** `REVISED_AFTER_BLOCK`

## Final Probe Spec (<=15 Lines)
```text
1. Axis: bregman-ema-clustering-boundary (KL-only) | Hardware: Colab L4 (24GB CUDA, PyTorch fp32 only; disable TF32, fp16 & autocast; <2GB VRAM, 0 downloads/material I/O); RX 6750 XT fallback needs separate timing & N=50k schedule (never shrink N mid-run or pool results).
2. Hypothesis: Un-refitted Euclidean-scaled KL e-means (arXiv:2611.09501 Table 2, Eqs. 6-7: B=4096, alpha_0=1) degrades vs batch Bregman Lloyd's on this sparse Dirichlet KL mixture (min effect: mean ΔR >= +0.15; establishes failure on this mixture, not boundary causality).
3. Geometries & Data: Synthetic N=100k, d=128, K=64 (frozen eps=1e-6; floor then renormalize simplex rows), generated locally & streamed one seed at a time: (a) Euclidean Gaussian (pos-ctrl); (b) sparse Dirichlet KL mixture with 64 frozen distinct component means, weights & conditional concentrations.
4. Implementation & Memory: Use matrix scores (no N×K×d broadcast) & measure peak VRAM. Use parent sum/count EMA, explicitly retaining the previous centroid on zero count (no floored-count division); freeze init, revival & finalization across EMA arms (label schedule-only if omitted).
5. Exact Metric: Reassign the full dataset at EMA epoch 3 and after Lloyd's 30th update; ΔR = (D_emeans(3 ep) - D_lloyd(30 ep)) / D_lloyd(30 ep), D_KL = sum x_i log(x_i/c_i). Log dead-cluster counts (both methods) & late-epoch drift ||c_t - c_{t-1}||/||c_{t-1}|| as diagnostic only.
6. Positive Control: Euclidean e-means (arXiv:2611.09501 scaling law) vs Lloyd's k-means on N=100k Gaussian (5 seeds) must reach 5-seed mean ΔR <= 0.0 at epoch 3.
7. Competence & Sanity Check: 3 labeled, well-separated N=100k, d=128, K=64 KL runs (3 seeds) through BOTH Lloyd's and EMA must each achieve >=80% Hungarian-matched accuracy and 0% NaN/inf; verify a small boundary batch against direct fp32 divergence calculations.
8. Single Strongest Null: Keep B=4096 and tune only peak step alpha_0 in {0.05, 0.2, 0.5} on separate tuning data (3 runs total), then evaluate the single winning setting (not a scaling law) on the 10 paired confirmation seeds at matched 3-epoch budget.
9. Deferred to Gate 4: IS, Pareto vs log-normal, dual natural-parameter EMA, Bregman k-means++ seeding, real spectral/TF-IDF datasets, variance-reduced proximal methods, collapse as an independent endpoint, cross-run cluster matching, scaling-law estimation & boundary-causality attribution.
10. Unit & n: Resampling unit = independent mixture+init seed (S=10 paired seeds; paired bootstrap 95% CI on mean ΔR, 10k resamples; split-half Pearson gates dropped). Frozen precision: fp32 only (no tolerance drift past eps=1e-6).
11. Frozen Gate: PASS-INSTRUMENT iff Gaussian 5-seed mean ΔR <= 0.0 at epoch 3 AND competence >=80% for both Lloyd's and EMA (3 seeds) AND boundary-batch fp32 check passes AND NaN/inf = 0%.
12. KC-1 (INSTRUMENT-FAIL): Any pos-ctrl, competence, fp32 batch-check, or NaN/inf gate fails -> halt immediately; hypothesis untested.
13. KC-2 (KILL — transfers) & KC-3 (KILL — rescue): Un-refitted mean ΔR upper 95% CI < +0.15 -> STOP (transfers). Un-refitted mean ΔR lower 95% CI >= +0.15 AND refitted winner mean ΔR upper 95% CI < +0.10 AND R_expl = (ΔR_unrefit - ΔR_refit)/max(ΔR_unrefit, 1e-6) >= 0.50 -> STOP; record winning setting.
14. SIGNAL & INCONCLUSIVE: Divergence ΔR is the sole trigger. SIGNAL iff un-refitted mean ΔR lower 95% CI >= +0.15 AND refitted winner mean ΔR lower 95% CI >= +0.10 -> advance to Gate 4. Otherwise -> report INCONCLUSIVE.
15. Runtime (est. 18 min <= 30 min HARD STOP; 37.5m ceiling deleted): Setup/data/synchronized pilot (incl. revival, scoring, VRAM & fp32 check) 2m | Pos-ctrl 3m | Competence (Lloyd+EMA, 3 seeds) 2m | Un-refitted KL (10 seeds) 4m | Null tuning (3 runs) + winner (10 seeds) 6m | Bootstrap CI/log 1m (unverified until pilot).
```

## Cross-Family Adversarial Audit Raw Report
<!-- auditor: codex (effort=high) -->

## BLOCK-PROBE

1. **The EMA implementation can manufacture collapse.** This is the **single most likely false positive**. At \(N=100{,}000,\ K=64,\ T=3\), the [parent’s Table 2 and Eqs. 6–7](https://arxiv.org/pdf/2611.09501#page=6) give \(B=4096,\ \alpha_0=1\). On the first update, any empty cluster loses both its accumulated sum and count. Dividing by a floored count can silently produce a bogus centroid. Your grid never exceeds 0.2, so it also misses the parent’s operating point.

   **Fix:** Use the parent’s sum/count EMA, explicitly retain the previous centroid on zero count, and freeze initialization, revival and finalization across EMA arms. If you omit the parent’s revival or finalization, call this a **schedule-only** test. Cheapest null: keep \(B=4096\), try peak steps \(\{0.05,0.2,0.5\}\) on separate tuning data, then evaluate one winner on the paired seeds. **Cost:** 3 tuning runs per geometry instead of 90, plus 10 confirmation runs. A winner is a setting, not a scaling law.

2. **Competence at scale is unproven.** The positive control exists, but the [parent’s results](https://arxiv.org/abs/2611.09501) don’t guarantee a win on your Gaussian generator. The competence check tests Lloyd only. If \(n=50\) means points, it cannot exercise 64 occupied clusters. Neither boundary mixture specifies how the components differ.

   **Fix:** Start with KL only. Freeze 64 distinct component means, weights and conditional concentrations; floor then renormalize simplex rows. Replace the 50 toy problems with three labeled, well-separated \(N=100k,d=128,K=64\) runs through **both** Lloyd and EMA. Require ≥80% matched accuracy for each and no nonfinite values. Check a small boundary batch against direct fp32 divergence calculations. Freeze the Euclidean gate as the five-seed mean at epoch 3. **Cost:** about 1–2 minutes in place of the existing competence slot.

3. **Reliability and SIGNAL don’t establish a reproducible failure.** Independent mixture draws share no seed-level effect to correlate; cluster IDs are exchangeable. Worse, a noisy refit that merely fails to demonstrate rescue counts as SIGNAL. A dead-cluster positive doesn’t even require Lloyd to have fewer dead clusters.

   **Fix:** Drop both Pearson gates. Reassign the full dataset at epoch 3 and after Lloyd’s 30th update. Bootstrap the ten paired seed records. For the cheapest probe, make divergence the sole trigger: require lower 95% bounds on mean \(\Delta R\) of **≥0.15 unrefitted and ≥0.10 refitted**. Otherwise apply the transfer/rescue rules or report **inconclusive**. Log dead counts for both methods, diagnostic only. **Cost:** under a minute; no split-half retraining.

## DEFER — Gate 4

- IS, Pareto versus log-normal, dual EMA, alternative seeding and real datasets.
- Collapse as an independent endpoint, cluster matching across runs and estimating a scaling law.
- Attributing failure specifically to boundary proximity. The narrowed probe establishes failure **on this mixture**, not that the boundary caused it.

## Runtime verdict

**Plausible on L4; the 25-minute estimate is unverified.** The original full-size grid alone takes about 46,000 minibatch updates. Nine minutes allows roughly 12 ms/update before validation. Time a synchronized pilot including revival and scoring. The [L4’s 30.3 TFLOPS fp32 and 300 GB/s bandwidth](https://www.nvidia.com/en-us/data-center/l4/) are peak figures, not a PyTorch timing prediction. FP64 throughput is irrelevant here; disable TF32 and autocast.

One fp32 dataset is 51.2 MB and an \(N\times K\) score matrix is 25.6 MB. An \(N\times K\times d\) broadcast is **3.28 GB** and breaks the cap. Use matrix scores, stream one seed at a time, and measure peak VRAM. Generate locally; no material disk I/O, downloads or autoregressive generation. The RX fallback needs its own timing and \(N=50k\) schedule.

Keep the **30-minute hard stop**; delete 37.5 minutes. Cut IS and repeated grid tuning first. Don’t shrink \(N\) mid-run or pool fallback results.

VERDICT: BLOCK

