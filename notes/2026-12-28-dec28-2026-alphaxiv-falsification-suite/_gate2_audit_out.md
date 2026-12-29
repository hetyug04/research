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
