<!-- auditor: codex (effort=high) -->

**Verdict: INSTRUMENT-FAIL (KC-1).** The boundary check exceeded the frozen `1e-6` tolerance in both runs. The code accepted errors below `1e-4` instead. That invalidates the instrument pass, so the sparse-mixture hypothesis remains untested under the frozen rules.

### Instrument audit

I checked the [saved v2 script](C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/2026-12-28-dec28-2026-alphaxiv-falsification-suite/probe_bregman_emeans_v2.py:599), both runs’ logs and JSON records, and the [frozen spec](C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/2026-12-28-dec28-2026-alphaxiv-falsification-suite/02_probe_spec.md:20). I recomputed the seed-level effects and bootstrap interval from the recorded divergences.

| Check | Observed | Frozen requirement | Finding |
|---|---:|---:|---|
| Gaussian positive control, both runs | Mean ΔR **−0.204061**; EMA won 5/5 | ≤ 0 | Reproduced on the same seeds |
| v1 competence, Lloyd | 75.967%, 77.186%, 85.675% | ≥ 80% each | Failed 2/3 |
| v2 competence, Lloyd | 84.072%, 88.653%, 82.620% | ≥ 80% each | Passed 3/3 |
| EMA competence, both runs | 100% on every seed | ≥ 80% each | Passed |
| Max absolute error vs. direct fp32 | **5.8174133 × 10⁻⁵** | **1 × 10⁻⁶** | **58.17× over** |
| Max absolute error vs. direct fp64 | **5.8517551 × 10⁻⁵** | 1 × 10⁻⁶ for comparison | 58.52× over |
| Boundary nearest-centroid agreement | 256/256 against both references | Diagnostic | Exact agreement |
| NaN/Inf | Zero in monitored values | Zero | None recorded |
| Metric reliability ≥ 0.7 | Not measured | Pearson gates explicitly dropped | **Not established** |

The simplex floor was correctly set to `1e-6`. The separate instruction forbidding numerical tolerance drift past `1e-6` was not honored. Both v1 and v2 used `1e-4`; this was not a change introduced by the retry. Perfect assignment agreement does not establish divergence accuracy or metric reliability.

### Effect and strongest null

The ten paired sparse-KL records give mean **ΔR = −0.007505** (−0.7505%), with a reproduced 10,000-resample 95% bootstrap interval of **[−0.013842, −0.000057]**. EMA had lower divergence on 8/10 seeds. Even the largest observed degradation was **+1.812%**, versus the hypothesized **+15% mean**.

Those records point against the proposed degradation, but KC-1 takes precedence. The strongest null—tuning only the peak step over `{0.05, 0.2, 0.5}`—**never ran**. Both Stage 3 arrays are empty. There is no winning setting, refitted effect, or explained fraction to compare.

### Deviations and audit limits

- **Stopping rules:** The boundary check used the wrong threshold. The runner also executes the pilot before acting on that check, waits until after competence to enforce the positive control, and records pilot nonfinites without including them in the instrument gate. The 30-minute limit was projected, not enforced; actual v2 runtime was 27.57 seconds.
- **Hardware and precision:** Both runs used a disclosed full-scale CPU rather than either specified GPU. Peak working set was 805 MiB in v2, not a VRAM measurement. Clustering tensors and scoring used fp32, but sampling, competence-seeding probabilities, reference calculations, and bootstrap statistics used fp64. The pipeline was not fp32-only.
- **Training and scoring:** Each EMA epoch discarded 1,696 shuffled rows, processing 98,304 rather than 100,000. Final scoring did reassign all 100,000. The evaluator used clamped generalized KL with `−x+c`, rather than the literal frozen expression. The extra terms cancel for exactly normalized rows, not necessarily in fp32. Drift was recorded for EMA before revival/finalization, not for Lloyd.
- **Retry and provenance:** The saved v1→v2 diff supports the authorized competence-only seeding and RSS fixes. Confirmation retained uniform initialization, so the competence pass does **not** validate that initialization on the labeled task. The pasted script cannot produce the supplied Gaussian logs as written: it calls `"euc"` but checks for `"euc"` **only in the saved version**; the pasted version checks for `"euc"`’s alternative, `"euc"` being absent from its distance branches. The actual saved code uses `"euc"` consistently. The pasted and saved versions also differ in boundary sample size, seeds, and JSON field names. No raw boundary matrices were saved, so I could verify the recorded maxima but not locate the worst individual pair.

**Cheapest valid retest:** Keep the full-scale CPU setup and first run only the 256×64 boundary check. Compare direct fp32 KL with a matrix implementation that accumulates feature blocks in fp32 to reduce summation error. Require maximum absolute error ≤ `1e-6` before running anything else. The single authorized retry is spent; a new probe must freeze the corrected implementation and execution hardware before confirmation. No larger model or dataset is indicated.

### Anomaly harvest — NEW question for `ANOMALIES.md`

**Why does EMA recover every labeled component while Lloyd still misses labels after shared KL k-means++ initialization?** The gap survived the alternative-seeding control on all three seeds. On seeds 200 and 201, Lloyd had **zero dead clusters** yet reached only 84.072% and 88.653% accuracy. That rules out final empty clusters as the sole explanation. A new experiment could isolate revival by toggling it under identical initialization and batch order. The three seeds are not six independent observations.

**Strongest positive observation:** EMA achieved **100% matched accuracy on all three labeled seeds under both initializations**. With the improved initialization, its mean divergence was still **32.32% lower** than Lloyd’s. That is a control result, not evidence for sparse-KL degradation.

I left [ANOMALIES.md](C:/Users/Het/.gemini/antigravity/scratch/research-vault/ANOMALIES.md) unchanged as requested for a read-only audit.
