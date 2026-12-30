# Executive summary

**VERDICT: `REAL_BUT_NARROW`**

The acceleration is real. The advertised formal exactness guarantee is false. The v3 scoreboard-split protocol substantially improved baseline fairness, but it did not eliminate numerical bugs, comparator defects, or reporting errors.

I audited the source, saved JSONs, binary weights and hidden states, including the Step-4b follow-up. I independently recomputed **all 97,239,040 real logits in FP64**, reproduced the principal survivor counts and certificate margins, and constructed numerical counterexamples using the actual saved Qwen weights. This was a read-only audit; GPU timings were audited from the supplied artifacts, not independently remeasured.

**Five decisive findings:**

1. **The 3.264× B=1 speedup survives scrutiny.** The FP16 baseline achieves 96.84% of theoretical GDDR6 bandwidth. There is no credible evidence of a threefold baseline handicap.
2. **The implementation is not formally exact.** I constructed an FP16 input using your actual Qwen weights for which the Q4 top-1 implementation selects the wrong token because its anchor and rescore kernels use different floating-point reduction trees. Separate counterexamples invalidate universal FP64 top-10 and top-40 equivalence.
3. **The fixed-M control is defective.** Its timed GPU implementation discards candidates before global selection. I independently identified the three evaluation tokens responsible for its persistent errors even at M=256. The actual global M=4 rerank was never timed.
4. **The proposed default-versus-tuned rocBLAS experiment is invalid.** Both saved JSONs explicitly report TunableOp enabled.
5. **The novelty is engineering-level composition and characterization.** Direct prior art already implements certified low-bit LM-head screening and sparse exact rescoring. The outlier-deflation result remains useful, but the claimed 306× survivor reduction conflates two changes.

The defensible result is **a fast, empirically exact-on-this-corpus, residual-screened LM-head implementation on one RDNA2 GPU**, not a proven lossless decoder.

---

# 1. Independent numerical reproduction

## 1.1 Dataset and oracle

I read `qwen25_eval_640.bin`, `qwen25_cal_128.bin`, the saved outlier lists, and `step2_pred_top1.bin` directly.

| Check | Independent result | Verdict |
|---|---:|---|
| Vocabulary | 151,936 | Correct |
| Hidden dimension | 1,536 | Correct |
| FP16 weight bytes | 466,747,392 | Correct |
| Evaluation regimes | 256 / 256 / 128 | Correct |
| Unique evaluation vectors | 640 | Correct |
| Exact calibration/evaluation vector overlap | 0 | Correct |
| Hard subset | 231 | Correct |
| Recomputed calibration channel lists | All three match | Correct |
| Nonfinite weights or activations | 0 | Correct |
| FP64 top-1 disagreements with saved oracle | 0 | Correct |
| FP64 top-10 ordered disagreements | 0 | Correct |
| FP64 top-40 set disagreements | 0 | Correct |
| FP64 top-40 ordered disagreements | 1 | Correct |

I also checked **227 saved timing summaries** against their underlying samples. Their reported minima, medians and maxima agree within serialization precision.

The raw Step-4 HIP data, rocBLAS JSONs and Step-4b results agree with their corresponding consolidated JSON sections.

## 1.2 Row 160: independently resolved

This is **not a tie**. It is a genuine FP32 ordering inversion.

I independently calculated both dot products using integer arithmetic on the exact binary16 representations.

| Token ID | Saved PyTorch FP32 | Exact FP16-input dot product |
|---|---:|---:|
| 11758 | 16.712318420410156 | 16.712322517501890 |
| 78873 | 16.712308883666992 | 16.712336318334565 |

The true difference is:

\[
z_{78873}-z_{11758}=1.3800832676\times10^{-5}.
\]

Token **78873 correctly outranks 11758**.

My independent implementation of the HIP warp reduction reproduces the correct ordering.

The narrowest FP64 selection-boundary margins across all 640 states are:

| Boundary | Minimum gap |
|---|---:|
| Top-1 / second | 0.003942692 |
| Top-10 / eleventh | 0.000241454 |
| Top-40 / forty-first | 0.000004025 |

**Finding:** Step 4 correctly diagnosed the inversion. The note should stop calling it a tie.

`step1_extract_real_regime.py:47–66` incorrectly describes FP32 accumulation as mathematically exact. Exact FP16 products do not imply exact FP32 summation.

---

# 2. Mathematical certificate audit

## 2.1 Real-arithmetic inequality — correct

Let \(C\) denote the 32 preserved coordinates and \(P\) their complement.

Write

\[
w_P=\hat w_P+r_w,\qquad
h_P=\hat h_P+r_h,
\]

with

\[
\hat h_P=s_1q_1+s_2q_2.
\]

The approximate score is

\[
\hat z=\hat w_P^\top\hat h_P+\hat w_C^\top h_C.
\]

Then

\[
z-\hat z
=
r_w^\top h_P
+\hat w_P^\top r_h
+(w_C-\hat w_C)^\top h_C.
\]

Consequently,

\[
\boxed{
|z-\hat z|
\le
\|r_w\|\|h_P\|
+\|\hat w_P\|\|r_h\|
+\|w_C-\hat w_C\|\|h_C\|
}
\]

There is no missing cross-term. The first term already includes the interaction between weight and activation residuals.

| Kernel | Implementation | Algebra |
|---|---|---|
| `hero_int8_row_2s` | `step4_audit.hip:733–741` | Correct |
| `hero_q4g32_c32_f16` | `:918–949` | Correct; outlier error is zero |
| `hero_q4g128_c32_i8out_ceil` | `:927–949` | Correct |
| Batched INT8/Q4 | `:768–826`, `:976–1062` | Correct for instantiated configurations |

Other checks:

- The Q4 offset correction `dot -= 8 * Sum32` is correct.
- The low/high nibble unpacking matches the quantizer.
- Signed `sdot4` usage is correct.
- Maximum INT8 integer dot magnitude is \(1536(127)^2=24,774,144\), comfortably within signed INT32.
- The Q4 screening uses the stored FP16 scale when constructing residual norms.
- Zeroing preserved channels in both proxy operands is implemented correctly.

**The mathematical idea survives. The floating-point implementation does not inherit the real-arithmetic proof automatically.**

## 2.2 Critical bug: inconsistent anchor and rescore arithmetic

**Severity: critical. Independently demonstrated.**

Relevant locations in `step4_audit.hip`:

| Lines | Operation |
|---|---|
| 1069–1101 | Anchor score using 256-thread block reduction |
| 1125–1139 | Initialize every survivor scan with that anchor score |
| 1141–1156 | Survivor scoring using a 32-thread warp reduction |
| 1169–1178 | Final winner selection |

The anchor and the rescored logits are not computed in the same FP32 arithmetic order.

More importantly, the anchor is **not merely used for screening**. Its potentially inflated value remains eligible to win the final argmax even when its own subsequent rescore is lower.

### Counterexample using the saved Qwen weights

Use an FP16 hidden vector with all coordinates zero except:

```text
h[53]   = 128
h[788]  = -3632 × 2^-24
h[1241] = -1175 × 2^-24
h[1326] =  1759 × 2^-24
```

All four values are exactly representable normal FP16 numbers.

My CPU replay of the source reduction trees produces:

| Quantity | Token 74226 | Token 117563 |
|---|---:|---:|
| Q4 G128 approximate score | 14.3144550323 | 14.3144531250 |
| FP64 true score | 14.3125010949 | **14.3125016411** |
| FP32 warp rescore | 14.3125009537 | **14.3125019073** |
| FP32 block anchor score | 14.3125019073 | 14.3125019073 |

The sequence is:

1. Q4 selects token 74226 as anchor.
2. Both candidates survive.
3. The inflated anchor value equals the correctly rescored winning token's value.
4. The smaller-ID tie rule retains 74226.
5. The true winner, **117563**, loses.

This is a source-level numerical counterexample against both FP64 and the native FP32 warp baseline, not merely an objection about mathematical definitions.

It is synthetic, not one of the saved 640 states. It disproves the universal guarantee without invalidating the observed corpus result.

On the actual 640 evaluation states, my replay found that the two reduction trees produce different values for **250 of 640 true winning rows**, with maximum difference \(3.815\times10^{-6}\). The observed top-1 margins happen to protect this dataset.

**Required fix:** use one canonical dot-product reduction for anchors, baseline and rescoring. Alternatively, use the anchor exclusively to establish a conservative threshold and remove its independently accumulated score from the final competition.

## 2.3 Top-10 and top-40 are not universally exact either

The top-K anchor logic itself is sound:

- `:1182–1225` selects K distinct candidates.
- Their minimum exact score is a valid lower bound on the true Kth score.
- `:1105–1122` retains rows reaching the threshold.
- `:1261–1317` handles excessive candidate counts without silently truncating.

However, the final selection still compares FP32 scores rather than true dot products.

I constructed two more counterexamples using the actual saved weights:

| K | Nonzero FP16 coordinates | FP32 incorrectly includes | FP64 instead includes |
|---|---|---:|---:|
| 10 | `h[4]=128`, `h[5]=2^-14` | 31942 | 136250 |
| 40 | `h[0]=128`, `h[1171]=2^-14` | 21708 | 118563 |

In both cases cancellation or rounding creates a spurious FP32 tie at the selection boundary. The lower-ID rule then disagrees with the true ranking.

This applies even if screening retains every row.

You must choose the intended contract:

- Bit-identical to a specified dense FP32 implementation;
- Correctly ordered relative to the mathematical FP16-input dot products;
- Empirical agreement on the tested corpus.

They are not interchangeable.

---

# 3. Floating-point certificate holes

## 3.1 `EPS_ROUND` is an empirical guard, not a proof

`step4_audit.hip:47`:

```cpp
static constexpr float EPS_ROUND = 2e-3f;
```

This constant is added to the estimated error and subtracted again during candidate filtering.

That gives approximately 0.004 additional screening tolerance, **not a derived enclosure of all numerical errors**.

The implementation does not formally account for:

- Squared-norm reductions rounding downward.
- Square-root rounding.
- Scale and residual arithmetic.
- FP32 conversion of large INT32 dot products.
- Accumulation of scaled partial dots.
- Final interval-endpoint rounding.
- Anchor rounding.

### Explicit Q4 bound counterexample

Use the first four saved outlier coordinates, with activations

\[
h_C=(1024,3/1024,3/1024,5/1024).
\]

Consider two synthetic FP16 weight rows:

\[
w_A=(127,1,1,0),\qquad
w_B=(127,0,0,1).
\]

All other coordinates are zero. Both rows are exactly representable in the INT8 outlier format with scale one.

The real score of A exceeds B. But the half-warp reduction for A can compute

\[
\operatorname{fl}(\operatorname{fl}(130048+3/1024)+3/1024)
=130048.
\]

At this magnitude the FP32 spacing is 0.0078125. Adding 0.002 does nothing.

The computed upper bound for A is therefore **130048**, below its actual score of **130048.005859375**.

B obtains 130048.0078125 in FP32, and subtracting 0.002 also does nothing.

A can consequently be pruned.

This synthetic weight example is outside the saved model's numerical range. It demonstrates why a fixed epsilon is not a universal floating-point certificate.

### INT8 has a separate problem

At `:737`, the integer dot product is converted to float.

With 1,041 nonzero weight and activation entries equal to 127, unit scales, and zero quantization residual:

\[
1041(127)^2=16,790,289.
\]

The FP32 conversion becomes 16,790,288. Adding 0.002 leaves it unchanged.

Again, the mathematical score exceeds the reported upper bound.

## 3.2 `float2half_ceil_pos` — locally correct, globally insufficient

`step4_audit.hip:110–119`, `:520–538`, `:574–580`.

For finite nonnegative inputs, assuming normal IEEE binary16 conversion and preserved subnormals, the increment-if-rounded-down technique is correct.

I reconstructed the INT8 outlier quantization for all 151,936 saved rows.

| Storage method | Rows where stored norm is below independently calculated norm |
|---|---:|
| Round-to-nearest FP16 | **76,914** |
| Patched upward FP16 conversion | **0** |

The patch genuinely fixes an existing weakness.

However:

1. It rounds upward from an already rounded FP32 norm.
2. It does not fix `E_perp`, `Wh_norm`, activation norms or score rounding.
3. It does not reject NaNs.
4. It uses pointer reinterpretation for bit manipulation; a bit-cast or supported directed conversion would be preferable.

There is also a reporting problem: **the patched variant was not used everywhere**.

`step4_audit.hip:1835–1843` assigns:

- Index 4: ordinary rounded INT8 outlier norm.
- Index 5: upward-rounded norm.

But:

- Top-K uses `{0,1,4,6}` at `:1953`.
- Batch Q4 uses ordinary buffers at `:2075–2093`.
- Tail latency uses index 4 at `:2160`.
- Cross-regime and ISO throughput use ordinary rounding at `:2238`.
- The primary kill criterion uses the ordinary variant in `step4_audit.py:428–435`.

The two Q4 variants have different survivor counts on four actual evaluation rows. Their timing intervals overlap.

You cannot describe the entire final scoreboard as testing the patched certificate.

## 3.3 Two-stage INT8 residual norm

`step4_audit.hip:589–650`.

The intended residual is

\[
r_h=h_P-s_1q_1-s_2q_2.
\]

The code instead measures a sequence of rounded operations. This is not necessarily the norm of the real residual corresponding to the stored scales and integer codes.

My FP32 CPU emulation, assuming fused subtraction where available, found:

| Activation configuration | Norm underestimated | Maximum underestimate |
|---|---:|---:|
| Coordinate-deflated | 332/640 | \(6.48\times10^{-10}\) |
| Full INT8 row | 310/640 | \(4.77\times10^{-9}\) |

An unfused simulation gives larger errors, approximately \(4\times10^{-7}\) in the worst cases.

These discrepancies are tiny on this dataset. They are not the explanation for the measured speedups or a demonstrated failure on the evaluation corpus.

Nevertheless, the norm is not conservatively rounded by construction.

## 3.4 Shared-memory synchronization hazard

`step4_audit.hip:74–99`, `:611–637`.

The block-reduction helpers synchronize before returning `smem[0]`, but do not ensure every warp has read that value before a subsequent reduction reuses the same scratch storage.

This creates a potential read-after-overwrite race when the helpers are chained using `red`.

Particularly relevant is reuse following computation of activation maxima, which are subsequently consumed by every thread.

I did not establish a manifested corruption in the saved outputs. This is a source-level synchronization hazard, not an explanation for an observed mismatch.

Use a separate scratch buffer or copy the result to a register and synchronize before allowing reuse.

## 3.5 CAP=1024 patch

The original bug is real.

`step3b_hero_opt.hip:851–868` effectively does:

```cpp
n_cand = min(c_cnt, CAP);
if (n_cand < K) {
    // fallback
}
```

This cannot detect `c_cnt > CAP`.

`step4_audit.hip:1283` correctly checks the original count before choosing the fallback.

The saved overflow count is zero for every measured top-K arm. Thus:

- The repair is real.
- There is no evidence that this bug contaminated the original reported top-K measurements.
- The fallback itself remains unexercised by those measurements.

---

# 4. Bound-safety audit

## 4.1 What the saved checks actually establish

The grid dimensions and vocabulary coverage are correct, despite confusing variable names:

```cpp
nb8 = (V + 3) / 4;
nb4 = (V + 7) / 8;
```

The FP64 reference kernel uses 128 threads, four waves per block, and launches `nb8` blocks. No rows are omitted.

The violation signs at `:1453–1459` are correct.

The references are accumulated in double, but then stored as float:

```cpp
if (lane == 0) logits[row] = (float)acc;
```

Therefore the check is **FP64 accumulation followed by FP32-rounded comparison**, not a full FP64 endpoint audit.

The zero-epsilon margins are also reconstructed by adding epsilon back to the measured slack, rather than rerunning the kernel without epsilon.

## 4.2 All nine recorded checks

| Method | Logits | Violations | Worst signed gap without epsilon |
|---|---:|---:|---:|
| INT8 row | 97,239,040 | 0 | −0.3740263 |
| INT8 C32 | 97,239,040 | 0 | −0.2230190 |
| Q4 G128 naive | 97,239,040 | 0 | −5.3893689 |
| Q4 G128 C32 FP16 | 97,239,040 | 0 | −3.1634849 |
| Q4 G128 C32 INT8 | 97,239,040 | 0 | −3.2025345 |
| Q4 G128 C32 INT8 ceil | 97,239,040 | 0 | −3.2025517 |
| Q4 G32 C32 FP16 | 97,239,040 | 0 | −2.6979204 |
| Q4 ISO | 19,447,808 | 0 | −9.8360337 |
| Q4 ceil ISO | 19,447,808 | 0 | −9.8360404 |

These are credible empirical results.

My independent higher-precision reconstruction produced:

| Method | Saved gap | Independent gap | Independent mean survivors |
|---|---:|---:|---:|
| INT8 row | −0.3740263 | −0.37402631 | 2.634375 |
| Q4 G32 C32 FP16 | −2.6979204 | −2.69792066 | 200.267188 |
| Q4 G128 C32 INT8 ceil | −3.2025517 | −3.20255197 | 673.904688 |

The correspondence is excellent.

The ISO hidden vectors were generated in C++ rather than saved separately; I audited their generation and recorded results but did not independently reproduce their exact random realization.

**Conclusion:** The residual calculation is overwhelmingly safe on the supplied real corpus. The numerical guarantee remains unproven, and the constructed counterexamples demonstrate that it fails outside that corpus.

Also, `bound_check_reduce_kernel` should count nonfinite operands explicitly. Comparisons against NaN do not reliably register as violations.

---

# 5. Baseline fairness and cache audit

## 5.1 FP16 baseline — genuinely strong

The official RX 6750 XT specification confirms 40 compute units, 96 MB Infinity Cache and 432 GB/s peak memory bandwidth. [AMD specifications](https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6750-xt.html)

The minimum time for a complete cold FP16 head read at peak bandwidth is

\[
T_{\min}=\frac{466,747,392}{432\times10^9}
=1.080434\text{ ms}.
\]

Observed:

\[
\frac{466.747392}{1.11564}
=418.367\text{ GB/s}.
\]

That is **96.84% of nominal peak**.

| B=1 implementation | Median ms | Accuracy |
|---|---:|---|
| FP16 write-logits, four rows/block | 1.14018 | Reference |
| FP16 no-logits, four rows/block | 1.13749 | 0 mismatches |
| FP16 no-logits, two rows/warp | 1.12366 | 0 mismatches |
| FP16 no-logits, eight rows/block | **1.11564** | Not directly checked in Step 4 |
| FP16 accumulation | 1.13503 | 1 mismatch |
| Step-2 frozen no-logits | 1.11707 | Consistent |

Even an ideal 432 GB/s full-head streaming implementation would leave the Q4 hero at:

\[
1.080434/0.34182=\boxed{3.161\times}.
\]

This is why I reject `BASELINE_CONFOUND` as the overall classification.

### Minor but real defects

- `step4_audit.hip:1823–1848` never explicitly checks the winning eight-row variant. The four-row version uses the same per-row arithmetic, so this is an audit omission rather than evidence of failure.
- The reported `1.14018 → 1.11564` improvement is not exclusively from removing the logits write. At equal four-row block geometry, removing the write improves latency only from 1.14018 to 1.13749 ms. Most of the improvement is block configuration.
- Step 2 had already measured 1.11707 ms without logits. Step 3 regressed to a weaker reference before Step 4 restored fairness.

## 5.2 rocBLAS tuning experiment — invalid control

**This is an unambiguous protocol failure.**

`step4_rocblas_default.json`:

```json
"label": "rocblas_default",
"tunableop_enabled": "1"
```

`step4_rocblas_tuned.json`:

```json
"label": "rocblas_tunableop",
"tunableop_enabled": "1"
```

`step4_audit.py:283–317` inherits the parent environment for the supposed default run. It never explicitly disables TunableOp.

| Label | Actual recorded flag | B=1 ms |
|---|---:|---:|
| Default | 1 | 5.51898 |
| Tuned | 1 | 5.52294 |

You measured two enabled runs, not enabled versus disabled.

The separate tuning CSV is also absent from the supplied folder, so the selected algorithms cannot be audited.

Additionally, Step 4 measures rocBLAS latency but does not independently verify its per-configuration predictions. The attributed `1/640` mismatch comes from earlier quality tests at different matrix shapes.

None of this makes rocBLAS competitive with the custom bandwidth-saturated FP16 implementation.

## 5.3 The `cold_l3` flush — reasonable proxy, not demonstrated eviction

`step4_audit.hip:121–130`, `:1493–1515`, `:1639–1641`.

Positive findings:

- The flush reads 128 MiB, not merely 128 decimal MB.
- It precedes the starting event on the same stream.
- It executes before every batch, not once per method.
- The main timed loop has no explicit per-token host synchronization.
- The sequence genuinely creates substantial competing cache traffic.

But **reading more bytes than cache capacity does not prove full eviction**.

Replacement policy, cache bypass, address indexing, streaming access behavior, and partitioning matter. A fixed allocation repeatedly read in the same order is not an architectural invalidate.

Theoretically, the 127 MB Q4 representation has much more opportunity for residual residency than a 467 MB FP16 head.

### Evidence against a dominant cold-cache confound

The Step-2 cold kernels achieve approximately 409–416 GB/s across representations. The Q4 hero's nominal proxy-only throughput is approximately 371.6 GB/s. Neither requires impossible cold bandwidth.

### Evidence that additional cache investigation is necessary

The Step-4 hot INT8 result is:

\[
235.20\text{ MB}/0.21981\text{ ms}
\approx 1070\text{ GB/s}.
\]

Even granting a full 96 MiB of retained cache, an uncompressed 235.20 MB representation would normally require at least approximately 134.5 MB of additional memory traffic per full scan. At nominal bandwidth that alone would take roughly 0.311 ms.

The measured 0.220 ms is below that simple model.

That does not establish the cause. It indicates that **the current account of hot timing as merely Infinity Cache residency is incomplete**. Compression, actual transactions, timing behavior or another hardware effect must be investigated.

I would require a flush-size sweep using independent buffers, rotating addresses, nonuniform data and hardware memory-transaction counters before describing these measurements as proven cold-DRAM execution.

The current evidence supports a strong controlled microbenchmark, not a hardware-level eviction guarantee.

---

# 6. Fixed-M reranking: the largest surviving comparator defect

## 6.1 The global rank result is real

I independently reconstructed the Q4 G128 C32 approximate scores and calculated the rank of the true winner.

| Zero-based rank | Number of evaluation tokens |
|---:|---:|
| 0 | 576 |
| 1 | 50 |
| 2 | 12 |
| 3 | 2 |
| ≥4 | 0 |

Therefore:

| Global shortlist | Misses |
|---|---:|
| M=1 | 64/640 |
| M=2 | 14/640 |
| M=3 | 2/640 |
| M=4 | **0/640** |

The empirical minimum is genuinely four for this corpus.

For ISO, the saved maximum rank is eight. Consequently **the empirical minimum is nine**, not sixteen. Sixteen is the smallest successful *tested grid point*.

## 6.2 The timed GPU algorithm is not global top-M

`step4b_followup.hip:359–366` retains only one winner per eight-row Q4 block.

Then `:383–390` retains only one winner for each of 256 thread stripes.

Only afterward are M candidates selected.

This is not global top-M selection.

I independently identified the three tokens whose true winners are discarded in the first block-reduction stage:

```text
276
304
442
```

That directly explains why the saved GPU control continues to produce three mismatches at M=16, 64 and 256.

| Timed GPU control | Median ms | Mismatches |
|---|---:|---:|
| M=1 | 0.31486 | 64 |
| M=16 | 0.40940 | 3 |
| M=64 | 0.65246 | 3 |
| M=256 | 1.62098 | 3 |

Increasing M cannot recover candidates already discarded.

The implementation also selects candidates through a single-thread repeated scan, making its scaling particularly poor.

### The earlier histogram control is defective too

`step4_audit.hip:2357–2370`:

- Uses a histogram threshold, not exactly M candidates.
- Passes `dVstar` without establishing a valid anchor for the current token.
- Passes the approximate histogram threshold as a supposedly exact incumbent score.
- Reports mismatch counts derived from a separate host rank calculation rather than directly checking the timed GPU implementation.

Its runtime and correctness results describe different algorithms.

## 6.3 Is the +8.6% certification tax honest?

The arithmetic is correct:

\[
0.34182-0.31486=0.02696\text{ ms}
\]

\[
\frac{0.34182}{0.31486}-1=8.5625\%.
\]

The interpretation is not.

It measures the incremental cost over **an approximate argmax that fails on 10% of this evaluation corpus**.

It does not measure the cost of certification over an equally accurate empirical M=4 rerank.

The M=1 comparison was also measured in a separate follow-up benchmark, not interleaved with the certified hero.

### How fast could a proper GPU M=4 be?

The stripped Q4 proxy requires roughly 125.50 MB of compulsory weight data, implying an idealized streaming floor of **0.2905 ms**. Rescoring four FP16 rows adds just 12,288 bytes.

The selection and dispatch overhead, not the four row reads, will dominate its incremental cost.

A credible engineering target is approximately **0.32–0.35 ms/token**, but this is an estimate, not a measurement or guaranteed bound.

The appropriate implementation would preserve four local winners, perform parallel hierarchical global top-four selection, and rescore the four winners using canonical arithmetic.

Until that is measured, the certificate might cost several percent, approximately nothing, or even outperform a poorly optimized fixed shortlist.

**The central stripped-control question remains unanswered.**

---

# 7. Outlier deflation and activation splitting

## 7.1 Calibration energy

`results-note.md:22` is misleading about which split produced the numbers.

| Measurement | Coordinate C32 | SVD rank 32 |
|---|---:|---:|
| Even 64 fit → odd 64 calibration validation | 66.4745% | 66.6851% |
| All 128 fit → same 128 | 62.4123% | 85.4706% |
| All 128 fit → evaluation 640 | 72.1231% | 73.9996% |

I independently recomputed all three.

The reported 66.47% versus 66.69% is correct for the even/odd validation experiment in `step3_diagnose_deflated.py:142–177`.

It is not the energy share of the final calibration coordinates on all 128 calibration states.

Furthermore, even and odd positions come from the same underlying documents. This is vector-disjoint validation, not document-disjoint validation.

The final held-out energy comparison actually strengthens the practical case for coordinate selection: it remains close to SVD without requiring dense projection.

## 7.2 Residual norm reduction

Independent reconstruction:

| Configuration | Mean activation residual norm |
|---|---:|
| Calibration, one-stage G128 | 2.945094 |
| Calibration, one-stage per-token | 6.583458 |
| Calibration, two-stage per-token | 0.025936 |
| Calibration, C32 two-stage | 0.005160 |
| Evaluation, C32 two-stage | 0.005393 |

The claimed approximately 113× improvement is numerically correct for the comparison selected.

It mixes grouping strategies, however. The actual deflated hero has an appreciably smaller residual than the figure quoted.

### Additional independent ablation

I reconstructed the same deflated Q4 G128 INT8-outlier method with one-stage and two-stage activation quantization.

| Activation approximation | Mean survivors | Maximum survivors |
|---|---:|---:|
| One-stage per-token | 1,485.19 | 18,216 |
| Two-stage per-token | 673.90 | 10,205 |

The second stage reduces mean survivors by approximately **2.20×**, not 113×.

This is not a contradiction: the activation residual is only one component of the overall certificate.

But no matched GPU timing establishes that paying for the second `sdot4` pass is better than rescoring the additional survivors from one stage.

That is another missing stripped control.

## 7.3 The claimed 91×–306× deflation effect

`results-note.md:58` conflates changes.

| Comparison | Survivor reduction |
|---|---:|
| G128 naive → G128 C32 INT8 | 90.85× |
| G128 naive → G128 C32 FP16 | 96.68× |
| G128 naive → G32 C32 FP16 | 305.72× |

The final comparison changes both the preserved coordinates and quantization group size.

I independently reconstructed the missing **naive G32** control on all 640 states:

| G32 configuration | Mean survivors |
|---|---:|
| No outlier preservation | 29,716.88 |
| C32 FP16 preservation | 200.27 |

The matched G32 deflation benefit is therefore **148.39×**.

Still substantial. But the honest matched range is approximately **91×–148×**, not 91×–306×.

---

# 8. Complete headline-number reconciliation

## 8.1 Step-2 frozen scoreboard

| Method | Saved ms/t | Greedy errors | Hard errors | Top-p errors | Note |
|---|---:|---:|---:|---:|---|
| rocBLAS | 5.50482 | 1 | 1 | 78 | Correct |
| INT8 per-token | 0.56701 | 33 | **33** | 309 | **Incorrect hard count** |
| INT8 G128 | 0.56741 | 21 | 21 | 251 | Correct |
| Q4 G128 `sdot4` | 0.29384 | 82 | 76 | 378 | Correct |

The note reports **23/231** for INT8 per-token. The JSON and independently read HIP predictions give **33/231**.

Twenty-three is the WikiText mismatch count, accidentally copied into the hard-subset column.

Q4 hard failure rate of 32.9% and KL of 0.065752 are correct.

`step2_rocblas_and_quality.py:260–329` calculates full-vocabulary quality using reconstructed logits rather than the exact arithmetic path of every timed HIP kernel. Its top-1 reconstruction matches the saved HIP predictions, but that is not proof of identical top-p sets.

## 8.2 Final B=1 results

| Method | Saved minimum / median / maximum ms | Recomputed speedup | Mean / maximum survivors |
|---|---|---:|---:|
| FP16 eight-row | 1.11362 / 1.11564 / 1.11673 | 1.000× | 151,936 |
| Naive Q4 | 1.03553 / 1.03601 / 1.03703 | 1.077× | 61,225.23 / 151,776 |
| INT8 row | 0.60152 / 0.60209 / 0.60259 | 1.853× | 2.63 / 19 |
| Q4 G32 FP16 | 0.36996 / 0.37152 / 0.37250 | 3.003× | 200.27 / 4,175 |
| Q4 G128 INT8 ceil | 0.34078 / 0.34182 / 0.34246 | **3.264×** | 673.90 / 10,205 |

All five rows agree with the raw data.

The introductory 1.10× naive result in `results-note.md:9` comes from the weaker Step-3 comparison. The final ratio is 1.077×.

The nominally tuned rocBLAS 5.52294 ms and 0.202× ratio are numerically correct, subject to the configuration problem already identified.

## 8.3 Setup and VRAM

`step4_audit.hip:1666–1688` measures device quantization only.

`step4_audit.py:194–198,361–372` separately measures CPU channel extraction and adds it to the total.

| Method | Quantization ms | Channel selection ms | Actual total ms | Break-even tokens |
|---|---:|---:|---:|---:|
| INT8 row | 3.3321 | 0 | 3.332 | 6.5 |
| Naive Q4 | 4.6745 | 0 | **4.675** | 58.7 |
| Q4 G32 FP16 | 4.8127 | 0.369 | 5.181 | 7.0 |
| Q4 G128 INT8 ordinary | 4.4068 | 0.369 | 4.776 | 6.2 |
| Q4 G128 INT8 ceil | 4.3912 | 0.369 | **4.760** | 6.2 |

**Direct answer:** The approximately 4.78 ms figure includes channel selection from already available calibration states, but belongs to the ordinary-rounding variant. The final ceil variant is 4.76 ms.

The raw `setup_quant_cold_ms` does not include finding the channels.

Neither figure includes generating calibration hidden states, loading calibration files, allocating the buffers, transferring the masks, or compiling the kernels.

The note's naive setup figure of 4.73 ms is unsupported by the saved raw timing.

### VRAM

| Component | Independently verified MB |
|---|---:|
| Original FP16 head | 466.747392 |
| Naive Q4 proxy | 121.548800 |
| INT8 row proxy | 235.196928 |
| Q4 G32 C32 FP16 proxy | 142.212096 |
| Q4 G128 C32 INT8 proxy | 127.018496 |
| FP16 head plus winning proxy | 593.765888 |

The 27.21% overhead is correct **relative to the FP16 head**, not the whole model.

The figures describe persistent weight representations, excluding scratch, candidate buffers, masks and other runtime allocations.

There is no net model compression here. It trades additional resident memory for reduced bytes read per token.

## 8.4 Tail and cross-regime results

| Test | Recorded ms | Recorded speedup | Audit |
|---|---:|---:|---|
| Token 236, G128 | 0.45500 | 2.496× | Correct |
| Token 236, G32 | 0.41880 | 2.712× | Correct |
| WT calibration → GSM test | 0.33873 | 3.357× | Correct |
| GSM calibration → WT test | 0.34828 | 3.263× | Correct |
| Isotropic Gaussian | 1.25395 | 0.906× | Correct |
| Bottom 10% margin, G128 | 0.34962 | — | Correct |

Caveats:

- These results use the four-row baseline, not the fastest eight-row baseline.
- They use the ordinary-rounded Q4 variant.
- Token 236 is the maximum-survivor token, not necessarily the maximum-latency token.
- The selected tail token measurements are separate 25-repetition experiments, not interleaved median-of-five measurements.
- ISO's 2.08% coordinate energy is the theoretical expectation \(32/1536\), not a measured sample energy reported in the JSON.
- ISO's 0/128 top-1 mismatch is against the native FP32 GPU comparator.

The ISO collapse to 78,594.01 mean survivors is real and important negative evidence.

## 8.5 Top-K results

The printed single reference latencies in the note are not the paired reference medians used to compute all speedups.

The correct paired results are:

| K | Method | FP16 paired median | Hero median | Speedup |
|---:|---|---:|---:|---:|
| 10 | G32 FP16 | 1.18702 | 0.47463 | 2.501× |
| 10 | G128 INT8 | 1.18485 | 0.52130 | 2.273× |
| 10 | INT8 row | 1.18884 | 0.66901 | 1.777× |
| 40 | G32 FP16 | 1.37226 | 0.83624 | 1.641× |
| 40 | G128 INT8 | 1.37122 | 1.01734 | 1.348× |
| 40 | INT8 row | 1.37327 | 0.92245 | 1.489× |

The speedup ratios are correct.

The native top-K baseline still contains a single-thread repeated maximum scan at `step4_audit.hip:385–393` and `:1306–1315`. A parallel selection implementation could reduce its overhead.

Even assuming an unrealistically perfect full-head FP16 read with zero selection overhead, the G32 hero retains theoretical comparisons of approximately 2.28× and 1.29× at K=10 and K=40 respectively.

The K=40 result is consequently less robust in magnitude than the top-1 result.

## 8.6 Batch crossover

| B | FP16 Step 4 | Best measured screened method | ms/t | Ratio |
|---:|---:|---|---:|---:|
| 1 | 1.11564 | Q4 ordinary | 0.34210 | 3.261× |
| 2 | 0.57031 | Q4 | 0.20621 | 2.766× |
| 4 | 0.28633 | Q4 | 0.14214 | 2.014× |
| 8 | 0.14651 | INT8 | 0.11372 | 1.288× |
| 16 | 0.10233 | INT8 | 0.10732 | 0.954× |
| 32 | 0.09011 | Q4 | 0.10843 | 0.831× |

All reported Step-4 arithmetic matches.

However, the frozen Step-2 scoreboard already contains faster native FP16 measurements:

| B | Step-2 FP16 | Step-4 FP16 | Revised comparison |
|---:|---:|---:|---:|
| 4 | **0.28388** | 0.28633 | **1.997×** |
| 8 | **0.14533** | 0.14651 | **1.278×** |

These are different experimental runs, so the stronger frozen kernels should be rerun in Step 4 rather than mixing measurements as the final reported ratio.

Nevertheless, the B=4 claim no longer robustly exceeds 2× against the strongest saved native result.

Other qualifications:

- B=2 is omitted from the explicit batch correctness loop at `:2110–2126`.
- The B=4 improvement from 0.56670 to 0.14214 is genuinely 3.987×.
- The cause being register spilling is plausible but not demonstrated with saved compiler resource reports or hardware counters.
- The crossover is bracketed by **8 and 16**, not located exactly at 16.
- “Permanently overtakes” is unsupported. Only two sampled batch sizes beyond the winning regime were tested.

## 8.7 Top-p certification

The negative result survives.

Both Q4 variants fall back on all 640 tokens under the main histogram implementation.

The Step-4b continuous-threshold analysis produces:

| Method | Mean candidate count |
|---|---:|
| INT8 row | 6,111.9 |
| INT8 C32 | 619.9 |
| Q4 G32 C32 | 151,880.4 |
| Q4 G128 C32 | 151,936.0 |

However, `step4_audit.hip:2425–2428,2462–2466` treats fallback as automatically correct. The fallback is not actually executed and checked inside that branch.

The timed path excludes the CPU boundary test and complete fallback accounting. Its reported INT8 top-p speedups therefore cannot be interpreted as end-to-end exact nucleus selection speeds.

There are also nonrigorous exponential cutoffs and histogram rounding allowances.

The defensible conclusion is:

> The tested Q4 interval certificates fail to prune enough candidates for useful exact top-p sampling.

Not that every possible Q4 exact top-p method is mathematically impossible.

## 8.8 End-to-end decoding

The projection arithmetic is correct.

| Assumption | Projected throughput improvement |
|---|---:|
| 26.8346 ms body | 2.847% |
| 7.4 ms baseline engine | 11.678% |
| 2.97 ms baseline engine | 35.235% |

But the saved Step-1 results contain a major discrepancy:

| Actual recorded quantity | ms/token |
|---|---:|
| GPU-event body | 26.8346 |
| GPU-event rocBLAS head | 5.3915 |
| Sum | 32.2261 |
| Synchronized wall-clock | 52.4451 |
| Unsynchronized wall-clock | **49.7958** |

The actual unsynchronized baseline is **20.08 tokens/s**.

The note's 35.8 → 36.8 tokens/s figures are additive event-time projections, not measured eager Transformers throughput.

There is no integrated hero decode experiment. There is no demonstrated +35% Q4-engine deployment result.

The section should be renamed **“Hypothetical end-to-end projections.”**

---

# 9. Additional extraction and evaluation defects

### `step1_extract_real_regime.py:282–287` — incorrect nucleus sampling

The sampling mask forces the first token into the nucleus before locating the first rejected token.

If the most probable token alone exceeds 0.9, the code may retain the second token as well.

The correct procedure includes the first crossing token by shifting the rejection mask or testing cumulative mass before each token.

The saved top-40 scores indicate approximately 24 sampled-position states in the regime where the leading token alone exceeds the threshold.

This does not make the resulting hidden states synthetic or unusable. It makes the claimed sampling procedure inaccurate.

### `step1_extract_real_regime.py:239–255,298–314` — dependence between samples

The test set is not 640 independent prompts.

It consists of:

- Approximately 64 WikiText passages with four positions each.
- Approximately 64 GSM8K questions with four positions each.
- Eight autoregressive prompts with 16 states each.

These are useful performance samples, but correlated observations.

The 640-state success count must not be interpreted as a strong statistical guarantee of an extremely low deployment failure rate.

### `step3_diagnose_bounds.py:263–264,293,332` — inconsistent proxy norm

Some diagnostic expressions use \(\|W\|\) with an activation residual where the presented decomposition requires \(\|\hat W\|\).

Those norms need not satisfy the required ordering.

The production Step-4 kernels explicitly compute the reconstructed-weight norm, so this does not invalidate the final implementation's real-arithmetic inequality.

### `step4_audit.hip:1517–1519,1577–1597` — unchecked artifact assumptions

The program does not adequately validate binary dimensions, read lengths, or the uniqueness and range of outlier coordinates.

The actual supplied files pass my independent checks. The harness nevertheless relies on unchecked fixed-shape assumptions.

### `step4_audit.py:449–477` — incomplete reproduction

The consolidated JSON includes `step4b_followup`, but the saved Python orchestrator does not generate or attach that section.

The separate follow-up JSON agrees with the consolidated section. The problem is reproducibility of the orchestration, not numerical inconsistency.

---

# 10. Prior-art and novelty audit

The note correctly avoids claiming invention of Cauchy–Schwarz or outlier quantization. Its prior-art coverage is still insufficient for the surviving claim.

| Prior work | Already established | Remaining distinction |
|---|---|---|
| [LEMP, 2015](https://www.uni-mannheim.de/media/Einrichtungen/dws/Files_People/Profs/rgemulla/publications/teflioudi15lemp.pdf) | Exact large-inner-product retrieval, norm and coordinate-based pruning | Different packed proxy and GPU execution |
| [FEXIPRO, 2017](https://hub.hku.hk/handle/10722/245443) | Exact inner-product retrieval using SVD concentration and integer approximation bounds | Coordinate-deflated LM-head implementation |
| [LLM.int8(), 2022](https://arxiv.org/abs/2208.07339) | Separating activation outlier dimensions into higher-precision computation | Using that separation to tighten screening bounds |
| [OWQ](https://arxiv.org/abs/2306.02272) | Sensitive weight-column mixed precision | Different channel-selection objective and exact rescoring |
| [SpQR](https://arxiv.org/abs/2306.03078) | Sparse high-precision outlier weights alongside low-bit weights | Fixed preserved coordinates and residual screening |
| [knlp certified LM-head](https://knlp.io/lm_head_decode.html) | Certified token selection using a shadow head and upper bounds | Specific RDNA2 proxy, coordinate deflation and measured crossover |
| [llama.cpp quantization](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) | Output-specific quantization and retaining higher-precision output tensors | Full-precision reference retained for dynamic sparse verification |
| [Ozaki-style decomposition](https://arxiv.org/abs/2504.08009) | Splitting higher-precision operands into low-precision components | Specific two-stage dynamic activation split coupled to a screening bound |

One bibliographic correction: **FEXIPRO was SIGMOD 2017, not ICDE 2017.**

## 10.1 Direct prior art missing from the note

These are more threatening to novelty than several of the cited general quantization papers.

### Certified 4-bit proxy LM head

A public [Strata issue dated December 23, 2026](https://github.com/Niko1221/Strata/issues/11179) describes:

- A block-scaled 4-bit LM-head proxy.
- Precomputed per-row residual norms.
- Outward-rounded score enclosures.
- Sparse survivor compaction.
- Full-precision rescoring with matching accumulation order.
- Greedy and top-K certification.

That is extremely close to the central architecture of this experiment.

The issue is evidence of prior public disclosure, not independent confirmation of its performance claims.

### TensorFold

[TensorFold's implementation documentation](https://github.com/ashhart/TensorFold/blob/main/docs/environment.md) explicitly describes a HIP certified 4-bit plus residual LM-head screen with Cauchy–Schwarz bounds and selective rescoring for greedy and top-K selection.

The blanket novelty claim of certified low-bit screening on AMD hardware is untenable.

### certhead

[certhead](https://pypi.org/project/certhead/0.1.0/) documents certified vocabulary selection and explicitly distinguishes quantization's byte floor from actual pruning effectiveness.

It also discusses cases where reduced traffic does not translate proportionally into latency improvement.

### ROCm/plasm

[ROCm/plasm's optimization playbook](https://github.com/ROCm/plasm/blob/main/docs/OPTIMIZATION_PLAYBOOK.md) describes low-precision LM-head screening followed by candidate rescoring, and reports settings where conventional bounds are too loose for certified verification.

This is directly relevant both to the missing fixed-M comparison and the proposed deflation insight.

### ARCHead

[ARCHead](https://arxiv.org/abs/2608.02703) uses activation-informed correction and grouped INT4 residual representations specifically for language-model output heads.

Its objective differs, but activation-aware residual correction of the LM head is already explored.

## 10.2 The knlp comparison needs updating

The [current knlp project index](https://knlp.io/index.html) explicitly revises earlier favorable in-sample shadow results and reports substantially higher held-out traffic for its full-rank certificate.

This is important. It demonstrates exactly why independent evaluation of the fitted shadow representation matters.

Your disjoint calibration/evaluation structure is a legitimate strength here, although the repeated evaluation-based optimization still needs addressing.

## 10.3 This isn't actually GGML `Q4_0`

The code uses a positive `amax/7` scaling rule.

The [GGML reference quantizer](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c#L101-L132) uses a signed extreme divided by −8, with different rounding and block conventions.

Your G128 and G32 schemes should be called:

> Custom symmetric grouped INT4 with offset-packed nibbles.

They are related to `Q4_0`, not faithful implementations of it.

Consequently, the results do not establish superiority over optimized `llama.cpp` output quantization in an actual engine.

## 10.4 What novelty genuinely survives?

The strongest surviving contribution is:

> On Qwen2.5-1.5B's output projection, preserving a small calibration-selected coordinate subset substantially tightens a grouped-INT4 residual screening bound. An RDNA2 implementation combining this with two-stage INT8 activation approximation and sparse FP16 rescoring achieves approximately 3.26× measured B=1 head acceleration against a strong native FP16 baseline, with no observed top-1 disagreements on 640 real states.

The most scientifically interesting observation is not the 3.26× number.

It is that **coordinate deflation closes most of the gap to dense activation-subspace projection while permitting a substantially cheaper implementation**.

I found no basis for claiming that this exact combination has never been implemented before.

---

# 11. Did v3 actually fix the Helmholtz problems?

I read the previous `2026-12-29-helmholtz-cayley-3d/audit_astra63.md` for comparison.

| Failure mode | Previous Helmholtz audit | Current LM-head audit |
|---|---|---|
| Handicapped native baseline | Severe stopping-rule defect | Substantially corrected |
| Weak primary comparator | Material | FP16 baseline genuinely strong |
| Necessary contribution not isolated | Search-free parameters matched hero | Global M=4 and one-stage controls inadequately tested |
| Incorrect novelty attribution | Existing iteration and parameter-selection theory | Direct certified LM-head implementations undercredited |
| Numerical correctness | Independently verified | Empirical success, formal guarantee broken |
| Independent adversarial checks | Insufficient before external audit | Meaningfully improved |
| Reused evaluation data | Concern | Still present |
| Setup accounting | Incomplete | Improved but mislabeled |
| Hard-regime negative results | Limited | Meaningfully reported |
| Final claim reconciliation | Weak | Improved, still contains errors |

## v3 successes

The protocol deserves credit for:

- Establishing a native, bandwidth-saturated baseline before hero development.
- Detecting the cache-sensitive measurement regime.
- Removing unnecessary baseline work.
- Fixing the top-K truncation bug.
- Testing isotropic distribution shift.
- Reporting the batch crossover.
- Reporting the failed Q4 nucleus-selection experiment.
- Measuring survivor distributions and setup costs.
- Performing an actual exhaustive bound comparison.

These are substantial improvements over the Helmholtz workflow.

## v3 failures

### 1. The scoreboard was frozen, but not consistently enforced

The faster Step-2 native B=4 and B=8 results were not carried into the final paired benchmark.

### 2. The independent worker inherited the numerical design

The Step-4 code retains the same anchor-rescore inconsistency, activation scratch-reuse pattern and fixed epsilon strategy as the earlier implementation.

An independent worker is not necessarily an independent numerical implementation.

### 3. The stripped comparator was not functionally validated

The M=4 result and the M=16/64/256 timings concern different candidate-selection procedures.

The protocol did not require the decisive validation:

\[
\text{GPU candidate IDs}=\text{reference global top-M IDs}.
\]

### 4. The kill criteria do not enforce exactness

`step4_audit.py:428–446` makes the primary pass decision from speedup and timing interval separation.

It does not require:

- Zero prediction mismatches.
- Valid numerical bounds.
- Correct comparator outputs.
- Passing all required controls.

A fast, incorrect method could pass these programmatic kill checks.

### 5. Evaluation reuse remains unresolved

The same 640 states were used during Steps 2, 3, 3b, 4 and 4b.

Selecting implementations, group sizes, batch kernel strategies and empirical M after observing these results means the final benchmark is not an untouched confirmatory split.

The data is held out from calibration. It is no longer held out from engineering selection.

### 6. Worker independence cannot be established from these artifacts

The timestamps and code organization are consistent with sequential independent stages, but no saved worker-context manifests establish hero blindness or informational isolation.

I can audit the outcome. I cannot authenticate those procedural claims from this folder alone.

---

# 12. Necessary changes before promoting this result

In priority order:

| Priority | Required correction | Reason |
|---|---|---|
| P0 | Unify anchor and rescore arithmetic | Demonstrated wrong-token counterexample |
| P0 | Define the exact numerical reference and derive a conservative rounding budget | Current formal guarantee is false |
| P0 | Add precision escalation for ambiguous ranking boundaries | FP32 rescoring cannot universally reproduce mathematical rankings |
| P0 | Repair shared reduction scratch reuse | Potential synchronization hazard |
| P0 | Implement and verify genuine global M=4 reranking | Missing decisive comparator |
| P1 | Benchmark matched one-stage activation screening | Establish necessity of the second stage |
| P1 | Propagate ceil norm storage across every Q4 experiment | Current results mix variants |
| P1 | Explicitly disable and enable TunableOp in separate runs | Current control is invalid |
| P1 | Retain the fastest frozen baseline at every batch size | Avoid comparator regression |
| P1 | Validate cache behavior with flush sweeps and transaction counters | Establish physical interpretation |
| P1 | Freeze everything and evaluate fresh documents, prompts and another model | Establish generalization |
| P2 | Integrate the kernel into actual autoregressive generation | Establish deployment speedup |
| P2 | Replace the prior-art section and incorrect headline figures | Scientific reporting accuracy |

---

# Final verdict

| Claim | Classification |
|---|---|
| Real-arithmetic residual inequality | **Correct** |
| Universal floating-point exactness | **Incorrect** |
| Zero observed real-corpus top-1 errors | **Correct** |
| Row-160 FP64 diagnosis | **Correct, but not a tie** |
| 3.264× measured B=1 acceleration | **Supported** |
| Near-optimal dense FP16 bandwidth | **Supported** |
| Guaranteed symmetric cold-cache eviction | **Unestablished** |
| Matched 306× coordinate-deflation benefit | **Incorrect** |
| +8.6% versus approximate M=1 | **Correct arithmetic** |
| +8.6% certification premium over empirical M=4 | **Unestablished** |
| Measured end-to-end acceleration | **Unestablished** |
| Standalone algorithmic breakthrough | **Unsupported** |
| Useful hardware-specific engineering result | **Supported** |

**Final classification: `REAL_BUT_NARROW`.**

Under your own `/combine` protocol, I would change the note's provisional `worked` status to **`partial` pending correction and fresh confirmatory evaluation**.

The main speedup is substantially more credible than the previous Helmholtz headline. The formal exactness claim is not. v3 prevented the most damaging baseline confound, but it did not prevent a defective stripped control or an incorrect numerical guarantee.

**Keep the implementation. Withdraw the formal guarantee. Repair the comparator. Retest on untouched data.**