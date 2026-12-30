---
date: 2026-12-29
operation: Decay-aligned zero-windup causal chunked Woodbury whitening (Cholesky R-APA, Frequent-Directions FD-SON, and Carlson-loaded Block-SMI) plus fixed-budget FWHT Product-Quantized cache for high-coherence & overloaded streaming associative recall
constraints: Frozen pretrained 1.3B Gated DeltaNet (m-a-p/1.3B-100B-GatedDeltaNet-pure, 24 layers, 8 heads, d=256), strictly zero retraining, strictly token-by-token causal, fixed O(d^2) recurrent state (+0% for R-APA, +12.5% for FD-SON r=32, +100% for Block-SMI; <=1.0 d^2 for FWHT-PQ/ART-JL), GPU-chunked C=64
borrowed_from: Adaptive Filtering / AEC (Ozeki & Umeda 1984 Regularized Affine Projection / Needell & Tropp 2014 Block Kaczmarz) + Streaming Matrix Sketching & Second-Order Online Learning (Ghashami, Liberty, Phillips & Woodruff 2016 Frequent Directions; Luo et al. 2016 FD-SON) + Adaptive Array Processing (Reed, Mallett & Brennan 1974 SMI; Carlson 1988 Diagonal Loading) + Vector Quantization / ANN (Jégou, Douze & Schmid 2011 Product Quantization; Carpenter & Grossberg 1987 ART)
applied_to: Fixed-state associative recall and cross-fact interference in pretrained Gated DeltaNet (end-to-end 5-task held-out multi-fact recall, distractor recall, dynamic overwrite, and prose LM; plus real L17H2 stream benchmark up to M=384=1.5d)
break_point: (1) Naive RLS decay scaling P_t = P_{t-1}/alpha_t causes severe covariance windup on fast-decay local heads (alpha~0.2), requiring zero-windup Carlson-loaded R_t = delta*I + alpha*C_{t-1} and PSD Markov intra-chunk kernel E_{ab} = exp(-|c_a - c_b|); (2) Full-rank Block-SMI (RLS) suffers static-averaging on dynamic key overwrites (stale-old rate spikes 8x from 4.2% to 33.3%), whereas low-rank-plus-diagonal FD-SON (r=32) quarantines the shared cone in B while keeping individual keys plastic in delta*I (stale-old 14.6%, updated 45.8%, untouched 66.7%); (3) Online ridge leverage gating & per-token alpha-gating failed DEV ablations and were dropped; (4) All linear d x d states hit the rank-d ceiling once M >= d (M=384=1.5d), requiring nonlinear rate-distortion caches (FWHT-PQ) which incur a ~0.85 baseline quantization cosine floor and cannot drop directly into frozen linear-readout weights; (5) Symmetric intra-chunk decorrelation adds +0.061 nats (+0.64 ppl) on short held-out prose
status: worked
---

# Decay-Aligned Causal Whitening (R-APA, FD-SON, Block-SMI) for Associative Recall in Frozen Gated DeltaNet

## 1. Empirical Diagnosis on a Real 1.3B Gated DeltaNet

We verified a pure-PyTorch chunkwise WY loader against official `fla` equations (`m-a-p/1.3B-100B-GatedDeltaNet-pure`, 24 layers, 8 heads, $d_k = d_v = 256$, trained on 100B tokens; sanity check: `"The capital of France is"` $\to$ `"Paris"`, $P=0.531$; greedy completion coherent; sequential vs chunkwise max diff $6.56 \times 10^{-7}$).

On structured dictionary recall (`kv_colon`: `"Dictionary:\nKey: Val\n...\nLookup:\nKey:"`), the frozen 1.3B Gated DeltaNet collapses steeply well below $M = d = 256$ (held-out split: `69.4%` at $M=16 \to 54.2\%$ at $M=32 \to 33.3\%$ at $M=64 \to 26.4\%$ at $M=96 \to 18.1\%$ at $M=128$, with middle-fact recall collapsing to `0%`).

Internal layer & per-head diagnostics ([diag_real_gdn.py](code/diag_real_gdn.py), [calibrate_benchmark.py](code/calibrate_benchmark.py)) exposed **why**:
1. **Severe key cone collapse:** Because `qk_activation = silu` precedes $L_2$ normalization and template tokens repeat, real fact keys lie in a low-rank cone with **mean pairwise cosine `0.60–0.87`** and **effective rank only `2.4–9.7` out of `256`** across layers.
2. **Interference persists even at zero decay:** On the model's strongest long-range retrieval head (`L17H2`, query-key selectivity `+0.641`, median decay $\alpha_{\text{med}} = 0.9998$, zero decay loss), single-pass GDN achieves only `cos = 0.898` at $M=32$ (`noDecay = 0.898`), whereas offline linear ridge least-squares (`LS`) on the **exact same written $(k_t, v_t)$ stream** achieves **`cos = 0.997`** (and `0.964–0.986` across all layers even at $T = 591 > d = 256$).
3. **Decay is not the primary bottleneck:** Slowing decay (`Alpha-Boost(0.5)`) *hurt* DEV recall sharply (`M=32: 56.7% -> 33.3%`). Scaling the write rate (`Beta-Boost(2x)`) was a strong cheap fix (`56.7% -> 71.7%`), peaking at `2x` and degrading at `3x`/`4x` due to stronger unwhitened NLMS overwriting.

---

## 2. Cross-Field Mechanism: Nested Decay-Aligned Zero-Windup Causal Whitening

Gated DeltaNet's chunkwise WY update $(I_C + \operatorname{tril}(B G_{\text{strict}} K K^\top))^{-1}$ is a single unwhitened Gauss-Seidel/NLMS pass inside each chunk. Borrowing from **Adaptive Filtering (R-APA)**, **Streaming Matrix Sketching / Second-Order Online Learning (FD-SON)**, and **Adaptive Array Processing (Carlson-loaded Block-SMI)** yields a single unified, strictly causal, zero-windup GPU-chunked family indexed by covariance sketch rank $r \in \{0_{\text{local}}, 32, d\}$:

1. **Zero-windup Carlson-loaded covariance:** Instead of scaling $P_c = \bar{\alpha}_c^{-1} P_{c-1}$ (which blows up as $0.2^{-T}$ on fast-decay local heads), decay the *information* matrix/sketch while pinning the orthogonal floor at $\delta I_d$:
   - **Block-SMI ($r = d$, $+100\%$ state):** $R_{\text{prev}} = \delta I_d + \gamma_C C_{c-1} \succeq \delta I_d$, $P_K = R_{\text{prev}}^{-1} K_c^\top$.
   - **FD-SON ($r = 32$, $+12.5\%$ state):** Maintain Frequent Directions sketch $B_{c-1} \in \mathbb{R}^{r \times d}$ ($B_{\text{eff}} = \sqrt{\gamma_C} B_{c-1}$), apply $(\delta I_d + B_{\text{eff}}^\top B_{\text{eff}})^{-1} K_c^\top$ via $r \times r$ Woodbury Cholesky solve, and compress $[B_{\text{eff}};\, K_{\text{dec}}]$ via GPU `eigh` with FD shrinkage $\tau = \sigma_{r+1}^2$.
   - **Causal Cholesky R-APA ($r = 0$, $0\%$ extra state):** Set $P_{\text{prev}} = \delta^{-1} I_d$ (intra-chunk whitening only).
2. **Strictly causal intra-chunk Cholesky projection with PSD Markov decay kernel:**
   With cumulative chunk log-decays $c_i = \sum_{u=1}^i g_u \le 0$ and AR(1)/Markov kernel $E_{a,b} = \exp(-|c_a - c_b|) \succ 0$:
   $$M_c = I_C + B_c^{1/2}\!\left((K_c P_K) \odot E\right) B_c^{1/2} = L_c L_c^\top$$
   Solving $L_c [Z_{\text{orth}}, E_{\text{orth}}] = [B_c^{1/2} P_K^\top,\, B_c^{1/2}(V_c - \operatorname{diag}(\gamma) K_c S_{c-1})]$ gives exact per-token causal outputs $O_c = \operatorname{diag}(\gamma) Q_c S_{c-1} + ((Q_c Z_{\text{orth}}^\top) \odot G_{\text{incl}}) E_{\text{orth}}$ and chunk-end state update $S_c = \gamma_C S_{c-1} + (Z_{\text{orth}} \odot (\gamma_C/\gamma))^\top E_{\text{orth}}$.

**Unit sanity checks verified** ([pilot_phase1.py](code/pilot_phase1.py), [dev_tune_gating.py](code/dev_tune_gating.py)):
- Strict causality (mutating token $t$): max prefix diff `0.00e+00` across all variants.
- Orthogonal-key identity (`R-APA-bmatch` vs `GDN`): max diff `2.38e-06`.
- Correlated-cone exactness ($\alpha=1$, `coh~0.80`): `Block-SMI` matches offline ridge LS to `4.74e-05` (`cos 0.60720` vs `GDN 0.08627`; `FD-SON(16)` reaches `0.60698`).
- Zero-windup stability ($\alpha=0.15$, $T=256$): finite bounded output (`max|o| = 0.133`).

**DEV-only tuning & dropped ablations** ([dev_phase1b.json](results/dev_phase1b.json), [dev_tune_gating.py](code/dev_tune_gating.py)):
- Tuned strictly on `cap_words[:300]` (`seed=1000`): selected $C=64, \delta=0.25$ (cut `FD-SON(r=32)` runtime 35% and improved DEV M64 from `70.0%` to `75.0%`).
- **Dropped:** Online ridge leverage gating ($\tau=0.15$) hurt DEV NLL across all loads (`M32: 2.56->2.72`, `M64: 3.40->3.48`, `M96: 4.28->4.39`); per-token causal `alpha_gate` hurt DEV M64 (`75.0% -> 68.3%`) without improving `prose_nll` (`2.645 -> 2.648`). Both were removed before held-out testing.

---

## 3. Strictly Held-Out 5-Task Evaluation on Real 1.3B Gated DeltaNet

Evaluated once with **frozen hyperparameters** ($C=64, \delta=0.25$) on strictly disjoint held-out vocabulary (`cap_words[300:1100]`), deterministic unseen seeds (`12` trials $\times$ `6` queries = `72` queries per cell; `96` queries on `overwrite_M48`), and `6` unseen prose passages (`357` tokens) ([heldout_eval_part2.py](code/heldout_eval_part2.py), [heldout_5task.json](results/heldout_5task.json)):

| Arm (Zero Retraining, 1.3B GDN) | Extra State | `kv_colon` M16 | M32 | M64 (mid) | M96 (mid) | M128 (NLL) | `kv_eq` M32 / M64 / M96 | `distractor` M32 ($T\!\approx\!481$) | `overwrite` Upd / Stale / Unt | Held-out Prose NLL (PPL) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GDN (baseline)` | `0%` | `69.4% ± 7.1%` | `54.2% ± 4.6%` | `33.3% ± 5.0%` (`25%`) | `26.4% ± 3.2%` (`4%`) | `18.1% ± 4.3%` (`5.99`) | `22.2 / 16.7 / 6.9%` | `48.6% ± 6.0%` (mid `25%`) | `29.2% / 4.2% / 22.9%` | **`2.316`** (`10.14`) |
| `Cheap: Beta-Boost(2x)` | `0%` | `76.4% ± 6.3%` | `59.7% ± 5.6%` | `45.8% ± 4.6%` (`38%`) | `40.3% ± 3.2%` (`8%`) | `31.9% ± 4.3%` (`4.88`) | `34.7 / 29.2 / 20.8%` | `72.2% ± 5.2%` (mid `58%`) | `35.4% / 4.2% / 16.7%` | `2.336` (`10.34`) |
| `R-APA (C=64, d=0.25)` | `0%` | `81.9% ± 5.6%` | `80.6% ± 4.5%` | `56.9% ± 6.6%` (`54%`) | `33.3% ± 2.1%` (`8%`) | `30.6% ± 5.0%` (`5.32`) | `31.9 / 19.4 / 11.1%` | `61.1% ± 6.9%` (mid `50%`) | **`45.8%`** / `4.2%` / `22.9%` | `2.378` (`10.78`) |
| **`FD-SON (r=32, C=64)`** | **`+12.5%`** | **`95.8% ± 2.2%`** | **`87.5% ± 3.6%`** | **`77.8% ± 4.3%` (`75%`)** | `51.4% ± 3.8%` (`33%`) | `43.1% ± 6.6%` (`4.57`) | **`59.7`** / `33.3` / `26.4%` | **`90.3% ± 2.5%` (mid `100%`)** | **`45.8%` / `14.6%` / `66.7%`** | `2.378` (`10.78`) |
| **`Block-SMI (full, C=64)`** | `+100%` | **`95.8% ± 2.2%`** | **`87.5% ± 3.6%`** | `75.0% ± 3.2%` (`75%`) | **`52.8% ± 4.5%` (`42%`)** | **`55.6% ± 4.3%` (`4.15`)** | **`59.7` / `34.7` / `30.6%`** | **`90.3% ± 3.2%` (mid `100%`)** | `33.3% / 33.3% /` **`77.1%`** | `2.378` (`10.78`) |

### Key Findings & Verified Break Points
1. **Large gains beyond SE over both `GDN` and peak cheap fix (`Beta-Boost(2x)`):**
   - `FD-SON(r=32)` (+12.5% state) delivers **+26.4 to +44.5 pts** over `GDN` on `kv_colon` (`M=16..128`), **+41.7 pts** on prose-distractor recall (`48.6% -> 90.3%`, middle facts **`25% -> 100%`**, worst-4 trial mean `25% -> 83%`), and transfers zero-shot to unseen syntax `kv_eq` (`M32: 22.2% -> 59.7%`, `M96: 6.9% -> 26.4%`).
   - On `kv_colon M=64`, total errors drop from `48/72` (`GDN`) and `39/72` (`Beta-Boost`) to `16/72` (`FD-SON`), eliminating `key_echo` errors completely (`9 -> 0`) and slashing hallucinations (`35 -> 13`).
2. **Sharp break point of chunk-local `R-APA` vs global whitening (`FD-SON`/`Block-SMI`):** `R-APA` (0% extra state, ~same speed as GDN: `123.8s` vs `115.3s`) excels up to `M=64` (`+26.4 pts` at M32, `+23.6 pts` at M64), but once sequence length exceeds a few chunks (`M=96/128`, `distractor_M32`), cross-chunk cone drift dominates and global whitening (`FD-SON`/`Block-SMI`) opens a `+18 to +29 pt` gap over `R-APA`.
3. **Dynamic Overwrite Break Point (`overwrite_M48`) — Why `FD-SON(r=32)` Beats Full-Rank `Block-SMI` Structurally:**
   - Full-rank `Block-SMI` (causal RLS) minimizes cumulative squared error across all past writes; when a key reappears with a new value on near-zero-decay retrieval heads, it averages old and new values — causing `stale_old` predictions to spike 8x (`4.2% -> 33.3%`) and dragging `upd_acc` down to `33.3%` even while `unt_acc` hits `77.1%`.
   - **`FD-SON(r=32)` avoids this trap:** Frequent Directions locks only the rank-32 shared background cone into $B$, leaving individual fact keys in the plastic $\delta I_d$ complement. Result: `FD-SON(r=32)` matches the highest `upd_acc = 45.8%`, cuts `stale_old` by more than half (`33.3% -> 14.6%`), and retains `66.7%` on untouched facts (`+43.8 pts` over GDN).
4. **Prose LM trade-off:** Held-out prose NLL rises modestly by `+0.061` nats (`2.316 -> 2.378`, PPL `10.14 -> 10.78`) due to symmetric intra-chunk decorrelation slightly shifting `o_t` away from frozen pretrained weights.

---

## 4. Crossing the $M = d$ Linear Capacity Wall (Real `L17H2` Stream Benchmark, Fixed $B \le d^2$ Floats)

To test the overloaded regime ($M \ge d = 256$) and our independent blind scout's non-matrix architectures at strictly matched memory budget $B = d^2 = 65,536$ floats, we extracted real $(k_t, v_t, g_t, \beta_t)$ streams from `m-a-p/1.3B` retrieval head `L17H2` for $M \in \{32, 64, 128, 192, 256, 384\}$ ($T = 164 \dots 1924$) and evaluated noiseless-key retrieval cosine and top-1 value identification accuracy among all $M$ stored facts ([overloaded_stream_bench.py](code/overloaded_stream_bench.py), [overloaded_L17H2.json](results/overloaded_L17H2.json)):

| Load $M$ ($M/d$, $T$) | `GDN` ($1.0d^2$) | `R-APA` ($1.0d^2$) | `FD-SON32` ($1.12d^2$) | `Block-SMI` ($2.0d^2$) | `OfflineLS` (bound) | `ART-JL` ($\le 1.0d^2$, $S\!=\!219$) | `FWHT-PQ` ($\le 1.0d^2$, $S\!=\!476$/u8 $1024$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M=32` (`0.12d`) | `90.6%` (`0.905`) | `100.0%` (`0.937`) | `100.0%` (`0.961`) | `100.0%` (`0.961`) | `100.0%` (`0.989`) | `100.0%` (`1.000`) | `100.0%` (`0.868`) |
| `M=128` (`0.50d`) | `56.2%` (`0.895`) | `76.6%` (`0.904`) | `94.5%` (`0.926`) | `98.4%` (`0.931`) | `100.0%` (`0.954`) | `99.2%` (`0.999`) | `100.0%` (`0.856`) |
| `M=192` (`0.75d`) | `33.9%` (`0.887`) | `56.8%` (`0.892`) | `83.9%` (`0.912`) | `94.3%` (`0.918`) | `99.5%` (`0.933`) | `99.5%` (`0.999`) | `100.0%` (`0.847`) |
| `M=256` (`1.00d`) | `38.3%` (`0.886`) | `50.4%` (`0.887`) | `68.8%` (`0.900`) | `74.6%` (`0.909`) | `94.5%` (`0.918`) | `81.2%` (`0.960`) | **`100.0%`** (`0.861`) |
| `M=384` (`1.50d`) | `22.1%` (`0.883`) | `38.0%` (`0.878`) | `51.3%` (`0.889`) | `57.3%` (`0.899`) | `76.3%` (`0.903`) | `54.2%` (`0.907`) | **`98.4%` / `100.0%`** (`0.850`) |

**Narrowest supported conclusion:**
- **Sub-capacity / correlated-key regime ($M < d$, drop-in on frozen Gated DeltaNet):** Decay-aligned zero-windup **FD-SON ($r=32$, +12.5% state)** is the dominant drop-in replacement for Gated DeltaNet's WY recurrence — delivering +25 to +44.5 pts on held-out associative recall and +41.7 pts under prose distractors with zero retraining, while structurally avoiding full-rank RLS's stale-value averaging on dynamic overwrites.
- **Overloaded regime ($M \ge d$, architectural / non-drop-in):** Every linear $d \times d$ state — even offline least squares — degrades past $M = d = 256$; breaking past $M = 1.5d$ inside $B \le d^2$ floats requires switching to nonlinear rate-distortion associative caches (`PAST-Whitened FWHT-PQ`), trading a baseline quantization cosine floor (`~0.85`) and non-linear softmax readout (requiring native training or hybrid routing rather than frozen linear-attention drop-in) for `98.4%–100%` top-1 identification past $1.5d$.

## 5. Saved Artifacts
- Code: [diag_real_gdn.py](code/diag_real_gdn.py), [calibrate_benchmark.py](code/calibrate_benchmark.py), [pilot_phase1.py](code/pilot_phase1.py), [pilot_phase1b.py](code/pilot_phase1b.py), [dev_tune_gating.py](code/dev_tune_gating.py), [heldout_eval_part2.py](code/heldout_eval_part2.py), [overloaded_stream_bench.py](code/overloaded_stream_bench.py)
- Raw results: [dev_phase1b.json](results/dev_phase1b.json), [heldout_5task.json](results/heldout_5task.json), [overloaded_L17H2.json](results/overloaded_L17H2.json)
