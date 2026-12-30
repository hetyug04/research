# Exact Residual-Certified `lm_head` (`Qwen2.5-1.5B-Instruct`, RX 6750 XT `gfx1031`)

- **date:** 2026-12-29
- **run_id:** `2026-12-29-exact-certified-lmhead`
- **operation:** Outlier-channel-deflated custom symmetric grouped `INT4` (`G=128/32`, offset-packed nibbles; *related to, not identical to GGML `Q4_0`*) + 2-stage `INT8+INT8` `sdot4` residual-certified exact `lm_head` (`top-1`, `top-10`, `top-40`)
- **constraints:** `0` exact mismatches vs **true FP64 dot products on binary16 inputs** across legacy `N=640` + **untouched fresh `N=512`** (`wikitext-103-raw-v1` test 160, `openai/gsm8k` test 160, `mbpp` sanitized test 128, fixed-nucleus AR decode 64; `0` prompt/vector overlap) + **`SmolLM2-135M` `N=256`**, zero host-device syncs inside timed loops, `cold_l3` (`128 MB` read-only flush verified within `0.12%` of `256 MB`), interleaved warm median-of-5 (`[min, median, max]`), setup-inclusive cost ledger, NO `bf16` on `gfx1031`.
- **borrowed_from:** Exact MIPS Cauchy–Schwarz residual screening (`LEMP` Teflioudi et al. SIGMOD 2015; `FEXIPRO` Li et al. SIGMOD 2017; `knlp.io` shadow-head certification; public certified 4-bit LM-head screens incl. Strata #11179, TensorFold, certhead, ROCm/plasm, ARCHead) + outlier-channel mixed-precision preservation (`LLM.int8()` Dettmers et al. NeurIPS 2022; `OWQ` Lee et al. AAAI 2024; `SpQR` Dettmers et al. ICLR 2024) + dual-`INT8` residual activation split on RDNA2 `__builtin_amdgcn_sdot4`.
- **applied_to:** `Qwen/Qwen2.5-1.5B-Instruct` tied `lm_head` (`V=151,936, d=1,536`, `466.75 MB` FP16) + cross-model `HuggingFaceTB/SmolLM2-135M` (`V=49,152, d=576`, `56.62 MB` FP16, padded `d=640` for `G=128`) on AMD Radeon RX 6750 XT (`gfx1031`, 40 CUs, 432 GB/s peak GDDR6, 96 MB L3 Infinity Cache, ROCm `hipcc`).
- **break_point:** (1) Naive grouped-`INT4` (`G=128`) Cauchy–Schwarz collapses (`61,225` survivors on legacy 640, `1.077×`; `59,573` on fresh 512, `0.932×` with derived bound); (2) Total OOD isotropic Gaussian `h` (`2.08%` expected outlier energy) stays `0` violations exact but degrades to `78,594` survivors (`1.254 ms/t`, `0.906×` vs FP16); (3) Batch crossover bracketed between `B=8` and `B=16` (`fp16_gemv` `0.1037 ms/t` overtakes `int8` `0.1148` / `q4` `0.1218` at `B=16` in step 5, `0.1023` in step 4); (4) Tested `Q4` interval certificates fail to prune enough candidates for useful exact `top-p=0.9` sampling (`mean=151,936` under `exp(2*err)` inflation); (5) Verified **global `M=4`** stripped rerank hits `0/640` on legacy data **but fails `1/512` on untouched fresh data** (`M=1` fails `43/512`, `M=16` hits `0/512`), while exact certified `hero_q4g128_c32_i8out_ceil_2s` pays `+17.67%` vs `M=4` and **`+2.27%` vs `M=16`** (`0.37411` vs `0.36580 ms`) for a formal guarantee; (6) `W_fp16` (`466.75 MB`) must stay resident for sparse exact row rescores (`+127.02 MB` persistent head proxy, `+27.21%` of head).
- **status:** `worked` *(P0-patched & confirmed on untouched `N=512` split + 2nd model `SmolLM2-135M`; `12/12` programmatic kill checks pass; all Astra 6.3 High counterexamples fixed and replayed.)*

## Key Verified Results (All Raw Data in Saved JSONs)

### Protocol & Artifacts
- **Step 1** (`step1_extract_real_regime.py`, `step1_regime_stats.json`): Extracted disjoint `qwen25_cal_128.bin` (WikiText-val + GSM8K-train) and held-out `qwen25_eval_640.bin` (WikiText-test 256 + GSM8K-test 256 + AR decode 128). `hard_subset` = `231` tokens (`margin <= 0.5694 | ent >= 2.8616`).
- **Step 2 — Hero-Blind Frozen Scoreboard** (`step2_baselines.hip`, `step2_rocblas_and_quality.py`, `step2_scoreboard.json`): Discovered Navi 22 96 MB Infinity Cache effect (`hot_l3` artificially hits `550–691 GB/s`), froze `cold_l3` (128 MB read-only flush; all HIP baselines hit `409.3–416.2 GB/s`). Measured lossy error rates on `N=640`:
  - `rocBLAS FP16 F.linear`: `5.5048 ms/t` (`1/640` greedy mism, `78/640` `top-p=0.9` mism)
  - `lossy_int8_per_row_sdot4_htok`: `0.5670 ms/t` (`33/640` greedy, `33/231` hard, `309/640` `top-p=0.9`)
  - `lossy_int8_per_row_sdot4_hg128`: `0.5674 ms/t` (`21/640` greedy, `21/231` hard, `251/640` `top-p=0.9`)
  - `lossy_q4_g128_sdot4`: `0.2938 ms/t` (`82/640` greedy, `76/231` hard = `32.9%`, `378/640` `top-p=0.9`, `KL=0.0658`)
- **Step 3 — Subspace/Outlier Deflation & 2-Stage `sdot4`** (`step3_diagnose_bounds.py`, `step3_diagnose_deflated.py`, `step3_hero_kernels.hip`, `step3b_hero_opt.hip`, `step3_hero_results.json`, `step3b_results.json`):
  - On even-64 fit → odd-64 validation within `cal_128`, `K=32` *coordinate* outlier dims capture `66.47%` energy vs full `SVD U_32` `66.69%` (in-sample `cal_128`: `62.41%` vs `85.47%`; held-out `eval_640`: `72.12%` vs `74.00%`; fresh `512`: `72.51%`).
  - 2-stage `h = s1*h_q1 + s2*h_q2` collapses `||r_h||` from `2.945` (`1-stage G=128`) → `0.0259` (`~113×` across mixed grouping; matched per-token `1s→2s` cuts mean survivors `2.20×` on `eval_640`, `2.25×` on `fresh_512`).
- **Step 4 — Cold Independent Benchmark-Patching Audit** (`step4_audit.hip`, `step4b_followup.hip`, `step4_audit.py`, `step4_audit_results.json`):
  - Removed FP16 baseline logits write handicap (`1.14018 → 1.11564 ms/t`), patched `E_out` rounding to `float2half_ceil_pos`, fixed `CAP=1024` truncation in `select_topk_safe_kernel`, root-caused `ord_mism=1` on `K=40` row `160` as a **genuine PyTorch FP32 ordering inversion** (not a tie: exact FP64 gives `z_78873 - z_11758 = +1.38008e-5`, agreeing with our HIP kernels!), fixed `B=4,8` register spill via `bchunk` (`3.987×` speedup at `B=4`: `0.5667 → 0.1421 ms/t`). Note: both saved Step-4 `rocBLAS` runs had `tunableop_enabled=1` (invalid default-vs-tuned split).
  - Exhaustive **97.2M-logit (+ 19.4M ISO OOD) FP64 bound check**: **`0` violations** across all 9 checks (empirical `EPS_ROUND=2e-3f` later replaced in Step 5 by a derived conservative Higham `gamma_k` enclosure!).

### Final Audited `cold_l3` Scoreboard (Legacy `eval_640`, `N=640`, `0/640` Exact)

| Method (`B=1`, `cold_l3`) | `[min, med, max]` ms/t | vs `fp16_nologit` (`1.11564`) | Avg / Max Survivors | Extra VRAM | Setup (+cal) |
|---|---:|---:|---:|---:|---:|
| `rocBLAS FP16 F.linear` (Tuned) | `5.5229` (`1/640` mism!) | `0.202×` | 151,936 | `0 MB` | `0 ms` |
| `fp16_nologit_8_f32acc` (baseline) | `[1.11362, 1.11564, 1.11673]` | `1.000×` | 151,936 | `0 MB` | `0 ms` |
| `hero_q4g128_naive_2s` (ablation) | `[1.03553, 1.03601, 1.03703]` | `1.077×` | `61,225 / 151,776` | `+121.5 MB` | `4.675 ms` |
| `hero_int8_row_2s` (H2 `D2`) | `[0.60152, 0.60209, 0.60259]` | **`1.853×`** | `2.63 / 19` | `+235.20 MB` | `3.332 ms` (`6.5` tok) |
| `hero_q4g32_c32_f16` | `[0.36996, 0.37152, 0.37250]` | **`3.003×`** | `200.3 / 4,175` | `+142.21 MB` | `5.181 ms` (`7.0` tok) |
| **`hero_q4g128_c32_i8out_ceil`** | **`[0.34078, 0.34182, 0.34246]`** | **`3.264×`** | `673.9 / 10,205` | **`+127.02 MB`** | **`4.760 ms` (`6.2` tok)** |

*(Step-4 legacy note: `eval_640` used empirical `EPS_ROUND=2e-3f`, mixed ordinary vs ceil norm variants across sub-tables, and had a defective stripped fixed-`M` GPU comparator. All resolved in Step 5 below.)*

### Exact `top-K` (`cold_l3`, `B=1`, vs fast `fp16_fast_topk`, Legacy `eval_640`)
- **`K=10`** (`fp16_fast_topk` `1.1849–1.1888 ms` paired): `q4g32_c32_f16` = **`0.4746 ms` (`2.501×`)**, `q4g128_c32_i8out` = **`0.5213 ms` (`2.273×`)**, `int8_row_2s` = **`0.6690 ms` (`1.777×`)** (`set=0, ord=0`).
- **`K=40`** (`fp16_fast_topk` `1.3712–1.3733 ms` paired): `q4g32_c32_f16` = **`0.8362 ms` (`1.641×`)**, `int8_row_2s` = **`0.9224 ms` (`1.489×`)**, `q4g128_c32_i8out` = **`1.0173 ms` (`1.348×`)** (`set=0`, `ord=1` = row-160 FP32 ordering inversion where exact FP64 agrees with HIP).

### Exact Batch Crossover (`cold_l3`, ms/tok, Legacy `eval_640`)
- `B=1`: `q4_i8out` `0.3421` vs `fp16_nl` `1.1156` (**`3.261×`**)
- `B=2`: `q4_i8out` `0.2062` vs `fp16_nl` `0.5703` (**`2.766×`**)
- `B=4`: `q4_i8out` `0.1421` vs `fp16_nl` `0.2863` (`2.014×`; `1.997×` vs Step-2 `0.2839`)
- `B=8`: `int8_row` **`0.1137`** (`q4` `0.1210`) vs `fp16_nl` `0.1465` (`1.288×`; `1.278×` vs Step-2 `0.1453`)
- Crossover bracketed between `B=8` and `B=16`: `fp16_nl` `0.1023` overtakes `int8` (`0.1073`) and `q4` (`0.1115`); `B=32`: `fp16_nl` `0.0901` (`rocBLAS` `0.1800`).

### Hypothetical End-to-End Projections (`Qwen2.5-1.5B-Instruct`, `B=1`)
*(Projections only — not measured hero E2E decode. Measured unsynchronized eager HF Transformers baseline in Step 1 was `49.80 ms/t` = `20.08 tok/s`.)*
- Additive event-time projection (`body = 26.83 ms/t`, Step 1): `lm_head` cut `1.116 → 0.342 ms/t` gives **`~+2.85%`**.
- Hypothetical bandwidth-bound `1.5B` FP16 engine (`~7.4 ms/t` total, `lm_head ≈ 15%`): **`+11.7%`**; hypothetical `Q4`-body + FP16 `lm_head` (`~2.97 ms/t`, `lm_head ≈ 38%`): **`+35.2%`**.

## P0 Patch & Untouched Confirmatory Verification (`step5_p0_confirmatory.hip`, `step5_p0_results.json`)

**All Astra 6.3 High P0 + key P1 defects patched and verified on a brand-new untouched split (`qwen25_fresh_512.bin`, `N=512`: 160 unseen WikiText-103 test + 160 unseen GSM8K test + 128 unseen MBPP sanitized test + 64 fixed-nucleus AR decode; `0` prompt overlap, `0` vector overlap with `cal_128` and `eval_640`, frozen `K=32` cal-list untouched, `cal32` energy share `72.51%`) + 2nd model (`SmolLM2-135M`, `V=49,152, d=576`, `56.62 MB` FP16, padded `d=640`).**

- **Exactness contract (replaces withdrawn universal FP32 claim):** Provably exact with respect to exact FP64 dot products on binary16 inputs via: (1) **one canonical 32-thread warp dot-product** (`canonical_dot_f16_f32_warp`) across FP16 baseline, anchor scoring, survivor rescoring, top-K, and fixed-M rerank (P0-1); (2) **derived conservative IEEE-754 Higham `gamma_k` rounding enclosure** (`gamma_dot=3.338e-6`, `gamma_zhat_q4=8.941e-7`, `gamma_zhat_i8=7.153e-7`, `gamma_out=7.153e-7`; FP64 offline/online norm & residual accumulation; bit-cast safe `float2half_ceil_pos` + outward `nextup_f32`/`nextdown_f32`; zero magic `EPS_ROUND=2e-3f`); (3) **device-guarded automatic FP64 exact tie-break escalation** for `top-1` and `top-K` boundary overlaps (zero host sync inside timed loops!) (P0-2); (4) **trailing `__syncthreads()` + distinct scratch slots** in all `block_reduce_*` helpers (P0-3).
- **All 5 Astra 6.3 High Counterexamples PASSED on saved Qwen weights:**
  - `P0-1` 4-nonzero `top-1` counterexample (`h[53]=128, h[788]=-3632·2⁻²⁴, h[1241]=-1175·2⁻²⁴, h[1326]=1759·2⁻²⁴`): `true=117563, got=117563, esc=1, bviol=0` (**PASS**).
  - `P0-2` `K=10` (`h[4]=128, h[5]=2⁻¹⁴`): `exact_match=true, esc=1, last_got=136250` (**PASS**).
  - `P0-2` `K=40` (`h[0]=128, h[1171]=2⁻¹⁴`): `exact_match=true, esc=1, last_got=80424` (**PASS**).
  - `P0-2` synthetic Q4 `130048` bound: `ub=130048.1016 >= exact=130048.005859` (**PASS**).
  - `P0-2` synthetic INT8 `16790289` bound: `ub=16790302.0 >= exact=16790289.0` (**PASS**).
  - Legacy row 160 FP64 check: `z_78873 - z_11758 = +1.38008e-5` (**`78873` wins**, confirmed FP32 inversion).

### Untouched Confirmatory `cold_l3` Scoreboard (`qwen25_fresh_512.bin`, `N=512`, `task-50` uncontended, `12/12` Kill Checks PASS)

| Method (`B=1`, `cold_l3_128MB`, unified `ceil` + derived bound) | `[min, med, max]` ms/t | vs `fp16_nologit_8` (`1.11252`) | Avg / Max Surv | Exact vs FP64 (`esc`) |
|---|---:|---:|---:|---:|
| `fp16_nologit_8_f32acc` (verified `0/512`) | `[1.10733, 1.11252, 1.11303]` | `1.000×` | 151,936 | `0/512` |
| `hero_q4g128_naive_2s_ceil` | `[1.18988, 1.19418, 1.19519]` | `0.932×` | `59,573 / 151,920` | `0/512` (`esc=0`) |
| `hero_int8_row_2s_ceil` | `[0.61535, 0.61609, 0.61805]` | **`1.806×`** | `2.78 / 35` | `0/512` (`esc=0`) |
| `hero_q4g32_c32_f16_ceil_2s` | `[0.39774, 0.39972, 0.40062]` | **`2.783×`** | `208.6 / 9,321` | `0/512` (`esc=0`) |
| `hero_q4g128_c32_i8out_ceil_1s` *(P1 control)* | `[0.38416, 0.38429, 0.38573]` | `2.895×` | `1,579.0 / 46,358` | `0/512` (`esc=0`) |
| **`hero_q4g128_c32_i8out_ceil_2s`** | **`[0.37345, 0.37411, 0.37640]`** | **`2.974×`** | **`701.1 / 28,599`** | **`0/512` (`esc=0`)** |
| `stripped_global_M1` *(P0-4, `id_mism=0/512`)* | `[0.32565, 0.32641, 0.32644]` | `3.408×` | `1` | **`43/512` ERROR** |
| `stripped_global_M4` *(P0-4, `id_mism=0/512`)* | `[0.31764, 0.31792, 0.31841]` | `3.499×` | `4` | **`1/512` ERROR** |
| `stripped_global_M16` *(P0-4, `id_mism=0/512`)* | `[0.36555, 0.36580, 0.36611]` | `3.041×` | `16` | `0/512` |

- **Honest Certification Tax (verified global top-M, `comparator_id_mism = 0/512`!):**
  - vs `global M=1` (`43/512` errors): **`+14.61%`**
  - vs `global M=4` (**`1/512` error on untouched split!** — empirical `M*=4` fit on old `640` failed out-of-sample): **`+17.67%`**
  - vs `global M=16` (`0/512` errors, no proof): **`+2.27%`** (`0.37411` vs `0.36580 ms`)
- **Clean P1 Controls:**
  - **2-stage vs 1-stage (`q4g128_c32_i8out_ceil`):** 2nd stage cuts mean survivors **`2.252×`** (`1,579.0 → 701.1`) and improves latency **`1.027×`** (`0.38429 → 0.37411 ms`, **`+2.72%` faster**).
  - **`128 MB` vs `256 MB` L3 flush stability:** `fp16_nologit_8` **`+0.106%`**, `int8_row` **`-0.049%`**, `hero_2s` **`+0.120%`** (all `< 0.15%`).
  - **Full-FP64 bound safety (zero magic `EPS_ROUND`, nonfinite checked):** **`0` violations / `0` nonfinite** across all `5 × 77.79M` real + `19.45M` ISO OOD logits (`worst z64-ub = -3.700` for `hero_2s`, `-9.631` ISO).
  - **Exact `top-K` (`set=0/512, ord=0/512, ovf=0` vs exact FP64):** `K=10` (`esc=16/512`) `q4g32 = 0.5125 ms` (**`2.309×`**), `q4g128 = 0.5914 ms` (**`1.999×`**), `int8 = 0.6792 ms` (**`1.742×`**). For `K=40` (`esc=200/512`), replacing full-survivor FP64 rescore (`2.854 ms`) with **selective boundary-overlap FP64 rescore** (`task-65` post-spike, `set=0, ord=0`) hits **`q4g32 = 0.8884 ms` (`1.553×` vs `fp16_fast_topk 1.3793 ms`)**.
  - **Batch crossover (all `B=2,4,8,16,32` verified `0` mismatches, unified `ceil`):** `task-65` branchless `nextup_f32_pos_fast` gives `B=2`: `q4 0.2367` vs `fp16_lds 0.5867` (**`2.479×`**); `B=4`: `q4 0.1617` vs `fp16_lds 0.2957` (**`1.828×`**); `B=8`: `int8 0.1218` vs `fp16_bchunk 0.1531` (**`1.258×`**; `fp16_lds` spilled to `0.2644`); crossover between `B=8` and `B=16` (`fp16_lds 0.1037` overtakes `int8 0.1148` / `q4 0.1218`); `B=32`: `fp16_lds 0.0921`.
  - **Note on `step5` vs `step4` `B=1` latency (`0.374` vs `0.342 ms`):** `task-50` paid `+0.032 ms` from branchy per-op `nextup_f32`, extra `W_norm_up` stream (`+0.30 MB`), FP64 `prep_h`, and unconditional device-guarded FP64 escalation launch; `task-81` (concurrent external `pid 187004` at `61–78%` GPU compute) was excluded from timings while passing all 11 exactness/bound/counterexample/comparator checks identically.
- **2nd Model Cross-Check (`SmolLM2-135M`, `V=49,152, d=576`, `56.62 MB` FP16 < 96 MB L3, padded `d=640`, `N=256`):**
  - `cal32` energy share: **`74.93%`**. Naive `Q4_g128`: `45,136.3` survivors → Deflated `2s`: **`662.4` (`68.14×` matched G128 deflation!)**.
  - **`0/256` top-1 mismatches vs FP64, `0/12.58M + 0/3.15M` ISO bound violations/nonfinites, `0/256` global top-M comparator ID mismatches** (`global M=1` failed `24/256`, `M=4` & `M=16` `0/256`).

### Primary-Source Prior-Art Audit (Updated)
- **Known & credited:** Exact MIPS Cauchy–Schwarz screening (`LEMP`, Teflioudi et al. SIGMOD 2015; `FEXIPRO`, Li et al. SIGMOD 2017; `knlp.io` shadow-head certification — noting held-out traffic revisions), direct certified low-bit LM-head screens (**Strata #11179** Dec 23 2026; **TensorFold** HIP certified 4-bit screen; **certhead** PyPI 0.1.0; **ROCm/plasm** optimization playbook; **ARCHead** arXiv:2608.02703), outlier-channel mixed-precision preservation (`LLM.int8()`, Dettmers et al. NeurIPS 2022; `OWQ`, Lee et al. AAAI 2024; `SpQR`, Dettmers et al. ICLR 2024), and Ozaki-style precision splitting.
- **Specific surviving delta (engineering composition + quantitative characterization, NOT a standalone algorithmic breakthrough):** Showing that zeroing & keeping just `K=32` calibration *coordinate* outlier channels (no SVD) matches `SVD U_32` (`66.5%` vs `66.7%` val; `72.1%` vs `74.0%` eval; `72.5%` fresh) and yields **`85×–148×` matched apples-to-apples survivor deflation** (`85.0×` fresh `G128`, `90.9×` legacy `G128`, `148.4×` legacy `G32`, `68.1×` `SmolLM2` `G128`) on custom symmetric grouped `INT4` (offset-packed nibbles), paired with 2-stage `INT8+INT8` `sdot4` activation splitting (`+2.72%` faster / `2.25×` fewer survivors vs matched 1-stage), derived Higham `gamma_k` rounding enclosure + selective FP64 escalation (`0` errors & `0` violations across `>190M` FP64-checked logits and all 5 Astra counterexamples), and measured `+2.27%` / `+17.67%` certification tax vs verified global `M=16` / `M=4` (`M=4` failed `1/512` out-of-sample!).
