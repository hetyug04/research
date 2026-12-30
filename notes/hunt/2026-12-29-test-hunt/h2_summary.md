# Hunt Step H2 — Execution Falsification Leaderboard (`2026-12-29-test-hunt`)

**Hardware:** Intel Core i7-12700K (12T AVX2/F16C) + AMD Radeon RX 6750 XT (`gfx1031`, 12 GB, ROCm/HIP).  
**Result:** **1 SURVIVOR** | 6 KILLED | 3 DROPPED (out of 10 cards).

---

## Surviving Candidate Leaderboard (Ranked by Measured Gap vs Strongest Native Baseline)

| Rank | Card | Core Mechanism | Oracle & Errors | Measured Performance vs Strongest Native Baseline | Gap |
|---:|---|---|---|---|---|
| **1** | **D2** | Byte-sliced `v_dot4_u32_u8` (`__builtin_amdgcn_udot4`) for Dixon $p$-adic $AY_t$ step (`int32` $A \times$ `uint8` $Y_t \in [0,250]$, $N=M=4096$) | Exact CPU `int64` (**`0/64` errors**) | **`18.74 ms`** total (`17.58 ms` kernel-only) vs **`90.76 ms`** native HIP `int32 × uint8 → int64` (`64×64`; `117.45 ms` `64×128` lo/hi) and **`61.3 ms`** `Ozaki-II-10` | **`4.84×`** vs native HIP `int32×uint8→int64`; **`3.27×`** vs `Ozaki-II-10` |

*Note on D2 hardware check:* `__builtin_amdgcn_udot4` (`v_dot4_u32_u8`) compiles and runs natively on RDNA2 (`gfx1031`) without needing signed `[-128,127]` offsetting, clearing the `<= 28 ms` pass threshold cleanly with `0` bit errors.

---

## Killed & Dropped Autopsies (9 Cards)

- **I1 (`KILLED`):** Passes `100%` exact recall (`0` mismatches) and beats `B3_Int8_Asym` at `alpha=1.0, B=1` (`0.429 ms` / `28.12 MiB` vs `0.808 ms` / `39.72 MiB`), but loses at `alpha=1.0, B=8` (`0.196 ms` vs `0.182 ms`) and collapses at `alpha=0.0` (`3.985 ms` vs `1.247 ms` = **`3.20×` slower**, `116.19 MiB` vs `45.26 MiB` = **`2.57×` more bytes**, `64.54%` rerank).
- **I2 (`KILLED`):** Passes `100%` exact recall (`0` mismatches), but runs slower than `B3_Int8_Asym` even at `alpha=1.0` (`1.015 ms` vs `0.808 ms` at `B=1`; `0.658 ms` vs `0.182 ms` at `B=8`) and collapses at `alpha=0.0` (`8.808 ms` vs `1.247 ms` = **`7.06×` slower**, `85.61%` bit-5 reads, `35.48%` rerank).
- **D1 (`KILLED`):** Textbook Higham/Shewchuk FP error-bound sign filter; achieves `0` sign errors but misses its `<= 25 ms` uniform target (`33.93 ms`, `1.24%` suspects vs `102.2 ms` `Ozaki-II-17`) and collapses to **`418.97 ms`** (`4.10×` slower than `Ozaki-II-17`) when `50.62%` of entries cancel (`hard_cancel_50pct`).
- **T1 (`KILLED`):** 7-step CG whitening matches/beats `FD-SON(r=32)` recall (`top1=1.0000`) and beats `FD-SON` speed by `2.04×` at `B=4, H=8` (`78.39 ms` vs `159.75 ms`), but fails `<= 1.35× GDN` by ~4× (**`5.32× GDN`** at `B=4, H=8`: `78.39 ms` vs `14.74 ms`; **`13.02×–15.66× GDN`** at `B=1, H=1`) plus `+100%` $d^2$ state.
- **T2 (`KILLED`):** Degree-3 TensorSketch (`D=1024, fp8`) improves over `EMA_Center+GDN` ablation (`0.6536` vs `0.2891` nonzero-mean; `0.7005` vs `0.3073` zero-mean), but fails BOTH `>= 0.80` recall (`0.6536` / `0.7005`, even in `fp32`, trailing `FD-SON` `0.9688`) AND `<= 1.4× GDN` latency (`1.84×–2.01×` at `B=1, H=1`; **`3.61×`** at `B=4, H=8`: `112.27 ms` vs `31.10 ms`).
- **A1 (`DROPPED`):** `probe_signals.json` contains only 22 aggregate AUROCs + `n_events=825, n_flips=97`, with zero per-block joint flip/coupling records; testing would require an inverse-crime synthetic simulator.
- **A2 (`DROPPED`):** `probe_signals.json` lacks per-block / per-step margin and transition records needed to fit $p_{\text{flip}}(m,D)$ without inventing a synthetic simulator (inverse crime).
- **W1 (`KILLED`):** Raw `L_raw(y)` envelope audit has **`336,647` upper violations** (`336,500` subnormal + `147` normal-float) and **`5,225` lower violations**; runs **`1.67×` slower** than `AVX2_vexp_hist_native` on sharp Zipf (`7.713 ms` vs `4.614 ms`), **`53.5×` slower** on medium temp (`320.195 ms` vs `5.983 ms`, `1` mismatch), and **`15.7×` slower** on flat tail (`206.872 ms` vs `13.205 ms`).
- **W2 (`DROPPED`):** Auto-dropped pre-execution as a duplicate of already-completed `WrapFloat Level 2` (`Ozaki-II INT8-CRT`).

---

## Reproducible Artifacts
- Exact MIPS (`I1, I2`): [test_invert_mips.cpp](test_invert_mips.cpp) → [i1_i2_raw.json](i1_i2_raw.json)
- ROCm HIP (`D1, D2`): [test_destroy_hip.py](test_destroy_hip.py) → [d1_d2_raw.json](d1_d2_raw.json)
- DeltaNet Recall (`T1, T2`): [test_transplant_gdn.py](test_transplant_gdn.py) → [t1_t2_raw.json](t1_t2_raw.json)
- Exact Top-p (`W1`): [test_wildcard_topp.cpp](test_wildcard_topp.cpp) → [w1_raw.json](w1_raw.json)
- Structured H2 Output: [h2_results.json](h2_results.json)
