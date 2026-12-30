# Research

Experimental notes, runnable benchmarks, raw JSON results, independent code audits, and adversarial falsification logs from cross-field research (`/hunt`, `/combine`, & `discovery-gate`).

Every entry includes runnable code, raw saved measurements, explicit baselines, and honest verdicts (`worked`, `partial`, or `failed` with exact break points). See [OBSTRUCTIONS.md](OBSTRUCTIONS.md) (active break-point campaigns), [LAWS.md](LAWS.md) (compressed verified primitives), [REPRODUCE.md](REPRODUCE.md) (build/run commands), [skills/hunt/SKILL.md](skills/hunt/SKILL.md) (cheap execution-filtered discovery front door), and [skills/combine/SKILL.md](skills/combine/SKILL.md) (synthesis protocol).

---

## Highlights & Active Index

### Cross-Field `/combine` & `/hunt` Runs (`notes/`)

| Date | Study | Status | Narrowest Verified Conclusion |
|---|---|---|---|
| 2026-12-29 | [3D High-Contrast Helmholtz (`Poincaré UHP Center` + `Dyadic Cesàro–Cayley`)](notes/combine/2026-12-29-helmholtz-cayley-3d/report.md) | `worked` | Seeded from [Wide-Hunt Survivor #3 (`P1`)](notes/hunt/2026-12-29-wide-hunt/h2_summary.md). Audited & rejected relabeling `I−S₀R_V` (`CBS-unit`, Jakobsen 2026) and caught H2's CBS bug (`γ=iV/ε`). On 3D passive Helmholtz (`RX 6750 XT`, exact `c128` PDE residual `≤1e-8`), zero-FLOP **Poincaré UHP center `(c*,ε*)` + `α=0.95` + `c64→c128` (`inner_tol=1e-3`)** solves `128³` (`2.1M` DOFs) in **`566.0 ms`** (`3.81e-10`) — **`12.6×`** vs `SL_right_bicg_MP`, **`10.3×`** vs `CBS16_fp` FP64, **`3.18×`** vs `CBS16_fp_MP` — with `380→480 mv` scaling across `32³→96³`. On strictly lossless interior (`Im n=0`), **Dyadic Cesàro–Cayley (`K=7`)** breaks unit-circle stalls (`4/4` `32³→96³`, `1.98×` faster than `Cayley_bicg` on `64³`), while `Cayley-BiCGSTAB` wins extreme lossless `128³` / `n∈[1,6]`. |
| 2026-12-29 | [Asymmetric Byte-Sliced `udot4` Dixon $p$-adic Solver (`AX=B`)](notes/combine/2026-12-29-padic-udot4-dixon/padic-udot4-dixon-note.md) | `worked` | Seeded from [`/hunt` Survivor #1 (`D2`)](notes/hunt/2026-12-29-test-hunt/h2_summary.md). Matching $p=251 < 2^8$ ($s_B=1$) to RDNA2 `v_dot4_u32_u8` beats specialized `Ozaki-II-7` CRT (`1.93×`), exact K-blocked `FP32 rocBLAS` (`3.43×`), tuned `Native HIP` (`3.97×`), and `20T CPU OpenBLAS FP64` (`27.86×`) at `4096×4096` (`24.03 ms/step`, `0/16,777,216` solve errors, `0/512` 1109-bit rational errors), and beats `Ozaki-II-11` (`1.63×`) / `Native int128` (`6.75×`) on wide `int60`. Unifies with `L-007` via $(s_A-1)(s_B-1) < 1 + \lceil (\log_2 K + 1)/7.9 \rceil$; reverses at `M=1` (`0.73×` vs Native GEMV) and wraps `u32` at `K=67,376` (`K_blk=65536` repair). |
| 2026-12-29 | [WrapFloat Level 2: FP64-Poor GPU Obstruction (`O-001`)](notes/combine/2026-12-29-wrapfloat-gpu-l2/wrapfloat-gpu-l2-note.md) | `worked` (`O-001 REPAIRED`) | On 1/16-FP64 AMD RX 6750 XT (`31.5 TOPS` `v_dot4_i32_i8`), pure `Ozaki-II` INT8-CRT (`61.34 ms` `int32→int74`, `102.22 ms` `int60→int130`, `0` errors at `N=4096`) beats `Native HIP` (`1.71×` / `3.07×`), `FP32-CRT-11` (`2.21×`), and Level-1 `WrapFloat-32` (`3.69×`). Proved & verified both sides of the crossover law: `WrapFloat-FP32-CRT` beats `Ozaki-II` iff $R_{\text{i8}}/R_{\text{fp32}} < 2$. |
| 2026-12-29 | [Gated DeltaNet Fixed-State Recall (`FD-SON`)](notes/combine/2026-12-29-gdn-associative-recall/combine-note.md) | `worked` *(unaudited)* | On frozen `1.3B` `GatedDeltaNet` (zero retraining), drop-in `FD-SON (r=32, +12.5% state)` repairs key-cone collapse (`eff_rank 2.4–9.7 / 256`), boosting `kv_colon` `+25 to +44.5pp` over GDN and distractor recall `48.6% → 90.3%` (`middle 25% → 100%`), while beating full-rank `Block-SMI` on dynamic overwrites. Caveats: `3.3×` PyTorch wall time, short `T=88–632`, `357`-token prose eval (`PPL 10.14 → 10.78`). |
| 2026-12-29 | [Exact Top-10 MIPS (`Ultra-Loop` + `/hunt` Test)](notes/ultra-loop/2026-12-29-exact-mips/proposals.md) | `failed` *(honest kill)* | `M2_Mixed_8_4` (`13.7 MiB` L3-resident) won at `α=1.5` (`2.30×` vs `B2`, `61×` vs OpenBLAS), but `B3_Int8_Asym` (`150 MiB`) crushed all exotic proposals (`M1–M3`, `I1`, `I2`) at `α=1.0` and `α=0.0` (`0` errors across 42+ AVX2 runs). |
| 2026-12-29 | [WrapFloat Exact Wide-Integer GEMM](notes/combine/2026-12-29-wrapfloat-gemm/wrapfloat-gemm-note.md) | `worked` | Pairing wraparound `uint32`/`uint64` GEMM with unsplit `FP64` `dgemm` + 3-instruction congruence snap beats hand-tuned AVX2 exact `int128` (`1.33×`), Karatsuba (`1.65×`), and CRT-4 (`2.28×`) on balanced FP64+INT32 CPU (`i7-12700K`, `0` errors), and reverses cleanly (`-2.16×`) on 1/16-rate FP64 consumer GPU (`RX 6750 XT`) per exact harmonic throughput law. Coherent-rounding $O(K^2)$ break point (`K=4096`) fixed via `0.68 ms` Cauchy–Schwarz certificate + `K_blk=2048` chunking. |
| 2026-12-29 | [dLLM Parallel Unmasking (Dobrushin + Le Cam)](notes/combine/2026-12-29-dllm-parallel-unmasking/2026-12-29-dllm-parallel-unmasking.md) | `worked` *(Audited: `REAL_BUT_NARROW`)* | Strong held-out gain over aggressive confidence thresholding (`conf_0.35`/`conf_0.40`) on GSM8K-96 (`+14.6pp`, `p=0.0066`) and zero-retune MBPP-64 (`+23.4pp`, `p=0.0001`). **Dual code audit ([Astra 6.3](notes/combine/2026-12-29-dllm-parallel-unmasking/audit_astra63.md), [Opus 5.5](notes/combine/2026-12-29-dllm-parallel-unmasking/audit_opus55.md)):** Le Cam & certificate attribution unproven; fast floors (`0.07/0.16`) added post-dev; needs matched-NFE killer test vs margin-ordered soft spacing & Fast-dLLM factor rule before scaling. |
| 2026-12-29 | [Adversarial Killer Tests (KV 4K & SAE W2)](notes/combine/2026-12-29-killer-tests/killer_tests_report.md) | `split / drop` | `SpectralTail` KV allocation reversed completely at real scale (`Qwen2.5-1.5B` 4K, 6:1 GQA: `+3.4%` to `+16.3%` worse KL); only `Pre-RoPE MAP-DPP` survived modestly (`-2.1%` to `-5.0%` KL over top-k under `AdaKV_FullCtx`). `SAE W2` dropped on 3/3 converged public SAEs (`-0.00%` to `-0.34%` vs tuned per-PC diagonal gains; `99.3–99.5%` of $T_{\text{BW}}$ energy after `LinearLS` is diagonal). |
| 2026-12-28 | [Bregman e-means Centroid Regularization](notes/combine/2026-12-28-bregman-v2/results-note.md) | `worked` | LM Dirichlet interpolation + ESS reliability (`ess_16`) beat original (`-3.72%` / `-4.01%` test KL) and tuned Sculley (`-2.09%` / `-2.35%`) across `10/10` paired seeds on 20 Newsgroups. |
| 2026-12-28 | [SWE-bench Attribution × Clinical Tipping-Point](notes/combine/2026-12-28-swe-single-run/2026-12-28-swe-single-run.md) | `worked` | Paired clinical loss-to-follow-up sensitivity analysis isolated the entire net solve lead to interrupted runs leaving no patch (`152:152` when both left patches). |
| 2026-12-28 | [First-Token Probing × Psychoacoustics 2I-2AFC](notes/combine/2026-12-28-first-token/2026-12-28-first-token.md) | `worked` | Exposed a `448/448` algebraic endpoint shortcut and showed 508/773 relative "wins" moved in the wrong direction. |
| 2026-12-29 | [Wave 2 Frontier Runs (KV, SAE, Muon, Quant, SpecDec)](notes/combine/) | `partial / failed` | Archived with full code and raw outputs; see `killer_tests_report.md` for adversarial postmortems. |

### Falsification Triage & Probes (`notes/`)
- [LEDGER.tsv](LEDGER.tsv) & [ANOMALIES.md](ANOMALIES.md)
- `2026-12-27-dec2026-alphaxiv-falsification-triage` / `2026-12-28-dec28-2026-alphaxiv-falsification-suite`
- `2026-12-27-looped-wsp-basin-probe` / `2026-12-28-looped-wsp-tail-instability`
- `2026-12-28-combinatorics-of-ideas`

---

## License

Licensed under the **MIT + No Capture License (MITNC-1.1)** (`LicenseRef-MITNC-1.1`). See [LICENSE](LICENSE).
