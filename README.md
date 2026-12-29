# Research

Experimental notes, runnable benchmarks, raw JSON results, independent code audits, and adversarial falsification logs from cross-field research (`/combine` & `discovery-gate`).

Every entry includes runnable code, raw saved measurements, explicit baselines, and honest verdicts (`worked`, `partial`, or `failed` with exact break points). See [OBSTRUCTIONS.md](OBSTRUCTIONS.md) (active break-point campaigns), [LAWS.md](LAWS.md) (compressed verified primitives), [REPRODUCE.md](REPRODUCE.md) (build/run commands), and [skills/combine/SKILL.md](skills/combine/SKILL.md) (synthesis protocol).

---

## Highlights & Active Index

### Cross-Field `/combine` Runs (`notes/combine/`)

| Date | Study | Status | Narrowest Verified Conclusion |
|---|---|---|---|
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
