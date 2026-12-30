# Local-LLM Wide-Hunt Step H2 — Ruthless Execution Falsification Summary (v3)

**Protocol:** Strict v3 Hunt (`serial execution`, `setup-inclusive cost ledger`, `interleaved warm median-of-5`, `strongest native baselines`, `zero synthetic weight proxies`).  
**Hardware:** Intel Core i7-12700K (12C/20T, AVX2/FMA/BMI2/F16C, `g++ 14.2.0 -O3 -march=native -fopenmp`) + AMD Radeon RX 6750 XT (`gfx1031`, 12.87 GB VRAM, PyTorch `2.14.0+rocm10.1.0`, ROCm 7.16 `hipcc`).  
**Real Models & Data:** `Qwen/Qwen2.5-1.5B-Instruct` (downloaded locally, 3.08 GB, `V=151,936`, `d=1,536`, `28L`), `Qwen3-0.6B-diffusion-mdlm-v0.1` (`bf16` weights + `tokenizer.json`, `V=151,670`), `SmolLM2-135M`, `Pythia-160m`; `wikitext-103-raw-v1` (disjoint `validation` cal / `test` eval), `openai/gsm8k`, `google-research-datasets/mbpp`.  
**Raw Data:** [h2_results.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/hunt/2026-12-29-local-llm-hunt/h2_results.json) | **Scripts:** `C:\Users\Het\.gemini\antigravity\scratch\local-llm-hunt-h2\`

---

## Survivors (3 / 15) — Ready for Human Pick → `/combine`

### 1. **`D2` — Exact `INT8`-Screened `lm_head` Residual Certificate (`Destroy`)**
- **Artifact & Oracle:** Real `Qwen2.5-1.5B-Instruct` FP16 `lm_head` (`151,936 × 1,536`, 466.7 MB, tied with `embed_tokens`) + 64 real WikiText-103/GSM8K hidden states on RX 6750 XT (`gfx1031`). **`0 / 64` greedy token mismatches** vs full FP16 `lm_head`.
- **Kernel & Mechanism:** [d2_hip_fast.hip](file:///C:/Users/Het/.gemini/antigravity/scratch/local-llm-hunt-h2/d2_hip_fast.hip) (ROCm 7.16 `hipcc --offload-arch=gfx1031`) — 2-stage `INT8` hidden-state split (`h = s1·h_q1 + s2·h_q2`) using native RDNA2 `__builtin_amdgcn_sdot4` over `1 B/weight` `Q_i8` + exact residual certificate `ub = z_hat + e_v‖h‖_2 + ‖w_v‖_2‖r_h‖_2`, followed by anchor `v*`, filter, and exact FP16 rescore.
- **Pruning Rate:** **`avg = 2.36`, `max = 7` survivors out of `151,936` (`0.00155%`)**; metadata adds only `+0.6 MB` (`s_v`, `e_v`) on top of `233 MB` `Q_i8`.
- **Interleaved Warm Median-of-5 (zero host syncs/tok, full pipeline incl. `prep_h`, anchor, filter, FP16 rescore):**
  - Peak native vectorized FP16 HIP GEMV (`376.4 GB/s`): **`1.2400 ms/tok`** (`[1.2380, 1.2410]`)
  - PyTorch `rocBLAS` FP16 `F.linear`: **`5.4594 ms/tok`** (`[5.4572, 5.4711]`)
  - **Hero `D2` (`d2_2stage_sdot4`):** **`0.6121 ms/tok`** (`[0.6120, 0.6123]`, `381.3 GB/s` effective)
  - **Speedup:** **`2.0259×` vs peak FP16 HIP GEMV** (zero interval overlap, `0.0003 ms` spread; passes `≥1.4×` cleanly!), **`8.9194×` vs PyTorch `rocBLAS`**.
- **Setup:** `128.0 ms` one-time offline `lm_head` quantization (PyTorch) — amortized over `< 210` decoded tokens.
- **Caveat for `/combine`:** Keeps `W` resident for the rare `2.36` FP16 row rescores (free on tied-embedding models like `Qwen2.5-1.5B-Instruct` & `Qwen3-0.6B`; `+234.6 MB` VRAM for `Q_i8 + s_v + e_v`). Also check `Q2`/`W4` residual-screened `lm_head` or batch `B>1` in `/combine`.

### 2. **`W3` — Raw-Byte Qwen3 BPE (`V=151,936`, C++/AVX2 20T) (`Wildcard`)**
- **Artifact & Oracle:** Real cached Qwen3 `tokenizer.json` (`151,387` merges, `V=151,670`) + real `wikitext-103-raw-v1` parquet (`31,235` lines, `14.40 MB`; `24,443` pure-ASCII lines without `<|`, `9.60 MB`). **`0` token mismatches across all `24,443` ASCII lines (`2,185,679` tokens verified** vs Rust `tokenizers 0.23.3`).
- **Kernel & Mechanism:** [w3_bench.cpp](file:///C:/Users/Het/.gemini/antigravity/scratch/local-llm-hunt-h2/w3_bench.cpp) — pre-inverted raw-byte `rank(u,v)` flat hash map + exact ASCII 2-byte-lookahead pre-tokenizer DFA + thread-local flat word cache + AVX2 `vpminud` heap-free min-rank merge (`L ≤ 32`, OpenMP 20T).
- **Setup & Warm Median-of-5 (confound-checked):**
  - Setup: **`19.53 ms`** vs Rust **`235.30 ms`** (**`12.0×` faster setup**)
  - Parallel Rust `tokenizers 0.23.3` (`TOKENIZERS_PARALLELISM=true`, ASCII): **`844.32 ms`** (`[779.6, 923.9]`, `11.4 MB/s`); NoNFC: `959.07 ms` (`10.0 MB/s`); 256-line big chunks: `1,000.07 ms` (`9.6 MB/s`); Rayon verified active (`1T=256.36 ms` vs `par=179.20 ms` = `1.43×` on val slice).
  - **Hero `W3` C++ AVX2 20T (ASCII):** warm **`9.41 ms`** (`[9.28, 9.61]`, **`1,020.4 MB/s`**, **`89.7×` faster vs parallel Rust**!); cold cache **`11.13 ms`** (`[10.94, 11.43]`, `862.3 MB/s`, **`75.8×` faster**!).
  - **Hybrid ALL 31,235 lines (`14.40 MB`, paying full Rust fallback on 21.7% non-ASCII lines):** **`1.61×` steady-state**, **`1.86×` setup-inclusive** (passes `≥1.50×`!).
- **Caveat for `/combine`:** Span-level UTF-8 fallback in C++ (instead of full-line Rust fallback) unlocks massive end-to-end throughput on mixed UTF-8 corpora too.

### 3. **`Q1` — Post-Quantization Schur-Product Activation Rescaling (`Invert`)**
- **Artifacts & Split:** Strictly disjoint `wikitext-103-raw-v1` `validation` (cal) / `test` (eval) on **both** `SmolLM2-135M` (30 `in_features % 128 == 0` layers, full-model PPL/KL) **and** `Qwen2.5-1.5B-Instruct` (35 projections across layers `0, 7, 14, 21, 27`, incl. **real Cholesky-inverse `GPTQ` baseline**).
- **Results (`0.00` extra weight bits, folded into input/RMSNorm scale):**
  - `SmolLM2-135M` `Q2` (`+QuaRot+AWQ`): MSE `15.39 → 9.26` (**`-39.81%`** vs base, **`-32.94%`** vs diag Bussgang `13.81`); PPL (FP32=`26.68`) `445.46 → 157.20` (**`-288.26 PPL`**; diag regressed to `581.32`). Setup: `451.1 ms`.
  - `SmolLM2-135M` `Q3` (`+QuaRot+AWQ`): MSE `2.74 → 1.91` (**`-30.50%`** vs base, **`-30.04%`** vs diag `2.73`); PPL `40.68 → 36.14` (**`-4.54 PPL`**). Setup: `270.5 ms`.
  - **`Qwen2.5-1.5B-Instruct` `Q2` (35L, vs real `GPTQ`!):** `RTN=0.1951`, `diag=0.1845`, `RTN+Schur=0.1292` (**`-33.76%`** vs RTN, **`-29.97%`** vs diag); **`GPTQ=0.0965`**, **`GPTQ+Schur=0.0913`** (**`-5.41%` additional gain at `0` extra weight bits**, passing `≥5%` even atop GPTQ!).
  - `Qwen2.5-1.5B-Instruct` `Q3` (35L): `RTN=0.0356 → RTN+Schur=0.0273` (`-23.44%`); `GPTQ=0.0156 → GPTQ+Schur=0.0155` (`-0.96%`).
- **Caveat for `/combine`:** `GPTQ` alone beats `RTN+Schur` (`0.0965 vs 0.1292`); `Q1` shines as a **zero-bit post-quant stacking step** atop `GPTQ` at `2 bpw` (or atop fast RTN/AWQ where GPTQ isn't run). Folding `β` in the QuaRot-rotated basis requires keeping `β` adjacent to the rotation step (zero extra weight bits).

---

## Autopsy Table — All Other 12 Cards (1-Line Verified Verdict)

| Card | Verdict | 1-Line Verified Autopsy (Real Artifact, Setup/Spread Included) |
|------|---------|------------------------------------------------------------------|
| **`W1`** (`BF16→FP16` Rebase `gfx1031`) | `RUNNER-UP / CUT` | Huge weight exactness (`751.6M` Qwen3-0.6B params: `113,830 → 21` inexact = `5,420×`, `0` overflows) and **`1.26×–4.27×` vs native `bf16`** (incl. online `x` rebase), **but** cut at ≤3 because PyTorch `F.linear(fp16,fp16)` truncates output to `fp16` (`max_err=7.5e-4..1.7e-3 > 1e-4`), large `s_w+s_x=25` overflows FP16 output to `inf`, and it trails native `fp16` (`0.60×–0.99×`). |
| **`Q2`** (Tail-Excess `Q2/Q3`) | `KILLED` | `Q2` cut MSE `-26.9%` vs asym32 / `-34.7%` vs sym16 (PPL `445→177`), **but** `Q3` **regressed `+19.9%` MSE** (`PPL 40.68→43.32`) and branchy C++ GEMV ran `15×` slower (`22.10 ms vs 1.48 ms`). |
| **`Q3`** (Mean-Stripped AC Quant) | `KILLED` | vs **Nagel 2019 DFQ bias**: `SmolLM2` `down_proj` only `-1.14%` (Q2) / `-0.40%` (Q3) and `Pythia-160m` `dense_4h_to_h` `-5.13%` / `-4.56%` (fails `≥8%`; ~90% of the 47% vs raw was textbook Nagel DFQ). |
| **`D1`** (Deflated-Residual Verify `lm_head`) | `KILLED` | `0/64` mismatches on `Qwen2.5-1.5B-Instruct` (`K=22→L=28`), **but** Cauchy-Schwarz bound left **`149,125 / 151,936 (98.15%)`** survivors → **`0.594×`** (`592.4 ms vs 351.6 ms`, setup `467.3 ms`). |
| **`D3`** (Dynamic-Union Draft `lm_head`) | `KILLED` | Draft head itself hit `35.23×` (`176.0 ms → 5.0 ms` / 32 calls), **but** on `Qwen2.5-1.5B-Instruct` (`K=14`), `hit(full_draft vs target) = 0.000` (half-depth self-speculation has 0% acceptance). |
| **`K1`** (Two-Stage `E8` KV) | `KILLED` | On `Qwen2.5-1.5B-Instruct` 3.2K passkey (FP16=`6/6`, KIVI-INT2=`0/6`, Had-INT2=`0/6`), `E8` hit **`3/6 (50% < 95%)`**, KL `7.145` (**`27×` worse** than `KIVI-INT2` `0.259`), pack `0.09×` vs KIVI, and 2× FP16 scales/block (`~6 bpd`). |
| **`K2`** (Esscher Cumulant Softmax) | `KILLED` | Real `Qwen2.5-1.5B-Instruct` 4K KV: `KIVI-INT2` KL went `0.2586 → 0.2626` (`-1.5%` worse); `Had-INT2` KL exploded `11.19 → 49.47` (`-342.3%` worse) — 2-bit residuals are non-Gaussian. |
| **`K3`** (Leaky `ΣΔ` V Diffusion) | `KILLED` | Real `Qwen2.5-1.5B-Instruct` 512-tok attention output MSE: `λ=0.5` only `-0.6%` to `-1.1%`, `λ=0.8` **regressed `+18.6%` to `+25.6%`** across KIVI2/Had2/Had4 (attention weights too spiky). |
| **`A1`** (BPE-Merge DAG Wave DP) | `KILLED` | `0` mismatches across `45.3M` `(q,t)` pairs (depth `10` waves, trie setup `55.0 ms`), **but** fails `≥2×` on 2/3 DFAs vs tuned byte-trie (`1T`: `1.38×, 0.67×, 1.10×`; `20T`: `2.45×, 1.30×, 1.16×`, `service_event` ranges overlap `6.68–6.75 ms`). |
| **`A2`** (Bellman Probe-Schedule DP) | `KILLED` | `0` mismatches on `SmolLM2-135M` + MBPP (`V=49,152`), **but** **slower than C++ full-mask scan** (`0.88×, 0.62×, 0.87×`) and loses to fixed `k=64` in Python on 2/3 constraints (`0.83×, 1.24×, 0.78×`; `cpp_vs_k64` `ident_ascii` ties inside spread `1.05×`). |
| **`A3`** (Prefix-Tree GRPO DP) | `KILLED` | Exact conservation (`path_err=0.0`, `sib_err=8.3e-17`, `unbr_err=0.0`), `gold_NLL` `2.57 → 2.43` vs flat `2.59`, **but** `SmolLM2-135M` GSM8K `acc=0.000` for all, `shared=2.5%`, Python DP `35×` slower (`450.9 ms vs 12.8 ms`), and the `438×` var drop is a scale confound (flat divides by `σ`, unnormalized tree puts `0` on unshared suffix). |
| **`W2`** (Wave32 Lossless `BF16` KV) | `KILLED` | Exact `0.00e+00` bit error in ROCm 7.16 HIP on `Qwen3-0.6B` `L14_K`, **but** **`ratio_with_eoff = 0.830×`** (fails `≤0.78×`; `L0_V = 0.787×` even without `eoff`). Initial `4.68×` HIP timing was discarded as uncoalesced baseline artifact (`raw_ms` hit only `25 GB/s`). |
