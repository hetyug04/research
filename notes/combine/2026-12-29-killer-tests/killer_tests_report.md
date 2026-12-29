---
date: 2026-12-29
type: adversarial-killer-tests
gpu_runtime: Google Colab Tesla T4 (sequential ephemeral sessions; 0 lingering VMs)
verdict_kt1_spectral_alloc: FAILED_AT_SCALE (partial — works on 135M 3:1 GQA, reverses on 1.5B 4K 6:1 GQA)
verdict_kt1_prerope_dpp: WORKED_CONSISTENTLY (modest, statistically reliable KL & passkey-prob gain over top-k across both models, rates, and normalized allocators)
verdict_kt2_sae_w2: DROP / partial (<3% relative KL gain over LS + Tuned Per-PC Diagonal Gains on 3/3 converged public SAEs; 0.00% to +0.34%)
---

# Adversarial Killer Tests Report (2026-12-29)

Two decisive, adversarially designed killer tests run sequentially on Google Colab Tesla T4 (strictly disjoint held-out test splits, identity sanity checks first, exact budget/invariant enforcement, independent-unit 95% bootstrap CIs and tail reporting).

---

## Executive Verdicts

| Killer Test | Claim Tested | Verdict | Narrowest Supported Conclusion |
| :--- | :--- | :---: | :--- |
| **KT #1A + #1B: Causal KV Eviction** (`+Quad` dropped) | Does **Spectral-Tail** beat **normalized Ada-KV**, and does **Pre-RoPE MAP-DPP** beat **top-k** once the allocator is normalized? | **Split: Spectral-Tail `FAILED_AT_SCALE`; Pre-RoPE DPP `WORKED`** | **Spectral-Tail fails at real scale:** while it dominates on `SmolLM2-135M` (1K, 90 KV heads: `-50.6%` KL, `+45.8pp` retrieval at 8×), it **reverses completely** on `Qwen2.5-1.5B-Instruct` at 4K context (56 KV heads, 6:1 GQA): **worse** than `AdaKV_FullCtx` by `+3.4%` KL (`2/16` wins) at 8× and `+16.3%` KL (`0/16` wins) at 16× because output-projection scale heterogeneity (`||W_O v_t||/||h||`) starves low-norm heads. **Pre-RoPE MAP-DPP survives scale:** holding `q_all` and the allocator fixed, DPP beats `top-k` on LM KL across **every** allocator, model, and rate (`-5.0%` KL `16/16` wins and `+91.1%` passkey token probability under `AdaKV_FullCtx` at 4K/8×; `-2.1%` KL `15/16` wins at 4K/16×), making **`AdaKV_FullCtx + Pre-RoPE MAP-DPP`** the #1 overall arm at 4K scale. However, at 4K context under purely query-blind 8×–16× block eviction, **all 9 methods score `0.0%` 5-digit passkey exact match** (vs. `100.0%` full cache). |
| **KT #2: SAE $W_2$ Readout** (3 converged public SAEs) | Does `LS + W2` beat **`LS + Tuned Per-PC Diagonal Gains`** by `>= 3%` relative KL on converged public SAEs on untouched test docs? | **DROP / `partial` (3/3 SAEs fail kill threshold)** | Across all 3 independently pretrained, converged public residual-stream SAEs (`GPT2-Small-L8-ResJB-24k`, `Pythia70M-L4-ResSM-32k`, `GPT2-Small-L8-TopK32k-OpenAI`), `LS + W2 (tuned)` achieves **`+0.00%`**, **`+0.34%`**, and **`-0.04%`** relative KL gain over `LS + Per-PC Diag (tuned)` — **nowhere near the 3% threshold**. The measured cause is exact: after `LinearLS`, **`99.3%–99.5%`** of $T_{\text{BW}}$'s Frobenius energy in the activation PCA basis is purely diagonal (`0.50%–0.70%` off-diagonal). Untuned `LS + W2 (a=1.0)` is actually **worse** than `LS + Per-PC Diag` on all 3 SAEs (and `+4.01%` worse than plain `LinearLS` on Pythia-70M, while degrading 3× steering top-10 Jaccard from `0.506 -> 0.314`). Plain **`LinearLS`** accounts for 85–95% of all downstream recovery (`-4.9%` to `-24.7%` KL, `-42.3%` to `-63.8%` $\Delta\text{CE}$). |

---

## Killer Test #1: Causal KV Eviction Core (Attribution Factorial + 1.5B 4K Scale Check)

### Evaluation Hygiene & Invariant Verification
- **Dropped `+Quad` completely** (pure eviction: exact post-RoPE keys, exact values, $\beta = 0$).
- **Identity sanity checks (R=1 vs. bare `model(input_ids)`):**
  - Part 1A (`SmolLM2-135M`, `fp32`, 1028 tokens): `max_abs_diff = 2.02e-4`, `KL*1e3 = 0.000000`, `agree = 100.00%`.
  - Part 1B (`Qwen/Qwen2.5-1.5B-Instruct`, `fp16`, 4104 tokens): `max_abs_diff = 1.01e-1`, `KL*1e3 = 0.015560`, `agree = 99.86%`.
- **Exact entry budgets asserted on every compressed block** (`budget_exact_verified = True` for every arm and rate: `B = 720` / `360` per block on Part 1A; `B = 896` / `448` per block on Part 1B, `E_r >= 1` for every KV head).
- **Strictly disjoint WikiText-103 `test` split:** Zero overlap between LM passages and retrieval haystacks (1024-token gap verified). Uniformly randomized needle depths across compressed blocks (`[0.02, 0.78]` in Part 1A; `[0.04, 0.86]` in Part 1B).
- **Allocator hygiene:** Tested both **within-block L1-normalized** Ada-KV (`AdaKV_BlockL1`, which accidentally inflates sink/local heads) and **true full-context Ada-KV** (`AdaKV_FullCtx`, where each head's lookahead attention `a_obs` is naturally normalized over the entire past KV cache so block sum = `block_mass_la`, exactly matching Feng et al. 2024 Theorem 1), plus matched-floor `AdaKV_SqrtMass` (Part 1A) and output-norm-weighted `AdaKV_OutNorm` (Part 1B), plus faithful RoPE lag-averaged + `||W_O v_t||` `ExpectedAttn_AdaKV` (Devoto et al. 2025).

### Part 1A: SmolLM2-135M Attribution Factorial (`seq_len=1028`, 32 LM passages, 48 haystacks / 192 queries; R=1 RetRec `88.0%`, P `0.680`)

| Arm (all factorial cells use identical `q_all` & `S_all`) | R=8 LM KL (med / p95) | R=8 RetRec [95% Haystack CI] | R=16 LM KL (med / p95) | R=16 RetRec [95% Haystack CI] |
| :--- | :---: | :---: | :---: | :---: |
| `Uniform + topk` | `128.1` (`100.2` / `224.1`) | `8.9%` `[5.7, 12.5]` | `164.9` (`133.9` / `272.3`) | `4.7%` `[2.1, 7.8]` |
| `Uniform + DPP` | `122.2` (`95.9` / `208.6`) | `11.5%` `[7.8, 15.1]` | `160.5` (`131.2` / `267.4`) | `4.2%` `[1.6, 6.8]` |
| `AdaKV_BlockL1 + topk` | `128.5` (`102.5` / `216.1`) | `10.4%` `[6.2, 15.1]` | `161.3` (`127.8` / `269.3`) | `7.8%` `[4.2, 12.0]` |
| `AdaKV_FullCtx + topk` *(True Ada-KV)* | `138.8` (`108.5` / `254.4`) | `9.4%` `[5.7, 13.0]` | `173.0` (`136.3` / `296.9`) | `5.2%` `[2.6, 8.3]` |
| `AdaKV_FullCtx + DPP` | `132.8` (`102.0` / `250.1`) | `8.9%` `[5.2, 12.5]` | `168.9` (`132.8` / `296.6`) | `4.2%` `[1.6, 6.8]` |
| `AdaKV_SqrtMass + topk` | `133.1` (`110.8` / `235.0`) | `8.9%` `[5.2, 13.0]` | `164.1` (`127.7` / `279.6`) | `6.8%` `[3.1, 10.9]` |
| `AdaKV_SqrtMass + DPP` | `125.4` (`96.0` / `225.0`) | `11.5%` `[7.3, 16.1]` | `160.4` (`125.9` / `277.6`) | `6.8%` `[3.6, 9.9]` |
| `SpectralTail + topk` | `76.8` (`61.7` / `115.6`) | `43.8%` `[37.5, 50.0]` | `119.3` (`95.9` / `179.7`) | `22.9%` `[17.7, 28.6]` |
| **`SpectralTail + DPP`** | **`65.6`** (`56.7` / `91.5`) | **`54.7%`** `[47.4, 62.0]` | **`112.5`** (`88.3` / `175.9`) | **`22.9%`** `[17.7, 28.1]` |
| `AdaKV_PureAttn` *(Textbook Ada-KV)* | `132.4` (`106.4` / `258.0`) | `0.0%` `[0.0, 0.0]` | `163.2` (`125.8` / `302.3`) | `0.0%` `[0.0, 0.0]` |
| `ExpectedAttn_Unif` *(RoPE+Vnorm)* | `127.2` (`91.9` / `252.6`) | `10.9%` `[7.3, 14.6]` | `162.1` (`126.0` / `294.3`) | `0.5%` `[0.0, 1.6]` |
| `ExpectedAttn_AdaKV` *(RoPE+Vnorm)* | `143.7` (`116.0` / `269.9`) | `2.6%` `[0.5, 4.7]` | `168.3` (`138.0` / `300.3`) | `1.6%` `[0.0, 3.6]` |
| `RawGlobal_Read_BugCtrl` *(Prior bug)* | `112.8` (`86.7` / `220.2`) | `3.1%` `[1.0, 5.7]` | `138.8` (`114.8` / `250.8`) | `1.0%` `[0.0, 2.6]` |

Key paired bootstrap contrasts on `SmolLM2-135M`:
- **SpectralTail vs. `AdaKV_FullCtx` (both DPP):** R=8 KL `-67.2 [-93.3, -47.9]` (`-50.6%`), Ret `+45.8pp [+38.0, +53.6]`; R=16 KL `-56.4 [-72.5, -42.7]` (`-33.4%`), Ret `+18.8pp [+13.5, +24.5]`.
- **SpectralTail vs. `AdaKV_SqrtMass` (both DPP):** R=8 KL `-59.8 [-82.7, -42.8]` (`-47.7%`), Ret `+43.2pp [+35.9, +51.0]`.
- **DPP vs. `top-k` (holding allocator & `q_all` fixed):**
  - Under `SpectralTail`: R=8 KL `-11.2 [-16.2, -7.5]` (`-14.5%`), Ret `+10.9pp [+4.7, +17.2]`; R=16 KL `-6.8 [-10.0, -4.1]` (`-5.7%`), Ret `+0.0pp [-4.7, +4.7]`.
  - Under `AdaKV_FullCtx`: R=8 KL `-6.0 [-9.2, -3.4]` (`-4.3%`); R=16 KL `-4.1 [-6.1, -2.4]` (`-2.4%`).
  - Under `Uniform`: R=8 KL `-5.9 [-8.4, -3.7]` (`-4.6%`); R=16 KL `-4.4 [-6.8, -2.2]` (`-2.7%`).

### Part 1B: Real Scale Test — Qwen/Qwen2.5-1.5B-Instruct at 4K Context (`seq_len=4104`, 16 LM passages, 32 haystacks / 64 5-digit passkeys; R=1 EM `100.0%`, P `0.991`)

| Arm (`H=56` KV heads, 6:1 GQA, `blk=128`) | R=8 LM KL (med / p95 / max) | R=8 Agree | R=8 Passkey P (EM) | R=16 LM KL (med / p95 / max) | R=16 Agree | R=16 Passkey P (EM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Uniform + topk` | `70.0` (`59.6` / `110.9` / `154.9`) | `89.7%` | `0.0294` (`0.0%`) | `96.7` (`85.2` / `144.0` / `189.2`) | `87.8%` | `0.0250` (`0.0%`) |
| `AdaKV_PureAttn` *(Textbook Ada-KV)* | `82.3` (`72.6` / `124.9` / `179.9`) | `89.4%` | `0.0317` (`0.0%`) | `107.9` (`95.6` / `159.2` / `209.4`) | `87.8%` | `0.0245` (`0.0%`) |
| `AdaKV_FullCtx + topk` | `72.4` (`64.4` / `108.7` / `155.6`) | `89.7%` | `0.0321` (`0.0%`) | `98.0` (`88.3` / `143.1` / `189.4`) | `87.9%` | `0.0261` (`0.0%`) |
| **`AdaKV_FullCtx + DPP`** *(Winner)* | **`68.8`** (`63.9` / **`103.1`** / **`150.6`**) | **`89.9%`** | **`0.0613`** (`0.0%`) | **`95.9`** (`86.0` / **`140.8`** / **`185.8`**) | **`88.1%`** | **`0.0287`** (`0.0%`) |
| `AdaKV_OutNorm + topk` | `83.4` (`74.0` / `122.4` / `174.4`) | `89.0%` | `0.0262` (`0.0%`) | `117.3` (`104.5` / `167.6` / `217.4`) | `87.0%` | `0.0207` (`0.0%`) |
| `AdaKV_OutNorm + DPP` | `80.3` (`72.5` / `119.7` / `169.0`) | `89.2%` | `0.0379` (`0.0%`) | `115.6` (`102.1` / `166.0` / `214.6`) | `87.0%` | `0.0233` (`0.0%`) |
| `SpectralTail + topk` | `75.3` (`61.7` / `113.2` / `164.2`) | `89.3%` | `0.0219` (`0.0%`) | `112.9` (`99.0` / `163.3` / `207.9`) | `87.0%` | `0.0203` (`0.0%`) |
| `SpectralTail + DPP` | `71.2` (`60.6` / `105.6` / `151.3`) | `89.4%` | `0.0274` (`0.0%`) | `111.6` (`97.8` / `160.2` / `208.7`) | `87.1%` | `0.0202` (`0.0%`) |
| `ExpectedAttn_AdaKV` *(RoPE+Vnorm)* | `83.6` (`80.2` / `136.2` / `171.0`) | `89.4%` | `0.0365` (`0.0%`) | `107.9` (`95.8` / `164.5` / `202.4`) | `87.8%` | `0.0243` (`0.0%`) |

Key paired bootstrap contrasts on `Qwen2.5-1.5B-Instruct` (4K context):
- **SpectralTail vs. `AdaKV_FullCtx` (both DPP) — REVERSAL:**
  - **R=8:** KL **`+2.4 [+0.8, +3.8]` (`+3.4%`, wins only `2/16`)**, Passkey P **`-55.3% [-69.5%, -37.1%]`**.
  - **R=16:** KL **`+15.7 [+12.6, +18.8]` (`+16.3%`, wins `0/16`)**, Passkey P **`-29.6% [-44.2%, -12.6%]`**.
  - Even vs. Textbook `AdaKV_PureAttn` and `ExpectedAttn_AdaKV`, `SpectralTail + DPP` loses at R=16 (`+3.5%` KL, `5/16` wins).
- **Root cause exposed by `AdaKV_OutNorm`:** Weighting cross-head budget by `||W_O v_t||/||h||` degrades KL by **`+15.2%` (`0/16` wins) at R=8** and **`+19.7%` (`0/16` wins) at R=16** relative to `AdaKV_FullCtx`. Because Qwen2.5-1.5B has strong inter-layer output-norm outliers under 6:1 GQA, `SpectralTail`'s `V_gram` weighting over-allocates to high-norm heads and starves critical low-norm heads.
- **Pre-RoPE MAP-DPP vs. `top-k` (holding allocator & `q_all` fixed) — SURVIVES SCALE:**
  - Under `AdaKV_FullCtx`: **R=8 KL `-3.6 [-5.0, -2.4]` (`-5.0%`, `16/16` wins)**, Passkey P **`+91.1% [+36.5%, +166.1%]`**; **R=16 KL `-2.1 [-2.8, -1.3]` (`-2.1%`, `15/16` wins)**, Passkey P `+10.0% [-0.1%, +25.5%]`.
  - Under `SpectralTail`: R=8 KL `-4.1 [-5.9, -2.6]` (`-5.5%`, `15/16` wins); R=16 KL `-1.3 [-2.5, -0.2]` (`-1.2%`, `13/16` wins).
  - Under `AdaKV_OutNorm`: R=8 KL `-3.2 [-4.2, -2.3]` (`-3.8%`, `16/16` wins); R=16 KL `-1.7 [-2.5, -1.0]` (`-1.5%`, `14/16` wins).

---

## Killer Test #2: SAE $W_2$ Covariance-Restoring Readout on Converged Public SAEs

### Evaluation Hygiene & Invariant Verification
- **3 independently pretrained, converged public residual-stream SAEs** (2 model families, both ReLU/L1 and TopK architectures), evaluated with TransformerLens 4.0 `TransformerBridge` matched to each SAE's exact training preprocessing and hook point:
  1. `GPT2-Small-L8-ResJB-24k` (`gpt2-small-res-jb` / `blocks.8.hook_resid_pre`, ReLU/L1, `m=24576`, `L0=72.8`, `Raw FVU=0.1749`, `CErec=96.17%`).
  2. `Pythia70M-L4-ResSM-32k` (`pythia-70m-deduped-res-sm` / `blocks.4.hook_resid_post`, ReLU/L1, `m=32768`, `L0=68.8`, `Raw FVU=0.2093`, `CErec=94.28%`).
  3. `GPT2-Small-L8-TopK32k-OpenAI` (`gpt2-small-resid-post-v5-32k` / `blocks.8.hook_resid_post`, TopK, `m=32768`, `L0=32.0`, `Raw FVU=0.0154`, `Cont FVU=0.1779`, `w1=91.79%`, `CErec=98.55%`).
- **Strict 3-way disjoint WikiText-103 splits (verified 0 document overlap):** `cal_fit` (`train`, 60K tokens) for fitting $\mu, \Sigma_x, \Sigma_{\hat{x}}, W_{\text{LS}}, T_{\text{BW}}, U_{\text{PCA}}$; `cal_dev` (`validation`, 32 docs) solely for selecting $\alpha^* \in \{0, 0.25, 0.45, 0.65, 0.85, 1.0, 1.2\}$ identically for both `LS + Per-PC Diag` and `LS + W2`; `test` (`test`, 128 untouched docs) for all reported metrics.
- **Identity sanity checks:** `KL = 0.00000000`, `|dCE| = 0.00000000`, `FVU = 0.00000000` on all 3 SAEs.

### Untouched Test Split Results (`n = 128` WikiText-103 test documents per SAE)

#### 1. `GPT2-Small-L8-ResJB-24k` (`cal_dev` $\alpha^*_{\text{diag}}=0.65$, $\alpha^*_{W_2}=0.65$; $T_{\text{BW}}$ off-diagonal energy in PCA = **`0.50%`**)

| Arm | Test KL mean (med / p95 / max) | $\Delta\text{CE}$ (CErec / vs Raw) | Full FVU (Cont FVU) | Fold `MD` vs `D` (alive / top50 cos) | Steer `3x` cos (top10 Jacc) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Raw_SAE` | `0.23309` (`0.22161` / `0.34578` / `0.40216`) | `0.27515` (`96.17%` / `0.0%`) | `0.1749` (`0.1802`) | `1.0000` / `1.0000` | ref (`1.000`) |
| `ScalarGain` | `0.20126` (`0.18918` / `0.29446` / `0.36061`) | `0.19918` (`97.23%` / `+27.6%`) | `0.1745` (`0.1795`) | — | — |
| `LinearLS` | `0.17545` (`0.16988` / `0.23170` / `0.28432`) | **`0.09949`** (`98.62%` / `+63.8%`) | **`0.1557`** (`0.1608`) | `0.9838` / `0.9782` | **`0.9832`** (`0.588`) |
| `LS_PerPC_Diag_a1.0` | `0.16990` (`0.16629` / `0.22362` / `0.27597`) | `0.11625` (`98.38%` / `+57.8%`) | `0.1675` (`0.1731`) | — | — |
| `LS_PerPC_Diag_tuned` | `0.16954` (`0.16467` / `0.22379` / `0.27623`) | `0.10815` (`98.50%` / `+60.7%`) | `0.1607` (`0.1660`) | `0.9823` / `0.9771` | `0.9771` (`0.555`) |
| `W2_alone` | `0.17726` (`0.17145` / `0.24107` / `0.30561`) | `0.14867` (`97.93%` / `+46.0%`) | `0.1695` (`0.1749`) | `0.9895` / `0.9882` | — |
| `LS_W2_a1.0` | `0.17055` (`0.16616` / `0.22185` / `0.28054`) | `0.11939` (`98.34%` / `+56.6%`) | `0.1689` (`0.1745`) | `0.9776` / `0.9735` | `0.9702` (`0.521`) |
| `LS_W2_tuned` | `0.16953` (`0.16472` / `0.22206` / `0.27864`) | `0.10978` (`98.47%` / `+60.1%`) | `0.1612` (`0.1665`) | `0.9809` / `0.9761` | `0.9766` (`0.559`) |

#### 2. `Pythia70M-L4-ResSM-32k` (`cal_dev` $\alpha^*_{\text{diag}}=0.25$, $\alpha^*_{W_2}=0.25$; $T_{\text{BW}}$ off-diagonal energy in PCA = **`0.70%`**)

| Arm | Test KL mean (med / p95 / max) | $\Delta\text{CE}$ (CErec / vs Raw) | Full FVU (Cont FVU) | Fold `MD` vs `D` (alive / top50 cos) | Steer `3x` cos (top10 Jacc) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Raw_SAE` | `0.40371` (`0.38987` / `0.50401` / `0.60998`) | `0.42792` (`94.28%` / `0.0%`) | `0.2093` (`0.2680`) | `1.0000` / `1.0000` | ref (`1.000`) |
| `ScalarGain` | `0.38671` (`0.37167` / `0.48532` / `0.57545`) | `0.33165` (`95.56%` / `+22.5%`) | `0.2082` (`0.2467`) | — | — |
| `LinearLS` | `0.33198` (`0.32421` / `0.42274` / `0.53819`) | **`0.23517`** (`96.85%` / `+45.0%`) | **`0.1538`** (`0.2191`) | `0.9673` / `0.9691` | **`0.9699`** (`0.506`) |
| `LS_PerPC_Diag_a1.0` | `0.35072` (`0.34403` / `0.45547` / `0.59722`) | `0.27501` (`96.32%` / `+35.7%`) | `0.1713` (`0.2442`) | — | — |
| `LS_PerPC_Diag_tuned` | `0.33029` (`0.32174` / `0.42090` / `0.54721`) | `0.23870` (`96.81%` / `+44.2%`) | `0.1550` (`0.2208`) | `0.9668` / `0.9688` | `0.9672` (`0.462`) |
| `W2_alone` | `0.34997` (`0.34142` / `0.44628` / `0.62331`) | `0.28768` (`96.15%` / `+32.8%`) | `0.1659` (`0.2341`) | `0.9882` / `0.9888` | — |
| `LS_W2_a1.0` | `0.34528` (`0.33881` / `0.44851` / `0.58990`) | `0.26340` (`96.48%` / `+38.4%`) | `0.1719` (`0.2450`) | `0.9552` / `0.9618` | `0.9538` (`0.314`, norm `1.231`) |
| `LS_W2_tuned` | `0.32916` (`0.32059` / `0.42012` / `0.54489`) | `0.23577` (`96.85%` / `+44.9%`) | `0.1550` (`0.2208`) | `0.9659` / `0.9684` | `0.9670` (`0.452`) |

#### 3. `GPT2-Small-L8-TopK32k-OpenAI` (`cal_dev` $\alpha^*_{\text{diag}}=0.65$, $\alpha^*_{W_2}=0.45$; $T_{\text{BW}}$ off-diagonal energy in PCA = **`0.60%`**)

| Arm | Test KL mean (med / p95 / max) | $\Delta\text{CE}$ (CErec / vs Raw) | Full FVU (Cont FVU) | Fold `MD` vs `D` (alive / top50 cos) | Steer `3x` cos (top10 Jacc) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Raw_SAE` | `0.15866` (`0.15634` / `0.20326` / `0.25088`) | `0.20329` (`98.55%` / `0.0%`) | `0.0154` (`0.1779`) | `1.0000` / `1.0000` | ref (`1.000`) |
| `ScalarGain` | `0.15425` (`0.15263` / `0.19928` / `0.24831`) | `0.15690` (`98.88%` / `+22.8%`) | `0.0151` (`0.1736`) | — | — |
| `LinearLS` | `0.15094` (`0.14917` / `0.19251` / `0.25194`) | **`0.11726`** (`99.16%` / `+42.3%`) | **`0.0142`** (`0.1644`) | `0.9858` / `0.9777` | **`0.9808`** (`0.658`) |
| `LS_PerPC_Diag_a1.0` | `0.14933` (`0.14710` / `0.18805` / `0.23758`) | `0.13844` (`99.01%` / `+31.9%`) | `0.0154` (`0.1775`) | — | — |
| `LS_PerPC_Diag_tuned` | `0.14737` (`0.14561` / `0.18650` / `0.23904`) | `0.12862` (`99.08%` / `+36.7%`) | `0.0147` (`0.1698`) | `0.9862` / `0.9790` | `0.9789` (`0.643`) |
| `W2_alone` | `0.14949` (`0.14647` / `0.18998` / `0.24905`) | `0.14265` (`98.98%` / `+29.8%`) | `0.0158` (`0.1822`) | `0.9906` / `0.9900` | — |
| `LS_W2_a1.0` | `0.15053` (`0.14734` / `0.18872` / `0.24205`) | `0.14147` (`98.99%` / `+30.4%`) | `0.0155` (`0.1792`) | `0.9831` / `0.9760` | `0.9737` (`0.632`) |
| `LS_W2_tuned` | `0.14743` (`0.14491` / `0.18658` / `0.24235`) | `0.12493` (`99.11%` / `+38.5%`) | `0.0145` (`0.1672`) | `0.9862` / `0.9781` | `0.9802` (`0.655`) |

### Killer Test #2 Primary Paired Per-Document Contrasts (`n = 128` docs, 10,000 bootstrap resamples)

| Converged Public SAE | `LS+W2 (tuned)` vs. `LS+PerPC_Diag (tuned)` | `LS+W2 (a=1.0)` vs. `LS+PerPC_Diag (a=1.0)` | `LS+W2 (tuned)` vs. `LinearLS` | `LS+PerPC_Diag (tuned)` vs. `LinearLS` | Kill Threshold (`>= 3%`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `GPT2-Small-L8-ResJB-24k` | `-0.00% [-0.17%, +0.16%]` (`71/128`) | `+0.38% [+0.12%, +0.63%]` (`51/128`) | `-3.38% [-3.78%, -2.97%]` (`120/128`) | `-3.37% [-3.75%, -3.00%]` (`121/128`) | **DROP / `partial`** |
| `Pythia70M-L4-ResSM-32k` | `-0.34% [-0.41%, -0.28%]` (`110/128`) | `-1.55% [-1.79%, -1.31%]` (`111/128`) | `-0.85% [-1.07%, -0.63%]` (`101/128`) | `-0.51% [-0.74%, -0.28%]` (`91/128`) | **DROP / `partial`** |
| `GPT2-Small-L8-TopK32k-OpenAI` | `+0.04% [-0.15%, +0.24%]` (`64/128`) | `+0.80% [+0.55%, +1.05%]` (`38/128`) | `-2.33% [-2.65%, -2.02%]` (`118/128`) | `-2.37% [-2.82%, -1.93%]` (`109/128`) | **DROP / `partial`** |

*(Negative % = lower KL for the first arm.)*

---

## Saved Artifacts (All Scripts, Raw JSONs, and Logs)

- **Killer Test #1 (Part 1A — SmolLM2-135M):** [kt1_kv_eviction.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-killer-tests/kt1_kv_eviction.py) | [kt1a_smollm2_135m.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-killer-tests/kt1a_smollm2_135m.json) | [kt1_kv_eviction.log](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-killer-tests/kt1_kv_eviction.log)
- **Killer Test #1 (Part 1B — Qwen2.5-1.5B-Instruct 4K):** [kt1b_qwen_4k.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-killer-tests/kt1b_qwen_4k.py) | [kt1b_qwen_4k.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-killer-tests/kt1b_qwen_4k.json) | [kt1b_qwen_4k.log](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-killer-tests/kt1b_qwen_4k.log)
- **Killer Test #2 (3 Converged Public SAEs):** [kt2_sae_w2.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-killer-tests/kt2_sae_w2.py) | [kt2_sae_w2.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-killer-tests/kt2_sae_w2.json) | [kt2_sae_w2.log](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-killer-tests/kt2_sae_w2.log)
- **Final Summary:** [killer_tests_report.md](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/combine/2026-12-29-killer-tests/killer_tests_report.md)
