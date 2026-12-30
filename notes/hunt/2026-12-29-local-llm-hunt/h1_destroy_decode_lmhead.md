# H1 Draw #2 (`Destroy`) — Exact Lossless `lm_head` & Self-Speculative Decoding

## Card 1 — Deflated-Residual Verify `lm_head` Erasure
- **Problem:** Self-speculation on `V=151,936` (`Qwen2.5-1.5B-Instruct`, 467MB FP16) reads `lm_head` twice: draft `z_k=Wh_k`, verify `z_L=Wh_L`.
- **Core Identity:** Centering `W̃=W-1μᵀ` preserves `argmax`. With `α=(h_k·h_L)/‖h_k‖²`, `δ=h_L-αh_k`, orthonormal `U_r` (`d×r`), `δ_⊥=δ-U_rU_rᵀδ`: `z̃_L(v)≤αz̃_k(v)+(W̃U_r)(U_rᵀδ)_v+‖w_{⊥,v}‖₂‖δ_⊥‖₂`. Anchor one exact row `τ=w̃_{v*}·h_L`; discard below `τ`, evaluate survivors `S` in FP16.
- **Nearest Textbook Move & Delta:** Full `Wh_L` verify or lossy early-exit. Delta: exact subspace-deflated bound reusing `z_k` (`r=32`: ~10MB vs 467MB), lossless greedy.
- **30s Kill Test:** `Qwen2.5-1.5B-Instruct` FP16, 64 WikiText-2/GSM8K prompts, `K=22` (`U_32` disjoint). Oracle: 100% exact greedy match vs full `Wh_L`. Baseline: native `lm_head`. Pass: warm median-of-5 ≥1.5× faster, setup+gather included.

## Card 2 — Exact `INT8`-Screened `lm_head` Residual Certificate
- **Problem:** Greedy decode reads full `lm_head` (467MB FP16 / 934MB FP32 on `Qwen2.5-1.5B-Instruct`) despite wide top-1 margins.
- **Core Identity:** Split `w_v=s_vq_v+r_v` (per-row `INT8` `q_v`), precompute `e_v=‖r_v‖₂` (0.3MB; optional `g=128` groups). Exact bound: `|z_v-ẑ_v|≤e_v‖h‖₂`. Stream `W_hi`, anchor `z*=w_{v*}·h` (`v*=argmax ẑ`), score survivors `S={v:ẑ_v+e_v‖h‖₂≥z*}` in full precision.
- **Nearest Textbook Move & Delta:** Lossy `INT8` `lm_head`. Delta: exact residual-norm bound plus sparse fallback keeps 100% lossless greedy at 2×–4× less bandwidth.
- **30s Kill Test:** `Qwen2.5-1.5B-Instruct` FP16 GPU or `SmolLM2-135M` FP32 CPU, 64 WikiText-2/GSM8K tokens, fused `INT8` GEMV. Oracle: exact greedy match. Baseline: native `lm_head`. Pass: warm median-of-5 ≥1.4× faster (overhead included).

## Card 3 — Cache-Resident Dynamic-Union Draft `lm_head`
- **Problem:** Draft-free `K`-layer self-speculation runs full `V=151,936` `lm_head` per draft token (311MB on `Qwen3-0.6B`, 26% of weights).
- **Core Identity:** Full-`V` verify enforces exactness, so drafting only needs high acceptance. Draft on `S_draft=unique(context)∪top-m_static` (`m=2048–4096`, ~6–12MB, L3-resident; `q_draft=0` outside `S_draft`). Full-`V` verify keeps 100% lossless greedy/sampling (`max(0,p_L-q_draft)`).
- **Nearest Textbook Move & Delta:** `FR-Spec` (static top-32k, ~98MB) or `n-gram` lookup. Delta: >97% smaller union retains rare prompt/GSM8K tokens.
- **30s Kill Test:** `Qwen3-0.6B` FP16, 32 WikiText-2/GSM8K prompts (`K=L/2`, `γ=4`). Oracle: exact greedy match. Baselines: full-`V` `K`-layer self-spec & `n-gram` lookup. Pass: warm median-of-5 ≥1.3× faster (overhead included).
