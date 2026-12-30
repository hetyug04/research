# Local-LLM Wide-Hunt H1 — Draw #5 (`Wildcard`)

## Card 1 — Lossless BF16→FP16 Rebase (`gfx1031`)
**Problem:** RDNA2 (`gfx1031`) lacks packed `bf16` FMAs, emulating `Qwen3-0.6B`/`SmolLM2-135M`.
**Core Identity:** `bf16` (1s/8e/7m) is a strict significand subset of `fp16` (1s/5e/10m): finite `bf16` with exponent in `[-17,15]` embeds in `fp16` with 0 rounding bits lost. Scaling a tile by `2^s` shifts its window bit-exact into `[-17,15]`; outliers take a sparse FP32 residual.
**Nearest Textbook Move & Delta:** Naive `.to(fp16)` overflows/flushes. Delta: `2^s` rebase + sparse residual (`0` conversion ULPs) unlocks native `v_dot2_f32_f16`.
**Kill Test:** `Qwen3-0.6B` `model.safetensors` projections + `wikitext` on `gfx1031` (`torch 2.14+rocm10.1.0`/`hipcc`). Oracle: `<=1e-4` vs FP32-accumulated BF16. Baseline: native `bf16` `F.linear`/HIP GEMM, warm median-of-5 incl. rebase. Pass: `>=1.25×` speedup.

## Card 2 — Wave32 Lossless BF16 KV Packing
**Problem:** Long-context `bf16` KV decode on 12 GB `gfx1031` is bandwidth-bound (~432 GB/s).
**Core Identity:** Per 32-token, 1-channel `bf16` tile, `s|m` fits verbatim in 1 byte while exponents `e_t` cluster around `e_0`. The map `(sm,e_t)↔(sm,e_0,2b δ∈{0..3},32b esc_mask,k escapes)` is bijective (`45+k` vs `64` B; 0/1b modes: `37+k`/`41+k` B), fixed-stride, append-only.
**Nearest Textbook Move & Delta:** DFloat11 uses Huffman tables, gap arrays, and bitstreams on static weights. Delta: zero LUTs, O(1) wave32 register decode (4 ALU ops).
**Kill Test:** `Qwen3-0.6B` `bf16` KV (`28L×8KV×128, S=2048..8192`) on `wikitext` (`hipcc`/`torch`). Oracle: `0` bit mismatches + `<=1e-4` attention error. Baseline: raw `bf16` SDPA, warm median-of-5 incl. pack. Pass: `<=0.78×` bytes, `>=1.10×` faster decode.

## Card 3 — Raw-Byte Qwen3 BPE (`V=151,936`)
**Problem:** Qwen3 `tokenizer.json` CPU encoding hits `fancy_regex` backtracking, `ByteLevel` UTF-8 doubling, and heap merges.
**Core Identity:** `ByteLevel` bijects bytes `0..255` to GPT-2 codepoints; pre-inverting yields an isomorphic raw-byte `rank(u,v)`. On ASCII (`b<0x80`), Qwen3's `Split` regex equals a 256-entry, 2-byte-lookahead DFA (exact fallback for `b>=0x80`/`<|`). For uncached `L<=32`, AVX2 `vpminud` finds the exact min-rank merge heap-free.
**Nearest Textbook Move & Delta:** Rust `tokenizers 0.23.3` (`encode_batch`+LRU) and `tiktoken`. Delta: zero `ByteLevel` remap, no regex VM, flat cache + AVX2 rank-min (20T).
**Kill Test:** Qwen3 `tokenizer.json` + `wikitext` parquet (`g++ -O3 -mavx2 -fopenmp`). Oracle: `0` mismatches vs `tokenizers.Tokenizer.from_file`. Baseline: `tokenizers 0.23.3` `encode_batch`, warm median-of-5 incl. setup. Pass: `>=1.50×` throughput.
