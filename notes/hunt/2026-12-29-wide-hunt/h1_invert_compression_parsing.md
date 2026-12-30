# Wide-Hunt H1 Draw #1 — `Invert` (Compression / Bitpacking / Parsing)

Target: i7-12700K (AVX2, BMI2 `PDEP`/`PEXT`, F16C). Oracles: 0 mismatches.

## Card 1: Zero-LUT `PEXT`/`PDEP` Multi-Varint LEB128 Decoder

**Problem:** Mixed 1..8-byte `uint64` LEB128 stalls on continuation branches; `MaskedVByte` targets 32-bit ints using L1 LUTs plus shift-masking.
**Core Identity:** Load 8 bytes `w`; `payload=_pext_u64(w,0x7F7F7F7F7F7F7F7FULL)`. Invert `msb=_pext_u64(w,0x8080808080808080ULL)` to `term=(~msb)&0xFF`; `e=_pdep_u64(term,0x0081020408102040ULL)`. Popping `t_k=_blsi_u64(e)` gives `seg_0=t_0^(t_0-1)`, `seg_k=(t_k-t_{k-1})<<1`; `val_k=_pext_u64(payload,seg_k)` extracts each varint (no `tzcnt`/shifts/LUT). Advance `64-_lzcnt_u64(term)` bytes (`term==0`: scalar 9–10B fallback).
**Nearest Textbook Move & Delta:** Single-varint `PEXT` and `MaskedVByte`. Delta: zero-LUT multi-varint slicing via prefix-difference masks on 7-bit-strided terminators.
**30s Kill Test:** 1M `research-vault` `.md`/`.py`/`.json` offset deltas + mixed 1..8B Zipf `uint64`. Oracle: round-trip exact. Baselines: unrolled LEB128 (`uint64`), `MaskedVByte` (`uint32`). Pass: ≥1.3× GB/s vs `MaskedVByte` (`uint32`) or ≥2.0× vs unrolled LEB128 (`uint64`).

## Card 2: Sentinel-Escape AVX2-BP128

**Problem:** Skewed `uint32` blocks (1–3% outliers) inflate `SIMD-BP128` width across 128 lanes; `FastPFOR`/`NewPFD` add `pos[]` metadata and a second scatter-patch pass.
**Core Identity:** For `1<=b<=31`, reserve `s=(1u<<b)-1` as escape. Pack `x<s` directly; encode `x>=s` as `s` plus post-block `r=x-s`. AVX2 unpacks 8 lanes, tests `m=movemask_ps(cmpeq_epi32(v,set1(s)))`; cold path `if(m)` writes `s+*exc++` before storing. Zero `pos[]`, zero second pass.
**Nearest Textbook Move & Delta:** Zukowski `PFOR` (serial linked-list) and `FastPFOR` (`pos[]` + second pass). Delta: max-code sentinel fuses recovery into single-pass AVX2 decode.
**30s Kill Test:** 1M `uint32` deltas (`research-vault` offsets; `data.npz` raw-bit deltas). Oracle: exact. Baselines: `SIMD-BP128`, `StreamVByte`, `FastPFOR`. Pass: ≥1.25× `FastPFOR` GB/s at ≤bits/int, or ≥5% fewer bits/int at ≥1× GB/s.

## Card 3: Rare-Bit-Fault `PEXT`/`PDEP` Float32 Packing

**Problem:** `Chimp128`/`Gorilla` strip contiguous zeros serially; `ByteStreamSplit+LZ4` misses non-contiguous invariant bits and fragments on outliers.
**Core Identity:** Per 128 `float32` bit-patterns `x_i`, compute bit-`k` popcount `c_k`, anchor `a` (`c_k>64`), `f_k=min(c_k,128-c_k)`. Partition bits: constant (`f_k=0`), rare `R` (`0<f_k<=T`), dense `m'` (`f_k>T`). Store `a,m',R`, `_pext_u32(x_i^a,m')`, and sparse `(idx,(x_idx^a)&R)`. Decode: `out[i]=a^_pdep_u32(p_i,m')`, then XOR patches. Disjointness guarantees bit-exactness (`-0.0`,`NaN`).
**Nearest Textbook Move & Delta:** `Chimp128` and `ByteStreamSplit+LZ4`. Delta: hardware `PEXT`/`PDEP` strips arbitrary bit positions; `R` isolates rare signs/zeros/outliers from `m'`.
**30s Kill Test:** First 2M `float32`s of `notes/combine/2026-12-28-bregman-v2/data.npz` (`train`) + `fp16`-exact telemetry (1% `fp32` outliers). Oracle: `memcmp==0`. Baselines: `Chimp128`, `ByteStreamSplit+LZ4-fast`. Pass: ≥2.5× `Chimp128` GB/s at ≤bits/float, or beat `ByteStreamSplit+LZ4-fast` on both.
