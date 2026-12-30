# Wide-Hunt H1 Draw #5 — Wildcard (Open Cross-Domain Hard-Oracle)

## Card 1 — Byte-Rotated `v_dot4` M31 DFT / RS Encoding (`gfx1031`)
- **Problem:** Exact Mersenne-31 ($M_{31}=2^{31}-1$) Reed-Solomon encoding / radix-64 DFT: $y_{b,i}=\sum_{t=0}^{K-1}a_{b,t}w_{i,t}\bmod M_{31}$ ($B=16384$, $K=64$, $M=256$) on RX 6750 XT (`gfx1031`).
- **Core Identity:** Since $2^{31}\equiv 1\pmod{M_{31}}$, $2^{8j}w\equiv\operatorname{rotl}_{31}(w,8j)=\sum_{m=0}^3 d_{j,m}2^{8m}$. Byte-transposing $W_m=(d_{0,m},\dots,d_{3,m})$ yields $\sum_t a_t w_t\equiv\sum_m 2^{8m}\sum_t \operatorname{dot4}(a_t,W_{t,m})$, accumulating $\le 16512$ terms in four 32-bit `v_dot4_u32_u8` registers (zero unpack/carry/mid-fold).
- **Nearest Textbook Move & Delta:** Standard M31 kernels use quarter-rate `v_mul_lo/hi_u32` or `u24` splits (7–10 ops/term); this uses 4 full-rate ops/term plus one 32-bit fold.
- **30s Executable Kill Test:** HIP ($B=16384,K=64,M=256$, random $<M_{31}$). Oracle: CPU `uint64_t` exact (0 errors). Baseline: fastest of `mul_lo/hi_u32` and 2-limb `mul_u32_u24`. Pass: `>=1.5x`.

## Card 2 — Exact LZ4 Multi-Pattern Search (`i7-12700K`)
- **Problem:** Exact $K=64$ literal search (len 8–24; count+offset hash) on repetitive LZ4 logs (64 MB) on i7-12700K.
- **Core Identity:** For LZ4 match `(off,L)` copying `src=pos-off`, $m=\max|P_k|$: if `off>=L` and $L\ge 2m-1$, interior `[0,L-m]` matches `[src,src+L-m]` bit-identically; if `off<L`, output has period `off` (determined by `off+m-1` bytes). One 8 KB L1 bitmap `hit[pos&65535]` tracks finalized starts.
- **Nearest Textbook Move & Delta:** LZgrep keeps DFA tables or LZ77 trees; an 8 KB bitmap+period collapse runs unmodified LZ4, boundary-only scan.
- **30s Executable Kill Test:** 64 MB JSON/log (8–15x LZ4), $K=64$, C++20/AVX2. Oracle: decode+scalar AC (0 errors). Baseline: L2-streaming LZ4+AC/Teddy. Pass: `>=2.0x`.

## Card 3 — Quantile `32Y⊕32Z` 3D AABB Bitmask (`i7-12700K`)
- **Problem:** Exact all-pairs 3D AABB overlap ($N=10^5$ clustered multi-scale boxes, ~5–20 overlaps/box) on i7-12700K.
- **Core Identity:** For monotonic maps $q_y,q_z:\mathbb{R}\to\{0..31\}$ (32 empirical quantiles/axis), overlap implies $(q_y(I_y)\cap q_y(J_y)\ne\emptyset)\land(q_z(I_z)\cap q_z(J_z)\ne\emptyset)$. Packing `m_y=(uint32_t)((2ULL<<q(y1))-(1ULL<<q(y0)))` and `m_z` into `uint64_t` gives $32^2=1024$ adaptive cells (vs 64 for $4^3$), zero false negatives.
- **Nearest Textbook Move & Delta:** Fixed $4^3$ masks collapse on clusters; float-SOA SAP reads 16 B/box, 4 compares. Quantile `uint64_t` filters 4 boxes in 3 AVX2 ops (8 B/box), exact-checking survivors.
- **30s Executable Kill Test:** $N=10^5$ boxes (90% clustered, 10% wide), C++20/AVX2. Oracle: SAP count + XOR hash (0 errors). Baseline: fastest of AVX2 SAP, grid, BVH. Pass: `>=1.5x`.
