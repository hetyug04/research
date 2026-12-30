# Wide-Hunt H1 Draw #2 (`Destroy`) — Exact Graphs & SAT

## Card 1: Watch-Free 3-SAT BCP

- **Problem:** Exact 3-SAT BCP (i7-12700K AVX2) stalls on 2WL chasing, watch splicing, and clause-arena misses.
- **Core Identity:** Store 3 bits/clause in 256-clause blocks: `sat` and 2-bit falsified count `(s1,s0)` (deduped; binary init `s0=1`, no overflow). Setting `l` true: `sat|=pos[l]; c=s0&neg[l]; s0^=neg[l]; s1^=c`. Conflict: `~sat&s1&s0`; unit: `~sat&s1&~s0`. Read clause literals only on unit bits; backtrack restores `(sat,s1,s0)` snapshots.
- **Nearest Textbook Move & Delta:** 2WL with blockers; bit-parallel DPLL. Delta: overflow-free 3-bit AVX2 machine erases watch lists, mutation, and non-unit arena reads.
- **30s Kill Test:** 100 random 3-SAT (`n=150..250, m/n=4.26`) + 20 grid 3-coloring (`m≤4096`). Oracle/baseline: tuned C++ 2WL (blockers, inline binary); 0 errors. Pass: ≥1.5× faster both.

## Card 2: Queue-Free Exact Weighted APSP

- **Problem:** Integer-weight APSP/Wiener/diameter (`w∈[1,W]`, 20T) stalls on `V` Dijkstra heaps and `dist` arrays.
- **Core Identity:** Pack `K=64` sources/word in `seen[V]` and `ring[W+1][V]` (seed `ring[0][s_b]|=1ULL<<b`). At `d`, `act=ring[d%(W+1)][v]&~seen[v]` is the exact shortest-path arrival set (`w≥1` guarantees finality). Do `seen[v]|=act`, clear slot, add `d·popcnt(act)`, push `ring[(d+w)%(W+1)][u]|=act` for `(v,u,w)` if `act≠0`; stop past `max_d`.
- **Nearest Textbook Move & Delta:** MS-BFS (Then 2014) + Dial (1969). Delta: exact `w∈[1,W]` bit-parallel ring erases `K` heaps, `K×V` distances, and relax branches.
- **30s Kill Test:** `w∈[1,16]` Wiener+diameter on `64²/100²` grids and BA (`V=4096/8192, m=5V`). Oracle/baseline: 20T C++ 4-ary Dijkstra & Dial; 0 errors. Pass: ≥1.5× faster both.

## Card 3: Stack-Free Exact K4 Counting

- **Problem:** Exact K4 counting (20T) stalls in `kClist` recursion, `label[V]` updates, and inner `x`-intersections.
- **Core Identity:** Degree-orient `G→G⁺` (sorted). Per `u` (`d=d⁺(u)`), build upper-triangular `d×⌈d/64⌉` bit-matrix `adj` by 2-pointer merge of `N⁺(u),N⁺(v)`—zero `V`-sized arrays. Per `i`, word `b`, set `w=adj[i][b]`; while `w`: `j=64b+ctz(w); w&=w-1`; add `popcnt(w&adj[j][b])` plus words `c>b`. Each K4 `(u,u_i,u_j,u_x)` (`i<j<x`) counts once.
- **Nearest Textbook Move & Delta:** `kClist` (Danisch 2018) / bit-parallel ego clique. Delta: erases recursion, `label[V]`, `pos[V]`, and `x`-loop into L1 `popcnt`.
- **30s Kill Test:** King's 8-neighbor grids (`128²/256²`) + BA (`V=20k/100k, m=8V`). Oracle/baseline: 20T C++ `kClist`; 0 errors. Pass: ≥1.5× faster both.
