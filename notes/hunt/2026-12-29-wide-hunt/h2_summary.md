# Wide-Hunt Step H2 — Executed Leaderboard & Verified Autopsy

- **Hardware:** Intel Core i7-12700K (12C/20T, AVX2/FMA/BMI2/F16C) + AMD Radeon RX 6750 XT (`gfx1031`, 12 GB, ROCm/HIPRTC)
- **Toolchain:** `g++ 14.2.0 -O3 -march=native -fopenmp`, Python 3.13 (`numpy 2.2.3`, `scipy 1.16.3`)
- **Mode:** Strictly serial execution, exact oracles, strongest native baselines. All raw metrics in [h2_results.json](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/hunt/2026-12-29-wide-hunt/h2_results.json).

## Top 3 Survivors (Pick 1 for `/combine`)

| Rank | Card | Exactness | Measured Gap vs Strongest Native Baseline |
| :---: | :--- | :--- | :--- |
| **1** | **`P2` — Click Restoration × RS Syndrome Lift** | Noiseless `rel_err=2.00e-14` (`+253.92 dB`); `-80 dB` `16/16` hits, `rel_err=1.13e-4` (`+58.90 dB`) | **Noiseless:** `0.372 ms` = **`84.1×`** vs `FFT_OMP` (`31.28 ms`), **`15.9×`** & `+225.3 dB` vs `L1_ADMM` (`5.93 ms`). **`-80 dB`:** `1.889 ms` = **`15.3×`** vs `FFT_OMP` (`28.82 ms`, `59.89 dB`), **`3.04×`** & `+22.3 dB` vs `L1_ADMM` (`5.74 ms`, `36.56 dB`). |
| **2** | **`I3` — Rare-Bit-Fault `PEXT`/`PDEP` Float32 Packing** | `memcmp == 0` across all 22M floats tested | **`data.npz` 2M (L3):** `21.59 GB/s @ 3.084 b/f` (`98.4%` of `memcpy`!) = **`8.50×`** faster & `-69.5%` bits vs `Chimp128` (`2.55 GB/s @ 10.12 b/f`), **`5.34×`** faster & `-4.7%` bits vs chunked `BSS+LZ4` (`4.04 GB/s @ 3.24 b/f`). **`fp16` 16M (cold DRAM):** `7.30 GB/s @ 20.26 b/f` = **`2.24×`** faster & `-0.7%` bits vs `BSS+LZ4` (`3.26 GB/s @ 20.40 b/f`). *(Caveat: on byte-aligned `bf16` & full-entropy `N(0,1)`, `BSS+LZ4` saves 6–8% bits while `I3` stays 1.57–1.74× faster.)* |
| **3** | **`P1` — Helmholtz PDE × Scattering Cayley Transform** | `relres = 3.48e-9` (`<= 1e-8`) | **`128×128` high-contrast (`n∈[1,4]+0.05i`):** `Cayley GMRES(30)` (`465` it, `1619.2 ms`) = **`2.45×`** faster (`2.28×` fewer iters) than best swept `SL GMRES(30)` (`beta_n02=5.0`, `1060` it, `3959.3 ms`); **`2.62×`** vs `SL` at exact same `ε=0.70·max|V|`. `BiCGSTAB+Jacobi` stalled (`2.25e-2`); `CBS` diverged (`max|V−iε|/ε=1.36>1`). *(Caveat: 2D `spsolve` LU is `325.4 ms`; Cayley targets matrix-free 3D.)* |

## Near-Threshold Runner-Ups (Did Not Make Top 3)
- **`P3` — 3D Winding Number × $\widetilde{U(1)}$ Covering Group:** `max |Δw| = 4.43e-14` (`32×` tighter than `AVX2` minimax-`atan2` `1.43e-12`); `1.75×` 1T / `1.79×` MT closed (`131k`), `1.61×` 1T / `2.10×` MT open (`109.6k`) vs `AVX2` minimax-`atan2` (`11.8×–21.1×` vs scalar `std::atan2`). Razor-edge on the `1.8×` pass bar.
- **`W1` — Byte-Rotated `v_dot4` M31 GEMM (`gfx1031`):** `diff_4M = 0` across all 4,194,304 outputs (including `M31−1, 0, 1` edges!); `0.2615 ms` (+`0.0023 ms` pack) vs strongest native `mul_lohi_chunk4` (`0.3746 ms`) = **`1.433×`** (`2.07×` vs `mul_lohi`, `5.54×` vs `mul24`). Real ISA win, just under `1.5×`.
- **`W2` — Exact LZ4 Multi-Pattern Search:** `err=0`; sparse `15.28×` grep (`500` hits): `26.32 ms` = `6.39×` vs `decode+AC`, **`1.975×`** vs `decode+2B-LUT` (barely under `2.0×`); drops to `1.345×` vs `decode+AC` on dense `37.4×` (`5.03M` hits).

## Verified Autopsy (`KILLED`)
- **`I1` (Zero-LUT `PEXT`/`PDEP` LEB128):** `err=0`; `2.35×` vs unrolled on mixed 1–8B Zipf `u64`, but loses `0.593×` on 1-byte `vault_offsets` and ties `mvb32` (`1.044×`) on `zipf_u32`.
- **`I2` (Sentinel-Escape AVX2-BP128):** `err=0`; branch mispredicts drop throughput to `0.274×–0.403×` vs `FastPFOR` (`+70.5%` bits on `data.npz` xor deltas).
- **`G1` (Watch-Free 3-SAT BCP):** Block-scan overhead yields `0.363×` vs tuned 2WL on `grid_3col_20` (`err=0`) and `0.872×` on `random_3sat_100` (`errs=100` prop-order divergence).
- **`G2` (Queue-Free Weighted APSP `w∈[1,16]`):** `err=0`; huge **`4.23×`** win over Dial on low-diameter BA (`D=36..38`), but fails high-diameter grids (`0.755×` / `0.657×` vs Dial) because it scans `V` every distance step.
- **`G3` (Stack-Free Exact K4 Counting):** `err=0` (`K4=16129` on `128²`, `65025` on `256²`); slower than `kClist` on 3/4 graphs (`0.600×–0.891×`) and `1.494×` on `king_256²`.
- **`S1` (Collision-Gated CUSUM Heavy-Hitters):** Loses `-13%` to `HeavyKeeper` on `Zipf+50%Scan` (`0.734` vs `0.844`); `RepeatingK_Burst` relative gain (`0.156` vs `0.094`) sits on weak absolute F1.
- **`S2` (Cosh-Discrepancy KLL):** Worse max error than `KLL-Random` on all 4 regimes (`0.718×–0.981×`); `0.996×–1.083×` vs `KLL-Alternating`.
- **`S3` (Displacement-Risk Bellman Scheduler):** Loses to best fixed baseline on all 4 regimes (`-1.23%`, `-2.19%`, `-0.003%`, `-2.56%`).
- **`W3` (Quantile `32Y⊕32Z` AABB Bitmask):** `err=0` (`297,138` overlaps), but `0.304×` vs `AVX2_SAP` (`92.27 ms` vs `28.00 ms`; beats BVH `108.2 ms` & Grid `128.7 ms`).

## Runnable Code
- [bench_invert.cpp](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/hunt/2026-12-29-wide-hunt/bench_invert.cpp) & [verify_i3.cpp](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/hunt/2026-12-29-wide-hunt/verify_i3.cpp)
- [bench_destroy.cpp](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/hunt/2026-12-29-wide-hunt/bench_destroy.cpp)
- [bench_transplant_py.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/hunt/2026-12-29-wide-hunt/bench_transplant_py.py), [verify_p1_p2.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/hunt/2026-12-29-wide-hunt/verify_p1_p2.py), & [bench_winding.cpp](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/hunt/2026-12-29-wide-hunt/bench_winding.cpp)
- [bench_adversarial.cpp](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/hunt/2026-12-29-wide-hunt/bench_adversarial.cpp)
- [bench_wildcard_hip.py](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/hunt/2026-12-29-wide-hunt/bench_wildcard_hip.py), [bench_wildcard_cpu.cpp](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/hunt/2026-12-29-wide-hunt/bench_wildcard_cpu.cpp), & [verify_w2.cpp](file:///C:/Users/Het/.gemini/antigravity/scratch/research-vault/notes/hunt/2026-12-29-wide-hunt/verify_w2.cpp)
