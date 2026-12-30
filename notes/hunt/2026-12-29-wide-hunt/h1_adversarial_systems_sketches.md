# Wide-Hunt H1 Draw #4 — Adversarial / DP

## Card 1 — Collision-Gated CUSUM Heavy-Hitters
- **Problem:** Under fixed memory, `SpaceSaving`/`CM-CU` keep stale keys after regime shifts; miss-rate resets wipe hot keys during unique scans.
- **Core Identity:** Couple mass conservation $\sum c_i+(k{+}1)G_t=N_t$ to Lorden's minimax stopping DP: $S_t=\max(0,\,S_{t-1}+\ln\frac{P(m_t,r_t|H_1)}{\max_{h\in H_0}P(m_t,r_t|h)})$, where $m_t$ is a table miss and $r_t$ is a miss-ring repeat. $H_0$=stationary$\cup$scan ($r_t{=}0$); $H_1$=shift. $S_t>\tau$ triggers geometric decay.
- **Nearest Textbook Move & Delta:** `HeavyKeeper`+`ADWIN`. Delta: composite-null $(m_t,r_t)$ LLR rejects distinct scans while reacting fast to shifts.
- **30s Kill Test:** C++ (`5M` ops,`<10s`), `8KB` matched (ring included). Regimes: Zipf(1.1), head-permutation shift, Zipf+50% scan, repeating-$k$ burst. Oracle: exact decayed map. Baselines: `SpaceSaving`, `CM-CU`, `HeavyKeeper`, miss-only-reset. Pass: `>=20%` top-$K$ F1 gain on worst regime, `<=5%` loss on Zipf.

## Card 2 — Cosh-Discrepancy KLL Compaction
- **Problem:** `KLL` random parity incurs $O(\sqrt{T})$ rank walk; alternating `0,1` parity drifts $O(T)$ on correlated bursts/ramps.
- **Core Identity:** Compacting $2m{\to}m$ sorted items with parity $\xi_t\in\{-1,+1\}$ adds exact error $\xi_t\Delta_{t,b}$ at bin $b$, $\Delta_{t,b}=c_{t,b}\bmod2$. For bias $D_b\leftarrow D_b+\xi_t\Delta_{t,b}$ and $\Phi(D)=\sum_b\cosh(\lambda D_b)$, exact gap $\Phi(D{+}\Delta)-\Phi(D{-}\Delta)=2\sinh\lambda\sum_b\Delta_{t,b}\sinh(\lambda D_b)$ gives $\mathbb{P}(\xi_t{=}+1)=\sigma(-\beta\sum_b\Delta_{t,b}\sinh(\lambda D_b))$ (and $\beta{\to}\infty$).
- **Nearest Textbook Move & Delta:** `KLL` (FOCS'16) + vector balancing. Delta: `int8` $D_b$ rides on level-$\ell{+}1$ keys, canceling odd-prefix drift.
- **30s Kill Test:** C++ (`5M` items,`<10s`), `4KB` matched ($D_b$ deducted). Regimes: Zipf(1.1), $\mathcal{N}(0,1){\to}\mathcal{N}(8,0.5)$ shift, Zipf+50% ascending scan, odd-cluster adversarial bursts. Oracle: `std::sort` exact rank. Baselines: `KLL-Random`, `KLL-Alternating`. Pass: `>=25%` lower worst-regime max error, `>=2x` vs alternating, `<=1.3x` time.

## Card 3 — Displacement-Risk Bellman Packet Scheduler
- **Problem:** On overloaded deadline-value links ($1|r_j,d_j,w_j|\sum w_jU_j$), `EDF` drops high-value traffic; `Greedy` and `Englert-Westermann` (`EW`,1.828-comp) use rigid constants that waste slack.
- **Core Identity:** Keep exact matroid basis $S_t^*$ (latest-slot DSU). For tight $e$ vs loose $h$ ($d_e{<}d_h,w_e{<}w_h$) and online loss probability $q_t(s)$ before slack $s=d{-}t$: $w_e+w_h(1{-}q_t(s_h))>w_h+w_e(1{-}q_t(s_e))\iff w_eq_t(s_e)>w_hq_t(s_h)$. Send $\arg\max_{j\in S_t^*}w_jq_t(d_j{-}t)$ (earliest-$d_j$ tiebreak), recovering `EDF`/`Greedy`/`EW` limits.
- **Nearest Textbook Move & Delta:** `Modified-Greedy`/`EW`. Delta: online hazard ratio $q_t(s_h)/q_t(s_e)$ replaces fixed $\alpha$.
- **30s Kill Test:** C++ (`5M` packets,`<10s`), $D_{\max}{=}64$. Regimes: Zipf-value overload($\rho{=}1.3$), slack/value shift, tight low-value flood, `Greedy`-killer. Oracle: exact offline DSU matroid optimum. Baselines: `EDF`, `Greedy`, `EDF-on-Basis`, `EW`(0.547,0.618). Pass: `>=3%` value gain over best fixed-$\alpha$ on `>=3/4` regimes, `<=1%` loss on killer.
