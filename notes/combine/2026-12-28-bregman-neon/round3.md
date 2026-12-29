### Analysis of Round 2 Ablations & Break-Point Checks

1. **What worked (and beat Simple Fix C cleanly on both budgets):**
   - **Scout 2a — Top-$r$ Finite-$\beta$ Soft Bregman e-means (`beta=12, r=16, m_in=20, m_p=15`):** dropped Val KL from Simple Fix C's `2.71955` ($T=3$) / `2.72127` ($T=5$) to **`2.67133 ± 0.00180`** (`-0.0482`) and **`2.68071 ± 0.00213`** (`-0.0406`), while keeping the exact paper random distinct row initialization and reducing revivals from `528` to **`0.0`**. It also solved the severe partition skew automatically (`k_eff` rose from `164 → 233.6` on train and `141 → 198.7` on val; clusters $\le 25$ fell from `122 → 28`; max cluster size fell from `559 → 106`).
   - **Break-point confirmation (Rose DA):** Annealing to a **hard** last pass (`2a-ablate`, `2.70255` / `2.70233`) lost `0.022–0.031` nats versus keeping **finite-$\beta$ soft finalization** (`2.67133` / `2.68071`), confirming that finite-$\beta$ local document pooling is the key variance-reduction mechanism.
   - **Scout 0d/0e — 2-Level Hierarchical Centroid-Graph Backoff (HPYP-inspired):** post-hoc alone beat Simple Fix C by `-0.021` (`2.69879` / `2.69958`), and in-loop reached `2.68750` / `2.69243`, proving that borrowing from KL-nearest sibling clusters outperforms shrinking straight to the flat global mean $\mu$.
   - **Enabling Combination — Combo A (Top-$r$ Soft e-means + Post-hoc Hier-Graph Backoff):** compounded both gains to **`2.65852 ± 0.00166`** ($T=3$) and **`2.65990 ± 0.00119`** ($T=5$) — **`-0.1678` / `-0.1754` below Paper Baseline** and **`-0.0610` / `-0.0614` below Simple Fix C** — using the exact paper random init and strictly $\le T$ nominal passes.

2. **What failed (and is dropped):**
   - **Scout 1 (Online OT & Full-Pass Double-Bounded OT):** online dual ascent destabilized e-means (`2.7259–3.0651`), and full-pass DB-OT added `0.000` nats (`2.7731` vs `2.7734`) once $b_j$ was removed for unbiased `min_j KL` evaluation — confirming the small-cluster vs. Val KL correlation was not fixed by forced mass floors.
   - **Scout 0c (PYP scalar diversity $\gamma_g(T_g)$):** hurt slightly (`2.7207` vs `2.7196`).
   - **Scout 0a/0b ($p_{\text{cont}}$ & Continuous MKN):** small `-0.005` standalone gain; we will check whether $p_{\text{cont}}$ adds anything on top of Combo A's global level.
   - **Scout 2c (PDDP Divisive Init):** worse than random distinct row init (`2.6832` vs `2.6713` at $T=3$; `2.6864` vs `2.6807` at $T=5$). Keeping random init is both simpler and stronger.

### Decision: One Focused Validation Refinement Before Freezing for Test

We should run **one fast (~55s) validation refinement script** (strictly `train`/`val`, seeds `0..2`, no test access) before freezing hyperparameters for the 10-seed held-out test run, because Round 2 left four decisive questions open on Combo A:
1. **Component necessity:** Does Soft e-means still need `inloop_m` at all (`inloop_m=0` vs `10, 20, 30`)?
2. **Temperature & decoupling:** `Combo A` hit the edge of our coarse grid (`beta=12`, `m_loc=30, m_glob=10`); we should map `beta` (`8..20`), decoupled `beta_train -> beta_last`, and the post-hoc Hier-Graph parameters (`m_loc, m_glob, tau, top_q`, weighted vs unweighted neighbors, arithmetic vs geometric pooling, optional $p_{\text{cont}}$ mix) to find a **single clean hyperparameter set shared across $T=3$ and $T=5$**.
3. **Compute efficiency (`r` ablation):** Check `r in {4, 8, 16, 32}` with wall-clock timing against Paper Baseline hard e-means.
4. **Post-Combo A residual diagnostic:** Verify what residual remains after Combo A before locking everything for final 10-seed test evaluation.

```python
import time
import numpy as np
from scipy import sparse

from base import (
    EPS_LOG,
    kl_phi,
    kl_dual_params,
    evaluate_kl,
    emeans_scaling_laws,
    make_rngs,
    init_distinct_rows,
    bregman_emeans,
    shrink_centroids_eb,
    decompose_kl_residuals,
)
from round2 import (
    top_r_soft_cluster_sums,
    compute_cluster_docfreq,
    compute_continuation_prior,
    shrink_centroids_hierarchical_graph,
)


def soft_bregman_emeans(
    X: np.ndarray,
    k: int,
    T: float,
    seed: int,
    is_simplex: bool,
    prior_mean: np.ndarray,
    inloop_m: float = 15.0,
    beta_train: float = 12.0,
    beta_last: float = None,
    soft_r: int = 16,
):
    """
    Clean Top-r Finite-Beta Soft Bregman e-means (exact paper random init,
    epoch shuffling, partial-batch dropping, scaling laws, separate revival RNG).
    Optionally decouples last-pass pooling temperature beta_last from beta_train.
    """
    if beta_last is None:
        beta_last = beta_train

    n, d = X.shape
    B, alpha0, M, bpe = emeans_scaling_laws(n, k, T)
    rng_init, rng_batch, rng_rev = make_rngs(seed)

    C = init_distinct_rows(X, k, rng_init)
    N = np.full(k, 1e-10, dtype=np.float64)
    S = N[:, None] * C

    N_last = np.zeros(k, dtype=np.float64)
    S_last = np.zeros((k, d), dtype=np.float64)
    last_pass_start = M - bpe

    delta = 2.0 ** -7
    signs = np.where((np.arange(d) % 2) == 0, 1.0, -1.0)
    revivals = 0
    perm = None
    batch_in_epoch = 0

    for t in range(M):
        if batch_in_epoch == 0:
            perm = rng_batch.permutation(n)
        start = batch_in_epoch * B
        idx = perm[start : start + B]
        batch_in_epoch = (batch_in_epoch + 1) % bpe
        X_b = X[idx]

        if inloop_m > 0.0:
            n_est = N * bpe
            w = n_est / (n_est + inloop_m)
            C_assign = w[:, None] * C + (1.0 - w)[:, None] * prior_mean[None, :]
        else:
            C_assign = C

        theta, b = kl_dual_params(C_assign)
        scores = X_b @ theta.T
        scores += b[None, :]

        beta_cur = beta_last if t >= last_pass_start else beta_train
        n_j, s_j = top_r_soft_cluster_sums(X_b, scores, beta=beta_cur, r=soft_r)

        alpha = alpha0 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * t / M)))
        N = (1.0 - alpha) * N + alpha * n_j
        S = (1.0 - alpha) * S + alpha * s_j
        pos = N > 0.0
        C[pos] = S[pos] / N[pos, None]

        if t >= last_pass_start:
            N_last += n_j
            S_last += s_j

        if (t + 1) % 5 == 0:
            N_bar = float(np.mean(N))
            dead = np.where(N < 0.1 * N_bar)[0]
            if dead.size > 0:
                for j in dead:
                    weights = np.where(N >= 0.1 * N_bar, N, 0.0)
                    w_sum = float(np.sum(weights))
                    if w_sum <= 0.0:
                        weights = np.maximum(N, 0.0)
                        w_sum = float(np.sum(weights))
                    donor = int(rng_rev.choice(k, p=weights / w_sum)) if w_sum > 0 else int(rng_rev.integers(0, k))
                    c_d = C[donor].copy()
                    c_d_new = np.maximum(c_d * (1.0 + delta * signs), 1e-12)
                    c_j_new = np.maximum(c_d * (1.0 - delta * signs), 1e-12)
                    if is_simplex:
                        c_d_new /= np.sum(c_d_new)
                        c_j_new /= np.sum(c_j_new)
                    half_N = 0.5 * N[donor]
                    N[donor] = half_N
                    S[donor] = half_N * c_d_new
                    C[donor] = c_d_new
                    N[j] = half_N
                    S[j] = half_N * c_j_new
                    C[j] = c_j_new
                    N_last[j] = 0.0
                    S_last[j] = 0.0
                    revivals += 1

    C_final = C.copy()
    has_last = N_last > 0.0
    C_final[has_last] = S_last[has_last] / N_last[has_last, None]
    return {
        "C_final": C_final,
        "C_ema": C,
        "N_last": N_last,
        "N_ema": N * bpe,
        "revivals": revivals,
        "epochs_used": (M * B) / n,
    }


def hier_graph_shrink_variant(
    C_raw: np.ndarray,
    counts: np.ndarray,
    mu_global: np.ndarray,
    m_loc: float,
    m_glob: float,
    tau: float = 6.0,
    top_q: int = 16,
    weight_by_count: bool = True,
    use_sym_kl: bool = False,
    geometric_loc: bool = False,
    n_steps: int = 1,
) -> np.ndarray:
    """Variant-rich 2-level centroid-graph shrinkage for clean ablation."""
    k, d = C_raw.shape
    C_cur = C_raw.copy()
    for step in range(n_steps):
        C_ref = shrink_centroids_eb(C_cur, counts, mu_global, max(m_glob * 0.5, 5.0))
        c_phi = kl_phi(C_ref)
        th, b = kl_dual_params(C_ref)
        D_kl = np.maximum(c_phi[:, None] - (C_ref @ th.T + b[None, :]), 0.0)
        if use_sym_kl:
            D_kl = 0.5 * (D_kl + D_kl.T)
        np.fill_diagonal(D_kl, np.inf)

        q = min(top_q, k - 1)
        nn_idx = np.argpartition(D_kl, q, axis=1)[:, :q]
        row_idx = np.arange(k)[:, None]
        nn_d = D_kl[row_idx, nn_idx]

        logits = -tau * nn_d
        if weight_by_count:
            logits = logits + np.log(np.maximum(counts[nn_idx], 1.0))
        logits -= np.max(logits, axis=1, keepdims=True)
        W = np.exp(logits)
        W /= np.sum(W, axis=1, keepdims=True)

        if geometric_loc:
            log_C = np.log(np.maximum(C_cur, EPS_LOG))
            mu_loc = np.exp(np.einsum("ij,ijd->id", W, log_C[nn_idx]))
            mu_loc /= np.sum(mu_loc, axis=1, keepdims=True)
        else:
            mu_loc = np.einsum("ij,ijd->id", W, C_cur[nn_idx])

        denom = np.maximum(counts + m_loc + m_glob, 1e-12)
        C_cur = (
            counts[:, None] * C_cur
            + m_loc * mu_loc
            + m_glob * mu_global[None, :]
        ) / denom[:, None]
    return C_cur


def eval_Cs(X_train, X_val, x_phi_tr, x_phi_va, Cs):
    trs = [evaluate_kl(X_train, C, x_phi_tr)[0] for C in Cs]
    vas = [evaluate_kl(X_val, C, x_phi_va)[0] for C in Cs]
    return float(np.mean(trs)), float(np.mean(vas)), float(np.std(vas))


def main():
    t0 = time.time()
    data = np.load("data.npz")
    X_train = np.asarray(data["train"], dtype=np.float64)
    X_val = np.asarray(data["val"], dtype=np.float64)
    is_simplex = bool(np.allclose(np.sum(X_train, axis=1), 1.0, atol=1e-4))
    x_phi_tr = kl_phi(X_train)
    x_phi_va = kl_phi(X_val)
    mu_train = np.mean(X_train, axis=0)
    k = 256
    seeds = [0, 1, 2]

    # Store best runs per T for unified cross-budget selection
    saved_configs = {3: {}, 5: {}}

    for T in [3, 5]:
        print(f"\n========================================================================")
        print(f"ROUND 3 FOCUSED VALIDATION REFINEMENT — BUDGET T={T} (seeds={seeds})")
        print(f"========================================================================")

        # ---------------------------------------------------------------------
        # Block 1: Ablate inloop_m (is inloop_m needed inside Soft e-means?)
        # ---------------------------------------------------------------------
        print("\n--- Block 1: In-loop EB necessity inside Soft e-means (beta=12, r=16) ---")
        for m_in in [0.0, 5.0, 10.0, 20.0, 30.0]:
            runs = [
                soft_bregman_emeans(
                    X_train, k, T, s, is_simplex, mu_train,
                    inloop_m=m_in, beta_train=12.0, beta_last=12.0, soft_r=16,
                )
                for s in seeds
            ]
            Cs_eb = [shrink_centroids_eb(r["C_final"], r["N_last"], mu_train, 15.0) for r in runs]
            Cs_hg = [
                shrink_centroids_hierarchical_graph(r["C_final"], r["N_last"], mu_train, m_loc=30.0, m_glob=10.0, tau=6.0)
                for r in runs
            ]
            tr_eb, va_eb, std_eb = eval_Cs(X_train, X_val, x_phi_tr, x_phi_va, Cs_eb)
            tr_hg, va_hg, std_hg = eval_Cs(X_train, X_val, x_phi_tr, x_phi_va, Cs_hg)
            revs = np.mean([r["revivals"] for r in runs])
            print(
                f"  m_in={m_in:4.1f} (revs={revs:4.1f}) | "
                f"+EB(15): Val={va_eb:.5f}+/-{std_eb:.5f} | "
                f"+HG(30,10,6): Tr={tr_hg:.5f}, Val={va_hg:.5f}+/-{std_hg:.5f}"
            )
            saved_configs[T][f"min{int(m_in)}_b12_12"] = runs

        # ---------------------------------------------------------------------
        # Block 2: Temperature beta sweep & beta_train -> beta_last decoupling
        # ---------------------------------------------------------------------
        print("\n--- Block 2: Temperature beta & decoupling (m_in=10, r=16) ---")
        beta_pairs = [
            (8.0, 8.0),
            (10.0, 10.0),
            (14.0, 14.0),
            (18.0, 18.0),
            (16.0, 8.0),
            (16.0, 10.0),
            (20.0, 10.0),
            (25.0, 10.0),
            (12.0, 8.0),
        ]
        for b_tr, b_la in beta_pairs:
            runs = [
                soft_bregman_emeans(
                    X_train, k, T, s, is_simplex, mu_train,
                    inloop_m=10.0, beta_train=b_tr, beta_last=b_la, soft_r=16,
                )
                for s in seeds
            ]
            Cs_raw = [r["C_final"] for r in runs]
            Cs_eb = [shrink_centroids_eb(r["C_final"], r["N_last"], mu_train, 10.0) for r in runs]
            Cs_hg = [
                shrink_centroids_hierarchical_graph(r["C_final"], r["N_last"], mu_train, m_loc=25.0, m_glob=8.0, tau=6.0)
                for r in runs
            ]
            _, va_raw, _ = eval_Cs(X_train, X_val, x_phi_tr, x_phi_va, Cs_raw)
            _, va_eb, _ = eval_Cs(X_train, X_val, x_phi_tr, x_phi_va, Cs_eb)
            tr_hg, va_hg, std_hg = eval_Cs(X_train, X_val, x_phi_tr, x_phi_va, Cs_hg)
            print(
                f"  beta=({b_tr:4.1f}->{b_la:4.1f}) | "
                f"Raw={va_raw:.5f} | +EB(10)={va_eb:.5f} | "
                f"+HG(25,8,6): Tr={tr_hg:.5f}, Val={va_hg:.5f}+/-{std_hg:.5f}"
            )
            saved_configs[T][f"min10_b{int(b_tr)}_{int(b_la)}"] = runs

        # ---------------------------------------------------------------------
        # Block 3: Sparsity r ablation & exact wall-clock timing vs Baseline
        # ---------------------------------------------------------------------
        print("\n--- Block 3: Sparsity r & wall-clock speed vs Baseline (beta=14->10, m_in=10) ---")
        tb = time.time()
        for s in seeds:
            bregman_emeans(X_train, k, T, s, is_simplex)
        t_base = (time.time() - tb) / len(seeds)
        print(f"  Baseline Hard e-means:           time={t_base:.3f}s/run (1.00x)")

        for r_val in [4, 8, 16, 32]:
            ts = time.time()
            runs_r = [
                soft_bregman_emeans(
                    X_train, k, T, s, is_simplex, mu_train,
                    inloop_m=10.0, beta_train=16.0, beta_last=10.0, soft_r=r_val,
                )
                for s in seeds
            ]
            t_r = (time.time() - ts) / len(seeds)
            Cs_hg = [
                shrink_centroids_hierarchical_graph(r["C_final"], r["N_last"], mu_train, m_loc=25.0, m_glob=8.0, tau=6.0)
                for r in runs_r
            ]
            tr_hg, va_hg, std_hg = eval_Cs(X_train, X_val, x_phi_tr, x_phi_va, Cs_hg)
            print(
                f"  Soft e-means r={r_val:2d} + HG(25,8,6): "
                f"time={t_r:.3f}s/run ({t_r/t_base:.2f}x) | Tr={tr_hg:.5f} | Val={va_hg:.5f}+/-{std_hg:.5f}"
            )
            if r_val == 8:
                saved_configs[T]["min10_b16_10_r8"] = runs_r

        # ---------------------------------------------------------------------
        # Block 4: Post-hoc Hier-Graph structure & parameter grid (ZERO extra passes)
        # ---------------------------------------------------------------------
        print("\n--- Block 4: Post-hoc Hier-Graph grid on top configs ---")
        # Pick top 3 saved runs by quick HG score
        ranked = []
        for name, runs in saved_configs[T].items():
            Cs = [
                shrink_centroids_hierarchical_graph(r["C_final"], r["N_last"], mu_train, m_loc=25.0, m_glob=8.0, tau=6.0)
                for r in runs
            ]
            _, va, _ = eval_Cs(X_train, X_val, x_phi_tr, x_phi_va, Cs)
            ranked.append((va, name, runs))
        ranked.sort(key=lambda x: x[0])
        top_name, top_runs = ranked[0][1], ranked[0][2]
        print(f"  Best base run for Block 4 sweep: {top_name} (quick Val={ranked[0][0]:.5f})")

        # Grid over (m_loc, m_glob, tau, top_q)
        best_hg = (np.inf, None)
        for m_loc in [15.0, 25.0, 35.0, 50.0]:
            for m_glob in [0.0, 4.0, 8.0, 12.0]:
                for tau in [4.0, 6.0, 9.0, 12.0]:
                    Cs = [
                        hier_graph_shrink_variant(
                            r["C_final"], r["N_last"], mu_train,
                            m_loc=m_loc, m_glob=m_glob, tau=tau, top_q=16,
                        )
                        for r in top_runs
                    ]
                    trm, vam, vas = eval_Cs(X_train, X_val, x_phi_tr, x_phi_va, Cs)
                    if vam < best_hg[0]:
                        best_hg = (vam, (m_loc, m_glob, tau, trm, vas))

        bm_loc, bm_glob, b_tau, b_tr, b_std = best_hg[1]
        print(
            f"  Best HG grid on {top_name}: "
            f"(m_loc={bm_loc:.0f}, m_glob={bm_glob:.0f}, tau={b_tau:.0f}) -> "
            f"Tr={b_tr:.5f} | Val={best_hg[0]:.5f}+/-{b_std:.5f}"
        )

        # Structural ablations around best HG point
        for label, kwargs in [
            ("top_q=8 ", dict(top_q=8)),
            ("top_q=16", dict(top_q=16)),
            ("top_q=32", dict(top_q=32)),
            ("unweighted_N", dict(top_q=16, weight_by_count=False)),
            ("sym_KL", dict(top_q=16, use_sym_kl=True)),
            ("geom_loc", dict(top_q=16, geometric_loc=True)),
            ("2-step_HG", dict(top_q=16, n_steps=2)),
        ]:
            Cs = [
                hier_graph_shrink_variant(
                    r["C_final"], r["N_last"], mu_train,
                    m_loc=bm_loc, m_glob=bm_glob, tau=b_tau, **kwargs,
                )
                for r in top_runs
            ]
            trm, vam, vas = eval_Cs(X_train, X_val, x_phi_tr, x_phi_va, Cs)
            print(f"    HG variant [{label:12s}]: Tr={trm:.5f} | Val={vam:.5f}+/-{vas:.5f}")

        # Check C_ema vs C_final and global prior mu vs 0.5*mu + 0.5*p_cont
        Cs_ema = [
            hier_graph_shrink_variant(
                r["C_ema"], r["N_ema"], mu_train, m_loc=bm_loc, m_glob=bm_glob, tau=b_tau, top_q=16
            )
            for r in top_runs
        ]
        trm, vam, vas = eval_Cs(X_train, X_val, x_phi_tr, x_phi_va, Cs_ema)
        print(f"    HG on C_ema instead of C_final: Tr={trm:.5f} | Val={vam:.5f}+/-{vas:.5f}")

        Cs_pcont = []
        for r in top_runs:
            C_tmp = hier_graph_shrink_variant(
                r["C_final"], r["N_last"], mu_train, m_loc=bm_loc, m_glob=bm_glob, tau=b_tau, top_q=16
            )
            tr_a = np.argmax(X_train @ kl_dual_params(C_tmp)[0].T + kl_dual_params(C_tmp)[1][None, :], axis=1)
            df_g, _ = compute_cluster_docfreq(X_train, tr_a, k, 5e-5)
            p_cont = compute_continuation_prior(df_g)
            mu_mix = 0.5 * mu_train + 0.5 * p_cont
            Cs_pcont.append(
                hier_graph_shrink_variant(
                    r["C_final"], r["N_last"], mu_mix, m_loc=bm_loc, m_glob=bm_glob, tau=b_tau, top_q=16
                )
            )
        trm, vam, vas = eval_Cs(X_train, X_val, x_phi_tr, x_phi_va, Cs_pcont)
        print(f"    HG with 0.5*mu + 0.5*p_cont:    Tr={trm:.5f} | Val={vam:.5f}+/-{vas:.5f}")

        # Print cross-config comparison with best HG params
        print(f"  All top saved runs evaluated with best HG(ml={bm_loc:.0f}, mg={bm_glob:.0f}, tau={b_tau:.0f}):")
        scored_all = []
        for name, runs in saved_configs[T].items():
            Cs = [
                hier_graph_shrink_variant(
                    r["C_final"], r["N_last"], mu_train, m_loc=bm_loc, m_glob=bm_glob, tau=b_tau, top_q=16
                )
                for r in runs
            ]
            trm, vam, vas = eval_Cs(X_train, X_val, x_phi_tr, x_phi_va, Cs)
            scored_all.append((vam, vas, trm, name))
        scored_all.sort(key=lambda x: x[0])
        for vam, vas, trm, name in scored_all[:6]:
            print(f"    {name:18s}: Tr={trm:.5f} | Val={vam:.5f}+/-{vas:.5f}")

        # Residual diagnostic on best T=3 / T=5 config (seed 0)
        best_run0 = saved_configs[T][scored_all[0][3]][0]
        C_best0 = hier_graph_shrink_variant(
            best_run0["C_final"], best_run0["N_last"], mu_train,
            m_loc=bm_loc, m_glob=bm_glob, tau=b_tau, top_q=16,
        )
        _, tr_pts, tr_a, _ = evaluate_kl(X_train, C_best0, x_phi_tr)
        _, va_pts, va_a, _ = evaluate_kl(X_val, C_best0, x_phi_va)
        decompose_kl_residuals(
            X_train, X_val, C_best0, tr_a, va_a, va_pts, tr_pts,
            mu_train, 1e-10, f"Best Combo A ({scored_all[0][3]} + HG({bm_loc:.0f},{bm_glob:.0f},{b_tau:.0f}), T={T}, seed=0)"
        )

    print(f"\nTotal runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
```

