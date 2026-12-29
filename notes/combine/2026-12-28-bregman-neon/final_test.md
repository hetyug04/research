### Locked Design Choices & Verified Transfer Break Points

**Frozen Method (`Soft-HG e-means`) — single hyperparameter set across both $T=3$ and $T=5$:**
- Keeps the exact paper Bregman e-means protocol: random distinct row initialization, throughput scaling laws $(B, \alpha_0, M)$, cosine step decay, per-epoch shuffle with dropped partial batches, separate revival RNG, and $T \in \{3, 5\}$ nominal `X @ log(C).T` passes.
- **Component 1 (In-loop EB prior, `m_in = 30.0`):** shrinks EMA centroids toward $\mu_{\text{train}}$ before the dual transform $\theta_j = \log c_j$, stabilizing early assignments and eliminating cluster collapse (`revivals`: `528 → 0.0`).
- **Component 2 (Scout 2 — Top-$r$ Finite-$\beta$ Soft Assignment, `beta = 12.0`, `r = 16`):** replaces hard 1-hot assignment with sparse top-$16$ softmax responsibilities $P_{ij} = \mathrm{softmax}_{\text{top-}16}(\beta (\langle x_i, \theta_j \rangle + b_j))$ throughout all passes including finalization, letting centroids locally borrow word probabilities from KL-neighboring documents at only $r/k = 6.25\%$ accumulation ops.
- **Component 3 (Scout 0 — 1-Step Centroid-Graph Hierarchical Backoff, `m_loc = 25.0, m_glob = 4.0, tau = 4.0, top_q = 16`):** $O(k^2 d)$ ($\sim 2\text{ ms}$, zero extra data passes) post-hoc local shrinkage of each centroid toward its $16$ KL-nearest sibling centroids weighted by $N_l \exp(-\tau D_{\text{KL}}(c_j \| c_l))$ before falling back to $\mu_{\text{train}}$.
- **Frozen Variant (`Soft-HG e-means [EMA+geom]`):** identical hyperparameters applied to `C_ema` with log-linear (geometric) local sibling barycenter (`geom_loc=True`), which slightly improved validation KL on both $T=3$ (`2.6503`) and $T=5$ (`2.6528`).

**Verified Transfer Break Points:**
1. **Rose (1998) Deterministic Annealing:** annealing $\beta \to \infty$ (hard last pass) re-introduced small-sample overfitting and lost `0.022–0.031` nats on validation; stopping at finite $\beta = 12$ and sparsifying $P^\top X$ to top-$16$ preserved both the $O(nkd)$ budget and local variance reduction.
2. **Chen & Goodman (1999) MKN / Teh (2006) PYP:** integer-count MKN discarded continuous simplex term weights, and scalar diversity weighting $\gamma_g(T_g)$ still diluted centroids toward a single flat prior $\mu$; transferring the *hierarchical backoff* principle to a 2-level KL centroid graph delivered the actual gain (`-0.021` standalone, `-0.013` to `-0.020` stacked on Soft e-means).
3. **Semi-Discrete / Double-Bounded Entropic OT (Scout 1):** forcing training mass floors via dual potentials $b_j$ yielded `0.000` nats once $b_j$ was removed for unbiased `min_j KL` evaluation (and destabilized online e-means), confirming the small-cluster vs. Val KL correlation was associative rather than solved by forced quotas.
4. **Divisive PDDP Init (Scout 2):** underperformed random distinct row init (`2.683` vs `2.671`), so the paper's exact random init is kept unchanged.

```python
import time
import numpy as np
from scipy import stats

from base import (
    kl_phi,
    evaluate_kl,
    emeans_scaling_laws,
    bregman_emeans,
    shrink_centroids_eb,
    sculley_minibatch_kl,
    bregman_lloyd_kl,
)
from round2 import shrink_centroids_hierarchical_graph
from round3 import soft_bregman_emeans, hier_graph_shrink_variant


def effective_k(counts: np.ndarray) -> float:
    tot = float(np.sum(counts))
    if tot <= 0.0:
        return 0.0
    p = counts / tot
    p = p[p > 0.0]
    return float(np.exp(-np.sum(p * np.log(p))))


def summarize_and_print(
    name: str,
    records: list,
    base_test: np.ndarray,
    fixc_test: np.ndarray,
    base_time: float,
    is_ref_base: bool = False,
    is_ref_fixc: bool = False,
):
    tr = np.array([r["tr_kl"] for r in records])
    va = np.array([r["va_kl"] for r in records])
    te = np.array([r["te_kl"] for r in records])
    tm = np.array([r["time"] for r in records])
    revs = np.array([r["revivals"] for r in records])
    keff_tr = np.array([r["keff_tr"] for r in records])
    keff_te = np.array([r["keff_te"] for r in records])
    act_te = np.array([r["act_te"] for r in records])
    q_tr = np.mean([r["q_tr"] for r in records], axis=0)
    ep = float(np.mean([r["epochs"] for r in records]))

    def paired_str(ref: np.ndarray, skip: bool) -> str:
        if skip:
            return "        ---          "
        diff = te - ref
        md = float(np.mean(diff))
        wins = int(np.sum(te < ref))
        if np.std(diff, ddof=1) < 1e-12:
            t_stat, p_val = 0.0, 1.0
        else:
            t_stat, p_val = stats.ttest_rel(te, ref)
        return f"{md:+.5f} (t={t_stat:+6.1f}, p={p_val:.1e}, {wins:2d}/10)"

    d_base = paired_str(base_test, is_ref_base)
    d_fixc = paired_str(fixc_test, is_ref_fixc)
    t_mean = float(np.mean(tm))
    t_ratio = t_mean / max(base_time, 1e-9)

    print(
        f"\n[{name}]\n"
        f"  KL (10 seeds): Train={tr.mean():.5f}+/-{tr.std():.5f} | "
        f"Val={va.mean():.5f}+/-{va.std():.5f} | "
        f"Test={te.mean():.5f}+/-{te.std():.5f} | Gap(Te-Tr)={te.mean()-tr.mean():.5f}\n"
        f"  vs Baseline  : {d_base}\n"
        f"  vs SimpleFixC: {d_fixc}\n"
        f"  Compute/Geom : ep={ep:.2f}, time={t_mean:.3f}s ({t_ratio:.2f}x), revs={revs.mean():.1f}, "
        f"k_eff(tr/te)={keff_tr.mean():.1f}/{keff_te.mean():.1f}, active_te={act_te.mean():.1f}/256, "
        f"tr_sz_q[0,25,50,75,100]={np.round(q_tr, 1).tolist()}"
    )


def eval_record(
    C: np.ndarray,
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    x_phi_tr: np.ndarray,
    x_phi_va: np.ndarray,
    x_phi_te: np.ndarray,
    elapsed: float,
    revivals: float,
    epochs: float,
):
    tr_kl, _, _, tr_cnt = evaluate_kl(X_train, C, x_phi_tr)
    va_kl, _, _, _ = evaluate_kl(X_val, C, x_phi_va)
    te_kl, _, _, te_cnt = evaluate_kl(X_test, C, x_phi_te)
    return {
        "tr_kl": tr_kl,
        "va_kl": va_kl,
        "te_kl": te_kl,
        "time": elapsed,
        "revivals": revivals,
        "epochs": epochs,
        "keff_tr": effective_k(tr_cnt),
        "keff_te": effective_k(te_cnt),
        "act_te": int(np.sum(te_cnt > 0)),
        "q_tr": np.percentile(tr_cnt, [0, 25, 50, 75, 100]),
    }


def main():
    t_all = time.time()
    data = np.load("data.npz")
    X_train = np.asarray(data["train"], dtype=np.float64)
    X_val = np.asarray(data["val"], dtype=np.float64)
    X_test = np.asarray(data["test"], dtype=np.float64)

    n_tr, d = X_train.shape
    is_simplex = bool(np.allclose(np.sum(X_train, axis=1), 1.0, atol=1e-4))
    x_phi_tr = kl_phi(X_train)
    x_phi_va = kl_phi(X_val)
    x_phi_te = kl_phi(X_test)
    mu_train = np.mean(X_train, axis=0)

    k = 256
    seeds = list(range(100, 110))

    print("=============================================================================")
    print("FINAL HELD-OUT TEST VERIFICATION (data.npz['test'] evaluated ONCE)")
    print(f"Shapes: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}, k={k}")
    print(f"Fresh seeds (10 paired): {seeds}")
    print("Frozen Final Hyperparameters (identical for T=3 and T=5):")
    print("  Soft-HG e-means (Primary) : m_in=30, beta=12, r=16, HG(m_loc=25, m_glob=4, tau=4, top_q=16, arith, C_final)")
    print("  Soft-HG e-means (EMA+geom): m_in=30, beta=12, r=16, HG(m_loc=25, m_glob=4, tau=4, top_q=16, geom, C_ema)")
    print("=============================================================================")

    k1_tr = evaluate_kl(X_train, mu_train[None, :], x_phi_tr)[0]
    k1_va = evaluate_kl(X_val, mu_train[None, :], x_phi_va)[0]
    k1_te = evaluate_kl(X_test, mu_train[None, :], x_phi_te)[0]
    print(f"k=1 global mean reference: Train={k1_tr:.5f} | Val={k1_va:.5f} | Test={k1_te:.5f}")

    # -------------------------------------------------------------------------
    # Shared Reference: Bregman Lloyd@25 (raw & +EB m=15, frozen from val)
    # -------------------------------------------------------------------------
    ll25_raw_rec, ll25_eb_rec = [], []
    for s in seeds:
        ts = time.perf_counter()
        r_ll = bregman_lloyd_kl(X_train, k, 25, s, is_simplex)
        dt = time.perf_counter() - ts
        ll25_raw_rec.append(
            eval_record(r_ll["C_final"], X_train, X_val, X_test, x_phi_tr, x_phi_va, x_phi_te, dt, r_ll["reseeds"], 25.0)
        )
        ts2 = time.perf_counter()
        C_ll_eb = shrink_centroids_eb(r_ll["C_final"], r_ll["counts"], mu_train, 15.0)
        dt2 = dt + (time.perf_counter() - ts2)
        ll25_eb_rec.append(
            eval_record(C_ll_eb, X_train, X_val, X_test, x_phi_tr, x_phi_va, x_phi_te, dt2, r_ll["reseeds"], 25.0)
        )

    # -------------------------------------------------------------------------
    # Evaluate each nominal budget T in {3, 5}
    # -------------------------------------------------------------------------
    for T in [3, 5]:
        B_law, alpha0, M_law, bpe = emeans_scaling_laws(n_tr, k, T)
        m_in_fixc = 30.0 if T == 3 else 60.0  # Best val-tuned Simple Fix C per T
        B_sculley = 2048 if T == 3 else 1024  # Best val-tuned Sculley batch size

        print(f"\n=============================================================================")
        print(f"BUDGET T={T} (B={B_law}, alpha0={alpha0:.4f}, M={M_law}, eff_epochs={M_law*B_law/n_tr:.3f})")
        print(f"=============================================================================")

        rec_base = []
        rec_sculley_raw = []
        rec_sculley_eb = []
        rec_fixc = []
        rec_hg_alone = []
        rec_soft_min0_eb = []
        rec_soft_eb = []
        rec_final_primary = []
        rec_final_ema_geom = []

        for s in seeds:
            # 1. Paper Baseline Bregman e-means (raw)
            ts = time.perf_counter()
            r_b = bregman_emeans(X_train, k, T, s, is_simplex)
            dt_b = time.perf_counter() - ts
            rec_base.append(
                eval_record(r_b["C_final"], X_train, X_val, X_test, x_phi_tr, x_phi_va, x_phi_te, dt_b, r_b["revivals_total"], r_b["epochs_used"])
            )

            # 2. Sculley mini-batch reference (raw and +EB m=30)
            ts = time.perf_counter()
            r_sc = sculley_minibatch_kl(X_train, k, T, s, is_simplex, B=B_sculley, use_revival=True)
            dt_sc = time.perf_counter() - ts
            rec_sculley_raw.append(
                eval_record(r_sc["C_final"], X_train, X_val, X_test, x_phi_tr, x_phi_va, x_phi_te, dt_sc, r_sc["revivals"], r_sc["epochs_used"])
            )
            ts2 = time.perf_counter()
            C_sc_eb = shrink_centroids_eb(r_sc["C_final"], r_sc["counts"], mu_train, 30.0)
            dt_sc_eb = dt_sc + (time.perf_counter() - ts2)
            rec_sculley_eb.append(
                eval_record(C_sc_eb, X_train, X_val, X_test, x_phi_tr, x_phi_va, x_phi_te, dt_sc_eb, r_sc["revivals"], r_sc["epochs_used"])
            )

            # 3. Simple Fix C (in-loop EB + post-hoc EB) & 4a. Ablation: Hier-Graph post-hoc alone
            ts = time.perf_counter()
            r_fc = bregman_emeans(X_train, k, T, s, is_simplex, prior_mean=mu_train, inloop_m=m_in_fixc)
            dt_fc_core = time.perf_counter() - ts

            ts2 = time.perf_counter()
            C_fc = shrink_centroids_eb(r_fc["C_final"], r_fc["N_last"], mu_train, 30.0)
            dt_fc = dt_fc_core + (time.perf_counter() - ts2)
            rec_fixc.append(
                eval_record(C_fc, X_train, X_val, X_test, x_phi_tr, x_phi_va, x_phi_te, dt_fc, r_fc["revivals_total"], r_fc["epochs_used"])
            )

            ts2 = time.perf_counter()
            C_hga = shrink_centroids_hierarchical_graph(
                r_fc["C_final"], r_fc["N_last"], mu_train, m_loc=30.0, m_glob=15.0, tau=4.0, top_q=16
            )
            dt_hga = dt_fc_core + (time.perf_counter() - ts2)
            rec_hg_alone.append(
                eval_record(C_hga, X_train, X_val, X_test, x_phi_tr, x_phi_va, x_phi_te, dt_hga, r_fc["revivals_total"], r_fc["epochs_used"])
            )

            # 4b. Ablation: Soft e-means WITHOUT in-loop EB (m_in=0) + EB(15)
            ts = time.perf_counter()
            r_s0 = soft_bregman_emeans(
                X_train, k, T, s, is_simplex, mu_train,
                inloop_m=0.0, beta_train=12.0, beta_last=12.0, soft_r=16,
            )
            C_s0 = shrink_centroids_eb(r_s0["C_final"], r_s0["N_last"], mu_train, 15.0)
            dt_s0 = time.perf_counter() - ts
            rec_soft_min0_eb.append(
                eval_record(C_s0, X_train, X_val, X_test, x_phi_tr, x_phi_va, x_phi_te, dt_s0, r_s0["revivals"], r_s0["epochs_used"])
            )

            # 4c & 5. Soft e-means (m_in=30, beta=12, r=16) shared core run:
            ts = time.perf_counter()
            r_soft = soft_bregman_emeans(
                X_train, k, T, s, is_simplex, mu_train,
                inloop_m=30.0, beta_train=12.0, beta_last=12.0, soft_r=16,
            )
            dt_soft_core = time.perf_counter() - ts

            # Ablation 4c: Soft e-means + standard EB(15) alone (no Hier-Graph)
            ts2 = time.perf_counter()
            C_seb = shrink_centroids_eb(r_soft["C_final"], r_soft["N_last"], mu_train, 15.0)
            dt_seb = dt_soft_core + (time.perf_counter() - ts2)
            rec_soft_eb.append(
                eval_record(C_seb, X_train, X_val, X_test, x_phi_tr, x_phi_va, x_phi_te, dt_seb, r_soft["revivals"], r_soft["epochs_used"])
            )

            # 5a. Frozen Primary Combination: Soft-HG e-means (arithmetic, C_final)
            ts2 = time.perf_counter()
            C_prim = hier_graph_shrink_variant(
                r_soft["C_final"], r_soft["N_last"], mu_train,
                m_loc=25.0, m_glob=4.0, tau=4.0, top_q=16,
                weight_by_count=True, use_sym_kl=False, geometric_loc=False, n_steps=1,
            )
            dt_prim = dt_soft_core + (time.perf_counter() - ts2)
            rec_final_primary.append(
                eval_record(C_prim, X_train, X_val, X_test, x_phi_tr, x_phi_va, x_phi_te, dt_prim, r_soft["revivals"], r_soft["epochs_used"])
            )

            # 5b. Frozen Variant: Soft-HG e-means (geometric loc, C_ema)
            ts2 = time.perf_counter()
            C_eg = hier_graph_shrink_variant(
                r_soft["C_ema"], r_soft["N_ema"], mu_train,
                m_loc=25.0, m_glob=4.0, tau=4.0, top_q=16,
                weight_by_count=True, use_sym_kl=False, geometric_loc=True, n_steps=1,
            )
            dt_eg = dt_soft_core + (time.perf_counter() - ts2)
            rec_final_ema_geom.append(
                eval_record(C_eg, X_train, X_val, X_test, x_phi_tr, x_phi_va, x_phi_te, dt_eg, r_soft["revivals"], r_soft["epochs_used"])
            )

        base_te = np.array([r["te_kl"] for r in rec_base])
        fixc_te = np.array([r["te_kl"] for r in rec_fixc])
        base_tm = float(np.mean([r["time"] for r in rec_base]))

        summarize_and_print("1. Paper Baseline: Bregman e-means (raw)", rec_base, base_te, fixc_te, base_tm, is_ref_base=True)
        summarize_and_print(f"2a. Ref: Sculley mini-batch (B={B_sculley}, rev=True, raw)", rec_sculley_raw, base_te, fixc_te, base_tm)
        summarize_and_print(f"2b. Ref: Sculley mini-batch (B={B_sculley}, rev=True) + EB(30)", rec_sculley_eb, base_te, fixc_te, base_tm)
        summarize_and_print("2c. Ref: Bregman Lloyd@25 (25 passes, raw)", ll25_raw_rec, base_te, fixc_te, base_tm)
        summarize_and_print("2d. Ref: Bregman Lloyd@25 (25 passes) + EB(15)", ll25_eb_rec, base_te, fixc_te, base_tm)
        summarize_and_print(f"3. Simple Fix C: In-loop EB(m_in={m_in_fixc:.0f}) + Post EB(30)", rec_fixc, base_te, fixc_te, base_tm, is_ref_fixc=True)
        summarize_and_print("4a. Ablation: Simple Fix C + Hier-Graph Post-hoc alone", rec_hg_alone, base_te, fixc_te, base_tm)
        summarize_and_print("4b. Ablation: Soft e-means (m_in=0, beta=12, r=16) + EB(15)", rec_soft_min0_eb, base_te, fixc_te, base_tm)
        summarize_and_print("4c. Ablation: Soft e-means (m_in=30, beta=12, r=16) + EB(15)", rec_soft_eb, base_te, fixc_te, base_tm)
        summarize_and_print("5a. FINAL PRIMARY: Soft-HG e-means (arith, C_final)", rec_final_primary, base_te, fixc_te, base_tm)
        summarize_and_print("5b. FINAL VARIANT: Soft-HG e-means (geom_loc, C_ema)", rec_final_ema_geom, base_te, fixc_te, base_tm)

    print(f"\nTotal verification runtime: {time.time() - t_all:.2f}s")


if __name__ == "__main__":
    main()
```

