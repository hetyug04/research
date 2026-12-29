### Selection, Rationale, and First Break Points

We test all three scout directions—plus their enabling combinations—against **Simple Fix C** (in-loop EB + post-hoc EB: `ValKL=2.71955` at $T=3$, `2.72127` at $T=5$) while keeping `data.npz['test']` completely untouched and staying strictly within the nominal $T \in \{3, 5\}$ pass budget (`n * k * d` work):

1. **Scout 0 (Modified Kneser-Ney / Pitman-Yor / Hierarchical Backoff)** — targets the measured `37.3%` held-out KL on unseen/rare (`df<=2`) active coordinates, `24.2%` absent-coordinate mass, and `0.20–0.65` per-cluster optimal shrinkage spread.
   - **First break point:** MKN assumes **integer token counts** $c_{gk}$, whereas our inputs are **continuous simplex vectors** with a uniform floor $\epsilon_0 = 5\times 10^{-5}$ (so $2000 \cdot \epsilon_0 = 10\%$ floor mass + $90\%$ continuous term-frequency mass). Thresholding to binary doc-frequency counts discards continuous within-document weights needed by the exact KL centroid.
   - **Adaptation:** Keep continuous excess mass $\tilde{S}_{gv} = \sum_{x \in g} \max(x_v - \epsilon_0, 0)$ and transfer MKN's *relative* discount factors $1 - D(r)/r$ keyed by doc-frequency bin $r = df_{gv}$, ablate continuation prevalence $p_{\text{cont}}$ vs. $\mu_{\text{train}}$, test PYP diversity-adaptive shrinkage $\gamma_g(T_g, N_g)$, and test a 2-level **centroid-graph hierarchical backoff** (borrowing from KL-nearest sibling centroids $\mu_j^{\text{loc}}$ before $\mu_{\text{train}}$ at $O(k^2 d) \approx 0.002$ passes).

2. **Scout 1 (Double-Bounded Entropic OT & Online Semi-Discrete OT Dual Ascent)** — targets the observed skew (`122` groups $\le 25$ docs with `ValKL=2.993` vs. `2.570` for size `101–250`).
   - **First break point:** (i) Double-bounded Sinkhorn assumes a full $N \times K$ score matrix (not available inside a mini-batch of $B=512$ where $B/K=2$); (ii) more fundamentally, held-out evaluation is strictly **unbiased** $\min_j D_{\text{KL}}(x \| c_j)$ ($b_j = 0$), so training-time mass floors only help if better-populated training centroids outweigh any boundary shift when $b_j$ is dropped at test time.
   - **Adaptation:** Test both $O(K)$ online dual-potential ascent inside e-means and full-pass double-bounded Sinkhorn inside $T$-pass batch updates (dropping $b_j$ at validation time).

3. **Scout 2 (Finite-Temperature Soft Assignment / Deterministic Annealing + Divisive Binary Splitting)** — targets small-cluster sample starvation and flat-prior dilution simultaneously.
   - **First break point:** (i) Rose's deterministic annealing raises $\beta \to \infty$ to recover hard assignments for training distortion, which **re-introduces small-sample overfitting** on held-out KL; (ii) dense softmax accumulation $P^\top X$ adds a second full $nkd$ GEMM per pass.
   - **Adaptation:** Use **sparse top-$r$ softmax** ($r \ll k$, e.g. $r=16$, adding only $\sim 6\%$ ops) and stop at a **finite** temperature $\beta$ (both inside mini-batch e-means from the exact same random init and in $T$-pass full-batch EM) so centroids locally borrow word probabilities from KL-neighboring documents. Test divisive binary splitting (PDDP-Bregman, $\approx 0.25$ flat pass) separately as an ablation so initialization gains are not conflated with core algorithm gains.

4. **Enabling Combination:** Pair **top-$r$ finite-$\beta$ soft assignment** (Scout 2) with **2-level centroid-graph hierarchical backoff / MKN-PYP** (Scout 0) and (if beneficial) **double-bounded OT** (Scout 1), keeping exact pass-budget accounting and full component ablations.

```python
import time
import numpy as np
from scipy import sparse
from scipy.special import logsumexp

from base import (
    EPS_LOG,
    EPS_PROJ,
    kl_phi,
    kl_dual_params,
    assign_kl,
    evaluate_kl,
    project_omega,
    batch_cluster_sums,
    emeans_scaling_laws,
    make_rngs,
    init_distinct_rows,
    bregman_emeans,
    shrink_centroids_eb,
    decompose_kl_residuals,
)


# =============================================================================
# Shared Fast Helpers (Sparse Top-r Softmax, Doc-Freq Counts, Hierarchical Prior)
# =============================================================================

def top_r_soft_cluster_sums(X_b: np.ndarray, scores: np.ndarray, beta: float, r: int):
    """
    Sparse top-r softmax responsibility accumulation:
    P_{ij} = softmax_{j in top_r(i)}(beta * scores[i, j]).
    Cost of P^T @ X_b is O(B * r * d) << O(B * k * d).
    """
    B, k = scores.shape
    r_eff = min(r, k)
    if r_eff < k:
        top_idx = np.argpartition(scores, -r_eff, axis=1)[:, -r_eff:]
        row_idx = np.arange(B)[:, None]
        top_s = scores[row_idx, top_idx]
    else:
        top_idx = np.broadcast_to(np.arange(k)[None, :], (B, k))
        top_s = scores

    scaled = beta * (top_s - np.max(top_s, axis=1, keepdims=True))
    w = np.exp(scaled)
    w /= np.sum(w, axis=1, keepdims=True)

    P_T = sparse.csr_matrix(
        (w.ravel(), (top_idx.ravel(), np.repeat(np.arange(B), r_eff))),
        shape=(k, B),
    )
    counts = np.asarray(P_T.sum(axis=1)).ravel().astype(np.float64)
    sums = np.asarray(P_T @ X_b, dtype=np.float64)
    return counts, sums


def compute_cluster_docfreq(X: np.ndarray, assign: np.ndarray, k: int, floor_val: float = 5e-5):
    """Per-cluster document frequency df[g, v] and cluster counts."""
    present = (X > (floor_val + 1e-10)).astype(np.float64)
    n = X.shape[0]
    H = sparse.csr_matrix(
        (np.ones(n, dtype=np.float64), (assign, np.arange(n))),
        shape=(k, n),
    )
    df = np.asarray(H @ present, dtype=np.float64)
    counts = np.bincount(assign, minlength=k).astype(np.float64)
    return df, counts


def compute_continuation_prior(df: np.ndarray) -> np.ndarray:
    """Scout 0 continuation/prevalence distribution p_cont(v) propto |{g : df[g,v] > 0}|."""
    prev = np.sum(df > 0.0, axis=0).astype(np.float64)
    prev = np.maximum(prev, 1e-6)
    return prev / np.sum(prev)


# =============================================================================
# Scout 0 Post-Hoc Estimators (MKN, Continuous MKN, PYP, Centroid-Graph Hier)
# =============================================================================

def estimate_mkn_binary(df: np.ndarray, floor_val: float = 5e-5) -> np.ndarray:
    """Literal Scout 0 Modified Kneser-Ney on thresholded doc-frequency counts."""
    k, d = df.shape
    c_int = np.rint(df).astype(np.int64)
    n1 = max(int(np.sum(c_int == 1)), 1)
    n2 = max(int(np.sum(c_int == 2)), 1)
    n3 = max(int(np.sum(c_int == 3)), 1)
    n4 = max(int(np.sum(c_int == 4)), 1)
    Y = n1 / (n1 + 2.0 * n2)
    D1 = float(np.clip(1.0 - 2.0 * Y * (n2 / n1), 0.0, 1.0))
    D2 = float(np.clip(2.0 - 3.0 * Y * (n3 / n2), 0.0, 2.0))
    D3 = float(np.clip(3.0 - 4.0 * Y * (n4 / n3), 0.0, 3.0))

    D_mat = np.where(c_int == 1, D1, np.where(c_int == 2, D2, np.where(c_int >= 3, D3, 0.0)))
    N_g = np.maximum(np.sum(df, axis=1, keepdims=True), 1.0)
    N1 = np.sum(c_int == 1, axis=1, keepdims=True)
    N2 = np.sum(c_int == 2, axis=1, keepdims=True)
    N3 = np.sum(c_int >= 3, axis=1, keepdims=True)
    gamma = (D1 * N1 + D2 * N2 + D3 * N3) / N_g
    p_cont = compute_continuation_prior(df)[None, :]
    P = np.maximum(df - D_mat, 0.0) / N_g + gamma * p_cont
    # Match simplex floor structure slightly only if needed; keep raw MKN exact
    P = np.maximum(P, EPS_PROJ)
    P /= np.sum(P, axis=1, keepdims=True)
    return P


def estimate_mkn_continuous(
    C_raw: np.ndarray,
    counts: np.ndarray,
    df: np.ndarray,
    backoff: np.ndarray,
    m_extra: float = 0.0,
    discount_scale: float = 1.0,
    floor_val: float = 5e-5,
) -> np.ndarray:
    """
    Continuous-simplex adaptation of Modified Kneser-Ney:
    Preserves continuous excess term-frequency mass (C_raw - floor_val),
    applies MKN relative discount factors (1 - s*D(r)/r) by doc-freq bin r=df[g,v],
    redistributes discounted mass to backoff, and optionally adds EB pseudo-count m_extra.
    """
    k, d = C_raw.shape
    c_int = np.rint(df).astype(np.int64)
    n1 = max(int(np.sum(c_int == 1)), 1)
    n2 = max(int(np.sum(c_int == 2)), 1)
    n3 = max(int(np.sum(c_int == 3)), 1)
    n4 = max(int(np.sum(c_int == 4)), 1)
    Y = n1 / (n1 + 2.0 * n2)
    D1 = float(np.clip(1.0 - 2.0 * Y * (n2 / n1), 0.0, 1.0)) * discount_scale
    D2 = float(np.clip(2.0 - 3.0 * Y * (n3 / n2), 0.0, 2.0)) * discount_scale
    D3 = float(np.clip(3.0 - 4.0 * Y * (n4 / n3), 0.0, 3.0)) * discount_scale

    # Relative discount factor per (g, v): keep_frac = max(1 - D(r)/r, 0)
    r_safe = np.maximum(df, 1.0)
    disc_num = np.where(c_int == 1, D1, np.where(c_int == 2, D2, np.where(c_int >= 3, D3, 0.0)))
    keep_frac = np.where(c_int > 0, np.clip(1.0 - disc_num / r_safe, 0.0, 1.0), 0.0)

    # Decompose C_raw = floor_val + excess (excess sums to 1 - d * floor_val = 0.9)
    excess = np.maximum(C_raw - floor_val, 0.0)
    kept_excess = excess * keep_frac
    freed_mass = np.sum(excess - kept_excess, axis=1, keepdims=True)  # (k, 1)

    backoff_excess = np.maximum(backoff - floor_val, 0.0)
    be_sum = float(np.sum(backoff_excess))
    backoff_excess_norm = backoff_excess / be_sum if be_sum > 0 else backoff

    C_disc = floor_val + kept_excess + freed_mass * backoff_excess_norm[None, :]
    C_disc = np.maximum(C_disc, EPS_PROJ)
    C_disc /= np.sum(C_disc, axis=1, keepdims=True)

    if m_extra > 0.0:
        w = counts / (counts + m_extra)
        C_disc = w[:, None] * C_disc + (1.0 - w)[:, None] * backoff[None, :]
    return C_disc


def shrink_centroids_pyp(
    C_raw: np.ndarray,
    counts: np.ndarray,
    df: np.ndarray,
    backoff: np.ndarray,
    m: float,
    d_py: float,
) -> np.ndarray:
    """
    Scout 0 Pitman-Yor diversity-adaptive shrinkage:
    gamma_g = (m + d_py * T_g) / (N_g + m + d_py * T_g), where T_g = |{v : df[g,v] > 0}|.
    Normalized T_g / mean(T_g) keeps d_py scale interpretable alongside m.
    """
    T_g = np.sum(df > 0.0, axis=1).astype(np.float64)
    T_norm = T_g / max(float(np.mean(T_g)), 1.0)
    eff_prior = m + d_py * T_norm
    w = counts / np.maximum(counts + eff_prior, 1e-12)
    return w[:, None] * C_raw + (1.0 - w)[:, None] * backoff[None, :]


def shrink_centroids_hierarchical_graph(
    C_raw: np.ndarray,
    counts: np.ndarray,
    mu_global: np.ndarray,
    m_loc: float,
    m_glob: float,
    tau: float = 4.0,
    top_q: int = 16,
    use_sym_kl: bool = False,
) -> np.ndarray:
    """
    2-level hierarchical centroid-graph backoff (HPYP-inspired, O(k^2 d) ~ 1ms):
    Each cluster borrows strength first from KL-nearest sibling centroids mu_loc[j],
    then from global mean mu_global:
        c_j = (N_j * c_j + m_loc * mu_loc[j] + m_glob * mu_global) / (N_j + m_loc + m_glob).
    """
    k, d = C_raw.shape
    if m_loc <= 0.0:
        return shrink_centroids_eb(C_raw, counts, mu_global, m_glob)

    # First stabilize centroids slightly when computing pairwise KL affinities
    C_ref = shrink_centroids_eb(C_raw, counts, mu_global, max(m_glob * 0.5, 5.0))
    c_phi = kl_phi(C_ref)
    th, b = kl_dual_params(C_ref)
    D_kl = np.maximum(c_phi[:, None] - (C_ref @ th.T + b[None, :]), 0.0)
    if use_sym_kl:
        D_kl = 0.5 * (D_kl + D_kl.T)
    np.fill_diagonal(D_kl, np.inf)

    # Keep top_q closest neighbors per centroid
    q = min(top_q, k - 1)
    nn_idx = np.argpartition(D_kl, q, axis=1)[:, :q]
    row_idx = np.arange(k)[:, None]
    nn_d = D_kl[row_idx, nn_idx]
    nn_n = np.maximum(counts[nn_idx], 1.0)

    logits = -tau * nn_d + np.log(nn_n)
    logits -= np.max(logits, axis=1, keepdims=True)
    W = np.exp(logits)
    W /= np.sum(W, axis=1, keepdims=True)

    # Compute local prior using raw (or mildly smoothed) neighbor centroids
    mu_loc = np.einsum("ij,ijd->id", W, C_raw[nn_idx])
    denom = np.maximum(counts + m_loc + m_glob, 1e-12)
    C_out = (
        counts[:, None] * C_raw
        + m_loc * mu_loc
        + m_glob * mu_global[None, :]
    ) / denom[:, None]
    return C_out


# =============================================================================
# Scout 1: Online Semi-Discrete OT inside e-means + Full-Pass Double-Bounded OT
# =============================================================================

def bregman_emeans_enhanced(
    X: np.ndarray,
    k: int,
    T: float,
    seed: int,
    is_simplex: bool,
    prior_mean: np.ndarray,
    inloop_m: float = 30.0,
    # Scout 2: Top-r finite-beta soft assignment
    soft_beta: float = 0.0,
    soft_beta_end: float = 0.0,
    soft_r: int = 16,
    soft_last_pass: bool = True,
    # Scout 1: Online Semi-Discrete OT dual balancing
    ot_eta: float = 0.0,
    ot_m_lo: float = 26.0,
    ot_m_hi: float = 150.0,
    # Scout 0: In-loop centroid-graph hierarchical backoff
    inloop_m_loc: float = 0.0,
    inloop_tau: float = 4.0,
    # Optional custom init (for PDDP ablation)
    C_init: np.ndarray = None,
    M_override: int = None,
):
    """
    Unified fast vectorized Bregman e-means supporting:
      - Simple Fix C (inloop_m > 0, soft_beta=0, ot_eta=0, inloop_m_loc=0)
      - Scout 2 Top-r finite-beta soft assignment (soft_beta > 0)
      - Scout 1 Online semi-discrete OT dual potential balancing (ot_eta > 0)
      - Scout 0 In-loop 2-level hierarchical centroid-graph shrinkage (inloop_m_loc > 0)
    Strictly preserves random distinct row init unless C_init is explicitly supplied.
    """
    n, d = X.shape
    B, alpha0, M, bpe = emeans_scaling_laws(n, k, T)
    if M_override is not None:
        M = M_override
    rng_init, rng_batch, rng_rev = make_rngs(seed)

    C = init_distinct_rows(X, k, rng_init) if C_init is None else C_init.astype(np.float64, copy=True)
    N = np.full(k, 1e-10, dtype=np.float64)
    S = N[:, None] * C

    N_last = np.zeros(k, dtype=np.float64)
    S_last = np.zeros((k, d), dtype=np.float64)
    N_last_hard = np.zeros(k, dtype=np.float64)
    S_last_hard = np.zeros((k, d), dtype=np.float64)
    last_pass_start = max(0, M - bpe)

    delta = 2.0 ** -7
    signs = np.where((np.arange(d) % 2) == 0, 1.0, -1.0)
    b_ot = np.zeros(k, dtype=np.float64)
    log_lo = np.log(ot_m_lo / n)
    log_hi = np.log(ot_m_hi / n)

    revivals_total = 0
    perm = None
    batch_in_epoch = 0

    for t in range(M):
        if batch_in_epoch == 0:
            perm = rng_batch.permutation(n)
        start = batch_in_epoch * B
        idx = perm[start : start + B]
        batch_in_epoch = (batch_in_epoch + 1) % bpe
        X_b = X[idx]

        # In-loop shrinkage (EB or 2-level hierarchical graph)
        n_est = N * bpe
        if inloop_m_loc > 0.0 and t >= 5:
            C_assign = shrink_centroids_hierarchical_graph(
                C, n_est, prior_mean, m_loc=inloop_m_loc, m_glob=inloop_m, tau=inloop_tau
            )
        elif inloop_m > 0.0:
            w = n_est / (n_est + inloop_m)
            C_assign = w[:, None] * C + (1.0 - w)[:, None] * prior_mean[None, :]
        else:
            C_assign = C

        theta, b = kl_dual_params(C_assign)
        scores = X_b @ theta.T
        scores += b[None, :]
        if ot_eta > 0.0:
            scores += b_ot[None, :]

        if soft_beta > 0.0:
            frac = t / max(M - 1, 1)
            beta_t = soft_beta if soft_beta_end <= 0.0 else soft_beta * ((soft_beta_end / soft_beta) ** frac)
            n_j, s_j = top_r_soft_cluster_sums(X_b, scores, beta=beta_t, r=soft_r)
            if t >= last_pass_start and not soft_last_pass:
                hard_a = np.argmax(scores, axis=1)
                n_h, s_h = batch_cluster_sums(X_b, hard_a, k)
                N_last_hard += n_h
                S_last_hard += s_h
        else:
            assign = np.argmax(scores, axis=1)
            n_j, s_j = batch_cluster_sums(X_b, assign, k)

        alpha = alpha0 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * t / M)))
        N = (1.0 - alpha) * N + alpha * n_j
        S = (1.0 - alpha) * S + alpha * s_j
        pos = N > 0.0
        C[pos] = S[pos] / N[pos, None]

        # Scout 1 online dual ascent on EMA cluster mass
        if ot_eta > 0.0 and t >= 2:
            mass = np.maximum(N / max(float(np.sum(N)), 1e-12), 1e-9)
            log_m = np.log(mass)
            target_log_m = np.clip(log_m, log_lo, log_hi)
            b_ot += ot_eta * (target_log_m - log_m)
            b_ot -= float(np.mean(b_ot))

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
                    c_d_new = project_omega(c_d * (1.0 + delta * signs), is_simplex)
                    c_j_new = project_omega(c_d * (1.0 - delta * signs), is_simplex)

                    half_N = 0.5 * N[donor]
                    N[donor] = half_N
                    S[donor] = half_N * c_d_new
                    C[donor] = c_d_new

                    N[j] = half_N
                    S[j] = half_N * c_j_new
                    C[j] = c_j_new

                    N_last[j] = 0.0
                    S_last[j] = 0.0
                    N_last_hard[j] = 0.0
                    S_last_hard[j] = 0.0
                    b_ot[j] = 0.0
                    revivals_total += 1

    if soft_beta > 0.0 and not soft_last_pass:
        N_use, S_use = N_last_hard, S_last_hard
    else:
        N_use, S_use = N_last, S_last

    C_final = C.copy()
    has_last = N_use > 0.0
    C_final[has_last] = S_use[has_last] / N_use[has_last, None]

    return {
        "C_final": C_final,
        "C_ema": C,
        "N_last": N_use,
        "S_last": S_use,
        "N_ema": N,
        "revivals_total": revivals_total,
        "epochs_used": (M * B) / n,
    }


def double_bounded_ot_potentials(scores: np.ndarray, eps: float, m_lo: float, m_hi: float, n_inner: int = 5):
    """Exact Scout 1 double-bounded entropic OT dual-potential loop on (N, K) scores."""
    N, K = scores.shape
    b = np.zeros(K, dtype=np.float64)
    log_lo = np.log(m_lo)
    log_hi = np.log(m_hi)
    log_N = np.log(N)
    inv_eps = 1.0 / eps
    for _ in range(n_inner):
        scaled = (scores + b[None, :]) * inv_eps
        c = logsumexp(scaled, axis=1, keepdims=True)
        log_m = logsumexp(scaled - c, axis=0) - log_N
        b += eps * (np.clip(log_m, log_lo, log_hi) - log_m)
        b -= float(np.mean(b))
    return b


def full_pass_kl_em(
    X: np.ndarray,
    k: int,
    n_passes: int,
    seed: int,
    is_simplex: bool,
    prior_mean: np.ndarray,
    inloop_m: float = 30.0,
    soft_beta: float = 0.0,
    soft_beta_end: float = 0.0,
    soft_r: int = 16,
    use_ot: bool = False,
    ot_eps: float = 0.1,
    ot_m_lo_cnt: float = 26.0,
    ot_m_hi_cnt: float = 150.0,
    inloop_m_loc: float = 0.0,
    inloop_tau: float = 4.0,
    C_init: np.ndarray = None,
):
    """
    Full-pass KL clustering/EM using EXACTLY n_passes full X @ log(C).T GEMMs.
    Supports Scout 1 Double-Bounded OT, Scout 2 Top-r Soft Annealing, and Scout 0 Hier Shrinkage.
    """
    n, d = X.shape
    rng_init, _, rng_rev = make_rngs(seed)
    C = init_distinct_rows(X, k, rng_init) if C_init is None else C_init.astype(np.float64, copy=True)
    # Initial centroids are single points (N=1); shrink mildly on pass 0 if requested
    counts = np.ones(k, dtype=np.float64)

    delta = 2.0 ** -7
    signs = np.where((np.arange(d) % 2) == 0, 1.0, -1.0)
    reseeds = 0

    for p in range(n_passes):
        if p == 0:
            # First pass: avoid over-shrinking single-point random init to identical mu
            if C_init is None:
                m_eff = min(inloop_m, 2.0)
                C_assign = shrink_centroids_eb(C, np.full(k, 1.0), prior_mean, m_eff)
            else:
                C_assign = C
        else:
            if inloop_m_loc > 0.0:
                C_assign = shrink_centroids_hierarchical_graph(
                    C, counts, prior_mean, m_loc=inloop_m_loc, m_glob=inloop_m, tau=inloop_tau
                )
            elif inloop_m > 0.0:
                C_assign = shrink_centroids_eb(C, counts, prior_mean, inloop_m)
            else:
                C_assign = C

        theta, b = kl_dual_params(C_assign)
        scores = X @ theta.T
        scores += b[None, :]

        if use_ot:
            b_ot = double_bounded_ot_potentials(
                scores, eps=ot_eps, m_lo=ot_m_lo_cnt / n, m_hi=ot_m_hi_cnt / n, n_inner=5
            )
            scores_adj = scores + b_ot[None, :]
        else:
            scores_adj = scores

        if soft_beta > 0.0:
            frac = p / max(n_passes - 1, 1)
            beta_p = soft_beta if soft_beta_end <= 0.0 else soft_beta * ((soft_beta_end / soft_beta) ** frac)
            counts, sums = top_r_soft_cluster_sums(X, scores_adj, beta=beta_p, r=soft_r)
        else:
            assign = np.argmax(scores_adj, axis=1)
            counts, sums = batch_cluster_sums(X, assign, k)

        pos = counts > 1e-6
        C[pos] = sums[pos] / counts[pos, None]

        empty = np.where(~pos)[0]
        if empty.size > 0:
            for j in empty:
                w = np.where(counts > 1.0, counts, 0.0)
                if np.sum(w) <= 0.0:
                    w = np.maximum(counts, 1e-12)
                donor = int(rng_rev.choice(k, p=w / np.sum(w)))
                c_d = C[donor].copy()
                C[donor] = project_omega(c_d * (1.0 + delta * signs), is_simplex)
                C[j] = project_omega(c_d * (1.0 - delta * signs), is_simplex)
                counts[donor] *= 0.5
                counts[j] = counts[donor]
                reseeds += 1

    return {
        "C_final": C,
        "N_last": counts,
        "reseeds": reseeds,
        "epochs_used": float(n_passes),
    }


# =============================================================================
# Scout 2 (Part 1): Divisive Binary PDDP-Bregman Splitting (~0.25 flat pass)
# =============================================================================

def pddp_bregman_init(X: np.ndarray, k: int, seed: int, is_simplex: bool, prior_mean: np.ndarray):
    """
    Divisive binary splitting (Boley 1998 + 2-way KL updates, LBG 1980).
    8 balanced levels: 2 power iters + 2 local 2-way KL steps per split
    => ~8 * 8 * n * d = 0.25 flat passes of n * k * d work (k=256).
    Also returns parent/grandparent hierarchy for HPYP backoff ablation!
    """
    n, d = X.shape
    rng = np.random.default_rng(seed + 77777)
    # Represent tree nodes as list of index arrays; split greedily by largest total KL distortion
    x_phi = kl_phi(X)

    def node_stats(idx):
        c = np.mean(X[idx], axis=0)
        th = np.log(np.maximum(c, EPS_LOG))
        b = -float(np.sum(c))
        dist = float(np.sum(np.maximum(x_phi[idx] - (X[idx] @ th + b), 0.0)))
        return c, dist

    c0, d0 = node_stats(np.arange(n))
    nodes = [{"idx": np.arange(n), "c": c0, "dist": d0, "ancestors": []}]

    total_dot_ops = 0  # count point-vector dot products to measure exact pass cost

    while len(nodes) < k:
        # Pick splittable node (size >= 4) with largest total distortion
        best_i = -1
        best_val = -1.0
        for i, nd in enumerate(nodes):
            if nd["idx"].size >= 4 and nd["dist"] > best_val:
                best_val = nd["dist"]
                best_i = i
        if best_i < 0:
            break

        nd = nodes.pop(best_i)
        idx = nd["idx"]
        X_sub = X[idx]
        mu_sub = nd["c"]

        # 2 power iterations on centered X_sub (4 dot products per point)
        v = rng.standard_normal(d)
        v /= np.linalg.norm(v) + 1e-12
        for _ in range(2):
            proj = (X_sub @ v) - float(np.dot(mu_sub, v))
            v = X_sub.T @ proj - mu_sub * float(np.sum(proj))
            v /= np.linalg.norm(v) + 1e-12
        proj = (X_sub @ v) - float(np.dot(mu_sub, v))
        total_dot_ops += 5 * idx.size

        med = float(np.median(proj))
        left_m = proj <= med
        if np.all(left_m) or not np.any(left_m):
            half = idx.size // 2
            left_m = np.zeros(idx.size, dtype=bool)
            left_m[:half] = True

        # 2 local 2-way KL updates with mild shrinkage toward parent
        c_l = np.mean(X_sub[left_m], axis=0)
        c_r = np.mean(X_sub[~left_m], axis=0)
        for _ in range(2):
            nl = float(np.sum(left_m))
            nr = float(idx.size - nl)
            cl_s = (nl * c_l + 5.0 * mu_sub) / (nl + 5.0)
            cr_s = (nr * c_r + 5.0 * mu_sub) / (nr + 5.0)
            C2 = np.vstack([cl_s, cr_s])
            th2, b2 = kl_dual_params(C2)
            sc2 = X_sub @ th2.T + b2[None, :]
            total_dot_ops += 2 * idx.size
            new_left = sc2[:, 0] >= sc2[:, 1]
            if np.any(new_left) and not np.all(new_left):
                left_m = new_left
                c_l = np.mean(X_sub[left_m], axis=0)
                c_r = np.mean(X_sub[~left_m], axis=0)
            else:
                break

        idx_l = idx[left_m]
        idx_r = idx[~left_m]
        c_l, d_l = node_stats(idx_l)
        c_r, d_r = node_stats(idx_r)
        anc = nd["ancestors"] + [mu_sub]
        nodes.append({"idx": idx_l, "c": c_l, "dist": d_l, "ancestors": anc})
        nodes.append({"idx": idx_r, "c": c_r, "dist": d_r, "ancestors": anc})

    C_init = np.vstack([nd["c"] for nd in nodes])
    counts = np.array([nd["idx"].size for nd in nodes], dtype=np.float64)
    equiv_passes = total_dot_ops / (n * k)
    return C_init, counts, nodes, equiv_passes


# =============================================================================
# Experiment Driver
# =============================================================================

def eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, C_list):
    tr_list, va_list = [], []
    for C in C_list:
        tr_list.append(evaluate_kl(X_train, C, x_phi_tr)[0])
        va_list.append(evaluate_kl(X_val, C, x_phi_va)[0])
    return float(np.mean(tr_list)), float(np.mean(va_list)), float(np.std(va_list))


def main():
    t0 = time.time()
    data = np.load("data.npz")
    X_train = np.asarray(data["train"], dtype=np.float64)
    X_val = np.asarray(data["val"], dtype=np.float64)
    n_tr, d = X_train.shape
    is_simplex = bool(np.allclose(np.sum(X_train, axis=1), 1.0, atol=1e-4))
    x_phi_tr = kl_phi(X_train)
    x_phi_va = kl_phi(X_val)
    mu_train = np.mean(X_train, axis=0)
    floor_val = 5e-5
    k = 256
    seeds = [0, 1, 2]

    for T in [3, 5]:
        m_in_ref = 30.0 if T == 3 else 60.0
        m_post_ref = 30.0
        print(f"\n========================================================================")
        print(f"ROUND 2 SCOUT ABLATIONS & COMBINATIONS — BUDGET T={T} (k={k}, seeds={seeds})")
        print(f"========================================================================")

        # ---------------------------------------------------------------------
        # Anchor: Simple Fix C (In-loop EB + Post-hoc EB)
        # ---------------------------------------------------------------------
        ref_runs = [
            bregman_emeans(X_train, k, T, s, is_simplex, prior_mean=mu_train, inloop_m=m_in_ref)
            for s in seeds
        ]
        ref_C = [shrink_centroids_eb(r["C_final"], r["N_last"], mu_train, m_post_ref) for r in ref_runs]
        tr_m, va_m, va_s = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, ref_C)
        print(f"[Anchor: Simple Fix C (m_in={m_in_ref:.0f}, m_post={m_post_ref:.0f})] TrainKL={tr_m:.5f} | ValKL={va_m:.5f}+/-{va_s:.5f}")

        # Precompute hard training assignments & df for Scout 0 post-hoc ablations on Anchor
        ref_dfs, ref_hcnts, ref_C_part = [], [], []
        for r, C_ref in zip(ref_runs, ref_C):
            tr_a, _ = assign_kl(X_train, C_ref)
            df_g, hcnt = compute_cluster_docfreq(X_train, tr_a, k, floor_val)
            _, sums_h = batch_cluster_sums(X_train, tr_a, k)
            C_part = r["C_final"].copy()
            pos = hcnt > 0
            C_part[pos] = sums_h[pos] / hcnt[pos, None]
            ref_dfs.append(df_g)
            ref_hcnts.append(hcnt)
            ref_C_part.append(C_part)

        # ---------------------------------------------------------------------
        # SCOUT 0: Post-hoc Universal Coding / Ecology Ablations (on Anchor)
        # ---------------------------------------------------------------------
        print("\n--- Scout 0: Universal Coding / Ecology (Post-hoc on Simple Fix C) ---")

        # 0a: Continuation prior p_cont vs mu_train
        for alpha_mu in [0.0, 0.5, 1.0]:
            Cs = []
            for r, df_g in zip(ref_runs, ref_dfs):
                p_cont = compute_continuation_prior(df_g)
                backoff = alpha_mu * mu_train + (1.0 - alpha_mu) * p_cont
                Cs.append(shrink_centroids_eb(r["C_final"], r["N_last"], backoff, m_post_ref))
            trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs)
            print(f"  0a Backoff mix (alpha_mu={alpha_mu:.1f}, 1-a=p_cont): TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        # 0b: Literal Binary MKN (break-point test) vs Continuous-Mass MKN
        Cs_bin = [estimate_mkn_binary(df_g, floor_val) for df_g in ref_dfs]
        trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_bin)
        print(f"  0b Literal Binary MKN (break-point check):     TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        for dscale in [0.5, 1.0]:
            for m_ex in [0.0, 15.0, 30.0]:
                Cs_cmkn = [
                    estimate_mkn_continuous(r["C_final"], r["N_last"], df_g, mu_train, m_extra=m_ex, discount_scale=dscale)
                    for r, df_g in zip(ref_runs, ref_dfs)
                ]
                trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_cmkn)
                print(f"  0b Continuous MKN (scale={dscale:.1f}, m_ex={m_ex:4.1f}, mu): TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        # 0c: PYP Diversity-Adaptive Shrinkage gamma_g(T_g, N_g)
        for m_py, d_py in [(15.0, 15.0), (10.0, 25.0), (5.0, 35.0), (0.0, 35.0)]:
            Cs_pyp = [
                shrink_centroids_pyp(r["C_final"], r["N_last"], df_g, mu_train, m=m_py, d_py=d_py)
                for r, df_g in zip(ref_runs, ref_dfs)
            ]
            trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_pyp)
            print(f"  0c PYP diversity shrinkage (m={m_py:4.1f}, d_py={d_py:4.1f}): TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        # 0d: 2-Level Hierarchical Centroid-Graph Backoff (HPYP-inspired)
        best_hier_post = (np.inf, None)
        for m_loc, m_glob, tau in [
            (20.0, 15.0, 4.0),
            (30.0, 15.0, 4.0),
            (40.0, 15.0, 6.0),
            (50.0, 10.0, 6.0),
            (60.0, 10.0, 8.0),
            (40.0, 20.0, 3.0),
        ]:
            Cs_h = [
                shrink_centroids_hierarchical_graph(
                    r["C_final"], r["N_last"], mu_train, m_loc=m_loc, m_glob=m_glob, tau=tau, top_q=16
                )
                for r in ref_runs
            ]
            trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_h)
            if vam < best_hier_post[0]:
                best_hier_post = (vam, (m_loc, m_glob, tau))
            print(f"  0d Hier-Graph Post-hoc (m_loc={m_loc:4.1f}, m_g={m_glob:4.1f}, tau={tau:.1f}): TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        # 0e: In-loop Hierarchical Centroid-Graph Backoff inside Bregman e-means
        for m_loc_in, m_g_in in [(30.0, 15.0), (50.0, 15.0)]:
            runs_hi = [
                bregman_emeans_enhanced(
                    X_train, k, T, s, is_simplex, mu_train,
                    inloop_m=m_g_in, inloop_m_loc=m_loc_in, inloop_tau=6.0,
                )
                for s in seeds
            ]
            Cs_hi = [
                shrink_centroids_hierarchical_graph(
                    r["C_final"], r["N_last"], mu_train, m_loc=m_loc_in, m_glob=m_g_in, tau=6.0, top_q=16
                )
                for r in runs_hi
            ]
            trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_hi)
            print(f"  0e In-loop Hier-Graph e-means (m_loc={m_loc_in:.0f}, m_g={m_g_in:.0f}): TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        # ---------------------------------------------------------------------
        # SCOUT 1: Online Semi-Discrete OT & Full-Pass Double-Bounded OT
        # ---------------------------------------------------------------------
        print("\n--- Scout 1: Semi-Discrete OT / Double-Bounded Entropic OT ---")

        for ot_eta, m_lo in [(0.05, 26.0), (0.15, 26.0), (0.15, 35.0)]:
            runs_ot = [
                bregman_emeans_enhanced(
                    X_train, k, T, s, is_simplex, mu_train,
                    inloop_m=m_in_ref, ot_eta=ot_eta, ot_m_lo=m_lo, ot_m_hi=150.0,
                )
                for s in seeds
            ]
            Cs_ot = [shrink_centroids_eb(r["C_final"], r["N_last"], mu_train, m_post_ref) for r in runs_ot]
            trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_ot)
            min_sz = np.mean([np.min(r["N_last"]) for r in runs_ot])
            print(f"  1a Online OT e-means (eta={ot_eta:.2f}, m_lo={m_lo:.0f}) + EB: TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f} | minN={min_sz:.1f}")

        # Full-pass exact T passes: Hard Lloyd+EB vs Double-Bounded OT+EB (paired!)
        for use_ot, eps, m_lo in [(False, 0.1, 26.0), (True, 0.1, 26.0), (True, 0.05, 26.0), (True, 0.1, 35.0)]:
            runs_fp = [
                full_pass_kl_em(
                    X_train, k, T, s, is_simplex, mu_train,
                    inloop_m=30.0, use_ot=use_ot, ot_eps=eps, ot_m_lo_cnt=m_lo, ot_m_hi_cnt=150.0,
                )
                for s in seeds
            ]
            Cs_fp = [shrink_centroids_eb(r["C_final"], r["N_last"], mu_train, 30.0) for r in runs_fp]
            trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_fp)
            tag = f"DB-OT(eps={eps:.2f},lo={m_lo:.0f})" if use_ot else "Hard Full-Pass  "
            print(f"  1b {tag} + EB(30): TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        # ---------------------------------------------------------------------
        # SCOUT 2: Finite-Beta Top-r Soft Assignment (e-means & Full-Pass) + PDDP
        # ---------------------------------------------------------------------
        print("\n--- Scout 2: Top-r Finite-Beta Soft Assignment (Random Init) & PDDP ---")

        best_soft_em = (np.inf, None, None)
        for beta in [3.0, 6.0, 12.0, 25.0]:
            runs_s = [
                bregman_emeans_enhanced(
                    X_train, k, T, s, is_simplex, mu_train,
                    inloop_m=20.0, soft_beta=beta, soft_r=16, soft_last_pass=True,
                )
                for s in seeds
            ]
            for m_p in [0.0, 15.0, 30.0]:
                Cs_s = [shrink_centroids_eb(r["C_final"], r["N_last"], mu_train, m_p) for r in runs_s]
                trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_s)
                if vam < best_soft_em[0]:
                    best_soft_em = (vam, (beta, m_p), runs_s)
                print(f"  2a Soft e-means (beta={beta:4.1f}, r=16, m_in=20, m_p={m_p:4.1f}): TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f} | revs={np.mean([r['revivals_total'] for r in runs_s]):.1f}")

        # Ablate annealed-to-hard last pass vs finite-beta soft last pass (break-point test!)
        b_best, mp_best = best_soft_em[1]
        runs_sh = [
            bregman_emeans_enhanced(
                X_train, k, T, s, is_simplex, mu_train,
                inloop_m=20.0, soft_beta=b_best, soft_r=16, soft_last_pass=False,
            )
            for s in seeds
        ]
        Cs_sh = [shrink_centroids_eb(r["C_final"], r["N_last"], mu_train, 30.0) for r in runs_sh]
        trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_sh)
        print(f"  2a-ablate Soft train + HARD last-pass (beta={b_best:.1f}, m_p=30): TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        # Full-pass Soft EM (exact T passes, SAME random distinct row init)
        best_fp_soft = (np.inf, None, None)
        for beta in [4.0, 8.0, 15.0, 30.0]:
            runs_fps = [
                full_pass_kl_em(
                    X_train, k, T, s, is_simplex, mu_train,
                    inloop_m=20.0, soft_beta=beta, soft_r=16,
                )
                for s in seeds
            ]
            for m_p in [0.0, 15.0, 30.0]:
                Cs_fps = [shrink_centroids_eb(r["C_final"], r["N_last"], mu_train, m_p) for r in runs_fps]
                trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_fps)
                if vam < best_fp_soft[0]:
                    best_fp_soft = (vam, (beta, m_p), runs_fps)
                print(f"  2b Full-Pass Soft EM (beta={beta:4.1f}, r=16, m_p={m_p:4.1f}): TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        # 2c: PDDP Divisive Init (~0.25 pass) + strictly budget-matched refinement (<= T passes total!)
        pddp_inits = [pddp_bregman_init(X_train, k, s, is_simplex, mu_train) for s in seeds]
        pddp_cost = float(np.mean([p[3] for p in pddp_inits]))
        Cs_pddp0 = [shrink_centroids_eb(p[0], p[1], mu_train, 25.0) for p in pddp_inits]
        trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_pddp0)
        print(f"  2c PDDP init alone (cost={pddp_cost:.2f} pass) + EB(25): TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        # Budget-matched: subtract PDDP cost from e-means batches so total passes <= T!
        B_law, _, M_law, bpe_law = emeans_scaling_laws(n_tr, k, T)
        M_rem = max(bpe_law, int(np.floor((T - pddp_cost) * n_tr / B_law)))
        runs_pddp_em = [
            bregman_emeans_enhanced(
                X_train, k, T, s, is_simplex, mu_train,
                inloop_m=20.0, soft_beta=b_best, soft_r=16, soft_last_pass=True,
                C_init=pddp_inits[i][0], M_override=M_rem,
            )
            for i, s in enumerate(seeds)
        ]
        Cs_pddp_em = [shrink_centroids_eb(r["C_final"], r["N_last"], mu_train, mp_best) for r in runs_pddp_em]
        trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_pddp_em)
        tot_ep = pddp_cost + runs_pddp_em[0]["epochs_used"]
        print(f"  2c PDDP + Soft e-means (tot={tot_ep:.2f}<=T, beta={b_best:.1f}, m_p={mp_best:.0f}): TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        # ---------------------------------------------------------------------
        # ENABLING COMBINATIONS (Scout 2 Soft + Scout 0 Hier-Graph + Scout 1 OT)
        # ---------------------------------------------------------------------
        print("\n--- Enabling Combinations (Random Init, strictly <= T passes) ---")
        # Combo A: Best Soft e-means + Post-hoc Hier-Graph Backoff
        for m_loc, m_g, tau in [(30.0, 10.0, 6.0), (50.0, 10.0, 6.0), (40.0, 15.0, 4.0)]:
            Cs_ca = [
                shrink_centroids_hierarchical_graph(
                    r["C_final"], r["N_last"], mu_train, m_loc=m_loc, m_glob=m_g, tau=tau, top_q=16
                )
                for r in best_soft_em[2]
            ]
            trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_ca)
            print(f"  Combo A: Soft e-means(beta={b_best:.1f}) + HierGraph(ml={m_loc:.0f},mg={m_g:.0f},t={tau:.0f}): TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        # Combo B: Best Full-Pass Soft EM + Post-hoc Hier-Graph Backoff
        bfp_best, mfp_best = best_fp_soft[1]
        for m_loc, m_g, tau in [(30.0, 10.0, 6.0), (50.0, 10.0, 6.0)]:
            Cs_cb = [
                shrink_centroids_hierarchical_graph(
                    r["C_final"], r["N_last"], mu_train, m_loc=m_loc, m_glob=m_g, tau=tau, top_q=16
                )
                for r in best_fp_soft[2]
            ]
            trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_cb)
            print(f"  Combo B: FullPass SoftEM(beta={bfp_best:.1f}) + HierGraph(ml={m_loc:.0f},mg={m_g:.0f}): TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        # Combo C: Full-Pass Soft EM + Double-Bounded OT + Hier-Graph Backoff
        runs_cc = [
            full_pass_kl_em(
                X_train, k, T, s, is_simplex, mu_train,
                inloop_m=20.0, soft_beta=bfp_best, soft_r=16,
                use_ot=True, ot_eps=0.1, ot_m_lo_cnt=26.0, ot_m_hi_cnt=150.0,
            )
            for s in seeds
        ]
        Cs_cc_eb = [shrink_centroids_eb(r["C_final"], r["N_last"], mu_train, mfp_best) for r in runs_cc]
        trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_cc_eb)
        print(f"  Combo C1: FullPass SoftEM(beta={bfp_best:.1f}) + DB-OT + EB({mfp_best:.0f}): TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        Cs_cc_hg = [
            shrink_centroids_hierarchical_graph(
                r["C_final"], r["N_last"], mu_train, m_loc=40.0, m_glob=10.0, tau=6.0, top_q=16
            )
            for r in runs_cc
        ]
        trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_cc_hg)
        print(f"  Combo C2: FullPass SoftEM(beta={bfp_best:.1f}) + DB-OT + HierGraph: TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        # Combo D: Soft e-means + In-loop Hier-Graph + Post-hoc Hier-Graph
        runs_cd = [
            bregman_emeans_enhanced(
                X_train, k, T, s, is_simplex, mu_train,
                inloop_m=15.0, inloop_m_loc=30.0, inloop_tau=6.0,
                soft_beta=b_best, soft_r=16, soft_last_pass=True,
            )
            for s in seeds
        ]
        Cs_cd = [
            shrink_centroids_hierarchical_graph(
                r["C_final"], r["N_last"], mu_train, m_loc=40.0, m_glob=10.0, tau=6.0, top_q=16
            )
            for r in runs_cd
        ]
        trm, vam, vas = eval_seeds(X_train, X_val, x_phi_tr, x_phi_va, Cs_cd)
        print(f"  Combo D: Soft e-means + InLoop/Post HierGraph: TrainKL={trm:.5f} | ValKL={vam:.5f}+/-{vas:.5f}")

        # Quick residual diagnostic on best random-init Soft e-means at seed 0
        if T == 3:
            C_diag = shrink_centroids_eb(best_soft_em[2][0]["C_final"], best_soft_em[2][0]["N_last"], mu_train, mp_best)
            _, tr_pts, tr_a, _ = evaluate_kl(X_train, C_diag, x_phi_tr)
            _, va_pts, va_a, _ = evaluate_kl(X_val, C_diag, x_phi_va)
            decompose_kl_residuals(
                X_train, X_val, C_diag, tr_a, va_a, va_pts, tr_pts,
                mu_train, 1e-10, f"Best Soft e-means (beta={b_best:.1f}, m_p={mp_best:.0f}, T=3, seed=0)"
            )

    print(f"\nTotal runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
```

