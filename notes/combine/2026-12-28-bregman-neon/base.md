```python
import time
import numpy as np
from scipy import sparse

# =============================================================================
# Reusable KL / Bregman Utilities
# =============================================================================

EPS_LOG = 1e-30
EPS_PROJ = 1e-12


def kl_phi(X: np.ndarray) -> np.ndarray:
    """Negative entropy potential phi(x) = sum_v (x_v log x_v - x_v) per row."""
    X_safe = np.maximum(X, EPS_LOG)
    return np.sum(X_safe * np.log(X_safe) - X, axis=1)


def kl_dual_params(C: np.ndarray):
    """Dual parameters theta = log(C), b = -sum_v C_v for generalized KL."""
    theta = np.log(np.maximum(C, EPS_LOG))
    b = -np.sum(C, axis=1)
    return theta, b


def assign_kl(X: np.ndarray, C: np.ndarray, theta=None, b=None):
    """Fast BLAS assignment a(x) = argmax_j (<x, log c_j> - sum c_j)."""
    if theta is None or b is None:
        theta, b = kl_dual_params(C)
    scores = X @ theta.T
    scores += b[None, :]
    assign = np.argmax(scores, axis=1)
    best_scores = scores[np.arange(X.shape[0]), assign]
    return assign, best_scores


def evaluate_kl(X: np.ndarray, C: np.ndarray, x_phi: np.ndarray = None):
    """Return mean KL, per-point KL, assignments, and cluster counts."""
    if x_phi is None:
        x_phi = kl_phi(X)
    assign, best_scores = assign_kl(X, C)
    per_point = np.maximum(x_phi - best_scores, 0.0)
    counts = np.bincount(assign, minlength=C.shape[0])
    return float(np.mean(per_point)), per_point, assign, counts


def project_omega(C: np.ndarray, is_simplex: bool) -> np.ndarray:
    """Project centroids onto Omega (simplex or positive orthant)."""
    C_proj = np.maximum(C, EPS_PROJ)
    if is_simplex:
        C_proj = C_proj / np.sum(C_proj, axis=-1, keepdims=True)
    return C_proj


def batch_cluster_sums(X_b: np.ndarray, assign: np.ndarray, k: int):
    """Fast sparse accumulation of cluster counts n_j and sums s_j."""
    B = X_b.shape[0]
    counts = np.bincount(assign, minlength=k).astype(np.float64)
    H = sparse.csr_matrix(
        (np.ones(B, dtype=X_b.dtype), (assign, np.arange(B))),
        shape=(k, B),
    )
    sums = np.asarray(H @ X_b, dtype=np.float64)
    return counts, sums


def pow2_nearest(x: float) -> int:
    return int(2 ** round(np.log2(max(x, 1.0))))


def emeans_scaling_laws(n: int, k: int, T: float):
    """Paper Appendix C scaling laws (throughput law for d > 16)."""
    c = 0.014486
    B_raw = c * (k ** -0.023788) * (n ** 1.028066) * (T ** 0.900220)
    B_cap = pow2_nearest(n / 2.0)
    B = min(pow2_nearest(B_raw), B_cap)
    B = max(1, B)
    alpha0 = 1.1171 * (k ** -0.5596) * (B ** 0.9644) * (n ** -0.4310) * (T ** -0.1379)
    alpha0 = float(np.clip(alpha0, 1e-4, 1.0))
    batches_per_epoch = n // B
    M = int(round(T * batches_per_epoch))
    return B, alpha0, M, batches_per_epoch


def make_rngs(seed: int):
    """Independent RNG streams for init, epoch shuffling, and revival."""
    ss = np.random.SeedSequence(seed)
    c_init, c_batch, c_rev = ss.spawn(3)
    return (
        np.random.default_rng(c_init),
        np.random.default_rng(c_batch),
        np.random.default_rng(c_rev),
    )


def init_distinct_rows(X: np.ndarray, k: int, rng_init: np.random.Generator) -> np.ndarray:
    idx = rng_init.choice(X.shape[0], size=k, replace=False)
    return X[idx].astype(np.float64, copy=True)


# =============================================================================
# Methods: Bregman e-means, Simple In-Loop/Post-Hoc Shrinkage, Sculley, Lloyd
# =============================================================================

def bregman_emeans(
    X: np.ndarray,
    k: int,
    T: float,
    seed: int,
    is_simplex: bool,
    X_val: np.ndarray = None,
    x_phi_train: np.ndarray = None,
    x_phi_val: np.ndarray = None,
    prior_mean: np.ndarray = None,
    inloop_m: float = 0.0,
    inloop_lam: float = 0.0,
    record_epochs: bool = False,
):
    """
    Exact Algorithm 1 + Appendix C Bregman e-means for KL divergence.
    Optional simple conventional in-loop shrinkage:
      - inloop_m > 0: Dirichlet pseudo-count toward prior_mean:
            c_assign = (S_eff + m * mu) / (N_eff + m)
        where S_eff, N_eff are scaled to approximate effective sample count.
      - inloop_lam > 0: fixed convex mix (1 - lam) * c + lam * mu.
    """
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

    revivals_total = 0
    revivals_last_pass = 0
    revivals_per_epoch = []
    epoch_rev = 0
    epoch_trace = []

    perm = None
    batch_in_epoch = 0

    for t in range(M):
        if batch_in_epoch == 0:
            perm = rng_batch.permutation(n)
        start = batch_in_epoch * B
        idx = perm[start : start + B]
        batch_in_epoch += 1

        X_b = X[idx]

        # Optional simple conventional in-loop shrinkage before dual transform
        if prior_mean is not None and (inloop_m > 0.0 or inloop_lam > 0.0):
            if inloop_m > 0.0:
                # N is EMA of per-batch counts; scale by bpe to match full-epoch count
                n_est = N * bpe
                w = n_est / (n_est + inloop_m)
                C_assign = w[:, None] * C + (1.0 - w)[:, None] * prior_mean[None, :]
            else:
                C_assign = (1.0 - inloop_lam) * C + inloop_lam * prior_mean[None, :]
        else:
            C_assign = C

        assign, _ = assign_kl(X_b, C_assign)
        n_j, s_j = batch_cluster_sums(X_b, assign, k)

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
                    if w_sum <= 0.0:
                        donor = int(rng_rev.integers(0, k))
                    else:
                        donor = int(rng_rev.choice(k, p=weights / w_sum))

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

                    revivals_total += 1
                    epoch_rev += 1
                    if t >= last_pass_start:
                        revivals_last_pass += 1

        if batch_in_epoch == bpe:
            revivals_per_epoch.append(epoch_rev)
            epoch_rev = 0
            batch_in_epoch = 0
            if record_epochs and X_val is not None:
                tr_kl, _, _, _ = evaluate_kl(X, C, x_phi_train)
                va_kl, _, _, _ = evaluate_kl(X_val, C, x_phi_val)
                epoch_trace.append((len(revivals_per_epoch), tr_kl, va_kl))

    # Finalization (Algorithm 1 line 13)
    C_final = C.copy()
    has_last = N_last > 0.0
    C_final[has_last] = S_last[has_last] / N_last[has_last, None]

    return {
        "C_final": C_final,
        "C_ema": C,
        "N_last": N_last,
        "S_last": S_last,
        "N_ema": N,
        "B": B,
        "alpha0": alpha0,
        "M": M,
        "bpe": bpe,
        "epochs_used": (M * B) / n,
        "revivals_total": revivals_total,
        "revivals_last_pass": revivals_last_pass,
        "revivals_per_epoch": revivals_per_epoch,
        "epoch_trace": epoch_trace,
    }


def shrink_centroids_eb(C_raw: np.ndarray, counts: np.ndarray, mu: np.ndarray, m: float) -> np.ndarray:
    """Empirical Bayes / Dirichlet shrinkage toward global mean mu with pseudo-count m."""
    if m <= 0.0:
        return C_raw
    w = counts / (counts + m)
    return w[:, None] * C_raw + (1.0 - w)[:, None] * mu[None, :]


def shrink_centroids_mix(C_raw: np.ndarray, mu: np.ndarray, lam: float) -> np.ndarray:
    """Uniform convex mix (1 - lam) * C + lam * mu."""
    if lam <= 0.0:
        return C_raw
    return (1.0 - lam) * C_raw + lam * mu[None, :]


def sculley_minibatch_kl(
    X: np.ndarray,
    k: int,
    T: float,
    seed: int,
    is_simplex: bool,
    B: int,
    use_revival: bool = False,
):
    """Appendix C Sculley mini-batch Bregman clustering (cumulative means)."""
    n, d = X.shape
    bpe = n // B
    M = int(round(T * bpe))
    rng_init, rng_batch, rng_rev = make_rngs(seed)

    C = init_distinct_rows(X, k, rng_init)
    counts = np.zeros(k, dtype=np.float64)
    sums = np.zeros((k, d), dtype=np.float64)
    rate = np.full(k, 1e-10, dtype=np.float64)

    delta = 2.0 ** -7
    signs = np.where((np.arange(d) % 2) == 0, 1.0, -1.0)
    revivals = 0

    perm = None
    batch_in_epoch = 0
    for t in range(M):
        if batch_in_epoch == 0:
            perm = rng_batch.permutation(n)
        idx = perm[batch_in_epoch * B : (batch_in_epoch + 1) * B]
        batch_in_epoch = (batch_in_epoch + 1) % bpe

        X_b = X[idx]
        assign, _ = assign_kl(X_b, C)
        n_j, s_j = batch_cluster_sums(X_b, assign, k)

        counts += n_j
        sums += s_j
        pos = counts > 0.0
        C[pos] = sums[pos] / counts[pos, None]

        # Per-batch count rate for optional revival
        rate = counts / (t + 1.0)
        if use_revival and (t + 1) % 5 == 0:
            r_bar = float(np.mean(rate))
            dead = np.where(rate < 0.1 * r_bar)[0]
            for j in dead:
                w = np.where(rate >= 0.1 * r_bar, rate, 0.0)
                w_sum = float(np.sum(w))
                donor = int(rng_rev.choice(k, p=w / w_sum)) if w_sum > 0 else int(rng_rev.integers(0, k))
                c_d = C[donor].copy()
                c_d_new = project_omega(c_d * (1.0 + delta * signs), is_simplex)
                c_j_new = project_omega(c_d * (1.0 - delta * signs), is_simplex)
                half_c = 0.5 * counts[donor]
                counts[donor] = half_c
                sums[donor] = half_c * c_d_new
                C[donor] = c_d_new
                counts[j] = half_c
                sums[j] = half_c * c_j_new
                C[j] = c_j_new
                rate = counts / (t + 1.0)
                revivals += 1

    return {
        "C_final": C,
        "counts": counts,
        "revivals": revivals,
        "B": B,
        "epochs_used": (M * B) / n,
    }


def bregman_lloyd_kl(
    X: np.ndarray,
    k: int,
    n_iters: int,
    seed: int,
    is_simplex: bool,
):
    """Batch Bregman Lloyd with proportional donor splitting for empty clusters."""
    n, d = X.shape
    rng_init, _, rng_rev = make_rngs(seed)
    C = init_distinct_rows(X, k, rng_init)
    delta = 2.0 ** -7
    signs = np.where((np.arange(d) % 2) == 0, 1.0, -1.0)
    reseeds = 0

    for _ in range(n_iters):
        assign, _ = assign_kl(X, C)
        counts, sums = batch_cluster_sums(X, assign, k)
        pos = counts > 0.0
        C[pos] = sums[pos] / counts[pos, None]

        empty = np.where(~pos)[0]
        if empty.size > 0:
            for j in empty:
                w = np.where(counts > 1.0, counts, 0.0)
                if np.sum(w) <= 0.0:
                    w = counts
                donor = int(rng_rev.choice(k, p=w / np.sum(w)))
                c_d = C[donor].copy()
                C[donor] = project_omega(c_d * (1.0 + delta * signs), is_simplex)
                C[j] = project_omega(c_d * (1.0 - delta * signs), is_simplex)
                counts[donor] *= 0.5
                counts[j] = counts[donor]
                reseeds += 1

    return {"C_final": C, "counts": counts, "reseeds": reseeds}


# =============================================================================
# Diagnostics
# =============================================================================

def decompose_kl_residuals(
    X_train: np.ndarray,
    X_val: np.ndarray,
    C: np.ndarray,
    train_assign: np.ndarray,
    val_assign: np.ndarray,
    val_kl_pts: np.ndarray,
    train_kl_pts: np.ndarray,
    mu: np.ndarray,
    floor_thresh: float,
    label: str,
):
    """Detailed residual decomposition on validation set."""
    k, d = C.shape
    tr_counts = np.bincount(train_assign, minlength=k)
    va_counts = np.bincount(val_assign, minlength=k)

    # 1. Cluster size distribution & effective number of clusters
    p_tr = tr_counts / max(np.sum(tr_counts), 1)
    p_tr_nz = p_tr[p_tr > 0]
    k_eff_tr = float(np.exp(-np.sum(p_tr_nz * np.log(p_tr_nz))))
    p_va = va_counts / max(np.sum(va_counts), 1)
    p_va_nz = p_va[p_va > 0]
    k_eff_va = float(np.exp(-np.sum(p_va_nz * np.log(p_va_nz))))

    print(f"\n--- Residual Diagnostic: {label} ---")
    print(
        f"Train clusters: active={np.sum(tr_counts > 0)}/{k}, "
        f"k_eff={k_eff_tr:.1f}, "
        f"size q[0,10,25,50,75,90,100]={np.percentile(tr_counts, [0,10,25,50,75,90,100]).astype(int).tolist()}"
    )
    print(
        f"Val clusters:   active={np.sum(va_counts > 0)}/{k}, "
        f"k_eff={k_eff_va:.1f}, "
        f"val_in_empty_train={int(np.sum(va_counts[tr_counts == 0]))}"
    )

    # 2. Breakdown by training cluster size bucket
    buckets = [(0, 0), (1, 10), (11, 25), (26, 50), (51, 100), (101, 250), (251, 10**9)]
    print("By train cluster size bucket:")
    print(f"  {'Bucket':>10} {'#Clust':>6} {'TrPts':>6} {'VaPts':>6} {'TrKL':>8} {'VaKL':>8} {'Gap':>8} {'%VaErr':>7}")
    total_va_err = float(np.sum(val_kl_pts))
    for lo, hi in buckets:
        mask_c = (tr_counts >= lo) & (tr_counts <= hi)
        if not np.any(mask_c):
            continue
        tr_m = mask_c[train_assign]
        va_m = mask_c[val_assign]
        tr_mean = float(np.mean(train_kl_pts[tr_m])) if np.any(tr_m) else np.nan
        va_mean = float(np.mean(val_kl_pts[va_m])) if np.any(va_m) else np.nan
        pct = 100.0 * float(np.sum(val_kl_pts[va_m])) / max(total_va_err, 1e-12)
        bname = f"{lo}" if lo == hi else (f">{lo-1}" if hi > 10**6 else f"{lo}-{hi}")
        print(
            f"  {bname:>10} {int(np.sum(mask_c)):6d} {int(np.sum(tr_m)):6d} {int(np.sum(va_m)):6d} "
            f"{tr_mean:8.4f} {va_mean:8.4f} {va_mean - tr_mean:8.4f} {pct:6.1f}%"
        )

    # 3. Coordinate-wise decomposition of Val KL:
    # Check which features are "present" (above row floor) in X_val and in the assigned cluster's training docs
    tr_row_min = np.min(X_train, axis=1, keepdims=True)
    va_row_min = np.min(X_val, axis=1, keepdims=True)
    tr_present = X_train > (tr_row_min + floor_thresh)
    va_present = X_val > (va_row_min + floor_thresh)

    # Count how many training docs in each cluster have feature v present
    H_tr = sparse.csr_matrix(
        (np.ones(X_train.shape[0], dtype=np.float64), (train_assign, np.arange(X_train.shape[0]))),
        shape=(k, X_train.shape[0]),
    )
    clust_word_docfreq = np.asarray(H_tr @ tr_present.astype(np.float64))  # (k, d)

    C_va = np.maximum(C[val_assign], EPS_LOG)
    X_va_s = np.maximum(X_val, EPS_LOG)
    elem_kl = X_va_s * np.log(X_va_s / C_va) - X_val + C_va  # (n_val, d)

    assigned_df = clust_word_docfreq[val_assign]  # (n_val, d)
    m_unseen_in_clust = va_present & (assigned_df == 0)
    m_rare_in_clust = va_present & (assigned_df >= 1) & (assigned_df <= 2)
    m_seen_in_clust = va_present & (assigned_df >= 3)
    m_absent_in_doc = ~va_present

    mean_total = float(np.mean(np.sum(elem_kl, axis=1)))
    c_unseen = float(np.mean(np.sum(elem_kl * m_unseen_in_clust, axis=1)))
    c_rare = float(np.mean(np.sum(elem_kl * m_rare_in_clust, axis=1)))
    c_seen = float(np.mean(np.sum(elem_kl * m_seen_in_clust, axis=1)))
    c_absent = float(np.mean(np.sum(elem_kl * m_absent_in_doc, axis=1)))
    print("Coordinate-wise Val KL decomposition (sum across 2000 features):")
    print(
        f"  Total={mean_total:.4f} | "
        f"Present-in-doc & Unseen-in-cluster(df=0)={c_unseen:.4f} ({100*c_unseen/mean_total:5.1f}%) | "
        f"df=1..2={c_rare:.4f} ({100*c_rare/mean_total:5.1f}%) | "
        f"df>=3={c_seen:.4f} ({100*c_seen/mean_total:5.1f}%) | "
        f"Absent-in-doc={c_absent:.4f} ({100*c_absent/mean_total:5.1f}%)"
    )

    # 4. Feature-frequency (vocab head vs mid vs tail) decomposition on Val KL
    vocab_df = np.sum(tr_present, axis=0)
    order = np.argsort(-vocab_df)
    top200 = order[:200]
    mid600 = order[200:800]
    tail1200 = order[800:]
    e_top = float(np.mean(np.sum(elem_kl[:, top200], axis=1)))
    e_mid = float(np.mean(np.sum(elem_kl[:, mid600], axis=1)))
    e_tail = float(np.mean(np.sum(elem_kl[:, tail1200], axis=1)))
    print(
        f"By vocab freq rank: top200={e_top:.4f} ({100*e_top/mean_total:4.1f}%), "
        f"mid200-800={e_mid:.4f} ({100*e_mid/mean_total:4.1f}%), "
        f"tail800-2000={e_tail:.4f} ({100*e_tail/mean_total:4.1f}%)"
    )

    # 5. Document active-word count quartiles (short vs long val docs)
    va_nnz = np.sum(va_present, axis=1)
    q_edges = np.percentile(va_nnz, [0, 25, 50, 75, 100])
    parts = []
    for qi in range(4):
        lo, hi = q_edges[qi], q_edges[qi + 1]
        m = (va_nnz >= lo) & (va_nnz <= hi if qi == 3 else va_nnz < hi)
        parts.append(f"Q{qi+1}(nnz {int(lo)}-{int(hi)}): {np.mean(val_kl_pts[m]):.4f}")
    print("Val KL by doc nnz quartile: " + " | ".join(parts))

    # 6. Pairwise centroid similarity / redundancy & distance to global mean
    c_phi = kl_phi(C)
    theta_c, b_c = kl_dual_params(C)
    # Pairwise KL(C_i || C_j)
    pair_kl = np.maximum(c_phi[:, None] - (C @ theta_c.T + b_c[None, :]), 0.0)
    np.fill_diagonal(pair_kl, np.inf)
    nn_kl = np.min(pair_kl, axis=1)
    kl_to_mu = np.maximum(c_phi - (C @ np.log(np.maximum(mu, EPS_LOG)) - np.sum(mu)), 0.0)
    print(
        f"Centroid geometry: NN-KL q[10,50,90]={np.percentile(nn_kl, [10,50,90]).round(4).tolist()}, "
        f"frac(NN-KL<0.05)={np.mean(nn_kl < 0.05):.3f}, "
        f"KL(C||mu) q[10,50,90]={np.percentile(kl_to_mu, [10,50,90]).round(4).tolist()}"
    )

    # 7. Per-cluster heterogeneity: optimal shrinkage lambda_j* per cluster on Val (oracle diagnostic)
    # Using exact training partition centroids C_part vs mu
    H_tr_sum = np.asarray(H_tr @ X_train, dtype=np.float64)
    C_part = np.where(tr_counts[:, None] > 0, H_tr_sum / np.maximum(tr_counts[:, None], 1.0), mu[None, :])
    lams = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.95, 1.0])
    # Evaluate for each active val cluster which lambda minimizes its val KL (fixed assignment)
    best_lams = []
    best_lam_kl_sum = 0.0
    fixed_lam_kls = np.zeros(len(lams))
    x_phi_va = kl_phi(X_val)
    for j in range(k):
        idx_v = np.where(val_assign == j)[0]
        if idx_v.size == 0:
            continue
        X_vj = X_val[idx_v]
        phi_vj = x_phi_va[idx_v]
        C_grid = (1.0 - lams[:, None]) * C_part[j][None, :] + lams[:, None] * mu[None, :]
        th_g, b_g = kl_dual_params(C_grid)
        kls_grid = np.sum(np.maximum(phi_vj[:, None] - (X_vj @ th_g.T + b_g[None, :]), 0.0), axis=0)
        fixed_lam_kls += kls_grid
        best_i = int(np.argmin(kls_grid))
        best_lams.append(lams[best_i])
        best_lam_kl_sum += float(kls_grid[best_i])
    best_global_lam_kl = float(np.min(fixed_lam_kls)) / X_val.shape[0]
    best_global_lam = float(lams[int(np.argmin(fixed_lam_kls))])
    oracle_per_clust_kl = best_lam_kl_sum / X_val.shape[0]
    print(
        f"Fixed-assign shrinkage heterogeneity (on C_part): "
        f"best_global_lam={best_global_lam:.2f} -> ValKL={best_global_lam_kl:.4f} | "
        f"oracle_per_cluster_lam -> ValKL={oracle_per_clust_kl:.4f} "
        f"(spread q[10,50,90]={np.percentile(best_lams, [10,50,90]).round(2).tolist()})"
    )


# =============================================================================
# Main Experiment: Inspect Data, Run Baseline, Simple Fix, Residual Diagnostics
# =============================================================================

def main():
    t0 = time.time()
    data = np.load("data.npz")
    print("data.npz keys:", list(data.keys()))
    X_train = np.asarray(data["train"], dtype=np.float64)
    X_val = np.asarray(data["val"], dtype=np.float64)

    n_tr, d = X_train.shape
    n_va = X_val.shape[0]
    tr_row_sums = np.sum(X_train, axis=1)
    va_row_sums = np.sum(X_val, axis=1)
    is_simplex = bool(np.allclose(tr_row_sums, 1.0, atol=1e-4))

    tr_row_min = np.min(X_train, axis=1)
    tr_row_max = np.max(X_train, axis=1)
    # Estimate smoothing floor threshold relative to row min
    floor_thresh = 1e-10
    nnz_tr = np.sum(X_train > (tr_row_min[:, None] + floor_thresh), axis=1)
    nnz_va = np.sum(X_val > (np.min(X_val, axis=1)[:, None] + floor_thresh), axis=1)

    print(
        f"Train shape={X_train.shape} (raw dtype={data['train'].dtype}), "
        f"Val shape={X_val.shape} (raw dtype={data['val'].dtype})"
    )
    print(
        f"Row sums train=[{tr_row_sums.min():.6f}, {tr_row_sums.max():.6f}], "
        f"val=[{va_row_sums.min():.6f}, {va_row_sums.max():.6f}], is_simplex={is_simplex}"
    )
    print(
        f"Train entry min={X_train.min():.3e}, max={X_train.max():.4f}, "
        f"row_min q[0,50,100]={np.percentile(tr_row_min, [0,50,100]).tolist()}"
    )
    print(
        f"Active words/doc (>row_min): train q[0,25,50,75,100]={np.percentile(nnz_tr, [0,25,50,75,100]).astype(int).tolist()}, "
        f"val q[0,25,50,75,100]={np.percentile(nnz_va, [0,25,50,75,100]).astype(int).tolist()}"
    )

    x_phi_train = kl_phi(X_train)
    x_phi_val = kl_phi(X_val)
    mu_train = np.mean(X_train, axis=0)
    u_unif = np.full(d, np.mean(tr_row_sums) / d, dtype=np.float64)

    k1_tr, _, _, _ = evaluate_kl(X_train, mu_train[None, :], x_phi_train)
    k1_va, _, _, _ = evaluate_kl(X_val, mu_train[None, :], x_phi_val)
    print(f"k=1 global mean baseline: Train KL={k1_tr:.5f}, Val KL={k1_va:.5f}")

    k = 256
    seeds = [0, 1, 2]
    budgets = [3, 5]

    for T in budgets:
        B, alpha0, M, bpe = emeans_scaling_laws(n_tr, k, T)
        print(
            f"\n====================================================================\n"
            f"BUDGET T={T} (k={k}): B={B}, alpha0={alpha0:.4f}, bpe={bpe}, M={M}, "
            f"eff_epochs={M*B/n_tr:.3f}, dropped/epoch={n_tr - bpe*B} ({100*(n_tr-bpe*B)/n_tr:.1f}%)\n"
            f"===================================================================="
        )

        # ---------------------------------------------------------------------
        # 1. Paper Baseline: Bregman e-means (Algorithm 1)
        # ---------------------------------------------------------------------
        base_runs = []
        tr_kls, va_kls, ema_va_kls, fullrefit_va_kls = [], [], [], []
        revs_tot, revs_last = [], []
        for s in seeds:
            res = bregman_emeans(
                X_train, k, T, s, is_simplex,
                X_val=X_val, x_phi_train=x_phi_train, x_phi_val=x_phi_val,
                record_epochs=True,
            )
            tr_kl, tr_pts, tr_a, tr_cnt = evaluate_kl(X_train, res["C_final"], x_phi_train)
            va_kl, va_pts, va_a, va_cnt = evaluate_kl(X_val, res["C_final"], x_phi_val)
            ema_va, _, _, _ = evaluate_kl(X_val, res["C_ema"], x_phi_val)

            # Diagnostic only (+1 pass): exact full-train centroid refit on baseline's final partition
            _, sums_full = batch_cluster_sums(X_train, tr_a, k)
            C_refit = res["C_final"].copy()
            pos_full = tr_cnt > 0
            C_refit[pos_full] = sums_full[pos_full] / tr_cnt[pos_full, None]
            refit_va, _, _, _ = evaluate_kl(X_val, C_refit, x_phi_val)

            tr_kls.append(tr_kl)
            va_kls.append(va_kl)
            ema_va_kls.append(ema_va)
            fullrefit_va_kls.append(refit_va)
            revs_tot.append(res["revivals_total"])
            revs_last.append(res["revivals_last_pass"])
            base_runs.append((res, tr_kl, va_kl, tr_pts, va_pts, tr_a, va_a, tr_cnt, C_refit))

        print(
            f"[Baseline Bregman e-means] "
            f"TrainKL={np.mean(tr_kls):.5f}+/-{np.std(tr_kls):.5f} | "
            f"ValKL={np.mean(va_kls):.5f}+/-{np.std(va_kls):.5f} | "
            f"Gap={np.mean(va_kls)-np.mean(tr_kls):.5f} | "
            f"EMA_ValKL={np.mean(ema_va_kls):.5f} | "
            f"FullRefit_ValKL={np.mean(fullrefit_va_kls):.5f} | "
            f"Revs={np.mean(revs_tot):.1f} (last_pass={np.mean(revs_last):.1f})"
        )
        # Print epoch trajectory (mean across seeds) to check early stopping
        n_ep = len(base_runs[0][0]["epoch_trace"])
        ep_str = []
        for ei in range(n_ep):
            etr = np.mean([r[0]["epoch_trace"][ei][1] for r in base_runs])
            eva = np.mean([r[0]["epoch_trace"][ei][2] for r in base_runs])
            ep_str.append(f"ep{ei+1}: tr={etr:.4f}/va={eva:.4f}")
        print("  Epoch trajectory (EMA C): " + " | ".join(ep_str))

        # ---------------------------------------------------------------------
        # 2. Reference Baselines from Paper: Sculley mini-batch & Lloyd
        # ---------------------------------------------------------------------
        print("[Paper Reference: Sculley mini-batch (same nominal T)]")
        best_sculley = None
        for b_mult in [0.25, 1.0, 4.0]:
            B_sc = max(1, int(round(B * b_mult)))
            if B_sc > n_tr // 2:
                continue
            for use_rev in [False, True]:
                sc_tr, sc_va = [], []
                for s in seeds:
                    r_sc = sculley_minibatch_kl(X_train, k, T, s, is_simplex, B=B_sc, use_revival=use_rev)
                    trk, _, _, _ = evaluate_kl(X_train, r_sc["C_final"], x_phi_train)
                    vak, _, _, _ = evaluate_kl(X_val, r_sc["C_final"], x_phi_val)
                    sc_tr.append(trk)
                    sc_va.append(vak)
                m_va = float(np.mean(sc_va))
                if best_sculley is None or m_va < best_sculley[0]:
                    best_sculley = (m_va, float(np.std(sc_va)), float(np.mean(sc_tr)), B_sc, use_rev)
                print(
                    f"  Sculley B={B_sc:4d} rev={str(use_rev):5s}: "
                    f"TrainKL={np.mean(sc_tr):.5f} | ValKL={m_va:.5f}+/-{np.std(sc_va):.5f}"
                )

        # Batch Lloyd at exact same budget T passes (and diagnostic ceiling @25)
        for ll_iters in [T, 25]:
            ll_tr, ll_va = [], []
            for s in seeds:
                r_ll = bregman_lloyd_kl(X_train, k, ll_iters, s, is_simplex)
                trk, _, _, _ = evaluate_kl(X_train, r_ll["C_final"], x_phi_train)
                vak, _, _, _ = evaluate_kl(X_val, r_ll["C_final"], x_phi_val)
                ll_tr.append(trk)
                ll_va.append(vak)
            tag = "same-budget" if ll_iters == T else "ceiling-diag"
            print(
                f"  Lloyd@{ll_iters:2d} ({tag:12s}): "
                f"TrainKL={np.mean(ll_tr):.5f} | ValKL={np.mean(ll_va):.5f}+/-{np.std(ll_va):.5f}"
            )

        # ---------------------------------------------------------------------
        # 3. Simplest Conventional Fixes (Post-hoc & In-loop Prior Shrinkage)
        # ---------------------------------------------------------------------
        print("[Simple Fix A: Post-hoc Dirichlet/EB shrinkage on baseline e-means C_final -> mu_train]")
        m_grid = [0.0, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0, 80.0, 120.0]
        best_post_eb = (np.inf, None)
        for m in m_grid:
            v_list, t_list = [], []
            for res, _, _, _, _, _, _, _, _ in base_runs:
                C_s = shrink_centroids_eb(res["C_final"], res["N_last"], mu_train, m)
                trk, _, _, _ = evaluate_kl(X_train, C_s, x_phi_train)
                vak, _, _, _ = evaluate_kl(X_val, C_s, x_phi_val)
                t_list.append(trk)
                v_list.append(vak)
            mv = float(np.mean(v_list))
            if mv < best_post_eb[0]:
                best_post_eb = (mv, m, float(np.std(v_list)), float(np.mean(t_list)))
            print(f"  m={m:5.1f}: TrainKL={np.mean(t_list):.5f} | ValKL={mv:.5f}+/-{np.std(v_list):.5f}")

        print("[Simple Fix B: Post-hoc uniform convex mix (1-lam)*C_final + lam*mu_train]")
        lam_grid = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6]
        best_post_mix = (np.inf, None)
        for lam in lam_grid:
            v_list, t_list = [], []
            for res, _, _, _, _, _, _, _, _ in base_runs:
                C_s = shrink_centroids_mix(res["C_final"], mu_train, lam)
                trk, _, _, _ = evaluate_kl(X_train, C_s, x_phi_train)
                vak, _, _, _ = evaluate_kl(X_val, C_s, x_phi_val)
                t_list.append(trk)
                v_list.append(vak)
            mv = float(np.mean(v_list))
            if mv < best_post_mix[0]:
                best_post_mix = (mv, lam, float(np.std(v_list)), float(np.mean(t_list)))
            print(f"  lam={lam:4.2f}: TrainKL={np.mean(t_list):.5f} | ValKL={mv:.5f}+/-{np.std(v_list):.5f}")

        # Quick check: shrink toward uniform u vs global mean mu_train
        u_vals = []
        for lam in [0.05, 0.1, 0.2, 0.3]:
            vl = [evaluate_kl(X_val, shrink_centroids_mix(r[0]["C_final"], u_unif, lam), x_phi_val)[0] for r in base_runs]
            u_vals.append(f"lam={lam}:{np.mean(vl):.5f}")
        print("  (Check post-hoc mix toward uniform 1/d: " + ", ".join(u_vals) + ")")

        print("[Simple Fix C: In-loop EB shrinkage during e-means + post-hoc EB finalization]")
        best_inloop = (np.inf, None, None)
        best_inloop_runs = None
        for m_in in [5.0, 15.0, 30.0, 60.0]:
            in_runs = []
            for s in seeds:
                r_in = bregman_emeans(
                    X_train, k, T, s, is_simplex,
                    prior_mean=mu_train, inloop_m=m_in,
                )
                in_runs.append(r_in)
            for m_post in [0.0, m_in, 15.0, 30.0]:
                v_list, t_list = [], []
                for r_in in in_runs:
                    C_s = shrink_centroids_eb(r_in["C_final"], r_in["N_last"], mu_train, m_post)
                    trk, _, _, _ = evaluate_kl(X_train, C_s, x_phi_train)
                    vak, _, _, _ = evaluate_kl(X_val, C_s, x_phi_val)
                    t_list.append(trk)
                    v_list.append(vak)
                mv = float(np.mean(v_list))
                if mv < best_inloop[0]:
                    best_inloop = (mv, m_in, m_post, float(np.std(v_list)), float(np.mean(t_list)))
                    best_inloop_runs = (in_runs, m_post)
                print(
                    f"  m_in={m_in:4.1f}, m_post={m_post:4.1f}: "
                    f"TrainKL={np.mean(t_list):.5f} | ValKL={mv:.5f}+/-{np.std(v_list):.5f} | "
                    f"Revs={np.mean([r['revivals_total'] for r in in_runs]):.1f}"
                )

        # Also check best Sculley + post-hoc EB shrinkage and Lloyd@T,25 + post-hoc EB shrinkage
        _, _, _, best_B_sc, best_rev_sc = best_sculley
        sc_shrunk_best = (np.inf, None)
        sc_runs = [sculley_minibatch_kl(X_train, k, T, s, is_simplex, B=best_B_sc, use_revival=best_rev_sc) for s in seeds]
        for m in [0.0, 5.0, 15.0, 30.0, 50.0]:
            vl = [evaluate_kl(X_val, shrink_centroids_eb(r["C_final"], r["counts"], mu_train, m), x_phi_val)[0] for r in sc_runs]
            if np.mean(vl) < sc_shrunk_best[0]:
                sc_shrunk_best = (float(np.mean(vl)), m)
        ll25_runs = [bregman_lloyd_kl(X_train, k, 25, s, is_simplex) for s in seeds]
        ll25_shrunk_best = (np.inf, None)
        for m in [0.0, 5.0, 15.0, 30.0, 50.0]:
            vl = [evaluate_kl(X_val, shrink_centroids_eb(r["C_final"], r["counts"], mu_train, m), x_phi_val)[0] for r in ll25_runs]
            if np.mean(vl) < ll25_shrunk_best[0]:
                ll25_shrunk_best = (float(np.mean(vl)), m)
        print(
            f"[Reference + Post-hoc EB] "
            f"BestSculley(B={best_B_sc},rev={best_rev_sc})+EB(m={sc_shrunk_best[1]}): ValKL={sc_shrunk_best[0]:.5f} | "
            f"Lloyd@25+EB(m={ll25_shrunk_best[1]}): ValKL={ll25_shrunk_best[0]:.5f}"
        )

        # Also check paper's suggestion: smaller k (e.g. k=32, 64, 128) with e-means + EB
        k_check = []
        for k_small in [32, 64, 128]:
            raw_v, eb_v = [], []
            for s in seeds:
                rs = bregman_emeans(X_train, k_small, T, s, is_simplex)
                raw_v.append(evaluate_kl(X_val, rs["C_final"], x_phi_val)[0])
                eb_v.append(evaluate_kl(X_val, shrink_centroids_eb(rs["C_final"], rs["N_last"], mu_train, 15.0), x_phi_val)[0])
            k_check.append(f"k={k_small}: raw={np.mean(raw_v):.4f}/EB15={np.mean(eb_v):.4f}")
        print("[Paper's smaller-k check] " + " | ".join(k_check))

        # ---------------------------------------------------------------------
        # 4. Deep Residual Diagnostics (seed 0) on Baseline vs Best Simple Fix
        # ---------------------------------------------------------------------
        res0, _, _, tr_pts0, va_pts0, tr_a0, va_a0, _, _ = base_runs[0]
        decompose_kl_residuals(
            X_train, X_val, res0["C_final"], tr_a0, va_a0, va_pts0, tr_pts0,
            mu_train, floor_thresh, f"Baseline Bregman e-means (T={T}, seed=0)"
        )

        # Post-hoc EB best
        m_best_post = best_post_eb[1]
        C_post0 = shrink_centroids_eb(res0["C_final"], res0["N_last"], mu_train, m_best_post)
        _, tr_pts_p, tr_a_p, _ = evaluate_kl(X_train, C_post0, x_phi_train)
        _, va_pts_p, va_a_p, _ = evaluate_kl(X_val, C_post0, x_phi_val)
        reassigned_frac = float(np.mean(va_a_p != va_a0))
        # Also evaluate val KL if keeping baseline assignments va_a0 with shrunk centroids C_post0
        th_p, b_p = kl_dual_params(C_post0)
        fixed_assign_scores = np.sum(X_val * th_p[va_a0], axis=1) + b_p[va_a0]
        fixed_assign_val_kl = float(np.mean(np.maximum(x_phi_val - fixed_assign_scores, 0.0)))
        print(
            f"\n[Post-hoc EB assignment shift (T={T}, seed=0, m={m_best_post})]: "
            f"reassigned_val_frac={reassigned_frac:.3f}, "
            f"ValKL(fixed base assign + shrunk C)={fixed_assign_val_kl:.5f} vs "
            f"ValKL(reassigned with shrunk C)={np.mean(va_pts_p):.5f}"
        )
        decompose_kl_residuals(
            X_train, X_val, C_post0, tr_a_p, va_a_p, va_pts_p, tr_pts_p,
            mu_train, floor_thresh, f"Simple Fix Post-hoc EB m={m_best_post} (T={T}, seed=0)"
        )

        # In-loop EB best
        in_runs0, m_post_best = best_inloop_runs
        C_in0 = shrink_centroids_eb(in_runs0[0]["C_final"], in_runs0[0]["N_last"], mu_train, m_post_best)
        _, tr_pts_i, tr_a_i, _ = evaluate_kl(X_train, C_in0, x_phi_train)
        _, va_pts_i, va_a_i, _ = evaluate_kl(X_val, C_in0, x_phi_val)
        decompose_kl_residuals(
            X_train, X_val, C_in0, tr_a_i, va_a_i, va_pts_i, tr_pts_i,
            mu_train, floor_thresh, f"Simple Fix In-loop EB (m_in={best_inloop[1]}, m_post={m_post_best}, T={T}, seed=0)"
        )

    print(f"\nTotal runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
```

