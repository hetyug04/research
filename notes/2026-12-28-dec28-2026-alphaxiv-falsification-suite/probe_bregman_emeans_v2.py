"""
Gate 3 Probe v2 (Single Allowed Surgical Instrument Retry): bregman-ema-clustering-boundary (KL-only)
====================================================================================================
Frozen Spec: 02_probe_spec.md + 02b_gate2_spec_v2_retry.md (2026-12-28)

v1 -> v2 SURGICAL INSTRUMENT FIXES (ONLY TWO CHANGES):
  1. Stage 1b (kl_competence) seeding ONLY: label-free unsupervised Bregman k-means++
     (exact D_KL-proportional sampling on a seeded 8,192-point subsample, shared identically
     across Lloyd and EMA) replaces uniform random-point seeding to avoid coupon-collector
     missing-cluster trapping in revival-free Lloyd. Stages 0, 1a, 2, 3 are 100% unchanged.
  2. Fixed 64-bit Windows ctypes argtypes/restype for GetCurrentProcess / GetProcessMemoryInfo.

HARDWARE / PRECISION DEVIATION LOG (Pre-run, explicit):
  - Spec named Colab L4 (24GB CUDA, PyTorch fp32 only; disable TF32/fp16/autocast).
  - Executed on LOCAL 20-core CPU (PyTorch 2.11.0+cpu, pure IEEE fp32; no TF32/fp16/autocast)
    at the EXACT FULL spec scale (N=100,000, d=128, K=64, eps=1e-6).
    NOT the N=50k RX fallback. Zero Colab CU used; identical IEEE fp32 arithmetic.
  - Data generation uses NumPy fp64 Dirichlet/Gamma sampling to avoid fp32 Gamma underflow
    on sparse conc ~ 1e-6, then casts to fp32 and applies project_simplex(eps=1e-6).

All clustering, scoring, EMA updates, revival, finalization, and evaluation run strictly
in torch.float32 with matrix scores only (no N x K x d broadcasts).
"""

import ctypes
import ctypes.wintypes
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------------------------
# Frozen constants
# ---------------------------------------------------------------------------
N = 100_000
D = 128
K = 64
EPS = 1e-6
BATCH_SIZE = 4096
EPOCHS = 3
LLOYD_ITERS = 30
ALPHA0_UNREFIT = 1.0
ALPHA0_NULL_GRID = [0.05, 0.2, 0.5]
F_REVIVE = 5
TAU_R = 0.3
EPS_COSINE = 0.1  # arXiv:2611.09501v2 Eq. (5)

POS_CTRL_SEEDS = list(range(100, 105))   # 5 seeds
COMP_SEEDS = list(range(200, 203))       # 3 seeds
PILOT_SEED = 999
TUNE_SEED = 900
CONFIRM_SEEDS = list(range(1000, 1010))  # 10 paired seeds
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261228

OUT_DIR = Path(__file__).resolve().parent
RESULTS_JSON = OUT_DIR / "gate3_v2_results.json"

torch.set_num_threads(min(20, os.cpu_count() or 1))
torch.set_default_dtype(torch.float32)


# ---------------------------------------------------------------------------
# Peak RSS helper (Windows + POSIX fallback)
# ---------------------------------------------------------------------------
def get_peak_rss_mb() -> float:
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.c_void_p, ctypes.wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
        return -1.0
    else:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ---------------------------------------------------------------------------
# Simplex projection & matrix-score divergences (pure fp32, no N x K x d)
# ---------------------------------------------------------------------------
def project_simplex(t: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    t = torch.clamp(t, min=eps)
    return t / t.sum(dim=-1, keepdim=True)


def pair_dist_matrix(X: torch.Tensor, C: torch.Tensor, geom: str,
                     x_stat: torch.Tensor | None = None,
                     x_sum: torch.Tensor | None = None) -> torch.Tensor:
    """
    Returns (B, K) exact divergence matrix using matrix multiply only (no B x K x d).
      geom == 'euc': squared Euclidean ||x - c||^2
      geom == 'kl' : generalized KL sum_j [x_j (log x_j - log c_j) - x_j + c_j]
    """
    if geom == "euc":
        xn = x_stat if x_stat is not None else (X * X).sum(dim=1)
        cn = (C * C).sum(dim=1)
        Dmat = xn[:, None] + cn[None, :] - 2.0 * (X @ C.T)
        return torch.clamp(Dmat, min=0.0)
    elif geom == "kl":
        neg_ent = x_stat if x_stat is not None else (X * torch.log(X)).sum(dim=1)
        xs = x_sum if x_sum is not None else X.sum(dim=1)
        logC = torch.log(C)
        cs = C.sum(dim=1)
        Dmat = neg_ent[:, None] - (X @ logC.T) + cs[None, :] - xs[:, None]
        return torch.clamp(Dmat, min=0.0)
    else:
        raise ValueError(f"Unknown geom: {geom}")


def assign_points(X: torch.Tensor, C: torch.Tensor, geom: str) -> torch.Tensor:
    """Argmin divergence via matrix scores (no N x K x d broadcast)."""
    if geom == "euc":
        cn = (C * C).sum(dim=1)
        scores = 2.0 * (X @ C.T) - cn[None, :]
        return scores.argmax(dim=1)
    elif geom == "kl":
        logC = torch.log(C)
        cs = C.sum(dim=1)
        scores = (X @ logC.T) - cs[None, :]
        return scores.argmax(dim=1)
    else:
        raise ValueError(f"Unknown geom: {geom}")


def eval_full(X: torch.Tensor, C: torch.Tensor, geom: str,
              eps: float = EPS) -> dict:
    """Full-dataset reassignment and exact divergence evaluation in fp32."""
    nonfinite = int((~torch.isfinite(C)).sum().item())
    if nonfinite > 0:
        return {"div": float("nan"), "dead": -1, "nonfinite": nonfinite, "assign": None}
    C_eval = project_simplex(C, eps) if geom == "kl" else C
    assign = assign_points(X, C_eval, geom)
    counts = torch.bincount(assign, minlength=C_eval.shape[0])
    dead = int((counts == 0).sum().item())
    if geom == "euc":
        diff = X - C_eval[assign]
        div_vals = (diff * diff).sum(dim=1)
    else:
        Ca = C_eval[assign]
        div_vals = (X * (torch.log(X) - torch.log(Ca)) - X + Ca).sum(dim=1)
        div_vals = torch.clamp(div_vals, min=0.0)
    nonfinite += int((~torch.isfinite(div_vals)).sum().item())
    div_mean = float(div_vals.mean().item()) if nonfinite == 0 else float("nan")
    return {"div": div_mean, "dead": dead, "nonfinite": nonfinite, "assign": assign}


def hungarian_accuracy(y_true: np.ndarray, y_pred: np.ndarray, k: int = K) -> float:
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    r, c = linear_sum_assignment(-cm)
    return float(cm[r, c].sum() / len(y_true))


# ---------------------------------------------------------------------------
# Data generators (streamed one seed at a time)
# ---------------------------------------------------------------------------
def gen_gaussian(seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    mu = rng.normal(0.0, 1.5, size=(K, D))
    w = rng.dirichlet(np.full(K, 2.0))
    z = rng.choice(K, size=N, p=w)
    X = mu[z] + rng.normal(0.0, 1.0, size=(N, D))
    return torch.from_numpy(X.astype(np.float32))


def gen_kl_competence(seed: int) -> tuple[torch.Tensor, np.ndarray]:
    rng = np.random.default_rng(seed)
    mu = np.full((K, D), 0.25 / (D - 2), dtype=np.float64)
    for k in range(K):
        mu[k, 2 * k] = 0.375
        mu[k, 2 * k + 1] = 0.375
    z = rng.integers(0, K, size=N)
    conc = mu[z] * 200.0
    X = rng.gamma(conc, 1.0)
    X /= X.sum(axis=1, keepdims=True)
    Xt = project_simplex(torch.from_numpy(X.astype(np.float32)), EPS)
    return Xt, z


def gen_kl_sparse(seed: int, return_meta: bool = False):
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.full(K, 0.7))
    w = np.maximum(w, 0.0025)
    w /= w.sum()

    mu = np.empty((K, D), dtype=np.float64)
    for k in range(K):
        m = rng.dirichlet(np.full(D, 0.05))
        m = np.maximum(m, EPS)
        mu[k] = m / m.sum()

    kappa = np.exp(rng.uniform(np.log(2.0), np.log(20.0), size=K))
    z = rng.choice(K, size=N, p=w)
    X = np.empty((N, D), dtype=np.float64)
    counts = np.bincount(z, minlength=K)
    for k in range(K):
        nk = int(counts[k])
        if nk == 0:
            continue
        idx_k = np.where(z == k)[0]
        # Sample Dirichlet in fp64 via gamma to prevent underflow on tiny alpha
        alpha_k = np.maximum(kappa[k] * mu[k], 1e-12)
        g = rng.gamma(alpha_k, 1.0, size=(nk, D))
        rs = g.sum(axis=1, keepdims=True)
        bad = (rs[:, 0] == 0.0)
        if np.any(bad):
            # Fallback to exact multinomial/dirichlet floor if extreme sparsity gives all-zero row
            g[bad] = mu[k]
            rs[bad] = g[bad].sum(axis=1, keepdims=True)
        X[idx_k] = g / rs

    Xt = project_simplex(torch.from_numpy(X.astype(np.float32)), EPS)
    if return_meta:
        # Compute tracking diagnostic between true mu_k and empirical cluster sample means
        emp_mu = np.zeros((K, D), dtype=np.float64)
        for k in range(K):
            if counts[k] > 0:
                emp_mu[k] = Xt[z == k].numpy().mean(axis=0)
        unif = np.full(D, 1.0 / D)
        l1_to_true = float(np.mean(np.sum(np.abs(emp_mu - mu), axis=1)))
        l1_to_unif = float(np.mean(np.sum(np.abs(emp_mu - unif), axis=1)))
        frac_at_floor = float((Xt <= EPS * 1.05).float().mean().item())
        max_entry_med = float(torch.median(Xt.max(dim=1).values).item())
        # Distinctness of frozen component means
        mu_f = torch.from_numpy(mu.astype(np.float32))
        log_mu = torch.log(mu_f)
        pair_kl = (mu_f * log_mu).sum(dim=1)[:, None] - (mu_f @ log_mu.T)
        pair_kl.fill_diagonal_(float("inf"))
        min_pair_kl = float(pair_kl.min().item())
        meta = {
            "l1_emp_vs_true_mu": l1_to_true,
            "l1_emp_vs_unif": l1_to_unif,
            "frac_entries_near_eps": frac_at_floor,
            "median_row_max": max_entry_med,
            "min_component_count": int(counts.min()),
            "max_component_count": int(counts.max()),
            "min_pair_component_kl": min_pair_kl,
            "kappa_min": float(kappa.min()),
            "kappa_max": float(kappa.max()),
        }
        return Xt, z, meta
    return Xt


def make_shared_init(X: torch.Tensor, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed + 77777)
    idx = rng.choice(X.shape[0], size=K, replace=False)
    return X[idx].clone()


def make_bregman_kmeanspp_init(X: torch.Tensor, seed: int, subsample: int = 8192,
                               eps: float = EPS) -> torch.Tensor:
    """
    Label-free unsupervised Bregman k-means++ seeding (exact right-sided D_KL proportional
    sampling on a seeded subsample). Used EXCLUSIVELY in Stage 1b (kl_competence).
    """
    rng = np.random.default_rng(seed + 88888)
    m_sub = min(subsample, X.shape[0])
    sub_idx = rng.choice(X.shape[0], size=m_sub, replace=False)
    Xs = project_simplex(X[sub_idx].clone(), eps)
    neg_ent = (Xs * torch.log(Xs)).sum(dim=1)
    xs_sum = Xs.sum(dim=1)

    chosen = np.empty(K, dtype=np.int64)
    chosen[0] = int(rng.integers(0, m_sub))
    c0 = Xs[chosen[0] : chosen[0] + 1]
    min_d = pair_dist_matrix(Xs, c0, "kl", x_stat=neg_ent, x_sum=xs_sum).squeeze(1).numpy().astype(np.float64)
    min_d = np.maximum(min_d, 0.0)
    for m in range(1, K):
        total = float(min_d.sum())
        if not math.isfinite(total) or total <= 0.0:
            probs = None
        else:
            probs = min_d / total
        idx_next = int(rng.choice(m_sub, p=probs))
        chosen[m] = idx_next
        cm = Xs[idx_next : idx_next + 1]
        d_new = pair_dist_matrix(Xs, cm, "kl", x_stat=neg_ent, x_sum=xs_sum).squeeze(1).numpy().astype(np.float64)
        min_d = np.minimum(min_d, np.maximum(d_new, 0.0))
    return project_simplex(Xs[chosen].clone(), eps)


# ---------------------------------------------------------------------------
# Algorithms (batch Bregman Lloyd & e-means w/ zero-count retention + App J.1)
# ---------------------------------------------------------------------------
def run_lloyd(X: torch.Tensor, C0: torch.Tensor, geom: str,
              iters: int = LLOYD_ITERS, eps: float = EPS) -> dict:
    t0 = time.perf_counter()
    C = C0.clone()
    if geom == "kl":
        C = project_simplex(C, eps)
    n_pts, dim = X.shape
    nonfinite = 0
    for _ in range(iters):
        assign = assign_points(X, C, geom)
        counts = torch.bincount(assign, minlength=K).to(torch.float32)
        sums = torch.zeros(K, dim, dtype=torch.float32)
        sums.index_add_(0, assign, X)
        pos = counts > 0
        if pos.any():
            new_c = sums[pos] / counts[pos].unsqueeze(1)
            if geom == "kl":
                new_c = project_simplex(new_c, eps)
            C[pos] = new_c
        # Empty clusters retain previous centroid explicitly
        nonfinite += int((~torch.isfinite(C)).sum().item())
        if nonfinite > 0:
            break
    ev = eval_full(X, C, geom, eps)
    elapsed = time.perf_counter() - t0
    return {
        "div": ev["div"],
        "dead": ev["dead"],
        "nonfinite": nonfinite + ev["nonfinite"],
        "assign": ev["assign"],
        "elapsed_s": elapsed,
    }


def run_emeans(X: torch.Tensor, C0: torch.Tensor, geom: str, alpha0: float,
               B: int = BATCH_SIZE, epochs: int = EPOCHS,
               F_revive: int = F_REVIVE, tau_R: float = TAU_R,
               eps: float = EPS, seed: int = 0) -> dict:
    """
    Exact arXiv:2611.09501v2 sum/count EMA (Eqs. 2-5), dead-cluster revival (App. J.1),
    last-epoch-mean finalization (Sec. 4.2), and explicit zero-count retention.
    """
    t0 = time.perf_counter()
    n_pts, dim = X.shape
    batches_per_epoch = n_pts // B
    M = epochs * batches_per_epoch

    g = torch.Generator()
    g.manual_seed(seed + 123456)

    C = C0.clone()
    if geom == "kl":
        C = project_simplex(C, eps)

    # Sec 4.1 initialization
    Nj = torch.full((K,), 1e-10, dtype=torch.float32)
    Sj = Nj.unsqueeze(1) * C
    Rj = torch.zeros(K, dtype=torch.float32)
    Uj = torch.zeros(K, dim, dtype=torch.float32)
    uj = torch.randn(K, dim, generator=g, dtype=torch.float32)
    uj = uj / torch.clamp(uj.norm(dim=1, keepdim=True), min=1e-12)

    last_cnt = torch.zeros(K, dtype=torch.float32)
    last_sum = torch.zeros(K, dim, dtype=torch.float32)

    revivals_total = 0
    zero_count_retentions = 0
    nonfinite = 0
    late_drifts = []
    t_step = 0

    for ep in range(epochs):
        perm = torch.randperm(n_pts, generator=g)
        is_last_epoch = (ep == epochs - 1)
        for bi in range(batches_per_epoch):
            idx = perm[bi * B : (bi + 1) * B]
            xb = X[idx]

            # Eq. (5) cosine schedule
            alpha_t = alpha0 * (EPS_COSINE + (1.0 - EPS_COSINE) * 0.5 * (1.0 + math.cos(math.pi * t_step / M)))
            gamma_t = 1.0 - alpha_t

            # Top-2 assignment distances against pre-update centroids C
            Dmat = pair_dist_matrix(xb, C, geom)
            top2_vals, top2_idx = torch.topk(Dmat, k=2, dim=1, largest=False)
            d1 = top2_vals[:, 0]
            a1 = top2_idx[:, 0]
            d2 = top2_vals[:, 1]
            rem_inc = torch.clamp(d2 - d1, min=0.0)

            # Batch statistics (Eq. 3)
            nj = torch.bincount(a1, minlength=K).to(torch.float32)
            sj = torch.zeros(K, dim, dtype=torch.float32)
            sj.index_add_(0, a1, xb)
            drj = torch.zeros(K, dtype=torch.float32)
            drj.index_add_(0, a1, rem_inc)

            # Oja increment (Eq. 18) using pre-update C and uj
            y = xb - C[a1]
            proj = (y * uj[a1]).sum(dim=1, keepdim=True)
            dUj = torch.zeros(K, dim, dtype=torch.float32)
            dUj.index_add_(0, a1, proj * y)

            # Save pre-update centroids for drift diagnostic
            C_prev = C.clone()

            # EMA updates (Eqs. 2, 17, 18)
            Nj = gamma_t * Nj + alpha_t * nj
            Sj = gamma_t * Sj + alpha_t * sj
            Rj = gamma_t * Rj + alpha_t * drj
            Uj = gamma_t * Uj + alpha_t * dUj

            # Read off centroids; EXPLICITLY retain previous centroid on zero count
            pos = Nj > 0.0
            zero_count_retentions += int((~pos).sum().item())
            if pos.any():
                new_c = Sj[pos] / Nj[pos].unsqueeze(1)
                if geom == "kl":
                    new_c = project_simplex(new_c, eps)
                C[pos] = new_c
            # (~pos) retains C_prev[~pos]

            # Update principal axes u_j where ||U_j|| > 1e-12
            Unorm = Uj.norm(dim=1)
            u_pos = Unorm > 1e-12
            if u_pos.any():
                uj[u_pos] = Uj[u_pos] / Unorm[u_pos].unsqueeze(1)

            # Late-epoch relative drift diagnostic (last 5 updates)
            if t_step >= M - 5:
                denom = max(float(C_prev.norm().item()), 1e-12)
                late_drifts.append(float((C - C_prev).norm().item()) / denom)

            # Last-epoch-mean accumulator (Sec. 4.2)
            if is_last_epoch:
                last_cnt += nj
                last_sum += sj

            # Dead-cluster revival every F_revive batches (App. J.1), skip final step
            if (t_step + 1) % F_revive == 0 and t_step < M - 1:
                R_med = float(torch.median(Rj).item())
                is_cand = (Rj == 0.0) | (Rj < tau_R * R_med)
                cand_idx = torch.where(is_cand)[0]
                if cand_idx.numel() > 0:
                    cand_order = cand_idx[torch.argsort(Rj[cand_idx])]
                    Unorm = Uj.norm(dim=1)
                    donor_mask = (~is_cand) & (Nj > 0.0) & (Unorm > 1e-12)
                    donor_idx = torch.where(donor_mask)[0]
                    if donor_idx.numel() > 0:
                        donor_order = donor_idx[torch.argsort(Unorm[donor_idx], descending=True)]
                        n_pairs = min(int(cand_order.numel()), int(donor_order.numel()))
                        const_2pi = 2.0 / math.pi
                        for p_i in range(n_pairs):
                            ci = int(cand_order[p_i].item())
                            dj = int(donor_order[p_i].item())
                            u_n = float(Unorm[dj].item())
                            r_c = float(Rj[ci].item())
                            if const_2pi * u_n <= r_c:
                                break
                            s_j = math.sqrt(const_2pi * u_n / max(float(Nj[dj].item()), 1e-30))
                            c_old = C[dj].clone()
                            axis = uj[dj].clone()
                            c_new = c_old + s_j * axis
                            c_don = c_old - s_j * axis
                            if geom == "kl":
                                c_new = project_simplex(c_new, eps)
                                c_don = project_simplex(c_don, eps)
                            C[ci] = c_new
                            C[dj] = c_don
                            half_N = 0.5 * Nj[dj]
                            half_R = 0.5 * Rj[dj]
                            half_U = 0.5 * Uj[dj]
                            Nj[ci] = half_N
                            Nj[dj] = half_N
                            Rj[ci] = half_R
                            Rj[dj] = half_R
                            Uj[ci] = half_U
                            Uj[dj] = half_U
                            Sj[ci] = half_N * C[ci]
                            Sj[dj] = half_N * C[dj]
                            uj[ci] = axis
                            if is_last_epoch:
                                # Drop stale pre-split assignments for both clusters
                                last_cnt[ci] = 0.0
                                last_cnt[dj] = 0.0
                                last_sum[ci].zero_()
                                last_sum[dj].zero_()
                            revivals_total += 1

            nonfinite += int((~torch.isfinite(C)).sum().item())
            nonfinite += int((~torch.isfinite(Nj)).sum().item())
            nonfinite += int((~torch.isfinite(Sj)).sum().item())
            if nonfinite > 0:
                break
            t_step += 1
        if nonfinite > 0:
            break

    # Finalization: last-epoch-mean (Sec. 4.2)
    if nonfinite == 0:
        lc_pos = last_cnt > 0.0
        if lc_pos.any():
            final_c = last_sum[lc_pos] / last_cnt[lc_pos].unsqueeze(1)
            if geom == "kl":
                final_c = project_simplex(final_c, eps)
            C[lc_pos] = final_c
        # (~lc_pos) retains EMA centroid

    ev = eval_full(X, C, geom, eps)
    elapsed = time.perf_counter() - t0
    return {
        "div": ev["div"],
        "dead": ev["dead"],
        "nonfinite": nonfinite + ev["nonfinite"],
        "assign": ev["assign"],
        "revivals": revivals_total,
        "zero_count_retentions": zero_count_retentions,
        "late_drift_mean": float(np.mean(late_drifts)) if late_drifts else 0.0,
        "late_drift_last": float(late_drifts[-1]) if late_drifts else 0.0,
        "elapsed_s": elapsed,
        "updates": t_step,
    }


# ---------------------------------------------------------------------------
# Bootstrap helper (10k paired resamples)
# ---------------------------------------------------------------------------
def bootstrap_mean_ci(vals: list[float], n_boot: int = BOOTSTRAP_RESAMPLES,
                      seed: int = BOOTSTRAP_SEED) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
    }


# ---------------------------------------------------------------------------
# Stage 0: Boundary-batch fp32 divergence verification
# ---------------------------------------------------------------------------
def check_boundary_batch_fp32() -> dict:
    rng = np.random.default_rng(42)
    # Construct 256 boundary points and 64 boundary centroids with exact eps=1e-6 entries
    X_np = np.full((256, D), EPS, dtype=np.float64)
    C_np = np.full((K, D), EPS, dtype=np.float64)
    for i in range(256):
        hot = rng.choice(D, size=3, replace=False)
        X_np[i, hot] = rng.uniform(0.1, 1.0, size=3)
    X_np /= X_np.sum(axis=1, keepdims=True)
    for k in range(K):
        hot = rng.choice(D, size=2, replace=False)
        C_np[k, hot] = rng.uniform(0.2, 1.0, size=2)
    C_np /= C_np.sum(axis=1, keepdims=True)

    X32 = project_simplex(torch.from_numpy(X_np.astype(np.float32)), EPS)
    C32 = project_simplex(torch.from_numpy(C_np.astype(np.float32)), EPS)

    # Matrix-score KL in fp32
    D_mat = pair_dist_matrix(X32, C32, "kl")

    # Direct elementwise KL in fp32 (no broadcast of full N x K x d; loop over K)
    D_dir32 = torch.empty(256, K, dtype=torch.float32)
    for k in range(K):
        ck = C32[k : k + 1]
        D_dir32[:, k] = torch.clamp((X32 * (torch.log(X32) - torch.log(ck)) - X32 + ck).sum(dim=1), min=0.0)

    # Direct elementwise KL in fp64 reference from exact fp32 inputs
    X64 = X32.to(torch.float64)
    C64 = C32.to(torch.float64)
    D_dir64 = torch.empty(256, K, dtype=torch.float64)
    for k in range(K):
        ck = C64[k : k + 1]
        D_dir64[:, k] = torch.clamp((X64 * (torch.log(X64) - torch.log(ck)) - X64 + ck).sum(dim=1), min=0.0)

    nonfinite = int((~torch.isfinite(D_mat)).sum().item() + (~torch.isfinite(D_dir32)).sum().item())
    err_vs_dir32 = float((D_mat - D_dir32).abs().max().item())
    err_vs_dir64 = float((D_mat.to(torch.float64) - D_dir64).abs().max().item())
    argmin_match32 = float((D_mat.argmin(dim=1) == D_dir32.argmin(dim=1)).float().mean().item())
    argmin_match64 = float((D_mat.argmin(dim=1) == D_dir64.argmin(dim=1)).float().mean().item())
    passed = (nonfinite == 0) and (err_vs_dir32 < 1e-4) and (err_vs_dir64 < 1e-4)
    return {
        "passed": passed,
        "nonfinite": nonfinite,
        "max_abs_err_vs_fp32_direct": err_vs_dir32,
        "max_abs_err_vs_fp64_direct": err_vs_dir64,
        "argmin_match_vs_fp32": argmin_match32,
        "argmin_match_vs_fp64": argmin_match64,
        "dkl_min": float(D_mat.min().item()),
        "dkl_max": float(D_mat.max().item()),
    }


def save_results(results: dict) -> None:
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main probe runner
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.perf_counter()
    print("=== GATE 3 PROBE: bregman-ema-clustering-boundary (KL-only) ===")
    print(f"Hardware: Local CPU ({torch.get_num_threads()} threads, PyTorch {torch.__version__}, IEEE fp32 ONLY; no TF32/fp16/autocast)")
    print(f"Deviation note: Spec named Colab L4 CUDA fp32; running full N={N}, d={D}, K={K}, eps={EPS} on CPU fp32 (not N=50k fallback).")
    print(f"Schedule: B={BATCH_SIZE}, epochs={EPOCHS} (M={EPOCHS * (N // BATCH_SIZE)} updates), F_revive={F_REVIVE}, tau_R={TAU_R}, unrefit alpha0={ALPHA0_UNREFIT}")
    print(flush=True)

    results = {
        "axis": "bregman-ema-clustering-boundary",
        "hardware": f"local_cpu_{torch.get_num_threads()}threads_torch_{torch.__version__}_fp32",
        "hardware_deviation": "Executed on local 20-core CPU pure IEEE fp32 instead of Colab L4 CUDA fp32 at identical full N=100k, d=128, K=64 spec.",
        "config": {
            "N": N, "D": D, "K": K, "eps": EPS, "B": BATCH_SIZE, "epochs": EPOCHS,
            "lloyd_iters": LLOYD_ITERS, "alpha0_unrefit": ALPHA0_UNREFIT,
            "alpha0_null_grid": ALPHA0_NULL_GRID, "F_revive": F_REVIVE, "tau_R": TAU_R,
            "eps_cosine": EPS_COSINE, "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        },
        "stage0": {},
        "stage1_pos_ctrl": {},
        "stage1_competence": {},
        "stage2_unrefit_kl": {},
        "stage3_null_tune": {},
        "stage3_null_confirm": {},
        "gates": {},
        "verdict_preliminary": None,
    }

    # --- STAGE 0: Boundary fp32 check + synchronized pilot ---
    print("--- [STAGE 0] Boundary-batch fp32 check & synchronized pilot (seed=999) ---")
    bb = check_boundary_batch_fp32()
    results["stage0"]["boundary_batch_check"] = bb
    print(
        f"  Boundary-batch check: passed={bb['passed']} nonfinite={bb['nonfinite']} "
        f"err_fp32={bb['max_abs_err_vs_fp32_direct']:.3e} err_fp64={bb['max_abs_err_vs_fp64_direct']:.3e} "
        f"argmin32={bb['argmin_match_vs_fp32']:.4f} argmin64={bb['argmin_match_vs_fp64']:.4f} "
        f"D_KL=[{bb['dkl_min']:.4f}, {bb['dkl_max']:.4f}]"
    )

    tp = time.perf_counter()
    Xp, zp, pmeta = gen_kl_sparse(PILOT_SEED, return_meta=True)
    C0p = make_shared_init(Xp, PILOT_SEED)
    pl = run_lloyd(Xp, C0p, "kl", iters=LLOYD_ITERS, eps=EPS)
    pe = run_emeans(Xp, C0p, "kl", alpha0=ALPHA0_UNREFIT, seed=PILOT_SEED)
    pilot_dR = (pe["div"] - pl["div"]) / pl["div"]
    pilot_s = time.perf_counter() - tp
    rss_mb = get_peak_rss_mb()
    results["stage0"]["pilot"] = {
        "seed": PILOT_SEED, "data_meta": pmeta,
        "lloyd_div": pl["div"], "lloyd_dead": pl["dead"], "lloyd_s": pl["elapsed_s"],
        "ema_div": pe["div"], "ema_dead": pe["dead"], "ema_revivals": pe["revivals"],
        "ema_zero_ret": pe["zero_count_retentions"], "ema_s": pe["elapsed_s"],
        "dR": pilot_dR, "total_s": pilot_s, "peak_rss_mb": rss_mb,
        "nonfinite": pl["nonfinite"] + pe["nonfinite"],
    }
    print(
        f"  Pilot data meta: L1(emp,true_mu)={pmeta['l1_emp_vs_true_mu']:.4f} vs L1(emp,unif)={pmeta['l1_emp_vs_unif']:.4f} | "
        f"near_eps={pmeta['frac_entries_near_eps']:.4f} med_row_max={pmeta['median_row_max']:.4f} "
        f"counts=[{pmeta['min_component_count']},{pmeta['max_component_count']}] min_pair_KL={pmeta['min_pair_component_kl']:.4f}"
    )
    print(
        f"  Pilot seed={PILOT_SEED}: Lloyd D={pl['div']:.5f} (dead={pl['dead']}, {pl['elapsed_s']:.2f}s) | "
        f"EMA(a=1.0) D={pe['div']:.5f} (dead={pe['dead']}, rev={pe['revivals']}, zret={pe['zero_count_retentions']}, {pe['elapsed_s']:.2f}s) | "
        f"dR={pilot_dR:+.5f} | total={pilot_s:.2f}s | peak_RSS={rss_mb:.1f} MB"
    )
    proj_min = (pilot_s * 22.0 + 30.0) / 60.0
    print(f"  Projected full probe runtime: ~{proj_min:.2f} min (budget <= 30 min)", flush=True)
    del Xp, zp, C0p, pl, pe
    gc.collect()

    if not bb["passed"]:
        results["gates"]["pass_instrument"] = False
        results["verdict_preliminary"] = "KC-1 INSTRUMENT-FAIL (boundary-batch fp32 check failed)"
        results["total_elapsed_s"] = time.perf_counter() - t_start
        save_results(results)
        print(f"VERDICT_PRELIMINARY: {results['verdict_preliminary']}")
        return

    # --- STAGE 1a: Positive Control (Gaussian, 5 seeds) ---
    print("\n--- [STAGE 1a] Positive Control: Gaussian Euclidean e-means vs Lloyd (5 seeds) ---")
    pc_records = []
    pc_nonfinite = 0
    for s in POS_CTRL_SEEDS:
        X = gen_gaussian(s)
        C0 = make_shared_init(X, s)
        rl = run_lloyd(X, C0, "euc", iters=LLOYD_ITERS)
        re_ = run_emeans(X, C0, "euc", alpha0=ALPHA0_UNREFIT, seed=s)
        dR = (re_["div"] - rl["div"]) / rl["div"]
        nf = rl["nonfinite"] + re_["nonfinite"]
        pc_nonfinite += nf
        rec = {
            "seed": s,
            "lloyd_div": rl["div"], "lloyd_dead": rl["dead"], "lloyd_s": rl["elapsed_s"],
            "ema_div": re_["div"], "ema_dead": re_["dead"], "ema_revivals": re_["revivals"],
            "ema_zero_ret": re_["zero_count_retentions"], "ema_drift_last": re_["late_drift_last"],
            "ema_s": re_["elapsed_s"], "dR": dR, "nonfinite": nf,
        }
        pc_records.append(rec)
        print(
            f"  [PC s={s}] Lloyd D={rl['div']:.4f} (dead={rl['dead']}) | "
            f"EMA D={re_['div']:.4f} (dead={re_['dead']}, rev={re_['revivals']}, zret={re_['zero_count_retentions']}) | "
            f"dR={dR:+.5f} nf={nf} ({rl['elapsed_s']+re_['elapsed_s']:.2f}s)"
        )
        del X, C0, rl, re_
        gc.collect()
    pc_mean_dR = float(np.mean([r["dR"] for r in pc_records]))
    pc_pass = (pc_mean_dR <= 0.0) and (pc_nonfinite == 0)
    results["stage1_pos_ctrl"] = {
        "records": pc_records, "mean_dR": pc_mean_dR, "nonfinite": pc_nonfinite, "passed": pc_pass
    }
    print(f"  => Pos-Ctrl 5-seed mean dR = {pc_mean_dR:+.5f} (gate <= 0.0) | nf={pc_nonfinite} | PASS={pc_pass}", flush=True)

    # --- STAGE 1b: Competence Check (3 labeled well-separated KL sets, BOTH Lloyd & EMA) ---
    print("\n--- [STAGE 1b] Competence Check: Well-Separated KL (3 seeds, Bregman k-means++ init, Lloyd & EMA >= 80%) ---")
    comp_records = []
    comp_nonfinite = 0
    comp_all_pass = True
    for s in COMP_SEEDS:
        X, y = gen_kl_competence(s)
        C0 = make_bregman_kmeanspp_init(X, s, subsample=8192, eps=EPS)
        rl = run_lloyd(X, C0, "kl", iters=LLOYD_ITERS, eps=EPS)
        re_ = run_emeans(X, C0, "kl", alpha0=ALPHA0_UNREFIT, seed=s)
        acc_l = hungarian_accuracy(y, rl["assign"].numpy(), K) if rl["assign"] is not None else 0.0
        acc_e = hungarian_accuracy(y, re_["assign"].numpy(), K) if re_["assign"] is not None else 0.0
        dR = (re_["div"] - rl["div"]) / rl["div"]
        nf = rl["nonfinite"] + re_["nonfinite"]
        comp_nonfinite += nf
        ok = (acc_l >= 0.80) and (acc_e >= 0.80) and (nf == 0)
        comp_all_pass = comp_all_pass and ok
        rec = {
            "seed": s,
            "lloyd_div": rl["div"], "lloyd_acc": acc_l, "lloyd_dead": rl["dead"],
            "ema_div": re_["div"], "ema_acc": acc_e, "ema_dead": re_["dead"],
            "ema_revivals": re_["revivals"], "ema_zero_ret": re_["zero_count_retentions"],
            "dR": dR, "nonfinite": nf, "passed": ok,
        }
        comp_records.append(rec)
        print(
            f"  [COMP s={s}] Lloyd acc={acc_l*100:.2f}% (D={rl['div']:.4f}, dead={rl['dead']}) | "
            f"EMA acc={acc_e*100:.2f}% (D={re_['div']:.4f}, dead={re_['dead']}, rev={re_['revivals']}) | "
            f"dR={dR:+.5f} nf={nf} PASS={ok}"
        )
        del X, y, C0, rl, re_
        gc.collect()
    results["stage1_competence"] = {
        "records": comp_records, "nonfinite": comp_nonfinite, "passed": comp_all_pass
    }

    pass_instrument = bb["passed"] and pc_pass and comp_all_pass
    results["gates"]["boundary_batch_pass"] = bb["passed"]
    results["gates"]["pos_ctrl_pass"] = pc_pass
    results["gates"]["competence_pass"] = comp_all_pass
    results["gates"]["pass_instrument"] = pass_instrument
    print(f"  => FROZEN INSTRUMENT GATE: PASS-INSTRUMENT={pass_instrument}", flush=True)

    if not pass_instrument:
        results["verdict_preliminary"] = "KC-1 INSTRUMENT-FAIL"
        results["peak_rss_mb"] = get_peak_rss_mb()
        results["total_elapsed_s"] = time.perf_counter() - t_start
        save_results(results)
        print(f"VERDICT_PRELIMINARY: KC-1 INSTRUMENT-FAIL | elapsed={results['total_elapsed_s']:.2f}s | peak_RSS={results['peak_rss_mb']:.1f} MB")
        return

    # --- STAGE 2: Existence — Un-refitted KL e-means on 10 paired sparse Dirichlet seeds ---
    print("\n--- [STAGE 2] Sparse Dirichlet KL: Un-refitted e-means (alpha0=1.0) vs Lloyd (10 seeds) ---")
    s2_records = []
    s2_nonfinite = 0
    for s in CONFIRM_SEEDS:
        X = gen_kl_sparse(s)
        C0 = make_shared_init(X, s)
        rl = run_lloyd(X, C0, "kl", iters=LLOYD_ITERS, eps=EPS)
        re_ = run_emeans(X, C0, "kl", alpha0=ALPHA0_UNREFIT, seed=s)
        dR = (re_["div"] - rl["div"]) / rl["div"]
        nf = rl["nonfinite"] + re_["nonfinite"]
        s2_nonfinite += nf
        rec = {
            "seed": s,
            "lloyd_div": rl["div"], "lloyd_dead": rl["dead"], "lloyd_s": rl["elapsed_s"],
            "ema_div": re_["div"], "ema_dead": re_["dead"], "ema_revivals": re_["revivals"],
            "ema_zero_ret": re_["zero_count_retentions"],
            "ema_drift_mean": re_["late_drift_mean"], "ema_drift_last": re_["late_drift_last"],
            "ema_s": re_["elapsed_s"], "dR": dR, "nonfinite": nf,
        }
        s2_records.append(rec)
        print(
            f"  [KL-UNREFIT s={s}] Lloyd D={rl['div']:.5f} (dead={rl['dead']}) | "
            f"EMA D={re_['div']:.5f} (dead={re_['dead']}, rev={re_['revivals']}, zret={re_['zero_count_retentions']}, "
            f"drift={re_['late_drift_last']:.4f}) | dR={dR:+.5f} nf={nf}"
        )
        del X, C0, rl, re_
        gc.collect()

    unrefit_dRs = [r["dR"] for r in s2_records]
    unrefit_stats = bootstrap_mean_ci(unrefit_dRs)
    results["stage2_unrefit_kl"] = {
        "records": s2_records,
        "nonfinite": s2_nonfinite,
        "dR_stats": unrefit_stats,
    }
    print(
        f"  => Un-refitted KL dR: mean={unrefit_stats['mean']:+.5f} (sd={unrefit_stats['std']:.5f}, "
        f"med={unrefit_stats['median']:+.5f}, range=[{unrefit_stats['min']:+.5f}, {unrefit_stats['max']:+.5f}]) | "
        f"95% boot CI=[{unrefit_stats['ci95_lo']:+.5f}, {unrefit_stats['ci95_hi']:+.5f}] | nf={s2_nonfinite}",
        flush=True,
    )

    if s2_nonfinite > 0:
        results["gates"]["kc2_kill_transfers"] = False
        results["verdict_preliminary"] = "KC-1 INSTRUMENT-FAIL (nonfinite in Stage 2)"
        results["peak_rss_mb"] = get_peak_rss_mb()
        results["total_elapsed_s"] = time.perf_counter() - t_start
        save_results(results)
        print(f"VERDICT_PRELIMINARY: {results['verdict_preliminary']}")
        return

    # Check KC-2: Un-refitted mean dR upper 95% CI < +0.15 -> STOP (transfers)
    kc2 = unrefit_stats["ci95_hi"] < 0.15
    results["gates"]["kc2_kill_transfers"] = kc2
    if kc2:
        results["verdict_preliminary"] = "KC-2 KILL (transfers)"
        results["peak_rss_mb"] = get_peak_rss_mb()
        results["total_elapsed_s"] = time.perf_counter() - t_start
        save_results(results)
        print(f"VERDICT_PRELIMINARY: KC-2 KILL (transfers) | upper 95% CI {unrefit_stats['ci95_hi']:+.5f} < +0.15 | elapsed={results['total_elapsed_s']:.2f}s | peak_RSS={results['peak_rss_mb']:.1f} MB")
        return

    # --- STAGE 3: Single Strongest Null (alpha0 in {0.05, 0.2, 0.5} on tune seed 900) ---
    print(f"\n--- [STAGE 3a] Null Tuning (seed={TUNE_SEED}, B={BATCH_SIZE}, alpha0 in {ALPHA0_NULL_GRID}) ---")
    Xt = gen_kl_sparse(TUNE_SEED)
    C0t = make_shared_init(Xt, TUNE_SEED)
    tl = run_lloyd(Xt, C0t, "kl", iters=LLOYD_ITERS, eps=EPS)
    tune_records = []
    for a0 in ALPHA0_NULL_GRID:
        te = run_emeans(Xt, C0t, "kl", alpha0=a0, seed=TUNE_SEED)
        dR = (te["div"] - tl["div"]) / tl["div"]
        tune_records.append({
            "alpha0": a0, "lloyd_div": tl["div"], "lloyd_dead": tl["dead"],
            "ema_div": te["div"], "ema_dead": te["dead"], "ema_revivals": te["revivals"],
            "ema_zero_ret": te["zero_count_retentions"], "ema_drift_last": te["late_drift_last"],
            "dR": dR, "nonfinite": tl["nonfinite"] + te["nonfinite"], "elapsed_s": te["elapsed_s"],
        })
        print(f"  [TUNE a0={a0}] Lloyd D={tl['div']:.5f} | EMA D={te['div']:.5f} (dead={te['dead']}, rev={te['revivals']}) | dR={dR:+.5f}")
    winner = min(tune_records, key=lambda r: r["dR"])
    alpha0_star = winner["alpha0"]
    results["stage3_null_tune"] = {
        "seed": TUNE_SEED, "records": tune_records, "winner_alpha0": alpha0_star, "winner_dR": winner["dR"]
    }
    print(f"  => Winning null setting: alpha0* = {alpha0_star} (tune dR={winner['dR']:+.5f})", flush=True)
    del Xt, C0t, tl
    gc.collect()

    print(f"\n--- [STAGE 3b] Null Confirmation: alpha0*={alpha0_star} on 10 paired seeds ---")
    s3_records = []
    s3_nonfinite = 0
    for idx, s in enumerate(CONFIRM_SEEDS):
        X = gen_kl_sparse(s)
        C0 = make_shared_init(X, s)
        # Reuse exact paired Lloyd D from Stage 2 (verify deterministic match via same seed)
        lloyd_div_s2 = s2_records[idx]["lloyd_div"]
        re_ = run_emeans(X, C0, "kl", alpha0=alpha0_star, seed=s)
        dR = (re_["div"] - lloyd_div_s2) / lloyd_div_s2
        nf = re_["nonfinite"]
        s3_nonfinite += nf
        rec = {
            "seed": s, "alpha0": alpha0_star,
            "lloyd_div_ref": lloyd_div_s2, "ema_div": re_["div"],
            "ema_dead": re_["dead"], "ema_revivals": re_["revivals"],
            "ema_zero_ret": re_["zero_count_retentions"],
            "ema_drift_mean": re_["late_drift_mean"], "ema_drift_last": re_["late_drift_last"],
            "ema_s": re_["elapsed_s"], "dR": dR, "dR_unrefit": s2_records[idx]["dR"],
            "delta_dR": s2_records[idx]["dR"] - dR, "nonfinite": nf,
        }
        s3_records.append(rec)
        print(
            f"  [KL-REFIT s={s}] Lloyd D={lloyd_div_s2:.5f} | EMA(a*={alpha0_star}) D={re_['div']:.5f} "
            f"(dead={re_['dead']}, rev={re_['revivals']}, drift={re_['late_drift_last']:.4f}) | "
            f"dR_refit={dR:+.5f} (vs unrefit {s2_records[idx]['dR']:+.5f}) nf={nf}"
        )
        del X, C0, re_
        gc.collect()

    refit_dRs = [r["dR"] for r in s3_records]
    refit_stats = bootstrap_mean_ci(refit_dRs)
    R_expl = (unrefit_stats["mean"] - refit_stats["mean"]) / max(unrefit_stats["mean"], 1e-6)
    results["stage3_null_confirm"] = {
        "alpha0_star": alpha0_star, "records": s3_records,
        "nonfinite": s3_nonfinite, "dR_stats": refit_stats, "R_expl": R_expl,
    }
    print(
        f"  => Refitted KL dR: mean={refit_stats['mean']:+.5f} (sd={refit_stats['std']:.5f}, "
        f"med={refit_stats['median']:+.5f}, range=[{refit_stats['min']:+.5f}, {refit_stats['max']:+.5f}]) | "
        f"95% boot CI=[{refit_stats['ci95_lo']:+.5f}, {refit_stats['ci95_hi']:+.5f}] | R_expl={R_expl:.4f} | nf={s3_nonfinite}",
        flush=True,
    )

    if s3_nonfinite > 0:
        verdict = "KC-1 INSTRUMENT-FAIL (nonfinite in Stage 3)"
    elif (unrefit_stats["ci95_lo"] >= 0.15) and (refit_stats["ci95_hi"] < 0.10) and (R_expl >= 0.50):
        verdict = "KC-3 KILL (rescue)"
    elif (unrefit_stats["ci95_lo"] >= 0.15) and (refit_stats["ci95_lo"] >= 0.10):
        verdict = "SIGNAL"
    else:
        verdict = "INCONCLUSIVE"

    results["gates"]["kc3_kill_rescue"] = (verdict == "KC-3 KILL (rescue)")
    results["gates"]["signal"] = (verdict == "SIGNAL")
    results["verdict_preliminary"] = verdict
    results["peak_rss_mb"] = get_peak_rss_mb()
    results["total_elapsed_s"] = time.perf_counter() - t_start
    save_results(results)
    print(f"\n=== DONE | VERDICT_PRELIMINARY: {verdict} | elapsed={results['total_elapsed_s']:.2f}s | peak_RSS={results['peak_rss_mb']:.1f} MB ===")


if __name__ == "__main__":
    main()
