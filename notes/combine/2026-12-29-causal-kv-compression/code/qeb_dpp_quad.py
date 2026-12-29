"""
Fast, clean, break-point-fixed implementation of:
  QEB-DPP-Quad (Quenched Empirical-Bayes Spectral-DPP + Needle-Safe Positive Quadrature)

Combines 4 verified cross-field mechanisms:
  1. [StatMech / Info Geometry] Empirical-Bayes lag-drift shrunk Gaussian query prior
     N(mu_eb, Sigma_eb) + antithetic QMC probe augmentation (Theta_r) + optional EMA.
  2. [Approximation Theory / Spectral Signal Processing] Un-normalized output-weighted
     response Gram matrix C_r = head_mass * (A_w^T A_w) * (V^T M_O V / ||h||^2 + gamma^2 11^T)
     preserving exact attention sharpness (Herfindahl/IPR) + exact integer-optimal
     Spectral-Tail Water-Filling across all H = 90 KV heads.
  3. [Signal Processing (Baseband Demodulation) + Randomized NLA / DPPs]
     Quality-Diversity Greedy MAP-DPP (Numba FASTGREEDY) combining observed output reads
     with demodulated baseband (pre-RoPE) or post-RoPE key ridge-leverage * ||W_O v_t||.
  4. [Kernel Quadrature / Attention Matching + Radar CLEAN Needle Protection]
     Exact post-RoPE keys k_tilde = k[Y], strictly non-negative bias beta_e = log w_e >= 0
     (w_e >= 1.0, ZERO needle suppression!), ridge-anchored value compensation V_tilde
     anchored at V[Y], isolated-needle guard (beta=0, V_tilde=V), and per-head W_O safeguard.

Also includes clean head-to-head comparison with:
  - Impulse + Quenched Stein-Hermite Background (StatMech T2 + Signal Processing T3)
  - Shoham-Gersho Convex-Hull Allocation vs Spectral-Tail vs Uniform
"""

import math
from typing import Callable, Dict, List, Optional, Tuple

import numba
import numpy as np
import torch
import torch.nn.functional as F

from kv_harness import BlockContext, CompressedBlock


_Z_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}


def _get_z(n_half: int, d: int) -> torch.Tensor:
    key = (n_half, d)
    if key not in _Z_CACHE:
        g = torch.Generator().manual_seed(4242)
        _Z_CACHE[key] = torch.randn((n_half, d), generator=g, dtype=torch.float32)
    return _Z_CACHE[key]


# ---------------------------------------------------------------------------
# Fast Numba Kernels: FASTGREEDY MAP-DPP & Projected-Gradient Positive Quadrature
# ---------------------------------------------------------------------------

@numba.njit
def _fastgreedy_dpp_batch(q_all: np.ndarray, S_all: np.ndarray, E_alloc: np.ndarray, lam: float):
    """
    Batched FASTGREEDY incremental Cholesky MAP-DPP across all H heads.
    q_all: [H, n] quality scores (>= 0)
    S_all: [H, n, n] unit-diagonal PSD similarity kernels
    E_alloc: [H] integer budgets per head (1 <= E_r <= n)
    Returns indices array [H, max_E] (padded with -1).
    """
    H, n = q_all.shape
    max_E = 1
    for r in range(H):
        if E_alloc[r] > max_E:
            max_E = E_alloc[r]
    out = np.full((H, max_E), -1, dtype=np.int64)

    for r in range(H):
        K_need = E_alloc[r]
        # Rescale q_r to unit RMS so lam has consistent meaning across every head
        q2_mean = 0.0
        for i in range(n):
            q2_mean += q_all[r, i] * q_all[r, i]
        q_scale = math.sqrt(q2_mean / n) + 1e-12

        # Build L_r = (q / q_scale) * S_r * (q / q_scale)^T
        L = np.empty((n, n), dtype=np.float64)
        d2 = np.empty(n, dtype=np.float64)
        for i in range(n):
            qi = q_all[r, i] / q_scale
            for j in range(n):
                L[i, j] = qi * S_all[r, i, j] * (q_all[r, j] / q_scale)
            d2[i] = L[i, i]

        c_mat = np.zeros((K_need, n), dtype=np.float64)
        used = np.zeros(n, dtype=np.bool_)

        for step in range(K_need):
            best_j = -1
            best_val = -1.0
            for i in range(n):
                if not used[i] and d2[i] > best_val:
                    best_val = d2[i]
                    best_j = i
            if best_j < 0:
                for i in range(n):
                    if not used[i]:
                        best_j = i
                        best_val = 0.0
                        break
            out[r, step] = best_j
            used[best_j] = True
            if best_val <= 1e-12:
                continue
            inv_denom = 1.0 / math.sqrt(best_val + lam)
            for i in range(n):
                dot = 0.0
                for p in range(step):
                    dot += c_mat[p, best_j] * c_mat[p, i]
                e_i = (L[best_j, i] - dot) * inv_denom
                c_mat[step, i] = e_i
                nv = d2[i] - e_i * e_i
                d2[i] = nv if nv > 0.0 else 0.0
    return out


@numba.njit
def _nesterov_box_qp(H_qp: np.ndarray, g_qp: np.ndarray, w_min: float, w_max: float, n_iter: int = 30):
    """Solve min_{w_min <= w <= w_max} 0.5 w^T H w - g^T w via Nesterov PG."""
    E = H_qp.shape[0]
    # Fast Frobenius norm upper bound on Lipschitz constant (safe & zero eigendecomp!)
    frob2 = 0.0
    for i in range(E):
        for j in range(E):
            frob2 += H_qp[i, j] * H_qp[i, j]
    L_lip = math.sqrt(frob2) + 1e-6
    step = 1.0 / L_lip

    w = np.ones(E, dtype=np.float64)
    y = np.ones(E, dtype=np.float64)
    grad = np.empty(E, dtype=np.float64)
    w_new = np.empty(E, dtype=np.float64)
    for it in range(n_iter):
        for i in range(E):
            s = -g_qp[i]
            for j in range(E):
                s += H_qp[i, j] * y[j]
            grad[i] = s
        mom = it / (it + 3.0)
        for i in range(E):
            v = y[i] - step * grad[i]
            if v < w_min:
                v = w_min
            elif v > w_max:
                v = w_max
            w_new[i] = v
            y[i] = v + mom * (v - w[i])
            w[i] = v
    return w


# ---------------------------------------------------------------------------
# Fast Batched Causal Empirical-Bayes Context Builder (~8 ms total for 90 heads!)
# ---------------------------------------------------------------------------

def build_fast_context(
    ctx: BlockContext,
    n_real: int = 36,
    n_eb_half: int = 18,
    use_eb_prior: bool = True,
    use_ema_prior: bool = True,
    lw_shrink: float = 0.25,
    eb_weight: float = 0.35,
    use_global_probe_weights: bool = True,
) -> Dict[str, torch.Tensor]:
    L, H_kv, g, n, d = (
        ctx.num_layers,
        ctx.num_kv_heads,
        ctx.num_q_heads // ctx.num_kv_heads,
        ctx.n,
        ctx.head_dim,
    )
    H = L * H_kv
    tau = ctx.model_info["scaling"]

    K_all = torch.cat(ctx.k_post, dim=0)     # [H, n, d]
    K_pre = torch.cat(ctx.k_pre, dim=0)      # [H, n, d]
    V_all = torch.cat(ctx.v, dim=0)          # [H, n, d]

    Q_all = torch.stack(ctx.q_win, dim=0).view(H, g, 2 * n, d)
    Q_b1 = Q_all[:, :, :n, :].reshape(H, g * n, d)
    Q_b2 = Q_all[:, :, n:, :].reshape(H, g * n, d)
    Q_cat = torch.cat([Q_b1, Q_b2], dim=1)

    attn_la = torch.stack([a[:, n:, :] for a in ctx.attn_block], dim=0).view(H, g, n, n)
    alpha_blk_la = attn_la.sum(dim=-1)  # [H, g, n]
    block_mass_la = alpha_blk_la.mean(dim=(1, 2))  # [H]

    G_wo_all = torch.stack(ctx.model_info["wo_grams"], dim=0).view(H, g, d, d)
    M_O = G_wo_all.mean(dim=1)  # [H, d, d]
    h_blk_norm = torch.tensor(
        [float(ctx.h_in[l].norm(dim=-1).mean().clamp_min(1e-6)) for l in range(L) for _ in range(H_kv)],
        dtype=torch.float32,
    )
    M_O_rel = M_O / (h_blk_norm.view(H, 1, 1) ** 2)
    wv_rel = torch.sqrt(torch.einsum("hnd,hde,hne->hn", V_all, M_O_rel, V_all).clamp_min(1e-12))

    # Paper Eq. (4) lookahead read score s_max[h, t]
    h_q_la = torch.stack([ctx.h_norm_win[l][n:].clamp_min(1e-6) for l in range(L)], dim=0)
    h_q_la = h_q_la.repeat_interleave(H_kv, dim=0)
    wv_per_m = torch.sqrt(torch.einsum("hnd,hgde,hne->hgn", V_all, G_wo_all, V_all).clamp_min(1e-12))
    s_mqt = attn_la * (wv_per_m.unsqueeze(2) / h_q_la.view(H, 1, n, 1))
    s_max = s_mqt.amax(dim=(1, 2))  # [H, n]

    # Empirical-Bayes shrunk Gaussian query prior N(mu_eb, Sigma_eb)
    m1 = Q_b1.mean(dim=1)
    m2 = Q_b2.mean(dim=1)
    mu_cur = Q_cat.mean(dim=1)
    Qc = Q_cat - mu_cur.unsqueeze(1)
    S_cur = torch.bmm(Qc.transpose(1, 2), Qc) / max(1, Q_cat.shape[1] - 1)

    if use_ema_prior and "q_ema_batch" in ctx.stream_state:
        mu_prev, S_prev = ctx.stream_state["q_ema_batch"]
        mu_raw = 0.5 * mu_cur + 0.5 * mu_prev
        S_raw = 0.5 * S_cur + 0.5 * S_prev
    else:
        mu_raw, S_raw = mu_cur, S_cur
    if use_ema_prior:
        ctx.stream_state["q_ema_batch"] = (mu_raw.clone(), S_raw.clone())

    rho = ((m1 * m2).sum(dim=-1) / (m1.norm(dim=-1).clamp_min(1e-6) * m2.norm(dim=-1).clamp_min(1e-6))).clamp(0.0, 1.0)
    mu_eb = rho.unsqueeze(-1) * mu_raw
    tr_s = S_raw.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / d
    eye_d = torch.eye(d, dtype=torch.float32).unsqueeze(0)
    dm = m2 - m1
    Sigma_eb = (
        (1.0 - lw_shrink) * S_raw
        + (lw_shrink * tr_s.clamp_min(1e-4)).view(H, 1, 1) * eye_d
        + (1.0 - rho ** 2).view(H, 1, 1) * torch.bmm(mu_raw.unsqueeze(2), mu_raw.unsqueeze(1))
        + 0.5 * torch.bmm(dm.unsqueeze(2), dm.unsqueeze(1))
    )
    Sigma_eb = 0.5 * (Sigma_eb + Sigma_eb.transpose(1, 2)) + 1e-5 * eye_d

    idx_real = torch.linspace(0, g * n - 1, n_real).long()
    Q_real = Q_b2[:, idx_real, :]
    alpha_real = alpha_blk_la.reshape(H, g * n)[:, idx_real]
    if use_global_probe_weights:
        w_real = alpha_real + 0.15 * alpha_real.mean(dim=-1, keepdim=True).clamp_min(1e-4)
        w_real = w_real / w_real.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    else:
        w_real = torch.full((H, n_real), 1.0 / n_real, dtype=torch.float32)

    if use_eb_prior and n_eb_half > 0:
        # FAST batched Cholesky (10x faster than eigh!)
        L_chol = torch.linalg.cholesky(Sigma_eb)  # [H, d, d] lower triangular
        Z = _get_z(n_eb_half, d)  # [n_eb_half, d]
        dz = torch.einsum("md,hed->hme", Z, L_chol)
        Q_eb = torch.cat([mu_eb.unsqueeze(1) + dz, mu_eb.unsqueeze(1) - dz], dim=1)
        Theta = torch.cat([Q_real, Q_eb], dim=1)
        w_eb = torch.full((H, 2 * n_eb_half), eb_weight / (2 * n_eb_half), dtype=torch.float32)
        w_probe = torch.cat([(1.0 - eb_weight) * w_real, w_eb], dim=1)
    else:
        Theta = Q_real
        w_probe = w_real

    logits = torch.bmm(Theta, K_all.transpose(1, 2)) * tau  # [H, M, n]
    lse_blk = torch.logsumexp(logits, dim=-1)  # [H, M]
    A = torch.exp(logits - lse_blk.unsqueeze(-1))  # [H, M, n]

    log_ea = tau * torch.bmm(K_all, mu_eb.unsqueeze(2)).squeeze(-1) + 0.5 * (tau ** 2) * torch.einsum(
        "hnd,hde,hne->hn", K_all, Sigma_eb, K_all
    )
    ea_prob = F.softmax(log_ea, dim=-1)

    return {
        "K": K_all,
        "K_pre": K_pre,
        "V": V_all,
        "M_O_rel": M_O_rel,
        "wv_rel": wv_rel,
        "s_max": s_max,
        "block_mass_la": block_mass_la,
        "rho": rho,
        "Theta": Theta,
        "w_probe": w_probe,
        "logits": logits,
        "lse_blk": lse_blk,
        "A": A,
        "ea_prob": ea_prob,
    }


def allocate_spectral_tail(
    bc: Dict[str, torch.Tensor],
    B: int,
    max_per_head: int = 24,
    mass_floor: float = 0.04,
    mass_power: float = 1.0,
    needle_eig_mix: float = 0.0,
    use_pre_rope_needle: bool = True,
) -> np.ndarray:
    """
    Exact integer-optimal Spectral-Tail Water-Filling across all H = 90 KV heads on
    the UN-NORMALIZED output-weighted response Gram matrix C_r (preserving exact
    attention sharpness / IPR = E[sum_t A_{q,t}^2]!).
    Optional `needle_eig_mix > 0` adds a baseband/key-diversity term into C_r so
    unqueried retrieval heads with diverse keys and high W_O v_t energy get extra slots!
    """
    V = bc["V"]
    M_O = bc["M_O_rel"]
    A = bc["A"]
    w_p = bc["w_probe"]
    H, n, d = V.shape

    Y_out = torch.bmm(A, V)  # [H, M, d]
    gamma2 = (w_p * torch.einsum("hmd,hde,hme->hm", Y_out, M_O, Y_out)).sum(dim=-1)  # [H]
    V_gram = torch.bmm(torch.bmm(V, M_O), V.transpose(1, 2)) + gamma2.view(H, 1, 1)  # [H, n, n]

    head_w = bc["block_mass_la"].clamp_min(mass_floor) ** mass_power  # [H]
    Aw = torch.sqrt(w_p * head_w.unsqueeze(1)).unsqueeze(-1) * A  # [H, M, n]
    K_resp = torch.bmm(Aw.transpose(1, 2), Aw)  # [H, n, n] — UN-NORMALIZED! Preserves sharpness!

    if needle_eig_mix > 0.0:
        K_src = bc["K_pre"] if use_pre_rope_needle else bc["K"]
        # Normalized RBF similarity scaled to median K_resp trace so units match!
        k2 = K_src.pow(2).sum(dim=-1)
        D2 = (k2.unsqueeze(2) + k2.unsqueeze(1) - 2.0 * torch.bmm(K_src, K_src.transpose(1, 2))).clamp_min(0.0)
        med_d2 = D2.reshape(H, -1).median(dim=-1).values.clamp_min(1e-6)
        S_n = torch.exp(-D2 / (0.75 * med_d2.view(H, 1, 1)))  # unit diagonal -> trace = n
        # Scale by typical single-token sharpness (1/n) * median head_w
        ref_scale = float(K_resp.diagonal(dim1=-2, dim2=-1).sum(dim=-1).median()) / n
        K_resp = K_resp + (needle_eig_mix * ref_scale) * S_n

    C_all = 0.5 * (K_resp * V_gram + (K_resp * V_gram).transpose(1, 2))
    eigs = torch.linalg.eigvalsh(C_all).flip(dims=[-1]).clamp_min(0.0).numpy()  # [H, n]

    cap = min(max_per_head, n)
    rem_B = B - H
    sub = eigs[:, 1:cap]
    flat = sub.reshape(-1)
    if rem_B < flat.size:
        top_idx = np.argpartition(-flat, rem_B - 1)[:rem_B]
    else:
        top_idx = np.arange(flat.size)
    counts = np.bincount(top_idx // (cap - 1), minlength=H)
    return (1 + counts).astype(np.int64)


def build_dpp_quality_and_kernel(
    bc: Dict[str, torch.Tensor],
    alpha_cov: float = 0.5,
    use_pre_rope_lev: bool = True,
    use_pre_rope_kernel: bool = False,
    use_ea_obs: bool = True,
    rbf_bw: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Batched computation of Quality-Diversity DPP inputs (q_all [H, n], S_all [H, n, n]):
      - Observed score: mix of lookahead s_max and Expected Attention * ||W_O v_t||/||h||
      - Query-agnostic coverage: sqrt(ridge_leverage(K_src)) * ||W_O v_t||/||h||
        where K_src is either demodulated baseband K_pre (free of RoPE rotation jitter!)
        or post-RoPE K!
    """
    K_post = bc["K"]
    K_pre = bc["K_pre"]
    wv_rel = bc["wv_rel"]
    s_max = bc["s_max"]
    ea_prob = bc["ea_prob"]
    H, n, d = K_post.shape

    # 1. Observed importance (normalized per head)
    s_norm = s_max / s_max.mean(dim=-1, keepdim=True).clamp_min(1e-8)
    if use_ea_obs:
        ea_w = ea_prob * wv_rel
        ea_norm = ea_w / ea_w.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        p_obs = 0.5 * s_norm + 0.5 * ea_norm
    else:
        p_obs = s_norm

    # 2. Query-agnostic ridge leverage * ||W_O v_t|| (batched [H, n, n])
    K_lev = K_pre if use_pre_rope_lev else K_post
    Kc = K_lev - K_lev.mean(dim=1, keepdim=True)
    Gk = torch.bmm(Kc, Kc.transpose(1, 2))  # [H, n, n]
    lam_k = 0.05 * (Kc.pow(2).sum(dim=(1, 2)) / n).clamp_min(1e-6)
    eye_n = torch.eye(n, dtype=torch.float32).unsqueeze(0)
    lev = torch.linalg.solve(Gk + lam_k.view(H, 1, 1) * eye_n, Gk).diagonal(dim1=-2, dim2=-1).clamp(1e-6, 1.0)
    cov_raw = torch.sqrt(lev) * (wv_rel / wv_rel.mean(dim=-1, keepdim=True).clamp_min(1e-8))
    p_cov = cov_raw / cov_raw.mean(dim=-1, keepdim=True).clamp_min(1e-8)

    q_all = ((1.0 - alpha_cov) * p_obs + alpha_cov * p_cov).numpy().astype(np.float64)

    # 3. Unit-diagonal RBF repulsion kernel S_all [H, n, n]
    K_ker = K_pre if use_pre_rope_kernel else K_post
    k2 = K_ker.pow(2).sum(dim=-1)
    D2 = (k2.unsqueeze(2) + k2.unsqueeze(1) - 2.0 * torch.bmm(K_ker, K_ker.transpose(1, 2))).clamp_min(0.0)
    med_d2 = D2.reshape(H, -1).median(dim=-1).values.clamp_min(1e-6)
    S_all = torch.exp(-D2 / (rbf_bw * med_d2.view(H, 1, 1))).numpy().astype(np.float64)
    for r in range(H):
        np.fill_diagonal(S_all[r], 1.0)
    return q_all, S_all


def synthesize_head_quad(
    K_h: np.ndarray,
    V_h: np.ndarray,
    M_O_h: np.ndarray,
    A_h: np.ndarray,
    w_p: np.ndarray,
    Y: List[int],
    lam_w: float = 0.3,
    lam_v: float = 0.3,
    w_min: float = 1.0,
    w_max: float = 20.0,
    iso_factor: float = 0.15,
    fit_values: bool = True,
    safeguard: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Needle-Safe Ridge-Anchored Positive Quadrature (with w_min >= 1.0 -> beta >= 0!):
      - Exact post-RoPE keys K_h[Y].
      - Nesterov PG box-QP for w in [w_min, w_max] anchored at w = 1 (beta = 0).
      - Isolated needle guard: any landmark whose average probe mass < iso_factor / E
        keeps EXACT w_e = 1 (beta = 0) AND EXACT V_tilde_e = V_e (zero needle dilution!).
      - Ridge-anchored value fitting around V_Y for non-isolated bulk landmarks.
      - Per-head W_O-distortion safeguard vs pure eviction.
    """
    E = len(Y)
    A_Y = A_h[:, Y]
    V_Y = V_h[Y]
    sw = np.sqrt(w_p)
    A_Yw = (sw[:, None] * A_Y).astype(np.float64)

    H_qp = A_Yw.T @ A_Yw + lam_w * np.eye(E, dtype=np.float64)
    g_qp = A_Yw.T @ sw.astype(np.float64) + lam_w * np.ones(E, dtype=np.float64)
    w = _nesterov_box_qp(H_qp, g_qp, w_min, w_max, 30).astype(np.float32)

    col_mass = (w_p[:, None] * A_Y).sum(axis=0)  # [E]
    iso_mask = col_mass < (iso_factor / max(1, E))
    w[iso_mask] = 1.0

    Y_true = A_h @ V_h
    if fit_values:
        denom = np.maximum(A_Y @ w, 1e-6)
        P_comp = (A_Y * w[None, :]) / denom[:, None]
        Bw = sw[:, None] * P_comp
        BtB = Bw.T @ Bw + lam_v * np.eye(E, dtype=np.float32)
        rhs = Bw.T @ (sw[:, None] * (Y_true - P_comp @ V_Y))
        dV = np.linalg.solve(BtB, rhs)
        V_tilde = (V_Y + dV).astype(np.float32)
        V_tilde[iso_mask] = V_Y[iso_mask]
    else:
        V_tilde = V_Y.copy()

    if safeguard:
        gamma2 = float(np.sum(w_p * np.sum((Y_true @ M_O_h) * Y_true, axis=1))) + 1e-12
        d_c = A_Y @ w
        out_c = ((A_Y * w[None, :]) @ V_tilde) / np.maximum(d_c, 1e-6)[:, None]
        diff_c = out_c - Y_true
        loss_c = float(np.sum(w_p * (np.sum((diff_c @ M_O_h) * diff_c, axis=1) + gamma2 * (d_c - 1.0) ** 2)))
        d_e = A_Y.sum(axis=1)
        out_e = (A_Y @ V_Y) / np.maximum(d_e, 1e-6)[:, None]
        diff_e = out_e - Y_true
        loss_e = float(np.sum(w_p * (np.sum((diff_e @ M_O_h) * diff_e, axis=1) + gamma2 * (d_e - 1.0) ** 2)))
        if loss_e < loss_c:
            w = np.ones(E, dtype=np.float32)
            V_tilde = V_Y.copy()

    beta = np.log(w).astype(np.float32)
    return (
        torch.from_numpy(K_h[Y].copy()),
        torch.from_numpy(V_tilde),
        torch.from_numpy(beta),
    )


def synthesize_head_imp_qbg(
    K_h: np.ndarray,
    V_h: np.ndarray,
    M_O_h: np.ndarray,
    L_h: np.ndarray,
    lse_h: np.ndarray,
    A_h: np.ndarray,
    Theta_h: np.ndarray,
    w_p: np.ndarray,
    Y_all: List[int],
    use_quenched_beta: bool = True,
    merge_or_drop_guard: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Impulse + 1 Quenched Stein-Hermite Background Atom with Merge-or-Drop W_O Guard:
      - Uses E-1 exact impulses Y_imp = Y_all[:-1] + 1 quenched background atom covering B = [0..63] \\ Y_imp,
      - OR if merge_or_drop_guard=True, compares against keeping all E exact impulses Y_all (dropping the rest)
        and picks whichever has lower W_O distortion on Theta!
    """
    n, d = K_h.shape
    tau = 1.0 / math.sqrt(d)
    E = len(Y_all)
    Y_imp = sorted(Y_all[: max(0, E - 1)])
    imp_set = set(Y_imp)
    B_idx = [t for t in range(n) if t not in imp_set]

    ks = [K_h[t] for t in Y_imp]
    vs = [V_h[t] for t in Y_imp]
    bs = [0.0 for _ in Y_imp]

    if len(B_idx) == 1:
        ks.append(K_h[B_idx[0]])
        vs.append(V_h[B_idx[0]])
        bs.append(0.0)
    elif len(B_idx) > 1:
        m = len(B_idx)
        L_B = L_h[:, B_idx]
        m_B = L_B.max(axis=1, keepdims=True)
        exp_B = np.exp(L_B - m_B)
        sum_B = exp_B.sum(axis=1)
        lse_B = np.log(sum_B + 1e-12) + m_B[:, 0]
        p_B = exp_B / (sum_B[:, None] + 1e-12)
        alpha_m = np.exp(np.clip(lse_B - lse_h, -30.0, 0.0))

        pw = w_p * (alpha_m + 1e-4)
        pw /= pw.sum()
        w_gibbs = (pw[:, None] * p_B).sum(axis=0)
        w_t = 0.8 * w_gibbs + 0.2 / m

        k_bg = (w_t[:, None] * K_h[B_idx]).sum(axis=0)
        v_bg = (w_t[:, None] * V_h[B_idx]).sum(axis=0)

        if use_quenched_beta:
            g_q = lse_B - (Theta_h @ k_bg) * tau
            nu = w_p * (alpha_m * (1.0 - alpha_m) + 0.05)
            nu /= nu.sum()
            beta_bg = float(np.clip(np.sum(nu * g_q), 0.0, math.log(m) + 4.0))
        else:
            beta_bg = math.log(m)
        ks.append(k_bg.astype(np.float32))
        vs.append(v_bg.astype(np.float32))
        bs.append(beta_bg)

    K_cand = np.stack(ks, axis=0).astype(np.float32)
    V_cand = np.stack(vs, axis=0).astype(np.float32)
    b_cand = np.array(bs, dtype=np.float32)

    if merge_or_drop_guard and E >= 2:
        Y_true = A_h @ V_h
        gamma2 = float(np.sum(w_p * np.sum((Y_true @ M_O_h) * Y_true, axis=1))) + 1e-12
        # Eval candidate (E-1 impulses + 1 quenched bg)
        Lc = (Theta_h @ K_cand.T) * tau + b_cand[None, :]
        exp_c = np.exp(np.clip(Lc - lse_h[:, None], -30.0, 20.0))
        dc = exp_c.sum(axis=1)
        out_c = (exp_c @ V_cand) / np.maximum(dc, 1e-6)[:, None]
        diff_c = out_c - Y_true
        loss_c = float(np.sum(w_p * (np.sum((diff_c @ M_O_h) * diff_c, axis=1) + gamma2 * (dc - 1.0) ** 2)))
        # Eval E exact impulses (drop rest)
        Ys = sorted(Y_all)
        A_Y = A_h[:, Ys]
        de = A_Y.sum(axis=1)
        out_e = (A_Y @ V_h[Ys]) / np.maximum(de, 1e-6)[:, None]
        diff_e = out_e - Y_true
        loss_e = float(np.sum(w_p * (np.sum((diff_e @ M_O_h) * diff_e, axis=1) + gamma2 * (de - 1.0) ** 2)))
        if loss_e < loss_c:
            return (
                torch.from_numpy(K_h[Ys].copy()),
                torch.from_numpy(V_h[Ys].copy()),
                torch.zeros((E,), dtype=torch.float32),
            )

    return torch.from_numpy(K_cand), torch.from_numpy(V_cand), torch.from_numpy(b_cand)


def make_qeb_dpp_quad(
    alloc: str = "spectral_tail",     # 'spectral_tail', 'uniform'
    selector: str = "dpp",            # 'dpp', 'topk'
    synthesizer: str = "ridge_quad",  # 'ridge_quad', 'evict', 'imp_qbg', 'imp_tome'
    alpha_cov: float = 0.5,
    use_pre_rope_lev: bool = True,
    use_pre_rope_kernel: bool = False,
    use_ea_obs: bool = True,
    use_eb_prior: bool = True,
    use_ema_prior: bool = True,
    use_global_probe_weights: bool = True,
    mass_floor: float = 0.04,
    mass_power: float = 1.0,
    needle_eig_mix: float = 0.0,
    dpp_lam: float = 0.05,
    lam_w: float = 0.3,
    lam_v: float = 0.3,
    w_min: float = 1.0,
    w_max: float = 20.0,
    iso_factor: float = 0.15,
    fit_values: bool = True,
    safeguard: bool = True,
    max_per_head: int = 24,
) -> Callable[[BlockContext], CompressedBlock]:
    def compress(ctx: BlockContext) -> CompressedBlock:
        L, H_kv, n = ctx.num_layers, ctx.num_kv_heads, ctx.n
        H = L * H_kv
        B = ctx.budget

        bc = build_fast_context(
            ctx,
            use_eb_prior=use_eb_prior,
            use_ema_prior=use_ema_prior,
            use_global_probe_weights=use_global_probe_weights,
        )

        # 1. Cross-head budget allocation E_r
        if alloc == "uniform":
            base = B // H
            extra = B - base * H
            E_alloc = np.array([base + (1 if r < extra else 0) for r in range(H)], dtype=np.int64)
        elif alloc == "spectral_tail":
            E_alloc = allocate_spectral_tail(
                bc, B, max_per_head=max_per_head,
                mass_floor=mass_floor, mass_power=mass_power,
                needle_eig_mix=needle_eig_mix, use_pre_rope_needle=use_pre_rope_lev,
            )
        else:
            raise ValueError(alloc)

        # 2. Within-head landmark selection
        q_all, S_all = build_dpp_quality_and_kernel(
            bc,
            alpha_cov=alpha_cov,
            use_pre_rope_lev=use_pre_rope_lev,
            use_pre_rope_kernel=use_pre_rope_kernel,
            use_ea_obs=use_ea_obs,
        )
        if selector == "dpp":
            sel_mat = _fastgreedy_dpp_batch(q_all, S_all, E_alloc, dpp_lam)
        elif selector == "topk":
            max_E = int(E_alloc.max())
            sel_mat = np.full((H, max_E), -1, dtype=np.int64)
            for r in range(H):
                k_need = int(E_alloc[r])
                sel_mat[r, :k_need] = np.argsort(-q_all[r])[:k_need]
        else:
            raise ValueError(selector)

        # 3. Synthesize compressed entries
        K_np = bc["K"].numpy()
        V_np = bc["V"].numpy()
        MO_np = bc["M_O_rel"].numpy()
        A_np = bc["A"].numpy()
        wp_np = bc["w_probe"].numpy()
        L_np = bc["logits"].numpy()
        lse_np = bc["lse_blk"].numpy()
        Theta_np = bc["Theta"].numpy()

        k_t = [[None] * H_kv for _ in range(L)]
        v_t = [[None] * H_kv for _ in range(L)]
        b_t = [[None] * H_kv for _ in range(L)]

        for l in range(L):
            for kh in range(H_kv):
                r = l * H_kv + kh
                E_r = int(E_alloc[r])
                Y_ordered = [int(sel_mat[r, i]) for i in range(E_r)]
                Y_sorted = sorted(Y_ordered)
                if synthesizer == "evict":
                    kt = torch.from_numpy(K_np[r, Y_sorted].copy())
                    vt = torch.from_numpy(V_np[r, Y_sorted].copy())
                    bt = torch.zeros((E_r,), dtype=torch.float32)
                elif synthesizer == "ridge_quad":
                    kt, vt, bt = synthesize_head_quad(
                        K_np[r], V_np[r], MO_np[r], A_np[r], wp_np[r], Y_sorted,
                        lam_w=lam_w, lam_v=lam_v, w_min=w_min, w_max=w_max,
                        iso_factor=iso_factor, fit_values=fit_values, safeguard=safeguard,
                    )
                elif synthesizer == "imp_qbg":
                    kt, vt, bt = synthesize_head_imp_qbg(
                        K_np[r], V_np[r], MO_np[r], L_np[r], lse_np[r], A_np[r], Theta_np[r], wp_np[r],
                        Y_ordered, use_quenched_beta=True, merge_or_drop_guard=safeguard,
                    )
                elif synthesizer == "imp_tome":
                    kt, vt, bt = synthesize_head_imp_qbg(
                        K_np[r], V_np[r], MO_np[r], L_np[r], lse_np[r], A_np[r], Theta_np[r], wp_np[r],
                        Y_ordered, use_quenched_beta=False, merge_or_drop_guard=safeguard,
                    )
                else:
                    raise ValueError(synthesizer)
                k_t[l][kh] = kt
                v_t[l][kh] = vt
                b_t[l][kh] = bt
        return CompressedBlock(k_t, v_t, b_t)
    return compress
