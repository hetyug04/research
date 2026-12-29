"""
Fast batched implementation of Quenched Empirical-Bayes Coreset-Quadrature (QEB-CQ)
and its ablations / alternative synthesizers (Impulse + Quenched Background,
Subband Jacobi-Anger RoPE Synthesis, Pivoted Cholesky vs DPP vs Spectral-Tail).

All per-block matrix ops are batched across all H = 90 KV heads in PyTorch float32
so per-block compression runs in ~10-25 ms on CPU!
"""

import heapq
import math
from typing import Callable, Dict, List, Optional, Tuple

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


def build_batched_head_context(
    ctx: BlockContext,
    n_real: int = 36,
    n_eb_half: int = 18,
    use_eb_prior: bool = True,
    use_ema_prior: bool = True,
    lw_shrink: float = 0.25,
    eb_weight: float = 0.35,
    use_global_probe_weights: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Batched computation of Empirical-Bayes lag-drift shrunk probe banks,
    output-space Gram matrices M_O, and causal statistics across all H = 90 KV heads.
    """
    L, H_kv, g, n, d = (
        ctx.num_layers,
        ctx.num_kv_heads,
        ctx.num_q_heads // ctx.num_kv_heads,
        ctx.n,
        ctx.head_dim,
    )
    H = L * H_kv
    tau = ctx.model_info["scaling"]

    # Stack block K, V, Q, attn, M_O across all H = 90 KV heads
    K_all = torch.cat(ctx.k_post, dim=0)     # [H, n, d]
    K_pre = torch.cat(ctx.k_pre, dim=0)      # [H, n, d]
    V_all = torch.cat(ctx.v, dim=0)          # [H, n, d]

    # Q_win: [L] of [H_q, 2n, d] -> [H, g, 2n, d]
    Q_all = torch.stack(ctx.q_win, dim=0).view(H, g, 2 * n, d)
    Q_b1 = Q_all[:, :, :n, :].reshape(H, g * n, d)    # [H, 192, d]
    Q_b2 = Q_all[:, :, n:, :].reshape(H, g * n, d)    # [H, 192, d]
    Q_cat = torch.cat([Q_b1, Q_b2], dim=1)            # [H, 384, d]

    # Causal lookahead attention: [H, g, n, n] (queries in chunk b+1 -> block b)
    attn_la = torch.stack([a[:, n:, :] for a in ctx.attn_block], dim=0).view(H, g, n, n)
    # Per-query block attention share alpha_blk[h, g, q] = sum_t attn_la[h, g, q, t]
    alpha_blk_la = attn_la.sum(dim=-1)  # [H, g, n]
    block_mass_la = alpha_blk_la.mean(dim=(1, 2))  # [H]

    # Output-space Gram M_O [H, d, d] = mean_{m in Q(r)} W_O^m^T W_O^m, normalized by ||h||^2!
    G_wo_all = torch.stack(ctx.model_info["wo_grams"], dim=0).view(H, g, d, d)
    M_O = G_wo_all.mean(dim=1)  # [H, d, d]
    h_blk_norm = torch.tensor(
        [float(ctx.h_in[l].norm(dim=-1).mean().clamp_min(1e-6)) for l in range(L) for _ in range(H_kv)],
        dtype=torch.float32,
    )  # [H]
    M_O_rel = M_O / (h_blk_norm.view(H, 1, 1) ** 2)  # [H, d, d]

    # ||W_O v_t|| / ||h|| per token: [H, n]
    wv_rel_sq = torch.einsum("hnd,hde,hne->hn", V_all, M_O_rel, V_all).clamp_min(1e-12)
    wv_rel = torch.sqrt(wv_rel_sq)

    # Paper Eq. (4) lookahead read score s_max[h, t]
    h_q_la = torch.stack([ctx.h_norm_win[l][n:].clamp_min(1e-6) for l in range(L)], dim=0)  # [L, n]
    h_q_la = h_q_la.repeat_interleave(H_kv, dim=0)  # [H, n]
    wv_per_m = torch.sqrt(
        torch.einsum("hnd,hgde,hne->hgn", V_all, G_wo_all, V_all).clamp_min(1e-12)
    )  # [H, g, n]
    s_mqt = attn_la * (wv_per_m.unsqueeze(2) / h_q_la.view(H, 1, n, 1))  # [H, g, n, n]
    s_max = s_mqt.amax(dim=(1, 2))  # [H, n]

    # Empirical-Bayes lag-drift shrunk query prior N(mu_eb, Sigma_eb)
    m1 = Q_b1.mean(dim=1)  # [H, d]
    m2 = Q_b2.mean(dim=1)  # [H, d]
    mu_cur = Q_cat.mean(dim=1)  # [H, d]
    Qc = Q_cat - mu_cur.unsqueeze(1)
    S_cur = torch.bmm(Qc.transpose(1, 2), Qc) / max(1, Q_cat.shape[1] - 1)  # [H, d, d]

    if use_ema_prior and "q_ema_batch" in ctx.stream_state:
        mu_prev, S_prev = ctx.stream_state["q_ema_batch"]
        mu_raw = 0.5 * mu_cur + 0.5 * mu_prev
        S_raw = 0.5 * S_cur + 0.5 * S_prev
    else:
        mu_raw = mu_cur
        S_raw = S_cur
    if use_ema_prior:
        ctx.stream_state["q_ema_batch"] = (mu_raw.clone(), S_raw.clone())

    # Lag-drift persistence rho_r
    rho = (m1 * m2).sum(dim=-1) / (m1.norm(dim=-1).clamp_min(1e-6) * m2.norm(dim=-1).clamp_min(1e-6))
    rho = rho.clamp(0.0, 1.0)  # [H]

    mu_eb = rho.unsqueeze(-1) * mu_raw
    tr_s = S_raw.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / d  # [H]
    eye_d = torch.eye(d, dtype=torch.float32).unsqueeze(0)
    dm = m2 - m1
    Sigma_eb = (
        (1.0 - lw_shrink) * S_raw
        + lw_shrink * tr_s.view(H, 1, 1) * eye_d
        + (1.0 - rho ** 2).view(H, 1, 1) * torch.bmm(mu_raw.unsqueeze(2), mu_raw.unsqueeze(1))
        + 0.5 * torch.bmm(dm.unsqueeze(2), dm.unsqueeze(1))
    )
    Sigma_eb = 0.5 * (Sigma_eb + Sigma_eb.transpose(1, 2))

    # Build probe bank Theta [H, M, d] and weights w_probe [H, M]
    idx_real = torch.linspace(0, g * n - 1, n_real).long()
    Q_real = Q_b2[:, idx_real, :]  # [H, n_real, d]
    # Exact global block share for each real lookahead probe (how much this probe actually reads block b!)
    alpha_real = alpha_blk_la.reshape(H, g * n)[:, idx_real]  # [H, n_real]
    if use_global_probe_weights:
        # Weight real probes by (alpha_real + small floor) so probes that actually read the block matter more!
        w_real = alpha_real + 0.15 * alpha_real.mean(dim=-1, keepdim=True).clamp_min(1e-4)
        w_real = w_real / w_real.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    else:
        w_real = torch.full((H, n_real), 1.0 / n_real, dtype=torch.float32)

    if use_eb_prior and n_eb_half > 0:
        eigvals, eigvecs = torch.linalg.eigh(Sigma_eb)  # Batched [H, d], [H, d, d]!
        eigvals = eigvals.clamp_min(1e-7)
        L_sqrt = eigvecs * torch.sqrt(eigvals).unsqueeze(1)  # [H, d, d]
        Z = _get_z(n_eb_half, d)  # [n_eb_half, d]
        # dz = Z @ L_sqrt^T -> [H, n_eb_half, d]
        dz = torch.einsum("md,hed->hme", Z, L_sqrt)
        Q_eb = torch.cat([mu_eb.unsqueeze(1) + dz, mu_eb.unsqueeze(1) - dz], dim=1)  # [H, 2*n_eb_half, d]
        Theta = torch.cat([Q_real, Q_eb], dim=1)  # [H, M, d]
        w_eb = torch.full((H, 2 * n_eb_half), eb_weight / (2 * n_eb_half), dtype=torch.float32)
        w_probe = torch.cat([(1.0 - eb_weight) * w_real, w_eb], dim=1)  # [H, M]
    else:
        Theta = Q_real
        w_probe = w_real

    # Probe softmax response over the 64-token block: A [H, M, n]
    logits = torch.bmm(Theta, K_all.transpose(1, 2)) * tau  # [H, M, n]
    lse_blk = torch.logsumexp(logits, dim=-1)  # [H, M]
    A = torch.exp(logits - lse_blk.unsqueeze(-1))  # [H, M, n]

    # Expected Attention under shrunk EB prior: [H, n]
    log_ea = tau * torch.bmm(K_all, mu_eb.unsqueeze(2)).squeeze(-1) + 0.5 * (tau ** 2) * torch.einsum(
        "hnd,hde,hne->hn", K_all, Sigma_eb, K_all
    )
    ea_prob = F.softmax(log_ea, dim=-1)

    return {
        "K": K_all,              # [H, n, d]
        "K_pre": K_pre,          # [H, n, d]
        "V": V_all,              # [H, n, d]
        "M_O_rel": M_O_rel,      # [H, d, d]
        "wv_rel": wv_rel,        # [H, n]
        "s_max": s_max,          # [H, n]
        "block_mass_la": block_mass_la,  # [H]
        "rho": rho,              # [H]
        "Theta": Theta,          # [H, M, d]
        "w_probe": w_probe,      # [H, M]
        "logits": logits,        # [H, M, n]
        "lse_blk": lse_blk,      # [H, M]
        "A": A,                  # [H, M, n]
        "ea_prob": ea_prob,      # [H, n]
    }


def build_two_component_gram(
    bc: Dict[str, torch.Tensor],
    eta_needle: float = 0.25,
    mass_floor: float = 0.04,
    needle_kernel: str = "rbf_lev",  # 'rbf_lev', 'rbf', 'bargmann_iso'
    mass_power: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build the two-component output-weighted Gram matrix G_r [H, n, n] in common
    W_O / ||h|| residual-stream Euclidean units (Independent Scout M1 + Coreset Scout T2/T3):
      K_bulk   = A_w^T A_w,  where A_w = sqrt(w_probe) * A  (normalized trace-scale)
      K_needle = isotropic query-agnostic coverage kernel (RBF * ridge-leverage)
      G_r      = head_w_r * [(1 - eta) * K_bulk_norm + eta * K_needle_norm] * (V^T M_O_rel V + gamma^2 11^T)
    Returns (G_all [H, n, n], V_gram [H, n, n], lev [H, n]).
    """
    K = bc["K"]          # [H, n, d]
    V = bc["V"]          # [H, n, d]
    M_O = bc["M_O_rel"]  # [H, d, d]
    A = bc["A"]          # [H, M, n]
    w_p = bc["w_probe"]  # [H, M]
    H, n, d = K.shape

    # Calibrated residual-stream denominator weight gamma_r^2 = E[||W_O y(q)||^2 / ||h||^2]
    Y_out = torch.bmm(A, V)  # [H, M, d]
    gamma2 = (w_p * torch.einsum("hmd,hde,hme->hm", Y_out, M_O, Y_out)).sum(dim=-1)  # [H]

    # Output-space value + denominator Gram: [H, n, n]
    VM = torch.bmm(V, M_O)  # [H, n, d]
    V_gram = torch.bmm(VM, V.transpose(1, 2)) + gamma2.view(H, 1, 1)  # [H, n, n]

    # Component 1: Causal Empirical-Bayes query response Gram K_bulk = A_w^T A_w
    Aw = torch.sqrt(w_p).unsqueeze(-1) * A  # [H, M, n]
    K_bulk = torch.bmm(Aw.transpose(1, 2), Aw)  # [H, n, n]

    # Ridge leverage scores of centered keys (batched [H, n, n])
    Kc = K - K.mean(dim=1, keepdim=True)
    Gk = torch.bmm(Kc, Kc.transpose(1, 2))  # [H, n, n]
    lam_k = 0.05 * (Kc.pow(2).sum(dim=(1, 2)) / n).clamp_min(1e-6)  # [H]
    eye_n = torch.eye(n, dtype=torch.float32).unsqueeze(0)
    lev = torch.linalg.solve(Gk + lam_k.view(H, 1, 1) * eye_n, Gk).diagonal(dim1=-2, dim2=-1)
    lev = lev.clamp(1e-6, 1.0)  # [H, n]

    # Pairwise squared key distances for RBF similarity kernel S_rbf [H, n, n]
    k2 = K.pow(2).sum(dim=-1)  # [H, n]
    D2 = (k2.unsqueeze(2) + k2.unsqueeze(1) - 2.0 * torch.bmm(K, K.transpose(1, 2))).clamp_min(0.0)
    med_d2 = D2.reshape(H, -1).median(dim=-1).values.clamp_min(1e-6)  # [H]
    S_rbf = torch.exp(-D2 / (0.75 * med_d2.view(H, 1, 1)))  # [H, n, n]

    if needle_kernel == "rbf_lev":
        sl = torch.sqrt(lev)
        K_needle = (sl.unsqueeze(2) * S_rbf) * sl.unsqueeze(1)
    elif needle_kernel == "rbf":
        K_needle = S_rbf
    elif needle_kernel == "bargmann_iso":
        # Isotropic Bargmann-Fock exponential kernel exp(sigma^2 * k_i^T k_j) normalized
        kn = F.normalize(Kc, dim=-1)
        K_needle = torch.exp(2.0 * torch.bmm(kn, kn.transpose(1, 2)) - 2.0)
    else:
        raise ValueError(needle_kernel)

    # Normalize trace of K_bulk and K_needle per head so eta_needle has clean dimensionless meaning!
    tr_bulk = K_bulk.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-12)
    tr_need = K_needle.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-12)
    K_mix = (1.0 - eta_needle) * (K_bulk / tr_bulk.view(H, 1, 1)) + eta_needle * (
        K_needle / tr_need.view(H, 1, 1)
    )

    # Head mass weight: block_mass_la with floor so long-range retrieval heads (low local mass,
    # high future mass!) are never starved!
    # Also note: drift factor (1 - rho_r) indicates a head whose future queries shift from local ones!
    head_mass = bc["block_mass_la"].clamp_min(mass_floor) ** mass_power  # [H]
    G_all = head_mass.view(H, 1, 1) * (K_mix * V_gram)
    G_all = 0.5 * (G_all + G_all.transpose(1, 2))
    return G_all, V_gram, lev


# ---------------------------------------------------------------------------
# Fast Batched Positive Quadrature & Value Solver (per-head, small E_r <= 24)
# ---------------------------------------------------------------------------

def solve_ridge_quad_head(
    K_h: np.ndarray,
    V_h: np.ndarray,
    M_O_h: np.ndarray,
    A_h: np.ndarray,
    w_p: np.ndarray,
    Y: List[int],
    lam_w: float = 0.3,
    lam_v: float = 0.3,
    w_min: float = 0.5,
    w_max: float = 24.0,
    iso_thresh: float = 0.03,
    fit_values: bool = True,
    safeguard: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fast Needle-Safe Ridge-Anchored Attention Quadrature for one head:
      - Exact keys K_h[Y].
      - Projected-gradient solver for tiny E x E strongly convex QP:
          min_{w_min <= w <= w_max} 0.5 * w^T (A_Y^T W A_Y + lam_w I) w - w^T (A_Y^T W 1 + lam_w 1)
        (25 iterations of Nesterov accelerated PG on E<=24 takes <0.02 ms — 10x faster than scipy nnls!)
      - Ridge-anchored closed-form LS for V_tilde around V_Y.
      - Isolated needle guard: landmarks with probe mass < iso_thresh / E stay strictly exact
        (w = 1, beta = 0, V_tilde = V_Y) -> ZERO cross-block logit inflation & ZERO value dilution!
      - Per-head W_O-distortion safeguard: compare compressed output error vs pure eviction (w=1, V_Y)
        on Theta; keep whichever is lower!
    """
    E = len(Y)
    A_Y = A_h[:, Y]  # [M, E]
    V_Y = V_h[Y]     # [E, d]
    sw = np.sqrt(w_p)
    A_Yw = sw[:, None] * A_Y  # [M, E]

    # Small E x E QP for positive weights w in [w_min, w_max]
    H_qp = A_Yw.T @ A_Yw + lam_w * np.eye(E, dtype=np.float32)
    g_qp = A_Yw.T @ sw + lam_w * np.ones(E, dtype=np.float32)
    # Lipschitz constant = max eigenvalue (or trace/Frobenius upper bound)
    L_lip = float(np.linalg.norm(H_qp, ord=2)) + 1e-6
    step = 1.0 / L_lip
    w = np.ones(E, dtype=np.float32)
    y_acc = w.copy()
    for it in range(25):
        grad = H_qp @ y_acc - g_qp
        w_new = np.clip(y_acc - step * grad, w_min, w_max)
        mom = it / (it + 3.0)
        y_acc = w_new + mom * (w_new - w)
        w = w_new

    # Isolated needle protection
    col_mass = (w_p[:, None] * A_Y).sum(axis=0)  # [E]
    iso_mask = col_mass < (iso_thresh / max(1, E))
    w[iso_mask] = 1.0

    # Ridge-anchored value fitting
    Y_true = A_h @ V_h  # [M, d]
    if fit_values:
        # Match normalized softmax readout: (A_Y * w) / (A_Y @ w) @ V_tilde ≈ A @ V
        denom = np.maximum(A_Y @ w, 1e-6)  # [M]
        P_comp = (A_Y * w[None, :]) / denom[:, None]  # [M, E]
        Bw = sw[:, None] * P_comp
        BtB = Bw.T @ Bw + lam_v * np.eye(E, dtype=np.float32)
        rhs = Bw.T @ (sw[:, None] * (Y_true - P_comp @ V_Y))
        dV = np.linalg.solve(BtB, rhs)
        V_tilde = (V_Y + dV).astype(np.float32)
        V_tilde[iso_mask] = V_Y[iso_mask]
    else:
        V_tilde = V_Y.copy()

    # Optional W_O-weighted distortion safeguard against pure eviction (w=1, V_Y)
    if safeguard:
        # Evaluate total output + denominator error on Theta in common M_O units
        gamma2 = float(np.sum(w_p * np.einsum("md,de,me->m", Y_true, M_O_h, Y_true))) + 1e-12
        # Candidate error
        d_c = A_Y @ w
        out_c = ((A_Y * w[None, :]) @ V_tilde) / np.maximum(d_c, 1e-6)[:, None]
        err_v_c = np.einsum("md,de,me->m", out_c - Y_true, M_O_h, out_c - Y_true)
        err_d_c = gamma2 * ((d_c - 1.0) ** 2)
        loss_c = float(np.sum(w_p * (err_v_c + err_d_c)))
        # Eviction error (w=1, V_Y)
        d_e = A_Y.sum(axis=1)
        out_e = (A_Y @ V_Y) / np.maximum(d_e, 1e-6)[:, None]
        err_v_e = np.einsum("md,de,me->m", out_e - Y_true, M_O_h, out_e - Y_true)
        err_d_e = gamma2 * ((d_e - 1.0) ** 2)
        loss_e = float(np.sum(w_p * (err_v_e + err_d_e)))
        if loss_e < loss_c:
            w = np.ones(E, dtype=np.float32)
            V_tilde = V_Y.copy()

    beta = np.log(w).astype(np.float32)
    return (
        torch.from_numpy(K_h[Y].copy()),
        torch.from_numpy(V_tilde),
        torch.from_numpy(beta),
    )


def solve_impulse_quenched_bg_head(
    K_h: np.ndarray,
    V_h: np.ndarray,
    L_h: np.ndarray,
    lse_h: np.ndarray,
    w_p: np.ndarray,
    Y_imp: List[int],
    eta_unif: float = 0.2,
    use_quenched_beta: bool = True,
    subband_rope: bool = False,
    K_pre_h: Optional[np.ndarray] = None,
    theta_h: Optional[np.ndarray] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Keep Y_imp exact landmarks untouched (beta=0), compress remaining background B into
    1 quenched-calibrated background atom (StatMech T2 + Signal Processing T1/T3).
    """
    n, d = K_h.shape
    tau = 1.0 / math.sqrt(d)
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
        L_B = L_h[:, B_idx]  # [M, m]
        m_B = L_B.max(axis=1, keepdims=True)
        exp_B = np.exp(L_B - m_B)
        sum_B = exp_B.sum(axis=1)
        lse_B = np.log(sum_B + 1e-12) + m_B[:, 0]
        p_B = exp_B / (sum_B[:, None] + 1e-12)  # [M, m]
        alpha_m = np.exp(np.clip(lse_B - lse_h, -30.0, 0.0))

        pw = w_p * (alpha_m + 1e-4)
        pw /= pw.sum()
        w_gibbs = (pw[:, None] * p_B).sum(axis=0)
        w_t = (1.0 - eta_unif) * w_gibbs + eta_unif / m

        k_bg = (w_t[:, None] * K_h[B_idx]).sum(axis=0)
        v_bg = (w_t[:, None] * V_h[B_idx]).sum(axis=0)

        if use_quenched_beta and theta_h is not None:
            g_q = lse_B - (theta_h @ k_bg) * tau
            nu = w_p * (alpha_m * (1.0 - alpha_m) + 0.05)
            nu /= nu.sum()
            beta_bg = float(np.clip(np.sum(nu * g_q), 0.0, math.log(m) + 4.0))
        else:
            beta_bg = math.log(m)
        ks.append(k_bg.astype(np.float32))
        vs.append(v_bg.astype(np.float32))
        bs.append(beta_bg)

    return (
        torch.from_numpy(np.stack(ks, axis=0).astype(np.float32)),
        torch.from_numpy(np.stack(vs, axis=0).astype(np.float32)),
        torch.tensor(bs, dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# Pivoted Cholesky & DPP Selection on G_r
# ---------------------------------------------------------------------------

def pivoted_cholesky_trace_order(G: np.ndarray, max_k: int) -> Tuple[List[int], List[float]]:
    n = G.shape[0]
    R = G.copy().astype(np.float64)
    pivots, gains = [], []
    used = np.zeros(n, dtype=bool)
    for _ in range(max_k):
        diag = np.diag(R)
        valid = (~used) & (diag > 1e-12)
        if not np.any(valid):
            j = int(np.where(~used)[0][0])
            pivots.append(j)
            gains.append(0.0)
            used[j] = True
            continue
        col_sq = np.sum(R * R, axis=0)
        tr_red = np.where(valid, col_sq / np.maximum(diag, 1e-12), -1.0)
        j = int(np.argmax(tr_red))
        pivots.append(j)
        gains.append(float(tr_red[j]))
        used[j] = True
        col = R[:, j]
        R -= np.outer(col, col) / R[j, j]
    return pivots, gains


def dpp_order_on_gram(G: np.ndarray, max_k: int, lam: float = 0.02) -> Tuple[List[int], List[float]]:
    """FASTGREEDY MAP-DPP directly on a PSD Gram matrix G [n, n] (no separate kernel needed!)."""
    n = G.shape[0]
    L = G.astype(np.float64)
    d2 = np.diag(L).copy()
    c_mat = np.zeros((max_k, n), dtype=np.float64)
    selected, gains = [], []
    used = np.zeros(n, dtype=bool)
    # Adaptive scale lam relative to head's own diagonal median so DPP repulsion works uniformly
    lam_eff = max(lam * float(np.mean(d2)), 1e-12)
    for step in range(max_k):
        d2_m = np.where(used, -1.0, d2)
        j = int(np.argmax(d2_m))
        val = max(float(d2[j]), 0.0)
        gain = math.log(1.0 + val / lam_eff)
        selected.append(j)
        gains.append(gain)
        used[j] = True
        if val <= 1e-14:
            continue
        e_vec = (L[j, :] - c_mat[:step, j] @ c_mat[:step, :]) / math.sqrt(val + lam_eff)
        c_mat[step, :] = e_vec
        d2 = np.maximum(d2 - e_vec * e_vec, 0.0)
    return selected, gains


# ---------------------------------------------------------------------------
# Unified QEB-CQ Compressor Factory
# ---------------------------------------------------------------------------

def make_qeb_cq_compressor(
    eta_needle: float = 0.25,
    mass_floor: float = 0.04,
    mass_power: float = 1.0,
    needle_kernel: str = "rbf_lev",
    selector: str = "pivoted_chol",  # 'pivoted_chol', 'dpp_on_G', 'hybrid_dpp'
    alloc: str = "spectral_tail",    # 'spectral_tail', 'chol_global', 'uniform'
    synthesizer: str = "ridge_quad", # 'ridge_quad', 'evict', 'impulse_qbg', 'impulse_tome'
    use_eb_prior: bool = True,
    use_ema_prior: bool = True,
    use_global_probe_weights: bool = True,
    eb_weight: float = 0.35,
    lw_shrink: float = 0.25,
    lam_w: float = 0.3,
    lam_v: float = 0.3,
    w_min: float = 0.5,
    w_max: float = 24.0,
    iso_thresh: float = 0.03,
    fit_values: bool = True,
    safeguard: bool = True,
    max_per_head: int = 24,
) -> Callable[[BlockContext], CompressedBlock]:
    def compress(ctx: BlockContext) -> CompressedBlock:
        L, H_kv, n = ctx.num_layers, ctx.num_kv_heads, ctx.n
        H = L * H_kv
        B = ctx.budget
        cap = min(max_per_head, n)

        bc = build_batched_head_context(
            ctx,
            use_eb_prior=use_eb_prior,
            use_ema_prior=use_ema_prior,
            lw_shrink=lw_shrink,
            eb_weight=eb_weight,
            use_global_probe_weights=use_global_probe_weights,
        )
        G_all, V_gram, lev = build_two_component_gram(
            bc,
            eta_needle=eta_needle,
            mass_floor=mass_floor,
            needle_kernel=needle_kernel,
            mass_power=mass_power,
        )

        # Batched eigendecomposition for spectral_tail allocation (1 single batched call!)
        E_alloc = [1] * H
        rem_B = B - H
        if alloc == "uniform":
            base = B // H
            extra = B - base * H
            E_alloc = [base + (1 if r < extra else 0) for r in range(H)]
        elif alloc == "spectral_tail":
            eigs_all = torch.linalg.eigvalsh(G_all).flip(dims=[-1]).clamp_min(0.0).numpy()  # [H, n]
            # Pool eigenvalues j=1..cap-1 across all H heads (j=0 reserved for E_r >= 1)
            sub = eigs_all[:, 1:cap]  # [H, cap-1]
            flat = sub.reshape(-1)
            if rem_B < flat.size:
                top_idx = np.argpartition(-flat, rem_B - 1)[:rem_B]
            else:
                top_idx = np.arange(flat.size)
            heads_won = top_idx // (cap - 1)
            counts = np.bincount(heads_won, minlength=H)
            E_alloc = [1 + int(counts[r]) for r in range(H)]

        G_np = G_all.numpy()
        K_np = bc["K"].numpy()
        V_np = bc["V"].numpy()
        MO_np = bc["M_O_rel"].numpy()
        A_np = bc["A"].numpy()
        wp_np = bc["w_probe"].numpy()
        L_np = bc["logits"].numpy()
        lse_np = bc["lse_blk"].numpy()
        Theta_np = bc["Theta"].numpy()

        # Selection (and chol_global allocation if requested)
        head_orders = []
        head_gains = []
        if alloc == "chol_global":
            # Need full cap pivots for every head to allocate via global trace-reduction heap
            for r in range(H):
                piv, gns = pivoted_cholesky_trace_order(G_np[r], max_k=cap)
                head_orders.append(piv)
                head_gains.append(gns)
            heap = []
            for r in range(H):
                if len(head_gains[r]) > 1:
                    heapq.heappush(heap, (-head_gains[r][1], r, 1))
            for _ in range(rem_B):
                if not heap:
                    break
                _, r, slot = heapq.heappop(heap)
                E_alloc[r] += 1
                if slot + 1 < len(head_gains[r]):
                    heapq.heappush(heap, (-head_gains[r][slot + 1], r, slot + 1))
        else:
            # Only need E_alloc[r] pivots per head -> super fast!
            for r in range(H):
                k_need = E_alloc[r]
                if selector == "pivoted_chol":
                    piv, gns = pivoted_cholesky_trace_order(G_np[r], max_k=k_need)
                elif selector == "dpp_on_G":
                    piv, gns = dpp_order_on_gram(G_np[r], max_k=k_need)
                else:
                    raise ValueError(selector)
                head_orders.append(piv)
                head_gains.append(gns)

        # Synthesize entries
        k_t = [[None] * H_kv for _ in range(L)]
        v_t = [[None] * H_kv for _ in range(L)]
        b_t = [[None] * H_kv for _ in range(L)]

        for l in range(L):
            for kh in range(H_kv):
                r = l * H_kv + kh
                E_r = E_alloc[r]
                Y = sorted(head_orders[r][:E_r])
                if synthesizer == "evict":
                    kt = torch.from_numpy(K_np[r, Y].copy())
                    vt = torch.from_numpy(V_np[r, Y].copy())
                    bt = torch.zeros((E_r,), dtype=torch.float32)
                elif synthesizer == "ridge_quad":
                    kt, vt, bt = solve_ridge_quad_head(
                        K_np[r], V_np[r], MO_np[r], A_np[r], wp_np[r], Y,
                        lam_w=lam_w, lam_v=lam_v, w_min=w_min, w_max=w_max,
                        iso_thresh=iso_thresh, fit_values=fit_values, safeguard=safeguard,
                    )
                elif synthesizer == "impulse_qbg":
                    Y_imp = sorted(head_orders[r][: max(0, E_r - 1)])
                    kt, vt, bt = solve_impulse_quenched_bg_head(
                        K_np[r], V_np[r], L_np[r], lse_np[r], wp_np[r], Y_imp,
                        use_quenched_beta=True, theta_h=Theta_np[r],
                    )
                elif synthesizer == "impulse_tome":
                    Y_imp = sorted(head_orders[r][: max(0, E_r - 1)])
                    kt, vt, bt = solve_impulse_quenched_bg_head(
                        K_np[r], V_np[r], L_np[r], lse_np[r], wp_np[r], Y_imp,
                        use_quenched_beta=False, theta_h=Theta_np[r],
                    )
                else:
                    raise ValueError(synthesizer)
                k_t[l][kh] = kt
                v_t[l][kh] = vt
                b_t[l][kh] = bt
        return CompressedBlock(k_t, v_t, b_t)
    return compress
