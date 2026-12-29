"""
Modular cross-field KV-cache compression workbench implementing and combining
techniques from:
  1. StatMech / Information Geometry: Empirical-Bayes lag-drift shrunk probe prior,
     Quenched Stein-Hermite log-partition bias calibration, Shoham-Gersho allocation.
  2. Randomized NLA / Coresets / DPPs: Output-weighted ridge leverage, Quality-Diversity
     Greedy MAP-DPP (FASTGREEDY), Pivoted Cholesky on output-weighted response Gram,
     Spectral-Tail Water-Filling, Ridge-Anchored Positive Kernel Quadrature / Attention Matching.
  3. Signal Processing / Array Processing: Impulse + calibrated background peeling,
     Subband Coherent/Incoherent Jacobi-Anger RoPE phasor synthesis.

All methods are strictly training-free, strictly causal (lookahead <= 64 tokens),
and satisfy the exact cross-head budget sum_r E_r <= B with E_r >= 1.
"""

import math
import heapq
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import nnls

from kv_harness import BlockContext, CompressedBlock


# ---------------------------------------------------------------------------
# 1. Causal Empirical-Bayes Probe Prior & Antithetic Probe Bank
# ---------------------------------------------------------------------------

def _fixed_standard_normals(n_half: int, d: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return rng.randn(n_half, d).astype(np.float32)


_ANTITHETIC_Z_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def get_antithetic_z(n_half: int, d: int) -> np.ndarray:
    key = (n_half, d)
    if key not in _ANTITHETIC_Z_CACHE:
        _ANTITHETIC_Z_CACHE[key] = _fixed_standard_normals(n_half, d, seed=4242)
    return _ANTITHETIC_Z_CACHE[key]


def build_head_probes_and_stats(
    ctx: BlockContext,
    l: int,
    kh: int,
    n_real: int = 36,
    n_eb_half: int = 18,
    use_eb_prior: bool = True,
    use_ema_prior: bool = True,
    lw_shrink: float = 0.25,
) -> Dict[str, np.ndarray]:
    """
    Build causal probe bank Theta_r [M, d] and shrunk Gaussian moments (mu, Sigma)
    for KV head (l, kh), using ONLY causal queries from [block b, block b+1] and
    strictly earlier blocks' EMA statistics in ctx.stream_state.
    """
    g = ctx.num_q_heads // ctx.num_kv_heads
    n = ctx.n
    d = ctx.head_dim
    tau = ctx.model_info["scaling"]

    # q_win[l]: [H_q, 2*n, d] -> group [g, 2*n, d]
    q_grp = ctx.q_win[l][kh * g : (kh + 1) * g].numpy()  # [g, 128, 64]
    q_b1 = q_grp[:, :n, :].reshape(-1, d)   # [192, 64] block b queries
    q_b2 = q_grp[:, n:, :].reshape(-1, d)   # [192, 64] lookahead chunk b+1 queries
    q_all = np.concatenate([q_b1, q_b2], axis=0)  # [384, 64]

    # Sample moments
    m1 = q_b1.mean(axis=0)
    m2 = q_b2.mean(axis=0)
    mu_cur = q_all.mean(axis=0)
    qc = q_all - mu_cur
    S_cur = (qc.T @ qc) / max(1, q_all.shape[0] - 1)

    # Optional causal streaming EMA across strictly earlier blocks (never sees future!)
    ema_key = ("q_ema", l, kh)
    if use_ema_prior and ema_key in ctx.stream_state:
        mu_prev, S_prev = ctx.stream_state[ema_key]
        beta_ema = 0.5
        mu_raw = beta_ema * mu_cur + (1.0 - beta_ema) * mu_prev
        S_raw = beta_ema * S_cur + (1.0 - beta_ema) * S_prev
    else:
        mu_raw = mu_cur
        S_raw = S_cur
    if use_ema_prior:
        ctx.stream_state[ema_key] = (mu_raw.copy(), S_raw.copy())

    # Lag-drift persistence rho_r between block b and lookahead chunk b+1
    n1 = float(np.linalg.norm(m1)) + 1e-8
    n2 = float(np.linalg.norm(m2)) + 1e-8
    rho_r = float(np.clip(np.dot(m1, m2) / (n1 * n2), 0.0, 1.0))

    # Empirical-Bayes / Ledoit-Wolf + drift-inflated prior N(mu_eb, Sigma_eb)
    mu_eb = rho_r * mu_raw
    tr_s = float(np.trace(S_raw)) / d
    dm = m2 - m1
    Sigma_eb = (
        (1.0 - lw_shrink) * S_raw
        + lw_shrink * tr_s * np.eye(d, dtype=np.float32)
        + (1.0 - rho_r ** 2) * np.outer(mu_raw, mu_raw)
        + 0.5 * np.outer(dm, dm)
    )
    Sigma_eb = 0.5 * (Sigma_eb + Sigma_eb.T)

    # Real lookahead probes: evenly strided across lookahead chunk b+1 (all 3 Q heads)
    # Using lookahead chunk b+1 is strictly causal and avoids trivial diagonal self-attention
    idx_real = np.linspace(0, q_b2.shape[0] - 1, n_real, dtype=np.int64)
    Q_real = q_b2[idx_real]  # [n_real, d]

    if use_eb_prior and n_eb_half > 0:
        # Antithetic draws from N(mu_eb, Sigma_eb) via Cholesky
        eigvals, eigvecs = np.linalg.eigh(Sigma_eb)
        eigvals = np.maximum(eigvals, 1e-7)
        L_sqrt = eigvecs * np.sqrt(eigvals)[None, :]  # [d, d]
        Z = get_antithetic_z(n_eb_half, d)  # [n_eb_half, d]
        dz = Z @ L_sqrt.T
        Q_eb = np.concatenate([mu_eb[None, :] + dz, mu_eb[None, :] - dz], axis=0)
        Theta = np.concatenate([Q_real, Q_eb], axis=0)  # [n_real + 2*n_eb_half, d]
        # Give real and EB probes balanced weights
        w_probe = np.concatenate([
            np.full(Q_real.shape[0], 0.65 / Q_real.shape[0], dtype=np.float32),
            np.full(Q_eb.shape[0], 0.35 / Q_eb.shape[0], dtype=np.float32),
        ])
    else:
        Theta = Q_real
        w_probe = np.full(Q_real.shape[0], 1.0 / Q_real.shape[0], dtype=np.float32)

    # Block global attention share (how much of total softmax mass goes to this block in lookahead!)
    # attn_block[l]: [H_q, 2*n, n] -> lookahead chunk b+1 mass on block b
    attn_la = ctx.attn_block[l][kh * g : (kh + 1) * g, n:, :].numpy()  # [g, n, n]
    block_mass_la = float(attn_la.sum(axis=-1).mean())  # scalar in [0, 1]

    # Output-weighted read score per token in lookahead (Paper Eq. 4 style)
    G_wo = ctx.model_info["wo_grams"][l][kh * g : (kh + 1) * g].numpy()  # [g, d, d]
    # Average Gram across the 3 Q heads sharing this KV head: M_O [d, d]
    M_O = G_wo.mean(axis=0)  # [d, d]
    v_blk = ctx.v[l][kh].numpy()  # [n, d]
    # ||W_O v_t|| (RMS over Q heads sharing kv_head)
    wv_sq = np.maximum(np.einsum("nd,de,ne->n", v_blk, M_O, v_blk), 1e-12)
    wv_norm = np.sqrt(wv_sq)  # [n]
    h_q_la = ctx.h_norm_win[l][n:].numpy().clip(min=1e-6)  # [n]
    # Relative output contribution s_t = max_{m, q in b+1} alpha_{m,q,t} * ||W_O^m v_t|| / ||h_q||
    wv_per_m = np.sqrt(np.maximum(np.einsum("nd,mde,ne->mn", v_blk, G_wo, v_blk), 1e-12))  # [g, n]
    s_mqt = attn_la * (wv_per_m[:, None, :] / h_q_la[None, :, None])  # [g, n, n]
    s_max = s_mqt.max(axis=(0, 1))  # [n]
    s_rms = np.sqrt(np.mean(s_mqt ** 2, axis=(0, 1)))  # [n]
    # Mean relative ||h|| scale for cross-layer normalization
    h_blk_norm = float(ctx.h_in[l].norm(dim=-1).mean().clamp_min(1e-6))

    # Closed-form Expected Attention under shrunk EB prior
    k_blk = ctx.k_post[l][kh].numpy()  # [n, d]
    log_ea = tau * (k_blk @ mu_eb) + 0.5 * (tau ** 2) * np.sum((k_blk @ Sigma_eb) * k_blk, axis=-1)
    log_ea = log_ea - np.max(log_ea)
    ea_prob = np.exp(log_ea)
    ea_prob /= (ea_prob.sum() + 1e-12)

    return {
        "Theta": Theta,               # [M, d]
        "w_probe": w_probe,           # [M]
        "mu_eb": mu_eb,               # [d]
        "Sigma_eb": Sigma_eb,         # [d, d]
        "rho_r": rho_r,
        "block_mass_la": block_mass_la,
        "M_O": M_O,                   # [d, d]
        "wv_norm": wv_norm,           # [n]
        "h_blk_norm": h_blk_norm,
        "s_max": s_max,               # [n]
        "s_rms": s_rms,               # [n]
        "ea_prob": ea_prob,           # [n]
        "k_blk": k_blk,               # [n, d]
        "k_pre": ctx.k_pre[l][kh].numpy(),
        "v_blk": v_blk,               # [n, d]
    }


# ---------------------------------------------------------------------------
# 2. Entry Synthesizers: Given selected landmark indices Y_r (size E_r)
# ---------------------------------------------------------------------------

def synthesize_ridge_quadrature(
    st: Dict[str, np.ndarray],
    Y: List[int],
    lam_w: float = 0.05,
    lam_v: float = 0.05,
    w_min: float = 0.5,
    w_max: float = 40.0,
    protect_isolated: bool = True,
    iso_thresh: float = 0.02,
    fit_values: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Needle-Safe Ridge-Anchored Attention Quadrature (upgrading Zweiger et al. /
    Positive Kernel Quadrature with Empirical-Bayes probes & needle anchoring):
      - Keeps EXACT post-RoPE keys k_tilde = k[Y] (zero RoPE cancellation!).
      - Computes row-normalized probe attention matrix A[m, t] = softmax(tau q_m^T k_t)
        over the hybrid Empirical-Bayes + causal lookahead probe bank Theta.
      - Solves ridge-anchored NNLS for positive quadrature weights w >= w_min
        anchored at w = 1 (beta = 0):
          min_{u >= 0} || A_Y (w_min + u) - 1 ||_{W_probe}^2 + lam_w || (w_min + u) - 1 ||^2
        so isolated needles (A_{:, e} ~ 0 on bulk probes) stay at w_e ~ 1 (beta_e ~ 0)!
      - Solves ridge-anchored LS for V_tilde anchored at exact V[Y]:
          min_{V~} || (A_Y diag(w)) V~ - A V ||_{W_probe}^2 + lam_v || V~ - V_Y ||_F^2
        so isolated needles stay at V~_e ~ V_e (zero needle value dilution!).
    """
    k_blk = st["k_blk"]
    v_blk = st["v_blk"]
    Theta = st["Theta"]      # [M, d]
    w_p = st["w_probe"]      # [M]
    tau = 1.0 / math.sqrt(k_blk.shape[1])
    E = len(Y)

    # Probe softmax weights over the 64-token block: A [M, 64]
    logits = (Theta @ k_blk.T) * tau  # [M, 64]
    logits -= logits.max(axis=1, keepdims=True)
    exp_l = np.exp(logits)
    A = exp_l / (exp_l.sum(axis=1, keepdims=True) + 1e-12)  # [M, 64]

    sw = np.sqrt(w_p)[:, None]  # [M, 1]
    A_Y = A[:, Y]  # [M, E]

    # Step 1: Ridge-anchored NNLS for w = w_min + u, u >= 0
    # Minimize || sqrt(w_p) * (A_Y w - 1) ||^2 + lam_w || w - 1 ||^2
    # Substitute w = w_min + u (u >= 0):
    #   A_aug u ≈ b_aug
    #   top:    (sw * A_Y) u ≈ sw[:, 0] * (1 - w_min * A_Y.sum(axis=1))
    #   bottom: sqrt(lam_w) * I u ≈ sqrt(lam_w) * (1 - w_min) * 1
    A_top = sw * A_Y  # [M, E]
    b_top = sw[:, 0] * (1.0 - w_min * A_Y.sum(axis=1))
    s_lw = math.sqrt(lam_w)
    A_aug = np.vstack([A_top, s_lw * np.eye(E, dtype=np.float32)])
    b_aug = np.concatenate([b_top, np.full(E, s_lw * (1.0 - w_min), dtype=np.float32)])
    u, _ = nnls(A_aug, b_aug)
    w = np.clip(w_min + u, w_min, w_max).astype(np.float32)

    # Optional explicit needle isolation guard: if a landmark gets tiny mass across probes,
    # snap strictly to exact (w = 1, beta = 0)
    if protect_isolated:
        col_mass = (w_p[:, None] * A_Y).sum(axis=0)  # [E]
        iso_mask = col_mass < iso_thresh / max(1, E)
        w[iso_mask] = 1.0

    beta = np.log(w).astype(np.float32)

    # Step 2: Ridge-anchored LS for values V_tilde around exact V_Y
    V_Y = v_blk[Y]  # [E, d]
    if not fit_values:
        V_tilde = V_Y.copy()
    else:
        # Weighted design matrix B = sw * (A_Y * w[None, :]) [M, E]
        # Target Y_tgt = sw * (A @ v_blk) [M, d]
        # Minimize || B V~ - Y_tgt ||_F^2 + lam_v || V~ - V_Y ||_F^2
        # Let dV = V~ - V_Y -> (B^T B + lam_v I) dV = B^T (Y_tgt - B V_Y)
        B = sw * (A_Y * w[None, :])  # [M, E]
        Y_tgt = sw * (A @ v_blk)     # [M, d]
        # Normalize B per probe? Wait: if A_Y @ w != 1 on some probe, dividing by (A_Y @ w)
        # matches the exact normalized softmax readout!
        # Let's normalize row-wise by row_sum = max(A_Y @ w, 1e-6) so V~ matches exact softmax ratio!
        row_sum = np.maximum(A_Y @ w, 1e-6)[:, None]
        B_norm = sw * ((A_Y * w[None, :]) / row_sum)  # [M, E]
        BtB = B_norm.T @ B_norm + lam_v * np.eye(E, dtype=np.float32)
        rhs = B_norm.T @ (Y_tgt - B_norm @ V_Y)
        dV = np.linalg.solve(BtB, rhs)
        V_tilde = (V_Y + dV).astype(np.float32)
        if protect_isolated:
            V_tilde[iso_mask] = V_Y[iso_mask]

    return (
        torch.from_numpy(k_blk[Y].copy()),
        torch.from_numpy(V_tilde),
        torch.from_numpy(beta),
    )


def synthesize_impulse_quenched_bg(
    st: Dict[str, np.ndarray],
    Y_imp: List[int],
    use_quenched_beta: bool = True,
    use_gibbs_weights: bool = True,
    eta_unif: float = 0.2,
    beta_cap_extra: float = 6.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Impulse + 1 Quenched-Calibrated Background Atom (StatMech T2 + Signal Processing T2/T3):
      - Keep Y_imp exact tokens untouched: (k_t, v_t, beta=0).
      - Collapse all remaining background tokens B = [0..63] \\ Y_imp into ONE atom:
        * Gibbs-tilted weights w_t from probe bank Theta (shrunk toward uniform by eta_unif).
        * k_tilde_bg = sum w_t k_t, v_tilde_bg = sum w_t v_t.
        * Quenched Stein-Hermite log-partition bias:
            beta_bg = E_{Theta}[ logsumexp(tau q^T K_B) - tau q^T k_tilde_bg ]
          (weighted by softmax Fisher info alpha*(1-alpha) or uniform probe weight!)
          If use_quenched_beta=False, falls back to ToMe beta_bg = log|B|.
    """
    k_blk = st["k_blk"]
    v_blk = st["v_blk"]
    Theta = st["Theta"]
    w_p = st["w_probe"]
    n, d = k_blk.shape
    tau = 1.0 / math.sqrt(d)

    imp_set = set(Y_imp)
    B_idx = [t for t in range(n) if t not in imp_set]

    ks = [k_blk[t] for t in Y_imp]
    vs = [v_blk[t] for t in Y_imp]
    bs = [0.0 for _ in Y_imp]

    if len(B_idx) == 1:
        ks.append(k_blk[B_idx[0]])
        vs.append(v_blk[B_idx[0]])
        bs.append(0.0)
    elif len(B_idx) > 1:
        K_B = k_blk[B_idx]  # [m, d]
        V_B = v_blk[B_idx]  # [m, d]
        m = len(B_idx)
        # Compute probe logits on full block and on B
        L_all = (Theta @ k_blk.T) * tau  # [M, 64]
        lse_all = np.log(np.exp(L_all - L_all.max(axis=1, keepdims=True)).sum(axis=1)) + L_all.max(axis=1)
        L_B = L_all[:, B_idx]  # [M, m]
        m_B = L_B.max(axis=1, keepdims=True)
        exp_B = np.exp(L_B - m_B)
        sum_B = exp_B.sum(axis=1)
        lse_B = np.log(sum_B + 1e-12) + m_B[:, 0]
        p_B = exp_B / (sum_B[:, None] + 1e-12)  # [M, m]
        # Cluster share alpha_m = Z_B / Z_all
        alpha_m = np.exp(np.clip(lse_B - lse_all, -30.0, 0.0))  # [M]

        if use_gibbs_weights:
            # Weight probes by w_p * alpha_m
            pw = w_p * (alpha_m + 1e-4)
            pw /= pw.sum()
            w_gibbs = (pw[:, None] * p_B).sum(axis=0)  # [m]
            w_t = (1.0 - eta_unif) * w_gibbs + eta_unif / m
        else:
            w_t = np.full(m, 1.0 / m, dtype=np.float32)

        k_bg = (w_t[:, None] * K_B).sum(axis=0)
        v_bg = (w_t[:, None] * V_B).sum(axis=0)

        if use_quenched_beta:
            # Exact quenched log-partition gap g(q) = lse_B(q) - tau q^T k_bg
            g_q = lse_B - (Theta @ k_bg) * tau  # [M]
            # Fisher-weighted mean: weight by w_p * (alpha*(1-alpha) + 0.05)
            nu = w_p * (alpha_m * (1.0 - alpha_m) + 0.05)
            nu /= nu.sum()
            beta_bg = float(np.sum(nu * g_q))
            # Safe clip: at least 0 (or log(1)), capped to avoid hijacking
            beta_bg = float(np.clip(beta_bg, 0.0, math.log(m) + beta_cap_extra))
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


def synthesize_simplex_nystrom(
    st: Dict[str, np.ndarray],
    Y: List[int],
    sim_thresh: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Thresholded Simplex / Soft-Kernel Nystrom Mass Transport (Coreset Scout T2):
      - Keep exact keys k[Y].
      - Each discarded token j is softly transported onto landmarks Y using RBF
        key similarity S_{j, e} = exp(-||k_j - k_e||^2 / (2 tau_k^2)), ONLY if
        max_e S_{j, e} >= sim_thresh (prevents isolated needles from absorbing
        unrelated clutter!).
    """
    k_blk = st["k_blk"]
    v_blk = st["v_blk"]
    n, d = k_blk.shape
    E = len(Y)
    K_Y = k_blk[Y]  # [E, d]
    # Median squared distance scale
    k2 = np.sum(k_blk ** 2, axis=1)
    D2 = np.maximum(k2[:, None] + k2[None, :] - 2.0 * (k_blk @ k_blk.T), 0.0)
    med_d2 = float(np.median(D2)) + 1e-6

    D2_all_Y = D2[:, Y]  # [n, E]
    S = np.exp(-D2_all_Y / (0.5 * med_d2))  # [n, E]

    Y_set = set(Y)
    W = np.zeros((E, n), dtype=np.float32)
    for idx_e, t in enumerate(Y):
        W[idx_e, t] = 1.0
    for j in range(n):
        if j in Y_set:
            continue
        row = S[j]
        if row.max() >= sim_thresh:
            # Sparse softmax over landmarks above half the max similarity
            mask = row >= 0.5 * row.max()
            r_sub = row * mask
            W[:, j] = r_sub / (r_sub.sum() + 1e-12)
    w_e = W.sum(axis=1)  # >= 1.0
    beta = np.log(w_e).astype(np.float32)
    V_tilde = ((W @ v_blk) / w_e[:, None]).astype(np.float32)
    return (
        torch.from_numpy(K_Y.copy()),
        torch.from_numpy(V_tilde),
        torch.from_numpy(beta),
    )


# ---------------------------------------------------------------------------
# 3. Landmark Selection & Cross-Head Budget Allocation
# ---------------------------------------------------------------------------

def compute_token_quality_and_kernel(
    st: Dict[str, np.ndarray],
    surprisal: Optional[np.ndarray],
    alpha_cov: float = 0.5,
    c_surp: float = 0.0,
    use_ea_obs: bool = True,
    kernel_type: str = "rbf",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-token quality vector q_t [n] and unit-diagonal PSD similarity kernel S [n, n]
    for a single KV head.
    Components (all explicitly ablatable!):
      - Observed component: Expected Attention (or lookahead s_max) * ||W_O v_t|| / ||h||
      - Query-agnostic coverage component: sqrt(ridge_leverage(k_t)) * ||W_O v_t|| / ||h||
      - Causal surprisal tilt: psi(I_t) = 1 + c_surp * max(0, (I_t - med(I)) / (MAD(I) + 1e-4))
    """
    k_blk = st["k_blk"]
    n, d = k_blk.shape
    wv_rel = st["wv_norm"] / st["h_blk_norm"]  # [n], common residual-stream units!

    # 1. Observed importance
    if use_ea_obs:
        # Combine lookahead s_max and closed-form Expected Attention * wv_rel
        p_obs_raw = 0.5 * (st["s_max"] / (st["s_max"].mean() + 1e-8)) + 0.5 * (
            (st["ea_prob"] * wv_rel) / ((st["ea_prob"] * wv_rel).mean() + 1e-8)
        )
    else:
        p_obs_raw = st["s_max"] / (st["s_max"].mean() + 1e-8)

    # 2. Query-agnostic ridge leverage * ||W_O v_t||
    kc = k_blk - k_blk.mean(axis=0, keepdims=True)
    lam = 0.05 * (float(np.sum(kc ** 2)) / n + 1e-6)
    G_k = kc @ kc.T  # [n, n]
    lev = np.diag(np.linalg.solve(G_k + lam * np.eye(n, dtype=np.float32), G_k))
    lev = np.clip(lev, 1e-6, 1.0)
    cov_raw = np.sqrt(lev) * (wv_rel / (wv_rel.mean() + 1e-8))
    p_cov_raw = cov_raw / (cov_raw.mean() + 1e-8)

    # 3. Optional causal surprisal tilt
    if c_surp > 0.0 and surprisal is not None:
        med_i = float(np.median(surprisal))
        mad_i = float(np.median(np.abs(surprisal - med_i))) + 0.5
        z_i = np.maximum(0.0, (surprisal - med_i) / mad_i)
        psi_i = 1.0 + c_surp * np.minimum(z_i, 6.0)
    else:
        psi_i = np.ones(n, dtype=np.float32)

    # Defensive mixture quality (channel-normalized shape * channel residual-stream scale)
    # Scale by channel output-weighted energy so global DPP knows which heads carry real residual impact!
    q_shape = ((1.0 - alpha_cov) * p_obs_raw + alpha_cov * p_cov_raw) * psi_i
    # Head importance scale: combines block attention mass (with floor for unqueried retrieval heads!)
    # and effective value residual norm
    head_scale = float(np.sqrt(max(st["block_mass_la"], 0.03))) * float(wv_rel.mean())
    q_vec = (q_shape * head_scale).astype(np.float32)

    # Unit-diagonal similarity kernel S [n, n]
    k2 = np.sum(k_blk ** 2, axis=1)
    D2 = np.maximum(k2[:, None] + k2[None, :] - 2.0 * (k_blk @ k_blk.T), 0.0)
    if kernel_type == "rbf":
        med_d2 = float(np.median(D2)) + 1e-6
        S = np.exp(-D2 / (0.75 * med_d2)).astype(np.float32)
    elif kernel_type == "cos":
        kn = k_blk / (np.linalg.norm(k_blk, axis=1, keepdims=True) + 1e-8)
        S = np.clip(kn @ kn.T, 0.0, 1.0).astype(np.float32)
    else:
        raise ValueError(kernel_type)
    np.fill_diagonal(S, 1.0)
    return q_vec, S


def greedy_dpp_sequence(q_vec: np.ndarray, S: np.ndarray, max_k: int, lam: float = 0.05) -> Tuple[List[int], List[float]]:
    """
    FASTGREEDY incremental Cholesky MAP-DPP (Chen, Zhang, Zhou 2018) on
      L = Diag(q) S Diag(q) + lam * I
    Returns (ordered_indices, marginal_logdet_gains) of length max_k.
    """
    n = len(q_vec)
    # Rescale L so logdet(I + L/lam) is always monotone submodular with gain = log(1 + d_i^2 / lam)
    L = (q_vec[:, None] * S) * q_vec[None, :]
    d2 = np.diag(L).copy().astype(np.float64)
    c_mat = np.zeros((max_k, n), dtype=np.float64)
    selected = []
    gains = []
    used = np.zeros(n, dtype=bool)

    for step in range(max_k):
        d2_masked = np.where(used, -1.0, d2)
        j = int(np.argmax(d2_masked))
        val = max(float(d2[j]), 0.0)
        gain = math.log(1.0 + val / lam)
        selected.append(j)
        gains.append(gain)
        used[j] = True
        if val <= 1e-12:
            continue
        # Incremental Cholesky row update
        e_vec = (L[j, :] - c_mat[:step, j] @ c_mat[:step, :]) / math.sqrt(val + lam)
        c_mat[step, :] = e_vec
        d2 = np.maximum(d2 - e_vec ** 2, 0.0)
    return selected, gains


def compute_response_gram_eigenvalues(st: Dict[str, np.ndarray], surprisal: Optional[np.ndarray],
                                      c_surp: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Output-weighted attention-response Gram matrix (Independent Scout M4 / Coreset Scout T3):
      C_r = (A_w^T A_w) * (V^T M_O V / h^2 + gamma^2 1 1^T)
    where A_w = sqrt(w_p) * softmax(tau Theta K^T) * sqrt(max(block_mass_la, 0.03)).
    Returns (C_r, descending eigenvalues).
    """
    k_blk = st["k_blk"]
    v_blk = st["v_blk"]
    Theta = st["Theta"]
    w_p = st["w_probe"]
    n, d = k_blk.shape
    tau = 1.0 / math.sqrt(d)

    logits = (Theta @ k_blk.T) * tau
    logits -= logits.max(axis=1, keepdims=True)
    exp_l = np.exp(logits)
    A = exp_l / (exp_l.sum(axis=1, keepdims=True) + 1e-12)  # [M, 64]

    # Calibrated residual-stream denominator weight gamma_r = RMS(||W_O y(q)|| / ||h||)
    Y_out = A @ v_blk  # [M, d]
    h2 = st["h_blk_norm"] ** 2
    M_O = st["M_O"] / h2
    gamma2 = float(np.sum(w_p * np.einsum("md,de,me->m", Y_out, M_O, Y_out)))

    # Add a small isotropic ridge-kernel component so unqueried tokens also appear in C_r!
    head_w = max(st["block_mass_la"], 0.03)
    Aw = (np.sqrt(w_p * head_w)[:, None]) * A
    K_resp = Aw.T @ Aw  # [64, 64]
    # Value + denominator Gram
    V_gram = (v_blk @ M_O @ v_blk.T) + gamma2
    C_r = K_resp * V_gram
    if c_surp > 0.0 and surprisal is not None:
        med_i = float(np.median(surprisal))
        mad_i = float(np.median(np.abs(surprisal - med_i))) + 0.5
        psi = 1.0 + c_surp * np.minimum(np.maximum(0.0, (surprisal - med_i) / mad_i), 6.0)
        C_r = (psi[:, None] * C_r) * psi[None, :]
    C_r = 0.5 * (C_r + C_r.T)
    eigs = np.linalg.eigvalsh(C_r)[::-1]
    eigs = np.maximum(eigs, 0.0)
    return C_r, eigs


def pivoted_cholesky_order(G: np.ndarray, max_k: int) -> Tuple[List[int], List[float]]:
    """Deterministic Pivoted Cholesky on PSD matrix G [n, n] returning (pivots, trace_reductions)."""
    n = G.shape[0]
    R = G.copy().astype(np.float64)
    pivots = []
    gains = []
    used = np.zeros(n, dtype=bool)
    for _ in range(max_k):
        diag = np.where(used, -1.0, np.diag(R))
        # Exact trace reduction of picking pivot i is ||R[:, i]||^2 / R[i, i]
        # (or fast diagonal proxy diag[i]; for n=64 exact ||R[:,i]||^2/R[i,i] is instant!)
        valid = (~used) & (diag > 1e-12)
        if not np.any(valid):
            # Fallback to unused index
            rem = np.where(~used)[0]
            j = int(rem[0])
            pivots.append(j)
            gains.append(0.0)
            used[j] = True
            continue
        col_sq = np.sum(R ** 2, axis=0)
        tr_red = np.where(valid, col_sq / np.maximum(diag, 1e-12), -1.0)
        j = int(np.argmax(tr_red))
        pivots.append(j)
        gains.append(float(tr_red[j]))
        used[j] = True
        col = R[:, j]
        R -= np.outer(col, col) / R[j, j]
    return pivots, gains


# ---------------------------------------------------------------------------
# 4. Unified Configurable Cross-Field Compressor Factory
# ---------------------------------------------------------------------------

def make_combine_compressor(
    selector: str = "dpp",           # 'dpp', 'pivoted_chol', 'hybrid_topk'
    alloc: str = "dpp_global",       # 'uniform', 'dpp_global', 'spectral_tail', 'chol_global'
    synthesizer: str = "ridge_quad", # 'evict', 'ridge_quad', 'simplex_nystrom', 'impulse_quenched_bg', 'impulse_tome_bg'
    alpha_cov: float = 0.5,
    c_surp: float = 0.0,
    use_eb_prior: bool = True,
    use_ema_prior: bool = True,
    use_ea_obs: bool = True,
    lam_w: float = 0.05,
    lam_v: float = 0.05,
    w_min: float = 0.5,
    protect_isolated: bool = True,
    fit_values: bool = True,
    dpp_lam: float = 0.02,
    max_per_head: int = 24,
) -> Callable[[BlockContext], CompressedBlock]:
    """
    Factory for clean, modular cross-field compression configurations and ablations.
    """
    def compress(ctx: BlockContext) -> CompressedBlock:
        L, H_kv, n = ctx.num_layers, ctx.num_kv_heads, ctx.n
        H = L * H_kv
        B = ctx.budget
        surp = ctx.surprisal.numpy() if ctx.surprisal is not None else None

        # Precompute per-head causal probe banks & statistics
        stats = []
        for l in range(L):
            for kh in range(H_kv):
                st = build_head_probes_and_stats(
                    ctx, l, kh,
                    use_eb_prior=use_eb_prior,
                    use_ema_prior=use_ema_prior,
                )
                stats.append(st)

        # Determine per-head budget E_r and ordered candidate indices
        cap = min(max_per_head, n)
        head_orders: List[List[int]] = []
        head_gains: List[List[float]] = []

        if selector == "dpp" or alloc == "dpp_global":
            for r in range(H):
                q_vec, S = compute_token_quality_and_kernel(
                    stats[r], surp, alpha_cov=alpha_cov, c_surp=c_surp, use_ea_obs=use_ea_obs
                )
                order, gains = greedy_dpp_sequence(q_vec, S, max_k=cap, lam=dpp_lam)
                head_orders.append(order)
                head_gains.append(gains)
        elif selector == "hybrid_topk":
            for r in range(H):
                q_vec, _ = compute_token_quality_and_kernel(
                    stats[r], surp, alpha_cov=alpha_cov, c_surp=c_surp, use_ea_obs=use_ea_obs
                )
                order = np.argsort(-q_vec)[:cap].tolist()
                gains = q_vec[order].tolist()
                head_orders.append(order)
                head_gains.append(gains)
        elif selector == "pivoted_chol":
            for r in range(H):
                C_r, _ = compute_response_gram_eigenvalues(stats[r], surp, c_surp=c_surp)
                order, gains = pivoted_cholesky_order(C_r, max_k=cap)
                head_orders.append(order)
                head_gains.append(gains)
        else:
            raise ValueError(selector)

        # Cross-head budget allocation E_r (sum E_r == B, E_r >= 1)
        E_alloc = [1] * H
        rem_B = B - H
        if alloc == "uniform":
            base = B // H
            extra = B - base * H
            E_alloc = [base + (1 if r < extra else 0) for r in range(H)]
        elif alloc in ("dpp_global", "chol_global"):
            # Global max-heap over marginal gains starting from slot index 1 (slot 0 reserved)
            heap = []
            for r in range(H):
                if len(head_gains[r]) > 1:
                    heapq.heappush(heap, (-head_gains[r][1], r, 1))
            for _ in range(rem_B):
                if not heap:
                    break
                neg_g, r, slot = heapq.heappop(heap)
                E_alloc[r] += 1
                if slot + 1 < len(head_gains[r]):
                    heapq.heappush(heap, (-head_gains[r][slot + 1], r, slot + 1))
        elif alloc == "spectral_tail":
            # Global top-(B-H) eigenvalues of output-weighted response Gram matrix C_r
            pool = []
            for r in range(H):
                _, eigs = compute_response_gram_eigenvalues(stats[r], surp, c_surp=c_surp)
                for j in range(1, min(cap, len(eigs))):
                    pool.append((float(eigs[j]), r))
            pool.sort(key=lambda x: -x[0])
            for _, r in pool[:rem_B]:
                E_alloc[r] += 1
        else:
            raise ValueError(alloc)

        # Synthesize compressed entries per head
        k_t = [[None] * H_kv for _ in range(L)]
        v_t = [[None] * H_kv for _ in range(L)]
        b_t = [[None] * H_kv for _ in range(L)]

        for l in range(L):
            for kh in range(H_kv):
                r = l * H_kv + kh
                E_r = E_alloc[r]
                st = stats[r]
                if synthesizer == "evict":
                    Y = sorted(head_orders[r][:E_r])
                    kt = torch.from_numpy(st["k_blk"][Y].copy())
                    vt = torch.from_numpy(st["v_blk"][Y].copy())
                    bt = torch.zeros((E_r,), dtype=torch.float32)
                elif synthesizer == "ridge_quad":
                    Y = sorted(head_orders[r][:E_r])
                    kt, vt, bt = synthesize_ridge_quadrature(
                        st, Y, lam_w=lam_w, lam_v=lam_v, w_min=w_min,
                        protect_isolated=protect_isolated, fit_values=fit_values,
                    )
                elif synthesizer == "simplex_nystrom":
                    Y = sorted(head_orders[r][:E_r])
                    kt, vt, bt = synthesize_simplex_nystrom(st, Y)
                elif synthesizer == "impulse_quenched_bg":
                    # Reserve 1 slot for calibrated background (so E_r - 1 exact impulses!)
                    Y_imp = sorted(head_orders[r][: max(0, E_r - 1)])
                    kt, vt, bt = synthesize_impulse_quenched_bg(
                        st, Y_imp, use_quenched_beta=True, use_gibbs_weights=True
                    )
                elif synthesizer == "impulse_tome_bg":
                    Y_imp = sorted(head_orders[r][: max(0, E_r - 1)])
                    kt, vt, bt = synthesize_impulse_quenched_bg(
                        st, Y_imp, use_quenched_beta=False, use_gibbs_weights=False
                    )
                else:
                    raise ValueError(synthesizer)
                k_t[l][kh] = kt
                v_t[l][kh] = vt
                b_t[l][kh] = bt
        return CompressedBlock(k_t, v_t, b_t)
    return compress
