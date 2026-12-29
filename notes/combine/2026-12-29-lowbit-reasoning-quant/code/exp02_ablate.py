"""
exp02_ablate.py
Systematic testing and ablation of cross-field combinations against established baselines
under strict INT3 affine (g=128) and MXFP4 (E2M1, b=32, E8M0) budgets:
  1. Ridge-damped GPTQ & Ledoit-Wolf Nonlinear Shrinkage (RIE) GPTQ
  2. Input-only Morozov Spectral-Sylvester ADMM (admm_H)
  3. Diagonal-G vs Full Bi-Weighted (G, H) Spectral-Sylvester ADMM (admm_Gdiag_H, admm_GH)
  4. Fork-Weighted Bi-Curvature Spectral-Sylvester ADMM (admm_GH_fork)
  5. SQUID Per-Block l_inf^2 Peak-Shaving (pure squid_proj + hybrid squid_admm_GH)
  6. Ledoit-Wolf RIE + Bi-Weighted SQUID-ADMM
"""
import argparse
import gc
import json
import math
import os
import time

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from exp01_baselines import (
    E2M1_VALS,
    compute_ref_logits_and_metrics,
    eval_gsm8k_generation,
    extract_gold,
    format_prompt,
    get_quantizable_linears,
    gptq_quantize_matrix,
    h_key_for_layer,
    load_H,
    pick_dtype,
    quantize_e2m1_given_exp,
    safe_fname,
)


# ============================================================================
# 1. Exact Per-Block Discrete Projectors Pi_Q(V) & SQUID Water-Filling Prox
# ============================================================================

@torch.no_grad()
def proj_int3_affine_g128(V, group_size=128):
    """
    Fast, accurate vectorized Euclidean projection onto 3-bit affine grid (g=128):
    min_{lo, scale, q in {0..7}^128} ||q * scale + lo - v||_2^2.
    Uses 7-point clip search + 1 step of closed-form 2x2 LS refit of (lo, scale).
    """
    out_f, in_f = V.shape
    v = V.reshape(-1, group_size)
    v_min = v.amin(dim=-1, keepdim=True)
    v_max = v.amax(dim=-1, keepdim=True)
    mid = 0.5 * (v_max + v_min)
    half = 0.5 * (v_max - v_min).clamp_min(1e-8)

    best_err = torch.full((v.shape[0],), float("inf"), device=v.device, dtype=torch.float32)
    best_q = torch.empty_like(v)
    best_code = torch.empty_like(v)

    for alpha in (0.76, 0.84, 0.90, 0.94, 0.97, 1.00):
        lo = mid - alpha * half
        sc = (2.0 * alpha * half).clamp_min(1e-8) / 7.0
        code = torch.round((v - lo) / sc).clamp(0.0, 7.0)
        dq = code * sc + lo
        err = (v - dq).pow(2).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better.unsqueeze(-1), dq, best_q)
        best_code = torch.where(better.unsqueeze(-1), code, best_code)

    # Exact closed-form LS refit of (scale, lo) for the chosen integer codes:
    # min_{a, b} sum (a * c_j + b - v_j)^2
    c_mean = best_code.mean(dim=-1, keepdim=True)
    v_mean = v.mean(dim=-1, keepdim=True)
    dc = best_code - c_mean
    dv = v - v_mean
    denom = dc.pow(2).sum(dim=-1, keepdim=True)
    a = torch.where(denom > 1e-8, (dc * dv).sum(dim=-1, keepdim=True) / denom.clamp_min(1e-8), torch.zeros_like(denom))
    a = a.clamp_min(1e-8)
    b = v_mean - a * c_mean
    # One more re-round + refit check
    code2 = torch.round((v - b) / a).clamp(0.0, 7.0)
    dq2 = code2 * a + b
    err2 = (v - dq2).pow(2).sum(dim=-1)
    better2 = err2 < best_err
    best_q = torch.where(better2.unsqueeze(-1), dq2, best_q)
    return best_q.reshape(out_f, in_f)


@torch.no_grad()
def proj_mxfp4_b32(V, group_size=32):
    """Exact global Euclidean projection onto OCP MXFP4 (E2M1, b=32, E8M0 power-of-2 scale)."""
    out_f, in_f = V.shape
    v = V.reshape(-1, group_size)
    device = v.device
    codebook = E2M1_VALS.to(device)
    amax = v.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    e_max = torch.ceil(torch.log2(amax / 6.0))

    best_err = torch.full((v.shape[0],), float("inf"), device=device, dtype=torch.float32)
    best_q = torch.empty_like(v)
    for delta in (-2.0, -1.0, 0.0, 1.0):
        exp = e_max + delta
        dq = quantize_e2m1_given_exp(v, exp, codebook)
        err = (v - dq).pow(2).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better.unsqueeze(-1), dq, best_q)
    return best_q.reshape(out_f, in_f)


@torch.no_grad()
def prox_block_linf2(V, tau, group_size):
    """
    Exact closed-form per-block SQUID water-filling proximal operator (Jacobsson et al. 2017):
    argmin_x 0.5 ||x - v||_2^2 + 0.5 * tau * ||x||_inf^2
    for every block of length group_size.
    """
    if tau <= 0.0:
        return V
    out_f, in_f = V.shape
    v = V.reshape(-1, group_size)
    abs_v = v.abs()
    s_abs, _ = torch.sort(abs_v, dim=-1, descending=True)  # [N, B]
    cs = torch.cumsum(s_abs, dim=-1)
    k = torch.arange(1, group_size + 1, device=v.device, dtype=torch.float32).unsqueeze(0)
    cand_t = cs / (tau + k)  # [N, B]
    # Next element (0 after last)
    next_s = torch.cat([s_abs[:, 1:], torch.zeros((v.shape[0], 1), device=v.device, dtype=torch.float32)], dim=-1)
    # Valid k satisfies s_abs[:, k-1] > cand_t[:, k-1] >= next_s[:, k-1]
    valid = (s_abs > cand_t) & (cand_t >= next_s - 1e-12)
    # Find matching index (guaranteed unique when any entry > 0)
    has_valid = valid.any(dim=-1)
    idx = valid.float().argmax(dim=-1, keepdim=True)
    t_star = cand_t.gather(-1, idx)
    # Fallback for zero blocks
    t_star = torch.where(has_valid.unsqueeze(-1), t_star, torch.zeros_like(t_star))
    x = torch.sign(v) * torch.minimum(abs_v, t_star)
    return x.reshape(out_f, in_f)


# ============================================================================
# 2. Analytical Ledoit-Wolf Nonlinear Shrinkage (RIE, Ledoit & Wolf 2020)
# ============================================================================

@torch.no_grad()
def ledoit_wolf_nonlinear_shrinkage(evals, T_eff=12039.0):
    """
    Analytical nonlinear shrinkage of sample eigenvalues (Ledoit & Wolf 2020, Annals of Stat.)
    for minimum-variance / precision-weighted quadratic risk.
    """
    device = evals.device
    n = evals.numel()
    c = float(n) / float(T_eff)
    lam = evals.double().clamp_min(1e-12)
    # Variable bandwidth h_j = lam_j * T^{-0.35}
    h = lam * (T_eff ** (-0.35))
    h = h.clamp_min(1e-9)

    # Compute in chunks if n is large (e.g. 8960) to keep memory small
    a = math.sqrt(5.0)
    f_hat = torch.zeros(n, dtype=torch.float64, device=device)
    H_hat = torch.zeros(n, dtype=torch.float64, device=device)

    chunk = 1024
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        # x_ij = (lam_i - lam_j) / h_j : shape [chunk, n]
        x = (lam[i0:i1].unsqueeze(1) - lam.unsqueeze(0)) / h.unsqueeze(0)
        inv_h = (1.0 / h).unsqueeze(0)

        # Epanechnikov kernel density: K(x) = 3/(4*sqrt(5)) * max(0, 1 - x^2/5)
        k_val = (0.75 / a) * (1.0 - (x * x) / 5.0).clamp_min(0.0)
        f_hat[i0:i1] = (k_val * inv_h).mean(dim=1)

        # Exact Hilbert transform of Epanechnikov kernel:
        # H_K(x) = 3/(4*sqrt(5)*pi) * [ (1 - x^2/5)*log(|(a - x)/(a + x)|) - 2*x/a ]
        # Guard singularity at |x| == a
        ax = x.abs()
        near_edge = (ax - a).abs() < 1e-6
        safe_x = torch.where(near_edge, x + 1e-5, x)
        log_term = torch.log(((a - safe_x) / (a + safe_x)).abs().clamp_min(1e-12))
        hk_val = (0.75 / (a * math.pi)) * ((1.0 - (safe_x * safe_x) / 5.0) * log_term - (2.0 * safe_x) / a)
        # Asymptotic expansion for large |x| > 50 to avoid catastrophic cancellation: H_K(x) ~ -1/(pi*x)
        far = ax > 50.0
        hk_val = torch.where(far, -1.0 / (math.pi * safe_x), hk_val)
        H_hat[i0:i1] = (hk_val * inv_h).mean(dim=1)

    denom = (math.pi * c * lam * f_hat).pow(2) + (1.0 - c - math.pi * c * lam * H_hat).pow(2)
    d = lam / denom.clamp_min(1e-12)
    # Safety bounds: prevent negative or extreme spikes; preserve mean scale
    floor_val = 0.02 * float(lam.mean())
    d = d.clamp(min=floor_val, max=float(lam.max()) * 1.05)
    # Enforce monotonicity via cumulative max (light isotonic safeguard)
    d, _ = torch.cummax(d, dim=0)
    return d.float()


# ============================================================================
# 3. Spectral-Sylvester Prox & ADMM / SQUID Solvers
# ============================================================================

@torch.no_grad()
def spectral_sylvester_solve(R, rho, lam, eig_H, eig_G=None):
    """
    Exact closed-form solver for the Generalized Stein / Sylvester equation:
      G * E * H + (lam + rho) * E = rho * R
    where:
      eig_H: {"evals": [in_f], "U": [in_f, in_f]} (normalized so mean(evals)=1)
      eig_G:
        - None -> G = I_m
        - {"mode": "diag", "g": [out_f]} -> diagonal G (mean(g)=1)
        - {"mode": "full", "evals": [out_f], "U": [out_f, out_f]} -> full exact eigendecomposition
        - {"mode": "spiked", "U": [out_f, r], "sigma": [r], "alpha": float} -> G = U diag(sigma) U^T + alpha I
    """
    U_H = eig_H["U"]
    lam_H = eig_H["evals"]  # [in_f]

    # Transform columns into H eigenbasis: Rt = R @ U_H
    Rt = R @ U_H  # [out_f, in_f]

    if eig_G is None:
        # G = I: E_ij = rho / (lam_H[j] + lam + rho) * Rt_ij
        filt = rho / (lam_H.unsqueeze(0) + (lam + rho))
        Et = Rt * filt
        return Et @ U_H.T

    mode = eig_G["mode"]
    if mode == "diag":
        # G = diag(g): E_ij = rho / (g_i * lam_H[j] + lam + rho) * Rt_ij
        g = eig_G["g"].unsqueeze(1)  # [out_f, 1]
        filt = rho / (g * lam_H.unsqueeze(0) + (lam + rho))
        Et = Rt * filt
        return Et @ U_H.T

    if mode == "full":
        U_G = eig_G["U"]
        lam_G = eig_G["evals"]  # [out_f]
        R_hat = U_G.T @ Rt  # [out_f, in_f]
        filt = rho / (lam_G.unsqueeze(1) * lam_H.unsqueeze(0) + (lam + rho))
        E_hat = R_hat * filt
        return (U_G @ E_hat) @ U_H.T

    if mode == "spiked":
        # G = U_r diag(sigma) U_r^T + alpha * I
        U_r = eig_G["U"]       # [out_f, r]
        sigma = eig_G["sigma"] # [r]
        alpha = eig_G["alpha"] # float
        gamma = alpha * lam_H + (lam + rho)  # [in_f]
        # Base bulk component
        base_filt = rho / gamma.unsqueeze(0)  # [1, in_f]
        Et = Rt * base_filt
        # Low-rank correction on U_r
        proj = U_r.T @ Rt  # [r, in_f]
        spike_filt = rho / (gamma.unsqueeze(0) + sigma.unsqueeze(1) * lam_H.unsqueeze(0))
        corr = (spike_filt - base_filt) * proj
        Et = Et + U_r @ corr
        return Et @ U_H.T

    raise ValueError(f"Unknown eig_G mode: {mode}")


@torch.no_grad()
def eval_biweighted_obj(E, lam, eig_H, eig_G=None):
    """Evaluate exact 0.5 * tr(G E H E^T) + 0.5 * lam * ||E||_F^2 in spectral coords."""
    U_H = eig_H["U"]
    lam_H = eig_H["evals"]
    Et = E @ U_H  # [out_f, in_f]
    frob = float(E.pow(2).sum())

    if eig_G is None:
        quad = float((Et.pow(2) * lam_H.unsqueeze(0)).sum())
    elif eig_G["mode"] == "diag":
        quad = float((Et.pow(2) * (eig_G["g"].unsqueeze(1) * lam_H.unsqueeze(0))).sum())
    elif eig_G["mode"] == "full":
        E_hat = eig_G["U"].T @ Et
        quad = float((E_hat.pow(2) * (eig_G["evals"].unsqueeze(1) * lam_H.unsqueeze(0))).sum())
    elif eig_G["mode"] == "spiked":
        quad_bulk = eig_G["alpha"] * float((Et.pow(2) * lam_H.unsqueeze(0)).sum())
        proj = eig_G["U"].T @ Et
        quad_spike = float((proj.pow(2) * (eig_G["sigma"].unsqueeze(1) * lam_H.unsqueeze(0))).sum())
        quad = quad_bulk + quad_spike
    else:
        raise ValueError(eig_G["mode"])
    return 0.5 * quad + 0.5 * lam * frob


@torch.no_grad()
def squid_stage1_peak_shave(W, eig_H, eig_G, fmt, lam=0.25, alpha_sq=0.05, n_iters=15, gamma=1.0):
    """
    Convex SQUID (Douglas-Rachford splitting, Jacobsson et al. 2017):
    min_X 0.5*tr(G(X-W)H(X-W)^T) + 0.5*lam*||X-W||_F^2 + sum_{i,b} 0.5*alpha_sq*||X_{i,b}||_inf^2
    Returns peak-shaved continuous pre-image X* aligned with (G, H).
    """
    group_size = 128 if fmt == "int3" else 32
    rho = 1.0 / gamma  # prox_{gamma g}(Z) solves G(X-W)H + (lam + 1/gamma)(X-W) = (1/gamma)(Z - W)
    Z = W.clone()
    X = W.clone()
    for _ in range(n_iters):
        # X = prox_{gamma g}(Z)
        E = spectral_sylvester_solve(Z - W, rho=rho, lam=lam, eig_H=eig_H, eig_G=eig_G)
        X = W + E
        # Y = prox_{gamma f}(2X - Z)
        Y = prox_block_linf2(2.0 * X - Z, tau=gamma * alpha_sq, group_size=group_size)
        Z = Z + Y - X
    return X


@torch.no_grad()
def spectral_sylvester_admm(
    W,
    eig_H,
    eig_G,
    fmt,
    lam=0.25,
    rho=1.0,
    alpha_rel=1.6,
    n_iters=25,
    init_X=None,
    track_every=5,
):
    """
    Nonconvex Spectral-Sylvester ADMM (Takapoui-Boyd 2020 + Wei-Dobigeon-Tourneret 2015)
    for strict per-block discrete quantization:
      min_{Z in Q} 0.5*tr(G(Z-W)H(Z-W)^T) + 0.5*lam*||Z-W||_F^2
    """
    proj_fn = proj_int3_affine_g128 if fmt == "int3" else proj_mxfp4_b32

    if init_X is not None:
        Z = proj_fn(init_X)
        U = (init_X - Z).clone()
    else:
        Z = proj_fn(W)
        U = torch.zeros_like(W)

    best_Z = Z.clone()
    best_obj = eval_biweighted_obj(Z - W, lam, eig_H, eig_G)

    for it in range(1, n_iters + 1):
        # Ramp rho slightly in the final third to encourage discrete consensus
        cur_rho = rho * (1.0 + 0.5 * max(0.0, (it - 0.6 * n_iters) / max(1.0, 0.4 * n_iters)))
        # Exact Spectral-Sylvester X-step
        E = spectral_sylvester_solve(Z - W - U, rho=cur_rho, lam=lam, eig_H=eig_H, eig_G=eig_G)
        X = W + E
        # Over-relaxation
        X_hat = alpha_rel * X + (1.0 - alpha_rel) * Z
        # Exact per-block discrete Euclidean projection
        Z = proj_fn(X_hat + U)
        # Dual update
        U = U + (X_hat - Z)

        if (it % track_every == 0) or (it == n_iters):
            obj = eval_biweighted_obj(Z - W, lam, eig_H, eig_G)
            if obj < best_obj:
                best_obj = obj
                best_Z = Z.clone()

    return best_Z


# ============================================================================
# 4. Helper: Load & Normalize Cached Spectral Factors
# ============================================================================

def load_eig_H(eig_dir, name, use_fork=False, use_lw=False, device="cuda"):
    prefix = "Hfork" if use_fork else "H"
    hk = h_key_for_layer(name)
    obj = torch.load(os.path.join(eig_dir, f"eig_{prefix}_{safe_fname(hk)}.pt"), map_location=device, weights_only=True)
    evals = obj["evals"].float().clamp_min(0.0)
    if use_lw:
        evals = ledoit_wolf_nonlinear_shrinkage(evals, T_eff=12039.0)
    # Normalize so mean(evals) == 1.0
    mean_ev = float(evals.mean().clamp_min(1e-12))
    evals = evals / mean_ev
    U = obj["U"].float()
    return {"evals": evals, "U": U, "scale": mean_ev}


def load_eig_G(eig_dir, name, g_mode="full", use_fork=False, device="cuda"):
    """
    g_mode: 'none' | 'diag' | 'full'
    For out_f <= 2048: loads exact eigendecomposition (or extracts diagonal for 'diag').
    For out_f == 8960 (gate/up): uses spiked rank-64 + bulk (for 'full') or exact diag (for 'diag').
    """
    if g_mode == "none":
        return None
    prefix = "Gfork" if (use_fork and not (name.endswith("gate_proj") or name.endswith("up_proj"))) else "G"
    p = os.path.join(eig_dir, f"eig_{prefix}_{safe_fname(name)}.pt")
    obj = torch.load(p, map_location=device, weights_only=True)

    if "diag" in obj:
        # Large gate/up layer (8960)
        g_diag = obj["diag"].float().clamp_min(0.0)
        mean_g = float(g_diag.mean().clamp_min(1e-12))
        if g_mode == "diag":
            g_norm = (g_diag / mean_g).clamp(min=0.05, max=20.0)
            g_norm = g_norm / g_norm.mean()
            return {"mode": "diag", "g": g_norm}
        # Spiked mode: G_norm = U_64 diag(sigma) U_64^T + alpha * I
        U = obj["U"].float()  # [8960, 64]
        ev = obj["evals"].float().clamp_min(0.0)
        total_tr = float(g_diag.sum().clamp_min(1e-12))
        # Ensure spike trace <= 0.7 * total_tr so bulk floor stays well-behaved
        spike_tr = float(ev.sum())
        if spike_tr > 0.7 * total_tr:
            ev = ev * (0.7 * total_tr / spike_tr)
        rem_tr = max(0.3 * total_tr, total_tr - float(ev.sum()))
        m = g_diag.numel()
        alpha = rem_tr / float(m)
        # Normalize so mean eigenvalue = 1.0: (sum(sigma) + m*alpha) / m = 1
        norm_c = (float(ev.sum()) + m * alpha) / float(m)
        return {"mode": "spiked", "U": U, "sigma": ev / norm_c, "alpha": alpha / norm_c}
    else:
        evals = obj["evals"].float().clamp_min(0.0)
        U = obj["U"].float()
        mean_g = float(evals.mean().clamp_min(1e-12))
        evals_norm = evals / mean_g
        if g_mode == "diag":
            # Reconstruct exact diagonal of G_norm: diag(U diag(evals_norm) U^T)
            g_diag = (U.pow(2) * evals_norm.unsqueeze(0)).sum(dim=1)
            return {"mode": "diag", "g": g_diag}
        return {"mode": "full", "evals": evals_norm, "U": U}


# ============================================================================
# 5. Experiment Runner
# ============================================================================

@torch.no_grad()
def run_one_method(model, orig_weights, fmt, spec, stats_dir, eig_dir):
    linears = get_quantizable_linears(model)
    total_err2, total_norm2 = 0.0, 0.0
    total_act_err2, total_act_norm2 = 0.0, 0.0
    group_size = 128 if fmt == "int3" else 32
    kind = spec["kind"]

    for name, mod in linears:
        W_orig = orig_weights[name].to(model.device).float()
        H_raw = load_H(stats_dir, name).to(model.device).float()

        if kind == "gptq_damp":
            Q = gptq_quantize_matrix(W_orig, H_raw, fmt=fmt, group_size=group_size, block_size=128, damp=spec["damp"])
        elif kind == "gptq_lw":
            eig_H = load_eig_H(eig_dir, name, use_fork=spec.get("fork", False), use_lw=True, device=model.device)
            H_lw = (eig_H["U"] * eig_H["evals"].unsqueeze(0)) @ eig_H["U"].T
            Q = gptq_quantize_matrix(W_orig, H_lw, fmt=fmt, group_size=group_size, block_size=128, damp=spec.get("damp", 0.01))
            del eig_H, H_lw
        elif kind == "squid_only":
            eig_H = load_eig_H(eig_dir, name, use_fork=spec.get("fork", False), use_lw=spec.get("lw", False), device=model.device)
            eig_G = load_eig_G(eig_dir, name, g_mode=spec.get("g_mode", "full"), use_fork=spec.get("fork", False), device=model.device)
            X_sq = squid_stage1_peak_shave(
                W_orig, eig_H, eig_G, fmt=fmt,
                lam=spec["lam"], alpha_sq=spec["alpha_sq"], n_iters=spec.get("sq_iters", 15), gamma=spec.get("gamma", 1.0)
            )
            proj_fn = proj_int3_affine_g128 if fmt == "int3" else proj_mxfp4_b32
            Q = proj_fn(X_sq)
            del eig_H, eig_G, X_sq
        elif kind == "admm":
            eig_H = load_eig_H(eig_dir, name, use_fork=spec.get("fork", False), use_lw=spec.get("lw", False), device=model.device)
            eig_G = load_eig_G(eig_dir, name, g_mode=spec.get("g_mode", "none"), use_fork=spec.get("fork", False), device=model.device)
            init_X = None
            if spec.get("alpha_sq", 0.0) > 0.0:
                init_X = squid_stage1_peak_shave(
                    W_orig, eig_H, eig_G, fmt=fmt,
                    lam=spec["lam"], alpha_sq=spec["alpha_sq"], n_iters=spec.get("sq_iters", 15), gamma=spec.get("gamma", 1.0)
                )
            Q = spectral_sylvester_admm(
                W_orig, eig_H, eig_G, fmt=fmt,
                lam=spec["lam"], rho=spec.get("rho", 1.0),
                alpha_rel=spec.get("alpha_rel", 1.6), n_iters=spec.get("iters", 25),
                init_X=init_X
            )
            del eig_H, eig_G, init_X
        else:
            raise ValueError(kind)

        dW = W_orig - Q
        total_err2 += float(dW.pow(2).sum())
        total_norm2 += float(W_orig.pow(2).sum())
        total_act_err2 += float(((dW @ H_raw) * dW).sum())
        total_act_norm2 += float(((W_orig @ H_raw) * W_orig).sum())
        mod.weight.data.copy_(Q.to(mod.weight.dtype))
        del H_raw, W_orig, Q, dW

    torch.cuda.empty_cache()
    return {
        "rel_w_mse": total_err2 / max(1e-12, total_norm2),
        "rel_act_mse": total_act_err2 / max(1e-12, total_act_norm2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    parser.add_argument("--fmt", type=str, default="both", choices=["int3", "mxfp4", "both"])
    parser.add_argument("--n_eval", type=int, default=48)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--out", type=str, default="/content/exp02_results.json")
    args = parser.parse_args()

    cache_dir = "/tmp/quant_cache"
    stats_dir = os.path.join(cache_dir, "stats")
    eig_dir = os.path.join(cache_dir, "eigs")

    saved_ref = torch.load(os.path.join(cache_dir, "ref_eval.pt"), map_location="cpu", weights_only=False)
    ref_cache = saved_ref["ref_cache"]

    dtype = pick_dtype()
    print(f"=== Loading {args.model} ({dtype}) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="cuda")
    model.eval()

    ds_test = load_dataset("openai/gsm8k", "main", split=f"test[:{args.n_eval}]")
    eval_prompts = [format_prompt(tokenizer, ex["question"], args.model) for ex in ds_test]
    eval_golds = [extract_gold(ex["answer"]) for ex in ds_test]

    orig_weights = {
        name: mod.weight.data.detach().cpu().clone()
        for name, mod in get_quantizable_linears(model)
    }

    fmts = ["int3", "mxfp4"] if args.fmt == "both" else [args.fmt]

    # Clean, principled ablation ladder!
    specs = [
        # 1. Simple ridge-damped & Ledoit-Wolf shrinkage GPTQ
        ("gptq_d10",          dict(kind="gptq_damp", damp=0.10), False),
        ("gptq_d30",          dict(kind="gptq_damp", damp=0.30), True),
        ("gptq_lw",           dict(kind="gptq_lw",   damp=0.01, fork=False), True),
        # 2. Input-only Morozov Spectral-Sylvester ADMM (G=I) across lambda
        ("admm_H_l010",       dict(kind="admm", g_mode="none", lam=0.10, rho=1.0, iters=25), False),
        ("admm_H_l025",       dict(kind="admm", g_mode="none", lam=0.25, rho=1.0, iters=25), True),
        ("admm_H_l050",       dict(kind="admm", g_mode="none", lam=0.50, rho=1.0, iters=25), False),
        # 3. Output-curvature ablations: diagonal G vs full cross-row G vs fork-weighted (G, H)
        ("admm_Gdiag_H_l025", dict(kind="admm", g_mode="diag", lam=0.25, rho=1.0, iters=25), False),
        ("admm_GH_l025",      dict(kind="admm", g_mode="full", lam=0.25, rho=1.0, iters=25), True),
        ("admm_GH_l050",      dict(kind="admm", g_mode="full", lam=0.50, rho=1.0, iters=25), False),
        ("admm_GH_fork_l025", dict(kind="admm", g_mode="full", lam=0.25, rho=1.0, iters=25, fork=True), True),
        ("admm_GH_lw_l025",   dict(kind="admm", g_mode="full", lam=0.25, rho=1.0, iters=25, lw=True), False),
        # 4. SQUID Per-Block l_inf^2 Peak-Shaving (pure vs hybrid SQUID+ADMM)
        ("squid_only_GH",     dict(kind="squid_only", g_mode="full", lam=0.25, alpha_sq=0.05, sq_iters=15), False),
        ("squid_admm_GH_a05", dict(kind="admm", g_mode="full", lam=0.25, rho=1.0, iters=25, alpha_sq=0.05, sq_iters=15), True),
        ("squid_admm_GH_a15", dict(kind="admm", g_mode="full", lam=0.25, rho=1.0, iters=25, alpha_sq=0.15, sq_iters=15), False),
    ]

    results = {}
    for fmt in fmts:
        results[fmt] = {}
        print(f"\n==================== FORMAT: {fmt.upper()} ====================", flush=True)
        for name_tag, spec, run_gen in specs:
            t0 = time.time()
            q_stats = run_one_method(model, orig_weights, fmt, spec, stats_dir, eig_dir)
            q_sec = time.time() - t0

            tf = compute_ref_logits_and_metrics(model, None, None, ref_cache=ref_cache)
            gen = None
            if run_gen:
                gen, _, _, _, _ = eval_gsm8k_generation(
                    model, tokenizer, eval_prompts, eval_golds,
                    max_new_tokens=args.max_new_tokens, batch_size=args.batch_size
                )
            gen_str = (
                f"acc={gen['accuracy']:.3f} ({gen['correct']}/{gen['total']}) close={gen['closure_rate']:.3f} loop={gen['loop_rate']:.3f}"
                if gen is not None else "gen=skip"
            )
            print(
                f"[{fmt}_{name_tag:18s}] {gen_str:38s} | "
                f"KL={tf['mean_kl']:.4f} | forkKL={tf['fork_kl']:.4f} | p95={tf['fork_kl_p95']:.4f} | "
                f"tailNLL={tf['tail_nll']:.4f} | forkTop1={tf['top1_agree_fork']:.3f} | "
                f"wMSE={q_stats['rel_w_mse']:.5f} | actMSE={q_stats['rel_act_mse']:.5f} | qSec={q_sec:.1f}s",
                flush=True,
            )
            results[fmt][name_tag] = {"spec": spec, "tf": tf, "gen": gen, "q_stats": q_stats, "q_sec": q_sec}

            # Save incrementally after every method!
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)

    print(f"\nSaved all exp02 results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
