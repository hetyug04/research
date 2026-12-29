"""
exp02b_layer_probe.py
Fast 20-second single-layer physics probe on L14.self_attn.q_proj, L14.self_attn.k_proj, L14.mlp.down_proj:
Diagnoses why ADMM stalled with rho=1.0, and compares:
  1. RTN / MSE / DiagFisher
  2. Standard GPTQ (damp=0.01) & Ridge-GPTQ (damp=0.10, 0.30)
  3. ADMM with rho sweep (0.1, 1.0, 10.0, 50.0, 200.0) & warm-start
  4. MIMO Spectral-Band Error-Feedback (Azuma-Sugie 2008 / Derpich et al. 2008)
  5. SQUID Per-Block l_inf^2 Peak-Shaving + MIMO Spectral-Band Error-Feedback
  6. Exact Block-Coordinate Descent / DBS Polish (Allebach 1992 / Chang-Han 2008) on bi-weighted objective
"""
import os
import time
import torch
from transformers import AutoModelForCausalLM

from exp01_baselines import (
    E2M1_VALS,
    gptq_quantize_matrix,
    load_H,
    pick_dtype,
    quantize_e2m1_given_exp,
)
from exp02_ablate import (
    eval_biweighted_obj,
    load_eig_G,
    load_eig_H,
    proj_int3_affine_g128,
    proj_mxfp4_b32,
    prox_block_linf2,
    spectral_sylvester_admm,
    squid_stage1_peak_shave,
)


@torch.no_grad()
def mimo_spectral_band_feedback(W, H_raw, eig_G, fmt="int3", group_size=128, mu_base=0.10, n_bands=4, block_size=128):
    """
    Two-Sided Weighted MIMO Causal Error-Feedback Dynamic Quantizer (Azuma & Sugie 2008;
    Derpich, Silva, Quevedo & Goodwin 2008):
    Decomposes output space into K spectral bands of G = sum_k P_k G P_k with mean curvature gamma_k.
    Band k uses its exact mode-optimal ridge H + (mu_base / gamma_k) * mean(diag(H)) * I!
    """
    device = W.device
    W_cur = W.float().clone()
    out_f, in_f = W_cur.shape
    H = H_raw.to(device).float()
    h_mean = float(torch.diag(H).mean().clamp_min(1e-8))
    diag_idx = torch.arange(in_f, device=device)

    # Partition output eigenmodes of G into K bands with orthogonal projectors P_k
    bands = []  # list of (U_k [out_f, r_k] or None for residual, mu_k)
    if eig_G is None:
        bands.append((None, mu_base))
    elif eig_G["mode"] == "full":
        evals_g = eig_G["evals"]  # ascending, mean=1
        U_g = eig_G["U"]
        # Sort descending
        order = torch.argsort(evals_g, descending=True)
        ev_desc = evals_g[order]
        U_desc = U_g[:, order]
        # Geometric quantile splits capturing top spikes cleanly: e.g., top 2%, next 8%, next 25%, rest 65%
        splits = [0, max(4, out_f // 32), max(16, out_f // 8), max(48, out_f // 3), out_f]
        splits = sorted(set(min(s, out_f) for s in splits))
        for a, b in zip(splits[:-1], splits[1:]):
            if b <= a:
                continue
            g_band = float(ev_desc[a:b].mean().clamp_min(0.05))
            # Effective ridge = mu_base / g_band (clamped to [0.005, 5.0])
            mu_k = max(0.005, min(5.0, mu_base / g_band))
            bands.append((U_desc[:, a:b].contiguous(), mu_k))
    elif eig_G["mode"] == "spiked":
        U_r = eig_G["U"]
        g_spike = float((eig_G["sigma"] + eig_G["alpha"]).mean().clamp_min(0.1))
        g_bulk = float(max(0.05, eig_G["alpha"]))
        bands.append((U_r, max(0.005, min(5.0, mu_base / g_spike))))
        bands.append((None, max(0.005, min(5.0, mu_base / g_bulk))))  # residual orthogonal complement
    else:
        bands.append((None, mu_base))

    # Compute Cholesky inverse upper factor Hinv_k for each band
    Hinv_list = []
    for _, mu_k in bands:
        Hk = H.clone()
        dead = torch.diag(Hk) == 0
        Hk[dead, dead] = h_mean
        Hk[diag_idx, diag_idx] += mu_k * h_mean
        L = torch.linalg.cholesky(Hk)
        Hi = torch.cholesky_inverse(L)
        Hi = torch.linalg.cholesky(Hi, upper=True)
        Hinv_list.append(Hi)

    Q = torch.zeros_like(W_cur)
    codebook = E2M1_VALS.to(device)
    has_residual = any(U_k is None for U_k, _ in bands)

    for i1 in range(0, in_f, block_size):
        i2 = min(i1 + block_size, in_f)
        count = i2 - i1
        W1 = W_cur[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        # Track per-band projected errors for fast BLAS-3 outer update
        Err1_bands = [torch.zeros_like(W1) for _ in bands]

        cur_scale, cur_lo, cur_exp = None, None, None
        for i in range(count):
            col_idx = i1 + i
            w = W1[:, i]

            if col_idx % group_size == 0:
                g_end = min(col_idx + group_size, in_f)
                w_grp = W1[:, i : i + (g_end - col_idx)] if g_end <= i2 else torch.cat([W1[:, i:], W_cur[:, i2:g_end]], dim=1)
                if fmt == "int3":
                    w_min = w_grp.amin(dim=-1, keepdim=True)
                    w_max = w_grp.amax(dim=-1, keepdim=True)
                    mid = 0.5 * (w_max + w_min)
                    half = 0.5 * (w_max - w_min).clamp_min(1e-8)
                    best_err = torch.full((out_f,), float("inf"), device=device)
                    best_lo, best_sc = w_min, (w_max - w_min).clamp_min(1e-8) / 7.0
                    for alpha in (0.78, 0.86, 0.93, 1.0):
                        lo = mid - alpha * half
                        sc = (2.0 * alpha * half).clamp_min(1e-8) / 7.0
                        dq = torch.round((w_grp - lo) / sc).clamp(0, 7) * sc + lo
                        err = (w_grp - dq).pow(2).sum(dim=-1)
                        better = err < best_err
                        best_err = torch.where(better, err, best_err)
                        best_lo = torch.where(better.unsqueeze(-1), lo, best_lo)
                        best_sc = torch.where(better.unsqueeze(-1), sc, best_sc)
                    cur_lo = best_lo.squeeze(-1)
                    cur_scale = best_sc.squeeze(-1)
                else:
                    amax = w_grp.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
                    e_max = torch.ceil(torch.log2(amax / 6.0))
                    best_err = torch.full((out_f,), float("inf"), device=device)
                    best_exp = e_max
                    for delta in (-2.0, -1.0, 0.0):
                        exp = e_max + delta
                        dq = quantize_e2m1_given_exp(w_grp, exp, codebook)
                        err = (w_grp - dq).pow(2).sum(dim=-1)
                        better = err < best_err
                        best_err = torch.where(better, err, best_err)
                        best_exp = torch.where(better.unsqueeze(-1), exp, best_exp)
                    cur_exp = best_exp.squeeze(-1)

            if fmt == "int3":
                q = torch.round((w - cur_lo) / cur_scale).clamp(0, 7) * cur_scale + cur_lo
            else:
                sc = torch.pow(2.0, cur_exp)
                idx = ((w / sc).unsqueeze(-1) - codebook.view(1, -1)).abs().argmin(dim=-1)
                q = codebook[idx] * sc

            Q1[:, i] = q
            e_col = w - q  # [out_f]

            # Project e_col onto orthogonal spectral bands of G and apply each band's ridge Cholesky update!
            e_rem = e_col.clone() if has_residual else None
            for b_idx, ((U_k, _), Hi) in enumerate(zip(bands, Hinv_list)):
                if U_k is not None:
                    ek = U_k @ (U_k.T @ e_col)
                    if e_rem is not None:
                        e_rem = e_rem - ek
                else:
                    ek = e_rem
                d = Hi[col_idx, col_idx]
                err_k = ek / d
                W1[:, i:] -= err_k.unsqueeze(1) * Hi[col_idx, col_idx:i2].unsqueeze(0)
                Err1_bands[b_idx][:, i] = err_k

        Q[:, i1:i2] = Q1
        if i2 < in_f:
            for Err1_k, Hi in zip(Err1_bands, Hinv_list):
                W_cur[:, i2:] -= Err1_k @ Hi[i1:i2, i2:]

    return Q


@torch.no_grad()
def biweighted_dbs_polish(W, Q_init, H_raw, eig_G, fmt="int3", group_size=128, lam=0.15, n_sweeps=3):
    """
    Fast vectorized Coordinate Descent / Multilevel DBS (Allebach 1992 / Chang-Han 2008)
    strictly descending exact bi-weighted + Frobenius objective:
      F(Q) = 0.5 * tr(G_norm (Q - W) H_norm (Q - W)^T) + 0.5 * lam * ||Q - W||_F^2
    Sweeps across column-blocks (or single columns vectorized across all rows simultaneously using diagonal G,
    with exact full G gradient R = G_norm E H_norm + lam E refreshed per block!).
    """
    device = W.device
    out_f, in_f = W.shape
    H = H_raw.to(device).float()
    h_mean = float(torch.diag(H).mean().clamp_min(1e-8))
    Hn = H / h_mean
    h_diag = torch.diag(Hn)  # [in_f]

    # Build normalized G operator and its exact diagonal g_diag
    if eig_G is None:
        g_diag = torch.ones(out_f, device=device)
        def apply_G(M): return M
    elif eig_G["mode"] == "full":
        U_g, ev_g = eig_G["U"], eig_G["evals"]
        g_diag = (U_g.pow(2) * ev_g.unsqueeze(0)).sum(dim=1)
        def apply_G(M): return U_g @ (ev_g.unsqueeze(1) * (U_g.T @ M))
    elif eig_G["mode"] == "spiked":
        U_r, sig, alp = eig_G["U"], eig_G["sigma"], eig_G["alpha"]
        g_diag = (U_r.pow(2) * sig.unsqueeze(0)).sum(dim=1) + alp
        def apply_G(M): return alp * M + U_r @ (sig.unsqueeze(1) * (U_r.T @ M))
    else:
        g_diag = eig_G["g"]
        def apply_G(M): return g_diag.unsqueeze(1) * M

    Q = Q_init.float().clone()
    codebook = E2M1_VALS.to(device)
    n_grp = in_f // group_size

    # Recover per-block scales/offsets from Q_init
    if fmt == "int3":
        q_blk = Q.view(out_f, n_grp, group_size)
        lo_blk = q_blk.amin(dim=-1)
        hi_blk = q_blk.amax(dim=-1)
        sc_blk = (hi_blk - lo_blk).clamp_min(1e-8) / 7.0
    else:
        q_blk = Q.view(out_f, n_grp, group_size)
        amax_blk = q_blk.abs().amax(dim=-1).clamp_min(1e-12)
        exp_blk = torch.ceil(torch.log2(amax_blk / 6.0))
        # Refine exp_blk to match Q_init exact grid
        # (check delta in [-1, 0, 1] for exact match to Q_init)
        best_d = torch.full_like(exp_blk, float("inf"))
        best_e = exp_blk.clone()
        for delta in (-1.0, 0.0, 1.0):
            e = exp_blk + delta
            dq = quantize_e2m1_given_exp(q_blk.reshape(-1, group_size), e.reshape(-1, 1), codebook).reshape(out_f, n_grp, group_size)
            err = (dq - q_blk).abs().amax(dim=-1)
            better = err < best_d
            best_d = torch.where(better, err, best_d)
            best_e = torch.where(better, e, best_e)
        exp_blk = best_e

    E = Q - W
    Y = E @ Hn  # [out_f, in_f]

    for sweep in range(n_sweeps):
        # Sweep over column groups b = 0..n_grp-1 (vectorized over ALL out_f rows via Jacobi-in-row / Gauss-Seidel-in-col,
        # or damped row-parallel updates with exact acceptance check!)
        for b in range(n_grp):
            c0 = b * group_size
            c1 = c0 + group_size
            # Exact gradient on slab b: R_b = (G Y)_b + lam E_b
            GY_b = apply_G(Y[:, c0:c1])
            # Wait: GY_b is exact! Because (G (E H))_{:, c0:c1} = G (E H_{:, c0:c1}) = G Y_{:, c0:c1}!
            # Notice how clean that is: G only multiplies an [out_f, group_size] slab!!
            R_b = GY_b + lam * E[:, c0:c1]
            # Wait: updating all rows simultaneously in column j could interact via off-diagonal G!
            # Check exact energy change for moving column j across all rows:
            # Better: update 1 column j at a time inside slab b using diagonal G_ii H_jj + lam,
            # AND use exact line-check / 2-step Gauss-Seidel across 2 row-halves (or exact acceptance)!
            H_bb = Hn[c0:c1, c0:c1]
            dE_b = torch.zeros((out_f, group_size), device=device)

            for j in range(group_size):
                col = c0 + j
                denom = (g_diag * h_diag[col] + lam).clamp_min(1e-8)
                # Optimal continuous step for each row i: delta_opt = -R_b[i, j] / denom[i]
                # Target value: q_target = Q[i, col] - R_b[i, j] / denom[i]
                q_cur = Q[:, col]
                target = q_cur - R_b[:, j] / denom
                if fmt == "int3":
                    lo = lo_blk[:, b]
                    sc = sc_blk[:, b]
                    q_new = torch.round((target - lo) / sc).clamp(0.0, 7.0) * sc + lo
                else:
                    sc = torch.pow(2.0, exp_blk[:, b])
                    idx = ((target / sc).unsqueeze(-1) - codebook.view(1, -1)).abs().argmin(dim=-1)
                    q_new = codebook[idx] * sc

                delta = q_new - q_cur
                # Only keep rows where single-entry toggle strictly decreases diagonal approx AND accept whole col if exact obj drops!
                # Wait: because off-diagonal G can couple rows, check exact column delta_F = delta^T R_b[:,j] + 0.5 * (h_diag[col] * delta^T G delta + lam ||delta||^2)
                if delta.abs().max() > 0:
                    G_delta = apply_G(delta.unsqueeze(1)).squeeze(1)
                    # Check if joint row update improves exact objective; if off-diag G overshoots, damp by accepting only top-half or greedy
                    dF = float((delta * R_b[:, j]).sum() + 0.5 * (h_diag[col] * (delta * G_delta).sum() + lam * delta.pow(2).sum()))
                    if dF < 0.0:
                        Q[:, col] = q_new
                        E[:, col] += delta
                        dE_b[:, j] += delta
                        # Exact slab gradient update: R_b += (G delta) H_bb[j, :] + lam delta e_j
                        R_b += G_delta.unsqueeze(1) * H_bb[j, :].unsqueeze(0)
                        R_b[:, j] += lam * delta

            # Exact closed-form block-scale refinement on slab b? Keep simple first, update Y = E @ Hn via rank-B GEMM!
            if dE_b.abs().max() > 0:
                Y += dE_b @ Hn[c0:c1, :]

    return Q


def main():
    cache_dir = "/tmp/quant_cache"
    stats_dir = os.path.join(cache_dir, "stats")
    eig_dir = os.path.join(cache_dir, "eigs")

    dtype = pick_dtype()
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Math-1.5B-Instruct", dtype=dtype, device_map="cuda")
    mods = dict(model.named_modules())

    probe_names = [
        "model.layers.14.self_attn.k_proj",
        "model.layers.14.self_attn.q_proj",
        "model.layers.14.mlp.down_proj",
    ]

    for name in probe_names:
        W = mods[name].weight.data.detach().float().cuda()
        H_raw = load_H(stats_dir, name).cuda().float()
        eig_H = load_eig_H(eig_dir, name, use_fork=False, use_lw=False, device="cuda")
        eig_G = load_eig_G(eig_dir, name, g_mode="full", use_fork=False, device="cuda")
        w_norm2 = float(W.pow(2).sum())
        act_norm2 = float(((W @ H_raw) * W).sum())

        print(f"\n================ {name} {tuple(W.shape)} (INT3 g=128) ================")
        def report(tag, Q, dt):
            E = Q - W
            wmse = float(E.pow(2).sum()) / w_norm2
            amse = float(((E @ H_raw) * E).sum()) / act_norm2
            kron = eval_biweighted_obj(E, lam=0.0, eig_H=eig_H, eig_G=eig_G)
            obj = eval_biweighted_obj(E, lam=0.15, eig_H=eig_H, eig_G=eig_G)
            print(f"  {tag:28s} | wMSE={wmse:.5f} | actMSE={amse:.5f} | kron={kron:.4f} | obj(0.15)={obj:.4f} | t={dt:.2f}s")

        # 1. MSE-opt projection
        t0 = time.time(); Q_mse = proj_int3_affine_g128(W); report("mse_proj", Q_mse, time.time() - t0)
        # 2. GPTQ damp=0.01, 0.10, 0.30
        for d in (0.01, 0.10, 0.30):
            t0 = time.time(); Q = gptq_quantize_matrix(W, H_raw, fmt="int3", group_size=128, damp=d); report(f"gptq_d{d:.2f}", Q, time.time() - t0)
        # 3. ADMM rho sweep!
        for rho in (1.0, 10.0, 50.0, 200.0):
            t0 = time.time()
            Q = spectral_sylvester_admm(W, eig_H, eig_G, fmt="int3", lam=0.15, rho=rho, alpha_rel=1.5, n_iters=30)
            report(f"admm_GH_rho{rho:.0f}", Q, time.time() - t0)
        # 4. MIMO Spectral-Band Feedback (Azuma-Sugie / Derpich)
        for mu in (0.05, 0.15, 0.30):
            t0 = time.time()
            Q_mimo = mimo_spectral_band_feedback(W, H_raw, eig_G, fmt="int3", group_size=128, mu_base=mu)
            report(f"mimo_band_mu{mu:.2f}", Q_mimo, time.time() - t0)
        # 5. SQUID Peak-Shaving -> MIMO Spectral-Band Feedback
        for a_sq in (0.02, 0.08):
            t0 = time.time()
            X_sq = squid_stage1_peak_shave(W, eig_H, eig_G, fmt="int3", lam=0.15, alpha_sq=a_sq, n_iters=15)
            Q_sq_mimo = mimo_spectral_band_feedback(X_sq, H_raw, eig_G, fmt="int3", group_size=128, mu_base=0.15)
            report(f"squid({a_sq:.2f})+mimo(0.15)", Q_sq_mimo, time.time() - t0)
        # 6. DBS / Coordinate Descent Polish from MSE and from MIMO!
        t0 = time.time()
        Q_dbs_mse = biweighted_dbs_polish(W, Q_mse, H_raw, eig_G, fmt="int3", group_size=128, lam=0.15, n_sweeps=4)
        report("dbs_from_mse(4sw)", Q_dbs_mse, time.time() - t0)

        t0 = time.time()
        Q_m15 = mimo_spectral_band_feedback(W, H_raw, eig_G, fmt="int3", group_size=128, mu_base=0.15)
        Q_mimo_dbs = biweighted_dbs_polish(W, Q_m15, H_raw, eig_G, fmt="int3", group_size=128, lam=0.15, n_sweeps=3)
        report("mimo(0.15)+dbs(3sw)", Q_mimo_dbs, time.time() - t0)

        t0 = time.time()
        X_sq = squid_stage1_peak_shave(W, eig_H, eig_G, fmt="int3", lam=0.15, alpha_sq=0.05, n_iters=15)
        Q_sq_m = mimo_spectral_band_feedback(X_sq, H_raw, eig_G, fmt="int3", group_size=128, mu_base=0.15)
        Q_full = biweighted_dbs_polish(W, Q_sq_m, H_raw, eig_G, fmt="int3", group_size=128, lam=0.15, n_sweeps=3)
        report("squid+mimo+dbs", Q_full, time.time() - t0)


if __name__ == "__main__":
    main()
