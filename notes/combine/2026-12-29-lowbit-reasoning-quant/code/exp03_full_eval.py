"""
exp03_full_eval.py
Full 196-layer evaluation & clean component ablation of our cross-field combination:
  Stage 1: Per-Block Peak Compression via Massive-MIMO SQUID (Jacobsson et al. 2017)
           - Uniform per-block l_inf^2 water-filling prox for INT3 (g=128)
           - Power-of-2 Cliff-Aware box-DR prox for MXFP4 (b=32, E8M0)
  Stage 2: Two-Sided Weighted MIMO Spectral-Band Error-Feedback (Azuma & Sugie 2008; Derpich et al. 2008)
           - Log-rung spectral band decomposition of output curvature G (exact for <=2048, spiked-64 for 8960)
           - Mode-optimal ridge Cholesky feedback (H + (mu_base / gamma_k) * h_mean * I)^{-1}

Evaluated on Qwen/Qwen2.5-Math-1.5B-Instruct (strictly apples-to-apples with exp01_baselines.py):
  - Teacher-forced KL, fork-KL (top-10% entropy), p95 fork-KL, tail-NLL (p_ref < 0.5), fork top-1 agree
  - Free-running GSM8K exact match accuracy, closure rate, repetition loop rate, mean length
"""
import argparse
import gc
import json
import math
import os
import time

import torch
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
from exp02_ablate import (
    load_eig_G,
    load_eig_H,
    proj_int3_affine_g128,
    proj_mxfp4_b32,
    prox_block_linf2,
    spectral_sylvester_solve,
    squid_stage1_peak_shave,
)


@torch.no_grad()
def cliff_squid_mxfp4(W, eig_H, eig_G, lam=0.15, beta=1.22, n_iters=15, gamma=1.0):
    """
    Power-of-2 Cliff-Aware SQUID (Douglas-Rachford splitting) for MXFP4 (block=32, E8M0 scale).
    Only targets blocks whose peak sits in (3*2^e, beta * 3*2^e], pulling them strictly below the
    power-of-2 cliff 3*2^e while compensating the shaved mass in the (G, H)-nullspace so those
    blocks drop a full factor of 2x in quantization step size without disturbing non-cliff blocks.
    """
    out_f, in_f = W.shape
    w_blk = W.reshape(-1, 32)
    amax = w_blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    e_max = torch.ceil(torch.log2(amax / 6.0))
    cliff = 3.0 * torch.pow(2.0, e_max)
    ratio = amax / cliff
    eligible = (ratio > 1.0) & (ratio <= beta)
    cap = torch.where(eligible, cliff * 0.998, torch.full_like(cliff, 1e9))

    rho = 1.0 / gamma
    Z = W.clone()
    X = W.clone()
    for _ in range(n_iters):
        E = spectral_sylvester_solve(Z - W, rho=rho, lam=lam, eig_H=eig_H, eig_G=eig_G)
        X = W + E
        V = (2.0 * X - Z).reshape(-1, 32)
        Y = V.clamp(-cap, cap).reshape(out_f, in_f)
        Z = Z + Y - X
    return X


@torch.no_grad()
def compute_hinv_bank(H_raw, rungs=(0.02, 0.08, 0.25, 1.00)):
    """Precompute upper Cholesky inverse factors for a logarithmic bank of ridge values."""
    device = H_raw.device
    in_f = H_raw.shape[0]
    h_mean = float(torch.diag(H_raw).mean().clamp_min(1e-8))
    diag_idx = torch.arange(in_f, device=device)
    dead = torch.diag(H_raw) == 0

    bank = {}
    for mu in rungs:
        Hk = H_raw.clone()
        Hk[dead, dead] = h_mean
        Hk[diag_idx, diag_idx] += mu * h_mean
        try:
            L = torch.linalg.cholesky(Hk)
            Hi = torch.cholesky_inverse(L)
            Hi = torch.linalg.cholesky(Hi, upper=True)
        except RuntimeError:
            Hk[diag_idx, diag_idx] += max(0.05, mu) * h_mean
            L = torch.linalg.cholesky(Hk)
            Hi = torch.cholesky_inverse(L)
            Hi = torch.linalg.cholesky(Hi, upper=True)
        bank[mu] = Hi
    return bank


@torch.no_grad()
def mimo_band_quantize_with_bank(W, Hinv_bank, eig_G, fmt="int3", group_size=128, mu_base=0.15, block_size=128):
    """
    Two-Sided Weighted MIMO Spectral-Band Error-Feedback using a precomputed ridge Cholesky bank.
    Maps each eigenmode i of output curvature G (eigenvalue gamma_i) to its nearest logarithmic
    ridge rung mu_k approx mu_base / gamma_i!
    """
    device = W.device
    W_cur = W.float().clone()
    out_f, in_f = W_cur.shape
    rungs = sorted(Hinv_bank.keys())
    log_rungs = torch.tensor([math.log(r) for r in rungs], device=device)

    # Build orthogonal spectral band projectors [(U_k or None, mu_rung), ...]
    bands = []
    if eig_G is None:
        nearest = rungs[int((log_rungs - math.log(mu_base)).abs().argmin())]
        bands.append((None, nearest))
    elif eig_G["mode"] == "full":
        evals_g = eig_G["evals"].clamp_min(1e-4)  # normalized mean=1
        U_g = eig_G["U"]
        # Optimal ridge per mode: mu_i = mu_base / gamma_i
        log_mu_i = torch.log(torch.tensor(mu_base, device=device)) - torch.log(evals_g)
        assign = (log_mu_i.unsqueeze(1) - log_rungs.unsqueeze(0)).abs().argmin(dim=1)  # [out_f]
        # Pick largest bucket as implicit residual (I - sum_{k != big} P_k) to save one matmul!
        counts = [(assign == k).sum().item() for k in range(len(rungs))]
        res_k = int(max(range(len(rungs)), key=lambda k: counts[k]))
        for k, mu in enumerate(rungs):
            if k == res_k or counts[k] == 0:
                continue
            U_k = U_g[:, assign == k].contiguous()
            bands.append((U_k, mu))
        bands.append((None, rungs[res_k]))
    elif eig_G["mode"] == "spiked":
        U_r = eig_G["U"]
        ev_spike = (eig_G["sigma"] + eig_G["alpha"]).clamp_min(1e-4)
        log_mu_s = torch.log(torch.tensor(mu_base, device=device)) - torch.log(ev_spike)
        assign_s = (log_mu_s.unsqueeze(1) - log_rungs.unsqueeze(0)).abs().argmin(dim=1)
        mu_bulk_idx = int((math.log(mu_base / max(1e-4, eig_G["alpha"])) - log_rungs).abs().argmin())
        for k, mu in enumerate(rungs):
            if k == mu_bulk_idx:
                continue
            mask = assign_s == k
            if mask.any():
                bands.append((U_r[:, mask].contiguous(), mu))
        bands.append((None, rungs[mu_bulk_idx]))
    else:
        nearest = rungs[int((log_rungs - math.log(mu_base)).abs().argmin())]
        bands.append((None, nearest))

    Hinv_list = [Hinv_bank[mu] for _, mu in bands]
    has_residual = any(U_k is None for U_k, _ in bands)
    codebook = E2M1_VALS.to(device)
    Q = torch.zeros_like(W_cur)

    for i1 in range(0, in_f, block_size):
        i2 = min(i1 + block_size, in_f)
        count = i2 - i1
        W1 = W_cur[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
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
            e_col = w - q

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
def apply_method_full(model, orig_weights, fmt, spec, stats_dir, g_dir, eig_dir):
    linears = get_quantizable_linears(model)
    gs = 128 if fmt == "int3" else 32
    proj_fn = proj_int3_affine_g128 if fmt == "int3" else proj_mxfp4_b32

    use_fork = spec.get("fork", False)
    use_squid = spec.get("squid", False)
    fb_mode = spec.get("fb", "none")  # 'none' | 'gptq' | 'mimo'
    mu_base = spec.get("mu", 0.15)
    lam_sq = spec.get("lam", 0.15)
    alpha_sq = spec.get("alpha_sq", 0.12)
    beta_cliff = spec.get("beta", 1.22)
    rungs = (0.02, 0.08, 0.25, 1.00)

    total_err2, total_norm2 = 0.0, 0.0
    total_act_err2, total_act_norm2 = 0.0, 0.0
    total_kron = 0.0

    # Group layers by shared H key so we compute Cholesky banks ONCE per unique H!
    last_hk = None
    cached_H = None
    cached_bank = None
    cached_eig_H = None

    for name, mod in linears:
        W_orig = orig_weights[name].to(model.device).float()
        hk = h_key_for_layer(name)

        if hk != last_hk:
            del cached_H, cached_bank, cached_eig_H
            if use_fork:
                cached_H = torch.load(
                    os.path.join(g_dir, f"Hfork_{safe_fname(hk)}.pt"), map_location=model.device, weights_only=True
                ).float()
            else:
                cached_H = load_H(stats_dir, name).to(model.device).float()
            cached_eig_H = load_eig_H(eig_dir, name, use_fork=use_fork, use_lw=False, device=model.device) if use_squid else None
            if fb_mode == "mimo":
                # For down_proj (8960), 3 rungs (0.04, 0.15, 0.60) are fast & cover full dynamic range
                cur_rungs = (0.04, 0.15, 0.60) if W_orig.shape[1] > 2048 else rungs
                cached_bank = compute_hinv_bank(cached_H, rungs=cur_rungs)
            elif fb_mode == "gptq":
                cached_bank = compute_hinv_bank(cached_H, rungs=(mu_base,))
            else:
                cached_bank = None
            last_hk = hk

        eig_G = None
        if use_squid or fb_mode == "mimo":
            eig_G = load_eig_G(eig_dir, name, g_mode="full", use_fork=use_fork, device=model.device)

        # Stage 1: SQUID Peak Compression (optional)
        W_in = W_orig
        if use_squid:
            if fmt == "int3":
                W_in = squid_stage1_peak_shave(
                    W_orig, cached_eig_H, eig_G, fmt="int3", lam=lam_sq, alpha_sq=alpha_sq, n_iters=15
                )
            else:
                W_in = cliff_squid_mxfp4(
                    W_orig, cached_eig_H, eig_G, lam=lam_sq, beta=beta_cliff, n_iters=15
                )

        # Stage 2: Discrete Quantization + Error Feedback
        if fb_mode == "none":
            Q = proj_fn(W_in)
        elif fb_mode == "gptq":
            Q = mimo_band_quantize_with_bank(W_in, cached_bank, None, fmt=fmt, group_size=gs, mu_base=mu_base)
        elif fb_mode == "mimo":
            Q = mimo_band_quantize_with_bank(W_in, cached_bank, eig_G, fmt=fmt, group_size=gs, mu_base=mu_base)
        else:
            raise ValueError(fb_mode)

        dW = W_orig - Q
        total_err2 += float(dW.pow(2).sum())
        total_norm2 += float(W_orig.pow(2).sum())
        # Always measure actMSE against standard H for apples-to-apples comparison with exp01
        H_eval = load_H(stats_dir, name).to(model.device).float() if use_fork else cached_H
        total_act_err2 += float(((dW @ H_eval) * dW).sum())
        total_act_norm2 += float(((W_orig @ H_eval) * W_orig).sum())
        if use_fork:
            del H_eval

        mod.weight.data.copy_(Q.to(mod.weight.dtype))
        del eig_G, W_orig, W_in, Q, dW

    del cached_H, cached_bank, cached_eig_H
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
    parser.add_argument("--out", type=str, default="/content/exp03_results.json")
    args = parser.parse_args()

    cache_dir = "/tmp/quant_cache"
    stats_dir = os.path.join(cache_dir, "stats")
    g_dir = os.path.join(cache_dir, "stats_G")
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
    results = {}
    if os.path.exists(args.out):
        try:
            results = json.load(open(args.out))
        except Exception:
            results = {}

    for fmt in fmts:
        if fmt not in results:
            results[fmt] = {}
        print(f"\n==================== FORMAT: {fmt.upper()} ====================", flush=True)
        if fmt == "int3":
            specs = [
                ("gptq_d15",        dict(squid=False, fb="gptq", mu=0.15, fork=False)),
                ("squid_only",      dict(squid=True,  fb="none", lam=0.15, alpha_sq=0.15, fork=False)),
                ("mimo_band",       dict(squid=False, fb="mimo", mu=0.15, fork=False)),
                ("squid_gptq",      dict(squid=True,  fb="gptq", mu=0.15, lam=0.15, alpha_sq=0.15, fork=False)),
                ("squid_mimo",      dict(squid=True,  fb="mimo", mu=0.15, lam=0.15, alpha_sq=0.15, fork=False)),
                ("squid_mimo_fork", dict(squid=True,  fb="mimo", mu=0.15, lam=0.15, alpha_sq=0.15, fork=True)),
            ]
        else:
            specs = [
                ("gptq_d15",              dict(squid=False, fb="gptq", mu=0.15, fork=False)),
                ("cliff_squid_only",      dict(squid=True,  fb="none", lam=0.15, beta=1.22, fork=False)),
                ("mimo_band",             dict(squid=False, fb="mimo", mu=0.15, fork=False)),
                ("cliff_squid_gptq",      dict(squid=True,  fb="gptq", mu=0.15, lam=0.15, beta=1.22, fork=False)),
                ("cliff_squid_mimo",      dict(squid=True,  fb="mimo", mu=0.15, lam=0.15, beta=1.22, fork=False)),
                ("cliff_squid_mimo_fork", dict(squid=True,  fb="mimo", mu=0.15, lam=0.15, beta=1.22, fork=True)),
            ]

        for tag, spec in specs:
            t0 = time.time()
            q_stats = apply_method_full(model, orig_weights, fmt, spec, stats_dir, g_dir, eig_dir)
            q_sec = time.time() - t0
            tf = compute_ref_logits_and_metrics(model, None, None, ref_cache=ref_cache)
            gen, _, _, _, _ = eval_gsm8k_generation(
                model, tokenizer, eval_prompts, eval_golds,
                max_new_tokens=args.max_new_tokens, batch_size=args.batch_size
            )
            print(
                f"[{fmt}_{tag:22s}] acc={gen['accuracy']:.3f} ({gen['correct']:2d}/{gen['total']}) "
                f"close={gen['closure_rate']:.3f} loop={gen['loop_rate']:.3f} len={gen['mean_len']:5.1f} | "
                f"KL={tf['mean_kl']:.4f} | forkKL={tf['fork_kl']:.4f} | p95={tf['fork_kl_p95']:.4f} | "
                f"tailNLL={tf['tail_nll']:.4f} | forkTop1={tf['top1_agree_fork']:.3f} | "
                f"wMSE={q_stats['rel_w_mse']:.5f} | actMSE={q_stats['rel_act_mse']:.5f} | qSec={q_sec:.1f}s",
                flush=True,
            )
            results[fmt][tag] = {"spec": spec, "tf": tf, "gen": gen, "q_stats": q_stats, "q_sec": q_sec}
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)

    print(f"\nSaved all exp03 results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
