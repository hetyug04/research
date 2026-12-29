#!/usr/bin/env python3
"""
Phase 1: Diagnose remaining limitations after PC1-Bypass SAEs on real frozen LLM activations.
Measures:
1. Activation geometry before and after PC1 removal (spectrum, effective rank, token norm heavy tails,
   coordinate kurtosis, outlier clustering, downstream CE gradient / Fisher anisotropy).
2. Standard TopK SAE vs PC1-Bypass TopK SAE (64+1 and 63+1) across 3 seeds on GPT-2 L6, Pythia-160M L6,
   and Qwen2.5-1.5B L14 (plus geometry check on Pythia-1.4B L12).
3. Detailed dissection of what PC1-Bypass leaves unsolved:
   - Content FVU breakdown by PC bands & token norm quantiles & token position
   - PC1 leakage of bypass decoder
   - Linear predictability / shrinkage of bypass residual error
   - Splice cost (Delta CE) decomposition by subspace, token group, and gradient sensitivity
   - Cross-seed feature consistency (top-50, top-100, dictionary-wide) and profile of unmatched features
"""

import os
import sys
import json
import time
import math
import gc
import subprocess

# Ensure datasets is available
try:
    import datasets
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets"])
    import datasets

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))


def load_wikitext_texts(n_train=30000, n_val=600):
    ds_train = datasets.load_dataset("Salesforce/wikitext", "wikitext-103-v1", split="train")
    ds_val = datasets.load_dataset("Salesforce/wikitext", "wikitext-103-v1", split="validation")
    train_texts = [x["text"].strip() for x in ds_train if len(x["text"].strip()) > 20][:n_train]
    val_texts = [x["text"].strip() for x in ds_val if len(x["text"].strip()) > 20][:n_val]
    return train_texts, val_texts


def get_block_module(model, layer_idx):
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h[layer_idx]
    elif hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers[layer_idx]
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers[layer_idx]
    raise ValueError(f"Unknown model architecture: {type(model)}")


def tokenize_texts(tokenizer, texts, max_len=128):
    seqs = []
    for t in texts:
        ids = tokenizer.encode(t, truncation=True, max_length=max_len)
        if len(ids) >= 8:
            seqs.append(ids)
    return seqs


@torch.no_grad()
def collect_activations(model, layer_idx, seqs, max_tokens, batch_size=32, pad_id=0):
    """Collect residual stream outputs after layer_idx, returning float32 tensor [N, d] and positions [N]."""
    block = get_block_module(model, layer_idx)
    acts_list = []
    pos_list = []
    tok_list = []
    total = 0

    captured = {}
    def hook_fn(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h.detach()

    handle = block.register_forward_hook(hook_fn)
    try:
        for i in range(0, len(seqs), batch_size):
            if total >= max_tokens:
                break
            batch_seqs = seqs[i:i+batch_size]
            max_l = max(len(s) for s in batch_seqs)
            input_ids = torch.full((len(batch_seqs), max_l), pad_id, dtype=torch.long, device=DEVICE)
            attn_mask = torch.zeros((len(batch_seqs), max_l), dtype=torch.long, device=DEVICE)
            for b, s in enumerate(batch_seqs):
                input_ids[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
                attn_mask[b, :len(s)] = 1

            _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            h = captured["h"]  # [B, L, d]
            B, L, d = h.shape
            pos_grid = torch.arange(L, device=DEVICE).unsqueeze(0).expand(B, L)
            mask_bool = attn_mask.bool()
            valid_h = h[mask_bool].float().cpu()
            valid_pos = pos_grid[mask_bool].cpu()
            valid_tok = input_ids[mask_bool].cpu()

            acts_list.append(valid_h)
            pos_list.append(valid_pos)
            tok_list.append(valid_tok)
            total += valid_h.shape[0]
    finally:
        handle.remove()

    acts = torch.cat(acts_list, dim=0)[:max_tokens]
    pos = torch.cat(pos_list, dim=0)[:max_tokens]
    toks = torch.cat(tok_list, dim=0)[:max_tokens]
    return acts, pos, toks


def collect_val_gradients(model, layer_idx, val_seqs, n_seqs=96, batch_size=8, pad_id=0):
    """Compute exact d(CE_loss)/d(h_layer) on validation sequences to measure downstream sensitivity geometry."""
    block = get_block_module(model, layer_idx)
    acts_list, grads_list, pos_list = [], [], []
    seqs = val_seqs[:n_seqs]

    for i in range(0, len(seqs), batch_size):
        batch_seqs = seqs[i:i+batch_size]
        max_l = max(len(s) for s in batch_seqs)
        input_ids = torch.full((len(batch_seqs), max_l), pad_id, dtype=torch.long, device=DEVICE)
        attn_mask = torch.zeros((len(batch_seqs), max_l), dtype=torch.long, device=DEVICE)
        for b, s in enumerate(batch_seqs):
            input_ids[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
            attn_mask[b, :len(s)] = 1

        saved = {}
        def hook_fn(mod, inp, out):
            if isinstance(out, tuple):
                h = out[0].detach().requires_grad_(True)
                saved["h"] = h
                return (h,) + out[1:]
            else:
                h = out.detach().requires_grad_(True)
                saved["h"] = h
                return h

        handle = block.register_forward_hook(hook_fn)
        try:
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                outputs = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                logits = outputs.logits[:, :-1, :].float()
                targets = input_ids[:, 1:]
                mask_next = attn_mask[:, 1:].bool()
                loss = F.cross_entropy(logits[mask_next], targets[mask_next], reduction="sum")
                loss.backward()

            h = saved["h"].detach()
            g = saved["h"].grad.detach()
            B, L, d = h.shape
            pos_grid = torch.arange(L, device=DEVICE).unsqueeze(0).expand(B, L)
            mask_bool = attn_mask.bool()
            acts_list.append(h[mask_bool].float().cpu())
            grads_list.append(g[mask_bool].float().cpu())
            pos_list.append(pos_grid[mask_bool].cpu())
        finally:
            handle.remove()
            model.zero_grad(set_to_none=True)

    return torch.cat(acts_list, dim=0), torch.cat(grads_list, dim=0), torch.cat(pos_list, dim=0)


def analyze_geometry(acts, pos, grads=None, grad_acts=None, grad_pos=None):
    """Comprehensive geometry diagnosis before and after PC1 removal."""
    X = acts.double()
    mu = X.mean(dim=0)
    Xc = X - mu
    N, d = Xc.shape

    # Covariance eigendecomposition (float64)
    n_pca = min(50000, N)
    cov = (Xc[:n_pca].T @ Xc[:n_pca]) / n_pca
    evals, evecs = torch.linalg.eigh(cov)
    idx = torch.argsort(evals, descending=True)
    evals = evals[idx].clamp(min=0)
    evecs = evecs[:, idx]  # columns are PCs: v_1, v_2, ...

    total_var = evals.sum().item()
    w = (evals / total_var).numpy()
    w1 = float(w[0])

    # Non-PC1 activations: Q(x - mu)
    v1 = evecs[:, 0]
    proj1 = Xc @ v1
    X_perp = Xc - torch.outer(proj1, v1)

    evals_perp = evals[1:]
    w_perp = (evals_perp / evals_perp.sum()).numpy()
    p_ent = w_perp[w_perp > 1e-12]
    eff_rank_ent = float(np.exp(-np.sum(p_ent * np.log(p_ent))))
    part_ratio = float((evals_perp.sum() ** 2 / (evals_perp ** 2).sum()).item())

    # Norms of raw centered and non-PC1
    norms_raw = Xc.norm(dim=1).numpy()
    norms_perp = X_perp.norm(dim=1).numpy()
    pos_np = pos.numpy()

    def norm_stats(arr, name):
        med = float(np.median(arr))
        sq = arr ** 2
        sq_total = float(sq.sum())
        order = np.argsort(arr)[::-1]
        top1_n = max(1, int(0.01 * len(arr)))
        top2_n = max(1, int(0.02 * len(arr)))
        top5_n = max(1, int(0.05 * len(arr)))
        return {
            "median": med,
            "p90": float(np.percentile(arr, 90)),
            "p99": float(np.percentile(arr, 99)),
            "p99_9": float(np.percentile(arr, 99.9)),
            "max": float(arr.max()),
            "max_over_median": float(arr.max() / (med + 1e-12)),
            "p99_over_median": float(np.percentile(arr, 99) / (med + 1e-12)),
            "var_share_top1pct_tokens": float(sq[order[:top1_n]].sum() / sq_total),
            "var_share_top2pct_tokens": float(sq[order[:top2_n]].sum() / sq_total),
            "var_share_top5pct_tokens": float(sq[order[:top5_n]].sum() / sq_total),
            "var_share_pos0": float(sq[pos_np == 0].sum() / sq_total),
            "pos0_frac": float((pos_np == 0).mean()),
            "pos0_median_norm": float(np.median(arr[pos_np == 0])) if (pos_np == 0).any() else 0.0,
            "nonpos0_median_norm": float(np.median(arr[pos_np > 0])) if (pos_np > 0).any() else 0.0,
        }

    # Check alignment / rank of top-1% highest-norm non-PC1 vectors
    top1_idx = np.argsort(norms_perp)[::-1][:max(10, int(0.01 * N))].copy()
    X_perp_top1 = X_perp[top1_idx]
    cov_top1 = (X_perp_top1.T @ X_perp_top1) / len(top1_idx)
    ev_top1 = torch.linalg.eigvalsh(cov_top1).flip(0).clamp(min=0)
    top1_var_shares = (ev_top1[:10] / ev_top1.sum()).numpy().tolist()

    # Coordinate excess kurtosis of X_perp (per raw coordinate and per PC coordinate)
    std_coord = X_perp.std(dim=0).clamp(min=1e-12)
    kurt_raw_coord = (((X_perp / std_coord) ** 4).mean(dim=0) - 3.0).numpy()
    pc_scores = X_perp @ evecs[:, 1:min(65, d)]
    std_pc = pc_scores.std(dim=0).clamp(min=1e-12)
    kurt_pc = (((pc_scores / std_pc) ** 4).mean(dim=0) - 3.0).numpy()

    # Check variance after excluding pos 0
    X_non0 = Xc[pos_np > 0]
    cov_non0 = (X_non0[:min(50000, len(X_non0))].T @ X_non0[:min(50000, len(X_non0))]) / min(50000, len(X_non0))
    ev_non0 = torch.linalg.eigvalsh(cov_non0).flip(0).clamp(min=0)
    w1_after_pos0 = float((ev_non0[0] / ev_non0.sum()).item())

    res = {
        "d": d,
        "N": N,
        "w1": w1,
        "w1_after_pos0": w1_after_pos0,
        "top15_w_raw": [float(x) for x in w[:15]],
        "top15_w_perp": [float(x) for x in w_perp[:15]],
        "cum_w_perp": {
            "PC2_5": float(w_perp[:4].sum()),
            "PC2_10": float(w_perp[:9].sum()),
            "PC2_20": float(w_perp[:19].sum()),
            "PC2_50": float(w_perp[:49].sum()),
            "PC2_100": float(w_perp[:99].sum()),
        },
        "perp_eff_rank_entropy": eff_rank_ent,
        "perp_participation_ratio": part_ratio,
        "raw_norms": norm_stats(norms_raw, "raw"),
        "perp_norms": norm_stats(norms_perp, "perp"),
        "top1pct_perp_subspace_top10_var": [round(x, 4) for x in top1_var_shares],
        "raw_coord_kurtosis_max": float(kurt_raw_coord.max()),
        "raw_coord_kurtosis_p99": float(np.percentile(kurt_raw_coord, 99)),
        "raw_coord_kurtosis_median": float(np.median(kurt_raw_coord)),
        "pc2_64_kurtosis_max": float(kurt_pc.max()),
        "pc2_64_kurtosis_top10": [round(float(x), 2) for x in kurt_pc[:10]],
    }

    # Gradient / Fisher geometry analysis
    if grads is not None:
        G = grads.double()
        G_perp = G - torch.outer(G @ v1, v1)
        # Gradient variance along PCs of activations
        # For perturbation e = alpha * v_r, first-order loss sensitivity is E[(g . v_r)^2] * var(alpha)
        g_proj_sq = ((G @ evecs) ** 2).mean(dim=0).numpy()  # E[(g . v_r)^2]
        g_total = float(g_proj_sq.sum())
        g_perp_proj_sq = g_proj_sq[1:]
        g_perp_total = float(g_perp_proj_sq.sum())

        # Weighted importance = evals_r * E[(g . v_r)^2]  (expected squared first-order CE change if full PC_r is dropped)
        sens_weighted = evals.numpy() * g_proj_sq
        sens_perp_weighted = sens_weighted[1:]
        sens_perp_w = sens_perp_weighted / (sens_perp_weighted.sum() + 1e-18)

        # Correlation between log(evals_perp) and log(g_perp_proj_sq)
        valid = (evals_perp.numpy() > 1e-10) & (g_perp_proj_sq > 1e-14)
        corr_var_vs_grad = float(np.corrcoef(np.log(evals_perp.numpy()[valid]), np.log(g_perp_proj_sq[valid]))[0, 1])

        # Fisher spectrum of G_perp
        F_perp = (G_perp.T @ G_perp) / len(G_perp)
        f_evals, f_evecs = torch.linalg.eigh(F_perp)
        f_evals = f_evals.flip(0).clamp(min=0)
        f_w = (f_evals / f_evals.sum()).numpy()
        f_pr = float((f_evals.sum() ** 2 / (f_evals ** 2).sum()).item())

        # Token-level gradient norm distribution
        gnorms = G_perp.norm(dim=1).numpy()
        gpos_np = grad_pos.numpy()
        g_act_perp = (grad_acts.double() - mu)
        g_act_perp = g_act_perp - torch.outer(g_act_perp @ v1, v1)
        anorms = g_act_perp.norm(dim=1).numpy()
        corr_anorm_gnorm = float(np.corrcoef(np.log(anorms + 1e-8), np.log(gnorms + 1e-8))[0, 1])

        # How much of Fisher-weighted sensitivity vs MSE-variance lies in PC bands?
        def band_sums(arr):
            return {
                "PC2_5": float(arr[:4].sum()),
                "PC6_20": float(arr[4:19].sum()),
                "PC21_100": float(arr[19:99].sum()),
                "PC101_d": float(arr[99:].sum()),
            }

        res["grad_geometry"] = {
            "g_sq_share_PC1": float(g_proj_sq[0] / g_total),
            "top10_g_perp_sq_share": [round(float(x / g_perp_total), 5) for x in g_perp_proj_sq[:10]],
            "fisher_perp_top10_eval_share": [round(float(x), 5) for x in f_w[:10]],
            "fisher_perp_participation_ratio": f_pr,
            "corr_log_actvar_vs_log_gradsq": corr_var_vs_grad,
            "corr_log_actnorm_vs_log_gradnorm": corr_anorm_gnorm,
            "grad_norm_p99_over_med": float(np.percentile(gnorms, 99) / (np.median(gnorms) + 1e-12)),
            "grad_norm_pos0_over_nonpos0": float(np.median(gnorms[gpos_np == 0]) / (np.median(gnorms[gpos_np > 0]) + 1e-12)) if (gpos_np == 0).any() else 0.0,
            "mse_var_bands": band_sums(w_perp),
            "grad_sq_bands": band_sums(g_perp_proj_sq / g_perp_total),
            "sens_weighted_bands": band_sums(sens_perp_w),
            "ratio_gradsq_PC101_d_over_PC2_5": float((g_perp_proj_sq[99:].mean()) / (g_perp_proj_sq[:4].mean() + 1e-18)),
        }

    return res, mu.float(), evecs.float(), evals.float()


class TopKSAE(nn.Module):
    def __init__(self, d, m, k, seed=42):
        super().__init__()
        self.d = d
        self.m = m
        self.k = k
        g = torch.Generator().manual_seed(seed)
        W_dec = torch.randn(d, m, generator=g)
        W_dec = F.normalize(W_dec, dim=0)
        self.W_dec = nn.Parameter(W_dec)          # [d, m], columns are unit-norm features
        self.W_enc = nn.Parameter(W_dec.T.clone())  # [m, d]
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.b_dec = nn.Parameter(torch.zeros(d))

    def encode(self, x_centered):
        pre = F.relu((x_centered - self.b_dec) @ self.W_enc.T + self.b_enc)
        vals, idx = torch.topk(pre, self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z

    def decode(self, z):
        return self.b_dec + z @ self.W_dec.T

    def forward(self, x_centered):
        z = self.encode(x_centered)
        x_hat = self.decode(z)
        return x_hat, z

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec.data = F.normalize(self.W_dec.data, dim=0)


def train_sae(X_train_centered, d, m, k, seed=42, steps=6000, batch_size=4096, lr=3e-4, bypass_v1=None):
    """Train Standard or PC1-Bypass TopK SAE matching arXiv:2611.13548 Appendix A.2."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    sae = TopKSAE(d, m, k, seed=seed).to(DEVICE)
    opt = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)

    X_gpu = X_train_centered.to(DEVICE)
    if bypass_v1 is not None:
        v1 = bypass_v1.to(DEVICE)
        proj = X_gpu @ v1
        X_in = X_gpu - torch.outer(proj, v1)
    else:
        X_in = X_gpu

    N = X_in.shape[0]
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    for step in range(steps):
        idx = torch.randint(0, N, (batch_size,), generator=g, device=DEVICE)
        xb = X_in[idx]
        xhat, _ = sae(xb)
        loss = F.mse_loss(xhat, xb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sae.normalize_decoder()

    del X_gpu, X_in
    torch.cuda.empty_cache()
    return sae


@torch.no_grad()
def evaluate_sae_reconstruction(sae, X_val_centered, pos_val, evecs, mu, bypass_v1=None):
    """Detailed reconstruction evaluation: total FVU, content FVU, PC-band FVUs, norm-quantile FVUs, PC1 leakage, linear residual predictability."""
    X = X_val_centered.to(DEVICE)
    v1 = evecs[:, 0].to(DEVICE)
    V = evecs.to(DEVICE)

    proj1 = X @ v1
    X_perp = X - torch.outer(proj1, v1)

    if bypass_v1 is not None:
        xhat_in_list, z_list = [], []
        for i in range(0, X_perp.shape[0], 4096):
            xh_b, z_b = sae(X_perp[i:i+4096])
            xhat_in_list.append(xh_b)
            z_list.append(z_b)
        xhat_in = torch.cat(xhat_in_list, dim=0)
        z = torch.cat(z_list, dim=0)
        # Paper Eq (3): do NOT project decoder output off PC1
        xhat = xhat_in + torch.outer(proj1, v1)
    else:
        xhat_list, z_list = [], []
        for i in range(0, X.shape[0], 4096):
            xh_b, z_b = sae(X[i:i+4096])
            xhat_list.append(xh_b)
            z_list.append(z_b)
        xhat = torch.cat(xhat_list, dim=0)
        z = torch.cat(z_list, dim=0)

    err = X - xhat
    err_pc1 = torch.outer(err @ v1, v1)
    err_perp = err - err_pc1

    fvu_total = float((err.pow(2).sum() / X.pow(2).sum()).item())
    fvu_pc1 = float((err_pc1.pow(2).sum() / (proj1.pow(2).sum() + 1e-12)).item())
    fvu_content = float((err_perp.pow(2).sum() / X_perp.pow(2).sum()).item())
    l0 = float((z > 0).float().sum(dim=-1).mean().item())
    alive_mask = (z > 0).float().mean(dim=0) > 1e-3
    n_alive = int(alive_mask.sum().item())

    # PC1 leakage of bypass decoder output
    pc1_leak_var = float(err_pc1.pow(2).sum().item())
    pc1_leak_frac_of_total_err = float(pc1_leak_var / (err.pow(2).sum().item() + 1e-12))

    # Breakdown of content error by PC bands
    X_pc = X @ V[:, 1:]      # [N, d-1]
    E_pc = err @ V[:, 1:]    # [N, d-1]
    bands = [("PC2_5", 0, 4), ("PC6_20", 4, 19), ("PC21_100", 19, 99), ("PC101_d", 99, X_pc.shape[1])]
    band_stats = {}
    total_perp_err_sq = float(err_perp.pow(2).sum().item())
    for name, a, b in bands:
        b = min(b, X_pc.shape[1])
        if a >= b:
            continue
        x_b = X_pc[:, a:b].pow(2).sum().item()
        e_b = E_pc[:, a:b].pow(2).sum().item()
        band_stats[name] = {
            "fvu": float(e_b / (x_b + 1e-12)),
            "share_of_content_err": float(e_b / (total_perp_err_sq + 1e-12)),
            "share_of_content_var": float(x_b / (X_perp.pow(2).sum().item() + 1e-12)),
        }

    # Breakdown by non-PC1 norm quantiles & position 0
    norms_perp = X_perp.norm(dim=1)
    q99 = torch.quantile(norms_perp, 0.99)
    q95 = torch.quantile(norms_perp, 0.95)
    pos_gpu = pos_val.to(DEVICE)

    def group_fvu(mask):
        if mask.sum() == 0:
            return {"count": 0, "fvu": 0.0, "err_share": 0.0, "mean_mse": 0.0}
        e_sq = err_perp[mask].pow(2).sum().item()
        x_sq = X_perp[mask].pow(2).sum().item()
        return {
            "count": int(mask.sum().item()),
            "fvu": float(e_sq / (x_sq + 1e-12)),
            "err_share": float(e_sq / (total_perp_err_sq + 1e-12)),
            "mean_mse": float(e_sq / mask.sum().item()),
        }

    groups = {
        "top1pct_perp_norm": group_fvu(norms_perp >= q99),
        "p95_p99_perp_norm": group_fvu((norms_perp >= q95) & (norms_perp < q99)),
        "bottom95pct_perp_norm": group_fvu(norms_perp < q95),
        "pos0": group_fvu(pos_gpu == 0),
        "nonpos0": group_fvu(pos_gpu > 0),
    }

    # Linear predictability of residual error (Engels et al. / shrinkage diagnostic)
    # Fit ridge on first half of val, test on second half
    half = X_perp.shape[0] // 2
    X1, E1 = X_perp[:half].double(), err_perp[:half].double()
    X2, E2 = X_perp[half:].double(), err_perp[half:].double()
    # Scalar shrinkage: e ~ alpha * x_perp
    alpha_shrink = float(((X1 * E1).sum() / (X1.pow(2).sum() + 1e-12)).item())
    r2_scalar_shrink = float(1.0 - (E2 - alpha_shrink * X2).pow(2).sum().item() / (E2.pow(2).sum().item() + 1e-12))
    # Full linear ridge: E ~ X W
    reg = 1e-2 * (X1.pow(2).sum() / X1.shape[1])
    A = X1.T @ X1 + reg * torch.eye(X1.shape[1], device=DEVICE, dtype=torch.float64)
    W_lin = torch.linalg.solve(A, X1.T @ E1)
    r2_linear_err = float(1.0 - (E2 - X2 @ W_lin).pow(2).sum().item() / (E2.pow(2).sum().item() + 1e-12))

    # Mean cosine between x_perp and xhat_perp, and norm ratio ||xhat_perp|| / ||x_perp||
    xhat_perp = xhat - torch.outer(xhat @ v1, v1)
    norm_ratio = float((xhat_perp.norm(dim=1) / (X_perp.norm(dim=1) + 1e-8)).mean().item())

    return {
        "fvu_total": fvu_total,
        "fvu_pc1": fvu_pc1,
        "fvu_content": fvu_content,
        "l0": l0,
        "n_alive": n_alive,
        "pc1_leak_frac_of_total_err": pc1_leak_frac_of_total_err,
        "band_stats": band_stats,
        "groups": groups,
        "alpha_shrink": alpha_shrink,
        "r2_scalar_shrink": r2_scalar_shrink,
        "r2_linear_err": r2_linear_err,
        "mean_norm_ratio": norm_ratio,
        "alive_mask": alive_mask.cpu(),
    }


@torch.no_grad()
def evaluate_splice_and_decompose(model, layer_idx, sae, val_seqs, mu, evecs, bypass_v1=None, n_seqs=128, batch_size=16, pad_id=0):
    """
    Compute exact LM cross-entropy (unmodified vs spliced SAE), plus error-component splice decomposition:
    - Splicing ONLY the PC1 error, ONLY PC2..5 error, ONLY PC6..20 error, ONLY PC21..100 error, ONLY PC101..d error
    - Splicing error ONLY on pos0 vs ONLY on non-pos0
    - Splicing error ONLY on top-2% perp-norm tokens vs ordinary tokens
    """
    block = get_block_module(model, layer_idx)
    mu_d = mu.to(DEVICE)
    V = evecs.to(DEVICE)
    v1 = V[:, 0]
    seqs = val_seqs[:n_seqs]

    def run_ce(mode="clean"):
        total_loss = 0.0
        total_toks = 0

        def hook_fn(mod, inp, out):
            if mode == "clean":
                return out
            h_orig = out[0] if isinstance(out, tuple) else out
            orig_dtype = h_orig.dtype
            h = h_orig.float()
            xc = h - mu_d
            proj1 = xc @ v1
            x_perp = xc - proj1.unsqueeze(-1) * v1

            if bypass_v1 is not None:
                xhat_in, _ = sae(x_perp)
                xhat = xhat_in + proj1.unsqueeze(-1) * v1
            else:
                xhat, _ = sae(xc)

            err = xhat - xc  # perturbation added to h: h_new = h + err

            if mode == "full":
                delta = err
            elif mode == "no_pc1_leak":
                delta = err - (err @ v1).unsqueeze(-1) * v1
            elif mode == "only_pc1_leak":
                delta = (err @ v1).unsqueeze(-1) * v1
            elif mode == "only_PC2_5":
                P_b = V[:, 1:5]
                delta = (err @ P_b) @ P_b.T
            elif mode == "only_PC6_20":
                P_b = V[:, 5:20]
                delta = (err @ P_b) @ P_b.T
            elif mode == "only_PC21_100":
                P_b = V[:, 20:100]
                delta = (err @ P_b) @ P_b.T
            elif mode == "only_PC101_d":
                P_b = V[:, 100:]
                delta = (err @ P_b) @ P_b.T
            elif mode == "only_pos0":
                delta = torch.zeros_like(err)
                delta[:, 0, :] = err[:, 0, :]
            elif mode == "only_nonpos0":
                delta = err.clone()
                delta[:, 0, :] = 0.0
            else:
                raise ValueError(mode)

            h_new = (h + delta).to(orig_dtype)
            return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

        handle = block.register_forward_hook(hook_fn)
        try:
            for i in range(0, len(seqs), batch_size):
                batch_seqs = seqs[i:i+batch_size]
                max_l = max(len(s) for s in batch_seqs)
                input_ids = torch.full((len(batch_seqs), max_l), pad_id, dtype=torch.long, device=DEVICE)
                attn_mask = torch.zeros((len(batch_seqs), max_l), dtype=torch.long, device=DEVICE)
                for b, s in enumerate(batch_seqs):
                    input_ids[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
                    attn_mask[b, :len(s)] = 1
                outputs = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                logits = outputs.logits[:, :-1, :].float()
                targets = input_ids[:, 1:]
                mask_next = attn_mask[:, 1:].bool()
                loss = F.cross_entropy(logits[mask_next], targets[mask_next], reduction="sum")
                total_loss += loss.item()
                total_toks += int(mask_next.sum().item())
        finally:
            handle.remove()
        return total_loss / total_toks

    ce_clean = run_ce("clean")
    modes = ["full", "no_pc1_leak", "only_pc1_leak", "only_PC2_5", "only_PC6_20", "only_PC21_100", "only_PC101_d", "only_pos0", "only_nonpos0"]
    out = {"ce_clean": ce_clean}
    for m in modes:
        ce_m = run_ce(m)
        out[f"delta_ce_{m}"] = ce_m - ce_clean
    return out


def compute_feature_importance_fast(model, layer_idx, sae, val_seqs, mu, evecs, bypass_v1=None, n_seqs=64, batch_size=8, pad_id=0):
    """
    Fast & accurate feature importance via attribution (first-order |grad_h . d_j * z_j|) to select top-200 candidates,
    then exact zero-ablation CE increase for top-150 candidates to get exact top-50 / top-100 ranking!
    """
    block = get_block_module(model, layer_idx)
    mu_d = mu.to(DEVICE)
    v1 = evecs[:, 0].to(DEVICE)
    seqs = val_seqs[:n_seqs]
    m = sae.m

    # Step 1: exact attribution score E[ (g_h . d_j) * (-z_j) ] + |.| and firing stats
    attr_sum = torch.zeros(m, device=DEVICE)
    act_sum = torch.zeros(m, device=DEVICE)
    fire_cnt = torch.zeros(m, device=DEVICE)
    total_toks = 0

    for i in range(0, len(seqs), batch_size):
        batch_seqs = seqs[i:i+batch_size]
        max_l = max(len(s) for s in batch_seqs)
        input_ids = torch.full((len(batch_seqs), max_l), pad_id, dtype=torch.long, device=DEVICE)
        attn_mask = torch.zeros((len(batch_seqs), max_l), dtype=torch.long, device=DEVICE)
        for b, s in enumerate(batch_seqs):
            input_ids[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
            attn_mask[b, :len(s)] = 1

        saved = {}
        def hook_fn(mod, inp, out):
            h_orig = out[0] if isinstance(out, tuple) else out
            h = h_orig.float()
            xc = h - mu_d
            proj1 = xc @ v1
            if bypass_v1 is not None:
                x_perp = xc - proj1.unsqueeze(-1) * v1
                xhat_in, z = sae(x_perp)
                xhat = xhat_in + proj1.unsqueeze(-1) * v1
            else:
                xhat, z = sae(xc)
            h_rec = (mu_d + xhat).to(h_orig.dtype).detach().requires_grad_(True)
            saved["h_rec"] = h_rec
            saved["z"] = z.detach()
            return (h_rec,) + out[1:] if isinstance(out, tuple) else h_rec

        handle = block.register_forward_hook(hook_fn)
        try:
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                outputs = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                logits = outputs.logits[:, :-1, :].float()
                targets = input_ids[:, 1:]
                mask_next = attn_mask[:, 1:].bool()
                loss = F.cross_entropy(logits[mask_next], targets[mask_next], reduction="sum")
                loss.backward()

            g = saved["h_rec"].grad.detach().float()  # [B, L, d]
            z = saved["z"]                             # [B, L, m]
            mask_b = attn_mask.bool()
            g_flat = g[mask_b]
            z_flat = z[mask_b]
            # First-order ablation effect of setting z_j -> 0 is -(g . d_j) * z_j
            # Also track |g . d_j| * z_j as candidate score to avoid missing quadratic effects
            gd = g_flat @ sae.W_dec.detach()  # [N, m]
            attr_sum += (gd.abs() * z_flat).sum(dim=0)
            act_sum += z_flat.sum(dim=0)
            fire_cnt += (z_flat > 0).float().sum(dim=0)
            total_toks += z_flat.shape[0]
        finally:
            handle.remove()
            model.zero_grad(set_to_none=True)

    fire_rate = (fire_cnt / total_toks).cpu()
    mean_act = (act_sum / (fire_cnt + 1e-8)).cpu()
    alive = fire_rate > 1e-3

    # Also include top features by energy E[z_j^2] (important for quadratic ablation effects like PC1 tiles!)
    # Combine top-100 by attribution and top-100 by mean activation * fire_rate
    score_attr = (attr_sum / total_toks).cpu()
    score_energy = (act_sum / total_toks).cpu()
    score_attr[~alive] = -1.0
    score_energy[~alive] = -1.0
    cand1 = torch.topk(score_attr, min(120, int(alive.sum()))).indices.tolist()
    cand2 = torch.topk(score_energy, min(120, int(alive.sum()))).indices.tolist()
    candidates = sorted(set(cand1 + cand2))

    # Step 2: Exact zero-ablation CE increase for each candidate on n_seqs=32 sequences (fast!)
    eval_seqs = val_seqs[:32]
    # Pre-encode z for eval_seqs to make ablation super fast
    batches = []
    for i in range(0, len(eval_seqs), 16):
        batch_seqs = eval_seqs[i:i+16]
        max_l = max(len(s) for s in batch_seqs)
        input_ids = torch.full((len(batch_seqs), max_l), pad_id, dtype=torch.long, device=DEVICE)
        attn_mask = torch.zeros((len(batch_seqs), max_l), dtype=torch.long, device=DEVICE)
        for b, s in enumerate(batch_seqs):
            input_ids[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
            attn_mask[b, :len(s)] = 1
        batches.append((input_ids, attn_mask))

    @torch.no_grad()
    def ce_with_ablate(feat_idx=None):
        total_loss = 0.0
        total_t = 0
        def hook_fn(mod, inp, out):
            h_orig = out[0] if isinstance(out, tuple) else out
            h = h_orig.float()
            xc = h - mu_d
            proj1 = xc @ v1
            if bypass_v1 is not None:
                x_perp = xc - proj1.unsqueeze(-1) * v1
                xhat_in, z = sae(x_perp)
                if feat_idx is not None:
                    xhat_in = xhat_in - z[:, :, feat_idx].unsqueeze(-1) * sae.W_dec[:, feat_idx]
                xhat = xhat_in + proj1.unsqueeze(-1) * v1
            else:
                xhat, z = sae(xc)
                if feat_idx is not None:
                    xhat = xhat - z[:, :, feat_idx].unsqueeze(-1) * sae.W_dec[:, feat_idx]
            h_rec = (mu_d + xhat).to(h_orig.dtype)
            return (h_rec,) + out[1:] if isinstance(out, tuple) else h_rec

        handle = block.register_forward_hook(hook_fn)
        try:
            for input_ids, attn_mask in batches:
                outputs = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                logits = outputs.logits[:, :-1, :].float()
                targets = input_ids[:, 1:]
                mask_next = attn_mask[:, 1:].bool()
                loss = F.cross_entropy(logits[mask_next], targets[mask_next], reduction="sum")
                total_loss += loss.item()
                total_t += int(mask_next.sum().item())
        finally:
            handle.remove()
        return total_loss / total_t

    base_ce = ce_with_ablate(None)
    imp_exact = torch.full((m,), -1e9)
    for fidx in candidates:
        imp_exact[fidx] = ce_with_ablate(fidx) - base_ce

    top50 = torch.topk(imp_exact, 50).indices.tolist()
    top100 = torch.topk(imp_exact, min(100, len(candidates))).indices.tolist()
    return {
        "top50": top50,
        "top100": top100,
        "imp_exact": imp_exact,
        "fire_rate": fire_rate,
        "mean_act": mean_act,
        "alive": alive,
    }


def analyze_cross_seed_sharing(saes, imp_infos, evecs):
    """Compute pairwise cross-seed sharing (cos >= 0.7) for top-50, top-100, and dictionary-wide,
    and profile which features in PC1-Bypass STILL fail to match across seeds."""
    n_seeds = len(saes)
    V = evecs.cpu()  # [d, d]

    top50_rates = []
    top100_rates = []
    dict_rates = []

    # Detailed profile for seed 0 vs others
    unmatched_profiles = []
    matched_profiles = []

    for s in range(n_seeds):
        Ds = saes[s].W_dec.detach().cpu()  # [d, m], unit norm columns
        alive_s = imp_infos[s]["alive"]
        top50_s = imp_infos[s]["top50"]
        top100_s = imp_infos[s]["top100"]

        for t in range(n_seeds):
            if s == t:
                continue
            Dt = saes[t].W_dec.detach().cpu()
            cos_mat = Ds.T @ Dt  # [m, m]
            max_cos, _ = cos_mat.max(dim=1)  # [m]
            shared = max_cos >= 0.7

            top50_rates.append(float(shared[top50_s].float().mean().item()))
            top100_rates.append(float(shared[top100_s].float().mean().item()))
            dict_rates.append(float(shared[alive_s].float().mean().item()))

            if s == 0 and t == 1:
                # Profile all alive features of seed 0 by PC1 alignment, PC2..10 alignment, firing rate
                a1 = (Ds.T @ V[:, 0]).pow(2)
                a2_5 = (Ds.T @ V[:, 1:5]).pow(2).sum(dim=1)
                a2_10 = (Ds.T @ V[:, 1:10]).pow(2).sum(dim=1)
                a11_50 = (Ds.T @ V[:, 10:50]).pow(2).sum(dim=1)
                fr = imp_infos[s]["fire_rate"]
                ma = imp_infos[s]["mean_act"]

                for mask_name, m_idx in [("matched_alive", shared & alive_s), ("unmatched_alive", (~shared) & alive_s),
                                         ("matched_top50", torch.tensor([shared[i].item() for i in top50_s])),
                                         ("unmatched_top50", torch.tensor([not shared[i].item() for i in top50_s]))]:
                    if "top50" in mask_name:
                        idxs = [top50_s[k] for k in range(len(top50_s)) if m_idx[k]]
                    else:
                        idxs = torch.where(m_idx)[0].tolist()
                    if len(idxs) == 0:
                        continue
                    prof = {
                        "group": mask_name,
                        "count": len(idxs),
                        "mean_max_cos": float(max_cos[idxs].mean().item()),
                        "mean_a1": float(a1[idxs].mean().item()),
                        "mean_a2_5": float(a2_5[idxs].mean().item()),
                        "mean_a2_10": float(a2_10[idxs].mean().item()),
                        "mean_a11_50": float(a11_50[idxs].mean().item()),
                        "median_fire_rate": float(fr[idxs].median().item()),
                        "mean_fire_rate": float(fr[idxs].mean().item()),
                        "median_mean_act": float(ma[idxs].median().item()),
                    }
                    if "unmatched" in mask_name:
                        unmatched_profiles.append(prof)
                    else:
                        matched_profiles.append(prof)

                # Bin alive features by firing rate and by a2_10 alignment
                alive_idx = torch.where(alive_s)[0]
                fr_a = fr[alive_idx]
                a2_10_a = a2_10[alive_idx]
                sh_a = shared[alive_idx].float()

                fr_bins = {}
                qs = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
                qvals = torch.quantile(fr_a, torch.tensor(qs))
                for qi in range(len(qs)-1):
                    m_b = (fr_a >= qvals[qi]) & (fr_a <= qvals[qi+1])
                    fr_bins[f"q{int(qs[qi]*100)}_{int(qs[qi+1]*100)}"] = {
                        "fr_range": [round(float(qvals[qi]), 5), round(float(qvals[qi+1]), 5)],
                        "share_rate": round(float(sh_a[m_b].mean().item()), 4),
                        "count": int(m_b.sum().item()),
                    }

                align_bins = {}
                for lo, hi, lbl in [(0.0, 0.01, "<0.01"), (0.01, 0.05, "0.01-0.05"), (0.05, 0.15, "0.05-0.15"), (0.15, 1.01, ">=0.15")]:
                    m_b = (a2_10_a >= lo) & (a2_10_a < hi)
                    if m_b.sum() > 0:
                        align_bins[lbl] = {
                            "share_rate": round(float(sh_a[m_b].mean().item()), 4),
                            "count": int(m_b.sum().item()),
                        }

    return {
        "top50_share_mean": float(np.mean(top50_rates)),
        "top50_share_std": float(np.std(top50_rates)),
        "top100_share_mean": float(np.mean(top100_rates)),
        "dict_share_mean": float(np.mean(dict_rates)),
        "dict_share_std": float(np.std(dict_rates)),
        "matched_profiles": matched_profiles,
        "unmatched_profiles": unmatched_profiles,
        "sharing_by_fire_rate_quantile": fr_bins,
        "sharing_by_PC2_10_alignment": align_bins,
    }


def run_model_experiment(model_name, layer_idx, train_texts, val_texts, do_sae=True, max_train_tokens=400000, steps=6000):
    t0 = time.time()
    print(f"\n{'='*80}\nMODEL: {model_name} (layer {layer_idx})\n{'='*80}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    train_seqs = tokenize_texts(tokenizer, train_texts, max_len=128)
    val_seqs = tokenize_texts(tokenizer, val_texts, max_len=128)

    print(f"Collecting train ({max_train_tokens} toks) & val (50k toks) activations...")
    X_train, pos_train, _ = collect_activations(model, layer_idx, train_seqs, max_tokens=max_train_tokens, batch_size=32, pad_id=pad_id)
    X_val, pos_val, _ = collect_activations(model, layer_idx, val_seqs, max_tokens=50000, batch_size=32, pad_id=pad_id)

    print("Collecting validation CE gradients (96 seqs)...")
    g_acts, grads, g_pos = collect_val_gradients(model, layer_idx, val_seqs, n_seqs=96, batch_size=8, pad_id=pad_id)

    geom, mu, evecs, evals = analyze_geometry(X_train, pos_train, grads=grads, grad_acts=g_acts, grad_pos=g_pos)
    print(f"Geometry summary for {model_name}:")
    print(f"  d={geom['d']}, w1={geom['w1']*100:.2f}%, w1_after_pos0={geom['w1_after_pos0']*100:.2f}%")
    print(f"  Non-PC1 top5 shares: {[round(x*100, 2) for x in geom['top15_w_perp'][:5]]}%, PR={geom['perp_participation_ratio']:.1f}, EffRank={geom['perp_eff_rank_entropy']:.1f}")
    print(f"  Non-PC1 norms: med={geom['perp_norms']['median']:.2f}, p99/med={geom['perp_norms']['p99_over_median']:.2f}, max/med={geom['perp_norms']['max_over_median']:.2f}, top1% tok var share={geom['perp_norms']['var_share_top1pct_tokens']*100:.1f}%, pos0 var share={geom['perp_norms']['var_share_pos0']*100:.1f}%")
    print(f"  Non-PC1 top1% norm vectors top5 eigen shares: {geom['top1pct_perp_subspace_top10_var'][:5]}")
    print(f"  Non-PC1 max coord kurtosis={geom['raw_coord_kurtosis_max']:.1f}, median={geom['raw_coord_kurtosis_median']:.1f}, PC2-6 kurt={geom['pc2_64_kurtosis_top10'][:5]}")
    if "grad_geometry" in geom:
        gg = geom["grad_geometry"]
        print(f"  Grad geometry: PC1 grad^2 share={gg['g_sq_share_PC1']*100:.2f}%, Fisher PR={gg['fisher_perp_participation_ratio']:.1f}")
        print(f"  corr(log act_var, log grad^2)={gg['corr_log_actvar_vs_log_gradsq']:.3f}, corr(log act_norm, log grad_norm)={gg['corr_log_actnorm_vs_log_gradnorm']:.3f}")
        print(f"  MSE bands: { {k: round(v*100,1) for k,v in gg['mse_var_bands'].items()} }")
        print(f"  Grad^2 bands: { {k: round(v*100,1) for k,v in gg['grad_sq_bands'].items()} }")
        print(f"  Sens-weighted bands: { {k: round(v*100,1) for k,v in gg['sens_weighted_bands'].items()} }")
        print(f"  Mean grad^2 ratio PC101..d / PC2..5: {gg['ratio_gradsq_PC101_d_over_PC2_5']:.3f}")

    result = {"model": model_name, "layer": layer_idx, "geometry": geom}

    if do_sae:
        d = X_train.shape[1]
        m = 4 * d
        X_train_c = X_train - mu
        X_val_c = X_val - mu
        v1 = evecs[:, 0]
        seeds = [42, 137, 0]

        for cond_name, k_use, use_bypass in [("standard_64", 64, False), ("bypass_63p1", 63, True), ("bypass_64p1", 64, True)]:
            print(f"\n--- Training {cond_name} (m={m}, k={k_use}, steps={steps}, 3 seeds) ---")
            saes = []
            recons = []
            imps = []
            splices = []
            for s in seeds:
                sae = train_sae(X_train_c, d, m, k_use, seed=s, steps=steps, batch_size=4096, lr=3e-4, bypass_v1=(v1 if use_bypass else None))
                rec = evaluate_sae_reconstruction(sae, X_val_c, pos_val, evecs, mu, bypass_v1=(v1 if use_bypass else None))
                rec_save = {k: v for k, v in rec.items() if k != "alive_mask"}
                recons.append(rec_save)
                saes.append(sae)
                imp = compute_feature_importance_fast(model, layer_idx, sae, val_seqs, mu, evecs, bypass_v1=(v1 if use_bypass else None), n_seqs=48, batch_size=8, pad_id=pad_id)
                imps.append(imp)
                if s == seeds[0]:
                    sp = evaluate_splice_and_decompose(model, layer_idx, sae, val_seqs, mu, evecs, bypass_v1=(v1 if use_bypass else None), n_seqs=128, batch_size=16, pad_id=pad_id)
                    splices.append(sp)

            sharing = analyze_cross_seed_sharing(saes, imps, evecs)
            mean_fvu_tot = float(np.mean([r["fvu_total"] for r in recons]))
            mean_fvu_cont = float(np.mean([r["fvu_content"] for r in recons]))
            mean_l0 = float(np.mean([r["l0"] for r in recons]))

            print(f"  [{cond_name}] Total FVU={mean_fvu_tot:.6f}, Content FVU={mean_fvu_cont:.5f}, L0={mean_l0:.2f}")
            print(f"  [{cond_name}] Sharing: Top50={sharing['top50_share_mean']*100:.1f}%, Top100={sharing['top100_share_mean']*100:.1f}%, Dict={sharing['dict_share_mean']*100:.1f}%")
            print(f"  [{cond_name}] Seed0 Band FVU: { {k: round(v['fvu'], 4) for k,v in recons[0]['band_stats'].items()} }")
            print(f"  [{cond_name}] Seed0 Band ErrShare: { {k: round(v['share_of_content_err']*100, 1) for k,v in recons[0]['band_stats'].items()} }")
            print(f"  [{cond_name}] Seed0 Groups FVU: top1%={recons[0]['groups']['top1pct_perp_norm']['fvu']:.4f} (errShare={recons[0]['groups']['top1pct_perp_norm']['err_share']*100:.1f}%), bot95%={recons[0]['groups']['bottom95pct_perp_norm']['fvu']:.4f}, pos0={recons[0]['groups']['pos0']['fvu']:.4f}")
            print(f"  [{cond_name}] Seed0 Shrinkage alpha={recons[0]['alpha_shrink']:.4f}, R2_scalar={recons[0]['r2_scalar_shrink']:.4f}, R2_linear={recons[0]['r2_linear_err']:.4f}, norm_ratio={recons[0]['mean_norm_ratio']:.4f}, PC1_leak_err_frac={recons[0]['pc1_leak_frac_of_total_err']*100:.3f}%")
            print(f"  [{cond_name}] Seed0 Splice dCE: full={splices[0]['delta_ce_full']:.5f}, no_pc1_leak={splices[0]['delta_ce_no_pc1_leak']:.5f}, PC2_5={splices[0]['delta_ce_only_PC2_5']:.5f}, PC6_20={splices[0]['delta_ce_only_PC6_20']:.5f}, PC21_100={splices[0]['delta_ce_only_PC21_100']:.5f}, PC101_d={splices[0]['delta_ce_only_PC101_d']:.5f}, pos0={splices[0]['delta_ce_only_pos0']:.5f}, nonpos0={splices[0]['delta_ce_only_nonpos0']:.5f}")
            print(f"  [{cond_name}] Sharing by fire_rate quantile: { {k: v['share_rate'] for k,v in sharing['sharing_by_fire_rate_quantile'].items()} }")
            print(f"  [{cond_name}] Sharing by PC2-10 align: {sharing['sharing_by_PC2_10_alignment']}")

            result[cond_name] = {
                "mean_fvu_total": mean_fvu_tot,
                "mean_fvu_content": mean_fvu_cont,
                "mean_l0": mean_l0,
                "recons": recons,
                "splice_seed0": splices[0],
                "sharing": sharing,
            }
            del saes
            torch.cuda.empty_cache()

    del model, X_train, X_val, g_acts, grads
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Finished {model_name} in {time.time() - t0:.1f}s")
    return result


def main():
    train_texts, val_texts = load_wikitext_texts(n_train=30000, n_val=600)
    all_results = {}

    # 1. GPT-2 L6 (fast, classic massive activation at pos0, w1~97%)
    all_results["gpt2_L6"] = run_model_experiment("gpt2", 6, train_texts, val_texts, do_sae=True, max_train_tokens=400000, steps=6000)

    # 2. Pythia-160M L6 (massive activations persist after pos0, w1~93%)
    all_results["pythia160m_L6"] = run_model_experiment("EleutherAI/pythia-160m", 6, train_texts, val_texts, do_sae=True, max_train_tokens=400000, steps=6000)

    # 3. Qwen2.5-1.5B L14 (strong Qwen massive activations, ungated, fast on L4!)
    all_results["qwen25_1.5b_L14"] = run_model_experiment("Qwen/Qwen2.5-1.5B", 14, train_texts, val_texts, do_sae=True, max_train_tokens=300000, steps=5000)

    # 4. Geometry-only check on Pythia-1.4B L12 (for multi-scale comparison)
    all_results["pythia1.4b_L12_geom"] = run_model_experiment("EleutherAI/pythia-1.4b", 12, train_texts, val_texts, do_sae=False, max_train_tokens=150000, steps=1)

    with open("exp1_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\n=== SAVED exp1_results.json ===")
    print("JSON_START")
    print(json.dumps(all_results))
    print("JSON_END")


if __name__ == "__main__":
    main()
