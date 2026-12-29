#!/usr/bin/env python3
"""
Phase 2 Full Multi-Model GPU Benchmark:
Can cross-field methods improve over PC1-Bypass SAEs (Delisle & Tan, arXiv:2611.13548) on
(1) non-PC1 reconstruction, (2) cross-seed feature consistency (top-50 & dictionary-wide), and
(3) downstream LM loss recovery (Delta CE & KL divergence) at strictly matched L0 <= 64?

Models (all real frozen LLMs with strong massive activations):
  - gpt2 (layer 6, d=768, m=3072)
  - EleutherAI/pythia-160m (layer 6, d=768, m=3072)
  - Qwen/Qwen2.5-1.5B (layer 14, d=1536, m=6144)

Methods compared at strictly matched total budget (64 coeffs: 63 sparse + 1 PC1 bypass, vs 64+0 std, 59+5 PC5):
  1. Standard TopK SAE (64+0)
  2. PC1-Bypass TopK SAE (63+1)  [Paper's baseline]
  3. PC5-Bypass TopK SAE (59+5)  [Simple multi-PC extension]
  4. Bypass + ZCA Whitening (Kubo-Ando t=0)  [Whitening after PC1-bypass]
  5. Bypass + Kubo-Ando Polar-Balanced (t=0.5, True MC-Fisher)
  6. Bypass + Kubo-Ando Geodesic (t=0.75, True MC-Fisher)
  7. Bypass + Fisher Transform (t=1.0, True MC-Fisher)
  8. Bypass + UNTF Frame Potential (Benedetto & Fickus 2003, gradient-free)
  9. Bypass + Huber-IRLS Loss (Aravkin et al. 2012, robust to heavy-tailed residual modes)
 10. Bypass + Kubo-Ando (t=0.75) + UNTF  [Composed training]
  + Zero-retraining inference post-filters folded into decoder (zero extra sparsity!):
    - Scalar Variance-Matching Control (1-parameter gain)
    - RDP Bures-Wasserstein W2 Covariance-Restoring Post-Filter (Freirich et al. 2021, Thm. 5)
    applied to PC1-Bypass, UNTF, Kubo-Ando, and Composed!

Strict zero-leakage protocol:
  mu, v1, Sigma_perp, True MC-Fisher F_KL, and RDP-W2 post-filter matrices are ALL fit strictly on TRAIN split.
  All evaluation metrics (FVU, cross-seed sharing, splice dCE & KL) are measured on HELD-OUT VALIDATION split.
"""

import os
import sys
import json
import time
import gc
import subprocess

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
print(f"Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""), flush=True)


def load_wikitext_splits(n_train=25000, n_val=600):
    ds_tr = datasets.load_dataset("Salesforce/wikitext", "wikitext-103-v1", split="train")
    ds_va = datasets.load_dataset("Salesforce/wikitext", "wikitext-103-v1", split="validation")
    tr = [x["text"].strip() for x in ds_tr if len(x["text"].strip()) > 30 and not x["text"].strip().startswith("=")][:n_train]
    va = [x["text"].strip() for x in ds_va if len(x["text"].strip()) > 30 and not x["text"].strip().startswith("=")][:n_val]
    return tr, va


def get_block(model, layer_idx):
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h[layer_idx]
    elif hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers[layer_idx]
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers[layer_idx]
    raise ValueError(type(model))


def tokenize_texts(tok, texts, max_len=128):
    return [ids for t in texts if len(ids := tok.encode(t, truncation=True, max_length=max_len)) >= 16]


@torch.no_grad()
def collect_activations(model, layer_idx, seqs, max_tokens, batch_size=32, pad_id=0):
    block = get_block(model, layer_idx)
    acts, poss = [], []
    tot = 0
    cap = {}
    def hk(m, i, o): cap["h"] = (o[0] if isinstance(o, tuple) else o).detach()
    hnd = block.register_forward_hook(hk)
    try:
        for i in range(0, len(seqs), batch_size):
            if tot >= max_tokens: break
            bs = seqs[i:i+batch_size]
            ml = max(len(s) for s in bs)
            ids = torch.full((len(bs), ml), pad_id, dtype=torch.long, device=DEVICE)
            msk = torch.zeros((len(bs), ml), dtype=torch.long, device=DEVICE)
            for b, s in enumerate(bs):
                ids[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
                msk[b, :len(s)] = 1
            _ = model(input_ids=ids, attention_mask=msk, use_cache=False)
            h = cap["h"]
            B, L, d = h.shape
            pg = torch.arange(L, device=DEVICE).unsqueeze(0).expand(B, L)
            mb = msk.bool()
            vh = h[mb].float().cpu()
            acts.append(vh)
            poss.append(pg[mb].cpu())
            tot += vh.shape[0]
    finally:
        hnd.remove()
    return torch.cat(acts, 0)[:max_tokens], torch.cat(poss, 0)[:max_tokens]


def collect_mc_fisher_grads(model, layer_idx, seqs, n_seqs=256, batch_size=8, pad_id=0, mode="mc_kl", seed=2026):
    """
    Estimate True KL-Fisher gradients: g_KL = d/dh log p(y_samp | h), where y_samp ~ Categorical(p(.|h)).
    By Bartlett's identity, E[g_KL g_KL^T] = Hessian_h KL(p(.|h) || p(.|h_hat)) EXACTLY (unsupervised, zero label noise!).
    mode='emp' uses ground-truth targets for ablation comparison.
    """
    block = get_block(model, layer_idx)
    grads = []
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    use_seqs = seqs[:n_seqs]

    for i in range(0, len(use_seqs), batch_size):
        bs = use_seqs[i:i+batch_size]
        ml = max(len(s) for s in bs)
        ids = torch.full((len(bs), ml), pad_id, dtype=torch.long, device=DEVICE)
        msk = torch.zeros((len(bs), ml), dtype=torch.long, device=DEVICE)
        for b, s in enumerate(bs):
            ids[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
            msk[b, :len(s)] = 1

        sv = {}
        def hk(m, inp, out):
            if isinstance(out, tuple):
                h = out[0].detach().requires_grad_(True)
                sv["h"] = h
                return (h,) + out[1:]
            h = out.detach().requires_grad_(True)
            sv["h"] = h
            return h

        hnd = block.register_forward_hook(hk)
        try:
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                out = model(input_ids=ids, attention_mask=msk, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                mn = msk[:, 1:].bool()
                flat_logits = logits[mn]  # [T, V]
                if mode == "mc_kl":
                    with torch.no_grad():
                        probs = F.softmax(flat_logits, dim=-1)
                        y_samp = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
                    loss = F.cross_entropy(flat_logits, y_samp, reduction="sum")
                else:
                    loss = F.cross_entropy(flat_logits, ids[:, 1:][mn], reduction="sum")
                loss.backward()
            grads.append(sv["h"].grad.detach()[msk.bool()].float().cpu())
        finally:
            hnd.remove()
            model.zero_grad(set_to_none=True)

    return torch.cat(grads, 0)


def spd_pow(A, p, eps=1e-12):
    evals, evecs = torch.linalg.eigh(0.5 * (A + A.T))
    evals = evals.clamp(min=eps)
    return (evecs * evals.pow(p)) @ evecs.T


def build_kubo_ando_metric(Sigma_p, F_p, t, alpha_rel=2e-2, beta_rel=5e-2):
    """
    Kubo-Ando geodesic M_t = Sigma_tilde^{-1} #_t F_tilde (Bhatia 2007; Kubo & Ando 1980).
    Normalized to unit mean eigenvalue (trace(M)/p = 1).
    """
    p = Sigma_p.shape[0]
    S_norm = Sigma_p / (torch.trace(Sigma_p) / p)
    F_norm = F_p / (torch.trace(F_p) / p)
    S_t = S_norm + alpha_rel * torch.eye(p, dtype=torch.float64)
    F_t = F_norm + beta_rel * torch.eye(p, dtype=torch.float64)

    if abs(t) < 1e-9:
        M = spd_pow(S_t, -1.0)
    elif abs(t - 1.0) < 1e-9:
        M = F_t
    else:
        S_half = spd_pow(S_t, 0.5)
        S_mhalf = spd_pow(S_t, -0.5)
        mid = spd_pow(S_half @ F_t @ S_half, t)
        M = S_mhalf @ mid @ S_mhalf

    M = 0.5 * (M + M.T)
    M = M / (torch.trace(M) / p)
    M_half = spd_pow(M, 0.5)
    M_mhalf = spd_pow(M, -0.5)
    return M.float(), M_half.float(), M_mhalf.float()


class TopKSAE(nn.Module):
    def __init__(self, d_in, m, k, seed=42):
        super().__init__()
        self.d_in, self.m, self.k = d_in, m, k
        g = torch.Generator().manual_seed(seed)
        W_dec = F.normalize(torch.randn(d_in, m, generator=g), dim=0)
        self.W_dec = nn.Parameter(W_dec)
        self.W_enc = nn.Parameter(W_dec.T.clone())
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

    def forward(self, x):
        pre = F.relu((x - self.b_dec) @ self.W_enc.T + self.b_enc)
        vals, idx = torch.topk(pre, self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return self.b_dec + z @ self.W_dec.T, z

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec.data = F.normalize(self.W_dec.data, dim=0)


def train_sae_gpu(X_in_cpu, m, k, seed=42, steps=6000, batch_size=4096, lr=3e-4,
                  fp_gamma=0.0, fp_target_mat=None, huber_delta_mult=0.0):
    """
    Train TopK SAE on GPU.
    fp_gamma > 0 adds Benedetto-Fickus (2003) Unit-Norm Tight Frame Potential (or weighted frame target):
      R_FP(D) = mean((D D^T - target_fp)^2) * (mean_var_scale)
    huber_delta_mult > 0 uses coordinate-wise Huber loss with per-dim delta = mult * MAD_std (Aravkin et al. 2012).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_in = X_in_cpu.shape[1]
    sae = TopKSAE(d_in, m, k, seed=seed).to(DEVICE)
    opt = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)

    X_gpu = X_in_cpu.to(DEVICE)
    N = X_gpu.shape[0]
    g = torch.Generator(device=DEVICE).manual_seed(seed)

    if fp_gamma > 0:
        if fp_target_mat is not None:
            T_mat = fp_target_mat.to(DEVICE)
            target_fp = (m / torch.trace(T_mat)) * T_mat
        else:
            target_fp = (m / d_in) * torch.eye(d_in, device=DEVICE)
        # Scale fp_gamma proportionally to input MSE scale so hyperparameter transfers across models!
        mse_scale = float(X_gpu[:min(20000, N)].pow(2).mean().item())
        fp_weight = fp_gamma * mse_scale / ((m / d_in) ** 2)
    else:
        target_fp, fp_weight = None, 0.0

    if huber_delta_mult > 0:
        # Robust per-coordinate scale via MAD on first 50k tokens
        sub = X_gpu[:min(50000, N)]
        med = sub.median(dim=0).values
        mad = (sub - med).abs().median(dim=0).values * 1.4826
        delta_vec = (huber_delta_mult * mad.clamp(min=1e-3)).unsqueeze(0)  # [1, d_in]
    else:
        delta_vec = None

    for _ in range(steps):
        idx = torch.randint(0, N, (batch_size,), generator=g, device=DEVICE)
        xb = X_gpu[idx]
        xh, _ = sae(xb)
        err = xh - xb
        if delta_vec is not None:
            abs_e = err.abs()
            quad = torch.minimum(abs_e, delta_vec)
            lin = abs_e - quad
            loss = (0.5 * quad.pow(2) + delta_vec * lin).mean()
        else:
            loss = err.pow(2).mean()

        if fp_gamma > 0:
            DDt = sae.W_dec @ sae.W_dec.T
            loss = loss + fp_weight * (DDt - target_fp).pow(2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sae.normalize_decoder()

    del X_gpu
    torch.cuda.empty_cache()
    return sae


@torch.no_grad()
def encode_decode_batched(sae, X_cpu, batch_size=8192):
    xhs, zs = [], []
    for i in range(0, len(X_cpu), batch_size):
        xb = X_cpu[i:i+batch_size].to(DEVICE)
        xh, z = sae(xb)
        xhs.append(xh.cpu())
        zs.append(z.cpu())
    return torch.cat(xhs, 0), torch.cat(zs, 0)


def fit_rdp_postfilters(Y_tr_cpu, Yhat_tr_cpu, alphas=(0.5, 1.0, 1.5), g_max=1.6):
    """
    Fit strictly on TRAIN split:
    1. Scalar variance-matching gain c = sqrt(tr(Sig_x)/tr(Sig_h))  [1-param ablation control]
    2. LinearLS (ridge OLS post-map min_W ||Y - Yhat W^T||^2)       [MMSE linear readout control]
    3. Freirich et al. (2021, Thm. 5) Bures-Wasserstein W2 geodesic covariance-restoring matrix:
       M_alpha = (1 - alpha) I + alpha T_BW_cap
    """
    n_fit = min(100000, len(Y_tr_cpu))
    X = Y_tr_cpu[:n_fit].double()
    Xh = Yhat_tr_cpu[:n_fit].double()
    p = X.shape[1]
    Sig_x = (X.T @ X) / n_fit
    Sig_h = (Xh.T @ Xh) / n_fit
    Sig_xh = (X.T @ Xh) / n_fit
    c_scalar = float(torch.sqrt(torch.trace(Sig_x) / (torch.trace(Sig_h) + 1e-12)).item())

    eps = 1e-4 * (torch.trace(Sig_x) / p)
    Sig_x_r = Sig_x + eps * torch.eye(p, dtype=torch.float64)
    Sig_h_r = Sig_h + eps * torch.eye(p, dtype=torch.float64)
    # LinearLS: W_ls @ Xh^T approx X^T  =>  W_ls = Sig_xh @ Sig_h_r^{-1}
    W_ls = torch.linalg.solve(Sig_h_r, Sig_xh.T).T.float()

    Sh_half = spd_pow(Sig_h_r, 0.5)
    Sh_mhalf = spd_pow(Sig_h_r, -0.5)
    T_bw = Sh_mhalf @ spd_pow(Sh_half @ Sig_x_r @ Sh_half, 0.5) @ Sh_mhalf
    ev, U = torch.linalg.eigh(0.5 * (T_bw + T_bw.T))
    ev = ev.clamp(min=0.5, max=g_max)
    T_bw_cap = (U * ev) @ U.T
    I = torch.eye(p, dtype=torch.float64)
    mats = {a: ((1.0 - a) * I + a * T_bw_cap).float() for a in alphas}

    # Exact Theorem 5 composition: LinearLS (exact linear MMSE) followed by Bures-Wasserstein W2 map
    W_ls_d = W_ls.double()
    Sig_ls = W_ls_d @ Sig_h @ W_ls_d.T + eps * I
    Sls_half = spd_pow(Sig_ls, 0.5)
    Sls_mhalf = spd_pow(Sig_ls, -0.5)
    T_ls_bw = Sls_mhalf @ spd_pow(Sls_half @ Sig_x_r @ Sls_half, 0.5) @ Sls_mhalf
    ev2, U2 = torch.linalg.eigh(0.5 * (T_ls_bw + T_ls_bw.T))
    T_ls_bw_cap = (U2 * ev2.clamp(min=0.5, max=g_max)) @ U2.T
    M_ls_bw_05 = (((0.5 * I + 0.5 * T_ls_bw_cap) @ W_ls_d)).float()
    M_ls_bw_10 = (T_ls_bw_cap @ W_ls_d).float()
    return c_scalar, W_ls, M_ls_bw_05, M_ls_bw_10, mats


@torch.no_grad()
def precompute_val_batches_and_clean(model, val_seqs, n_seqs=128, batch_size=16, pad_id=0):
    batches = []
    clean_logprobs = []
    tot_loss, tot_toks = 0.0, 0
    for i in range(0, min(n_seqs, len(val_seqs)), batch_size):
        bs = val_seqs[i:i+batch_size]
        ml = max(len(s) for s in bs)
        ids = torch.full((len(bs), ml), pad_id, dtype=torch.long, device=DEVICE)
        msk = torch.zeros((len(bs), ml), dtype=torch.long, device=DEVICE)
        for b, s in enumerate(bs):
            ids[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
            msk[b, :len(s)] = 1
        out = model(input_ids=ids, attention_mask=msk, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        mn = msk[:, 1:].bool()
        lp = F.log_softmax(logits[mn], dim=-1)
        loss = F.nll_loss(lp, ids[:, 1:][mn], reduction="sum")
        tot_loss += loss.item()
        tot_toks += int(mn.sum().item())
        batches.append((ids, msk))
        clean_logprobs.append(lp.half().cpu())  # store compactly on CPU
    return batches, clean_logprobs, tot_loss / tot_toks


@torch.no_grad()
def eval_splice_ce_and_kl(model, layer_idx, batches, clean_logprobs, mu_gpu, recon_fn):
    block = get_block(model, layer_idx)
    tot_loss, tot_kl, tot_toks = 0.0, 0.0, 0

    def hk(mod, inp, out):
        h0 = out[0] if isinstance(out, tuple) else out
        xc = h0.float() - mu_gpu
        xh = recon_fn(xc)
        hn = (mu_gpu + xh).to(h0.dtype)
        return (hn,) + out[1:] if isinstance(out, tuple) else hn

    hnd = block.register_forward_hook(hk)
    try:
        for (ids, msk), lp_clean_cpu in zip(batches, clean_logprobs):
            out = model(input_ids=ids, attention_mask=msk, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            mn = msk[:, 1:].bool()
            lp_rec = F.log_softmax(logits[mn], dim=-1)
            loss = F.nll_loss(lp_rec, ids[:, 1:][mn], reduction="sum")
            lp_cl = lp_clean_cpu.to(DEVICE).float()
            kl = (lp_cl.exp() * (lp_cl - lp_rec)).sum()
            tot_loss += loss.item()
            tot_kl += kl.item()
            tot_toks += int(mn.sum().item())
    finally:
        hnd.remove()
    return tot_loss / tot_toks, tot_kl / tot_toks


def compute_top50_importance_gpu(model, layer_idx, sae, val_batches, mu_gpu, v1_gpu, Q_gpu,
                                 transform_Mh=None, transform_Mmh=None, transform_scale=1.0,
                                 mode="bypass", V5_gpu=None, Q5_gpu=None):
    """
    Exact zero-ablation top-50 feature importance on held-out val sequences:
    Step 1: Attribution + activation-energy screening to pick 160 candidate features.
    Step 2: Exact zero-ablation CE increase for all 160 candidates on 32 val seqs (2 batches, fast on GPU!).
    """
    block = get_block(model, layer_idx)
    m = sae.m
    attr_sum = torch.zeros(m, device=DEVICE)
    act_sum = torch.zeros(m, device=DEVICE)
    fire_cnt = torch.zeros(m, device=DEVICE)
    tot_t = 0

    # Native decoder directions in R^d for attribution dot product
    W_dec = sae.W_dec.detach()  # [d_in, m]
    if mode == "standard":
        D_full = W_dec  # [d, m]
    elif mode == "bypass":
        D_full = Q_gpu @ W_dec  # [d, m]
    elif mode == "pc5":
        D_full = Q5_gpu @ W_dec
    elif mode == "transform":
        # decoder output in Y space is (z @ W_dec.T / scale) @ Mmh => in R^d is z @ ((Q @ Mmh.T @ W_dec) / scale).T
        D_full = Q_gpu @ (transform_Mmh.T @ W_dec) / transform_scale
    else:
        raise ValueError(mode)

    def encode_recon(xc):
        if mode == "standard":
            xh, z = sae(xc)
            return xh, z
        elif mode == "bypass":
            p1 = xc @ v1_gpu
            xh_y, z = sae(xc @ Q_gpu)
            return p1.unsqueeze(-1)*v1_gpu + xh_y @ Q_gpu.T, z
        elif mode == "pc5":
            xh_y, z = sae(xc @ Q5_gpu)
            return (xc @ V5_gpu) @ V5_gpu.T + xh_y @ Q5_gpu.T, z
        elif mode == "transform":
            p1 = xc @ v1_gpu
            zin = ((xc @ Q_gpu) @ transform_Mh) * transform_scale
            zh, z = sae(zin)
            yh = (zh / transform_scale) @ transform_Mmh
            return p1.unsqueeze(-1)*v1_gpu + yh @ Q_gpu.T, z

    # Step 1: Attribution over first 4 batches (64 seqs)
    for ids, msk in val_batches[:4]:
        sv = {}
        def hk(mod, inp, out):
            h0 = out[0] if isinstance(out, tuple) else out
            with torch.no_grad():
                xh, z = encode_recon(h0.float() - mu_gpu)
            h_rec = (mu_gpu + xh).to(h0.dtype).detach().requires_grad_(True)
            sv["h_rec"] = h_rec
            sv["z"] = z.detach()
            return (h_rec,) + out[1:] if isinstance(out, tuple) else h_rec

        hnd = block.register_forward_hook(hk)
        try:
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                out = model(input_ids=ids, attention_mask=msk, use_cache=False)
                mn = msk[:, 1:].bool()
                loss = F.cross_entropy(out.logits[:, :-1, :].float()[mn], ids[:, 1:][mn], reduction="sum")
                loss.backward()
            g = sv["h_rec"].grad.detach().float()[msk.bool()]
            z = sv["z"][msk.bool()]
            gd = g @ D_full  # [N, m]
            attr_sum += (gd.abs() * z).sum(dim=0)
            act_sum += z.sum(dim=0)
            fire_cnt += (z > 0).float().sum(dim=0)
            tot_t += z.shape[0]
        finally:
            hnd.remove()
            model.zero_grad(set_to_none=True)

    fire_rate = (fire_cnt / tot_t).cpu()
    alive = fire_rate > 1e-3
    n_alive = int(alive.sum().item())
    s_attr = (attr_sum / tot_t).cpu()
    s_en = (act_sum / tot_t).cpu()
    s_attr[~alive] = -1.0
    s_en[~alive] = -1.0
    c1 = torch.topk(s_attr, min(100, n_alive)).indices.tolist()
    c2 = torch.topk(s_en, min(100, n_alive)).indices.tolist()
    candidates = sorted(set(c1 + c2))

    # Step 2: Exact zero-ablation on first 2 batches (32 seqs)
    ab_batches = val_batches[:2]

    @torch.no_grad()
    def ce_ablate(fidx=None):
        tl, tt = 0.0, 0
        def hk(mod, inp, out):
            h0 = out[0] if isinstance(out, tuple) else out
            xh, z = encode_recon(h0.float() - mu_gpu)
            if fidx is not None:
                xh = xh - z[:, :, fidx].unsqueeze(-1) * D_full[:, fidx]
            hn = (mu_gpu + xh).to(h0.dtype)
            return (hn,) + out[1:] if isinstance(out, tuple) else hn
        hnd = block.register_forward_hook(hk)
        try:
            for ids, msk in ab_batches:
                out = model(input_ids=ids, attention_mask=msk, use_cache=False)
                mn = msk[:, 1:].bool()
                tl += F.cross_entropy(out.logits[:, :-1, :].float()[mn], ids[:, 1:][mn], reduction="sum").item()
                tt += int(mn.sum().item())
        finally:
            hnd.remove()
        return tl / tt

    base_ce = ce_ablate(None)
    imp = torch.full((m,), -1e9)
    for fi in candidates:
        imp[fi] = ce_ablate(fi) - base_ce
    top50 = torch.topk(imp, min(50, len(candidates))).indices.tolist()
    top100 = torch.topk(imp, min(100, len(candidates))).indices.tolist()

    # Return normalized native R^d decoder directions for cross-seed sharing!
    D_native_norm = F.normalize(D_full.cpu(), dim=0)
    return {"top50": top50, "top100": top100, "alive": alive, "D_native": D_native_norm}


def compute_cross_seed_sharing(infos):
    n = len(infos)
    t50, t100, dsh, mcos = [], [], [], []
    for s in range(n):
        Ds = infos[s]["D_native"]
        al = infos[s]["alive"]
        for t in range(n):
            if s == t: continue
            Dt = infos[t]["D_native"]
            mc = (Ds.T @ Dt).max(dim=1).values
            sh = (mc >= 0.7).float()
            t50.append(float(sh[infos[s]["top50"]].mean().item()))
            t100.append(float(sh[infos[s]["top100"]].mean().item()))
            dsh.append(float(sh[al].mean().item()))
            mcos.append(float(mc[al].mean().item()))
    return {
        "top50_share": float(np.mean(t50)),
        "top50_std": float(np.std(t50)),
        "top100_share": float(np.mean(t100)),
        "dict_share": float(np.mean(dsh)),
        "dict_std": float(np.std(dsh)),
        "mean_max_cos": float(np.mean(mcos)),
        "n_alive_mean": float(np.mean([int(x["alive"].sum()) for x in infos])),
    }


def run_model_benchmark(model_name, layer_idx, tr_texts, va_texts,
                        max_train_tokens=300000, steps=6000, seeds=(42, 137, 0),
                        run_huber=False):
    t0 = time.time()
    print(f"\n{'='*90}\nBENCHMARKING: {model_name} (layer {layer_idx}) | train_toks={max_train_tokens}, steps={steps}, seeds={seeds}\n{'='*90}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = tok.pad_token_id

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(DEVICE)
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)

    tr_seqs = tokenize_texts(tok, tr_texts, max_len=128)
    va_seqs = tokenize_texts(tok, va_texts, max_len=128)

    X_tr, pos_tr = collect_activations(model, layer_idx, tr_seqs, max_tokens=max_train_tokens, batch_size=32, pad_id=pad_id)
    X_va, pos_va = collect_activations(model, layer_idx, va_seqs, max_tokens=40000, batch_size=32, pad_id=pad_id)
    print(f"Collected X_tr={tuple(X_tr.shape)}, X_va={tuple(X_va.shape)}", flush=True)

    # STRICTLY TRAIN True MC-Fisher gradients (unsupervised KL-Hessian!)
    t_f = time.time()
    G_kl_tr = collect_mc_fisher_grads(model, layer_idx, tr_seqs, n_seqs=256, batch_size=8, pad_id=pad_id, mode="mc_kl", seed=2026)
    print(f"Collected True MC-Fisher train grads {tuple(G_kl_tr.shape)} in {time.time()-t_f:.1f}s", flush=True)

    # Precompute held-out val batches + clean CE + zero-content CE (keeping PC1 intact!)
    val_batches, clean_lps, ce_clean = precompute_val_batches_and_clean(model, va_seqs, n_seqs=128, batch_size=16, pad_id=pad_id)

    d = X_tr.shape[1]
    p = d - 1
    m = 4 * d
    mu = X_tr.double().mean(0)
    Xc_tr = X_tr.double() - mu
    n_pca = min(60000, len(Xc_tr))
    cov = (Xc_tr[:n_pca].T @ Xc_tr[:n_pca]) / n_pca
    evals, evecs = torch.linalg.eigh(cov)
    idx = torch.argsort(evals, descending=True)
    evals, evecs = evals[idx].clamp(min=0), evecs[:, idx]
    w1 = float((evals[0] / evals.sum()).item())

    v1 = evecs[:, 0]
    Q = evecs[:, 1:]  # [d, d-1]
    mu_f, v1_f, Q_f = mu.float(), v1.float(), Q.float()
    mu_g, v1_g, Q_g = mu_f.to(DEVICE), v1_f.to(DEVICE), Q_f.to(DEVICE)

    X_tr_c = Xc_tr.float()
    X_va_c = (X_va.double() - mu).float()
    Y_tr = (Xc_tr @ Q).float()
    Y_va = ((X_va.double() - mu) @ Q).float()

    # Zero-content baseline CE (reconstruct ONLY PC1 + mean, zero out all non-PC1 content)
    ce_zero_cont, kl_zero_cont = eval_splice_ce_and_kl(
        model, layer_idx, val_batches, clean_lps, mu_g,
        lambda xc: (xc @ v1_g).unsqueeze(-1) * v1_g)
    print(f"Geometry: d={d}, m={m}, w1={w1*100:.3f}%, Clean CE={ce_clean:.5f}, Zero-Content CE={ce_zero_cont:.5f} (dCE={ce_zero_cont-ce_clean:.5f})", flush=True)

    # Empirical TRAIN Gramians in R^{d-1}
    Sigma_p = (Y_tr[:n_pca].double().T @ Y_tr[:n_pca].double()) / n_pca
    G_kl_p = G_kl_tr.double() @ Q
    F_kl_p = (G_kl_p.T @ G_kl_p) / len(G_kl_p)

    # Non-PC1 geometry summary
    norms_va_p = Y_va.norm(dim=1)
    q99_va = torch.quantile(norms_va_p, 0.99)
    mask_top1 = norms_va_p >= q99_va
    mask_bot99 = ~mask_top1
    print(f"Non-PC1 val norms: med={norms_va_p.median():.2f}, p99/med={q99_va/norms_va_p.median():.2f}, max/med={norms_va_p.max()/norms_va_p.median():.2f}, top1% var share={(Y_va[mask_top1].pow(2).sum()/Y_va.pow(2).sum())*100:.1f}%", flush=True)

    model_res = {
        "model": model_name, "layer": layer_idx, "d": d, "m": m, "w1": w1,
        "ce_clean": ce_clean, "ce_zero_content": ce_zero_cont,
        "methods": {}
    }

    def eval_method_seeds(name, train_fn, mode="bypass", extra_eval_post=False,
                          transform_Mh=None, transform_Mmh=None, transform_scale=1.0,
                          V5_g=None, Q5_g=None):
        seed_metrics = []
        imp_infos = []
        post_metrics_by_tag = {}

        for s in seeds:
            sae = train_fn(s)
            # Evaluate reconstruction on held-out Y_va
            if mode == "standard":
                xh_va, z_va = encode_decode_batched(sae, X_va_c)
                yh_va = xh_va @ Q_f
                err_tot = X_va_c - xh_va
                fvu_tot = float((err_tot.pow(2).sum() / X_va_c.pow(2).sum()).item())
                recon_fn = lambda xc, s_=sae: s_(xc)[0]
            elif mode == "bypass":
                yh_va, z_va = encode_decode_batched(sae, Y_va)
                fvu_tot = float(((Y_va - yh_va).pow(2).sum() / X_va_c.pow(2).sum()).item())
                recon_fn = lambda xc, s_=sae: (xc @ v1_g).unsqueeze(-1)*v1_g + s_(xc @ Q_g)[0] @ Q_g.T
            elif mode == "pc5":
                Q5_f = evecs[:, 5:].float()
                Y5_va = ((X_va.double() - mu) @ evecs[:, 5:]).float()
                yh5_va, z_va = encode_decode_batched(sae, Y5_va)
                yh_va = torch.cat([Y_va[:, :4], yh5_va], dim=-1)
                fvu_tot = float(((Y_va - yh_va).pow(2).sum() / X_va_c.pow(2).sum()).item())
                recon_fn = lambda xc, s_=sae: (xc @ V5_g) @ V5_g.T + s_(xc @ Q5_g)[0] @ Q5_g.T
            elif mode == "transform":
                Z_va = (Y_va @ transform_Mh.cpu()) * transform_scale
                zh_va, z_va = encode_decode_batched(sae, Z_va)
                yh_va = (zh_va / transform_scale) @ transform_Mmh.cpu()
                fvu_tot = float(((Y_va - yh_va).pow(2).sum() / X_va_c.pow(2).sum()).item())
                Mh_g, Mmh_g, sc = transform_Mh.to(DEVICE), transform_Mmh.to(DEVICE), transform_scale
                recon_fn = lambda xc, s_=sae, Mh_=Mh_g, Mmh_=Mmh_g, sc_=sc: (
                    (xc @ v1_g).unsqueeze(-1)*v1_g + ((s_(((xc @ Q_g) @ Mh_) * sc_)[0] / sc_) @ Mmh_) @ Q_g.T)

            err_p = Y_va - yh_va
            fvu_cont = float((err_p.pow(2).sum() / Y_va.pow(2).sum()).item())
            fvu_top1 = float((err_p[mask_top1].pow(2).sum() / Y_va[mask_top1].pow(2).sum()).item())
            fvu_bot99 = float((err_p[mask_bot99].pow(2).sum() / Y_va[mask_bot99].pow(2).sum()).item())
            l0 = float((z_va > 0).float().sum(dim=-1).mean().item())

            bands = {}
            for bn, a, b in [("PC2_5",0,4), ("PC6_20",4,19), ("PC21_100",19,99), ("PC101_d",99,p)]:
                bands[bn] = float((err_p[:,a:b].pow(2).sum() / Y_va[:,a:b].pow(2).sum()).item())

            # Frame conditioning kappa(D D^T)
            W_d = sae.W_dec.detach().float()
            ddt_ev = torch.linalg.eigvalsh(W_d @ W_d.T).clamp(min=1e-8)
            frame_cond = float((ddt_ev.max() / ddt_ev.min()).item())

            ce_s, kl_s = eval_splice_ce_and_kl(model, layer_idx, val_batches, clean_lps, mu_g, recon_fn)
            dce = ce_s - ce_clean
            loss_rec = float(1.0 - dce / (ce_zero_cont - ce_clean))

            seed_metrics.append({
                "seed": s, "fvu_total": fvu_tot, "fvu_content": fvu_cont,
                "fvu_top1": fvu_top1, "fvu_bot99": fvu_bot99, "l0": l0,
                "dce": dce, "kl": kl_s, "loss_recovered": loss_rec,
                "bands": bands, "frame_cond": frame_cond,
            })

            # Cross-seed feature importance & native decoder directions
            imp = compute_top50_importance_gpu(
                model, layer_idx, sae, val_batches, mu_g, v1_g, Q_g,
                transform_Mh=(transform_Mh.to(DEVICE) if transform_Mh is not None else None),
                transform_Mmh=(transform_Mmh.to(DEVICE) if transform_Mmh is not None else None),
                transform_scale=transform_scale, mode=mode, V5_gpu=V5_g, Q5_gpu=Q5_g)
            imp_infos.append(imp)

            # Zero-retraining inference post-filters (fit on TRAIN, tested on HELD-OUT VAL!)
            if extra_eval_post:
                if mode == "bypass":
                    yh_tr, _ = encode_decode_batched(sae, Y_tr[:100000])
                elif mode == "transform":
                    Z_tr_sub = (Y_tr[:100000] @ transform_Mh.cpu()) * transform_scale
                    zh_tr, _ = encode_decode_batched(sae, Z_tr_sub)
                    yh_tr = (zh_tr / transform_scale) @ transform_Mmh.cpu()

                c_sc, W_ls, M_ls_bw_05, M_ls_bw_10, rdp_mats = fit_rdp_postfilters(Y_tr[:100000], yh_tr, alphas=(0.5, 1.0, 1.5), g_max=1.6)
                # Test scalar control + LinearLS control + RDP-W2 (a=0.5, 1.0, 1.5) + LS+RDP-W2 (a=0.5, 1.0)
                post_variants = [("ScalarGain", c_sc * torch.eye(p)), ("LinearLS", W_ls), ("LS_RDP_W2_a0.5", M_ls_bw_05), ("LS_RDP_W2_a1.0", M_ls_bw_10)] + [(f"RDP_W2_a{a:.1f}", M_a) for a, M_a in rdp_mats.items()]
                for ptag, P_mat in post_variants:
                    yh_p = yh_va @ P_mat.T
                    ep_p = Y_va - yh_p
                    fc_p = float((ep_p.pow(2).sum() / Y_va.pow(2).sum()).item())
                    P_g = P_mat.to(DEVICE)
                    if mode == "bypass":
                        rfn_p = lambda xc, s_=sae, Pg_=P_g: (xc @ v1_g).unsqueeze(-1)*v1_g + (s_(xc @ Q_g)[0] @ Pg_.T) @ Q_g.T
                    else:
                        Mh_g, Mmh_g, sc = transform_Mh.to(DEVICE), transform_Mmh.to(DEVICE), transform_scale
                        rfn_p = lambda xc, s_=sae, Mh_=Mh_g, Mmh_=Mmh_g, sc_=sc, Pg_=P_g: (
                            (xc @ v1_g).unsqueeze(-1)*v1_g + (((s_(((xc @ Q_g) @ Mh_) * sc_)[0] / sc_) @ Mmh_) @ Pg_.T) @ Q_g.T)
                    ce_p, kl_p = eval_splice_ce_and_kl(model, layer_idx, val_batches, clean_lps, mu_g, rfn_p)
                    dce_p = ce_p - ce_clean
                    lr_p = float(1.0 - dce_p / (ce_zero_cont - ce_clean))
                    post_metrics_by_tag.setdefault(ptag, []).append({
                        "seed": s, "fvu_content": fc_p, "dce": dce_p, "kl": kl_p, "loss_recovered": lr_p,
                        "scalar_c": c_sc if ptag == "ScalarGain" else None,
                    })

            del sae
            torch.cuda.empty_cache()

        sharing = compute_cross_seed_sharing(imp_infos)
        agg = {
            "fvu_content_mean": float(np.mean([x["fvu_content"] for x in seed_metrics])),
            "fvu_content_std": float(np.std([x["fvu_content"] for x in seed_metrics])),
            "fvu_total_mean": float(np.mean([x["fvu_total"] for x in seed_metrics])),
            "fvu_top1_mean": float(np.mean([x["fvu_top1"] for x in seed_metrics])),
            "fvu_bot99_mean": float(np.mean([x["fvu_bot99"] for x in seed_metrics])),
            "l0_mean": float(np.mean([x["l0"] for x in seed_metrics])),
            "dce_mean": float(np.mean([x["dce"] for x in seed_metrics])),
            "dce_std": float(np.std([x["dce"] for x in seed_metrics])),
            "kl_mean": float(np.mean([x["kl"] for x in seed_metrics])),
            "kl_std": float(np.std([x["kl"] for x in seed_metrics])),
            "loss_recovered_mean": float(np.mean([x["loss_recovered"] for x in seed_metrics])),
            "frame_cond_mean": float(np.mean([x["frame_cond"] for x in seed_metrics])),
            "bands_mean": {k: float(np.mean([x["bands"][k] for x in seed_metrics])) for k in seed_metrics[0]["bands"]},
            "sharing": sharing,
            "seeds": seed_metrics,
        }
        print(f"  [{name:32s}] dCE={agg['dce_mean']:.5f}±{agg['dce_std']:.5f} | KL={agg['kl_mean']:.5f} | "
              f"ContFVU={agg['fvu_content_mean']:.4f}±{agg['fvu_content_std']:.4f} | "
              f"Top50Sh={sharing['top50_share']*100:5.1f}% | DictSh={sharing['dict_share']*100:5.1f}% | "
              f"L0={agg['l0_mean']:.1f} | k(DDt)={agg['frame_cond_mean']:.1f}", flush=True)
        model_res["methods"][name] = agg

        for ptag, plist in post_metrics_by_tag.items():
            pagg = {
                "fvu_content_mean": float(np.mean([x["fvu_content"] for x in plist])),
                "dce_mean": float(np.mean([x["dce"] for x in plist])),
                "dce_std": float(np.std([x["dce"] for x in plist])),
                "kl_mean": float(np.mean([x["kl"] for x in plist])),
                "loss_recovered_mean": float(np.mean([x["loss_recovered"] for x in plist])),
                "seeds": plist,
            }
            pname = f"{name} + {ptag}"
            print(f"    -> [{pname:38s}] dCE={pagg['dce_mean']:.5f}±{pagg['dce_std']:.5f} | KL={pagg['kl_mean']:.5f} | ContFVU={pagg['fvu_content_mean']:.4f}", flush=True)
            model_res["methods"][pname] = pagg

    # 1. Standard TopK (64+0)
    eval_method_seeds("1_Standard_64", lambda s: train_sae_gpu(X_tr_c, m, 64, seed=s, steps=steps), mode="standard")

    # 2. PC1-Bypass (63+1) [Baseline] + Post-filters
    eval_method_seeds("2_PC1_Bypass_63p1", lambda s: train_sae_gpu(Y_tr, m, 63, seed=s, steps=steps), mode="bypass", extra_eval_post=True)

    # 3. PC5-Bypass (59+5)
    V5_g, Q5_g = evecs[:, :5].float().to(DEVICE), evecs[:, 5:].float().to(DEVICE)
    Y5_tr = (Xc_tr @ evecs[:, 5:]).float()
    eval_method_seeds("3_PC5_Bypass_59p5", lambda s: train_sae_gpu(Y5_tr, m, 59, seed=s, steps=steps), mode="pc5", V5_g=V5_g, Q5_g=Q5_g)

    # 4. ZCA Whitening (Kubo-Ando t=0) after PC1-Bypass
    _, Mh0, Mmh0 = build_kubo_ando_metric(Sigma_p, F_kl_p, t=0.0, alpha_rel=2e-2, beta_rel=5e-2)
    Z0_tr = Y_tr @ Mh0
    sc0 = float(Y_tr[:20000].norm(dim=1).mean() / Z0_tr[:20000].norm(dim=1).mean())
    eval_method_seeds("4_Bypass_ZCA_t0", lambda s: train_sae_gpu(Z0_tr * sc0, m, 63, seed=s, steps=steps),
                      mode="transform", transform_Mh=Mh0, transform_Mmh=Mmh0, transform_scale=sc0)

    # 5. Kubo-Ando Polar-Balanced (t=0.5, True MC-Fisher)
    _, Mh5, Mmh5 = build_kubo_ando_metric(Sigma_p, F_kl_p, t=0.5, alpha_rel=2e-2, beta_rel=5e-2)
    Z5_tr = Y_tr @ Mh5
    sc5 = float(Y_tr[:20000].norm(dim=1).mean() / Z5_tr[:20000].norm(dim=1).mean())
    eval_method_seeds("5_Bypass_KuboAndo_t0.5_MCF", lambda s: train_sae_gpu(Z5_tr * sc5, m, 63, seed=s, steps=steps),
                      mode="transform", extra_eval_post=True, transform_Mh=Mh5, transform_Mmh=Mmh5, transform_scale=sc5)

    # 6. Kubo-Ando Geodesic (t=0.75, True MC-Fisher)
    _, Mh75, Mmh75 = build_kubo_ando_metric(Sigma_p, F_kl_p, t=0.75, alpha_rel=2e-2, beta_rel=5e-2)
    Z75_tr = Y_tr @ Mh75
    sc75 = float(Y_tr[:20000].norm(dim=1).mean() / Z75_tr[:20000].norm(dim=1).mean())
    eval_method_seeds("6_Bypass_KuboAndo_t0.75_MCF", lambda s: train_sae_gpu(Z75_tr * sc75, m, 63, seed=s, steps=steps),
                      mode="transform", extra_eval_post=True, transform_Mh=Mh75, transform_Mmh=Mmh75, transform_scale=sc75)

    # 7. Pure MC-Fisher Transform (t=1.0)
    _, Mh1, Mmh1 = build_kubo_ando_metric(Sigma_p, F_kl_p, t=1.0, alpha_rel=2e-2, beta_rel=5e-2)
    Z1_tr = Y_tr @ Mh1
    sc1 = float(Y_tr[:20000].norm(dim=1).mean() / Z1_tr[:20000].norm(dim=1).mean())
    eval_method_seeds("7_Bypass_MCFisher_t1.0", lambda s: train_sae_gpu(Z1_tr * sc1, m, 63, seed=s, steps=steps),
                      mode="transform", extra_eval_post=True, transform_Mh=Mh1, transform_Mmh=Mmh1, transform_scale=sc1)

    # 8. Benedetto-Fickus UNTF Frame Potential (gradient-free!) & Weighted-UNTF (native space, no inversion!)
    eval_method_seeds("8a_Bypass_UNTF_g1.0", lambda s: train_sae_gpu(Y_tr, m, 63, seed=s, steps=steps, fp_gamma=1.0),
                      mode="bypass", extra_eval_post=True)
    eval_method_seeds("8b_Bypass_UNTF_g3.0", lambda s: train_sae_gpu(Y_tr, m, 63, seed=s, steps=steps, fp_gamma=3.0),
                      mode="bypass", extra_eval_post=True)
    M_wfp, _, _ = build_kubo_ando_metric(Sigma_p, F_kl_p, t=0.75, alpha_rel=2e-2, beta_rel=5e-2)
    eval_method_seeds("8c_Bypass_WeightedUNTF_KA0.75", lambda s: train_sae_gpu(Y_tr, m, 63, seed=s, steps=steps, fp_gamma=1.5, fp_target_mat=M_wfp),
                      mode="bypass", extra_eval_post=True)

    # 9. Composed: Kubo-Ando (t=0.75, MC-Fisher) + UNTF Frame Potential (+ RDP-W2 post-filter!)
    eval_method_seeds("9_Bypass_KA0.75_UNTF", lambda s: train_sae_gpu(Z75_tr * sc75, m, 63, seed=s, steps=steps, fp_gamma=1.0),
                      mode="transform", extra_eval_post=True, transform_Mh=Mh75, transform_Mmh=Mmh75, transform_scale=sc75)

    # 10. Robust Huber-IRLS (on heavy-tailed models!)
    if run_huber:
        eval_method_seeds("10_Bypass_Huber_d3.0", lambda s: train_sae_gpu(Y_tr, m, 63, seed=s, steps=steps, huber_delta_mult=3.0),
                          mode="bypass", extra_eval_post=True)

    del model, X_tr, X_va, Y_tr, Y_va, G_kl_tr
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Finished {model_name} in {time.time()-t0:.1f}s", flush=True)
    return model_res


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="gpt2,pythia160m,qwen25_1.5b")
    args = parser.parse_args()
    req = [x.strip() for x in args.models.split(",") if x.strip()]

    t_start = time.time()
    tr_texts, va_texts = load_wikitext_splits(n_train=25000, n_val=600)
    all_res = {}

    if "gpt2" in req:
        all_res["gpt2_L6"] = run_model_benchmark("gpt2", 6, tr_texts, va_texts, max_train_tokens=350000, steps=6000, seeds=(42, 137, 0), run_huber=False)

    if "pythia160m" in req:
        all_res["pythia160m_L6"] = run_model_benchmark("EleutherAI/pythia-160m", 6, tr_texts, va_texts, max_train_tokens=350000, steps=6000, seeds=(42, 137, 0), run_huber=True)

    if "qwen25_1.5b" in req:
        all_res["qwen25_1.5b_L14"] = run_model_benchmark("Qwen/Qwen2.5-1.5B", 14, tr_texts, va_texts, max_train_tokens=250000, steps=5000, seeds=(42, 137, 0), run_huber=True)

    if "pythia1.4b" in req:
        all_res["pythia1.4b_L12"] = run_model_benchmark("EleutherAI/pythia-1.4b", 12, tr_texts, va_texts, max_train_tokens=250000, steps=5000, seeds=(42, 137, 0), run_huber=False)

    print(f"\nALL BENCHMARKS FINISHED IN {time.time()-t_start:.1f}s", flush=True)
    print("JSON_RESULT_START")
    print(json.dumps(all_res))
    print("JSON_RESULT_END")


if __name__ == "__main__":
    main()
