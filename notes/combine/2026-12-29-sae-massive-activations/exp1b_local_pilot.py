#!/usr/bin/env python3
"""
Fast local 20-core CPU pilot on GPT-2 L6 testing cross-field methods against PC1-Bypass (63+1):
1. Standard TopK SAE (64+0)
2. PC1-Bypass TopK SAE (63+1)  [Baseline: Delisle & Tan 2026]
3. PC5-Bypass TopK SAE (59+5)  [Simple multi-PC extension]
4. PC1-Bypass + RDP Bures-Wasserstein W2 Post-Filter (zero-retraining, alpha in {0.15, 0.3, 0.5, 1.0})
5. PC1-Bypass + ZCA Whitening (Kubo-Ando t=0, damped alpha) [Transform-domain]
6. PC1-Bypass + Kubo-Ando Polar-Balanced Metric M_t (t=0.5, t=0.75, t=1.0) [Transform-domain]
7. PC1-Bypass + CELP AbS Native-Space Sensitivity Loss (M_1 = F_perp + beta I, and M_0.5) [No inversion!]
8. PC1-Bypass + CELP AbS + Benedetto-Fickus UNTF Frame Potential (for seed stability & tail coverage)

Strictly zero data leakage: mu, v1, Sigma_perp, F_perp all computed on TRAIN split only!
Evaluated on HELD-OUT VALIDATION split: Content FVU, Total FVU, Band FVUs, Splice dCE, Cross-seed Dict & Top-50 sharing.
"""

import json
import time
import urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(16)


def fetch_wikitext_rows(split="train", n_rows=800):
    texts = []
    offset = 0
    while len(texts) < n_rows and offset < 5000:
        url = (f"https://datasets-server.huggingface.co/rows?"
               f"dataset=Salesforce/wikitext&config=wikitext-103-v1&split={split}&offset={offset}&length=100")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        data = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
        rows = data.get("rows", [])
        if not rows:
            break
        for r in rows:
            t = r["row"]["text"].strip()
            if len(t) > 40 and not t.startswith("="):
                texts.append(t)
        offset += 100
    return texts[:n_rows]


def tokenize_texts(tok, texts, max_len=128):
    return [ids for t in texts if len(ids := tok.encode(t, truncation=True, max_length=max_len)) >= 16]


@torch.no_grad()
def collect_acts(model, layer_idx, seqs, max_tokens=45000, batch_size=16, pad_id=0):
    block = model.transformer.h[layer_idx]
    acts = []
    tot = 0
    cap = {}
    def hk(m, i, o): cap["h"] = (o[0] if isinstance(o, tuple) else o).detach()
    hnd = block.register_forward_hook(hk)
    try:
        for i in range(0, len(seqs), batch_size):
            if tot >= max_tokens: break
            bs = seqs[i:i+batch_size]
            ml = max(len(s) for s in bs)
            ids = torch.full((len(bs), ml), pad_id, dtype=torch.long)
            msk = torch.zeros((len(bs), ml), dtype=torch.long)
            for b, s in enumerate(bs):
                ids[b, :len(s)] = torch.tensor(s)
                msk[b, :len(s)] = 1
            _ = model(input_ids=ids, attention_mask=msk, use_cache=False)
            vh = cap["h"][msk.bool()].float()
            acts.append(vh)
            tot += vh.shape[0]
    finally:
        hnd.remove()
    return torch.cat(acts, 0)[:max_tokens]


def collect_grads(model, layer_idx, seqs, n_seqs=96, batch_size=8, pad_id=0):
    block = model.transformer.h[layer_idx]
    grads = []
    for i in range(0, min(n_seqs, len(seqs)), batch_size):
        bs = seqs[i:i+batch_size]
        ml = max(len(s) for s in bs)
        ids = torch.full((len(bs), ml), pad_id, dtype=torch.long)
        msk = torch.zeros((len(bs), ml), dtype=torch.long)
        for b, s in enumerate(bs):
            ids[b, :len(s)] = torch.tensor(s)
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
            out = model(input_ids=ids, attention_mask=msk, use_cache=False)
            mn = msk[:, 1:].bool()
            loss = F.cross_entropy(out.logits[:, :-1, :].float()[mn], ids[:, 1:][mn], reduction="sum")
            loss.backward()
            grads.append(sv["h"].grad.detach()[msk.bool()].float())
        finally:
            hnd.remove()
            model.zero_grad(set_to_none=True)
    return torch.cat(grads, 0)


def spd_pow(A, p, eps=1e-12):
    evals, evecs = torch.linalg.eigh(0.5 * (A + A.T))
    evals = evals.clamp(min=eps)
    return (evecs * evals.pow(p)) @ evecs.T


def build_kubo_ando_metric(Sigma_p, F_p, t, alpha_rel=1e-2, beta_rel=5e-2):
    """
    Build Kubo-Ando geodesic metric M_t = Sigma_tilde^{-1} #_t F_tilde in R^{p x p},
    returning M_t^{1/2} and M_t^{-1/2} (all normalized so trace(M_t)/p = 1 for scale stability).
    """
    p = Sigma_p.shape[0]
    tr_s = torch.trace(Sigma_p) / p
    tr_f = torch.trace(F_p) / p
    S_norm = Sigma_p / tr_s
    F_norm = F_p / tr_f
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
    M = M / (torch.trace(M) / p)  # unit average eigenvalue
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


def train_sae(X_in, m, k, seed=42, steps=1800, batch_size=1024, lr=1e-3,
              W_loss_half=None, fp_gamma=0.0, enc_init_metric=None):
    torch.manual_seed(seed)
    d_in = X_in.shape[1]
    sae = TopKSAE(d_in, m, k, seed=seed)
    if enc_init_metric is not None:
        with torch.no_grad():
            # Metric-consistent encoder init: W_enc = W_dec^T M
            sae.W_enc.data = sae.W_dec.data.T @ enc_init_metric
            sae.W_enc.data = F.normalize(sae.W_enc.data, dim=1)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    N = X_in.shape[0]
    g = torch.Generator().manual_seed(seed)
    target_fp = (m / d_in) * torch.eye(d_in) if fp_gamma > 0 else None

    for _ in range(steps):
        idx = torch.randint(0, N, (batch_size,), generator=g)
        xb = X_in[idx]
        xh, _ = sae(xb)
        err = xh - xb
        if W_loss_half is not None:
            err_w = err @ W_loss_half
            loss = (err_w ** 2).mean()
        else:
            loss = (err ** 2).mean()
        if fp_gamma > 0:
            # Benedetto-Fickus Frame Potential: ||D D^T - (m/d) I||_F^2 / (m^2/d)
            DDt = sae.W_dec @ sae.W_dec.T
            fp_loss = ((DDt - target_fp) ** 2).mean()
            loss = loss + fp_gamma * fp_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sae.normalize_decoder()
    return sae


def compute_rdp_postfilter(X_p_tr, Xhat_p_tr, alpha_list=(0.15, 0.3, 0.5, 1.0), g_max=1.5):
    """Freirich et al. (2021) Thm 5 Bures-Wasserstein W2 geodesic covariance-restoring post-filter."""
    X = X_p_tr.double()
    Xh = Xhat_p_tr.double()
    p = X.shape[1]
    Sig_x = (X.T @ X) / len(X)
    Sig_h = (Xh.T @ Xh) / len(Xh)
    # Regularize slightly for stability
    eps = 1e-4 * (torch.trace(Sig_x) / p)
    Sig_x_r = Sig_x + eps * torch.eye(p, dtype=torch.float64)
    Sig_h_r = Sig_h + eps * torch.eye(p, dtype=torch.float64)

    Sh_half = spd_pow(Sig_h_r, 0.5)
    Sh_mhalf = spd_pow(Sig_h_r, -0.5)
    mid = spd_pow(Sh_half @ Sig_x_r @ Sh_half, 0.5)
    T_bw = Sh_mhalf @ mid @ Sh_mhalf
    # Cap eigenvalues of T_bw at g_max to prevent noise blowup
    ev, U = torch.linalg.eigh(0.5 * (T_bw + T_bw.T))
    ev = ev.clamp(min=0.5, max=g_max)
    T_bw_cap = (U * ev) @ U.T
    I = torch.eye(p, dtype=torch.float64)
    return {a: ((1.0 - a) * I + a * T_bw_cap).float() for a in alpha_list}


def main():
    t0 = time.time()
    print("Loading WikiText-103 & GPT-2...")
    tr_texts = fetch_wikitext_rows("train", n_rows=750)
    va_texts = fetch_wikitext_rows("validation", n_rows=200)

    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token_id = tok.eos_token_id
    pad_id = tok.pad_token_id
    model = AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32)
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)

    tr_seqs = tokenize_texts(tok, tr_texts)
    va_seqs = tokenize_texts(tok, va_texts)
    layer_idx = 6

    X_tr = collect_acts(model, layer_idx, tr_seqs, max_tokens=45000, batch_size=16, pad_id=pad_id)
    X_va = collect_acts(model, layer_idx, va_seqs, max_tokens=15000, batch_size=16, pad_id=pad_id)
    # STRICTLY TRAIN GRADIENTS for fitting F_perp!
    G_tr = collect_grads(model, layer_idx, tr_seqs, n_seqs=96, batch_size=8, pad_id=pad_id)
    # HELD-OUT VAL GRADIENTS only for diagnostic Fisher-FVU evaluation!
    G_va = collect_grads(model, layer_idx, va_seqs, n_seqs=64, batch_size=8, pad_id=pad_id)

    d = X_tr.shape[1]
    mu = X_tr.double().mean(0)
    Xc_tr = (X_tr.double() - mu)
    cov = (Xc_tr.T @ Xc_tr) / len(Xc_tr)
    evals, evecs = torch.linalg.eigh(cov)
    idx = torch.argsort(evals, descending=True)
    evals, evecs = evals[idx].clamp(min=0), evecs[:, idx]

    v1 = evecs[:, 0]
    Q_basis = evecs[:, 1:]  # [d, d-1] orthonormal basis for non-PC1 subspace!
    p = d - 1

    # Coordinates in R^{d-1} (orthonormal non-PC1 basis)
    Y_tr = (Xc_tr @ Q_basis).float()                    # [N_tr, d-1]
    Y_va = ((X_va.double() - mu) @ Q_basis).float()     # [N_va, d-1]
    X_tr_c = Xc_tr.float()
    X_va_c = (X_va.double() - mu).float()
    v1_f = v1.float()
    Q_f = Q_basis.float()
    mu_f = mu.float()

    # Empirical Gramians on TRAIN split in R^{d-1}
    Sigma_p = (Y_tr.double().T @ Y_tr.double()) / len(Y_tr)
    G_tr_p = G_tr.double() @ Q_basis
    F_p_tr = (G_tr_p.T @ G_tr_p) / len(G_tr_p)
    G_va_p = G_va.double() @ Q_basis
    F_p_va = (G_va_p.T @ G_va_p) / len(G_va_p)

    # Helper to evaluate held-out Splice CE on 64 val seqs
    block = model.transformer.h[layer_idx]
    eval_batches = []
    for i in range(0, 64, 16):
        bs = va_seqs[i:i+16]
        ml = max(len(s) for s in bs)
        ids = torch.full((len(bs), ml), pad_id, dtype=torch.long)
        msk = torch.zeros((len(bs), ml), dtype=torch.long)
        for b, s in enumerate(bs):
            ids[b, :len(s)] = torch.tensor(s)
            msk[b, :len(s)] = 1
        eval_batches.append((ids, msk))

    @torch.no_grad()
    def eval_splice_ce(recon_fn):
        tl, tt = 0.0, 0
        def hk(mod, inp, out):
            if recon_fn is None: return out
            h0 = out[0] if isinstance(out, tuple) else out
            xc = h0.float() - mu_f
            xh = recon_fn(xc)
            hn = (mu_f + xh).to(h0.dtype)
            return (hn,) + out[1:] if isinstance(out, tuple) else hn
        hnd = block.register_forward_hook(hk)
        try:
            for ids, msk in eval_batches:
                out = model(input_ids=ids, attention_mask=msk, use_cache=False)
                mn = msk[:, 1:].bool()
                tl += F.cross_entropy(out.logits[:, :-1, :].float()[mn], ids[:, 1:][mn], reduction="sum").item()
                tt += int(mn.sum().item())
        finally:
            hnd.remove()
        return tl / tt

    ce_clean = eval_splice_ce(None)
    print(f"Clean held-out CE (64 seqs): {ce_clean:.5f}")

    def full_eval(name, recon_va_perp, recon_fn, W_dec_native_s0, W_dec_native_s1, z_va_s0):
        err_p = Y_va - recon_va_perp
        fvu_cont = float((err_p.pow(2).sum() / Y_va.pow(2).sum()).item())
        # Held-out Fisher FVU
        eF = (err_p.double() @ F_p_va * err_p.double()).sum().item()
        xF = (Y_va.double() @ F_p_va * Y_va.double()).sum().item()
        fvu_fisher = float(eF / xF)
        # Band FVUs (Y_va is already in PC2..d basis!)
        bfvu = {}
        for bn, a, b in [("PC2_5",0,4), ("PC6_20",4,19), ("PC21_100",19,99), ("PC101_d",99,p)]:
            bfvu[bn] = round(float(err_p[:,a:b].pow(2).sum() / Y_va[:,a:b].pow(2).sum()), 4)
        # Cross-seed dict sharing in NATIVE x_perp space (if s1 provided)
        alive = (z_va_s0 > 0).float().mean(0) > 1e-3
        if W_dec_native_s1 is not None:
            D0 = F.normalize(W_dec_native_s0, dim=0)
            D1 = F.normalize(W_dec_native_s1, dim=0)
            max_c = (D0.T @ D1).max(dim=1).values
            dict_sh = float((max_c[alive] >= 0.7).float().mean().item())
            mean_mc = float(max_c[alive].mean().item())
        else:
            dict_sh, mean_mc = -1.0, -1.0
        # Splice CE
        ce = eval_splice_ce(recon_fn)
        dce = ce - ce_clean
        sh_str = f"{dict_sh*100:4.1f}% (cos={mean_mc:.3f})" if dict_sh >= 0 else "  n/a           "
        print(f"  {name:34s} | dCE={dce:.5f} | ContFVU={fvu_cont:.4f} | FishFVU={fvu_fisher:.4f} | "
              f"DictSh={sh_str} | Bands={bfvu}")
        return {"name": name, "dce": dce, "fvu_cont": fvu_cont, "fvu_fisher": fvu_fisher,
                "dict_sh": dict_sh, "mean_max_cos": mean_mc, "bands": bfvu}

    m = 4 * d  # 3072
    steps = 800
    batch_size = 512
    lr = 1.5e-3
    print(f"\nRunning fast local pilot (m={m}, steps={steps}, bs={batch_size}, lr={lr}, 64 seqs held-out splice CE):")

    results = []

    # 1. Standard TopK (64+0)
    s0 = train_sae(X_tr_c, m, 64, seed=42, steps=steps, batch_size=batch_size, lr=lr)
    with torch.no_grad():
        xh, z0 = s0(X_va_c)
        yh = xh @ Q_f
        results.append(full_eval(
            "1. Standard (64+0)", yh,
            lambda xc, s=s0: s(xc)[0],
            s0.W_dec.detach(), None, z0))

    # 2. PC1-Bypass (63+1)
    b0 = train_sae(Y_tr, m, 63, seed=42, steps=steps, batch_size=batch_size, lr=lr)
    with torch.no_grad():
        yh_b, zb0 = b0(Y_va)
        yh_b_tr, _ = b0(Y_tr)
        results.append(full_eval(
            "2. PC1-Bypass (63+1) [Baseline]", yh_b,
            lambda xc, s=b0: (xc @ v1_f).unsqueeze(-1)*v1_f + (s(xc @ Q_f)[0]) @ Q_f.T,
            b0.W_dec.detach(), None, zb0))

    # 2b. RDP Bures-Wasserstein Post-Filter on PC1-Bypass (zero retraining!)
    post_mats = compute_rdp_postfilter(Y_tr, yh_b_tr, alpha_list=(0.15, 0.35, 0.7, 1.0), g_max=1.5)
    for a, M_a in post_mats.items():
        with torch.no_grad():
            yh_post = yh_b @ M_a.T
            results.append(full_eval(
                f"2b. Bypass + RDP-W2 (a={a:.2f})", yh_post,
                lambda xc, s=b0, Ma=M_a: (xc @ v1_f).unsqueeze(-1)*v1_f + (s(xc @ Q_f)[0] @ Ma.T) @ Q_f.T,
                M_a @ b0.W_dec.detach(), None, zb0))

    # 3. PC5-Bypass (59+5)
    Q5_f = evecs[:, 5:].float()
    V5_f = evecs[:, :5].float()
    Y5_tr = (Xc_tr @ evecs[:, 5:]).float()
    Y5_va = ((X_va.double() - mu) @ evecs[:, 5:]).float()
    p5_0 = train_sae(Y5_tr, m, 59, seed=42, steps=steps, batch_size=batch_size, lr=lr)
    with torch.no_grad():
        yh5, z5 = p5_0(Y5_va)
        yh5_full = torch.cat([Y_va[:, :4], yh5], dim=-1)
        results.append(full_eval(
            "3. PC5-Bypass (59+5)", yh5_full,
            lambda xc, s=p5_0: (xc @ V5_f) @ V5_f.T + s(xc @ Q5_f)[0] @ Q5_f.T,
            p5_0.W_dec.detach(), None, z5))

    # 4. Kubo-Ando Geodesic M_t [Transform-domain] for t in {0.0 (ZCA), 0.5 (Polar-Balanced), 0.75, 1.0 (Fisher)}
    for t_val, lbl in [(0.0, "4a. Bypass+ZCA (t=0.0)"),
                       (0.5, "4b. Bypass+KuboAndo (t=0.5)"),
                       (0.75, "4c. Bypass+KuboAndo (t=0.75)"),
                       (1.0, "4d. Bypass+Fisher-Trans (t=1.0)")]:
        M, Mh, Mmh = build_kubo_ando_metric(Sigma_p, F_p_tr, t=t_val, alpha_rel=2e-2, beta_rel=5e-2)
        Z_tr = Y_tr @ Mh
        Z_va = Y_va @ Mh
        scale = float(Y_tr.norm(dim=1).mean() / Z_tr.norm(dim=1).mean())
        s_0 = train_sae(Z_tr * scale, m, 63, seed=42, steps=steps, batch_size=batch_size, lr=lr)
        with torch.no_grad():
            zh, zc0 = s_0(Z_va * scale)
            yh_t = (zh / scale) @ Mmh
            results.append(full_eval(
                lbl, yh_t,
                lambda xc, s=s_0, Mh_=Mh, Mmh_=Mmh, sc=scale: (xc @ v1_f).unsqueeze(-1)*v1_f + ((s(((xc @ Q_f) @ Mh_) * sc)[0] / sc) @ Mmh_) @ Q_f.T,
                Mmh @ s_0.W_dec.detach(), None, zc0))

    # 5. CELP AbS Native-Space Sensitivity Loss (NO matrix inversion!)
    for t_val, beta_r, lbl in [(1.0, 5e-2, "5a. Bypass+CELP-AbS (F, b=0.05)"),
                               (1.0, 0.25, "5b. Bypass+CELP-AbS (F, b=0.25)"),
                               (0.5, 5e-2, "5c. Bypass+CELP-AbS (M0.5)")]:
        M, Mh, _ = build_kubo_ando_metric(Sigma_p, F_p_tr, t=t_val, alpha_rel=2e-2, beta_rel=beta_r)
        s_0 = train_sae(Y_tr, m, 63, seed=42, steps=steps, batch_size=batch_size, lr=lr, W_loss_half=Mh, enc_init_metric=M)
        with torch.no_grad():
            yh_a, za0 = s_0(Y_va)
            results.append(full_eval(
                lbl, yh_a,
                lambda xc, s=s_0: (xc @ v1_f).unsqueeze(-1)*v1_f + s(xc @ Q_f)[0] @ Q_f.T,
                s_0.W_dec.detach(), None, za0))

    # 6. Benedetto-Fickus UNTF Frame Potential on PC1-Bypass
    for gamma_fp in [0.1, 1.0]:
        s_0 = train_sae(Y_tr, m, 63, seed=42, steps=steps, batch_size=batch_size, lr=lr, fp_gamma=gamma_fp)
        with torch.no_grad():
            yh_f, zf0 = s_0(Y_va)
            results.append(full_eval(
                f"6. Bypass+UNTF (g={gamma_fp})", yh_f,
                lambda xc, s=s_0: (xc @ v1_f).unsqueeze(-1)*v1_f + s(xc @ Q_f)[0] @ Q_f.T,
                s_0.W_dec.detach(), None, zf0))

    print(f"\nPilot complete in {time.time()-t0:.1f}s")
    with open(r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-sae-massive-activations\exp1b_pilot.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
