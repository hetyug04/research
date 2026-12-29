#!/usr/bin/env python3
"""
Fast 20-core local CPU diagnostic on real frozen LLM activations (GPT-2 L6 & Pythia-160M L6)
using real WikiText-103 text fetched via HuggingFace datasets-server API.
Measures:
1. Activation geometry before and after PC1 removal (spectrum, effective rank, norm heavy tails,
   position-0 vs non-pos0, coordinate kurtosis, outlier subspace rank).
2. Downstream LM CE gradient / Fisher sensitivity geometry vs MSE variance across PC bands.
3. Fast 2-seed Standard vs PC1-Bypass TopK SAE (64+0, 63+1, 64+1) dissection:
   - Content FVU overall, by PC band, by token norm quantile, by position
   - PC1 leakage, linear predictability / shrinkage of residual error
   - Exact LM splice cost (Delta CE) decomposed by PC band and position
   - Cross-seed feature sharing (top-50, dict) & profile of unmatched features in PC1-Bypass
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
DEVICE = torch.device("cpu")


def fetch_wikitext_rows(split="train", n_rows=1200):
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


def get_block(model, layer_idx):
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h[layer_idx]
    elif hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers[layer_idx]
    raise ValueError(type(model))


def tokenize_texts(tok, texts, max_len=128):
    seqs = []
    for t in texts:
        ids = tok.encode(t, truncation=True, max_length=max_len)
        if len(ids) >= 16:
            seqs.append(ids)
    return seqs


@torch.no_grad()
def collect_acts(model, layer_idx, seqs, max_tokens=50000, batch_size=16, pad_id=0):
    block = get_block(model, layer_idx)
    acts, poss = [], []
    tot = 0
    cap = {}
    def hk(m, i, o):
        cap["h"] = (o[0] if isinstance(o, tuple) else o).detach()
    hnd = block.register_forward_hook(hk)
    try:
        for i in range(0, len(seqs), batch_size):
            if tot >= max_tokens:
                break
            bs = seqs[i:i+batch_size]
            ml = max(len(s) for s in bs)
            ids = torch.full((len(bs), ml), pad_id, dtype=torch.long)
            msk = torch.zeros((len(bs), ml), dtype=torch.long)
            for b, s in enumerate(bs):
                ids[b, :len(s)] = torch.tensor(s)
                msk[b, :len(s)] = 1
            _ = model(input_ids=ids, attention_mask=msk, use_cache=False)
            h = cap["h"]
            B, L, d = h.shape
            pg = torch.arange(L).unsqueeze(0).expand(B, L)
            mb = msk.bool()
            vh = h[mb].float()
            acts.append(vh)
            poss.append(pg[mb])
            tot += vh.shape[0]
    finally:
        hnd.remove()
    return torch.cat(acts, 0)[:max_tokens], torch.cat(poss, 0)[:max_tokens]


def collect_grads(model, layer_idx, seqs, n_seqs=48, batch_size=8, pad_id=0):
    block = get_block(model, layer_idx)
    acts, grads, poss = [], [], []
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
            logits = out.logits[:, :-1, :].float()
            targets = ids[:, 1:]
            mn = msk[:, 1:].bool()
            loss = F.cross_entropy(logits[mn], targets[mn], reduction="sum")
            loss.backward()
            h = sv["h"].detach()
            g = sv["h"].grad.detach()
            B, L, d = h.shape
            pg = torch.arange(L).unsqueeze(0).expand(B, L)
            mb = msk.bool()
            acts.append(h[mb].float())
            grads.append(g[mb].float())
            poss.append(pg[mb])
        finally:
            hnd.remove()
            model.zero_grad(set_to_none=True)
    return torch.cat(acts, 0), torch.cat(grads, 0), torch.cat(poss, 0)


class TopKSAE(nn.Module):
    def __init__(self, d, m, k, seed=42):
        super().__init__()
        self.d, self.m, self.k = d, m, k
        g = torch.Generator().manual_seed(seed)
        W_dec = F.normalize(torch.randn(d, m, generator=g), dim=0)
        self.W_dec = nn.Parameter(W_dec)
        self.W_enc = nn.Parameter(W_dec.T.clone())
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.b_dec = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        pre = F.relu((x - self.b_dec) @ self.W_enc.T + self.b_enc)
        vals, idx = torch.topk(pre, self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return self.b_dec + z @ self.W_dec.T, z

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec.data = F.normalize(self.W_dec.data, dim=0)


def train_sae(X_c, d, m, k, seed=42, steps=1200, batch_size=1024, lr=5e-4, bypass_v1=None):
    torch.manual_seed(seed)
    sae = TopKSAE(d, m, k, seed=seed)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    X_in = X_c - torch.outer(X_c @ bypass_v1, bypass_v1) if bypass_v1 is not None else X_c
    N = X_in.shape[0]
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, N, (batch_size,), generator=g)
        xb = X_in[idx]
        xh, _ = sae(xb)
        loss = F.mse_loss(xh, xb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sae.normalize_decoder()
    return sae


def diagnose_model(model_name, layer_idx, train_texts, val_texts):
    t0 = time.time()
    print(f"\n{'='*75}\nDIAGNOSING: {model_name} Layer {layer_idx}\n{'='*75}")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = tok.pad_token_id
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tr_seqs = tokenize_texts(tok, train_texts)
    va_seqs = tokenize_texts(tok, val_texts)
    X_tr, pos_tr = collect_acts(model, layer_idx, tr_seqs, max_tokens=45000, batch_size=16, pad_id=pad_id)
    X_va, pos_va = collect_acts(model, layer_idx, va_seqs, max_tokens=15000, batch_size=16, pad_id=pad_id)
    ga, gr, gp = collect_grads(model, layer_idx, va_seqs, n_seqs=48, batch_size=8, pad_id=pad_id)

    X = X_tr.double()
    mu = X.mean(0)
    Xc = X - mu
    N, d = Xc.shape
    cov = (Xc.T @ Xc) / N
    evals, evecs = torch.linalg.eigh(cov)
    idx = torch.argsort(evals, descending=True)
    evals, evecs = evals[idx].clamp(min=0), evecs[:, idx]
    w = (evals / evals.sum()).numpy()
    v1 = evecs[:, 0]
    X_perp = Xc - torch.outer(Xc @ v1, v1)
    evals_p = evals[1:]
    w_p = (evals_p / evals_p.sum()).numpy()
    pr_p = float((evals_p.sum()**2 / (evals_p**2).sum()).item())

    norms_p = X_perp.norm(dim=1).numpy()
    sq_p = norms_p**2
    ord_p = np.argsort(norms_p)[::-1]
    med_p = float(np.median(norms_p))
    top1_n = max(1, int(0.01*N))
    top2_n = max(1, int(0.02*N))
    pos_np = pos_tr.numpy()

    # Non-PC1 top-1% norm vectors eigen-concentration
    Xt1 = X_perp[ord_p[:top1_n].copy()]
    ev_t1 = torch.linalg.eigvalsh((Xt1.T @ Xt1) / top1_n).flip(0).clamp(min=0)
    t1_w = (ev_t1[:6] / ev_t1.sum()).numpy()

    # Non-PC1 kurtosis
    kurt_coord = (((X_perp / X_perp.std(0).clamp(min=1e-12))**4).mean(0) - 3.0).numpy()
    pc_scores = X_perp @ evecs[:, 1:21]
    kurt_pc = (((pc_scores / pc_scores.std(0).clamp(min=1e-12))**4).mean(0) - 3.0).numpy()

    # Gradient / Fisher geometry
    G = gr.double()
    G_perp = G - torch.outer(G @ v1, v1)
    g_proj_sq = ((G @ evecs)**2).mean(0).numpy()
    g_perp_sq = g_proj_sq[1:]
    g_perp_tot = float(g_perp_sq.sum())
    sens_perp = evals_p.numpy() * g_perp_sq
    sens_perp_w = sens_perp / sens_perp.sum()

    # Effective Fisher-weighted variance vs MSE variance across PC bands
    def bands(a):
        return {
            "PC2_5": round(float(a[:4].sum()*100), 2),
            "PC6_20": round(float(a[4:19].sum()*100), 2),
            "PC21_100": round(float(a[19:99].sum()*100), 2),
            "PC101_d": round(float(a[99:].sum()*100), 2),
        }

    # Gradient norm vs Activation norm correlation
    ga_perp = (ga.double() - mu)
    ga_perp = ga_perp - torch.outer(ga_perp @ v1, v1)
    an = ga_perp.norm(dim=1).numpy()
    gn = G_perp.norm(dim=1).numpy()
    gp_np = gp.numpy()
    F_perp = (G_perp.T @ G_perp) / len(G_perp)
    fev = torch.linalg.eigvalsh(F_perp).flip(0).clamp(min=0)
    f_pr = float((fev.sum()**2 / (fev**2).sum()).item())

    # Correlation between log(act_var) and log(grad^2) across PCs 2..d
    valid = (evals_p.numpy() > 1e-10) & (g_perp_sq > 1e-14)
    corr_vg = float(np.corrcoef(np.log(evals_p.numpy()[valid]), np.log(g_perp_sq[valid]))[0, 1])

    # Check top-10 gradient-weighted PCs vs top-10 variance PCs!
    # Ratio of sensitivity-per-unit-variance (mean grad^2) across PC bands
    g_per_pc_bands = {
        "PC2_5": float(g_perp_sq[:4].mean()),
        "PC6_20": float(g_perp_sq[4:19].mean()),
        "PC21_100": float(g_perp_sq[19:99].mean()),
        "PC101_d": float(g_perp_sq[99:].mean()),
    }

    print(f"  d={d}, w1={w[0]*100:.2f}%, non-PC1 top5 w={np.round(w_p[:5]*100, 2)}%, PR_perp={pr_p:.1f}")
    print(f"  non-PC1 norms: med={med_p:.2f}, p99/med={np.percentile(norms_p,99)/med_p:.2f}, max/med={norms_p.max()/med_p:.2f}")
    print(f"  non-PC1 var share: top1% toks={sq_p[ord_p[:top1_n]].sum()/sq_p.sum()*100:.1f}%, top2%={sq_p[ord_p[:top2_n]].sum()/sq_p.sum()*100:.1f}%, pos0={sq_p[pos_np==0].sum()/sq_p.sum()*100:.1f}% (pos0 frac={(pos_np==0).mean()*100:.2f}%)")
    print(f"  non-PC1 top1% norm vecs top6 eigen shares: {np.round(t1_w*100, 1)}%")
    print(f"  non-PC1 kurtosis: raw_coord max={kurt_coord.max():.1f}, p99={np.percentile(kurt_coord,99):.1f}, med={np.median(kurt_coord):.1f}; PC2-11={np.round(kurt_pc[:10], 1)}")
    print(f"  GRADIENT GEOMETRY:")
    print(f"    PC1 grad^2 share={g_proj_sq[0]/g_proj_sq.sum()*100:.3f}%, Fisher_perp PR={f_pr:.1f}, top5 Fisher shares={np.round((fev[:5]/fev.sum()).numpy()*100, 2)}%")
    print(f"    corr(log act_var_r, log grad^2_r) = {corr_vg:.3f}")
    print(f"    corr(log act_norm_t, log grad_norm_t) = {np.corrcoef(np.log(an+1e-8), np.log(gn+1e-8))[0,1]:.3f}")
    print(f"    grad_norm pos0/nonpos0 median ratio = {np.median(gn[gp_np==0])/np.median(gn[gp_np>0]):.3f}, p99/med = {np.percentile(gn,99)/np.median(gn):.2f}")
    print(f"    MSE var bands (%):       {bands(w_p)}")
    print(f"    Grad^2 bands (%):        {bands(g_perp_sq / g_perp_tot)}")
    print(f"    Sens=var*grad^2 bands(%):{bands(sens_perp_w)}")
    print(f"    Mean grad^2 per dim:     { {k: round(v/g_per_pc_bands['PC2_5'], 2) for k,v in g_per_pc_bands.items()} } (relative to PC2-5)")

    # Quick 2-seed SAE test (Standard vs PC1-Bypass 63+1)
    mu_f, V_f, v1_f = mu.float(), evecs.float(), v1.float()
    X_tr_c, X_va_c = X_tr - mu_f, X_va - mu_f
    X_va_p = X_va_c - torch.outer(X_va_c @ v1_f, v1_f)
    m = 4 * d

    for name, k_use, use_b in [("Standard_64", 64, False), ("Bypass_63p1", 63, True)]:
        s0 = train_sae(X_tr_c, d, m, k_use, seed=42, steps=1000, batch_size=1024, lr=5e-4, bypass_v1=(v1_f if use_b else None))
        s1 = train_sae(X_tr_c, d, m, k_use, seed=137, steps=1000, batch_size=1024, lr=5e-4, bypass_v1=(v1_f if use_b else None))

        with torch.no_grad():
            if use_b:
                xh_in, z0 = s0(X_va_p)
                xh = xh_in + torch.outer(X_va_c @ v1_f, v1_f)
            else:
                xh, z0 = s0(X_va_c)
            err = X_va_c - xh
            err_pc1 = torch.outer(err @ v1_f, v1_f)
            err_p = err - err_pc1
            fvu_tot = float((err.pow(2).sum() / X_va_c.pow(2).sum()).item())
            fvu_cont = float((err_p.pow(2).sum() / X_va_p.pow(2).sum()).item())
            pc1_leak = float((err_pc1.pow(2).sum() / err.pow(2).sum()).item())

            # Error by PC band
            Xpc = X_va_c @ V_f[:, 1:]
            Epc = err @ V_f[:, 1:]
            b_fvu = {}
            b_share = {}
            tot_ep = err_p.pow(2).sum().item()
            for bn, a, b in [("PC2_5",0,4), ("PC6_20",4,19), ("PC21_100",19,99), ("PC101_d",99,d-1)]:
                b_fvu[bn] = round(float(Epc[:,a:b].pow(2).sum() / Xpc[:,a:b].pow(2).sum()), 4)
                b_share[bn] = round(float(Epc[:,a:b].pow(2).sum() / tot_ep * 100), 1)

            # Error by non-PC1 norm quantile
            np_va = X_va_p.norm(dim=1)
            q99 = torch.quantile(np_va, 0.99)
            m99 = np_va >= q99
            fvu_top1 = float(err_p[m99].pow(2).sum() / X_va_p[m99].pow(2).sum())
            fvu_bot99 = float(err_p[~m99].pow(2).sum() / X_va_p[~m99].pow(2).sum())
            err_sh_top1 = float(err_p[m99].pow(2).sum() / tot_ep * 100)

            # Shrinkage alpha and linear predictability R^2
            alpha = float(((X_va_p * err_p).sum() / X_va_p.pow(2).sum()).item())
            # Cross-seed dict sharing
            alive0 = (z0 > 0).float().mean(0) > 1e-3
            cos_m = s0.W_dec.T @ s1.W_dec
            max_c = cos_m.max(dim=1).values
            dict_sh = float((max_c[alive0] >= 0.7).float().mean().item())

            # Splice CE decomposition on 48 val seqs
            block = get_block(model, layer_idx)
            def run_splice(mode):
                tl, tt = 0.0, 0
                def hk(mod, inp, out):
                    if mode == "clean":
                        return out
                    h0 = out[0] if isinstance(out, tuple) else out
                    xc = h0.float() - mu_f
                    p1 = xc @ v1_f
                    xp = xc - p1.unsqueeze(-1)*v1_f
                    if use_b:
                        xh_i, _ = s0(xp)
                        xh_f = xh_i + p1.unsqueeze(-1)*v1_f
                    else:
                        xh_f, _ = s0(xc)
                    de = xh_f - xc
                    if mode == "full": dlt = de
                    elif mode == "no_pc1": dlt = de - (de @ v1_f).unsqueeze(-1)*v1_f
                    elif mode == "PC2_5": P = V_f[:,1:5]; dlt = (de @ P) @ P.T
                    elif mode == "PC6_20": P = V_f[:,5:20]; dlt = (de @ P) @ P.T
                    elif mode == "PC21_100": P = V_f[:,20:100]; dlt = (de @ P) @ P.T
                    elif mode == "PC101_d": P = V_f[:,100:]; dlt = (de @ P) @ P.T
                    elif mode == "pos0": dlt = torch.zeros_like(de); dlt[:,0,:] = de[:,0,:]
                    elif mode == "nonpos0": dlt = de.clone(); dlt[:,0,:] = 0
                    hn = (h0.float() + dlt).to(h0.dtype)
                    return (hn,) + out[1:] if isinstance(out, tuple) else hn
                hnd = block.register_forward_hook(hk)
                try:
                    for i in range(0, 48, 16):
                        bs = va_seqs[i:i+16]
                        ml = max(len(s) for s in bs)
                        ids = torch.full((len(bs), ml), pad_id, dtype=torch.long)
                        msk = torch.zeros((len(bs), ml), dtype=torch.long)
                        for b, s in enumerate(bs):
                            ids[b, :len(s)] = torch.tensor(s)
                            msk[b, :len(s)] = 1
                        out = model(input_ids=ids, attention_mask=msk, use_cache=False)
                        mn = msk[:, 1:].bool()
                        tl += F.cross_entropy(out.logits[:, :-1, :].float()[mn], ids[:, 1:][mn], reduction="sum").item()
                        tt += int(mn.sum().item())
                finally:
                    hnd.remove()
                return tl / tt

            c_cl = run_splice("clean")
            sp = {m: round(run_splice(m) - c_cl, 5) for m in ["full", "no_pc1", "PC2_5", "PC6_20", "PC21_100", "PC101_d", "pos0", "nonpos0"]}

            print(f"  [{name}] FVU_tot={fvu_tot:.5f}, FVU_cont={fvu_cont:.4f}, PC1_leak={pc1_leak*100:.2f}%, DictShare={dict_sh*100:.1f}%, alpha_shrink={alpha:.4f}")
            print(f"    Band FVU:      {b_fvu}")
            print(f"    Band ErrShare: {b_share}")
            print(f"    Norm groups:   top1% FVU={fvu_top1:.4f} (errShare={err_sh_top1:.1f}%), bot99% FVU={fvu_bot99:.4f}")
            print(f"    Splice dCE:    {sp} (clean CE={c_cl:.4f})")

    print(f"  Elapsed: {time.time()-t0:.1f}s")


def main():
    print("Fetching real WikiText-103 rows...")
    tr_t = fetch_wikitext_rows("train", n_rows=700)
    va_t = fetch_wikitext_rows("validation", n_rows=200)
    print(f"Loaded {len(tr_t)} train, {len(va_t)} val passages.")
    diagnose_model("gpt2", 6, tr_t, va_t)
    diagnose_model("EleutherAI/pythia-160m", 6, tr_t, va_t)


if __name__ == "__main__":
    main()
