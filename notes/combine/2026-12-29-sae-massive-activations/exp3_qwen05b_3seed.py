#!/usr/bin/env python3
"""
Third-architecture validation on Qwen/Qwen2.5-0.5B (Layer 12, d=896, m=3584, RMSNorm + SwiGLU,
extreme Qwen massive activations) across 3 seeds at strictly matched total budget L0 <= 64.
Measures:
  1. Activation & True MC-Fisher geometry before and after PC1 removal.
  2. Standard (64+0), PC1-Bypass (63+1), Bypass+UNTF, Bypass+Huber, Bypass+KA0.75_MCF,
     and Bypass+KA0.75_MCF+UNTF, each with zero-retraining post-filters (Scalar, LinearLS,
     RDP-W2, LS+RDP-W2 at a=0.45, 0.70, 1.00).
"""

import json, time, urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(16)


def fetch(split, n):
    out, off = [], 0
    while len(out) < n and off < 5000:
        url = (f"https://datasets-server.huggingface.co/rows?"
               f"dataset=Salesforce/wikitext&config=wikitext-103-v1&split={split}&offset={off}&length=100")
        rows = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20).read())["rows"]
        if not rows: break
        for r in rows:
            s = r["row"]["text"].strip()
            if len(s) > 40 and not s.startswith("="):
                out.append(s)
        off += 100
    return out[:n]


def spow(A, pw, eps=1e-12):
    e, U = torch.linalg.eigh(0.5 * (A + A.T))
    return (U * e.clamp(min=eps).pow(pw)) @ U.T


class TopKSAE(nn.Module):
    def __init__(self, di, m, k, seed=42):
        super().__init__()
        self.di, self.m, self.k = di, m, k
        W = F.normalize(torch.randn(di, m, generator=torch.Generator().manual_seed(seed)), dim=0)
        self.W_dec = nn.Parameter(W)
        self.W_enc = nn.Parameter(W.T.clone())
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.b_dec = nn.Parameter(torch.zeros(di))

    def forward(self, x):
        pre = F.relu((x - self.b_dec) @ self.W_enc.T + self.b_enc)
        v, i = torch.topk(pre, self.k, dim=-1)
        z = torch.zeros_like(pre).scatter_(-1, i, v)
        return self.b_dec + z @ self.W_dec.T, z


def train_sae(Xin, m, k, seed=42, steps=1400, bs=512, lr=1.2e-3, fp_gamma=0.0, huber_mult=0.0):
    torch.manual_seed(seed)
    s = TopKSAE(Xin.shape[1], m, k, seed=seed)
    opt = torch.optim.Adam(s.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    di = Xin.shape[1]
    tfp = (m / di) * torch.eye(di) if fp_gamma > 0 else None
    fw = fp_gamma * float(Xin[:20000].pow(2).mean()) / ((m / di) ** 2) if fp_gamma > 0 else 0.0
    if huber_mult > 0:
        sub = Xin[:25000]
        med = sub.median(0).values
        mad = (sub - med).abs().median(0).values * 1.4826
        dvec = (huber_mult * mad.clamp(min=1e-3)).unsqueeze(0)
    else:
        dvec = None
    for _ in range(steps):
        xb = Xin[torch.randint(0, len(Xin), (bs,), generator=g)]
        xh, _ = s(xb)
        err = xh - xb
        if dvec is not None:
            ae = err.abs(); q = torch.minimum(ae, dvec)
            loss = (0.5 * q.pow(2) + dvec * (ae - q)).mean()
        else:
            loss = err.pow(2).mean()
        if fp_gamma > 0:
            loss = loss + fw * (s.W_dec @ s.W_dec.T - tfp).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        s.W_dec.data = F.normalize(s.W_dec.data, dim=0)
    return s


def main():
    t0 = time.time()
    tr_t, va_t = fetch("train", 700), fetch("validation", 180)
    mname = "Qwen/Qwen2.5-0.5B"
    print(f"Loading {mname}...", flush=True)
    tok = AutoTokenizer.from_pretrained(mname)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = tok.pad_token_id
    model = AutoModelForCausalLM.from_pretrained(mname, dtype=torch.float32).eval()
    for p in model.parameters(): p.requires_grad_(False)
    tr_s = [ids for t in tr_t if len(ids := tok.encode(t, truncation=True, max_length=128)) >= 16]
    va_s = [ids for t in va_t if len(ids := tok.encode(t, truncation=True, max_length=128)) >= 16]
    layer_idx = 12
    block = model.model.layers[layer_idx]

    @torch.no_grad()
    def collect(seqs, mx):
        out, poss, tot, cap = [], [], 0, {}
        hnd = block.register_forward_hook(lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
        for i in range(0, len(seqs), 8):
            if tot >= mx: break
            bs = seqs[i:i+8]; ml = max(len(s) for s in bs)
            ids = torch.full((len(bs), ml), pad_id, dtype=torch.long)
            msk = torch.zeros((len(bs), ml), dtype=torch.long)
            for b, s in enumerate(bs): ids[b, :len(s)] = torch.tensor(s); msk[b, :len(s)] = 1
            model(input_ids=ids, attention_mask=msk, use_cache=False)
            h = cap["h"]; B, L, _ = h.shape
            pg = torch.arange(L).unsqueeze(0).expand(B, L)
            mb = msk.bool()
            vh = h[mb].float(); out.append(vh); poss.append(pg[mb]); tot += len(vh)
        hnd.remove()
        return torch.cat(out, 0)[:mx], torch.cat(poss, 0)[:mx]

    def mc_grads(seqs, n=48):
        gs, gen = [], torch.Generator().manual_seed(2026)
        for i in range(0, min(n, len(seqs)), 4):
            bs = seqs[i:i+4]; ml = max(len(s) for s in bs)
            ids = torch.full((len(bs), ml), pad_id, dtype=torch.long)
            msk = torch.zeros((len(bs), ml), dtype=torch.long)
            for b, s in enumerate(bs): ids[b, :len(s)] = torch.tensor(s); msk[b, :len(s)] = 1
            sv = {}
            def hk(m, inp, o):
                h = (o[0] if isinstance(o, tuple) else o).detach().requires_grad_(True)
                sv["h"] = h
                return (h,) + o[1:] if isinstance(o, tuple) else h
            hnd = block.register_forward_hook(hk)
            out = model(input_ids=ids, attention_mask=msk, use_cache=False)
            mn = msk[:, 1:].bool(); fl = out.logits[:, :-1, :].float()[mn]
            with torch.no_grad(): ys = torch.multinomial(F.softmax(fl, -1), 1, generator=gen).squeeze(-1)
            F.cross_entropy(fl, ys, reduction="sum").backward()
            gs.append(sv["h"].grad.detach()[msk.bool()].float()); hnd.remove()
        return torch.cat(gs, 0)

    Xtr, pos_tr = collect(tr_s, 40000)
    Xva, pos_va = collect(va_s, 12000)
    Gtr = mc_grads(tr_s, 48)

    d = Xtr.shape[1]; p = d - 1; m = 4 * d
    mu = Xtr.double().mean(0); Xc = Xtr.double() - mu
    ev, V = torch.linalg.eigh((Xc.T @ Xc) / len(Xc))
    idx = torch.argsort(ev, descending=True); ev, V = ev[idx].clamp(min=0), V[:, idx]
    w1 = float(ev[0] / ev.sum())
    v1, Q = V[:, 0], V[:, 1:]
    mu_f, v1_f, Q_f = mu.float(), v1.float(), Q.float()
    Xtr_c = Xc.float(); Xva_c = (Xva.double() - mu).float()
    Ytr = (Xc @ Q).float(); Yva = ((Xva.double() - mu) @ Q).float()

    # Geometry diagnostics
    ev_p = ev[1:]; pr_p = float(ev_p.sum()**2 / (ev_p**2).sum())
    Sig = (Ytr.double().T @ Ytr.double()) / len(Ytr)
    Gp = Gtr.double() @ Q; Fp = (Gp.T @ Gp) / len(Gp)
    fev = torch.linalg.eigvalsh(Fp).flip(0).clamp(min=0)
    pr_f = float(fev.sum()**2 / (fev**2).sum())
    norms_p = Ytr.norm(dim=1)
    q99 = torch.quantile(norms_p, 0.99); med_p = norms_p.median()
    top1_v = float(Ytr[norms_p >= q99].pow(2).sum() / Ytr.pow(2).sum())
    # Check w1 after pos 0
    X_n0 = Xc[pos_tr > 0]
    ev_n0 = torch.linalg.eigvalsh((X_n0.T @ X_n0) / len(X_n0)).flip(0).clamp(min=0)
    w1_n0 = float(ev_n0[0] / ev_n0.sum())
    # Kurtosis of PC2-11
    kp = (((Ytr[:, :10] / Ytr[:, :10].std(0).clamp(min=1e-8))**4).mean(0) - 3.0).numpy()
    print(f"Qwen2.5-0.5B L12 Geometry: d={d}, m={m}, w1={w1*100:.2f}%, w1_after_pos0={w1_n0*100:.2f}%, PR_perp={pr_p:.1f}, PR_MCFisher={pr_f:.1f}", flush=True)
    print(f"  Non-PC1 norms: med={med_p:.2f}, p99/med={q99/med_p:.2f}, max/med={norms_p.max()/med_p:.2f}, top1% var={top1_v*100:.1f}%, PC2-11 kurt={np.round(kp, 1)}", flush=True)

    # Precompute val batches & clean logprobs (32 seqs for fast CPU splice eval)
    val_batches, clean_lps, tl0, tt0 = [], [], 0.0, 0
    with torch.no_grad():
        for i in range(0, 32, 8):
            bs = va_s[i:i+8]; ml = max(len(s) for s in bs)
            ids = torch.full((len(bs), ml), pad_id, dtype=torch.long)
            msk = torch.zeros((len(bs), ml), dtype=torch.long)
            for b, s in enumerate(bs): ids[b, :len(s)] = torch.tensor(s); msk[b, :len(s)] = 1
            out = model(input_ids=ids, attention_mask=msk, use_cache=False)
            mn = msk[:, 1:].bool()
            lp = F.log_softmax(out.logits[:, :-1, :].float()[mn], dim=-1)
            tl0 += F.nll_loss(lp, ids[:, 1:][mn], reduction="sum").item(); tt0 += int(mn.sum())
            val_batches.append((ids, msk)); clean_lps.append(lp)
    ce_clean = tl0 / tt0

    @torch.no_grad()
    def eval_splice(rfn):
        tl, tkl, tt = 0.0, 0.0, 0
        def hk(m_, i_, o_):
            h0 = o_[0] if isinstance(o_, tuple) else o_
            hn = (mu_f + rfn(h0.float() - mu_f)).to(h0.dtype)
            return (hn,) + o_[1:] if isinstance(o_, tuple) else hn
        hnd = block.register_forward_hook(hk)
        for (ids, msk), lpc in zip(val_batches, clean_lps):
            out = model(input_ids=ids, attention_mask=msk, use_cache=False)
            mn = msk[:, 1:].bool()
            lpr = F.log_softmax(out.logits[:, :-1, :].float()[mn], dim=-1)
            tl += F.nll_loss(lpr, ids[:, 1:][mn], reduction="sum").item()
            tkl += (lpc.exp() * (lpc - lpr)).sum().item()
            tt += int(mn.sum())
        hnd.remove()
        return tl / tt - ce_clean, tkl / tt

    dce_zero, _ = eval_splice(lambda xc: (xc @ v1_f).unsqueeze(-1) * v1_f)
    print(f"  Clean CE={ce_clean:.5f} | Zero-Content dCE={dce_zero:.5f}", flush=True)

    St = Sig / (torch.trace(Sig) / p) + 0.02 * torch.eye(p, dtype=torch.float64)
    Ft = Fp / (torch.trace(Fp) / p) + 0.05 * torch.eye(p, dtype=torch.float64)
    M75 = spow(St, -0.5) @ spow(spow(St, 0.5) @ Ft @ spow(St, 0.5), 0.75) @ spow(St, -0.5)
    M75 = 0.5 * (M75 + M75.T); M75 = M75 / (torch.trace(M75) / p)
    Mh75, Mmh75 = spow(M75, 0.5).float(), spow(M75, -0.5).float()
    Z75_tr = Ytr @ Mh75; sc75 = float(Ytr.norm(dim=1).mean() / Z75_tr.norm(dim=1).mean())

    def fit_posts(Ytr_, Yhtr_):
        Xd, Xhd = Ytr_.double(), Yhtr_.double()
        Sx = (Xd.T @ Xd) / len(Xd); Sh = (Xhd.T @ Xhd) / len(Xhd); Sxh = (Xd.T @ Xhd) / len(Xd)
        ep = 1e-4 * (torch.trace(Sx) / p); I = torch.eye(p, dtype=torch.float64)
        c_sc = float(torch.sqrt(torch.trace(Sx) / torch.trace(Sh)))
        W_ls = torch.linalg.solve(Sh + ep * I, Sxh.T).T
        Shh = spow(Sh + ep * I, 0.5); Shm = spow(Sh + ep * I, -0.5)
        Tbw = Shm @ spow(Shh @ (Sx + ep * I) @ Shh, 0.5) @ Shm
        e, U = torch.linalg.eigh(0.5 * (Tbw + Tbw.T)); Tbw = (U * e.clamp(0.5, 1.6)) @ U.T
        Sls = W_ls @ Sh @ W_ls.T + ep * I
        Slh = spow(Sls, 0.5); Slm = spow(Sls, -0.5)
        Tls = Slm @ spow(Slh @ (Sx + ep * I) @ Slh, 0.5) @ Slm
        e2, U2 = torch.linalg.eigh(0.5 * (Tls + Tls.T)); Tls = (U2 * e2.clamp(0.5, 1.6)) @ U2.T
        return {
            "Scalar": c_sc * torch.eye(p),
            "LinearLS": W_ls.float(),
            "RDP_W2": Tbw.float(),
            "LS_RDP_a0.45": (((0.55 * I + 0.45 * Tls) @ W_ls)).float(),
            "LS_RDP_a1.00": (Tls @ W_ls).float(),
        }

    def get_top50_and_D(sae, mode):
        D_full = sae.W_dec.detach() if mode == "std" else (Q_f @ sae.W_dec.detach() if mode == "byp" else Q_f @ (Mmh75.T @ sae.W_dec.detach()) / sc75)
        attr = torch.zeros(m); fcnt = torch.zeros(m); tot = 0
        for ids, msk in val_batches[:2]:
            sv = {}
            def hk(m_, inp_, o_):
                h0 = o_[0] if isinstance(o_, tuple) else o_
                xc = h0.float() - mu_f
                with torch.no_grad():
                    if mode == "std": xh, z = sae(xc)
                    elif mode == "byp": xh_y, z = sae(xc @ Q_f); xh = (xc @ v1_f).unsqueeze(-1)*v1_f + xh_y @ Q_f.T
                    else: zh, z = sae(((xc @ Q_f) @ Mh75) * sc75); xh = (xc @ v1_f).unsqueeze(-1)*v1_f + ((zh/sc75) @ Mmh75) @ Q_f.T
                hr = (mu_f + xh).to(h0.dtype).detach().requires_grad_(True)
                sv["hr"] = hr; sv["z"] = z.detach()
                return (hr,) + o_[1:] if isinstance(o_, tuple) else hr
            hnd = block.register_forward_hook(hk)
            out = model(input_ids=ids, attention_mask=msk, use_cache=False)
            mn = msk[:, 1:].bool()
            F.cross_entropy(out.logits[:, :-1, :].float()[mn], ids[:, 1:][mn], reduction="sum").backward()
            g = sv["hr"].grad.detach().float()[msk.bool()]; z = sv["z"][msk.bool()]
            attr += ((g @ D_full).abs() * z).sum(0); fcnt += (z > 0).float().sum(0); tot += len(z)
            hnd.remove()
        alive = (fcnt / tot) > 1e-3
        s_at = (attr / tot); s_at[~alive] = -1.0
        top50 = torch.topk(s_at, 50).indices.tolist()
        return {"top50": top50, "alive": alive, "D": F.normalize(D_full, dim=0)}

    seeds = [42, 137, 0]
    all_out = {"geometry": {"d": d, "m": m, "w1": w1, "w1_after_pos0": w1_n0, "pr_perp": pr_p, "pr_mcfisher": pr_f, "top1_var_share": top1_v, "ce_clean": ce_clean, "dce_zero": dce_zero}}
    norms_va = Yva.norm(dim=1); q99_va = torch.quantile(norms_va, 0.99); m99_va = norms_va >= q99_va

    for name, mode, fp, hb in [
        ("Standard_64", "std", 0.0, 0.0),
        ("PC1_Bypass_63p1", "byp", 0.0, 0.0),
        ("Bypass_UNTF_g1.5", "byp", 1.5, 0.0),
        ("Bypass_Huber_d3", "byp", 0.0, 3.0),
        ("Bypass_KA0.75_MCF", "ka", 0.0, 0.0),
        ("Bypass_KA0.75_UNTF", "ka", 1.5, 0.0),
    ]:
        ms, infos, posts_agg = [], [], {}
        for sd in seeds:
            if mode == "std": sae = train_sae(Xtr_c, m, 64, seed=sd, steps=1400, bs=512, lr=1.2e-3, fp_gamma=fp, huber_mult=hb)
            elif mode == "byp": sae = train_sae(Ytr, m, 63, seed=sd, steps=1400, bs=512, lr=1.2e-3, fp_gamma=fp, huber_mult=hb)
            else: sae = train_sae(Z75_tr * sc75, m, 63, seed=sd, steps=1400, bs=512, lr=1.2e-3, fp_gamma=fp, huber_mult=hb)
            with torch.no_grad():
                if mode == "std":
                    xh, z = sae(Xva_c); yh = xh @ Q_f
                    rfn = lambda xc, s_=sae: s_(xc)[0]
                elif mode == "byp":
                    yh, z = sae(Yva); ytr_h, _ = sae(Ytr)
                    rfn = lambda xc, s_=sae: (xc @ v1_f).unsqueeze(-1)*v1_f + s_(xc @ Q_f)[0] @ Q_f.T
                else:
                    zh, z = sae((Yva @ Mh75) * sc75); yh = (zh / sc75) @ Mmh75
                    ytr_h = (sae(Z75_tr * sc75)[0] / sc75) @ Mmh75
                    rfn = lambda xc, s_=sae: (xc @ v1_f).unsqueeze(-1)*v1_f + ((s_(((xc @ Q_f) @ Mh75) * sc75)[0] / sc75) @ Mmh75) @ Q_f.T
                err_p = Yva - yh
                fvu_c = float(err_p.pow(2).sum() / Yva.pow(2).sum())
                fvu_t1 = float(err_p[m99_va].pow(2).sum() / Yva[m99_va].pow(2).sum())
                fvu_b99 = float(err_p[~m99_va].pow(2).sum() / Yva[~m99_va].pow(2).sum())
                ddt = torch.linalg.eigvalsh(sae.W_dec @ sae.W_dec.T).clamp(min=1e-8)
                fcond = float(ddt.max() / ddt.min())
            dce, kl = eval_splice(rfn)
            ms.append({"fvu_c": fvu_c, "fvu_top1": fvu_t1, "fvu_bot99": fvu_b99, "dce": dce, "kl": kl, "fcond": fcond})
            infos.append(get_top50_and_D(sae, mode))
            if mode != "std":
                pmats = fit_posts(Ytr, ytr_h)
                for pnm, Pm in pmats.items():
                    with torch.no_grad():
                        fvu_p = float((Yva - yh @ Pm.T).pow(2).sum() / Yva.pow(2).sum())
                    if mode == "byp":
                        rfn_p = lambda xc, s_=sae, P_=Pm: (xc @ v1_f).unsqueeze(-1)*v1_f + (s_(xc @ Q_f)[0] @ P_.T) @ Q_f.T
                    else:
                        rfn_p = lambda xc, s_=sae, P_=Pm: (xc @ v1_f).unsqueeze(-1)*v1_f + (((s_(((xc @ Q_f) @ Mh75) * sc75)[0] / sc75) @ Mmh75) @ P_.T) @ Q_f.T
                    dce_p, kl_p = eval_splice(rfn_p)
                    posts_agg.setdefault(pnm, []).append({"fvu_c": fvu_p, "dce": dce_p, "kl": kl_p})

        t50, dsh, mcos = [], [], []
        for i in range(3):
            for j in range(3):
                if i == j: continue
                mc = (infos[i]["D"].T @ infos[j]["D"]).max(1).values
                sh = (mc >= 0.7).float()
                t50.append(float(sh[infos[i]["top50"]].mean()))
                dsh.append(float(sh[infos[i]["alive"]].mean()))
                mcos.append(float(mc[infos[i]["alive"]].mean()))
        print(f"  [{name:20s}] dCE={np.mean([x['dce'] for x in ms]):.5f}±{np.std([x['dce'] for x in ms]):.5f} | KL={np.mean([x['kl'] for x in ms]):.5f} | ContFVU={np.mean([x['fvu_c'] for x in ms]):.4f} (t1%={np.mean([x['fvu_top1'] for x in ms]):.3f}, b99%={np.mean([x['fvu_bot99'] for x in ms]):.3f}) | Top50Sh={np.mean(t50)*100:5.1f}% | DictSh={np.mean(dsh)*100:5.1f}% | k(DDt)={np.mean([x['fcond'] for x in ms]):.1f}", flush=True)
        for pnm, pl in posts_agg.items():
            print(f"    + {pnm:14s}    | dCE={np.mean([x['dce'] for x in pl]):.5f}±{np.std([x['dce'] for x in pl]):.5f} | KL={np.mean([x['kl'] for x in pl]):.5f} | ContFVU={np.mean([x['fvu_c'] for x in pl]):.4f}", flush=True)
        all_out[name] = {"base": ms, "top50_sh": float(np.mean(t50)), "dict_sh": float(np.mean(dsh)), "mean_cos": float(np.mean(mcos)), "posts": posts_agg}

    with open(r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-sae-massive-activations\exp3_qwen05b_3seed.json", "w") as f:
        json.dump(all_out, f, indent=2)
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
