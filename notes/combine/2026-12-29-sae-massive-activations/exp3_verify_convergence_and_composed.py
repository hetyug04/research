#!/usr/bin/env python3
"""
Targeted verification experiment (using already-cached GPT-2 L6 & Pythia-160M L6, zero extra downloads):
1. High-convergence check (steps=4500, bs=512, lr=1e-3 -> ~10x more converged than pilot) on GPT-2 L6 & Pythia-160M L6:
   Do UNTF, Kubo-Ando(0.75, MC-Fisher), and LS+RDP-W2 gains persist at high convergence?
2. Composed KA(0.75) + UNTF(g=2.0) (3 seeds on Pythia-160M L6):
   Does adding Benedetto-Fickus UNTF inside the Kubo-Ando space repair k(DDt) and Top-50 sharing while keeping -14% dCE / -17% KL?
3. Exact folded-decoder cross-seed sharing (both exact zero-ablation Top-50 AND Dict-wide) after folding M_LS_BW into D_post = M_LS_BW @ D!
4. Second-layer generalization check: Pythia-160M Layer 9 (w1~78%) & Layer 3 (w1~93%).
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


def train_sae(Xin, m, k, seed=42, steps=4500, bs=512, lr=1e-3, fp_gamma=0.0):
    torch.manual_seed(seed)
    s = TopKSAE(Xin.shape[1], m, k, seed=seed)
    opt = torch.optim.Adam(s.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    di = Xin.shape[1]
    tfp = (m / di) * torch.eye(di) if fp_gamma > 0 else None
    fw = fp_gamma * float(Xin[:20000].pow(2).mean()) / ((m / di) ** 2) if fp_gamma > 0 else 0.0
    for _ in range(steps):
        xb = Xin[torch.randint(0, len(Xin), (bs,), generator=g)]
        xh, _ = s(xb)
        loss = (xh - xb).pow(2).mean()
        if fp_gamma > 0:
            loss = loss + fw * (s.W_dec @ s.W_dec.T - tfp).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        s.W_dec.data = F.normalize(s.W_dec.data, dim=0)
    return s


def fit_posts(Ytr_, Yhtr_, p):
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
        "LS_RDP_a0.45": (((0.55 * I + 0.45 * Tls) @ W_ls)).float(),
        "LS_RDP_a1.00": (Tls @ W_ls).float(),
    }


def setup_model_layer(mname, layer_idx, tr_t, va_t, max_tr=55000):
    tok = AutoTokenizer.from_pretrained(mname)
    if tok.pad_token_id is None: tok.pad_token_id = tok.eos_token_id
    pad_id = tok.pad_token_id
    model = AutoModelForCausalLM.from_pretrained(mname, dtype=torch.float32).eval()
    for p in model.parameters(): p.requires_grad_(False)
    tr_s = [ids for t in tr_t if len(ids := tok.encode(t, truncation=True, max_length=128)) >= 16]
    va_s = [ids for t in va_t if len(ids := tok.encode(t, truncation=True, max_length=128)) >= 16]
    block = model.transformer.h[layer_idx] if hasattr(model, "transformer") else model.gpt_neox.layers[layer_idx]

    @torch.no_grad()
    def collect(seqs, mx):
        out, tot, cap = [], 0, {}
        hnd = block.register_forward_hook(lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
        for i in range(0, len(seqs), 16):
            if tot >= mx: break
            bs = seqs[i:i+16]; ml = max(len(s) for s in bs)
            ids = torch.full((len(bs), ml), pad_id, dtype=torch.long)
            msk = torch.zeros((len(bs), ml), dtype=torch.long)
            for b, s in enumerate(bs): ids[b, :len(s)] = torch.tensor(s); msk[b, :len(s)] = 1
            model(input_ids=ids, attention_mask=msk, use_cache=False)
            vh = cap["h"][msk.bool()].float(); out.append(vh); tot += len(vh)
        hnd.remove()
        return torch.cat(out, 0)[:mx]

    def mc_grads(seqs, n=80):
        gs, gen = [], torch.Generator().manual_seed(2026)
        for i in range(0, min(n, len(seqs)), 8):
            bs = seqs[i:i+8]; ml = max(len(s) for s in bs)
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

    Xtr = collect(tr_s, max_tr); Xva = collect(va_s, 15000); Gtr = mc_grads(tr_s, 80)
    d = Xtr.shape[1]; p = d - 1
    mu = Xtr.double().mean(0); Xc = Xtr.double() - mu
    ev, V = torch.linalg.eigh((Xc.T @ Xc) / len(Xc))
    idx = torch.argsort(ev, descending=True); ev, V = ev[idx].clamp(min=0), V[:, idx]
    w1 = float(ev[0] / ev.sum())
    v1, Q = V[:, 0], V[:, 1:]
    mu_f, v1_f, Q_f = mu.float(), v1.float(), Q.float()
    Ytr = (Xc @ Q).float(); Yva = ((Xva.double() - mu) @ Q).float()
    Sig = (Ytr.double().T @ Ytr.double()) / len(Ytr)
    Gp = Gtr.double() @ Q; Fp = (Gp.T @ Gp) / len(Gp)
    St = Sig / (torch.trace(Sig) / p) + 0.02 * torch.eye(p, dtype=torch.float64)
    Ft = Fp / (torch.trace(Fp) / p) + 0.05 * torch.eye(p, dtype=torch.float64)
    M75 = spow(St, -0.5) @ spow(spow(St, 0.5) @ Ft @ spow(St, 0.5), 0.75) @ spow(St, -0.5)
    M75 = 0.5 * (M75 + M75.T); M75 = M75 / (torch.trace(M75) / p)
    Mh75, Mmh75 = spow(M75, 0.5).float(), spow(M75, -0.5).float()
    Z75_tr = Ytr @ Mh75; sc75 = float(Ytr.norm(dim=1).mean() / Z75_tr.norm(dim=1).mean())

    val_batches, clean_lps, tl0, tt0 = [], [], 0.0, 0
    with torch.no_grad():
        for i in range(0, 64, 16):
            bs = va_s[i:i+16]; ml = max(len(s) for s in bs)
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

    return dict(model=model, block=block, d=d, p=p, w1=w1, mu_f=mu_f, v1_f=v1_f, Q_f=Q_f,
                Ytr=Ytr, Yva=Yva, Mh75=Mh75, Mmh75=Mmh75, Z75_tr=Z75_tr, sc75=sc75,
                val_batches=val_batches, clean_lps=clean_lps, ce_clean=ce_clean, eval_splice=eval_splice)


def main():
    t0 = time.time()
    tr_t, va_t = fetch("train", 900), fetch("validation", 220)
    out_all = {}

    # PART 1: High-convergence check (steps=4500, bs=512, lr=1e-3, 1 seed + folded-decoder check) on GPT-2 L6 & Pythia-160M L6
    print("=== PART 1: HIGH-CONVERGENCE CHECK (4500 steps) ===", flush=True)
    for mname, layer in [("gpt2", 6), ("EleutherAI/pythia-160m", 6)]:
        ctx = setup_model_layer(mname, layer, tr_t, va_t)
        d, p, m = ctx["d"], ctx["p"], 4 * ctx["d"]
        print(f"\n--- {mname} L{layer} (w1={ctx['w1']*100:.2f}%, clean CE={ctx['ce_clean']:.5f}) ---", flush=True)
        res_m = {}
        for nm, mode, fp in [("PC1_Bypass_63p1", "byp", 0.0), ("Bypass_UNTF_g1.5", "byp", 1.5),
                             ("Bypass_KA0.75_MCF", "ka", 0.0), ("Bypass_KA0.75_UNTF", "ka", 1.5)]:
            if mode == "byp":
                sae = train_sae(ctx["Ytr"], m, 63, seed=42, steps=4500, bs=512, lr=1e-3, fp_gamma=fp)
                with torch.no_grad():
                    yh, _ = sae(ctx["Yva"]); ytr_h, _ = sae(ctx["Ytr"])
                rfn = lambda xc, s_=sae, c=ctx: (xc @ c["v1_f"]).unsqueeze(-1)*c["v1_f"] + s_(xc @ c["Q_f"])[0] @ c["Q_f"].T
            else:
                sae = train_sae(ctx["Z75_tr"] * ctx["sc75"], m, 63, seed=42, steps=4500, bs=512, lr=1e-3, fp_gamma=fp)
                with torch.no_grad():
                    yh = (sae((ctx["Yva"] @ ctx["Mh75"]) * ctx["sc75"])[0] / ctx["sc75"]) @ ctx["Mmh75"]
                    ytr_h = (sae(ctx["Z75_tr"] * ctx["sc75"])[0] / ctx["sc75"]) @ ctx["Mmh75"]
                rfn = lambda xc, s_=sae, c=ctx: (xc @ c["v1_f"]).unsqueeze(-1)*c["v1_f"] + ((s_(((xc @ c["Q_f"]) @ c["Mh75"]) * c["sc75"])[0] / c["sc75"]) @ c["Mmh75"]) @ c["Q_f"].T

            fvu_c = float((ctx["Yva"] - yh).pow(2).sum() / ctx["Yva"].pow(2).sum())
            ddt = torch.linalg.eigvalsh(sae.W_dec.detach() @ sae.W_dec.detach().T).clamp(min=1e-8)
            fcond = float(ddt.max() / ddt.min())
            dce, kl = ctx["eval_splice"](rfn)
            print(f"  [{nm:20s}] dCE={dce:.5f} | KL={kl:.5f} | ContFVU={fvu_c:.4f} | k(DDt)={fcond:.1f}", flush=True)
            res_m[nm] = {"dce": dce, "kl": kl, "fvu_c": fvu_c, "fcond": fcond, "posts": {}}
            pmats = fit_posts(ctx["Ytr"], ytr_h, p)
            for pnm, Pm in pmats.items():
                fvu_p = float((ctx["Yva"] - yh @ Pm.T).pow(2).sum() / ctx["Yva"].pow(2).sum())
                if mode == "byp":
                    rfn_p = lambda xc, s_=sae, c=ctx, P_=Pm: (xc @ c["v1_f"]).unsqueeze(-1)*c["v1_f"] + (s_(xc @ c["Q_f"])[0] @ P_.T) @ c["Q_f"].T
                else:
                    rfn_p = lambda xc, s_=sae, c=ctx, P_=Pm: (xc @ c["v1_f"]).unsqueeze(-1)*c["v1_f"] + (((s_(((xc @ c["Q_f"]) @ c["Mh75"]) * c["sc75"])[0] / c["sc75"]) @ c["Mmh75"]) @ P_.T) @ c["Q_f"].T
                dce_p, kl_p = ctx["eval_splice"](rfn_p)
                print(f"    + {pnm:14s}    | dCE={dce_p:.5f} | KL={kl_p:.5f} | ContFVU={fvu_p:.4f}", flush=True)
                res_m[nm]["posts"][pnm] = {"dce": dce_p, "kl": kl_p, "fvu_c": fvu_p}
        out_all[f"highconv_{mname}_L{layer}"] = res_m

    # PART 2: Second-layer check (Pythia-160M Layer 9, w1~78%) + Composed KA0.75+UNTF 3-seed check on Pythia-160M L6 + Folded-decoder sharing!
    print("\n=== PART 2: COMPOSED KA0.75+UNTF & FOLDED-DECODER SHARING (3 seeds, Pythia-160M L6) ===", flush=True)
    ctx = setup_model_layer("EleutherAI/pythia-160m", 6, tr_t, va_t)
    d, p, m = ctx["d"], ctx["p"], 4 * ctx["d"]
    comp_res = {}
    for nm, mode, fp in [("PC1_Bypass_63p1", "byp", 0.0), ("Bypass_KA0.75_UNTF_g2", "ka", 2.0)]:
        D_raw_list, D_fold_list, alive_list, top50_list, ms, post_ms = [], [], [], [], [], []
        for sd in [42, 137, 0]:
            if mode == "byp":
                sae = train_sae(ctx["Ytr"], m, 63, seed=sd, steps=1800, bs=512, lr=1e-3, fp_gamma=fp)
                with torch.no_grad():
                    yh, zva = sae(ctx["Yva"]); ytr_h, _ = sae(ctx["Ytr"])
                    D_y = sae.W_dec.detach()
                rfn = lambda xc, s_=sae, c=ctx: (xc @ c["v1_f"]).unsqueeze(-1)*c["v1_f"] + s_(xc @ c["Q_f"])[0] @ c["Q_f"].T
            else:
                sae = train_sae(ctx["Z75_tr"] * ctx["sc75"], m, 63, seed=sd, steps=1800, bs=512, lr=1e-3, fp_gamma=fp)
                with torch.no_grad():
                    zh, zva = sae((ctx["Yva"] @ ctx["Mh75"]) * ctx["sc75"])
                    yh = (zh / ctx["sc75"]) @ ctx["Mmh75"]
                    ytr_h = (sae(ctx["Z75_tr"] * ctx["sc75"])[0] / ctx["sc75"]) @ ctx["Mmh75"]
                    D_y = (ctx["Mmh75"].T @ sae.W_dec.detach()) / ctx["sc75"]
                rfn = lambda xc, s_=sae, c=ctx: (xc @ c["v1_f"]).unsqueeze(-1)*c["v1_f"] + ((s_(((xc @ c["Q_f"]) @ c["Mh75"]) * c["sc75"])[0] / c["sc75"]) @ c["Mmh75"]) @ c["Q_f"].T
            pmats = fit_posts(ctx["Ytr"], ytr_h, p)
            Pm = pmats["LS_RDP_a1.00"]
            D_full_raw = ctx["Q_f"] @ D_y
            D_full_fold = ctx["Q_f"] @ (Pm @ D_y)
            alive = (zva > 0).float().mean(0) > 1e-3
            # Attribution top-50
            attr = torch.zeros(m)
            for ids, msk in ctx["val_batches"][:3]:
                sv = {}
                def hk(m_, inp_, o_):
                    h0 = o_[0] if isinstance(o_, tuple) else o_
                    with torch.no_grad():
                        xc = h0.float() - ctx["mu_f"]
                        if mode == "byp": xh_y, z_ = sae(xc @ ctx["Q_f"]); xh = (xc @ ctx["v1_f"]).unsqueeze(-1)*ctx["v1_f"] + xh_y @ ctx["Q_f"].T
                        else: zh_, z_ = sae(((xc @ ctx["Q_f"]) @ ctx["Mh75"]) * ctx["sc75"]); xh = (xc @ ctx["v1_f"]).unsqueeze(-1)*ctx["v1_f"] + ((zh_/ctx["sc75"]) @ ctx["Mmh75"]) @ ctx["Q_f"].T
                    hr = (ctx["mu_f"] + xh).to(h0.dtype).detach().requires_grad_(True)
                    sv["hr"] = hr; sv["z"] = z_.detach()
                    return (hr,) + o_[1:] if isinstance(o_, tuple) else hr
                hnd = ctx["block"].register_forward_hook(hk)
                out = ctx["model"](input_ids=ids, attention_mask=msk, use_cache=False)
                mn = msk[:, 1:].bool()
                F.cross_entropy(out.logits[:, :-1, :].float()[mn], ids[:, 1:][mn], reduction="sum").backward()
                g = sv["hr"].grad.detach().float()[msk.bool()]; z_ = sv["z"][msk.bool()]
                attr += ((g @ D_full_raw).abs() * z_).sum(0)
                hnd.remove()
            attr[~alive] = -1.0
            top50 = torch.topk(attr, 50).indices.tolist()
            D_raw_list.append(F.normalize(D_full_raw, dim=0))
            D_fold_list.append(F.normalize(D_full_fold, dim=0))
            alive_list.append(alive); top50_list.append(top50)

            fvu_c = float((ctx["Yva"] - yh).pow(2).sum() / ctx["Yva"].pow(2).sum())
            fvu_p = float((ctx["Yva"] - yh @ Pm.T).pow(2).sum() / ctx["Yva"].pow(2).sum())
            ddt = torch.linalg.eigvalsh(sae.W_dec.detach() @ sae.W_dec.detach().T).clamp(min=1e-8)
            dce, kl = ctx["eval_splice"](rfn)
            if mode == "byp":
                rfn_p = lambda xc, s_=sae, c=ctx, P_=Pm: (xc @ c["v1_f"]).unsqueeze(-1)*c["v1_f"] + (s_(xc @ c["Q_f"])[0] @ P_.T) @ c["Q_f"].T
            else:
                rfn_p = lambda xc, s_=sae, c=ctx, P_=Pm: (xc @ c["v1_f"]).unsqueeze(-1)*c["v1_f"] + (((s_(((xc @ c["Q_f"]) @ c["Mh75"]) * c["sc75"])[0] / c["sc75"]) @ c["Mmh75"]) @ P_.T) @ c["Q_f"].T
            dce_p, kl_p = ctx["eval_splice"](rfn_p)
            ms.append({"dce": dce, "kl": kl, "fvu_c": fvu_c, "fcond": float(ddt.max()/ddt.min())})
            post_ms.append({"dce": dce_p, "kl": kl_p, "fvu_c": fvu_p})

        def sh_stats(D_list):
            t50, dsh = [], []
            for i in range(3):
                for j in range(3):
                    if i == j: continue
                    mc = (D_list[i].T @ D_list[j]).max(1).values
                    sh = (mc >= 0.7).float()
                    t50.append(float(sh[top50_list[i]].mean()))
                    dsh.append(float(sh[alive_list[i]].mean()))
            return float(np.mean(t50)), float(np.mean(dsh))

        t50_r, dsh_r = sh_stats(D_raw_list)
        t50_f, dsh_f = sh_stats(D_fold_list)
        print(f"  [{nm:22s}] RAW:  dCE={np.mean([x['dce'] for x in ms]):.5f} | KL={np.mean([x['kl'] for x in ms]):.5f} | ContFVU={np.mean([x['fvu_c'] for x in ms]):.4f} | Top50Sh={t50_r*100:.1f}% | DictSh={dsh_r*100:.1f}% | k(DDt)={np.mean([x['fcond'] for x in ms]):.1f}", flush=True)
        print(f"  [{nm:22s}] FOLD: dCE={np.mean([x['dce'] for x in post_ms]):.5f} | KL={np.mean([x['kl'] for x in post_ms]):.5f} | ContFVU={np.mean([x['fvu_c'] for x in post_ms]):.4f} | Top50Sh={t50_f*100:.1f}% | DictSh={dsh_f*100:.1f}%", flush=True)
        comp_res[nm] = {"raw": ms, "fold": post_ms, "top50_raw": t50_r, "dict_raw": dsh_r, "top50_fold": t50_f, "dict_fold": dsh_f}
    out_all["composed_pythia_L6"] = comp_res

    # PART 3: Second-layer generalization (Pythia-160M Layer 9)
    print("\n=== PART 3: LAYER GENERALIZATION (Pythia-160M Layer 9) ===", flush=True)
    ctx9 = setup_model_layer("EleutherAI/pythia-160m", 9, tr_t, va_t)
    d, p, m = ctx9["d"], ctx9["p"], 4 * ctx9["d"]
    print(f"Pythia-160M L9: w1={ctx9['w1']*100:.2f}%, clean CE={ctx9['ce_clean']:.5f}", flush=True)
    res9 = {}
    for nm, mode, fp in [("PC1_Bypass_63p1", "byp", 0.0), ("Bypass_UNTF_g1.5", "byp", 1.5), ("Bypass_KA0.75_MCF", "ka", 0.0)]:
        if mode == "byp":
            sae = train_sae(ctx9["Ytr"], m, 63, seed=42, steps=1800, bs=512, lr=1e-3, fp_gamma=fp)
            with torch.no_grad(): yh, _ = sae(ctx9["Yva"]); ytr_h, _ = sae(ctx9["Ytr"])
            rfn = lambda xc, s_=sae, c=ctx9: (xc @ c["v1_f"]).unsqueeze(-1)*c["v1_f"] + s_(xc @ c["Q_f"])[0] @ c["Q_f"].T
        else:
            sae = train_sae(ctx9["Z75_tr"] * ctx9["sc75"], m, 63, seed=42, steps=1800, bs=512, lr=1e-3, fp_gamma=fp)
            with torch.no_grad():
                yh = (sae((ctx9["Yva"] @ ctx9["Mh75"]) * ctx9["sc75"])[0] / ctx9["sc75"]) @ ctx9["Mmh75"]
                ytr_h = (sae(ctx9["Z75_tr"] * ctx9["sc75"])[0] / ctx9["sc75"]) @ ctx9["Mmh75"]
            rfn = lambda xc, s_=sae, c=ctx9: (xc @ c["v1_f"]).unsqueeze(-1)*c["v1_f"] + ((s_(((xc @ c["Q_f"]) @ c["Mh75"]) * c["sc75"])[0] / c["sc75"]) @ c["Mmh75"]) @ c["Q_f"].T
        fvu_c = float((ctx9["Yva"] - yh).pow(2).sum() / ctx9["Yva"].pow(2).sum())
        dce, kl = ctx9["eval_splice"](rfn)
        print(f"  [{nm:20s}] dCE={dce:.5f} | KL={kl:.5f} | ContFVU={fvu_c:.4f}", flush=True)
        res9[nm] = {"dce": dce, "kl": kl, "fvu_c": fvu_c, "posts": {}}
        pmats = fit_posts(ctx9["Ytr"], ytr_h, p)
        for pnm in ["Scalar", "LinearLS", "LS_RDP_a0.45", "LS_RDP_a1.00"]:
            Pm = pmats[pnm]
            fvu_p = float((ctx9["Yva"] - yh @ Pm.T).pow(2).sum() / ctx9["Yva"].pow(2).sum())
            if mode == "byp":
                rfn_p = lambda xc, s_=sae, c=ctx9, P_=Pm: (xc @ c["v1_f"]).unsqueeze(-1)*c["v1_f"] + (s_(xc @ c["Q_f"])[0] @ P_.T) @ c["Q_f"].T
            else:
                rfn_p = lambda xc, s_=sae, c=ctx9, P_=Pm: (xc @ c["v1_f"]).unsqueeze(-1)*c["v1_f"] + (((s_(((xc @ c["Q_f"]) @ c["Mh75"]) * c["sc75"])[0] / c["sc75"]) @ c["Mmh75"]) @ P_.T) @ c["Q_f"].T
            dce_p, kl_p = ctx9["eval_splice"](rfn_p)
            print(f"    + {pnm:14s}    | dCE={dce_p:.5f} | KL={kl_p:.5f} | ContFVU={fvu_p:.4f}", flush=True)
            res9[nm]["posts"][pnm] = {"dce": dce_p, "kl": kl_p, "fvu_c": fvu_p}
    out_all["pythia_L9"] = res9

    with open(r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-sae-massive-activations\exp3_verify.json", "w") as f:
        json.dump(out_all, f, indent=2)
    print(f"\nALL VERIFICATION COMPLETE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
