import os
import math
import time
import json
import glob
import random
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)

REPO = "m-a-p/1.3B-100B-GatedDeltaNet-pure"
local_dir = snapshot_download(REPO, allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model"])
with open(os.path.join(local_dir, "config.json")) as f:
    cfg = json.load(f)
tokenizer = AutoTokenizer.from_pretrained(local_dir)

state_dict = {}
for sf in sorted(glob.glob(os.path.join(local_dir, "*.safetensors"))):
    state_dict.update(load_file(sf, device="cpu"))


def gdn_chunkwise_fp32(q, k, v, g_log, beta, scale=None, chunk_size=64):
    orig_dtype = q.dtype
    q, k, v, g_log, beta = q.float(), k.float(), v.float(), g_log.float(), beta.float()
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    if scale is None:
        scale = Dk ** -0.5
    q = q * scale

    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g_log = F.pad(g_log, (0, pad), value=0.0)
        beta = F.pad(beta, (0, pad), value=0.0)
    T_pad = q.shape[2]
    N, C = T_pad // chunk_size, chunk_size

    qc, kc, vc = q.view(B, H, N, C, Dk), k.view(B, H, N, C, Dk), v.view(B, H, N, C, Dv)
    glc, bc = g_log.view(B, H, N, C), beta.view(B, H, N, C)

    cum_g = torch.cumsum(glc, dim=-1)
    g_exp = torch.exp(cum_g)
    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_incl = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)

    diff_g = cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)
    G_strict = torch.exp(diff_g.masked_fill(~tril_strict, -1e9)) * tril_strict
    G_incl = torch.exp(diff_g.masked_fill(~tril_incl, -1e9)) * tril_incl

    KK = torch.matmul(kc, kc.transpose(-1, -2))
    M = torch.eye(C, device=q.device, dtype=torch.float32) + bc.unsqueeze(-1) * G_strict * KK
    rhs = torch.cat([bc.unsqueeze(-1) * vc, (bc * g_exp).unsqueeze(-1) * kc], dim=-1)
    sol = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
    U, P = sol[..., :Dv], sol[..., Dv:]

    QK_G = torch.matmul(qc, kc.transpose(-1, -2)) * G_incl
    g_end = g_exp[..., -1:]
    k_scaled = kc * torch.exp(cum_g[..., -1:] - cum_g).unsqueeze(-1)

    S = q.new_zeros(B, H, Dk, Dv)
    outs = []
    for c in range(N):
        Wc = U[:, :, c] - torch.matmul(P[:, :, c], S)
        oc = g_exp[:, :, c].unsqueeze(-1) * torch.matmul(qc[:, :, c], S) + torch.matmul(QK_G[:, :, c], Wc)
        outs.append(oc)
        S = g_end[:, :, c].unsqueeze(-1) * S + torch.matmul(k_scaled[:, :, c].transpose(-1, -2), Wc)

    return torch.cat(outs, dim=2)[:, :, :T, :].to(orig_dtype), S


def rms_norm(x, weight, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


class PureGDN:
    def __init__(self, cfg, sd):
        self.L, self.H, self.D = cfg["num_hidden_layers"], cfg["num_heads"], cfg["head_dim"]
        self.eps = cfg.get("norm_eps", 1e-6)
        self.w = {}
        for k, v in sd.items():
            dt = torch.float32 if any(s in k for s in ["A_log", "dt_bias", ".D", "norm"]) else torch.float16
            self.w[k] = v.to(device=device, dtype=dt)

    def short_conv(self, x, w_conv):
        if w_conv.ndim == 2:
            w_conv = w_conv.unsqueeze(1)
        K = w_conv.shape[-1]
        return F.silu(F.conv1d(x.transpose(1, 2), w_conv, padding=K - 1, groups=x.shape[-1])[..., :x.shape[1]].transpose(1, 2))

    @torch.no_grad()
    def forward(self, input_ids, record_all=False):
        x = F.embedding(input_ids, self.w["model.embeddings.weight"])
        B, T, C = x.shape
        H, D = self.H, self.D
        rec = {}
        for i in range(self.L):
            p = f"model.layers.{i}."
            h = rms_norm(x, self.w[p + "attn_norm.weight"], self.eps)
            q = self.short_conv(F.linear(h, self.w[p + "attn.q_proj.weight"]), self.w[p + "attn.q_conv1d.weight"])
            k = self.short_conv(F.linear(h, self.w[p + "attn.k_proj.weight"]), self.w[p + "attn.k_conv1d.weight"])
            v = self.short_conv(F.linear(h, self.w[p + "attn.v_proj.weight"]), self.w[p + "attn.v_conv1d.weight"])
            q = F.normalize(q.view(B, T, H, D).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(torch.float16)
            k = F.normalize(k.view(B, T, H, D).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(torch.float16)
            v = v.view(B, T, H, D).transpose(1, 2)

            a_val = F.linear(h, self.w[p + "attn.a_proj.weight"]).float()
            g_log = (-torch.exp(self.w[p + "attn.A_log"]) * F.softplus(a_val + self.w[p + "attn.dt_bias"])).transpose(1, 2)
            beta = torch.sigmoid(F.linear(h, self.w[p + "attn.b_proj.weight"]).float()).transpose(1, 2)

            o, _ = gdn_chunkwise_fp32(q, k, v, g_log, beta, scale=D ** -0.5, chunk_size=64)
            if record_all:
                rec[i] = {"q": q.float().cpu(), "k": k.float().cpu(), "v": v.float().cpu(),
                          "g_log": g_log.float().cpu(), "beta": beta.float().cpu()}
            o = rms_norm(o.transpose(1, 2).contiguous(), self.w[p + "attn.o_norm.weight"], self.eps)
            g_out = F.linear(h, self.w[p + "attn.g_proj.weight"]).view(B, T, H, D)
            x = x + F.linear((o.float() * F.silu(g_out.float())).to(torch.float16).view(B, T, C), self.w[p + "attn.o_proj.weight"])
            hm = rms_norm(x, self.w[p + "mlp_norm.weight"], self.eps)
            mlp_out = F.linear((F.silu(F.linear(hm, self.w[p + "mlp.gate_proj.weight"]).float()) *
                                F.linear(hm, self.w[p + "mlp.up_proj.weight"]).float()).to(torch.float16),
                               self.w[p + "mlp.down_proj.weight"])
            x = x + mlp_out
        x = rms_norm(x, self.w["model.norm.weight"], self.eps)
        return F.linear(x, self.w["lm_head.weight"]), rec


model = PureGDN(cfg, state_dict)

# Build clean single-token pools: proper-cased names / cities / concrete nouns
vocab = tokenizer.get_vocab()
cap_words = []
for tok_str, tok_id in sorted(vocab.items(), key=lambda kv: kv[1]):
    if tok_str.startswith("\u2581") and 5 <= len(tok_str) <= 9:
        w = tok_str[1:]
        if w[0].isupper() and w[1:].islower() and w.isalpha() and w.isascii():
            rt = tokenizer.encode(" " + w, add_special_tokens=False)
            if len(rt) == 1 and rt[0] == tok_id:
                cap_words.append((w, tok_id))

rng_p = random.Random(2026)
rng_p.shuffle(cap_words)
k_pool, v_pool = cap_words[:150], cap_words[150:300]
print(f"Capitalized single-token pool: {len(cap_words)} -> sample keys={[w for w,_ in k_pool[:6]]}, vals={[w for w,_ in v_pool[:6]]}", flush=True)

# Test 4 prompt formats at M=4, 16, 32, 64 to find which format gives cleanest high-SNR base model recall!
formats = {
    "kv_colon": (
        lambda pairs: "Dictionary:\n" + "\n".join(f"{k}: {v}" for k, v in pairs) + "\n\nLookup:\n",
        lambda k: f"{k}:"
    ),
    "kv_arrow": (
        lambda pairs: "\n".join(f"{k} -> {v}" for k, v in pairs) + "\n",
        lambda k: f"{k} ->"
    ),
    "kv_eq": (
        lambda pairs: "\n".join(f"{k} = {v}" for k, v in pairs) + "\n",
        lambda k: f"{k} ="
    ),
    "kv_repeat_2shot": (
        lambda pairs: "List of pairs:\n" + "\n".join(f"Key {k} maps to {v}." for k, v in pairs) +
                      f"\nRecall:\nKey {pairs[-1][0]} maps to {pairs[-1][1]}.\n",
        lambda k: f"Key {k} maps to"
    ),
}

print("\n=== Format Calibration (M=4, 16, 32, 64) ===", flush=True)
for fname, (mk_pref, mk_q) in formats.items():
    for M in [4, 16, 32, 64]:
        rng = random.Random(100 + M)
        corr, tot, nlls = 0, 0, []
        bins = {0: [], 1: [], 2: []}
        for tr in range(8):
            ck = rng.sample(k_pool, M)
            cv = rng.sample(v_pool, M)
            pairs = [(k, v) for (k, _), (v, _) in zip(ck, cv)]
            pref = mk_pref(pairs)
            # Exclude last item for kv_repeat_2shot since it's the 1-shot demo
            max_idx = M - 2 if fname == "kv_repeat_2shot" else M - 1
            q_idxs = sorted(set([int(i * max_idx / 5) for i in range(6)]))
            prompts = [pref + mk_q(ck[qi][0]) for qi in q_idxs]
            enc = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
            lens = [len(e) for e in enc]
            if len(set(lens)) == 1:
                lg, _ = model.forward(torch.tensor(enc, device=device))
                last_lg = lg[:, -1].float()
            else:
                last_lg = torch.stack([model.forward(torch.tensor([e], device=device))[0][0, -1].float() for e in enc])
            lp = F.log_softmax(last_lg, dim=-1)
            preds = last_lg.argmax(dim=-1)
            for j, qi in enumerate(q_idxs):
                tid = cv[qi][1]
                ok = int(preds[j].item() == tid)
                corr += ok
                tot += 1
                nlls.append(-lp[j, tid].item())
                bins[min(2, int(3 * qi / M))].append(ok)
        print(f"  {fname:16s} M={M:2d} (T~{max(lens):4d}) | acc={corr/tot:.3f} "
              f"(e={sum(bins[0])/max(1,len(bins[0])):.2f}, m={sum(bins[1])/max(1,len(bins[1])):.2f}, l={sum(bins[2])/max(1,len(bins[2])):.2f}) "
              f"| nll={sum(nlls)/len(nlls):.2f}", flush=True)

# Now inspect PER-HEAD statistics on the best format (kv_eq) at M=32!
print("\n=== Per-Head Retrieval & Interference Profile (kv_eq, M=32) ===", flush=True)
rng = random.Random(555)
M = 32
ck = rng.sample(k_pool, M)
cv = rng.sample(v_pool, M)
tok_ids = [tokenizer.bos_token_id]
key_pos, val_pos = [], []
eq_toks = tokenizer.encode(" =", add_special_tokens=False)
nl_toks = tokenizer.encode("\n", add_special_tokens=False)
for i_f, ((ks, ki), (vs, vi)) in enumerate(zip(ck, cv)):
    if i_f > 0:
        tok_ids.extend(nl_toks)
    key_pos.append(len(tok_ids))
    tok_ids.append(ki)
    tok_ids.extend(eq_toks)
    val_pos.append(len(tok_ids))
    tok_ids.append(vi)
tok_ids.extend(nl_toks)
T_pref = len(tok_ids)
# Query fact #5 (early)
qf = 5
q_tail = [ck[qf][1]] + eq_toks
q_pos = T_pref + len(q_tail) - 1
full_ids = torch.tensor([tok_ids + q_tail], device=device)
lg, rec = model.forward(full_ids, record_all=True)
pred_tok = tokenizer.decode([lg[0, -1].argmax().item()])
p_tgt = F.softmax(lg[0, -1].float(), dim=-1)[cv[qf][1]].item()
print(f"Target={cv[qf][0]!r}, Pred={pred_tok!r}, P(target)={p_tgt:.4f}, T_pref={T_pref}", flush=True)

# Find top-15 heads by query-to-matching-fact-key selectivity: q[q_pos] @ k[val_pos[qf]] - mean_{j!=qf} q[q_pos] @ k[val_pos[j]]
val_idx = torch.tensor(val_pos)
head_rows = []
for li in range(model.L):
    d = rec[li]
    q, k, v = d["q"][0], d["k"][0], d["v"][0]
    alpha = torch.exp(d["g_log"][0])
    beta = d["beta"][0]
    for hi in range(model.H):
        kv_k = k[hi, val_idx]      # (M, D)
        kv_v = v[hi, val_idx]      # (M, D)
        qv = q[hi, q_pos]          # (D,)
        scores = kv_k @ qv         # (M,)
        sel = (scores[qf] - (scores.sum() - scores[qf]) / (M - 1)).item()
        # Also check alignment with key_pos[qf] and eq_pos (val_pos[qf] - 1)
        eq_idx = val_idx - 1
        scores_eq = k[hi, eq_idx] @ qv
        sel_eq = (scores_eq[qf] - (scores_eq.sum() - scores_eq[qf]) / (M - 1)).item()

        a_med = alpha[hi, :T_pref].median().item()
        a_mean = alpha[hi, :T_pref].mean().item()
        b_mean = beta[hi, :T_pref].mean().item()
        # Coherence of fact keys
        G = kv_k @ kv_k.T
        coh = G.abs().masked_select(~torch.eye(M, dtype=torch.bool)).mean().item()
        # GDN vs noDecay vs LS_all on this head
        _, S_act = gdn_chunkwise_fp32(
            q[None, hi:hi+1, :T_pref].to(device), k[None, hi:hi+1, :T_pref].to(device), v[None, hi:hi+1, :T_pref].to(device),
            d["g_log"][:, hi:hi+1, :T_pref].to(device), d["beta"][:, hi:hi+1, :T_pref].to(device), scale=1.0, chunk_size=64
        )
        _, S_nd = gdn_chunkwise_fp32(
            q[None, hi:hi+1, :T_pref].to(device), k[None, hi:hi+1, :T_pref].to(device), v[None, hi:hi+1, :T_pref].to(device),
            torch.zeros_like(d["g_log"][:, hi:hi+1, :T_pref]).to(device), d["beta"][:, hi:hi+1, :T_pref].to(device), scale=1.0, chunk_size=64
        )
        K_a, V_a, w_a = k[hi, :T_pref], v[hi, :T_pref], beta[hi, :T_pref, None]
        S_ls = torch.linalg.solve((K_a * w_a).T @ K_a + 1e-2 * torch.eye(model.D), (K_a * w_a).T @ V_a)
        c_act = F.cosine_similarity(kv_k @ S_act[0, 0].cpu(), kv_v, dim=-1).mean().item()
        c_nd = F.cosine_similarity(kv_k @ S_nd[0, 0].cpu(), kv_v, dim=-1).mean().item()
        c_ls = F.cosine_similarity(kv_k @ S_ls, kv_v, dim=-1).mean().item()
        head_rows.append((max(sel, sel_eq), sel, sel_eq, li, hi, a_med, b_mean, coh, c_act, c_nd, c_ls))

head_rows.sort(reverse=True)
print("Top 15 retrieval-selective heads (sorted by q-k selectivity):", flush=True)
for best_s, sel, sel_eq, li, hi, am, bm, coh, ca, cnd, cls in head_rows[:15]:
    print(f"  L{li:02d}H{hi} | sel(val/eq)={sel:+.3f}/{sel_eq:+.3f} | a_med={am:.4f} b={bm:.3f} coh={coh:.3f} | cos(GDN={ca:.3f}, noDecay={cnd:.3f}, LS={cls:.3f})", flush=True)

# Also print distribution of alpha_median across all 192 heads
a_meds = sorted([r[5] for r in head_rows], reverse=True)
print(f"\nAcross all 192 heads: count(a_med > 0.99)={sum(x>0.99 for x in a_meds)}, "
      f"count(a_med > 0.95)={sum(x>0.95 for x in a_meds)}, count(a_med > 0.90)={sum(x>0.90 for x in a_meds)}", flush=True)
print(f"Top 10 a_med heads: {[round(x, 4) for x in a_meds[:10]]}", flush=True)
