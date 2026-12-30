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


def chol_solve(A, B):
    L = torch.linalg.cholesky(A)
    Y = torch.linalg.solve_triangular(L, B, upper=False)
    return torch.linalg.solve_triangular(L.transpose(-1, -2), Y, upper=True)


def fd_compress_gpu(A, rank):
    *batch, m, d = A.shape
    if m <= rank:
        return A
    G = torch.matmul(A, A.transpose(-1, -2))
    eye_m = torch.eye(m, device=A.device, dtype=A.dtype)
    evals, evecs = torch.linalg.eigh(G + 1e-7 * eye_m)
    top_vals = evals[..., -(rank + 1):].flip(-1)
    top_vecs = evecs[..., -(rank + 1):].flip(-1)
    tau = top_vals[..., rank:rank + 1].clamp(min=0.0)
    lam_r = top_vals[..., :rank].clamp(min=1e-8)
    U_r = top_vecs[..., :rank]
    scale = torch.sqrt(((lam_r - tau).clamp(min=0.0)) / lam_r)
    return torch.matmul(U_r.transpose(-1, -2), A) * scale.unsqueeze(-1)


def gdn_chunkwise(q, k, v, g_log, beta, scale=None, chunk_size=64):
    orig_dtype = q.dtype
    q, k, v, g_log, beta = q.float(), k.float(), v.float(), g_log.float(), beta.float()
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    if scale is None:
        scale = Dk ** -0.5
    q = q * scale
    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad > 0:
        q, k, v = F.pad(q, (0, 0, 0, pad)), F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad))
        g_log, beta = F.pad(g_log, (0, pad), value=0.0), F.pad(beta, (0, pad), value=0.0)
    N, C = q.shape[2] // chunk_size, chunk_size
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
    M = torch.eye(C, device=q.device) + bc.unsqueeze(-1) * G_strict * KK
    sol = torch.linalg.solve_triangular(M, torch.cat([bc.unsqueeze(-1) * vc, (bc * g_exp).unsqueeze(-1) * kc], dim=-1), upper=False, unitriangular=True)
    U, P = sol[..., :Dv], sol[..., Dv:]
    QK_G = torch.matmul(qc, kc.transpose(-1, -2)) * G_incl
    g_end = g_exp[..., -1:]
    k_scaled = kc * torch.exp(cum_g[..., -1:] - cum_g).unsqueeze(-1)
    S = q.new_zeros(B, H, Dk, Dv)
    outs = []
    for c in range(N):
        Wc = U[:, :, c] - torch.matmul(P[:, :, c], S)
        outs.append(g_exp[:, :, c].unsqueeze(-1) * torch.matmul(qc[:, :, c], S) + torch.matmul(QK_G[:, :, c], Wc))
        S = g_end[:, :, c].unsqueeze(-1) * S + torch.matmul(k_scaled[:, :, c].transpose(-1, -2), Wc)
    return torch.cat(outs, dim=2)[:, :, :T, :].to(orig_dtype), S


def causal_rapa_chunkwise(q, k, v, g_log, beta, scale=None, chunk_size=64, delta=0.25, alpha_gate=0.0):
    """
    Decay-Aligned Causal Cholesky R-APA.
    If alpha_gate > 0: smoothly/causally falls back to GDN on fast-decay heads where chunk-mean alpha < alpha_gate!
    Strictly causal: per-chunk gating uses ONLY chunk's own causal cumulative alpha? Wait: to be 100% token-causal,
    if we gate per-head using a running causal EMA of alpha up to chunk c-1 (or blend delta_t = delta_long*a_t + delta_short*(1-a_t)),
    token j NEVER sees tokens > j!
    Here: per-token causal adaptive ridge delta_t!
      If alpha_gate > 0: compute causal prefix mean alpha_hat_t (or use instantaneous alpha_t = exp(g_log_t)):
      On fast-decay tokens/heads (alpha_t << 1), blend toward GDN-matched diagonal (1 - beta + delta*beta)!
      Wait: check! Let rho_t = sigmoid(20 * (alpha_t - alpha_gate)) in (0, 1) (100% token-causal!).
      Actually, even simpler: on ANY token t, let M_diag_t = rho_t * delta + (1 - rho_t) * (1 - beta_t + delta * beta_t)...
      Wait: let's test BOTH (a) per-token causal alpha-gated diagonal AND (b) per-chunk causal running-EMA gating!
    """
    orig_dtype = q.dtype
    q, k, v, g_log, beta = q.float(), k.float(), v.float(), g_log.float(), beta.float()
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    if scale is None:
        scale = Dk ** -0.5
    q = q * scale
    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad > 0:
        q, k, v = F.pad(q, (0, 0, 0, pad)), F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad))
        g_log, beta = F.pad(g_log, (0, pad), value=0.0), F.pad(beta, (0, pad), value=0.0)
    N, C = q.shape[2] // chunk_size, chunk_size
    qc, kc, vc = q.view(B, H, N, C, Dk), k.view(B, H, N, C, Dk), v.view(B, H, N, C, Dv)
    glc, bc = g_log.view(B, H, N, C), beta.view(B, H, N, C)
    cum_g = torch.cumsum(glc, dim=-1)
    g_exp = torch.exp(cum_g)
    tril_incl = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)
    diff_g = cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)
    G_incl = torch.exp(diff_g.masked_fill(~tril_incl, -1e9)) * tril_incl
    E_sym = torch.exp(-diff_g.abs())

    KK = torch.matmul(kc, kc.transpose(-1, -2)) * E_sym
    if alpha_gate > 0.0:
        # Per-token causal alpha: exp(glc). When alpha < alpha_gate, smoothly raise effective delta toward (1-beta)/beta!
        # Using M = diag(d_t) + B^{1/2} KK B^{1/2} where:
        #   long-range (rho=1): d_t = delta  (ridge R-APA!)
        #   local (rho=0):      d_t = 1 - bc + delta*bc  (GDN-matched diagonal!)
        alpha_tok = torch.exp(glc)
        rho = torch.sigmoid(15.0 * (alpha_tok - alpha_gate))  # (B, H, N, C) in (0, 1), strictly causal!
        d_diag = (rho * delta + (1.0 - rho) * (1.0 - bc + delta * bc)).clamp(min=1e-4)
        sb = torch.sqrt(bc.clamp(min=0.0))
        M = torch.diag_embed(d_diag) + (sb.unsqueeze(-1) * KK * sb.unsqueeze(-2))
    else:
        sb = torch.sqrt((bc / delta).clamp(min=0.0))
        M = torch.eye(C, device=q.device) + (sb.unsqueeze(-1) * KK * sb.unsqueeze(-2))

    L = torch.linalg.cholesky(M)
    packed = torch.cat([kc * sb.unsqueeze(-1), vc * sb.unsqueeze(-1), kc * (sb * g_exp).unsqueeze(-1)], dim=-1)
    sol = torch.linalg.solve_triangular(L, packed, upper=False)
    Kt_orth, Vt_orth, Kg_orth = sol[..., :Dk], sol[..., Dk:Dk + Dv], sol[..., Dk + Dv:]

    QKt_G = torch.matmul(qc, Kt_orth.transpose(-1, -2)) * G_incl
    g_end = g_exp[..., -1:]
    Kt_scaled = Kt_orth * torch.exp(cum_g[..., -1:] - cum_g).unsqueeze(-1)

    S = q.new_zeros(B, H, Dk, Dv)
    outs = []
    for c in range(N):
        E_orth = Vt_orth[:, :, c] - torch.matmul(Kg_orth[:, :, c], S)
        outs.append(g_exp[:, :, c].unsqueeze(-1) * torch.matmul(qc[:, :, c], S) + torch.matmul(QKt_G[:, :, c], E_orth))
        S = g_end[:, :, c].unsqueeze(-1) * S + torch.matmul(Kt_scaled[:, :, c].transpose(-1, -2), E_orth)
    return torch.cat(outs, dim=2)[:, :, :T, :].to(orig_dtype), S


def decay_woodbury_rls_gpu(q, k, v, g_log, beta, scale=None, chunk_size=64, delta=0.25, rank=16, alpha_gate=0.0):
    """
    100% GPU-native Decay-Aligned Zero-Windup FD-SON (rank > 0) and Block-SMI (rank == 0).
    If alpha_gate > 0: per-token causal adaptive diagonal blending:
      On long-range tokens (alpha_t > alpha_gate): ridge delta (full global whitening & recall boost).
      On local-syntax tokens (alpha_t < alpha_gate): GDN-matched diagonal (preserves local LM perplexity!).
    Strictly per-token causal!
    """
    orig_dtype = q.dtype
    q, k, v, g_log, beta = q.float(), k.float(), v.float(), g_log.float(), beta.float()
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    if scale is None:
        scale = Dk ** -0.5
    q = q * scale
    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad > 0:
        q, k, v = F.pad(q, (0, 0, 0, pad)), F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad))
        g_log, beta = F.pad(g_log, (0, pad), value=0.0), F.pad(beta, (0, pad), value=0.0)
    N, C = q.shape[2] // chunk_size, chunk_size

    qc, kc, vc = q.view(B, H, N, C, Dk), k.view(B, H, N, C, Dk), v.view(B, H, N, C, Dv)
    glc, bc = g_log.view(B, H, N, C), beta.view(B, H, N, C)
    cum_g = torch.cumsum(glc, dim=-1)
    g_exp = torch.exp(cum_g)
    tril_incl = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)
    diff_g = cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)
    G_incl = torch.exp(diff_g.masked_fill(~tril_incl, -1e9)) * tril_incl
    E_sym = torch.exp(-diff_g.abs())

    eye_C = torch.eye(C, device=q.device)
    eye_D = torch.eye(Dk, device=q.device)
    eye_r = torch.eye(rank, device=q.device) if rank > 0 else None

    S = q.new_zeros(B, H, Dk, Dv)
    C_cov = q.new_zeros(B, H, Dk, Dk) if rank == 0 else None
    B_sketch = q.new_zeros(B, H, rank, Dk) if rank > 0 else None

    outs = []
    for c in range(N):
        qc_i, kc_i, vc_i = qc[:, :, c], kc[:, :, c], vc[:, :, c]
        bc_i, ge_i, cg_i = bc[:, :, c], g_exp[:, :, c], cum_g[:, :, c]
        g_end = ge_i[..., -1:]
        ratio_end = torch.exp(cg_i[..., -1:] - cg_i)

        if rank == 0:
            R_prev = delta * eye_D + g_end.unsqueeze(-1) * C_cov
            P_K = chol_solve(R_prev, kc_i.transpose(-1, -2))
        else:
            B_eff = torch.sqrt(g_end.clamp(min=0.0)).unsqueeze(-1) * B_sketch
            X = kc_i.transpose(-1, -2)
            BX = torch.matmul(B_eff, X)
            BBt = torch.matmul(B_eff, B_eff.transpose(-1, -2))
            sol_r = chol_solve(delta * eye_r + BBt, BX)
            P_K = (X - torch.matmul(B_eff.transpose(-1, -2), sol_r)) / delta

        # Optional per-token causal local/long-range diagonal blend
        if alpha_gate > 0.0:
            # Notice: in standard Woodbury, M = I_C + B^{1/2} (K P_prev K^T) B^{1/2} where P_prev = (delta I + C)^{-1}.
            # On orthogonal keys with C=0, K P_prev K^T = 1/delta, so M = 1 + beta/delta => step = beta/(delta + beta).
            # If we replace the I_C diagonal with diag(d_rel) where:
            #   long-range (rho=1): d_rel = 1.0  -> step = beta / (delta + beta)
            #   local (rho=0):      d_rel = (1 - beta + delta*beta) / delta -> step = beta / (1 + delta*beta) ~ beta (exact GDN!)
            alpha_tok = torch.exp(glc[:, :, c])
            rho = torch.sigmoid(15.0 * (alpha_tok - alpha_gate))
            d_rel = (rho * 1.0 + (1.0 - rho) * ((1.0 - bc_i + delta * bc_i) / delta)).clamp(min=1e-4)
            sw = torch.sqrt(bc_i.clamp(min=0.0))
            KPK = torch.matmul(kc_i, P_K) * E_sym[:, :, c]
            M = torch.diag_embed(d_rel) + (sw.unsqueeze(-1) * KPK * sw.unsqueeze(-2))
        else:
            sw = torch.sqrt(bc_i.clamp(min=0.0))
            KPK = torch.matmul(kc_i, P_K) * E_sym[:, :, c]
            M = eye_C + (sw.unsqueeze(-1) * KPK * sw.unsqueeze(-2))

        L = torch.linalg.cholesky(M)
        Z_in = P_K.transpose(-1, -2) * sw.unsqueeze(-1)
        resid = (vc_i - ge_i.unsqueeze(-1) * torch.matmul(kc_i, S)) * sw.unsqueeze(-1)
        sol = torch.linalg.solve_triangular(L, torch.cat([Z_in, resid], dim=-1), upper=False)
        Z_orth, E_orth = sol[..., :Dk], sol[..., Dk:]

        QZ_G = torch.matmul(qc_i, Z_orth.transpose(-1, -2)) * G_incl[:, :, c]
        outs.append(ge_i.unsqueeze(-1) * torch.matmul(qc_i, S) + torch.matmul(QZ_G, E_orth))
        S = g_end.unsqueeze(-1) * S + torch.matmul((Z_orth * ratio_end.unsqueeze(-1)).transpose(-1, -2), E_orth)

        # Update covariance/sketch (note: for local tokens where g_end ~ 0, B_eff & C_cov decay to 0 automatically!)
        K_dec = kc_i * torch.sqrt((bc_i * ratio_end).clamp(min=0.0)).unsqueeze(-1)
        if rank == 0:
            C_cov = g_end.unsqueeze(-1) * C_cov + torch.matmul(K_dec.transpose(-1, -2), K_dec)
        else:
            B_sketch = fd_compress_gpu(torch.cat([B_eff, K_dec], dim=-2), rank=rank)

    return torch.cat(outs, dim=2)[:, :, :T, :].to(orig_dtype), S


# Quick causality check on alpha_gate > 0 before loading model!
torch.manual_seed(0)
_q = F.normalize(torch.randn(1, 2, 130, 64, device=device), dim=-1)
_k = F.normalize(torch.randn(1, 2, 130, 64, device=device), dim=-1)
_v = torch.randn(1, 2, 130, 64, device=device)
_gl = -0.05 * torch.rand(1, 2, 130, device=device)
_b = torch.rand(1, 2, 130, device=device) * 0.8 + 0.1
_k2, _v2 = _k.clone(), _v.clone()
_k2[:, :, 70] = F.normalize(torch.randn(1, 2, 64, device=device), dim=-1)
_v2[:, :, 70] = torch.randn(1, 2, 64, device=device) * 5.0
for nm, fn in [
    ("R-APA+agate", lambda k_, v_: causal_rapa_chunkwise(_q, k_, v_, _gl, _b, chunk_size=64, delta=0.25, alpha_gate=0.80)),
    ("FD-SON+agate", lambda k_, v_: decay_woodbury_rls_gpu(_q, k_, v_, _gl, _b, chunk_size=64, delta=0.25, rank=16, alpha_gate=0.80)),
]:
    o1, _ = fn(_k, _v)
    o2, _ = fn(_k2, _v2)
    err = (o1[:, :, :70] - o2[:, :, :70]).abs().max().item()
    print(f"[Causality Check] {nm:14s}: prefix_diff={err:.2e}", flush=True)
    assert err < 1e-6

# Load 1.3B model
REPO = "m-a-p/1.3B-100B-GatedDeltaNet-pure"
local_dir = snapshot_download(REPO, allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model"])
with open(os.path.join(local_dir, "config.json")) as f:
    cfg = json.load(f)
tokenizer = AutoTokenizer.from_pretrained(local_dir)
state_dict = {}
for sf in sorted(glob.glob(os.path.join(local_dir, "*.safetensors"))):
    state_dict.update(load_file(sf, device="cpu"))

def rms_norm(x, weight, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)

class PluggableGDN:
    def __init__(self, cfg, sd):
        self.L, self.H, self.D = cfg["num_hidden_layers"], cfg["num_heads"], cfg["head_dim"]
        self.eps = cfg.get("norm_eps", 1e-6)
        self.w = {k: v.to(device=device, dtype=(torch.float32 if any(s in k for s in ["A_log", "dt_bias", ".D", "norm"]) else torch.float16))
                  for k, v in sd.items()}

    def short_conv(self, x, w_conv):
        if w_conv.ndim == 2:
            w_conv = w_conv.unsqueeze(1)
        K = w_conv.shape[-1]
        return F.silu(F.conv1d(x.transpose(1, 2), w_conv, padding=K - 1, groups=x.shape[-1])[..., :x.shape[1]].transpose(1, 2))

    @torch.no_grad()
    def forward(self, input_ids, fn):
        x = F.embedding(input_ids, self.w["model.embeddings.weight"])
        B, T, C = x.shape
        H, D = self.H, self.D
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

            o, _ = fn(q, k, v, g_log, beta)
            o = rms_norm(o.transpose(1, 2).contiguous(), self.w[p + "attn.o_norm.weight"], self.eps)
            g_out = F.linear(h, self.w[p + "attn.g_proj.weight"]).view(B, T, H, D)
            x = x + F.linear((o.float() * F.silu(g_out.float())).to(torch.float16).view(B, T, C), self.w[p + "attn.o_proj.weight"])
            hm = rms_norm(x, self.w[p + "mlp_norm.weight"], self.eps)
            mlp_out = F.linear((F.silu(F.linear(hm, self.w[p + "mlp.gate_proj.weight"]).float()) *
                                F.linear(hm, self.w[p + "mlp.up_proj.weight"]).float()).to(torch.float16),
                               self.w[p + "mlp.down_proj.weight"])
            x = x + mlp_out
        x = rms_norm(x, self.w["model.norm.weight"], self.eps)
        return F.linear(x, self.w["lm_head.weight"])

model = PluggableGDN(cfg, state_dict)

# Strictly DEV pool: cap_words[:300]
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
dev_k_pool, dev_v_pool = cap_words[:150], cap_words[150:300]

dev_prose = [
    "In mathematics and signal processing, adaptive filters adjust their transfer functions according to an optimization algorithm driven by an error signal. When the input sequence is strongly correlated, gradient descent methods such as least mean squares converge slowly because the eigenvalue spread of the autocorrelation matrix is large. Second-order methods like recursive least squares accelerate convergence by whitening the input covariance matrix online.",
    "The history of modern computing spans mechanical calculators, vacuum-tube mainframes, transistor-based minicomputers, and massively parallel microprocessors. Along the way, memory hierarchy became the defining bottleneck: processors grew orders of magnitude faster while memory latency improved far more slowly, motivating caches, prefetching, and compressed representations.",
]
prose_tensors = [torch.tensor([tokenizer.encode(p, add_special_tokens=True)], device=device) for p in dev_prose]

def build_dev(M, n_trials=10, n_queries=6, seed=1000):
    rng = random.Random(seed + M * 97)
    batches = []
    for _ in range(n_trials):
        ck, cv = rng.sample(dev_k_pool, M), rng.sample(dev_v_pool, M)
        pref = "Dictionary:\n" + "\n".join(f"{k}: {v}" for (k, _), (v, _) in zip(ck, cv)) + "\n\nLookup:\n"
        q_idxs = sorted(set([int(i * (M - 1) / (n_queries - 1)) for i in range(n_queries)]))
        enc = [tokenizer.encode(pref + f"{ck[qi][0]}:", add_special_tokens=True) for qi in q_idxs]
        batches.append((enc, [cv[qi][1] for qi in q_idxs], [min(2, int(3 * qi / M)) for qi in q_idxs]))
    return batches

dev_32, dev_64, dev_96 = build_dev(32), build_dev(64), build_dev(96)

def eval_arm(name, fn):
    t_s = time.time()
    res = {}
    for lbl, ds in [("M32", dev_32), ("M64", dev_64), ("M96", dev_96)]:
        corr = tot = 0
        nlls = []
        for enc, tgts, _ in ds:
            lens = [len(e) for e in enc]
            lg = (model.forward(torch.tensor(enc, device=device), fn)[:, -1].float()
                  if len(set(lens)) == 1 else
                  torch.stack([model.forward(torch.tensor([e], device=device), fn)[0, -1].float() for e in enc]))
            lp = F.log_softmax(lg, dim=-1)
            preds = lg.argmax(dim=-1)
            for j, tid in enumerate(tgts):
                corr += int(preds[j].item() == tid)
                tot += 1
                nlls.append(-lp[j, tid].item())
        res[lbl] = (round(corr / tot, 4), round(sum(nlls) / len(nlls), 2))
    pnll = sum(F.cross_entropy(model.forward(pt, fn)[0, :-1].float(), pt[0, 1:]).item() for pt in prose_tensors) / len(prose_tensors)
    dt = time.time() - t_s
    print(f"{name:32s} | M32={res['M32'][0]:.3f}({res['M32'][1]:.2f}) | M64={res['M64'][0]:.3f}({res['M64'][1]:.2f}) "
          f"| M96={res['M96'][0]:.3f}({res['M96'][1]:.2f}) | prose={pnll:.4f} [{dt:.1f}s]", flush=True)

print("\n=== DEV Check: C=64 Speedup & Causal Alpha-Gated Local Preservation ===", flush=True)
D = 256
arms = [
    ("GDN (baseline, C=64)", lambda q, k, v, g, b: gdn_chunkwise(q, k, v, g, b, scale=D**-0.5, chunk_size=64)),
    ("R-APA (C=64, d=.25, agate=0)", lambda q, k, v, g, b: causal_rapa_chunkwise(q, k, v, g, b, scale=D**-0.5, chunk_size=64, delta=0.25, alpha_gate=0.0)),
    ("R-APA (C=64, d=.25, agate=.80)", lambda q, k, v, g, b: causal_rapa_chunkwise(q, k, v, g, b, scale=D**-0.5, chunk_size=64, delta=0.25, alpha_gate=0.80)),
    ("FD-SON(r=32, C=64, d=.25, a=0)", lambda q, k, v, g, b: decay_woodbury_rls_gpu(q, k, v, g, b, scale=D**-0.5, chunk_size=64, delta=0.25, rank=32, alpha_gate=0.0)),
    ("FD-SON(r=32, C=64, d=.25, a=.80)", lambda q, k, v, g, b: decay_woodbury_rls_gpu(q, k, v, g, b, scale=D**-0.5, chunk_size=64, delta=0.25, rank=32, alpha_gate=0.80)),
    ("FD-SON(r=32, C=64, d=.25, a=.90)", lambda q, k, v, g, b: decay_woodbury_rls_gpu(q, k, v, g, b, scale=D**-0.5, chunk_size=64, delta=0.25, rank=32, alpha_gate=0.90)),
    ("BlockSMI(C=64, d=.25, a=0)", lambda q, k, v, g, b: decay_woodbury_rls_gpu(q, k, v, g, b, scale=D**-0.5, chunk_size=64, delta=0.25, rank=0, alpha_gate=0.0)),
    ("BlockSMI(C=64, d=.25, a=.80)", lambda q, k, v, g, b: decay_woodbury_rls_gpu(q, k, v, g, b, scale=D**-0.5, chunk_size=64, delta=0.25, rank=0, alpha_gate=0.80)),
]
for nm, fn in arms:
    eval_arm(nm, fn)
