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


# =============================================================================
# 1. Frozen Recurrence Implementations (Exact Same Code as Verified in Phase 1)
# =============================================================================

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


def causal_rapa_chunkwise(q, k, v, g_log, beta, scale=None, chunk_size=64, delta=0.25):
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


def decay_woodbury_rls_gpu(q, k, v, g_log, beta, scale=None, chunk_size=64, delta=0.25, rank=32):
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

        K_dec = kc_i * torch.sqrt((bc_i * ratio_end).clamp(min=0.0)).unsqueeze(-1)
        if rank == 0:
            C_cov = g_end.unsqueeze(-1) * C_cov + torch.matmul(K_dec.transpose(-1, -2), K_dec)
        else:
            B_sketch = fd_compress_gpu(torch.cat([B_eff, K_dec], dim=-2), rank=rank)

    return torch.cat(outs, dim=2)[:, :, :T, :].to(orig_dtype), S


# =============================================================================
# 2. Load 1.3B Gated DeltaNet
# =============================================================================

REPO = "m-a-p/1.3B-100B-GatedDeltaNet-pure"
t0 = time.time()
local_dir = snapshot_download(REPO, allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model"])
with open(os.path.join(local_dir, "config.json")) as f:
    cfg = json.load(f)
tokenizer = AutoTokenizer.from_pretrained(local_dir)
state_dict = {}
for sf in sorted(glob.glob(os.path.join(local_dir, "*.safetensors"))):
    state_dict.update(load_file(sf, device="cpu"))
print(f"Loaded {REPO} in {time.time()-t0:.1f}s", flush=True)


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

# =============================================================================
# 3. Strictly HELD-OUT Pools (Zero Overlap with DEV cap_words[:300]!)
# =============================================================================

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
# DEV used [0:300]; HELD-OUT uses [300:1100]!
test_k_pool = cap_words[300:700]
test_v_pool = cap_words[700:1100]
assert set(test_k_pool).isdisjoint(set(cap_words[:300]))
assert set(test_v_pool).isdisjoint(set(cap_words[:300]))
print(f"Strictly held-out pools verified disjoint from DEV: {len(test_k_pool)} keys, {len(test_v_pool)} vals", flush=True)

distractor_sentences = [
    "Weather satellites monitor cloud formations across the Pacific Ocean throughout the winter season.",
    "Archaeologists uncovered ceramic vessels along the eastern terrace during the summer survey.",
    "Modern railway timetables balance express passenger routes with overnight freight corridors.",
    "Botanists cataloged forty alpine species growing near the timberline after the snowmelt.",
    "Acoustic engineers measure reverberation decay times inside concert halls before opening night.",
    "Maritime charts record tidal currents, rocky shoals, and lighthouse beacon intervals.",
    "Astronomers calibrated the radio interferometer array using distant quasar reference sources.",
    "Economists study regional supply chains to understand seasonal inventory fluctuations.",
]

heldout_prose = [
    "Photosynthesis converts solar radiation into chemical energy stored in carbohydrate bonds. Within plant chloroplasts, light-harvesting complexes funnel photons to reaction centers where water molecules split, releasing oxygen and driving proton gradients across the thylakoid membrane.",
    "The Panama Canal transformed global maritime trade by linking the Atlantic and Pacific oceans through a series of freshwater locks. Construction required overcoming severe tropical diseases, frequent landslides in the Culebra Cut, and unprecedented earth-moving engineering.",
    "In numerical linear algebra, the condition number of a matrix quantifies how sensitive the solution of a linear system is to perturbations in the input data. Iterative solvers like conjugate gradient converge rapidly when eigenvalues cluster tightly, whereas wide spectral spreads demand effective preconditioning.",
    "Classical chamber music evolved during the eighteenth century as composers shifted from continuo-driven baroque textures toward balanced conversations among independent string instruments. Joseph Haydn established the four-movement string quartet form that Mozart and Beethoven later expanded.",
    "Plate tectonics explains the distribution of earthquakes, volcanic arcs, and mountain belts across Earth's lithosphere. Along convergent margins, dense oceanic crust subducts beneath continental plates, generating deep trenches and partial melting in the overlying mantle wedge.",
    "Compiler optimization passes analyze control-flow graphs and data dependencies to eliminate redundant computations, allocate registers efficiently, and vectorize inner loops. Static single-assignment form simplifies these transformations by guaranteeing that every variable is assigned exactly once.",
]
heldout_prose_tensors = [torch.tensor([tokenizer.encode(p, add_special_tokens=True)], device=device) for p in heldout_prose]


def build_kv_dataset(fmt, M, n_trials=16, n_queries=6, seed=20260):
    rng = random.Random(seed + M * 131 + hash(fmt) % 1000)
    batches = []
    for _ in range(n_trials):
        ck = rng.sample(test_k_pool, M)
        cv = rng.sample(test_v_pool, M)
        all_k_ids = set(kid for _, kid in ck)
        all_v_ids = set(vid for _, vid in cv)
        if fmt == "kv_colon":
            pref = "Dictionary:\n" + "\n".join(f"{k}: {v}" for (k, _), (v, _) in zip(ck, cv)) + "\n\nLookup:\n"
            q_fn = lambda ks: pref + f"{ks}:"
        elif fmt == "kv_eq":
            pref = "\n".join(f"{k} = {v}" for (k, _), (v, _) in zip(ck, cv)) + "\n"
            q_fn = lambda ks: pref + f"{ks} ="
        elif fmt == "distractor":
            lines = ["Notes and Dictionary:"]
            for idx_i, ((k, _), (v, _)) in enumerate(zip(ck, cv)):
                lines.append(f"{k}: {v}")
                if idx_i % 2 == 1:
                    lines.append(distractor_sentences[(idx_i // 2) % len(distractor_sentences)])
            pref = "\n".join(lines) + "\n\nLookup:\n"
            q_fn = lambda ks: pref + f"{ks}:"
        else:
            raise ValueError(fmt)
        q_idxs = sorted(set([int(i * (M - 1) / (n_queries - 1)) for i in range(n_queries)]))
        enc = [tokenizer.encode(q_fn(ck[qi][0]), add_special_tokens=True) for qi in q_idxs]
        tgts = [cv[qi][1] for qi in q_idxs]
        bins = [min(2, int(3 * qi / M)) for qi in q_idxs]
        batches.append({"enc": enc, "tgts": tgts, "bins": bins, "all_k": all_k_ids, "all_v": all_v_ids})
    return batches


def build_overwrite_dataset(M=48, n_upd=24, n_trials=16, seed=30300):
    """Store M facts, then overwrite n_upd of them with new values. Query 4 updated + 4 untouched per trial."""
    rng = random.Random(seed)
    batches = []
    for _ in range(n_trials):
        ck = rng.sample(test_k_pool, M)
        cv_old = rng.sample(test_v_pool, M)
        rem_v = [x for x in test_v_pool if x not in set(cv_old)]
        cv_new_pool = rng.sample(rem_v, n_upd)
        upd_indices = sorted(rng.sample(range(M), n_upd))
        upd_set = set(upd_indices)
        untouched_indices = [i for i in range(M) if i not in upd_set]

        lines = ["Dictionary:"]
        for (k, _), (v, _) in zip(ck, cv_old):
            lines.append(f"{k}: {v}")
        lines.append("\nUpdates:")
        new_val_map = {}
        for j, ui in enumerate(upd_indices):
            new_val_map[ui] = cv_new_pool[j]
            lines.append(f"{ck[ui][0]}: {cv_new_pool[j][0]}")
        pref = "\n".join(lines) + "\n\nLookup:\n"

        q_upd = rng.sample(upd_indices, 4)
        q_unt = rng.sample(untouched_indices, 4)
        q_all = [(qi, True) for qi in q_upd] + [(qi, False) for qi in q_unt]
        enc = [tokenizer.encode(pref + f"{ck[qi][0]}:", add_special_tokens=True) for qi, _ in q_all]
        tgts = [new_val_map[qi][1] if is_u else cv_old[qi][1] for qi, is_u in q_all]
        old_tgts = [cv_old[qi][1] for qi, _ in q_all]
        is_upd_flags = [is_u for _, is_u in q_all]
        batches.append({"enc": enc, "tgts": tgts, "old_tgts": old_tgts, "is_upd": is_upd_flags})
    return batches


# Pre-build ALL strictly held-out datasets once (identical prompts across all arms!)
ds_colon = {M: build_kv_dataset("kv_colon", M, n_trials=16, n_queries=6, seed=20260) for M in [16, 32, 64, 96, 128]}
ds_eq = {M: build_kv_dataset("kv_eq", M, n_trials=16, n_queries=6, seed=21260) for M in [32, 64, 96]}
ds_dist = build_kv_dataset("distractor", 32, n_trials=16, n_queries=6, seed=22260)
ds_ovw = build_overwrite_dataset(M=48, n_upd=24, n_trials=16, seed=30300)

D = 256
frozen_arms = [
    ("GDN (baseline)", lambda q, k, v, g, b: gdn_chunkwise(q, k, v, g, b, scale=D**-0.5, chunk_size=64)),
    ("Cheap: Beta-Boost(2x)", lambda q, k, v, g, b: gdn_chunkwise(q, k, v, g, (b * 2.0).clamp(max=1.0), scale=D**-0.5, chunk_size=64)),
    ("R-APA (C=64, d=0.25)", lambda q, k, v, g, b: causal_rapa_chunkwise(q, k, v, g, b, scale=D**-0.5, chunk_size=64, delta=0.25)),
    ("FD-SON (r=32, C=64, d=0.25)", lambda q, k, v, g, b: decay_woodbury_rls_gpu(q, k, v, g, b, scale=D**-0.5, chunk_size=64, delta=0.25, rank=32)),
    ("Block-SMI (full, C=64, d=0.25)", lambda q, k, v, g, b: decay_woodbury_rls_gpu(q, k, v, g, b, scale=D**-0.5, chunk_size=64, delta=0.25, rank=0)),
]


def eval_kv_ds(fn, batches):
    trial_accs = []
    nlls = []
    bins_c = {0: [], 1: [], 2: []}
    err_types = {"wrong_ctx_val": 0, "key_echo": 0, "other": 0, "total_err": 0}
    avg_len = sum(len(b["enc"][0]) for b in batches) / len(batches)
    for b in batches:
        enc = b["enc"]
        lens = [len(e) for e in enc]
        lg = (model.forward(torch.tensor(enc, device=device), fn)[:, -1].float()
              if len(set(lens)) == 1 else
              torch.stack([model.forward(torch.tensor([e], device=device), fn)[0, -1].float() for e in enc]))
        lp = F.log_softmax(lg, dim=-1)
        preds = lg.argmax(dim=-1)
        t_ok = 0
        for j, (tid, bi) in enumerate(zip(b["tgts"], b["bins"])):
            p_id = preds[j].item()
            ok = int(p_id == tid)
            t_ok += ok
            nlls.append(-lp[j, tid].item())
            bins_c[bi].append(ok)
            if not ok:
                err_types["total_err"] += 1
                if p_id in b["all_v"]:
                    err_types["wrong_ctx_val"] += 1
                elif p_id in b["all_k"]:
                    err_types["key_echo"] += 1
                else:
                    err_types["other"] += 1
        trial_accs.append(t_ok / len(b["tgts"]))
    mean_acc = sum(trial_accs) / len(trial_accs)
    se_acc = (sum((a - mean_acc) ** 2 for a in trial_accs) / max(1, len(trial_accs) * (len(trial_accs) - 1))) ** 0.5
    worst_q25 = sorted(trial_accs)[:4]
    return {
        "T": round(avg_len, 0),
        "acc": round(mean_acc, 4),
        "se": round(se_acc, 4),
        "nll": round(sum(nlls) / len(nlls), 3),
        "e": round(sum(bins_c[0]) / len(bins_c[0]), 3),
        "m": round(sum(bins_c[1]) / len(bins_c[1]), 3),
        "l": round(sum(bins_c[2]) / len(bins_c[2]), 3),
        "worst4_mean": round(sum(worst_q25) / len(worst_q25), 3),
        "err_types": err_types,
    }


def eval_overwrite_ds(fn, batches):
    upd_ok = upd_stale = upd_tot = unt_ok = unt_tot = 0
    upd_nll, unt_nll = [], []
    for b in batches:
        enc = b["enc"]
        lens = [len(e) for e in enc]
        lg = (model.forward(torch.tensor(enc, device=device), fn)[:, -1].float()
              if len(set(lens)) == 1 else
              torch.stack([model.forward(torch.tensor([e], device=device), fn)[0, -1].float() for e in enc]))
        lp = F.log_softmax(lg, dim=-1)
        preds = lg.argmax(dim=-1)
        for j, (tid, old_id, is_u) in enumerate(zip(b["tgts"], b["old_tgts"], b["is_upd"])):
            p_id = preds[j].item()
            if is_u:
                upd_tot += 1
                upd_ok += int(p_id == tid)
                upd_stale += int(p_id == old_id)
                upd_nll.append(-lp[j, tid].item())
            else:
                unt_tot += 1
                unt_ok += int(p_id == tid)
                unt_nll.append(-lp[j, tid].item())
    return {
        "upd_acc": round(upd_ok / upd_tot, 4),
        "stale_rate": round(upd_stale / upd_tot, 4),
        "upd_nll": round(sum(upd_nll) / len(upd_nll), 3),
        "unt_acc": round(unt_ok / unt_tot, 4),
        "unt_nll": round(sum(unt_nll) / len(unt_nll), 3),
    }


def eval_prose(fn):
    tot_loss = 0.0
    tot_toks = 0
    for pt in heldout_prose_tensors:
        lg = model.forward(pt, fn)[0, :-1].float()
        n = pt.shape[1] - 1
        tot_loss += F.cross_entropy(lg, pt[0, 1:], reduction="sum").item()
        tot_toks += n
    avg_nll = tot_loss / tot_toks
    return {"nll": round(avg_nll, 4), "ppl": round(math.exp(avg_nll), 3), "tokens": tot_toks}


print("\n=== STRICTLY HELD-OUT 5-TASK EVALUATION ON REAL 1.3B GATED DELTANET ===", flush=True)
all_results = []
for name, fn in frozen_arms:
    t_arm = time.time()
    rec = {"name": name, "kv_colon": {}, "kv_eq": {}}
    for M in [16, 32, 64, 96, 128]:
        rec["kv_colon"][str(M)] = eval_kv_ds(fn, ds_colon[M])
    for M in [32, 64, 96]:
        rec["kv_eq"][str(M)] = eval_kv_ds(fn, ds_eq[M])
    rec["distractor_M32"] = eval_kv_ds(fn, ds_dist)
    rec["overwrite_M48"] = eval_overwrite_ds(fn, ds_ovw)
    rec["prose"] = eval_prose(fn)
    rec["time_s"] = round(time.time() - t_arm, 1)
    all_results.append(rec)

    c = rec["kv_colon"]
    eq = rec["kv_eq"]
    di = rec["distractor_M32"]
    ov = rec["overwrite_M48"]
    pr = rec["prose"]
    print(f"\n>>> {name} [{rec['time_s']}s] <<<", flush=True)
    print(f"  kv_colon : M16={c['16']['acc']:.3f}±{c['16']['se']:.3f} | M32={c['32']['acc']:.3f}±{c['32']['se']:.3f} "
          f"| M64={c['64']['acc']:.3f}±{c['64']['se']:.3f} (mid={c['64']['m']:.2f}) "
          f"| M96={c['96']['acc']:.3f}±{c['96']['se']:.3f} (mid={c['96']['m']:.2f}) "
          f"| M128={c['128']['acc']:.3f}±{c['128']['se']:.3f} (nll={c['128']['nll']:.2f})", flush=True)
    print(f"  kv_eq    : M32={eq['32']['acc']:.3f}±{eq['32']['se']:.3f} | M64={eq['64']['acc']:.3f}±{eq['64']['se']:.3f} "
          f"| M96={eq['96']['acc']:.3f}±{eq['96']['se']:.3f} (nll={eq['96']['nll']:.2f})", flush=True)
    print(f"  distract : M32(T~{di['T']:.0f}) acc={di['acc']:.3f}±{di['se']:.3f} (e={di['e']:.2f}/m={di['m']:.2f}/l={di['l']:.2f}) nll={di['nll']:.2f}", flush=True)
    print(f"  overwrite: upd_acc={ov['upd_acc']:.3f} (stale_old={ov['stale_rate']:.3f}, nll={ov['upd_nll']:.2f}) | unt_acc={ov['unt_acc']:.3f} (nll={ov['unt_nll']:.2f})", flush=True)
    print(f"  prose LM : nll={pr['nll']:.4f} (ppl={pr['ppl']:.3f} over {pr['tokens']} toks)", flush=True)
    print(f"  M64 errs : {c['64']['err_types']} | M96 errs: {c['96']['err_types']}", flush=True)

print("\nJSON_HELDOUT:" + json.dumps(all_results), flush=True)
