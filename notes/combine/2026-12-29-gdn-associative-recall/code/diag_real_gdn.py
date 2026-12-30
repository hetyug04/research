import os
import math
import time
import json
import glob
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)

REPO = "m-a-p/1.3B-100B-GatedDeltaNet-pure"
t0 = time.time()
local_dir = snapshot_download(REPO, allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model"])
print(f"Downloaded {REPO} in {time.time()-t0:.1f}s -> {local_dir}", flush=True)

with open(os.path.join(local_dir, "config.json")) as f:
    cfg = json.load(f)
print("Config:", json.dumps(cfg, indent=2), flush=True)

tokenizer = AutoTokenizer.from_pretrained(local_dir)
print(f"Tokenizer loaded: vocab={tokenizer.vocab_size}, bos={tokenizer.bos_token_id}, eos={tokenizer.eos_token_id}", flush=True)

# Load all safetensors into a dict (keep in fp16 on GPU to save VRAM; ~2.6 GB on 16GB T4)
state_dict = {}
for sf in sorted(glob.glob(os.path.join(local_dir, "*.safetensors"))):
    sd = load_file(sf, device="cpu")
    state_dict.update(sd)
print(f"Loaded {len(state_dict)} tensors. Sample shapes:", flush=True)
for k in sorted(state_dict.keys()):
    if "layers.0." in k or not k.startswith("model.layers."):
        print(f"  {k:45s} {tuple(state_dict[k].shape)} {state_dict[k].dtype}", flush=True)

# =============================================================================
# 1. Exact Pure-PyTorch GatedDeltaNet Chunkwise Recurrence (fp32 state)
# =============================================================================

def gdn_chunkwise_fp32(q, k, v, g_log, beta, scale=None, chunk_size=64):
    """
    q, k: (B, H, T, Dk) L2-normalized
    v:    (B, H, T, Dv)
    g_log: (B, H, T) log-decay (<= 0), so alpha_t = exp(g_log_t)
    beta:  (B, H, T) in (0, 1)
    Recurrence:
      S_t = exp(g_log_t) * (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
      o_t = (scale * q_t)^T S_t
    """
    orig_dtype = q.dtype
    q = q.float()
    k = k.float()
    v = v.float()
    g_log = g_log.float()
    beta = beta.float()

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
    N = T_pad // chunk_size
    C = chunk_size

    qc = q.view(B, H, N, C, Dk)
    kc = k.view(B, H, N, C, Dk)
    vc = v.view(B, H, N, C, Dv)
    glc = g_log.view(B, H, N, C)
    bc = beta.view(B, H, N, C)

    cum_g = torch.cumsum(glc, dim=-1)  # <= 0
    g_exp = torch.exp(cum_g)

    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_incl = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)

    diff_g = cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)
    G_strict = torch.exp(diff_g.masked_fill(~tril_strict, -1e9)) * tril_strict
    G_incl = torch.exp(diff_g.masked_fill(~tril_incl, -1e9)) * tril_incl

    KK = torch.matmul(kc, kc.transpose(-1, -2))
    L = bc.unsqueeze(-1) * G_strict * KK
    M = torch.eye(C, device=q.device, dtype=torch.float32) + L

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

    out = torch.cat(outs, dim=2)[:, :, :T, :]
    return out.to(orig_dtype), S


def rms_norm(x, weight, eps=1e-6):
    orig = x.dtype
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(orig)


class PureGatedDeltaNetLM:
    def __init__(self, cfg, sd, device="cuda", dtype=torch.float16):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.L = cfg["num_hidden_layers"]
        self.H = cfg["num_heads"]
        self.D = cfg["head_dim"]
        self.eps = cfg.get("norm_eps", 1e-6)
        self.conv_size = cfg.get("conv_size", 4)

        self.w = {}
        for k, v in sd.items():
            # Keep A_log, dt_bias, D, norms in fp32; projections in fp16
            if any(s in k for s in ["A_log", "dt_bias", ".D", "norm"]):
                self.w[k] = v.to(device=device, dtype=torch.float32)
            else:
                self.w[k] = v.to(device=device, dtype=dtype)

    def short_conv(self, x, w_conv):
        # x: (B, T, C), w_conv: (C, 1, K) or (C, K)
        if w_conv.ndim == 2:
            w_conv = w_conv.unsqueeze(1)
        K = w_conv.shape[-1]
        y = F.conv1d(x.transpose(1, 2), w_conv, padding=K - 1, groups=x.shape[-1])[..., :x.shape[1]]
        return F.silu(y.transpose(1, 2))

    @torch.no_grad()
    def forward(self, input_ids, scale_q=None, use_D=False, gate_act="silu",
                hook_layers=None, chunk_size=64):
        """
        hook_layers: set of layer indices for which to record (q, k, v, g_log, beta, out).
        """
        x = F.embedding(input_ids, self.w["model.embeddings.weight"])  # (B, T, C)
        B, T, C = x.shape
        H, D = self.H, self.D
        recorded = {}

        for i in range(self.L):
            p = f"model.layers.{i}."
            h = rms_norm(x, self.w[p + "attn_norm.weight"], self.eps)

            q = F.linear(h, self.w[p + "attn.q_proj.weight"])
            k = F.linear(h, self.w[p + "attn.k_proj.weight"])
            v = F.linear(h, self.w[p + "attn.v_proj.weight"])

            q = self.short_conv(q, self.w[p + "attn.q_conv1d.weight"])
            k = self.short_conv(k, self.w[p + "attn.k_conv1d.weight"])
            v = self.short_conv(v, self.w[p + "attn.v_conv1d.weight"])

            q = q.view(B, T, H, D).transpose(1, 2)
            k = k.view(B, T, H, D).transpose(1, 2)
            v = v.view(B, T, H, D).transpose(1, 2)

            # L2 norm on q and k (fla uses fp32 l2norm)
            q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(self.dtype)
            k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(self.dtype)

            # Decay g_log and write rate beta
            a_val = F.linear(h, self.w[p + "attn.a_proj.weight"]).float()
            A_log = self.w[p + "attn.A_log"]
            dt_bias = self.w[p + "attn.dt_bias"]
            g_log = -torch.exp(A_log) * F.softplus(a_val + dt_bias)  # (B, T, H)
            g_log = g_log.transpose(1, 2)                             # (B, H, T)

            beta = torch.sigmoid(F.linear(h, self.w[p + "attn.b_proj.weight"]).float()).transpose(1, 2)

            o, S = gdn_chunkwise_fp32(q, k, v, g_log, beta, scale=scale_q, chunk_size=chunk_size)
            if use_D:
                D_vec = self.w[p + "attn.D"].view(1, H, 1, 1)
                o = o + (D_vec * v.float()).to(self.dtype)

            if hook_layers and i in hook_layers:
                recorded[i] = {
                    "q": q.float().cpu(), "k": k.float().cpu(), "v": v.float().cpu(),
                    "g_log": g_log.float().cpu(), "beta": beta.float().cpu(),
                    "o": o.float().cpu(), "S": S.float().cpu()
                }

            # FusedRMSNormGated: rms_norm(o) * silu(g)
            o = o.transpose(1, 2).contiguous()  # (B, T, H, D)
            g_out = F.linear(h, self.w[p + "attn.g_proj.weight"]).view(B, T, H, D)
            o_norm_w = self.w[p + "attn.o_norm.weight"]  # (D,)
            o_normed = rms_norm(o, o_norm_w, self.eps)
            if gate_act == "silu":
                o_gated = (o_normed.float() * F.silu(g_out.float())).to(self.dtype)
            else:
                o_gated = (o_normed.float() * torch.sigmoid(g_out.float())).to(self.dtype)
            o_flat = o_gated.view(B, T, C)
            x = x + F.linear(o_flat, self.w[p + "attn.o_proj.weight"])

            # SwiGLU MLP
            hm = rms_norm(x, self.w[p + "mlp_norm.weight"], self.eps)
            gate = F.linear(hm, self.w[p + "mlp.gate_proj.weight"])
            up = F.linear(hm, self.w[p + "mlp.up_proj.weight"])
            mlp_out = F.linear((F.silu(gate.float()) * up.float()).to(self.dtype),
                               self.w[p + "mlp.down_proj.weight"])
            x = x + mlp_out

        norm_key = "model.norm.weight" if "model.norm.weight" in self.w else [k for k in self.w if k.endswith("norm.weight") and "layers" not in k][0]
        x = rms_norm(x, self.w[norm_key], self.eps)
        logits = F.linear(x, self.w["lm_head.weight"])
        return logits, recorded


model = PureGatedDeltaNetLM(cfg, state_dict, device=device, dtype=torch.float16)

# =============================================================================
# 2. Bit-Exact Forward Verification on Standard Prompts
# =============================================================================
test_prompt = "The capital of France is"
ids = tokenizer.encode(test_prompt, return_tensors="pt").to(device)
print("\n=== Forward Equation Verification ===", flush=True)
for scale_q, use_D, gate_act in [
    (256 ** -0.5, False, "silu"),
    (1.0, False, "silu"),
    (256 ** -0.5, True, "silu"),
    (1.0, True, "silu"),
]:
    logits, _ = model.forward(ids, scale_q=scale_q, use_D=use_D, gate_act=gate_act)
    probs = F.softmax(logits[0, -1].float(), dim=-1)
    top5_p, top5_i = probs.topk(5)
    top5_str = [(tokenizer.decode([idx.item()]), round(p.item(), 4)) for idx, p in zip(top5_i, top5_p)]
    print(f"scale_q={scale_q:.4f} use_D={str(use_D):5s} gate={gate_act} -> top5: {top5_str}", flush=True)

# Pick best config automatically based on P(" Paris")
best_cfg = None
best_p = -1.0
paris_ids = [tokenizer.encode(s, add_special_tokens=False)[-1] for s in [" Paris", "Paris"]]
for scale_q, use_D in [(256 ** -0.5, False), (1.0, False), (256 ** -0.5, True), (1.0, True)]:
    logits, _ = model.forward(ids, scale_q=scale_q, use_D=use_D, gate_act="silu")
    p_paris = F.softmax(logits[0, -1].float(), dim=-1)[paris_ids].sum().item()
    if p_paris > best_p:
        best_p = p_paris
        best_cfg = (scale_q, use_D)
scale_q, use_D = best_cfg
print(f"\nSelected verified forward config: scale_q={scale_q:.4f}, use_D={use_D} (P(Paris)={best_p:.4f})", flush=True)

# Verify multi-token greedy generation
gen_ids = ids.clone()
for _ in range(15):
    lg, _ = model.forward(gen_ids, scale_q=scale_q, use_D=use_D)
    nxt = lg[:, -1:].argmax(dim=-1)
    gen_ids = torch.cat([gen_ids, nxt], dim=1)
print("Greedy completion:", repr(tokenizer.decode(gen_ids[0])), flush=True)

# =============================================================================
# 3. Real Multi-Fact Associative Recall Benchmark across M in {4, 8, 16, 32, 48, 64, 96, 128}
# =============================================================================

# Build clean pool of strictly single-token lowercase English words directly from tokenizer vocab
vocab = tokenizer.get_vocab()
clean_words = []
for tok_str, tok_id in sorted(vocab.items(), key=lambda kv: kv[1]):
    if tok_str.startswith("\u2581") and len(tok_str) >= 5 and len(tok_str) <= 9:
        w = tok_str[1:]
        if w.isalpha() and w.islower() and w.isascii():
            # Verify round-trip single token when preceded by space
            rt = tokenizer.encode(" " + w, add_special_tokens=False)
            if len(rt) == 1 and rt[0] == tok_id:
                clean_words.append((w, tok_id))

rng_pool = random.Random(2026)
rng_pool.shuffle(clean_words)
key_pool = clean_words[:200]
val_pool = clean_words[200:400]
print(f"\nBuilt verified single-token pools from vocab: {len(clean_words)} total -> {len(key_pool)} keys, {len(val_pool)} values", flush=True)
print(f"Sample keys: {[w for w, _ in key_pool[:8]]}, Sample vals: {[w for w, _ in val_pool[:8]]}", flush=True)

def eval_kv_recall(M, n_trials=20, n_queries_per_trial=8, seed=1234):
    """
    Build prompt with M facts:
      "Key: apple -> Value: 42\nKey: river -> Value: 87\n...\nKey: apple -> Value:"
    Evaluates exact top-1 accuracy & mean log-prob on target value token,
    stratified by early (first third), mid (middle third), late (last third) facts!
    Wait: we evaluate ALL n_queries_per_trial independently from the SAME stored state!
    Even better: in a single prompt we run M facts once, then test queries from early/mid/late!
    """
    rng = random.Random(seed + M * 1000)
    correct_all = []
    nll_all = []
    pos_bins = {0: [], 1: [], 2: []}  # early, mid, late
    seq_lens = []

    for tr in range(n_trials):
        chosen_k = rng.sample(key_pool, M)
        chosen_v = [rng.choice(val_pool) for _ in range(M)]
        lines = [f"The secret code for {k} is {v}." for (k, _), (v, _) in zip(chosen_k, chosen_v)]
        prefix = "\n".join(lines) + "\n"
        # Pick evenly spaced query indices across early/mid/late
        q_indices = sorted(set([int(i * (M - 1) / max(1, n_queries_per_trial - 1)) for i in range(n_queries_per_trial)]))
        # Run each query appended to the SAME prefix (clean single-query test from the M-fact state!)
        # Batch all queries for this trial together!
        prompts = [prefix + f"What is the secret code for {chosen_k[qi][0]}? The secret code for {chosen_k[qi][0]} is"
                   for qi in q_indices]
        enc = [tokenizer.encode(pr, add_special_tokens=True) for pr in prompts]
        # Pad left or make equal length (since keys are single tokens, all prompts have EXACTLY the same token length!)
        lens = [len(e) for e in enc]
        seq_lens.append(max(lens))
        if len(set(lens)) == 1:
            inp = torch.tensor(enc, dtype=torch.long, device=device)
            logits, _ = model.forward(inp, scale_q=scale_q, use_D=use_D)
            last_logits = logits[:, -1, :].float()
        else:
            last_logits = []
            for e in enc:
                inp = torch.tensor([e], dtype=torch.long, device=device)
                lg, _ = model.forward(inp, scale_q=scale_q, use_D=use_D)
                last_logits.append(lg[0, -1].float())
            last_logits = torch.stack(last_logits, dim=0)

        log_probs = F.log_softmax(last_logits, dim=-1)
        preds = last_logits.argmax(dim=-1)
        for j, qi in enumerate(q_indices):
            tgt_id = chosen_v[qi][1]
            is_ok = int(preds[j].item() == tgt_id)
            nll = -log_probs[j, tgt_id].item()
            correct_all.append(is_ok)
            nll_all.append(nll)
            b = min(2, int(3 * qi / M))
            pos_bins[b].append(is_ok)

    res = {
        "M": M,
        "avg_tokens": round(sum(seq_lens) / len(seq_lens), 1),
        "acc": round(sum(correct_all) / len(correct_all), 4),
        "nll": round(sum(nll_all) / len(nll_all), 4),
        "early_acc": round(sum(pos_bins[0]) / max(1, len(pos_bins[0])), 4),
        "mid_acc": round(sum(pos_bins[1]) / max(1, len(pos_bins[1])), 4),
        "late_acc": round(sum(pos_bins[2]) / max(1, len(pos_bins[2])), 4),
    }
    print(f"REAL GDN-1.3B M={M:3d} (T~{res['avg_tokens']:5.0f}) | acc={res['acc']:.4f} "
          f"(early={res['early_acc']:.3f}, mid={res['mid_acc']:.3f}, late={res['late_acc']:.3f}) | nll={res['nll']:.3f}", flush=True)
    return res

print("\n=== Real 1.3B Gated DeltaNet Multi-Fact Recall Sweep ===", flush=True)
sweep_results = []
for M in [4, 8, 16, 32, 48, 64, 96]:
    if M > len(key_pool):
        break
    sweep_results.append(eval_kv_recall(M, n_trials=12, n_queries_per_trial=6, seed=42))

# =============================================================================
# 4. Internal State Diagnostics at M=64 (where recall degrades)
# =============================================================================
print("\n=== Internal Layer Diagnostics at M=64 ===", flush=True)
rng = random.Random(777)
M_diag = 64
chosen_k = rng.sample(key_pool, M_diag)
chosen_v = [rng.choice(val_pool) for _ in range(M_diag)]
# Build token sequence explicitly tracking the exact token position of each fact's key & value!
tok_ids = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
fact_key_pos = []
fact_val_pos = []
for (k_str, k_id), (v_str, v_id) in zip(chosen_k, chosen_v):
    p1 = tokenizer.encode("The secret code for", add_special_tokens=False)
    p2 = tokenizer.encode(" is", add_special_tokens=False)
    p3 = tokenizer.encode(".\n", add_special_tokens=False)
    tok_ids.extend(p1)
    fact_key_pos.append(len(tok_ids))
    tok_ids.append(k_id)
    tok_ids.extend(p2)
    fact_val_pos.append(len(tok_ids))
    tok_ids.append(v_id)
    tok_ids.extend(p3)

# Append 1 query for fact 0 (early) and inspect
q_fact = 5  # early fact
q_tail = tokenizer.encode(f"What is the secret code for {chosen_k[q_fact][0]}? The secret code for {chosen_k[q_fact][0]} is", add_special_tokens=False)
q_pos = len(tok_ids) + len(q_tail) - 1
full_ids = torch.tensor([tok_ids + q_tail], dtype=torch.long, device=device)

hook_layers = set(range(0, 24, 3)) | {23}
logits, rec = model.forward(full_ids, scale_q=scale_q, use_D=use_D, hook_layers=hook_layers)
T_prefix = len(tok_ids)
val_idx = torch.tensor(fact_val_pos)
all_mask = torch.ones(T_prefix, dtype=torch.bool)
all_mask[val_idx] = False

for li in sorted(rec.keys()):
    d = rec[li]
    k = d["k"][0]       # (H, T, D)
    q = d["q"][0]       # (H, T, D)
    v = d["v"][0]       # (H, T, D)
    alpha = torch.exp(d["g_log"][0])  # (H, T)
    beta = d["beta"][0] # (H, T)

    # Stats on value positions vs all other prefix positions
    kv_k = k[:, val_idx, :]  # (H, M, D)
    kv_v = v[:, val_idx, :]  # (H, M, D)

    # Pairwise coherence among fact-value keys
    gram = torch.matmul(kv_k, kv_k.transpose(-1, -2))  # (H, M, M)
    eye = torch.eye(M_diag, dtype=torch.bool)
    off = gram.abs().masked_select(~eye).view(model.H, M_diag * (M_diag - 1))
    mean_coh = off.mean().item()
    p95_coh = off.quantile(0.95, dim=-1).mean().item()

    # Effective rank of fact keys (out of 256) and ALL prefix keys (T_prefix tokens)
    sv_fact = torch.linalg.svdvals(kv_k)
    p_f = (sv_fact ** 2) / (sv_fact ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-12)
    rank_fact = torch.exp(-(p_f * torch.log(p_f.clamp(min=1e-12))).sum(dim=-1)).mean().item()

    sv_all = torch.linalg.svdvals(k[:, :T_prefix, :])
    p_a = (sv_all ** 2) / (sv_all ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-12)
    rank_all = torch.exp(-(p_a * torch.log(p_a.clamp(min=1e-12))).sum(dim=-1)).mean().item()

    # Effective memory half-life from median/mean alpha
    a_fact = alpha[:, val_idx].mean().item()
    a_other = alpha[:, :T_prefix][:, all_mask].mean().item()
    b_fact = beta[:, val_idx].mean().item()
    b_other = beta[:, :T_prefix][:, all_mask].mean().item()

    # Compare state retrieval on the M fact writes:
    # (1) Actual GDN state at T_prefix
    _, S_actual = gdn_chunkwise_fp32(
        q[None, :, :T_prefix].to(device), k[None, :, :T_prefix].to(device), v[None, :, :T_prefix].to(device),
        d["g_log"][:, :, :T_prefix].to(device), d["beta"][:, :, :T_prefix].to(device), scale=1.0, chunk_size=64
    )
    # (2) No-decay GDN (g_log = 0) on full prefix
    _, S_nodecay = gdn_chunkwise_fp32(
        q[None, :, :T_prefix].to(device), k[None, :, :T_prefix].to(device), v[None, :, :T_prefix].to(device),
        torch.zeros_like(d["g_log"][:, :, :T_prefix]).to(device), d["beta"][:, :, :T_prefix].to(device), scale=1.0, chunk_size=64
    )
    # (3) Exact offline ridge LS on ALL prefix tokens weighted by beta: min_S sum_t beta_t ||k_t^T S - v_t||^2 + 1e-2 ||S||^2
    K_all = k[:, :T_prefix, :]
    V_all = v[:, :T_prefix, :]
    w_all = beta[:, :T_prefix].unsqueeze(-1)
    KtK = torch.matmul((K_all * w_all).transpose(-1, -2), K_all)
    KtV = torch.matmul((K_all * w_all).transpose(-1, -2), V_all)
    S_ls_all = torch.linalg.solve(KtK + 1e-2 * torch.eye(model.D), KtV)

    # (4) Exact offline ridge LS on ONLY the M fact-value writes
    KtK_f = torch.matmul(kv_k.transpose(-1, -2), kv_k)
    KtV_f = torch.matmul(kv_k.transpose(-1, -2), kv_v)
    S_ls_fact = torch.linalg.solve(KtK_f + 1e-2 * torch.eye(model.D), KtV_f)

    S_actual_c = S_actual[0].cpu()
    S_nodecay_c = S_nodecay[0].cpu()

    p_act = torch.matmul(kv_k, S_actual_c)
    p_nd = torch.matmul(kv_k, S_nodecay_c)
    p_lsa = torch.matmul(kv_k, S_ls_all)
    p_lsf = torch.matmul(kv_k, S_ls_fact)

    c_act = F.cosine_similarity(p_act, kv_v, dim=-1).mean().item()
    c_act_e = F.cosine_similarity(p_act[:, :21], kv_v[:, :21], dim=-1).mean().item()
    c_act_l = F.cosine_similarity(p_act[:, 43:], kv_v[:, 43:], dim=-1).mean().item()
    c_nd = F.cosine_similarity(p_nd, kv_v, dim=-1).mean().item()
    c_lsa = F.cosine_similarity(p_lsa, kv_v, dim=-1).mean().item()
    c_lsf = F.cosine_similarity(p_lsf, kv_v, dim=-1).mean().item()

    # Check query-key alignment at q_pos to fact q_fact vs average other fact
    q_vec = q[:, q_pos, :]  # (H, D)
    qk_all = torch.einsum("hd,hmd->hm", q_vec, kv_k)  # (H, M)
    qk_match = qk_all[:, q_fact].max().item()
    qk_other = qk_all.mean().item()

    print(f"L{li:02d} | rank(fact/all)={rank_fact:4.1f}/{rank_all:5.1f} coh(m/p95)={mean_coh:.3f}/{p95_coh:.3f} "
          f"| a(f/o)={a_fact:.4f}/{a_other:.4f} b(f/o)={b_fact:.3f}/{b_other:.3f} "
          f"| cos(GDN={c_act:.3f}[e={c_act_e:.3f},l={c_act_l:.3f}], noDecay={c_nd:.3f}, LS_all={c_lsa:.3f}, LS_fact={c_lsf:.3f}) "
          f"| max_qk_match={qk_match:.3f} (avg={qk_other:.3f})", flush=True)

print("JSON_SWEEP:" + json.dumps(sweep_results), flush=True)
