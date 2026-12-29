"""
Experiment 3: Real end-to-end language model training with:
  - Normalized-QK KDA-style causal attention heads (short causal conv + SiLU + L2 QK-norm, per-head Muon on 64x256 blocks)
  - Fine-grained SwiGLU Mixture-of-Experts (8 experts x 64 hidden, RMSNorm on expert sum, per-expert Muon on 64x256 blocks)
Trained on TinyShakespeare with exact Muon (Nesterov 0.95, decoupled WD 0.1, scale 0.2*sqrt(max(m,n)))
comparing 6 orthogonalizers:
  1. pe_bf16_s1      (Standard 8-step bf16 Polar Express, 1% margin)
  2. pe_bf16_s2      (8-step bf16 Polar Express, 2% margin - simple fix 1)
  3. pe_fp16_safe    (8-step fp16 Polar Express w/ fp32 norm - simple fix 2)
  4. dwh4_fp32gram   (4-step BF16-GEMM + FP32-Gram DWH - primary combine)
  5. dwh5_fp32gram   (5-step BF16-GEMM + FP32-Gram DWH)
  6. dtcbf_pe_bf16   (8-step pure-BF16 DT-CBF Polar Express - pure-GEMM runner-up)

Also harvests REAL training momentum blocks (head Q/K and expert output blocks) from the baseline trajectory
and evaluates ALL methods' exact polar-factor accuracy (vs FP64 SVD) on those real momenta!
"""
import os
import sys
import math
import time
import json
import torch
import torch.nn as nn
import torch.nn.functional as F

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
from methods import (
    PE_S1, PE_S2, PE_S5, U_S1,
    pe_bf16, pe_fp16, pe_fp32_exact, vertex_bf16, vertex_fp32gram,
    dwh_bf16, dtcbf_pe_bf16, count_flagged,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} | PyTorch: {torch.__version__}", flush=True)


# ============================================================================
# 1. Dataset (TinyShakespeare character-level causal LM)
# ============================================================================
with open(os.path.join(DIR, "tinyshakespeare.txt"), "r", encoding="utf-8") as f:
    text = f.read()
chars = sorted(list(set(text)))
stoi = {c: i for i, c in enumerate(chars)}
vocab_size = len(chars)
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
n_split = int(0.9 * len(data))
train_data, val_data = data[:n_split], data[n_split:]


def get_batch(split_data, batch_size, seq_len, gen):
    ix = torch.randint(0, len(split_data) - seq_len - 1, (batch_size,), generator=gen)
    x = torch.stack([split_data[i:i + seq_len] for i in ix]).to(device)
    y = torch.stack([split_data[i + 1:i + seq_len + 1] for i in ix]).to(device)
    return x, y


# ============================================================================
# 2. Model: QK-Normalized Conv-SiLU Attention + Fine-Grained 64-dim SwiGLU MoE
# ============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class QKNormConvAttention(nn.Module):
    """
    Mirrors KDA's exact query/key geometry from arXiv:2612.08388:
      W_q, W_k -> depthwise short causal conv (k=4, no bias) -> SiLU -> per-head L2 normalization!
    This makes per-head Q/K weights scale-invariant (silent blow-up hazard if Muon diverges).
    """
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model, bias=False)
        self.k_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # Causal depthwise conv + SiLU
        q = F.silu(self.q_conv(q.transpose(1, 2))[:, :, :T].transpose(1, 2))
        k = F.silu(self.k_conv(k.transpose(1, 2))[:, :, :T].transpose(1, 2))
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        # Per-head L2 normalization (exact KDA scale-invariance!)
        q = F.normalize(q, p=2, dim=-1, eps=1e-6)
        k = F.normalize(k, p=2, dim=-1, eps=1e-6)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)


class FineGrainedMoE(nn.Module):
    """
    Mirrors arXiv:2612.08388 Appendix F latent MoE:
      E=8 SwiGLU experts with small hidden_dim=64, top-2 routing, RMSNorm on weighted expert sum!
    Each expert's output projection is a separate small 64x256 (or 256x64) matrix orthogonalized per-expert.
    """
    def __init__(self, d_model, n_experts=8, d_expert=64, top_k=2):
        super().__init__()
        self.n_experts = n_experts
        self.d_expert = d_expert
        self.top_k = top_k
        self.router = nn.Linear(d_model, n_experts, bias=False)
        # Store experts as stacked parameter tensors (E, d_expert, d_model) for fast batched Muon
        self.w_gate = nn.Parameter(torch.empty(n_experts, d_expert, d_model))
        self.w_up = nn.Parameter(torch.empty(n_experts, d_expert, d_model))
        self.w_down = nn.Parameter(torch.empty(n_experts, d_model, d_expert))
        self.out_norm = RMSNorm(d_model)
        self.reset_parameters()

    def reset_parameters(self):
        std = 0.02
        nn.init.normal_(self.w_gate, 0.0, std)
        nn.init.normal_(self.w_up, 0.0, std)
        nn.init.normal_(self.w_down, 0.0, std)

    def forward(self, x):
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)  # (N, D)
        logits = self.router(x_flat)
        probs = F.softmax(logits, dim=-1)
        top_p, top_i = torch.topk(probs, self.top_k, dim=-1)  # (N, K)
        top_p = top_p / top_p.sum(dim=-1, keepdim=True)

        # Compute all experts cleanly via einsum (fast for E=8, d_expert=64)
        # g, u: (N, E, d_expert)
        g = torch.einsum("nd,ehd->neh", x_flat, self.w_gate)
        u = torch.einsum("nd,ehd->neh", x_flat, self.w_up)
        h = F.silu(g) * u
        e_out = torch.einsum("neh,edh->ned", h, self.w_down)  # (N, E, D)

        # Gather top-k weighted sum
        idx_exp = top_i.unsqueeze(-1).expand(-1, -1, D)  # (N, K, D)
        selected = torch.gather(e_out, 1, idx_exp)  # (N, K, D)
        y = (selected * top_p.unsqueeze(-1)).sum(dim=1)
        y = self.out_norm(y).view(B, T, D)
        return y


class Block(nn.Module):
    def __init__(self, d_model, n_heads, n_experts, d_expert):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = QKNormConvAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.moe = FineGrainedMoE(d_model, n_experts=n_experts, d_expert=d_expert)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.moe(self.norm2(x))
        return x


class SmallKDAMoELM(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_layers=4, n_heads=4, n_experts=8, d_expert=64, seq_len=128):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, n_experts, d_expert) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied embeddings
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss


# ============================================================================
# 3. Per-Head & Per-Expert Muon + AdamW Optimizer with Full Instrumentation
# ============================================================================
def apply_orth(G_batch, orth_fn):
    # G_batch: (B, M, N) fp32; always orient M <= N
    transposed = False
    if G_batch.shape[-2] > G_batch.shape[-1]:
        G_batch = G_batch.mT.contiguous()
        transposed = True
    O = orth_fn(G_batch)
    if transposed:
        O = O.mT.contiguous()
    return O


class PerBlockMuon:
    def __init__(self, model, orth_fn, lr=4e-3, momentum=0.95, wd=0.1, n_heads=4):
        self.orth_fn = orth_fn
        self.lr = lr
        self.momentum = momentum
        self.wd = wd
        self.n_heads = n_heads

        self.head_params = []   # Q, K, V projections -> split into (H, d_head, d_model)
        self.expert_params = [] # (E, r, c) expert matrices -> per-expert blocks
        self.matrix_params = [] # O projections -> full matrix
        adam_params = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in name for k in [".q_proj.weight", ".k_proj.weight", ".v_proj.weight"]):
                self.head_params.append((name, p))
            elif any(k in name for k in [".w_gate", ".w_up", ".w_down"]):
                self.expert_params.append((name, p))
            elif ".o_proj.weight" in name:
                self.matrix_params.append((name, p))
            else:
                adam_params.append(p)

        self.adamw = torch.optim.AdamW(adam_params, lr=lr, betas=(0.9, 0.95), weight_decay=wd)
        self.bufs = {}
        self.flagged_events = []
        self.total_blocks = 0
        self.orth_time_s = 0.0

    @torch.no_grad()
    def step(self, step_idx, lr_mult=1.0, harvest_list=None):
        cur_lr = self.lr * lr_mult
        for pg in self.adamw.param_groups:
            pg["lr"] = cur_lr
        self.adamw.step()

        def _update_group(name, p, block_view_fn, unview_fn):
            if p.grad is None:
                return
            g = p.grad.float()
            if name not in self.bufs:
                self.bufs[name] = torch.zeros_like(g)
            buf = self.bufs[name]
            buf.mul_(self.momentum).add_(g)
            # Nesterov momentum
            m_nes = g.add(buf, alpha=self.momentum)
            blocks = block_view_fn(m_nes)  # (B, M, N)
            if harvest_list is not None and (".q_proj" in name or ".k_proj" in name or ".w_down" in name):
                harvest_list.append((step_idx, name, blocks.detach().cpu().clone()))

            t0 = time.perf_counter()
            O = apply_orth(blocks, self.orth_fn)
            self.orth_time_s += time.perf_counter() - t0

            self.total_blocks += blocks.shape[0]
            bad = count_flagged(O)
            if bad.any():
                mx = float(torch.where(torch.isfinite(O.float()), O.float().abs(), torch.full_like(O.float(), float("inf"))).max())
                self.flagged_events.append((step_idx, name, int(bad.sum()), mx))

            # Muon scale s = 0.2 * sqrt(max(m, n))
            s = 0.2 * math.sqrt(max(blocks.shape[-2], blocks.shape[-1]))
            upd = unview_fn(O.to(p.dtype))
            # Decoupled weight decay + update
            p.mul_(1.0 - cur_lr * self.wd).add_(upd, alpha=-cur_lr * s)

        for name, p in self.head_params:
            d_out, d_in = p.shape
            H = self.n_heads
            _update_group(name, p, lambda t: t.view(H, d_out // H, d_in), lambda t: t.view(d_out, d_in))

        for name, p in self.expert_params:
            _update_group(name, p, lambda t: t, lambda t: t)

        for name, p in self.matrix_params:
            _update_group(name, p, lambda t: t.unsqueeze(0), lambda t: t.squeeze(0))

    def zero_grad(self):
        self.adamw.zero_grad(set_to_none=True)
        for _, p in self.head_params + self.expert_params + self.matrix_params:
            p.grad = None


# ============================================================================
# 4. Run Training Across Methods
# ============================================================================
ORTH_ARMS = {
    "pe_bf16_s1": lambda G: pe_bf16(G, PE_S1, 8, 1.01, norm_in_fp32=False),
    "pe_bf16_s2": lambda G: pe_bf16(G, PE_S2, 8, 1.02, norm_in_fp32=False),
    "pe_fp16_safe": lambda G: pe_fp16(G, PE_S1, 8, 1.01, norm_in_fp32=True),
    "dwh4_fp32gram": lambda G: dwh_bf16(G, steps=4),
    "dwh5_fp32gram": lambda G: dwh_bf16(G, steps=5),
    "dtcbf_pe_bf16": lambda G: dtcbf_pe_bf16(G, PE_S1, U_S1, 8, 1.01),
}

STEPS = 120 if device.type == "cpu" else 500
BATCH_SIZE = 16 if device.type == "cpu" else 32
SEQ_LEN = 64 if device.type == "cpu" else 128
N_LAYERS = 2 if device.type == "cpu" else 4
N_EXPERTS = 4 if device.type == "cpu" else 8
LR = 4e-3

@torch.no_grad()
def eval_val(model, n_batches=12):
    model.eval()
    g = torch.Generator().manual_seed(999)
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(val_data, BATCH_SIZE, SEQ_LEN, g)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


if __name__ == "__main__":
  summary = {}
  harvested_momenta = []  # collect real training momenta at steps 40, 100, 159 from pe_bf16_s2 (clean trajectory)

  print(f"\n=== Training Small KDA-style + MoE LM ({STEPS} steps, B={BATCH_SIZE}, T={SEQ_LEN}, LR={LR}) ===", flush=True)
  for arm_name, orth_fn in ORTH_ARMS.items():
    torch.manual_seed(42)
    model = SmallKDAMoELM(vocab_size, d_model=256, n_layers=N_LAYERS, n_heads=4, n_experts=N_EXPERTS, d_expert=64, seq_len=SEQ_LEN).to(device)
    init_max_w = max(float(p.detach().abs().max()) for _, p in model.named_parameters())
    opt = PerBlockMuon(model, orth_fn, lr=LR, momentum=0.95, wd=0.1, n_heads=4)
    data_gen = torch.Generator().manual_seed(1234)  # paired data order across all arms!

    t_start = time.perf_counter()
    diverged_step = None
    for step in range(STEPS):
        # Warmup 5% + cosine decay to 10%
        warmup = max(1, int(0.05 * STEPS))
        if step < warmup:
            lr_mult = (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, STEPS - warmup)
            lr_mult = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))

        x, y = get_batch(train_data, BATCH_SIZE, SEQ_LEN, data_gen)
        opt.zero_grad()
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            diverged_step = step
            break
        loss.backward()
        h_list = harvested_momenta if (arm_name == "pe_bf16_s2" and step in {30, 80, STEPS - 1}) else None
        opt.step(step, lr_mult=lr_mult, harvest_list=h_list)

    wall_s = time.perf_counter() - t_start
    val_loss = eval_val(model) if diverged_step is None else float("nan")
    final_max_w = max(float(p.detach().abs().max()) for _, p in model.named_parameters() if torch.isfinite(p).all())
    any_nonfin_w = any(not torch.isfinite(p).all() for _, p in model.named_parameters())

    summary[arm_name] = {
        "val_loss": val_loss,
        "diverged_step": diverged_step,
        "flagged_events": len(opt.flagged_events),
        "total_blocks": opt.total_blocks,
        "final_max_w": final_max_w,
        "any_nonfin_w": any_nonfin_w,
        "orth_time_s": opt.orth_time_s,
        "wall_s": wall_s,
    }
    print(f"  {arm_name:<16} | val_loss={val_loss:.4f} | flagged={len(opt.flagged_events):>2}/{opt.total_blocks} "
          f"| max|W|={final_max_w:.3f} | orth={opt.orth_time_s:.2f}s | wall={wall_s:.1f}s", flush=True)


  # ============================================================================
  # 5. Measure Exact Polar-Factor Quality on REAL Harvested Training Momenta!
  # ============================================================================
  print(f"\n=== Evaluating Polar Quality on REAL Harvested Training Momenta ({len(harvested_momenta)} tensors) ===", flush=True)
  # Concatenate all harvested 64x256 blocks (Q/K heads and MoE w_down output blocks!)
  head_blocks = []
  expert_blocks = []
  for st, name, blk in harvested_momenta:
    if ".w_down" in name:
        expert_blocks.append(blk.mT.contiguous())  # (8, 64, 256)
    else:
        head_blocks.append(blk)  # (4, 64, 256)

  real_heads = torch.cat(head_blocks, dim=0).to(device)
  real_experts = torch.cat(expert_blocks, dim=0).to(device)

  # Inspect real coherence & condition numbers of harvested momenta!
  def inspect_real(label, G_b):
    U, S, Vh = torch.linalg.svd(G_b.double(), full_matrices=False)
    cond = (S[:, 0] / S[:, -1].clamp_min(1e-12))
    coh = G_b.shape[-2] * (U[:, :, 0] ** 2).amax(dim=-1)
    row_ratio = G_b.norm(dim=-1).amax(dim=-1) / G_b.norm(dim=-1).mean(dim=-1).clamp_min(1e-12)
    print(f"  {label}: shape={tuple(G_b.shape)} | cond med={cond.median():.1f} p95={cond.quantile(0.95):.1f} max={cond.max():.1f} "
          f"| coh med={coh.median():.1f} max={coh.max():.1f} | row_ratio max={row_ratio.max():.1f}", flush=True)
    return (U @ Vh).float()

  ref_heads = inspect_real("Real Q/K Head Momenta", real_heads)
  ref_experts = inspect_real("Real MoE Output Momenta", real_experts)

  eval_arms = dict(ORTH_ARMS)
  eval_arms["pe_bf16_s5"] = lambda G: pe_bf16(G, PE_S5, 8, 1.05, norm_in_fp32=False)
  eval_arms["pe_fp32_exact"] = lambda G: pe_fp32_exact(G, PE_S1, 8, 1.01)
  eval_arms["vertex_bf16"] = lambda G: vertex_bf16(G, PE_S1, 8, 1.01)
  eval_arms["vertex_fp32gram"] = lambda G: vertex_fp32gram(G, PE_S1, 8, 1.01)

  real_eval = {}
  for lbl, G_b, pref in [("real_qk_heads", real_heads, ref_heads), ("real_moe_outputs", real_experts, ref_experts)]:
    print(f"\n--- Real Momentum Quality: {lbl} (B={G_b.shape[0]}, {G_b.shape[1]}x{G_b.shape[2]}) ---", flush=True)
    print(f"{'method':<18} {'flag/tot':>9} {'med|s-1|':>9} {'p95|s-1|':>9} {'max|s-1|':>9} {'med_frob':>9}", flush=True)
    real_eval[lbl] = {}
    for name, fn in eval_arms.items():
        O = fn(G_b).float()
        bad = count_flagged(O)
        sv = torch.linalg.svdvals(torch.where(torch.isfinite(O), O, torch.zeros_like(O)))
        err = (sv - 1.0).abs().amax(dim=-1)
        frob = (O - pref).norm(dim=(-2, -1)) / math.sqrt(G_b.shape[-2])
        valid = ~bad
        r = {
            "flagged": int(bad.sum()),
            "total": int(G_b.shape[0]),
            "med_sv": float(err[valid].median()),
            "p95_sv": float(err[valid].quantile(0.95)),
            "max_sv": float(err[valid].max()),
            "med_frob": float(frob[valid].median()),
        }
        real_eval[lbl][name] = r
        print(f"{name:<18} {r['flagged']:>4}/{r['total']:<4} {r['med_sv']:>9.4f} {r['p95_sv']:>9.4f} {r['max_sv']:>9.4f} {r['med_frob']:>9.4f}", flush=True)

  with open(os.path.join(DIR, "exp3_results.json"), "w") as f:
    json.dump({"training": summary, "real_momenta": real_eval}, f, indent=2)
  print("\nSaved exp3_results.json", flush=True)
