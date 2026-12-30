import math
import time
import json
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""), flush=True)


# =============================================================================
# 1. Exact Chunkwise WY Gated DeltaNet + Reference Sequential + GLA
# =============================================================================

def gdn_sequential(q, k, v, alpha, beta):
    B, H, T, D = q.shape
    S = q.new_zeros(B, H, D, D)
    outs = []
    for t in range(T):
        qt, kt, vt = q[:, :, t], k[:, :, t], v[:, :, t]
        at = alpha[:, :, t].unsqueeze(-1).unsqueeze(-1)
        bt = beta[:, :, t].unsqueeze(-1)
        S = at * S
        pred = torch.einsum("bhd,bhde->bhe", kt, S)
        delta = bt * (vt - pred)
        S = S + torch.einsum("bhd,bhe->bhde", kt, delta)
        outs.append(torch.einsum("bhd,bhde->bhe", qt, S))
    return torch.stack(outs, dim=2), S


def gdn_chunkwise(q, k, v, alpha, beta, chunk_size=64):
    B, H, T, D = q.shape
    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        alpha = F.pad(alpha, (0, pad), value=1.0)
        beta = F.pad(beta, (0, pad), value=0.0)
    T_pad = q.shape[2]
    N = T_pad // chunk_size
    C = chunk_size

    qc = q.view(B, H, N, C, D)
    kc = k.view(B, H, N, C, D)
    vc = v.view(B, H, N, C, D)
    ac = alpha.view(B, H, N, C).clamp(min=1e-6)
    bc = beta.view(B, H, N, C)

    log_g = torch.cumsum(torch.log(ac), dim=-1)
    g = torch.exp(log_g)

    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_incl = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)

    log_diff = log_g.unsqueeze(-1) - log_g.unsqueeze(-2)
    G_strict = torch.exp(log_diff.masked_fill(~tril_strict, -1e9)) * tril_strict
    G_incl = torch.exp(log_diff.masked_fill(~tril_incl, -1e9)) * tril_incl

    KK = torch.matmul(kc, kc.transpose(-1, -2))
    L = bc.unsqueeze(-1) * G_strict * KK
    M = torch.eye(C, device=q.device, dtype=q.dtype) + L

    rhs = torch.cat([bc.unsqueeze(-1) * vc, (bc * g).unsqueeze(-1) * kc], dim=-1)
    sol = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
    U, P = sol[..., :D], sol[..., D:]

    QK_G = torch.matmul(qc, kc.transpose(-1, -2)) * G_incl
    g_end = g[..., -1:]
    k_scaled = kc * torch.exp(log_g[..., -1:] - log_g).unsqueeze(-1)

    S = q.new_zeros(B, H, D, D)
    outs = []
    for c in range(N):
        Wc = U[:, :, c] - torch.matmul(P[:, :, c], S)
        oc = g[:, :, c].unsqueeze(-1) * torch.matmul(qc[:, :, c], S) + torch.matmul(QK_G[:, :, c], Wc)
        outs.append(oc)
        S = g_end[:, :, c].unsqueeze(-1) * S + torch.matmul(k_scaled[:, :, c].transpose(-1, -2), Wc)

    return torch.cat(outs, dim=2)[:, :, :T, :], S


def gla_parallel(q, k, v, alpha, beta):
    B, H, T, D = q.shape
    log_g = torch.cumsum(torch.log(alpha.clamp(min=1e-6)), dim=-1)
    tril_incl = torch.tril(torch.ones(T, T, device=q.device, dtype=torch.bool), diagonal=0)
    log_diff = (log_g.unsqueeze(-1) - log_g.unsqueeze(-2)).masked_fill(~tril_incl, -1e9)
    G = torch.exp(log_diff) * tril_incl
    attn = torch.matmul(q, k.transpose(-1, -2)) * G * beta.unsqueeze(-2)
    return torch.matmul(attn, v)


# =============================================================================
# 2. Properly Initialized 2-Layer Causal Sequence Models (GPT-2 std=0.02 + RoPE)
# =============================================================================

def apply_rope(x):
    # x: (B, H, T, D)
    B, H, T, D = x.shape
    half = D // 2
    freqs = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half))
    pos = torch.arange(T, device=x.device, dtype=x.dtype)
    ang = torch.outer(pos, freqs)  # (T, half)
    cos, sin = ang.cos()[None, None], ang.sin()[None, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class ShortConv1d(nn.Module):
    def __init__(self, d, kernel_size=4):
        super().__init__()
        self.conv = nn.Conv1d(d, d, kernel_size=kernel_size, padding=kernel_size - 1, groups=d)

    def forward(self, x):
        return F.silu(self.conv(x.transpose(1, 2))[..., :x.shape[1]].transpose(1, 2))


class SequenceMixer(nn.Module):
    def __init__(self, d_model, n_heads, mode="gdn", use_conv=True):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.mode = mode
        self.use_conv = use_conv and (mode != "softmax")

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)

        if self.use_conv:
            self.q_conv = ShortConv1d(d_model, 4)
            self.k_conv = ShortConv1d(d_model, 4)
            self.v_conv = ShortConv1d(d_model, 4)

        if mode in ("gdn", "gla"):
            self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
            self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
            self.o_norm = nn.RMSNorm(self.d_head)

    def forward(self, x, return_internals=False):
        B, T, C = x.shape
        H, D = self.n_heads, self.d_head
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        if self.use_conv:
            q, k, v = self.q_conv(q), self.k_conv(k), self.v_conv(v)

        q = q.view(B, T, H, D).transpose(1, 2)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)

        internals = None
        if self.mode == "softmax":
            q = apply_rope(q)
            k = apply_rope(k)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            q = F.normalize(q, p=2, dim=-1, eps=1e-6)
            k = F.normalize(k, p=2, dim=-1, eps=1e-6)
            alpha = torch.sigmoid(self.alpha_proj(x)).transpose(1, 2)
            beta = torch.sigmoid(self.beta_proj(x)).transpose(1, 2)
            if self.mode == "gdn":
                out, S = gdn_chunkwise(q, k, v, alpha, beta, chunk_size=64)
            else:
                out = gla_parallel(q, k, v, alpha, beta)
                S = None
            out = self.o_norm(out)
            if return_internals:
                internals = {"q": q.detach(), "k": k.detach(), "v": v.detach(),
                             "alpha": alpha.detach(), "beta": beta.detach()}

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        if self.mode != "softmax":
            out = out * F.silu(self.g_proj(x))
        out = self.o_proj(out)
        if return_internals:
            return out, internals
        return out


class Block(nn.Module):
    def __init__(self, d_model, n_heads, mode="gdn"):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.mixer = SequenceMixer(d_model, n_heads, mode=mode)
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2, bias=False),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model, bias=False),
        )

    def forward(self, x, return_internals=False):
        if return_internals:
            m, inter = self.mixer(self.norm1(x), return_internals=True)
            x = x + m
            x = x + self.ffn(self.norm2(x))
            return x, inter
        x = x + self.mixer(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class MQARModel(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, mode="gdn"):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, mode=mode) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)
        for blk in self.blocks:
            if hasattr(blk.mixer, "alpha_proj"):
                nn.init.constant_(blk.mixer.alpha_proj.bias, 3.0)
                nn.init.constant_(blk.mixer.beta_proj.bias, 0.0)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, return_internals=False):
        x = self.embed(idx)
        inters = []
        for blk in self.blocks:
            if return_internals:
                x, inter = blk(x, return_internals=True)
                inters.append(inter)
            else:
                x = blk(x)
        logits = self.head(self.norm(x))
        if return_internals:
            return logits, inters
        return logits


# =============================================================================
# 3. Standard Zoology-style MQAR Data Generator (Vectorized on GPU)
# =============================================================================

def generate_mqar_batch(batch_size, seq_len, num_kv, vocab_size=256, num_queries=None,
                        device="cuda", rng=None):
    """
    Keys in [2, V//2), Values in [V//2, V), Noise filler = 1.
    First 2*M tokens: k_1, v_1, ..., k_M, v_M.
    Remaining tokens: noise filler with Q query pairs (k_{qj}, v_{qj}) placed at random non-overlapping
    positions (or in second half) - wait: placing Q queries randomly in the second half is standard Zoology!
    Here we place Q queries consecutively at the tail after a gap, which is clean and position-invariant
    because we removed absolute pos_embed (using RoPE for softmax and conv/recurrence for GDN/GLA).
    """
    if num_queries is None:
        num_queries = min(num_kv, 32)
    half_v = vocab_size // 2
    num_avail_keys = half_v - 2
    assert num_avail_keys >= num_kv

    scores = torch.rand(batch_size, num_avail_keys, device=device, generator=rng)
    keys = torch.argsort(scores, dim=-1)[:, :num_kv] + 2
    vals = torch.randint(half_v, vocab_size, (batch_size, num_kv), device=device, generator=rng)

    q_scores = torch.rand(batch_size, num_kv, device=device, generator=rng)
    q_idx = torch.argsort(q_scores, dim=-1)[:, :num_queries]
    q_keys = torch.gather(keys, 1, q_idx)
    q_vals = torch.gather(vals, 1, q_idx)

    T = max(seq_len, 2 * num_kv + 2 * num_queries + 8)
    seq = torch.ones(batch_size, T, dtype=torch.long, device=device)
    targets = torch.full((batch_size, T), -100, dtype=torch.long, device=device)

    kv_pos = torch.arange(num_kv, device=device)
    seq[:, 2 * kv_pos] = keys
    seq[:, 2 * kv_pos + 1] = vals

    q_start = T - 2 * num_queries
    q_pos = torch.arange(num_queries, device=device)
    seq[:, q_start + 2 * q_pos] = q_keys
    seq[:, q_start + 2 * q_pos + 1] = q_vals
    targets[:, q_start + 2 * q_pos] = q_vals

    return seq[:, :-1], targets[:, :-1], q_idx, q_start


# =============================================================================
# 4. Train & Diagnose
# =============================================================================

def train_and_eval(mode, num_kv, seq_len=256, d_model=128, n_heads=4, n_layers=2,
                   vocab_size=256, steps=1500, batch_size=64, lr=2e-3, seed=42):
    torch.manual_seed(seed)
    model = MQARModel(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads,
                      n_layers=n_layers, mode=mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    def lr_lambda(step):
        if step < 100:
            return (step + 1) / 100.0
        prog = (step - 100) / max(1, steps - 100)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    train_rng = torch.Generator(device=device).manual_seed(seed * 100 + 1)
    eval_rng = torch.Generator(device=device).manual_seed(99999)

    t0 = time.time()
    for step in range(1, steps + 1):
        x, y, _, _ = generate_mqar_batch(batch_size, seq_len, num_kv, vocab_size,
                                         num_queries=min(num_kv, 32), device=device, rng=train_rng)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 5:
            torch.cuda.synchronize()
            dt5 = time.time() - t0
            print(f"  [{mode} M={num_kv}] 5-step={dt5:.3f}s (est {steps} steps: {dt5*steps/5:.1f}s)", flush=True)
        if step in (300, 600, 1000, 1500):
            print(f"  [{mode} M={num_kv}] step={step} train_loss={loss.item():.4f}", flush=True)

    torch.cuda.synchronize()
    train_time = time.time() - t0

    model.eval()
    total_correct = total_q = early_c = early_t = late_c = late_t = 0
    eval_losses = []
    with torch.no_grad():
        for _ in range(10):
            x, y, q_idx, q_start = generate_mqar_batch(
                batch_size, seq_len, num_kv, vocab_size,
                num_queries=min(num_kv, 32), device=device, rng=eval_rng
            )
            logits = model(x)
            eval_losses.append(F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), ignore_index=-100).item())
            preds = logits.argmax(dim=-1)
            mask = (y != -100)
            total_correct += ((preds == y) & mask).sum().item()
            total_q += mask.sum().item()

            q_positions = q_start + 2 * torch.arange(q_idx.shape[1], device=device)
            q_corr = (preds[:, q_positions] == y[:, q_positions])
            is_early = (q_idx < num_kv // 2)
            early_c += (q_corr & is_early).sum().item()
            early_t += is_early.sum().item()
            late_c += (q_corr & ~is_early).sum().item()
            late_t += (~is_early).sum().item()

    acc = total_correct / max(total_q, 1)
    early_acc = early_c / max(early_t, 1)
    late_acc = late_c / max(late_t, 1)
    avg_loss = sum(eval_losses) / len(eval_losses)

    diag = {}
    if mode == "gdn":
        with torch.no_grad():
            x, y, q_idx, q_start = generate_mqar_batch(
                32, seq_len, num_kv, vocab_size,
                num_queries=min(num_kv, 32), device=device, rng=eval_rng
            )
            _, inters = model(x, return_internals=True)
            for l_idx, inter in enumerate(inters):
                k, q, v, a, b = inter["k"], inter["q"], inter["v"], inter["alpha"], inter["beta"]
                val_pos = 2 * torch.arange(num_kv, device=device) + 1
                key_pos = 2 * torch.arange(num_kv, device=device)
                gap_start, gap_end = 2 * num_kv, q_start

                kv_k = k[:, :, val_pos, :]
                kv_v = v[:, :, val_pos, :]
                gram = torch.matmul(kv_k, kv_k.transpose(-1, -2))
                eye = torch.eye(num_kv, device=device, dtype=torch.bool)
                off_diag = gram.abs().masked_select(~eye).view(32, n_heads, num_kv * (num_kv - 1))
                mean_coh = off_diag.mean().item()
                max_coh = off_diag.max(dim=-1).values.mean().item()

                svals = torch.linalg.svdvals(kv_k.float().cpu())
                p_sv = (svals ** 2) / (svals ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-12)
                eff_rank = torch.exp(-(p_sv * torch.log(p_sv.clamp(min=1e-12))).sum(dim=-1)).mean().item()

                _, S_before_q = gdn_chunkwise(
                    q[:, :, :q_start], k[:, :, :q_start], v[:, :, :q_start],
                    a[:, :, :q_start], b[:, :, :q_start], chunk_size=64
                )
                _, S_gdn_clean = gdn_chunkwise(
                    kv_k, kv_k, kv_v, a[:, :, val_pos], b[:, :, val_pos], chunk_size=64
                )
                # Also test ideal beta=1, alpha=1 single-pass GDN on kv_k, kv_v
                _, S_gdn_ideal = gdn_chunkwise(
                    kv_k, kv_k, kv_v, torch.ones_like(a[:, :, val_pos]), torch.ones_like(b[:, :, val_pos]), chunk_size=64
                )
                kv_k_cpu, kv_v_cpu = kv_k.float().cpu(), kv_v.float().cpu()
                KtK = torch.matmul(kv_k_cpu.transpose(-1, -2), kv_k_cpu)
                KtV = torch.matmul(kv_k_cpu.transpose(-1, -2), kv_v_cpu)
                S_ls = torch.linalg.solve(KtK + 1e-3 * torch.eye(kv_k.shape[-1]), KtV).to(device)

                pred_full = torch.matmul(kv_k, S_before_q)
                pred_clean = torch.matmul(kv_k, S_gdn_clean)
                pred_ideal = torch.matmul(kv_k, S_gdn_ideal)
                pred_ls = torch.matmul(kv_k, S_ls)

                cos_full = F.cosine_similarity(pred_full, kv_v, dim=-1).mean().item()
                cos_clean = F.cosine_similarity(pred_clean, kv_v, dim=-1).mean().item()
                cos_ideal = F.cosine_similarity(pred_ideal, kv_v, dim=-1).mean().item()
                cos_ls = F.cosine_similarity(pred_ls, kv_v, dim=-1).mean().item()
                cos_early = F.cosine_similarity(pred_full[:, :, :num_kv//2], kv_v[:, :, :num_kv//2], dim=-1).mean().item()
                cos_late = F.cosine_similarity(pred_full[:, :, num_kv//2:], kv_v[:, :, num_kv//2:], dim=-1).mean().item()

                # Also check actual query-key alignment: cosine(q_at_query, k_at_val_pos_of_same_fact)
                q_positions = q_start + 2 * torch.arange(q_idx.shape[1], device=device)
                q_at_q = q[:, :, q_positions, :]
                gather_idx = q_idx[:, None, :, None].expand(32, n_heads, q_idx.shape[1], kv_k.shape[-1])
                matched_k = torch.gather(kv_k, 2, gather_idx)
                qk_align = F.cosine_similarity(q_at_q, matched_k, dim=-1).mean().item()

                diag[f"L{l_idx}"] = {
                    "eff_rank": round(eff_rank, 2),
                    "mean_coh": round(mean_coh, 4),
                    "max_coh": round(max_coh, 4),
                    "qk_align": round(qk_align, 4),
                    "cos_full": round(cos_full, 4),
                    "cos_clean": round(cos_clean, 4),
                    "cos_ideal1": round(cos_ideal, 4),
                    "cos_ls": round(cos_ls, 4),
                    "cos_early": round(cos_early, 4),
                    "cos_late": round(cos_late, 4),
                    "beta_vkg": [round(b[:, :, val_pos].mean().item(), 3),
                                 round(b[:, :, key_pos].mean().item(), 3),
                                 round(b[:, :, gap_start:gap_end].mean().item(), 3)],
                    "alpha_vkg": [round(a[:, :, val_pos].mean().item(), 4),
                                  round(a[:, :, key_pos].mean().item(), 4),
                                  round(a[:, :, gap_start:gap_end].mean().item(), 4)],
                }

    res = {
        "mode": mode, "M": num_kv, "d_head": d_model // n_heads, "load_ratio": num_kv / (d_model // n_heads),
        "acc": round(acc, 4), "early_acc": round(early_acc, 4), "late_acc": round(late_acc, 4),
        "loss": round(avg_loss, 4), "train_s": round(train_time, 1), "diag": diag
    }
    print(f"RESULT {mode:8s} M={num_kv:3d} (M/d={num_kv/(d_model//n_heads):.2f}) | "
          f"acc={acc:.4f} (early={early_acc:.4f}, late={late_acc:.4f}) loss={avg_loss:.4f} [{train_time:.1f}s]", flush=True)
    for k_l, d_l in diag.items():
        print(f"   {k_l}: rank={d_l['eff_rank']}/32 coh={d_l['mean_coh']}/{d_l['max_coh']} qk={d_l['qk_align']} | "
              f"cos(full={d_l['cos_full']}, clean={d_l['cos_clean']}, b1a1={d_l['cos_ideal1']}, LS={d_l['cos_ls']}) | "
              f"e/l={d_l['cos_early']}/{d_l['cos_late']} | b={d_l['beta_vkg']} a={d_l['alpha_vkg']}", flush=True)
    return res


if __name__ == "__main__":
    # Sanity check chunk_size=64
    torch.manual_seed(0)
    B, H, T, D = 2, 4, 130, 16
    q = F.normalize(torch.randn(B, H, T, D, device=device), dim=-1)
    k = F.normalize(torch.randn(B, H, T, D, device=device), dim=-1)
    v = torch.randn(B, H, T, D, device=device)
    alpha = torch.sigmoid(torch.randn(B, H, T, device=device) + 2.5)
    beta = torch.sigmoid(torch.randn(B, H, T, device=device))
    o1, S1 = gdn_sequential(q, k, v, alpha, beta)
    o2, S2 = gdn_chunkwise(q, k, v, alpha, beta, chunk_size=64)
    print(f"[Sanity C=64] max_o={(o1-o2).abs().max().item():.2e}, max_S={(S1-S2).abs().max().item():.2e}", flush=True)
    assert (o1 - o2).abs().max().item() < 1e-4

    results = []
    # Sweep d_head=32 (d_model=128, n_heads=4)
    runs = [
        ("softmax", 32),
        ("softmax", 64),
        ("gla", 16),
        ("gla", 32),
        ("gdn", 16),
        ("gdn", 32),
        ("gdn", 48),
        ("gdn", 64),
    ]
    for mode, M in runs:
        seq_len = max(208, 2 * M + 72)
        res = train_and_eval(mode=mode, num_kv=M, seq_len=seq_len, d_model=128, n_heads=4,
                             n_layers=2, vocab_size=256, steps=1500, batch_size=64, lr=2e-3, seed=42)
        results.append(res)
    print("JSON_SUMMARY:" + json.dumps(results), flush=True)
