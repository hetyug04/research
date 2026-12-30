import math
import time
import json
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))


# =============================================================================
# 1. Exact Sequential & Chunkwise WY Gated DeltaNet (and Linear Attn / Softmax)
# =============================================================================

def gdn_sequential(q, k, v, alpha, beta):
    """Reference exact sequential Gated DeltaNet.
    q, k, v: (B, H, T, D)
    alpha, beta: (B, H, T)
    S_t = alpha_t * (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
    o_t = q_t^T S_t
    """
    B, H, T, D = q.shape
    S = q.new_zeros(B, H, D, D)
    outs = []
    for t in range(T):
        qt = q[:, :, t, :]      # (B, H, D)
        kt = k[:, :, t, :]      # (B, H, D)
        vt = v[:, :, t, :]      # (B, H, D)
        at = alpha[:, :, t].unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
        bt = beta[:, :, t].unsqueeze(-1)                 # (B, H, 1)
        S = at * S
        pred = torch.einsum("bhd,bhde->bhe", kt, S)
        delta = bt * (vt - pred)
        S = S + torch.einsum("bhd,bhe->bhde", kt, delta)
        ot = torch.einsum("bhd,bhde->bhe", qt, S)
        outs.append(ot)
    return torch.stack(outs, dim=2), S


def gdn_chunkwise(q, k, v, alpha, beta, chunk_size=32):
    """Exact WY chunkwise Gated DeltaNet in pure PyTorch.
    Matches gdn_sequential to fp32 precision while running ~10-20x faster on GPU.
    """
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

    log_g = torch.cumsum(torch.log(ac), dim=-1)  # (B, H, N, C)
    g = torch.exp(log_g)                         # (B, H, N, C)
    # Gamma_diff[i, j] = exp(log_g[i] - log_g[j]) for i >= j else 0
    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_incl = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)

    log_diff = log_g.unsqueeze(-1) - log_g.unsqueeze(-2)  # (B, H, N, C, C)
    log_diff_strict = log_diff.masked_fill(~tril_strict, -1e9)
    log_diff_incl = log_diff.masked_fill(~tril_incl, -1e9)
    G_strict = torch.exp(log_diff_strict) * tril_strict
    G_incl = torch.exp(log_diff_incl) * tril_incl

    KK = torch.matmul(kc, kc.transpose(-1, -2))  # (B, H, N, C, C)
    L = bc.unsqueeze(-1) * G_strict * KK
    I_C = torch.eye(C, device=q.device, dtype=q.dtype)
    M = I_C + L  # unit lower triangular (B, H, N, C, C)

    rhs_v = bc.unsqueeze(-1) * vc
    rhs_k = (bc * g).unsqueeze(-1) * kc
    rhs = torch.cat([rhs_v, rhs_k], dim=-1)  # (B, H, N, C, 2D)
    sol = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
    U = sol[..., :D]   # (B, H, N, C, D)
    P = sol[..., D:]   # (B, H, N, C, D)

    QK_G = torch.matmul(qc, kc.transpose(-1, -2)) * G_incl  # (B, H, N, C, C)
    g_end = g[..., -1:]  # (B, H, N, 1)
    # ratio_to_end[j] = exp(log_g[-1] - log_g[j])
    ratio_end = torch.exp(log_g[..., -1:] - log_g)  # (B, H, N, C)
    k_scaled = kc * ratio_end.unsqueeze(-1)         # (B, H, N, C, D)

    S = q.new_zeros(B, H, D, D)
    outs = []
    for c in range(N):
        Uc = U[:, :, c]          # (B, H, C, D)
        Pc = P[:, :, c]          # (B, H, C, D)
        Wc = Uc - torch.matmul(Pc, S)
        # Output for chunk c
        oc = (g[:, :, c].unsqueeze(-1) * torch.matmul(qc[:, :, c], S)
              + torch.matmul(QK_G[:, :, c], Wc))
        outs.append(oc)
        # State update for chunk c
        S = g_end[:, :, c].unsqueeze(-1) * S + torch.matmul(k_scaled[:, :, c].transpose(-1, -2), Wc)

    out = torch.cat(outs, dim=2)[:, :, :T, :]
    return out, S


def gla_chunkwise(q, k, v, alpha, beta):
    """Simple scalar-gated linear attention (outer product without delta erase)."""
    # Same as GDN but without the -k^T S term: S_t = alpha_t S_{t-1} + beta_t k_t v_t^T
    B, H, T, D = q.shape
    ac = alpha.clamp(min=1e-6)
    log_g = torch.cumsum(torch.log(ac), dim=-1)  # (B, H, T)
    tril_incl = torch.tril(torch.ones(T, T, device=q.device, dtype=torch.bool), diagonal=0)
    log_diff = (log_g.unsqueeze(-1) - log_g.unsqueeze(-2)).masked_fill(~tril_incl, -1e9)
    G = torch.exp(log_diff) * tril_incl
    attn = torch.matmul(q, k.transpose(-1, -2)) * G * beta.unsqueeze(-2)
    out = torch.matmul(attn, v)
    return out


# =============================================================================
# 2. Sanity Check: Chunkwise vs Sequential GDN (forward + backward)
# =============================================================================

def run_sanity_check():
    torch.manual_seed(0)
    B, H, T, D = 2, 4, 70, 16
    q = F.normalize(torch.randn(B, H, T, D, device=device), dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(B, H, T, D, device=device), dim=-1).requires_grad_(True)
    v = torch.randn(B, H, T, D, device=device, requires_grad=True)
    alpha = torch.sigmoid(torch.randn(B, H, T, device=device) + 2.0).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(B, H, T, device=device)).requires_grad_(True)

    o_seq, S_seq = gdn_sequential(q, k, v, alpha, beta)
    loss_seq = (o_seq ** 2).mean()
    grads_seq = torch.autograd.grad(loss_seq, (q, k, v, alpha, beta))

    o_chk, S_chk = gdn_chunkwise(q, k, v, alpha, beta, chunk_size=16)
    loss_chk = (o_chk ** 2).mean()
    grads_chk = torch.autograd.grad(loss_chk, (q, k, v, alpha, beta))

    max_o = (o_seq - o_chk).abs().max().item()
    max_S = (S_seq - S_chk).abs().max().item()
    max_g = max((gs - gc).abs().max().item() for gs, gc in zip(grads_seq, grads_chk))
    print(f"[Sanity] max |o_seq - o_chk| = {max_o:.2e}, max |S_seq - S_chk| = {max_S:.2e}, max |grad diff| = {max_g:.2e}")
    assert max_o < 1e-4 and max_S < 1e-4 and max_g < 1e-4, "Chunkwise GDN mismatch!"


# =============================================================================
# 3. 2-Layer Sequence Models (Softmax, GLA, GatedDeltaNet) for MQAR
# =============================================================================

class ShortConv1d(nn.Module):
    def __init__(self, d, kernel_size=4):
        super().__init__()
        self.conv = nn.Conv1d(d, d, kernel_size=kernel_size, padding=kernel_size - 1, groups=d)
        self.k = kernel_size

    def forward(self, x):
        # x: (B, T, D)
        y = self.conv(x.transpose(1, 2))[..., :x.shape[1]].transpose(1, 2)
        return F.silu(y)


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
        self.g_proj = nn.Linear(d_model, d_model, bias=False)  # output gate (SwiGLU-style)

        if self.use_conv:
            self.q_conv = ShortConv1d(d_model, 4)
            self.k_conv = ShortConv1d(d_model, 4)
            self.v_conv = ShortConv1d(d_model, 4)

        if mode in ("gdn", "gla"):
            self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
            self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
            nn.init.constant_(self.alpha_proj.bias, 3.0)  # start near slow decay (~0.95)
            nn.init.constant_(self.beta_proj.bias, 0.0)
            self.o_norm = nn.RMSNorm(self.d_head)

    def forward(self, x, return_internals=False):
        B, T, C = x.shape
        H, D = self.n_heads, self.d_head
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        if self.use_conv:
            q = self.q_conv(q)
            k = self.k_conv(k)
            v = self.v_conv(v)

        q = q.view(B, T, H, D).transpose(1, 2)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)

        internals = None
        if self.mode == "softmax":
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            q = F.normalize(q, p=2, dim=-1, eps=1e-6)
            k = F.normalize(k, p=2, dim=-1, eps=1e-6)
            alpha = torch.sigmoid(self.alpha_proj(x)).transpose(1, 2)  # (B, H, T)
            beta = torch.sigmoid(self.beta_proj(x)).transpose(1, 2)    # (B, H, T)
            if self.mode == "gdn":
                out, S = gdn_chunkwise(q, k, v, alpha, beta, chunk_size=32)
            else:
                out = gla_chunkwise(q, k, v, alpha, beta)
                S = None
            out = self.o_norm(out)
            if return_internals:
                internals = {"q": q.detach(), "k": k.detach(), "v": v.detach(),
                             "alpha": alpha.detach(), "beta": beta.detach(),
                             "out": out.detach(), "S": S.detach() if S is not None else None}

        out = out.transpose(1, 2).contiguous().view(B, T, C)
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
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, mode="gdn", max_len=512):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, mode=mode) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx, return_internals=False):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.embed(idx) + self.pos_embed(pos)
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
# 4. Vectorized MQAR Data Generator (Standard & Multi-Fact Load Sweep)
# =============================================================================

def generate_mqar_batch(batch_size, seq_len, num_kv, vocab_size=512, num_queries=None,
                        key_pool_size=None, device="cuda", rng=None):
    """
    Layout:
      [k_1, v_1, k_2, v_2, ..., k_M, v_M, <noise...>, k_{q1}, v_{q1}, ..., k_{qQ}, v_{qQ}]
    Loss & accuracy are evaluated ONLY at the positions predicting v_{qj} given k_{qj}.
    Wait: in standard Zoology MQAR, keys are unique per sequence from [1 .. vocab_size//2 - 1]
    and values from [vocab_size//2 .. vocab_size - 1], with 0 as noise/pad token.
    Query positions are scattered in the second half (or right after noise gap) so every query
    attends back across all M facts + noise gap.
    """
    if num_queries is None:
        num_queries = min(num_kv, 32)
    # Keys in [2, V//2), values in [V//2, V), noise tokens in [1] (or random distractors)
    half_v = vocab_size // 2
    k_max = half_v if key_pool_size is None else min(half_v, key_pool_size + 2)
    num_avail_keys = k_max - 2
    assert num_avail_keys >= num_kv

    # Sample unique keys per sequence via argsort of random scores (fully vectorized on GPU!)
    scores = torch.rand(batch_size, num_avail_keys, device=device, generator=rng)
    keys = torch.argsort(scores, dim=-1)[:, :num_kv] + 2  # (B, M)
    vals = torch.randint(half_v, vocab_size, (batch_size, num_kv), device=device, generator=rng)

    # Pick num_queries indices from [0, num_kv) without replacement
    q_scores = torch.rand(batch_size, num_kv, device=device, generator=rng)
    q_idx = torch.argsort(q_scores, dim=-1)[:, :num_queries]  # (B, Q)
    q_keys = torch.gather(keys, 1, q_idx)
    q_vals = torch.gather(vals, 1, q_idx)

    # Build sequence: [KV pairs (2*M)] + [gap of token 1 (noise)] + [Q pairs (2*Q)]
    min_len = 2 * num_kv + 2 * num_queries + 4
    T = max(seq_len, min_len)
    seq = torch.ones(batch_size, T, dtype=torch.long, device=device)  # filler token = 1
    targets = torch.full((batch_size, T), -100, dtype=torch.long, device=device)

    # Place KV pairs at positions 0 .. 2*M - 1
    kv_pos = torch.arange(num_kv, device=device)
    seq[:, 2 * kv_pos] = keys
    seq[:, 2 * kv_pos + 1] = vals

    # Place query pairs in the last 2*Q positions (after a gap of >= 4 noise tokens)
    q_start = T - 2 * num_queries
    q_pos = torch.arange(num_queries, device=device)
    seq[:, q_start + 2 * q_pos] = q_keys
    seq[:, q_start + 2 * q_pos + 1] = q_vals
    # Target at position q_start + 2*q_pos predicts q_vals (standard next-token prediction!)
    targets[:, q_start + 2 * q_pos] = q_vals

    # Also return q_idx so we can stratify accuracy by fact position (early vs late)!
    return seq[:, :-1], targets[:, :-1], q_idx, q_start


# =============================================================================
# 5. Train & Diagnose across Load Ratios M / d_head
# =============================================================================

def train_and_eval(mode, num_kv, seq_len=320, d_model=128, n_heads=4, n_layers=2,
                   vocab_size=512, steps=1200, batch_size=64, lr=3e-3, seed=42):
    torch.manual_seed(seed)
    model = MQARModel(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads,
                      n_layers=n_layers, mode=mode, max_len=seq_len + 16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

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
            print(f"  [{mode} M={num_kv}] 5-step time={dt5:.3f}s (est full {steps} steps: {dt5*steps/5:.1f}s)", flush=True)
        if step in (250, 500, 1000):
            print(f"  [{mode} M={num_kv}] step={step} train_loss={loss.item():.4f}", flush=True)

    torch.cuda.synchronize()
    train_time = time.time() - t0

    # Held-out evaluation (10 batches = 640 sequences)
    model.eval()
    total_correct = 0
    total_q = 0
    early_correct, early_tot = 0, 0
    late_correct, late_tot = 0, 0
    eval_losses = []
    with torch.no_grad():
        for b_i in range(10):
            x, y, q_idx, q_start = generate_mqar_batch(
                batch_size, seq_len, num_kv, vocab_size,
                num_queries=min(num_kv, 32), device=device, rng=eval_rng
            )
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), ignore_index=-100)
            eval_losses.append(loss.item())
            preds = logits.argmax(dim=-1)
            mask = (y != -100)
            correct = (preds == y) & mask
            total_correct += correct.sum().item()
            total_q += mask.sum().item()

            # Early vs late half of stored facts
            q_positions = q_start + 2 * torch.arange(q_idx.shape[1], device=device)
            q_corr = (preds[:, q_positions] == y[:, q_positions])  # (B, Q)
            is_early = (q_idx < num_kv // 2)
            early_correct += (q_corr & is_early).sum().item()
            early_tot += is_early.sum().item()
            late_correct += (q_corr & ~is_early).sum().item()
            late_tot += (~is_early).sum().item()

    acc = total_correct / max(total_q, 1)
    early_acc = early_correct / max(early_tot, 1)
    late_acc = late_correct / max(late_tot, 1)
    avg_loss = sum(eval_losses) / len(eval_losses)

    # Diagnostic state analysis for GDN on 1 held-out batch
    diag = {}
    if mode == "gdn":
        with torch.no_grad():
            x, y, q_idx, q_start = generate_mqar_batch(
                32, seq_len, num_kv, vocab_size,
                num_queries=min(num_kv, 32), device=device, rng=eval_rng
            )
            _, inters = model(x, return_internals=True)
            for l_idx, inter in enumerate(inters):
                k = inter["k"]      # (B, H, T, D)
                q = inter["q"]      # (B, H, T, D)
                v = inter["v"]      # (B, H, T, D)
                a = inter["alpha"]  # (B, H, T)
                b = inter["beta"]   # (B, H, T)
                # Value tokens are at odd indices 1, 3, ..., 2*M-1 (after conv1d mixes k_i and v_i!)
                # Let's measure BOTH key-pos (even) and val-pos (odd) statistics, plus gap tokens
                val_pos = 2 * torch.arange(num_kv, device=device) + 1
                key_pos = 2 * torch.arange(num_kv, device=device)
                gap_start = 2 * num_kv
                gap_end = q_start

                # Pairwise key cosine coherence at value-write positions (where k_i->v_i is bound!)
                kv_k = k[:, :, val_pos, :]  # (B, H, M, D)
                gram = torch.matmul(kv_k, kv_k.transpose(-1, -2))  # (B, H, M, M)
                eye = torch.eye(num_kv, device=device, dtype=torch.bool)
                off_diag = gram.abs().masked_select(~eye).view(32, n_heads, num_kv * (num_kv - 1))
                mean_coh = off_diag.mean().item()
                max_coh = off_diag.max(dim=-1).values.mean().item()
                # Effective rank of K_facts via singular values (run on CPU for T4 cuSOLVER compatibility)
                svals = torch.linalg.svdvals(kv_k.float().cpu())  # (B, H, min(M, D))
                p_sv = (svals ** 2) / (svals ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-12)
                eff_rank = torch.exp(-(p_sv * torch.log(p_sv.clamp(min=1e-12))).sum(dim=-1)).mean().item()

                # Compare actual GDN state at start of queries vs exact offline ridge/LS oracle on the SAME (k, v)
                # Extract state right before query section (at t = q_start)
                _, S_before_q = gdn_chunkwise(
                    q[:, :, :q_start], k[:, :, :q_start], v[:, :, :q_start],
                    a[:, :, :q_start], b[:, :, :q_start], chunk_size=32
                )
                # Target values v at the matching fact positions (val_pos)
                kv_v = v[:, :, val_pos, :]  # (B, H, M, D)
                # Compute exact offline Least Squares S* = (K^T K + 1e-3 I)^-1 K^T V on CPU
                kv_k_cpu = kv_k.float().cpu()
                kv_v_cpu = kv_v.float().cpu()
                KtK = torch.matmul(kv_k_cpu.transpose(-1, -2), kv_k_cpu)  # (B, H, D, D)
                KtV = torch.matmul(kv_k_cpu.transpose(-1, -2), kv_v_cpu)  # (B, H, D, D)
                eye_d = torch.eye(kv_k.shape[-1])
                S_ls = torch.linalg.solve(KtK + 1e-3 * eye_d, KtV).to(device)  # (B, H, D, D)

                # Also compute pure GDN on ONLY the M fact writes (no noise gap / no key-pos writes)
                _, S_gdn_clean = gdn_chunkwise(
                    kv_k, kv_k, kv_v,
                    a[:, :, val_pos], b[:, :, val_pos], chunk_size=32
                )
                # Compare cosine similarity of retrieved vectors vs true kv_v at fact positions
                pred_gdn_full = torch.matmul(kv_k, S_before_q)
                pred_gdn_clean = torch.matmul(kv_k, S_gdn_clean)
                pred_ls = torch.matmul(kv_k, S_ls)
                cos_gdn_full = F.cosine_similarity(pred_gdn_full, kv_v, dim=-1).mean().item()
                cos_gdn_clean = F.cosine_similarity(pred_gdn_clean, kv_v, dim=-1).mean().item()
                cos_ls = F.cosine_similarity(pred_ls, kv_v, dim=-1).mean().item()

                # Relative MSE
                v_norm2 = (kv_v ** 2).mean().item() + 1e-8
                nmse_gdn_full = ((pred_gdn_full - kv_v) ** 2).mean().item() / v_norm2
                nmse_gdn_clean = ((pred_gdn_clean - kv_v) ** 2).mean().item() / v_norm2
                nmse_ls = ((pred_ls - kv_v) ** 2).mean().item() / v_norm2

                # Early vs late cosine in S_before_q
                cos_early = F.cosine_similarity(pred_gdn_full[:, :, :num_kv//2], kv_v[:, :, :num_kv//2], dim=-1).mean().item()
                cos_late = F.cosine_similarity(pred_gdn_full[:, :, num_kv//2:], kv_v[:, :, num_kv//2:], dim=-1).mean().item()

                diag[f"L{l_idx}"] = {
                    "mean_coh": round(mean_coh, 4),
                    "max_coh": round(max_coh, 4),
                    "eff_rank": round(eff_rank, 2),
                    "alpha_val": round(a[:, :, val_pos].mean().item(), 4),
                    "beta_val": round(b[:, :, val_pos].mean().item(), 4),
                    "alpha_key": round(a[:, :, key_pos].mean().item(), 4),
                    "beta_key": round(b[:, :, key_pos].mean().item(), 4),
                    "alpha_gap": round(a[:, :, gap_start:gap_end].mean().item(), 4),
                    "beta_gap": round(b[:, :, gap_start:gap_end].mean().item(), 4),
                    "cos_gdn_full": round(cos_gdn_full, 4),
                    "cos_gdn_clean": round(cos_gdn_clean, 4),
                    "cos_ls_oracle": round(cos_ls, 4),
                    "nmse_gdn_full": round(nmse_gdn_full, 4),
                    "nmse_gdn_clean": round(nmse_gdn_clean, 4),
                    "nmse_ls_oracle": round(nmse_ls, 4),
                    "cos_early": round(cos_early, 4),
                    "cos_late": round(cos_late, 4),
                }

    res = {
        "mode": mode, "M": num_kv, "d_head": d_model // n_heads, "load_ratio": num_kv / (d_model // n_heads),
        "acc": round(acc, 4), "early_acc": round(early_acc, 4), "late_acc": round(late_acc, 4),
        "loss": round(avg_loss, 4), "train_s": round(train_time, 1), "diag": diag
    }
    print(f"RESULT {mode:8s} M={num_kv:3d} (M/d={num_kv/(d_model//n_heads):.2f}) | "
          f"acc={acc:.4f} (early={early_acc:.4f}, late={late_acc:.4f}) loss={avg_loss:.4f} [{train_time:.1f}s]")
    if diag:
        for k_l, d_l in diag.items():
            print(f"   {k_l}: eff_rank={d_l['eff_rank']}/{d_model//n_heads} coh(mean/max)={d_l['mean_coh']}/{d_l['max_coh']} | "
                  f"cos(GDN_full={d_l['cos_gdn_full']}, GDN_clean={d_l['cos_gdn_clean']}, LS_oracle={d_l['cos_ls_oracle']}) | "
                  f"early/late={d_l['cos_early']}/{d_l['cos_late']} | "
                  f"beta(v/k/g)={d_l['beta_val']}/{d_l['beta_key']}/{d_l['beta_gap']} alpha(v/k/g)={d_l['alpha_val']}/{d_l['alpha_key']}/{d_l['alpha_gap']}")
    return res


if __name__ == "__main__":
    run_sanity_check()
    results = []
    # Quick diagnostic sweep: softmax oracle (M=32, 64), gla (M=16, 32), gdn (M=16, 32, 48, 64)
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
        seq_len = max(224, 2 * M + 72)
        res = train_and_eval(mode=mode, num_kv=M, seq_len=seq_len, d_model=128, n_heads=4,
                             n_layers=2, vocab_size=256, steps=1000, batch_size=64, lr=3e-3, seed=42)
        results.append(res)
    print("JSON_SUMMARY:" + json.dumps(results))
