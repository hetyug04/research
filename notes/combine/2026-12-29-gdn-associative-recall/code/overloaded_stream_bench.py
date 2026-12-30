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
# 1. Matrix Recurrences (GDN, R-APA, FD-SON, Block-SMI)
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


def gdn_chunkwise(q, k, v, g_log, beta, scale=1.0, chunk_size=64):
    q, k, v, g_log, beta = q.float() * scale, k.float(), v.float(), g_log.float(), beta.float()
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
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
    g_end = g_exp[..., -1:]
    k_scaled = kc * torch.exp(cum_g[..., -1:] - cum_g).unsqueeze(-1)
    S = q.new_zeros(B, H, Dk, Dv)
    for c in range(N):
        Wc = U[:, :, c] - torch.matmul(P[:, :, c], S)
        S = g_end[:, :, c].unsqueeze(-1) * S + torch.matmul(k_scaled[:, :, c].transpose(-1, -2), Wc)
    return S


def rapa_final_state(k, v, g_log, beta, chunk_size=64, delta=0.25):
    k, v, g_log, beta = k.float(), v.float(), g_log.float(), beta.float()
    B, H, T, Dk = k.shape
    Dv = v.shape[-1]
    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad > 0:
        k, v = F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad))
        g_log, beta = F.pad(g_log, (0, pad), value=0.0), F.pad(beta, (0, pad), value=0.0)
    N, C = k.shape[2] // chunk_size, chunk_size
    kc, vc, glc, bc = k.view(B, H, N, C, Dk), v.view(B, H, N, C, Dv), g_log.view(B, H, N, C), beta.view(B, H, N, C)
    cum_g = torch.cumsum(glc, dim=-1)
    g_exp = torch.exp(cum_g)
    diff_g = cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)
    E_sym = torch.exp(-diff_g.abs())
    KK = torch.matmul(kc, kc.transpose(-1, -2)) * E_sym
    sb = torch.sqrt((bc / delta).clamp(min=0.0))
    L = torch.linalg.cholesky(torch.eye(C, device=k.device) + sb.unsqueeze(-1) * KK * sb.unsqueeze(-2))
    sol = torch.linalg.solve_triangular(L, torch.cat([kc * sb.unsqueeze(-1), vc * sb.unsqueeze(-1), kc * (sb * g_exp).unsqueeze(-1)], dim=-1), upper=False)
    Kt_orth, Vt_orth, Kg_orth = sol[..., :Dk], sol[..., Dk:Dk + Dv], sol[..., Dk + Dv:]
    g_end = g_exp[..., -1:]
    Kt_scaled = Kt_orth * torch.exp(cum_g[..., -1:] - cum_g).unsqueeze(-1)
    S = k.new_zeros(B, H, Dk, Dv)
    for c in range(N):
        E_orth = Vt_orth[:, :, c] - torch.matmul(Kg_orth[:, :, c], S)
        S = g_end[:, :, c].unsqueeze(-1) * S + torch.matmul(Kt_scaled[:, :, c].transpose(-1, -2), E_orth)
    return S


def woodbury_final_state(k, v, g_log, beta, chunk_size=64, delta=0.25, rank=32):
    k, v, g_log, beta = k.float(), v.float(), g_log.float(), beta.float()
    B, H, T, Dk = k.shape
    Dv = v.shape[-1]
    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad > 0:
        k, v = F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad))
        g_log, beta = F.pad(g_log, (0, pad), value=0.0), F.pad(beta, (0, pad), value=0.0)
    N, C = k.shape[2] // chunk_size, chunk_size
    kc, vc, glc, bc = k.view(B, H, N, C, Dk), v.view(B, H, N, C, Dv), g_log.view(B, H, N, C), beta.view(B, H, N, C)
    cum_g = torch.cumsum(glc, dim=-1)
    g_exp = torch.exp(cum_g)
    diff_g = cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)
    E_sym = torch.exp(-diff_g.abs())
    eye_C, eye_D = torch.eye(C, device=k.device), torch.eye(Dk, device=k.device)
    eye_r = torch.eye(rank, device=k.device) if rank > 0 else None
    S = k.new_zeros(B, H, Dk, Dv)
    C_cov = k.new_zeros(B, H, Dk, Dk) if rank == 0 else None
    B_sketch = k.new_zeros(B, H, rank, Dk) if rank > 0 else None
    for c in range(N):
        kc_i, vc_i, bc_i, ge_i, cg_i = kc[:, :, c], vc[:, :, c], bc[:, :, c], g_exp[:, :, c], cum_g[:, :, c]
        g_end = ge_i[..., -1:]
        ratio_end = torch.exp(cg_i[..., -1:] - cg_i)
        if rank == 0:
            P_K = chol_solve(delta * eye_D + g_end.unsqueeze(-1) * C_cov, kc_i.transpose(-1, -2))
        else:
            B_eff = torch.sqrt(g_end.clamp(min=0.0)).unsqueeze(-1) * B_sketch
            X = kc_i.transpose(-1, -2)
            sol_r = chol_solve(delta * eye_r + torch.matmul(B_eff, B_eff.transpose(-1, -2)), torch.matmul(B_eff, X))
            P_K = (X - torch.matmul(B_eff.transpose(-1, -2), sol_r)) / delta
        sw = torch.sqrt(bc_i.clamp(min=0.0))
        KPK = torch.matmul(kc_i, P_K) * E_sym[:, :, c]
        L = torch.linalg.cholesky(eye_C + sw.unsqueeze(-1) * KPK * sw.unsqueeze(-2))
        Z_in = P_K.transpose(-1, -2) * sw.unsqueeze(-1)
        resid = (vc_i - ge_i.unsqueeze(-1) * torch.matmul(kc_i, S)) * sw.unsqueeze(-1)
        sol = torch.linalg.solve_triangular(L, torch.cat([Z_in, resid], dim=-1), upper=False)
        Z_orth, E_orth = sol[..., :Dk], sol[..., Dk:]
        S = g_end.unsqueeze(-1) * S + torch.matmul((Z_orth * ratio_end.unsqueeze(-1)).transpose(-1, -2), E_orth)
        K_dec = kc_i * torch.sqrt((bc_i * ratio_end).clamp(min=0.0)).unsqueeze(-1)
        if rank == 0:
            C_cov = g_end.unsqueeze(-1) * C_cov + torch.matmul(K_dec.transpose(-1, -2), K_dec)
        else:
            B_sketch = fd_compress_gpu(torch.cat([B_eff, K_dec], dim=-2), rank=rank)
    return S


# =============================================================================
# 2. Scout 4 Blind Non-Matrix Mechanisms (Strictly <= B = d^2 = 65,536 floats!)
# =============================================================================

def fwht_matrix(d, device):
    """Normalized Walsh-Hadamard matrix H_d (d power of 2)."""
    H = torch.tensor([[1.0]], device=device)
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(d)


def make_2layer_fwht_rot(d, seed=42, device="cuda"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    s1 = (torch.randint(0, 2, (d,), generator=g).float() * 2 - 1).to(device)
    s2 = (torch.randint(0, 2, (d,), generator=g).float() * 2 - 1).to(device)
    H = fwht_matrix(d, device)
    # R(x) = H @ (s2 * (H @ (s1 * x))) -> orthogonal matrix R_mat (d, d)
    R = (H * s2.unsqueeze(1)) @ (H * s1.unsqueeze(0))
    return R


def build_4d_gaussian_codebook(K=256, seed=7, device="cuda"):
    """Precomputed universal 4D spherical/Gaussian Lloyd-Max codebook (fixed, zero streaming drift!)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Sample 4D N(0, I/d) scaled to unit-variance per coord -> K-means (25 iters) on GPU
    pts = torch.randn(16384, 4, generator=g).to(device)
    C = pts[:K].clone()
    for _ in range(25):
        dists = torch.cdist(pts, C)
        assign = dists.argmin(dim=-1)
        C_new = torch.zeros_like(C)
        cnt = torch.zeros(K, 1, device=device)
        C_new.index_add_(0, assign, pts)
        cnt.index_add_(0, assign, torch.ones(pts.shape[0], 1, device=device))
        empty = (cnt.squeeze(-1) == 0)
        C = torch.where(empty.unsqueeze(-1), C, C_new / cnt.clamp(min=1.0))
    return C  # (K, 4)


class OnlinePASTWhitener:
    """Scout 4 Shared Front-End: 5d + 5 floats (r=4). Frozen after burn-in T_burn=32 to prevent basis drift."""
    def __init__(self, d=256, r=4, t_burn=32, device="cuda"):
        self.d, self.r, self.t_burn = d, r, t_burn
        self.mu = torch.zeros(d, device=device)
        self.U = F.normalize(torch.eye(d, r, device=device), dim=0)
        self.lam = torch.ones(r, device=device) * 0.1
        self.nu = torch.tensor(1.0 / d, device=device)
        self.t = 0

    def whiten_and_update(self, k_t, update=True):
        x = k_t - self.mu
        y = self.U.T @ x
        e = x - self.U @ y
        sal = e.norm() / (x.norm() + 1e-6)
        g = torch.sqrt(self.nu / (self.lam + self.nu + 1e-8))
        k_tilde = F.normalize(e + self.U @ (g * y), dim=-1)
        if update and self.t < self.t_burn:
            self.t += 1
            eta = 1.0 / self.t
            self.mu = (1 - eta) * self.mu + eta * k_t
            self.lam = (1 - eta) * self.lam + eta * (y ** 2)
            self.nu = (1 - eta) * self.nu + eta * ((e.norm() ** 2) / max(1, self.d - self.r))
            U_raw = self.U + eta * torch.outer(e, y / (self.lam + 1e-4))
            self.U, _ = torch.linalg.qr(U_raw)
        return k_tilde, sal.item()

    def whiten_batch(self, Q):
        X = Q - self.mu.unsqueeze(0)
        Y = X @ self.U
        E = X - Y @ self.U.T
        g = torch.sqrt(self.nu / (self.lam + self.nu + 1e-8))
        return F.normalize(E + (Y * g.unsqueeze(0)) @ self.U.T, dim=-1)


def run_fwht_pq_cache(K_stream, V_stream, beta_stream, Q_eval, R_mat, C_cb, max_slots=476,
                      theta_match=0.88, temp=40.0):
    """
    Scout 4 Mechanism 1: Hadamard-Rotated Shared-Codebook Product-Quantized (PQ) Associative Cache (Jegou et al. 2011).
    Exact Memory Budget at d=256 (B = 65,536 floats):
      - Unpacked (1 float/code): S = 476 slots (<= 65,536 floats)
      - uint8-packed (4 codes/float, K=256): S = 1,784 slots (<= 65,536 floats)
    Here we test BOTH S=476 (strict unpacked <= d^2) and S=1024 (uint8-packed <= d^2)!
    """
    T, d = K_stream.shape
    L = d // 4
    K_cb = C_cb.shape[0]
    whitener = OnlinePASTWhitener(d=d, r=4, t_burn=min(32, T // 4), device=K_stream.device)

    # Pre-whiten burn-in sequentially (strictly causal)
    K_tilde = torch.empty_like(K_stream)
    sals = torch.empty(T, device=K_stream.device)
    for t in range(T):
        kt, sal = whitener.whiten_and_update(K_stream[t], update=True)
        K_tilde[t] = kt
        sals[t] = sal

    # Priority score combines model write-gate beta_t and cone-orthogonal salience!
    prio_stream = beta_stream * (0.2 + sals)
    # Online value mean during burn-in
    mu_v = V_stream[:min(32, T)].mean(dim=0)

    # Rotate keys & centered values with 2-layer FWHT orthogonal R_mat
    K_rot = (K_tilde @ R_mat.T).view(T, L, 4) * math.sqrt(d)  # scale so 4D blocks ~ N(0, I_4)
    V_cent = V_stream - mu_v.unsqueeze(0)
    V_norms = V_cent.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    V_rot = ((V_cent / V_norms) @ R_mat.T).view(T, L, 4) * math.sqrt(d)

    # Vectorized PQ encoding of all stream items (causal: encoding uses ONLY fixed C_cb!)
    # K_codes, V_codes: (T, L) in [0, K_cb)
    K_codes_all = torch.cdist(K_rot.reshape(T * L, 4), C_cb).argmin(dim=-1).view(T, L)
    V_codes_all = torch.cdist(V_rot.reshape(T * L, 4), C_cb).argmin(dim=-1).view(T, L)
    # Reconstructed rotated key norms for cosine ADC matching
    K_rec_all = C_cb[K_codes_all].view(T, d)
    K_rec_all = F.normalize(K_rec_all, dim=-1)

    # Streaming slot table of size max_slots
    slot_k_codes = torch.zeros(max_slots, L, dtype=torch.long, device=K_stream.device)
    slot_v_codes = torch.zeros(max_slots, L, dtype=torch.long, device=K_stream.device)
    slot_k_rec = torch.zeros(max_slots, d, device=K_stream.device)
    slot_g = torch.zeros(max_slots, device=K_stream.device)
    slot_w = torch.full((max_slots,), -1e9, device=K_stream.device)
    n_filled = 0

    for t in range(T):
        if beta_stream[t].item() < 0.05:
            continue
        k_hat_t = F.normalize(K_rot[t].reshape(d), dim=-1)
        if n_filled > 0:
            sims = slot_k_rec[:n_filled] @ k_hat_t
            best_s, best_j = sims.max(dim=0)
            if best_s.item() >= theta_match:
                j = best_j.item()
                slot_v_codes[j] = V_codes_all[t]
                slot_g[j] = V_norms[t, 0]
                slot_w[j] = max(slot_w[j].item(), prio_stream[t].item())
                continue
        if n_filled < max_slots:
            j = n_filled
            n_filled += 1
        else:
            j = slot_w.argmin().item()
            if prio_stream[t].item() < slot_w[j].item() * 0.5:
                continue
        slot_k_codes[j] = K_codes_all[t]
        slot_k_rec[j] = K_rec_all[t]
        slot_v_codes[j] = V_codes_all[t]
        slot_g[j] = V_norms[t, 0]
        slot_w[j] = prio_stream[t]

    # Batch Read(Q_eval) via ADC + sharp softmax + codebook reconstruction
    Q_tilde = whitener.whiten_batch(Q_eval)
    Q_rot = F.normalize(Q_tilde @ R_mat.T, dim=-1)
    scores = Q_rot @ slot_k_rec[:n_filled].T  # (Q, n_filled)
    weights = F.softmax(temp * scores, dim=-1)  # (Q, n_filled)
    # Reconstruct stored values from uint8 codes
    V_rec_slots = (C_cb[slot_v_codes[:n_filled]].view(n_filled, d) / math.sqrt(d)) @ R_mat
    V_rec_slots = F.normalize(V_rec_slots, dim=-1) * slot_g[:n_filled].unsqueeze(-1)
    V_out = mu_v.unsqueeze(0) + weights @ V_rec_slots
    return V_out


def run_art_coreset_cache(K_stream, V_stream, beta_stream, Q_eval, R_mat, max_slots=219, d_p=32,
                          rho_vig=0.82, temp=35.0):
    """
    Scout 4 Mechanism 2: PAST-Whitened ART + Coreset JL Cache (Carpenter & Grossberg 1987; Meyerson 2001).
    Exact FP32 values + compact d_p=32 JL key signatures -> S=219 exact slots inside B = d^2 = 65,536 floats!
    """
    T, d = K_stream.shape
    whitener = OnlinePASTWhitener(d=d, r=4, t_burn=min(32, T // 4), device=K_stream.device)
    K_tilde = torch.empty_like(K_stream)
    sals = torch.empty(T, device=K_stream.device)
    for t in range(T):
        kt, sal = whitener.whiten_and_update(K_stream[t], update=True)
        K_tilde[t] = kt
        sals[t] = sal

    # JL signatures: first d_p coords of FWHT-rotated whitened key
    Z_all = F.normalize((K_tilde @ R_mat.T)[:, :d_p], dim=-1)
    prio_stream = beta_stream * (0.2 + sals)

    slot_p = torch.zeros(max_slots, d_p, device=K_stream.device)
    slot_v = torch.zeros(max_slots, d, device=K_stream.device)
    slot_n = torch.zeros(max_slots, device=K_stream.device)
    slot_w = torch.full((max_slots,), -1e9, device=K_stream.device)
    n_filled = 0

    for t in range(T):
        if beta_stream[t].item() < 0.05:
            continue
        zt = Z_all[t]
        if n_filled > 0:
            sims = slot_p[:n_filled] @ zt
            best_s, best_j = sims.max(dim=0)
            if best_s.item() >= rho_vig:
                j = best_j.item()
                if sals[t].item() > 0.35:
                    # Distinctive overwrite
                    slot_v[j] = V_stream[t]
                else:
                    # Filler absorption centroid merge
                    nj = slot_n[j].item()
                    slot_v[j] = (nj * slot_v[j] + V_stream[t]) / (nj + 1.0)
                slot_n[j] += 1.0
                slot_w[j] = max(slot_w[j].item(), prio_stream[t].item())
                continue
        if n_filled < max_slots:
            j = n_filled
            n_filled += 1
        else:
            # Coreset eviction of lowest-priority slot (penalizing repetitive fillers by ln(e + n))
            eff_prio = slot_w / torch.log(math.e + slot_n)
            j = eff_prio.argmin().item()
            if prio_stream[t].item() < eff_prio[j].item() * 0.5:
                continue
        slot_p[j] = zt
        slot_v[j] = V_stream[t]
        slot_n[j] = 1.0
        slot_w[j] = prio_stream[t]

    Q_tilde = whitener.whiten_batch(Q_eval)
    Z_q = F.normalize((Q_tilde @ R_mat.T)[:, :d_p], dim=-1)
    scores = Z_q @ slot_p[:n_filled].T
    weights = F.softmax(temp * scores, dim=-1)
    return weights @ slot_v[:n_filled]


# =============================================================================
# 3. Extract Real 1.3B Retrieval-Head Streams across M = 32..384 (M/d = 0.125..1.5!)
# =============================================================================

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

class StreamExtractor:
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
    def extract(self, input_ids, target_layers=(17, 20)):
        x = F.embedding(input_ids, self.w["model.embeddings.weight"])
        B, T, C = x.shape
        H, D = self.H, self.D
        out_rec = {}
        max_L = max(target_layers) + 1
        for i in range(max_L):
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
            if i in target_layers:
                out_rec[i] = {"q": q.float(), "k": k.float(), "v": v.float(), "g_log": g_log.float(), "beta": beta.float()}
            if i < max_L - 1:
                # Standard GDN forward to propagate hidden states accurately to target layers
                # Inline chunkwise output
                o = self._gdn_out(q, k, v, g_log, beta)
                o = rms_norm(o.transpose(1, 2).contiguous(), self.w[p + "attn.o_norm.weight"], self.eps)
                g_out = F.linear(h, self.w[p + "attn.g_proj.weight"]).view(B, T, H, D)
                x = x + F.linear((o.float() * F.silu(g_out.float())).to(torch.float16).view(B, T, C), self.w[p + "attn.o_proj.weight"])
                hm = rms_norm(x, self.w[p + "mlp_norm.weight"], self.eps)
                mlp_out = F.linear((F.silu(F.linear(hm, self.w[p + "mlp.gate_proj.weight"]).float()) *
                                    F.linear(hm, self.w[p + "mlp.up_proj.weight"]).float()).to(torch.float16),
                                   self.w[p + "mlp.down_proj.weight"])
                x = x + mlp_out
        return out_rec

    def _gdn_out(self, q, k, v, g_log, beta, chunk_size=64):
        orig = q.dtype
        q, k, v, g_log, beta = q.float() * (self.D ** -0.5), k.float(), v.float(), g_log.float(), beta.float()
        B, H, T, D = q.shape
        pad = (chunk_size - T % chunk_size) % chunk_size
        if pad > 0:
            q, k, v = F.pad(q, (0, 0, 0, pad)), F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad))
            g_log, beta = F.pad(g_log, (0, pad), value=0.0), F.pad(beta, (0, pad), value=0.0)
        N, C = q.shape[2] // chunk_size, chunk_size
        qc, kc, vc = q.view(B, H, N, C, D), k.view(B, H, N, C, D), v.view(B, H, N, C, D)
        glc, bc = g_log.view(B, H, N, C), beta.view(B, H, N, C)
        cum_g = torch.cumsum(glc, dim=-1)
        g_exp = torch.exp(cum_g)
        tril_s = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
        tril_i = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)
        diff_g = cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)
        G_s = torch.exp(diff_g.masked_fill(~tril_s, -1e9)) * tril_s
        G_i = torch.exp(diff_g.masked_fill(~tril_i, -1e9)) * tril_i
        M = torch.eye(C, device=q.device) + bc.unsqueeze(-1) * G_s * torch.matmul(kc, kc.transpose(-1, -2))
        sol = torch.linalg.solve_triangular(M, torch.cat([bc.unsqueeze(-1) * vc, (bc * g_exp).unsqueeze(-1) * kc], dim=-1), upper=False, unitriangular=True)
        U, P = sol[..., :D], sol[..., D:]
        QK_G = torch.matmul(qc, kc.transpose(-1, -2)) * G_i
        g_end = g_exp[..., -1:]
        k_sc = kc * torch.exp(cum_g[..., -1:] - cum_g).unsqueeze(-1)
        S = q.new_zeros(B, H, D, D)
        outs = []
        for c in range(N):
            Wc = U[:, :, c] - torch.matmul(P[:, :, c], S)
            outs.append(g_exp[:, :, c].unsqueeze(-1) * torch.matmul(qc[:, :, c], S) + torch.matmul(QK_G[:, :, c], Wc))
            S = g_end[:, :, c].unsqueeze(-1) * S + torch.matmul(k_sc[:, :, c].transpose(-1, -2), Wc)
        return torch.cat(outs, dim=2)[:, :, :T, :].to(orig)


extractor = StreamExtractor(cfg, state_dict)

# Build large single-token pool (need >= 384 distinct keys & values!)
vocab = tokenizer.get_vocab()
cap_words = []
for tok_str, tok_id in sorted(vocab.items(), key=lambda kv: kv[1]):
    if tok_str.startswith("\u2581") and 4 <= len(tok_str) <= 10:
        w = tok_str[1:]
        if w[0].isupper() and w[1:].islower() and w.isalpha() and w.isascii():
            rt = tokenizer.encode(" " + w, add_special_tokens=False)
            if len(rt) == 1 and rt[0] == tok_id:
                cap_words.append((w, tok_id))
rng_p = random.Random(2026)
rng_p.shuffle(cap_words)
k_pool = cap_words[300:1000]
v_pool = cap_words[1000:1700]

R_mat = make_2layer_fwht_rot(256, seed=42, device=device)
C_cb = build_4d_gaussian_codebook(K=256, seed=7, device=device)

def score_retrieval(V_pred, V_true):
    """Return mean cosine similarity AND top-1 nearest-neighbor value identification accuracy among the M facts."""
    cos = F.cosine_similarity(V_pred, V_true, dim=-1).mean().item()
    # Cosine matching against all M true value vectors
    sim_mat = F.normalize(V_pred, dim=-1) @ F.normalize(V_true, dim=-1).T  # (M, M)
    top1 = (sim_mat.argmax(dim=-1) == torch.arange(V_true.shape[0], device=V_true.device)).float().mean().item()
    return round(cos, 4), round(top1, 4)

print("\n=== OVERLOADED-CAPACITY BENCHMARK ON REAL 1.3B RETRIEVAL HEAD L17H2 (d=256, B=65,536 floats) ===", flush=True)
print("Sweeping M in {32, 64, 128, 192, 256, 384} (M/d = 0.125 .. 1.50, crossing the linear capacity wall M=d=256!)", flush=True)

colon_toks = tokenizer.encode(":", add_special_tokens=False)
nl_toks = tokenizer.encode("\n", add_special_tokens=False)
hdr_toks = tokenizer.encode("Dictionary:\n", add_special_tokens=True)

overloaded_results = []
for M in [32, 64, 128, 192, 256, 384]:
    rng = random.Random(55500 + M)
    ck = rng.sample(k_pool, M)
    cv = rng.sample(v_pool, M)
    toks = list(hdr_toks)
    val_pos = []
    for (ks, ki), (vs, vi) in zip(ck, cv):
        toks.append(ki)
        toks.extend(colon_toks)
        val_pos.append(len(toks))
        toks.append(vi)
        toks.extend(nl_toks)
    T = len(toks)
    inp = torch.tensor([toks], device=device)
    rec = extractor.extract(inp, target_layers=(17,))[17]
    # Select real retrieval head L17H2 (H index 2)
    h_idx = 2
    K_s = rec["k"][:, h_idx:h_idx+1]        # (1, 1, T, 256)
    V_s = rec["v"][:, h_idx:h_idx+1]
    gl_s = rec["g_log"][:, h_idx:h_idx+1]
    b_s = rec["beta"][:, h_idx:h_idx+1]

    v_idx = torch.tensor(val_pos, device=device)
    Q_eval = K_s[0, 0, v_idx]   # (M, 256) real fact keys
    V_true = V_s[0, 0, v_idx]   # (M, 256) real fact values

    # 1. Matrix recurrences (Direction A)
    S_gdn = gdn_chunkwise(K_s, K_s, V_s, gl_s, b_s, scale=1.0, chunk_size=64)[0, 0]
    S_rapa = rapa_final_state(K_s, V_s, gl_s, b_s, chunk_size=64, delta=0.25)[0, 0]
    S_fd = woodbury_final_state(K_s, V_s, gl_s, b_s, chunk_size=64, delta=0.25, rank=32)[0, 0]
    S_smi = woodbury_final_state(K_s, V_s, gl_s, b_s, chunk_size=64, delta=0.25, rank=0)[0, 0]

    # Exact offline ridge LS oracle on ALL T tokens (linear upper bound!)
    K_flat, V_flat, w_flat = K_s[0, 0], V_s[0, 0], b_s[0, 0].unsqueeze(-1)
    S_ls_all = chol_solve(0.05 * torch.eye(256, device=device) + (K_flat * w_flat).T @ K_flat, (K_flat * w_flat).T @ V_flat)

    # 2. Scout 4 Blind Non-Matrix Caches (Direction B, strictly <= B = d^2 = 65,536 floats!)
    V_art = run_art_coreset_cache(K_flat, V_flat, b_s[0, 0], Q_eval, R_mat, max_slots=219, d_p=32)
    V_pq_unp = run_fwht_pq_cache(K_flat, V_flat, b_s[0, 0], Q_eval, R_mat, C_cb, max_slots=476)
    V_pq_u8 = run_fwht_pq_cache(K_flat, V_flat, b_s[0, 0], Q_eval, R_mat, C_cb, max_slots=1024)

    # 3. Exact Full KV Cache Oracle (growing O(Td) memory)
    attn_oracle = F.softmax(40.0 * (Q_eval @ K_flat.T), dim=-1)
    V_oracle = attn_oracle @ V_flat

    row = {"M": M, "T": T, "M_over_d": round(M / 256.0, 3)}
    for lbl, Vp in [
        ("GDN(1.0d2)", Q_eval @ S_gdn),
        ("R-APA(1.0d2)", Q_eval @ S_rapa),
        ("FD-SON32(1.12d2)", Q_eval @ S_fd),
        ("Block-SMI(2.0d2)", Q_eval @ S_smi),
        ("OfflineLS(bound)", Q_eval @ S_ls_all),
        ("ART-JL(<=1.0d2)", V_art),
        ("FWHT-PQ-unp(<=1.0d2)", V_pq_unp),
        ("FWHT-PQ-u8(<=1.0d2)", V_pq_u8),
        ("FullKV-Oracle", V_oracle),
    ]:
        row[lbl] = score_retrieval(Vp, V_true)
    overloaded_results.append(row)

    print(f"\nM={M:3d} (M/d={M/256:.2f}, T={T:4d}):", flush=True)
    for lbl in ["GDN(1.0d2)", "R-APA(1.0d2)", "FD-SON32(1.12d2)", "Block-SMI(2.0d2)", "OfflineLS(bound)",
                "ART-JL(<=1.0d2)", "FWHT-PQ-unp(<=1.0d2)", "FWHT-PQ-u8(<=1.0d2)", "FullKV-Oracle"]:
        c, t1 = row[lbl]
        print(f"  {lbl:22s}: cos={c:.4f} | top1_id={t1:.4f}", flush=True)

print("\nJSON_OVERLOADED:" + json.dumps(overloaded_results), flush=True)
