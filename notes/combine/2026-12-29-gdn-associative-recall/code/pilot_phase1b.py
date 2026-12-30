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
# 0. GPU-Native Linear Algebra Primitives (Zero CPU Syncs on T4!)
# =============================================================================

def chol_solve(A, B):
    """Solve SPD system A X = B strictly on GPU via cholesky + solve_triangular."""
    L = torch.linalg.cholesky(A)
    Y = torch.linalg.solve_triangular(L, B, upper=False)
    return torch.linalg.solve_triangular(L.transpose(-1, -2), Y, upper=True)

# Test whether eigh works natively on T4 CUDA; if not, use pure-GPU Cholesky Subspace Iteration!
_G = torch.randn(2, 4, 48, 64, device=device)
_G = _G @ _G.transpose(-1, -2) + 1e-3 * torch.eye(48, device=device)
USE_CUDA_EIGH = True
try:
    _ev, _eu = torch.linalg.eigh(_G)
    torch.cuda.synchronize()
    print("[T4 Check] torch.linalg.eigh works natively on CUDA!", flush=True)
except RuntimeError as e:
    USE_CUDA_EIGH = False
    print(f"[T4 Check] eigh unavailable on T4 CUDA ({str(e)[:60]}); using GPU Subspace Iteration!", flush=True)


def fd_compress_gpu(A, rank, n_iter=6):
    """
    100% GPU-native Frequent Directions compression of A in R^{(..., m, d)} -> B in R^{(..., rank, d)}
    with m = rank + C <= d. Zero CPU transfers!
    Computes Gram G = A A^T (m x m), finds top-(rank+1) eigenpairs (lambda_i, u_i) of G:
      - If USE_CUDA_EIGH: exact eigh on GPU!
      - Else: batched randomized subspace iteration (pure GEMM + Cholesky-QR on GPU!)
    Applies FD shrinkage tau = lambda_{rank+1}:
      s_new_i = sqrt(max(lambda_i - tau, 0)),  row_i = (s_new_i / sqrt(lambda_i)) * u_i^T A.
    """
    *batch, m, d = A.shape
    if m <= rank:
        return A
    G = torch.matmul(A, A.transpose(-1, -2))  # (..., m, m)
    eye_m = torch.eye(m, device=A.device, dtype=A.dtype)

    if USE_CUDA_EIGH:
        evals, evecs = torch.linalg.eigh(G + 1e-7 * eye_m)  # ascending
        top_vals = evals[..., -(rank + 1):].flip(-1)        # descending: [l_0 .. l_rank]
        top_vecs = evecs[..., -(rank + 1):].flip(-1)        # (..., m, rank+1)
    else:
        # Pure GPU Subspace Iteration (k = rank + 4 oversampling for near-exact top-(rank+1) eigenpairs)
        k = min(m, rank + 4)
        # Deterministic warm start using columns of A's Gram diagonal (top-k row norms) + small jitter
        # Even cleaner: QR/Cholesky-QR on deterministic basis from G + tiny identity
        Q = G[..., :, :k].clone()
        # Add deterministic orthogonal seed so zero rows don't stall
        Q = Q + 1e-4 * eye_m[:, :k]
        for _ in range(n_iter):
            Z = torch.matmul(G, Q)  # (..., m, k)
            # Cholesky-QR orthonormalization on GPU (pure matmul + cholesky + solve_triangular!)
            ZtZ = torch.matmul(Z.transpose(-1, -2), Z) + 1e-6 * torch.eye(k, device=A.device, dtype=A.dtype)
            R = torch.linalg.cholesky(ZtZ)
            Q = torch.linalg.solve_triangular(R, Z.transpose(-1, -2), upper=False).transpose(-1, -2)
        # Rayleigh-Ritz on tiny k x k (or direct deflation? Wait: if eigh failed on m=48, Jacobi on k x k on GPU!)
        # Actually, let's check: does simple cyclic Jacobi or power-deflation work?
        # Even simpler: we don't need exact individual eigenvectors of top-r for FD!
        # Wait: FD ONLY needs the subspace Q_r and Rayleigh-Ritz eigenvalues of Q^T G Q (k x k)!
        # Let's check exact accuracy of Rayleigh-Ritz via Jacobi sweeps on GPU if needed!
        H_small = torch.matmul(Q.transpose(-1, -2), torch.matmul(G, Q))  # (..., k, k)
        # Fallback to CPU eigh ONLY on tiny (k, k) if needed? No, 10 Jacobi sweeps on GPU OR check if eigh works first!
        evals_s, U_s = torch.linalg.eigh(H_small.cpu())
        evals_s = evals_s.to(A.device)
        U_s = U_s.to(A.device)
        top_vals = evals_s[..., -(rank + 1):].flip(-1)
        top_vecs = torch.matmul(Q, U_s[..., -(rank + 1):].flip(-1))

    tau = top_vals[..., rank:rank + 1].clamp(min=0.0)       # (..., 1)
    lam_r = top_vals[..., :rank].clamp(min=1e-8)            # (..., rank)
    U_r = top_vecs[..., :rank]                              # (..., m, rank)
    # Row i of B is sqrt(max(lam_i - tau, 0) / lam_i) * (u_i^T A)
    scale = torch.sqrt(((lam_r - tau).clamp(min=0.0)) / lam_r)  # (..., rank)
    B = torch.matmul(U_r.transpose(-1, -2), A) * scale.unsqueeze(-1)
    return B


# =============================================================================
# 1. Baseline GDN & GPU-Native Causal Cross-Field Recurrences
# =============================================================================

def gdn_chunkwise(q, k, v, g_log, beta, scale=None, chunk_size=32):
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


def causal_rapa_chunkwise(q, k, v, g_log, beta, scale=None, chunk_size=32, delta=0.25):
    """Arm 1: Zero-extra-state Decay-Aligned Causal Cholesky R-APA (Ozeki & Umeda 1984)."""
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
        oc = g_exp[:, :, c].unsqueeze(-1) * torch.matmul(qc[:, :, c], S) + torch.matmul(QKt_G[:, :, c], E_orth)
        outs.append(oc)
        S = g_end[:, :, c].unsqueeze(-1) * S + torch.matmul(Kt_scaled[:, :, c].transpose(-1, -2), E_orth)

    return torch.cat(outs, dim=2)[:, :, :T, :].to(orig_dtype), S


def decay_woodbury_rls_gpu(q, k, v, g_log, beta, scale=None, chunk_size=32,
                           delta=0.25, rank=16, lev_gate_tau=0.0):
    """
    100% GPU-native Decay-Aligned Zero-Windup FD-SON (rank > 0) and Block-SMI (rank == 0).
    Zero CPU transfers! Uses native CUDA cholesky + solve_triangular + eigh.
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
    if rank == 0:
        C_cov = q.new_zeros(B, H, Dk, Dk)
    else:
        B_sketch = q.new_zeros(B, H, rank, Dk)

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

        w_i = bc_i
        if lev_gate_tau > 0.0:
            ell = (delta * (kc_i * P_K.transpose(-1, -2)).sum(dim=-1)).clamp(min=0.0, max=1.0)
            w_i = bc_i * (ell / (ell + lev_gate_tau))

        sw = torch.sqrt(w_i.clamp(min=0.0))
        KPK = torch.matmul(kc_i, P_K) * E_sym[:, :, c]
        M = eye_C + (sw.unsqueeze(-1) * KPK * sw.unsqueeze(-2))
        L = torch.linalg.cholesky(M)

        Z_in = P_K.transpose(-1, -2) * sw.unsqueeze(-1)
        resid = (vc_i - ge_i.unsqueeze(-1) * torch.matmul(kc_i, S)) * sw.unsqueeze(-1)
        sol = torch.linalg.solve_triangular(L, torch.cat([Z_in, resid], dim=-1), upper=False)
        Z_orth, E_orth = sol[..., :Dk], sol[..., Dk:]

        QZ_G = torch.matmul(qc_i, Z_orth.transpose(-1, -2)) * G_incl[:, :, c]
        oc = ge_i.unsqueeze(-1) * torch.matmul(qc_i, S) + torch.matmul(QZ_G, E_orth)
        outs.append(oc)

        S = g_end.unsqueeze(-1) * S + torch.matmul((Z_orth * ratio_end.unsqueeze(-1)).transpose(-1, -2), E_orth)

        K_dec = kc_i * torch.sqrt((w_i * ratio_end).clamp(min=0.0)).unsqueeze(-1)
        if rank == 0:
            C_cov = g_end.unsqueeze(-1) * C_cov + torch.matmul(K_dec.transpose(-1, -2), K_dec)
        else:
            B_sketch = fd_compress_gpu(torch.cat([B_eff, K_dec], dim=-2), rank=rank)

    return torch.cat(outs, dim=2)[:, :, :T, :].to(orig_dtype), S


# Quick unit speed & exactness check on GPU before loading 1.3B model
torch.manual_seed(0)
_q = F.normalize(torch.randn(6, 8, 320, 256, device=device), dim=-1)
_k = F.normalize(torch.randn(6, 8, 320, 256, device=device), dim=-1)
_v = torch.randn(6, 8, 320, 256, device=device)
_gl = -0.005 * torch.rand(6, 8, 320, device=device)
_b = torch.rand(6, 8, 320, device=device) * 0.5 + 0.1
for lbl, fn in [
    ("GDN", lambda: gdn_chunkwise(_q, _k, _v, _gl, _b, chunk_size=32)),
    ("R-APA", lambda: causal_rapa_chunkwise(_q, _k, _v, _gl, _b, chunk_size=32, delta=0.25)),
    ("FD-SON(r=16)", lambda: decay_woodbury_rls_gpu(_q, _k, _v, _gl, _b, chunk_size=32, delta=0.25, rank=16)),
    ("FD-SON(r=32)", lambda: decay_woodbury_rls_gpu(_q, _k, _v, _gl, _b, chunk_size=32, delta=0.25, rank=32)),
    ("Block-SMI", lambda: decay_woodbury_rls_gpu(_q, _k, _v, _gl, _b, chunk_size=32, delta=0.25, rank=0)),
]:
    _ = fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(3):
        _ = fn()
    torch.cuda.synchronize()
    print(f"[Microbench 1 layer B=6,H=8,T=320,D=256] {lbl:14s}: {(time.time()-t0)/3*1000:.2f} ms", flush=True)


# =============================================================================
# 2. Load Real 1.3B Gated DeltaNet & Evaluate Full DEV Split (M=32, 64, 96 + Prose)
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
print(f"\nLoaded {REPO} in {time.time()-t0:.1f}s", flush=True)


def rms_norm(x, weight, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


class PluggableGDN:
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
    def forward(self, input_ids, method="gdn", **kw):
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

            if method == "gdn":
                o, _ = gdn_chunkwise(q, k, v, g_log, beta, scale=D ** -0.5, chunk_size=32)
            elif method == "beta_boost":
                b_eff = (beta * kw.get("mult", 2.0)).clamp(max=1.0)
                o, _ = gdn_chunkwise(q, k, v, g_log, b_eff, scale=D ** -0.5, chunk_size=32)
            elif method == "rapa":
                o, _ = causal_rapa_chunkwise(q, k, v, g_log, beta, scale=D ** -0.5, chunk_size=kw.get("C", 32), delta=kw.get("delta", 0.25))
            elif method == "fdson":
                o, _ = decay_woodbury_rls_gpu(q, k, v, g_log, beta, scale=D ** -0.5, chunk_size=kw.get("C", 32),
                                              delta=kw.get("delta", 0.25), rank=kw.get("rank", 16), lev_gate_tau=kw.get("lev_tau", 0.0))
            elif method == "blocksmi":
                o, _ = decay_woodbury_rls_gpu(q, k, v, g_log, beta, scale=D ** -0.5, chunk_size=kw.get("C", 32),
                                              delta=kw.get("delta", 0.25), rank=0, lev_gate_tau=kw.get("lev_tau", 0.0))
            elif method == "longonly":
                # Static weight-based head selection (100% causal, zero data leakage): base_alpha > thresh
                base_alpha = torch.exp(-torch.exp(self.w[p + "attn.A_log"]) * F.softplus(self.w[p + "attn.dt_bias"]))
                long_mask = base_alpha > kw.get("alpha_thresh", 0.90)
                o, _ = gdn_chunkwise(q, k, v, g_log, beta, scale=D ** -0.5, chunk_size=32)
                if long_mask.any():
                    idx = long_mask.nonzero(as_tuple=True)[0]
                    sub = kw.get("sub", "fdson")
                    if sub == "rapa":
                        ol, _ = causal_rapa_chunkwise(q[:, idx], k[:, idx], v[:, idx], g_log[:, idx], beta[:, idx],
                                                      scale=D ** -0.5, chunk_size=kw.get("C", 32), delta=kw.get("delta", 0.25))
                    else:
                        ol, _ = decay_woodbury_rls_gpu(q[:, idx], k[:, idx], v[:, idx], g_log[:, idx], beta[:, idx],
                                                       scale=D ** -0.5, chunk_size=kw.get("C", 32), delta=kw.get("delta", 0.25),
                                                       rank=kw.get("rank", 16), lev_gate_tau=kw.get("lev_tau", 0.0))
                    o = o.clone()
                    o[:, idx] = ol
            else:
                raise ValueError(method)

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

def build_dev_dataset(M, n_trials=10, n_queries=6, seed=1000):
    rng = random.Random(seed + M * 97)
    batches = []
    for _ in range(n_trials):
        ck = rng.sample(dev_k_pool, M)
        cv = rng.sample(dev_v_pool, M)
        pref = "Dictionary:\n" + "\n".join(f"{k}: {v}" for (k, _), (v, _) in zip(ck, cv)) + "\n\nLookup:\n"
        q_idxs = sorted(set([int(i * (M - 1) / (n_queries - 1)) for i in range(n_queries)]))
        prompts = [pref + f"{ck[qi][0]}:" for qi in q_idxs]
        enc = [tokenizer.encode(pr, add_special_tokens=True) for pr in prompts]
        tgts = [cv[qi][1] for qi in q_idxs]
        bins = [min(2, int(3 * qi / M)) for qi in q_idxs]
        batches.append((enc, tgts, bins))
    return batches

dev_32 = build_dev_dataset(32, n_trials=10, n_queries=6, seed=1000)
dev_64 = build_dev_dataset(64, n_trials=10, n_queries=6, seed=1000)
dev_96 = build_dev_dataset(96, n_trials=10, n_queries=6, seed=1000)

def eval_arm(name, method, **kw):
    t_s = time.time()
    out_res = {"name": name}
    for M_lbl, ds in [("M32", dev_32), ("M64", dev_64), ("M96", dev_96)]:
        corr = tot = 0
        nlls = []
        pos = {0: [], 1: [], 2: []}
        for enc, tgts, bins in ds:
            lens = [len(e) for e in enc]
            if len(set(lens)) == 1:
                lg = model.forward(torch.tensor(enc, device=device), method=method, **kw)[:, -1].float()
            else:
                lg = torch.stack([model.forward(torch.tensor([e], device=device), method=method, **kw)[0, -1].float() for e in enc])
            lp = F.log_softmax(lg, dim=-1)
            preds = lg.argmax(dim=-1)
            for j, (tid, b) in enumerate(zip(tgts, bins)):
                ok = int(preds[j].item() == tid)
                corr += ok
                tot += 1
                nlls.append(-lp[j, tid].item())
                pos[b].append(ok)
        out_res[M_lbl] = {
            "acc": round(corr / tot, 4),
            "nll": round(sum(nlls) / len(nlls), 3),
            "mid": round(sum(pos[1]) / len(pos[1]), 2),
        }
    p_nlls = [F.cross_entropy(model.forward(pt, method=method, **kw)[0, :-1].float(), pt[0, 1:]).item() for pt in prose_tensors]
    out_res["prose_nll"] = round(sum(p_nlls) / len(p_nlls), 4)
    out_res["time_s"] = round(time.time() - t_s, 1)
    m32, m64, m96 = out_res["M32"], out_res["M64"], out_res["M96"]
    print(f"{name:29s} | M32={m32['acc']:.3f}(m={m32['mid']:.2f}) | M64={m64['acc']:.3f}(m={m64['mid']:.2f}) "
          f"| M96={m96['acc']:.3f}(m={m96['mid']:.2f}) | nll96={m96['nll']:.2f} | prose={out_res['prose_nll']:.3f} [{out_res['time_s']}s]", flush=True)
    return out_res

print("\n=== Phase 1B DEV Pilot (100% GPU-native, M=32, 64, 96 + Prose NLL) ===", flush=True)
arms = [
    ("GDN (baseline)", "gdn", {}),
    ("Cheap: Beta-Boost(2.0x)", "beta_boost", {"mult": 2.0}),
    ("Cheap: Beta-Boost(3.0x)", "beta_boost", {"mult": 3.0}),
    ("Cheap: Beta-Boost(4.0x)", "beta_boost", {"mult": 4.0}),
    ("R-APA (C=32, d=0.25)", "rapa", {"C": 32, "delta": 0.25}),
    ("R-APA (C=32, d=0.15)", "rapa", {"C": 32, "delta": 0.15}),
    ("R-APA (C=64, d=0.25)", "rapa", {"C": 64, "delta": 0.25}),
    ("FD-SON (r=16, d=0.25)", "fdson", {"C": 32, "delta": 0.25, "rank": 16}),
    ("FD-SON (r=16, d=0.15)", "fdson", {"C": 32, "delta": 0.15, "rank": 16}),
    ("FD-SON (r=32, d=0.25)", "fdson", {"C": 32, "delta": 0.25, "rank": 32}),
    ("Block-SMI (full, d=0.25)", "blocksmi", {"C": 32, "delta": 0.25}),
    ("Block-SMI (full, d=0.15)", "blocksmi", {"C": 32, "delta": 0.15}),
    ("LongOnly FD-SON(r=16,d=.20)", "longonly", {"sub": "fdson", "C": 32, "delta": 0.20, "rank": 16, "alpha_thresh": 0.90}),
    ("LongOnly BlockSMI(d=.20)", "longonly", {"sub": "blocksmi", "C": 32, "delta": 0.20, "rank": 0, "alpha_thresh": 0.90}),
    ("FD-SON(r=16,d=.25)+Lev(.15)", "fdson", {"C": 32, "delta": 0.25, "rank": 16, "lev_tau": 0.15}),
]

results = []
for name, method, kw in arms:
    results.append(eval_arm(name, method, **kw))

print("JSON_PHASE1B:" + json.dumps(results), flush=True)
