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

# Check which small-matrix linalg ops work natively on T4 CUDA
def safe_cholesky(A):
    """Compute lower-triangular Cholesky of SPD matrix A (..., C, C). Uses CUDA if supported on T4, else CPU."""
    try:
        return torch.linalg.cholesky(A)
    except RuntimeError:
        return torch.linalg.cholesky(A.cpu()).to(A.device)

def safe_svd_thin(A):
    """Thin SVD of (..., M, D) matrix on CPU (fast for small M=48..64, avoids T4 cuSOLVER error)."""
    U, S, Vh = torch.linalg.svd(A.cpu(), full_matrices=False)
    return U.to(A.device), S.to(A.device), Vh.to(A.device)

def safe_solve(A, B):
    try:
        return torch.linalg.solve(A, B)
    except RuntimeError:
        return torch.linalg.solve(A.cpu(), B.cpu()).to(A.device)

# Quick T4 CUDA linalg probe
_t = torch.eye(32, device=device) + 0.01 * torch.randn(2, 4, 32, 32, device=device)
_t = _t @ _t.transpose(-1, -2) + 0.1 * torch.eye(32, device=device)
USE_CUDA_CHOL = True
try:
    _ = torch.linalg.cholesky(_t)
    print("[T4 Check] torch.linalg.cholesky works natively on CUDA!", flush=True)
except RuntimeError as e:
    USE_CUDA_CHOL = False
    print(f"[T4 Check] torch.linalg.cholesky fell back to CPU ({str(e)[:60]})", flush=True)


# =============================================================================
# 1. Baseline GDN & Cross-Field Causal Chunked Recurrences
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
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g_log = F.pad(g_log, (0, pad), value=0.0)
        beta = F.pad(beta, (0, pad), value=0.0)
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


def causal_rapa_chunkwise(q, k, v, g_log, beta, scale=None, chunk_size=32, delta=0.1, match_beta_diag=False):
    """
    Arm 1: Decay-Aligned Causal Cholesky Regularized Affine Projection (Ozeki & Umeda 1984; Needell & Tropp 2014).
    ZERO extra persistent state beyond S (d x d).
    Replaces GDN's sequential lower-triangular WY-NLMS inside each chunk with symmetric Cholesky Gram projection:
      E_{a,b} = exp(-|cum_g_a - cum_g_b|) (strictly PSD AR(1) kernel)
      If match_beta_diag=False:
        G = I_C + (1/delta) * sqrt(b_a b_b) * E_{a,b} * (k_a^T k_b) = L L^T
      If match_beta_diag=True (exact GDN identity on orthogonal keys as delta->0):
        G = diag(1/beta - 1 + delta) + E * (K K^T) = L L^T
    Strictly per-token causal via lower-triangular Cholesky factor L!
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
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g_log = F.pad(g_log, (0, pad), value=0.0)
        beta = F.pad(beta, (0, pad), value=0.0)
    N, C = q.shape[2] // chunk_size, chunk_size

    qc, kc, vc = q.view(B, H, N, C, Dk), k.view(B, H, N, C, Dk), v.view(B, H, N, C, Dv)
    glc, bc = g_log.view(B, H, N, C), beta.view(B, H, N, C)

    cum_g = torch.cumsum(glc, dim=-1)
    g_exp = torch.exp(cum_g)
    tril_incl = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)
    diff_g = cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)
    G_incl = torch.exp(diff_g.masked_fill(~tril_incl, -1e9)) * tril_incl
    E_sym = torch.exp(-diff_g.abs())  # Strictly PSD Markov kernel in (0, 1]

    KK = torch.matmul(kc, kc.transpose(-1, -2)) * E_sym
    eye_C = torch.eye(C, device=q.device)

    if match_beta_diag:
        # G = diag((1 - beta)/beta + delta) + KK -> scale by beta^{1/2} on both sides so beta=0 is safe!
        # Let D_b = diag(1 - beta + delta * beta), M = D_b + B^{1/2} KK B^{1/2} = L L^T
        # Check orthogonal K (KK=I): M = diag(1 + delta*beta), update = B^{1/2} M^{-1} B^{1/2} = diag(beta/(1+delta*beta)) -> exact GDN as delta->0!
        sb = torch.sqrt(bc.clamp(min=0.0))
        diag_term = (1.0 - bc + delta * bc).clamp(min=1e-6)
        M = torch.diag_embed(diag_term) + (sb.unsqueeze(-1) * KK * sb.unsqueeze(-2))
        K_w = kc * sb.unsqueeze(-1)
        V_w = vc * sb.unsqueeze(-1)
        K_g = kc * (sb * g_exp).unsqueeze(-1)
    else:
        # Ridge R-APA: M = I_C + (1/delta) * B^{1/2} KK B^{1/2} = L L^T
        sb = torch.sqrt((bc / delta).clamp(min=0.0))
        M = eye_C + (sb.unsqueeze(-1) * KK * sb.unsqueeze(-2))
        K_w = kc * sb.unsqueeze(-1)
        V_w = vc * sb.unsqueeze(-1)
        K_g = kc * (sb * g_exp).unsqueeze(-1)

    L = safe_cholesky(M)  # (B, H, N, C, C) lower triangular
    # Z_tilde^T = L^{-1} K_w  -> shape (B, H, N, C, Dk)
    # Also pre-solve L^{-1} V_w and L^{-1} K_g in one triangular solve!
    packed = torch.cat([K_w, V_w, K_g], dim=-1)  # (B, H, N, C, 2*Dk + Dv)
    sol = torch.linalg.solve_triangular(L, packed, upper=False)
    Kt_orth = sol[..., :Dk]                 # (B, H, N, C, Dk) = L^{-1} K_w
    Vt_orth = sol[..., Dk:Dk + Dv]          # (B, H, N, C, Dv) = L^{-1} V_w
    Kg_orth = sol[..., Dk + Dv:]            # (B, H, N, C, Dk) = L^{-1} K_g

    # Q @ Kt_orth^T masked causally with G_incl
    QKt_G = torch.matmul(qc, Kt_orth.transpose(-1, -2)) * G_incl
    g_end = g_exp[..., -1:]
    ratio_end = torch.exp(cum_g[..., -1:] - cum_g)
    Kt_scaled = Kt_orth * ratio_end.unsqueeze(-1)

    S = q.new_zeros(B, H, Dk, Dv)
    outs = []
    for c in range(N):
        E_orth = Vt_orth[:, :, c] - torch.matmul(Kg_orth[:, :, c], S)
        oc = g_exp[:, :, c].unsqueeze(-1) * torch.matmul(qc[:, :, c], S) + torch.matmul(QKt_G[:, :, c], E_orth)
        outs.append(oc)
        S = g_end[:, :, c].unsqueeze(-1) * S + torch.matmul(Kt_scaled[:, :, c].transpose(-1, -2), E_orth)

    return torch.cat(outs, dim=2)[:, :, :T, :].to(orig_dtype), S


def decay_woodbury_rls_chunkwise(q, k, v, g_log, beta, scale=None, chunk_size=32,
                                 delta=0.1, rank=0, lev_gate_tau=0.0):
    """
    Unified Decay-Aligned Zero-Windup Sketched / Exact Woodbury RLS!
      - rank == 0: Exact Full-Rank Block-SMI (Reed-Mallett-Brennan 1974; Carlson 1988), R_c = delta I + C_c (2*d^2 state)
      - rank > 0:  FD-SON Low-Rank-Plus-Diagonal (Ghashami-Liberty 2016; Luo et al. 2016; Wang-Poor 1998),
                   R_c = delta I + B_c^T B_c, B_c in R^{r x d} (+r/d extra state, e.g. +6.25% for r=16, d=256!)
      - lev_gate_tau > 0: Online lambda-ridge leverage score gating (Cohen, Musco & Pachocki 2016):
                   w_t = beta_t * (ell_t / (ell_t + lev_gate_tau)) where ell_t = k_t^T P_{prev} k_t
                   (suppresses routine writes inside the already-saturated low-rank cone!)

    ZERO COVARIANCE WINDUP: Between chunks, C_c = alpha_chk * C_{c-1} + K_dec^T K_dec, so R_c = delta I + C_c >= delta I ALWAYS!
    STRICTLY CAUSAL: Cholesky prefix property guarantees token j depends ONLY on tokens 1..j!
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
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g_log = F.pad(g_log, (0, pad), value=0.0)
        beta = F.pad(beta, (0, pad), value=0.0)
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

    S = q.new_zeros(B, H, Dk, Dv)
    if rank == 0:
        # Full covariance C_cov = sum alpha_decay * w * k k^T (zero-windup: R = delta I + C_cov)
        C_cov = q.new_zeros(B, H, Dk, Dk)
    else:
        # FD orthogonal sketch: stored as (U_r: B,H,Dk,r, s2_r: B,H,r) so B^T B = U_r diag(s2_r) U_r^T
        B_sketch = q.new_zeros(B, H, rank, Dk)

    outs = []
    for c in range(N):
        qc_i = qc[:, :, c]      # (B, H, C, Dk)
        kc_i = kc[:, :, c]      # (B, H, C, Dk)
        vc_i = vc[:, :, c]      # (B, H, C, Dv)
        bc_i = bc[:, :, c]      # (B, H, C)
        ge_i = g_exp[:, :, c]   # (B, H, C)
        cg_i = cum_g[:, :, c]   # (B, H, C)
        g_end = ge_i[..., -1:]  # (B, H, 1)
        ratio_end = torch.exp(cg_i[..., -1:] - cg_i)  # (B, H, C) in (0, 1]

        # Apply incoming decayed precision P_prev = (delta I + g_end * C_prev)^{-1} to kc_i^T!
        # Wait: using g_end (or sqrt(g_end)) ensures fast-decay heads reset P_prev -> (1/delta) I cleanly!
        # Note: for long-range heads g_end ~ 0.99, so g_end * C_prev == C_prev!
        if rank == 0:
            R_prev = delta * eye_D + g_end.unsqueeze(-1) * C_cov  # (B, H, Dk, Dk)
            # Solve R_prev @ P_K = kc_i^T  -> P_K: (B, H, Dk, C)
            P_K = safe_solve(R_prev, kc_i.transpose(-1, -2))      # (B, H, Dk, C)
        else:
            # B_eff = sqrt(g_end) * B_sketch  (B, H, r, Dk)
            # Woodbury: (delta I + B_eff^T B_eff)^{-1} X = (1/delta) [X - B_eff^T (delta I_r + B_eff B_eff^T)^{-1} (B_eff X)]
            B_eff = torch.sqrt(g_end.clamp(min=0.0)).unsqueeze(-1) * B_sketch  # (B, H, r, Dk)
            X = kc_i.transpose(-1, -2)                                         # (B, H, Dk, C)
            BX = torch.matmul(B_eff, X)                                        # (B, H, r, C)
            BBt = torch.matmul(B_eff, B_eff.transpose(-1, -2))                 # (B, H, r, r)
            eye_r = torch.eye(rank, device=q.device)
            sol_r = safe_solve(delta * eye_r + BBt, BX)                        # (B, H, r, C)
            P_K = (X - torch.matmul(B_eff.transpose(-1, -2), sol_r)) / delta   # (B, H, Dk, C)

        # Optional Online Ridge Leverage Gating (Cohen, Musco & Pachocki 2016)
        w_i = bc_i
        if lev_gate_tau > 0.0:
            # ell_t = delta * k_t^T P_prev k_t in (0, 1] (1 = completely novel direction, ~0 = saturated cone!)
            ell = (delta * (kc_i * P_K.transpose(-1, -2)).sum(dim=-1)).clamp(min=0.0, max=1.0)
            w_i = bc_i * (ell / (ell + lev_gate_tau))

        sw = torch.sqrt(w_i.clamp(min=0.0))  # (B, H, C)
        # Preconditioned Gram: M = I_C + sw * (K P_prev K^T * E_sym) * sw = L L^T
        KPK = torch.matmul(kc_i, P_K) * E_sym[:, :, c]  # (B, H, C, C)
        M = eye_C + (sw.unsqueeze(-1) * KPK * sw.unsqueeze(-2))
        L = safe_cholesky(M)  # (B, H, C, C)

        # Z_orth^T = L^{-1} (sw * P_K^T)  -> (B, H, C, Dk)
        Z_in = P_K.transpose(-1, -2) * sw.unsqueeze(-1)  # (B, H, C, Dk)
        resid = (vc_i - ge_i.unsqueeze(-1) * torch.matmul(kc_i, S)) * sw.unsqueeze(-1)  # (B, H, C, Dv)
        packed = torch.cat([Z_in, resid], dim=-1)
        sol = torch.linalg.solve_triangular(L, packed, upper=False)
        Z_orth = sol[..., :Dk]   # (B, H, C, Dk)
        E_orth = sol[..., Dk:]   # (B, H, C, Dv)

        # Exact causal intra-chunk readout
        QZ_G = torch.matmul(qc_i, Z_orth.transpose(-1, -2)) * G_incl[:, :, c]
        oc = ge_i.unsqueeze(-1) * torch.matmul(qc_i, S) + torch.matmul(QZ_G, E_orth)
        outs.append(oc)

        # Chunk-end state update
        Z_scaled = Z_orth * ratio_end.unsqueeze(-1)
        S = g_end.unsqueeze(-1) * S + torch.matmul(Z_scaled.transpose(-1, -2), E_orth)

        # Chunk-end zero-windup covariance / Frequent Directions sketch update
        K_dec = kc_i * torch.sqrt((w_i * ratio_end).clamp(min=0.0)).unsqueeze(-1)  # (B, H, C, Dk)
        if rank == 0:
            C_cov = g_end.unsqueeze(-1) * C_cov + torch.matmul(K_dec.transpose(-1, -2), K_dec)
        else:
            # Frequent Directions compression of stacked [sqrt(g_end)*B_sketch; K_dec] in R^{(r+C) x Dk}
            stacked = torch.cat([B_eff, K_dec], dim=-2)  # (B, H, r+C, Dk)
            _, sv, Vh = safe_svd_thin(stacked)           # sv: (B, H, min(r+C, Dk)), Vh: (B, H, min, Dk)
            # FD shrinkage: subtract sigma_{r}^2 (0-indexed: index rank)
            if sv.shape[-1] > rank:
                tau_fd = (sv[..., rank:rank + 1] ** 2)
                s2_new = (sv[..., :rank] ** 2 - tau_fd).clamp(min=0.0)
            else:
                s2_new = sv[..., :rank] ** 2
            B_sketch = torch.sqrt(s2_new).unsqueeze(-1) * Vh[..., :rank, :]

    return torch.cat(outs, dim=2)[:, :, :T, :].to(orig_dtype), S


# =============================================================================
# 2. Strict Mathematical Unit Sanity Checks (Causality, Identity, Exactness, Windup)
# =============================================================================

def run_unit_checks():
    print("\n=== Running 4 Strict Unit Sanity Checks ===", flush=True)
    torch.manual_seed(0)
    B, H, T, D = 1, 2, 70, 64

    # Check 1: Strict Causality (mutating token 35 must NOT alter outputs 0..34)
    q = F.normalize(torch.randn(B, H, T, D, device=device), dim=-1)
    k = F.normalize(torch.randn(B, H, T, D, device=device), dim=-1)
    v = torch.randn(B, H, T, D, device=device)
    g_log = -0.02 * torch.rand(B, H, T, device=device)
    beta = torch.rand(B, H, T, device=device) * 0.8 + 0.1

    k2, v2 = k.clone(), v.clone()
    k2[:, :, 35] = F.normalize(torch.randn(B, H, D, device=device), dim=-1)
    v2[:, :, 35] = torch.randn(B, H, D, device=device) * 5.0

    for name, fn in [
        ("R-APA", lambda _k, _v: causal_rapa_chunkwise(q, _k, _v, g_log, beta, scale=1.0, chunk_size=32, delta=0.1)),
        ("R-APA-bmatch", lambda _k, _v: causal_rapa_chunkwise(q, _k, _v, g_log, beta, scale=1.0, chunk_size=32, delta=0.05, match_beta_diag=True)),
        ("FD-SON(r=16)", lambda _k, _v: decay_woodbury_rls_chunkwise(q, _k, _v, g_log, beta, scale=1.0, chunk_size=32, delta=0.1, rank=16)),
        ("Block-SMI", lambda _k, _v: decay_woodbury_rls_chunkwise(q, _k, _v, g_log, beta, scale=1.0, chunk_size=32, delta=0.1, rank=0)),
        ("FD-SON+Lev", lambda _k, _v: decay_woodbury_rls_chunkwise(q, _k, _v, g_log, beta, scale=1.0, chunk_size=32, delta=0.1, rank=16, lev_gate_tau=0.2)),
    ]:
        o1, _ = fn(k, v)
        o2, _ = fn(k2, v2)
        causal_err = (o1[:, :, :35] - o2[:, :, :35]).abs().max().item()
        future_diff = (o1[:, :, 35:] - o2[:, :, 35:]).abs().max().item()
        print(f"  [Causality] {name:14s}: prefix_diff={causal_err:.2e} (must be 0), future_diff={future_diff:.3e}", flush=True)
        assert causal_err < 1e-6, f"Causality violated in {name}!"

    # Check 2: Orthogonal keys exactness & R-APA-bmatch == GDN identity
    Q_orth, _ = torch.linalg.qr(torch.randn(D, D))
    K_o = Q_orth[:48].unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, 48, 64) orthogonal
    V_o = torch.randn(1, 1, 48, D, device=device)
    gl_0 = torch.zeros(1, 1, 48, device=device)
    b_rand = torch.rand(1, 1, 48, device=device) * 0.6 + 0.2
    o_gdn, S_gdn = gdn_chunkwise(K_o, K_o, V_o, gl_0, b_rand, scale=1.0, chunk_size=32)
    o_rb, S_rb = causal_rapa_chunkwise(K_o, K_o, V_o, gl_0, b_rand, scale=1.0, chunk_size=32, delta=1e-6, match_beta_diag=True)
    print(f"  [Orth Identity] max |GDN - R-APA-bmatch(delta=1e-6)| = {(o_gdn - o_rb).abs().max().item():.2e}", flush=True)
    assert (o_gdn - o_rb).abs().max().item() < 1e-4

    # Check 3: Correlated cone keys (coh ~ 0.80, rank ~ 5/64) — Block-SMI matches offline ridge LS to <1e-4!
    base = torch.randn(1, 1, 4, D, device=device)
    coeff = torch.randn(1, 1, 96, 4, device=device)
    K_corr = F.normalize(torch.matmul(coeff, base) + 0.25 * torch.randn(1, 1, 96, D, device=device), dim=-1)
    V_corr = torch.randn(1, 1, 96, D, device=device)
    gl_0c = torch.zeros(1, 1, 96, device=device)
    b_1c = torch.ones(1, 1, 96, device=device) * 0.5
    delta_t = 0.05
    _, S_gdn_c = gdn_chunkwise(K_corr, K_corr, V_corr, gl_0c, b_1c, scale=1.0, chunk_size=32)
    _, S_rapa_c = causal_rapa_chunkwise(K_corr, K_corr, V_corr, gl_0c, b_1c, scale=1.0, chunk_size=32, delta=delta_t)
    _, S_fd_c = decay_woodbury_rls_chunkwise(K_corr, K_corr, V_corr, gl_0c, b_1c, scale=1.0, chunk_size=32, delta=delta_t, rank=16)
    _, S_smi_c = decay_woodbury_rls_chunkwise(K_corr, K_corr, V_corr, gl_0c, b_1c, scale=1.0, chunk_size=32, delta=delta_t, rank=0)
    # Exact offline ridge LS: (delta I + K^T B K)^{-1} K^T B V
    Kc = K_corr[0, 0].cpu()
    Vc = V_corr[0, 0].cpu()
    S_off = torch.linalg.solve(delta_t * torch.eye(D) + 0.5 * Kc.T @ Kc, 0.5 * Kc.T @ Vc).to(device)
    smi_err = (S_smi_c[0, 0] - S_off).abs().max().item()
    for lbl, Sm in [("GDN", S_gdn_c), ("R-APA", S_rapa_c), ("FD-SON(16)", S_fd_c), ("Block-SMI", S_smi_c), ("Offline-LS", S_off[None, None])]:
        c_val = F.cosine_similarity(torch.matmul(K_corr, Sm), V_corr, dim=-1).mean().item()
        print(f"  [Cone Exactness] {lbl:12s}: cos={c_val:.5f}", flush=True)
    print(f"  [Cone Exactness] max |Block-SMI - Offline-LS| = {smi_err:.2e}", flush=True)
    assert smi_err < 1e-4, "Block-SMI does not match offline ridge LS!"

    # Check 4: Zero-windup stability under severe fast decay (alpha = 0.15 for T=256)
    q_w = F.normalize(torch.randn(1, 2, 256, D, device=device), dim=-1)
    k_w = F.normalize(torch.randn(1, 2, 256, D, device=device), dim=-1)
    v_w = torch.randn(1, 2, 256, D, device=device)
    gl_fast = torch.full((1, 2, 256), math.log(0.15), device=device)
    b_w = torch.full((1, 2, 256), 0.5, device=device)
    for name, fn in [
        ("R-APA", lambda: causal_rapa_chunkwise(q_w, k_w, v_w, gl_fast, b_w, chunk_size=32, delta=0.1)),
        ("FD-SON(16)", lambda: decay_woodbury_rls_chunkwise(q_w, k_w, v_w, gl_fast, b_w, chunk_size=32, delta=0.1, rank=16)),
        ("Block-SMI", lambda: decay_woodbury_rls_chunkwise(q_w, k_w, v_w, gl_fast, b_w, chunk_size=32, delta=0.1, rank=0)),
    ]:
        ow, Sw = fn()
        assert torch.isfinite(ow).all() and torch.isfinite(Sw).all(), f"NaN/Inf in {name}!"
        print(f"  [Zero-Windup a=0.15] {name:12s}: max|o|={ow.abs().max().item():.3f} (finite OK)", flush=True)


run_unit_checks()

# =============================================================================
# 3. Load Real 1.3B Gated DeltaNet & Build Strictly Disjoint DEV Split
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

            # Optional cheap-fix interventions or head-selective application
            if method == "gdn":
                o, _ = gdn_chunkwise(q, k, v, g_log, beta, scale=D ** -0.5, chunk_size=32)
            elif method == "alpha_boost":
                # Cheap fix 1: slow down decay by factor gamma (e.g., 0.5)
                o, _ = gdn_chunkwise(q, k, v, g_log * kw.get("gamma", 0.5), beta, scale=D ** -0.5, chunk_size=32)
            elif method == "beta_boost":
                # Cheap fix 2: amplify write gate beta
                b_eff = (beta * kw.get("mult", 2.0)).clamp(max=1.0)
                o, _ = gdn_chunkwise(q, k, v, g_log, b_eff, scale=D ** -0.5, chunk_size=32)
            elif method == "rapa":
                o, _ = causal_rapa_chunkwise(q, k, v, g_log, beta, scale=D ** -0.5, chunk_size=kw.get("C", 32),
                                             delta=kw.get("delta", 0.1), match_beta_diag=kw.get("bmatch", False))
            elif method == "fdson":
                o, _ = decay_woodbury_rls_chunkwise(q, k, v, g_log, beta, scale=D ** -0.5, chunk_size=kw.get("C", 32),
                                                    delta=kw.get("delta", 0.1), rank=kw.get("rank", 16),
                                                    lev_gate_tau=kw.get("lev_tau", 0.0))
            elif method == "blocksmi":
                o, _ = decay_woodbury_rls_chunkwise(q, k, v, g_log, beta, scale=D ** -0.5, chunk_size=kw.get("C", 32),
                                                    delta=kw.get("delta", 0.1), rank=0,
                                                    lev_gate_tau=kw.get("lev_tau", 0.0))
            elif method == "fdson_longonly":
                # Only apply FD-SON to heads whose median alpha > alpha_thresh (strictly causal: use A_log / dt_bias prior!)
                # Wait: A_log & dt_bias are static model weights -> base_alpha = exp(-exp(A_log)*softplus(dt_bias)) is 100% causal!
                base_alpha = torch.exp(-torch.exp(self.w[p + "attn.A_log"]) * F.softplus(self.w[p + "attn.dt_bias"]))
                long_mask = base_alpha > kw.get("alpha_thresh", 0.90)
                o, _ = gdn_chunkwise(q, k, v, g_log, beta, scale=D ** -0.5, chunk_size=32)
                if long_mask.any():
                    idx = long_mask.nonzero(as_tuple=True)[0]
                    o_long, _ = decay_woodbury_rls_chunkwise(
                        q[:, idx], k[:, idx], v[:, idx], g_log[:, idx], beta[:, idx],
                        scale=D ** -0.5, chunk_size=kw.get("C", 32), delta=kw.get("delta", 0.1),
                        rank=kw.get("rank", 16), lev_gate_tau=kw.get("lev_tau", 0.0)
                    )
                    o = o.clone()
                    o[:, idx] = o_long
            elif method == "blocksmi_longonly":
                base_alpha = torch.exp(-torch.exp(self.w[p + "attn.A_log"]) * F.softplus(self.w[p + "attn.dt_bias"]))
                long_mask = base_alpha > kw.get("alpha_thresh", 0.90)
                o, _ = gdn_chunkwise(q, k, v, g_log, beta, scale=D ** -0.5, chunk_size=32)
                if long_mask.any():
                    idx = long_mask.nonzero(as_tuple=True)[0]
                    o_long, _ = decay_woodbury_rls_chunkwise(
                        q[:, idx], k[:, idx], v[:, idx], g_log[:, idx], beta[:, idx],
                        scale=D ** -0.5, chunk_size=kw.get("C", 32), delta=kw.get("delta", 0.1),
                        rank=0, lev_gate_tau=kw.get("lev_tau", 0.0)
                    )
                    o = o.clone()
                    o[:, idx] = o_long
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

# Build strictly disjoint DEV (first 300 words) vs HELD-OUT TEST (words 300..600) pools!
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

# Natural English prose paragraphs for LM perplexity sanity check (DEV)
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


def eval_arm(name, method, **kw):
    t_s = time.time()
    out_res = {"name": name}
    for M_lbl, ds in [("M32", dev_32), ("M64", dev_64)]:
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
            "e": round(sum(pos[0]) / len(pos[0]), 2),
            "m": round(sum(pos[1]) / len(pos[1]), 2),
            "l": round(sum(pos[2]) / len(pos[2]), 2),
        }
    # Prose LM NLL sanity check
    p_nlls = []
    for pt in prose_tensors:
        lg = model.forward(pt, method=method, **kw)[0, :-1].float()
        loss = F.cross_entropy(lg, pt[0, 1:]).item()
        p_nlls.append(loss)
    out_res["prose_nll"] = round(sum(p_nlls) / len(p_nlls), 4)
    out_res["time_s"] = round(time.time() - t_s, 1)
    m32, m64 = out_res["M32"], out_res["M64"]
    print(f"{name:28s} | M32: acc={m32['acc']:.3f} ({m32['e']:.2f}/{m32['m']:.2f}/{m32['l']:.2f}) nll={m32['nll']:.2f} "
          f"| M64: acc={m64['acc']:.3f} ({m64['e']:.2f}/{m64['m']:.2f}/{m64['l']:.2f}) nll={m64['nll']:.2f} "
          f"| prose_nll={out_res['prose_nll']:.3f} [{out_res['time_s']}s]", flush=True)
    return out_res


print("\n=== Phase 1 DEV Pilot on Real 1.3B Gated DeltaNet ===", flush=True)
arms = [
    ("GDN (baseline)", "gdn", {}),
    ("Cheap: Alpha-Boost(0.5)", "alpha_boost", {"gamma": 0.5}),
    ("Cheap: Beta-Boost(2x)", "beta_boost", {"mult": 2.0}),
    ("R-APA (bmatch, d=0.05)", "rapa", {"C": 32, "delta": 0.05, "bmatch": True}),
    ("R-APA (ridge, d=0.25)", "rapa", {"C": 32, "delta": 0.25, "bmatch": False}),
    ("R-APA (ridge, d=1.0)", "rapa", {"C": 32, "delta": 1.0, "bmatch": False}),
    ("FD-SON (r=16, d=0.5)", "fdson", {"C": 32, "delta": 0.5, "rank": 16}),
    ("FD-SON (r=16, d=1.0)", "fdson", {"C": 32, "delta": 1.0, "rank": 16}),
    ("FD-SON (r=32, d=0.5)", "fdson", {"C": 32, "delta": 0.5, "rank": 32}),
    ("Block-SMI (full, d=0.5)", "blocksmi", {"C": 32, "delta": 0.5}),
    ("Block-SMI (full, d=1.0)", "blocksmi", {"C": 32, "delta": 1.0}),
    ("FD-SON-long(a>.9,r=16,d=.2)", "fdson_longonly", {"C": 32, "delta": 0.2, "rank": 16, "alpha_thresh": 0.90}),
    ("BlockSMI-long(a>.9,d=.2)", "blocksmi_longonly", {"C": 32, "delta": 0.2, "alpha_thresh": 0.90}),
    ("FD-SON-long+Lev(tau=0.2)", "fdson_longonly", {"C": 32, "delta": 0.2, "rank": 16, "alpha_thresh": 0.90, "lev_tau": 0.2}),
]

results = []
for name, method, kw in arms:
    results.append(eval_arm(name, method, **kw))

print("JSON_PHASE1:" + json.dumps(results), flush=True)
