"""
Experiment 1: Reproduce Muon/Polar-Express bf16 small-block blow-up on L4 GPU,
stress-test simple fixes (safety=1.02/1.05, fp16, fp32), and benchmark
cross-field candidates (Vertex-SoS, FP32-Gram/Ozaki, RWHT, DWH, DT-CBF, Eigh)
on accuracy, failure rate, and real CUDA wall-clock latency.
"""
import math
import time
import json
import numpy as np
from numpy.polynomial import Polynomial
import torch
import triton
import triton.language as tl

print("Device:", torch.cuda.get_device_name(0), "PyTorch:", torch.__version__, "Triton:", triton.__version__)
device = torch.device("cuda")


# ============================================================================
# 1. Exact Polar Express Coefficients (NoahAmsel/PolarExpress, arXiv:2612.08388)
# ============================================================================
def optimal_quintic(l, u):
    if 1 - 5e-6 <= l / u:
        return (15 / 8) / u, (-10 / 8) / (u ** 3), (3 / 8) / (u ** 5)
    q = (3 * l + u) / 4
    r = (l + 3 * u) / 4
    E, old_E = float("inf"), None
    while old_E is None or abs(old_E - E) > 1e-15:
        old_E = E
        LHS = np.array([
            [l, l**3, l**5, 1.0],
            [q, q**3, q**5, -1.0],
            [r, r**3, r**5, 1.0],
            [u, u**3, u**5, -1.0],
        ])
        a, b, c, E = np.linalg.solve(LHS, np.ones(4))
        q, r = np.sqrt((-3 * b + np.array([-1.0, 1.0]) * math.sqrt(9 * b**2 - 20 * a * c)) / (10 * c))
    return float(a), float(b), float(c)


def get_pe_coeffs(l=1e-3, num_iters=10, safety_factor_eps=1e-2, cushion=0.02):
    u = 1.0
    safety_factor = 1.0 + safety_factor_eps
    coeffs = []
    u_edges = []
    for it in range(num_iters):
        u_edges.append(u)
        opt = optimal_quintic(max(l, cushion * u), u)
        p = Polynomial.identity() * Polynomial(opt)(Polynomial.identity() ** 2)
        if cushion * u > l:
            p *= 2.0 / (p(l) + p(u))
        if it < num_iters - 1:
            p = p(Polynomial.identity() / safety_factor)
        coeffs.append(tuple(float(x) for x in p.coef[1::2]))
        l = float(p(l))
        u = 2.0 - l
    return coeffs, u_edges


PE_S1, U_S1 = get_pe_coeffs(safety_factor_eps=0.01)
PE_S2, U_S2 = get_pe_coeffs(safety_factor_eps=0.02)
PE_S5, U_S5 = get_pe_coeffs(safety_factor_eps=0.05)


# ============================================================================
# 2. Triton BF16xBF16 -> FP32 Batched Gram Kernel: G[b] = X[b] @ X[b].T
#    Uses native Tensor Core FP32 accumulator without rounding G to BF16!
# ============================================================================
@triton.jit
def _batched_gram_bf16_to_fp32_kernel(
    X_ptr, G_ptr,
    M, N,
    stride_xb, stride_xm, stride_xn,
    stride_gb, stride_gm1, stride_gm2,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    # Exploit symmetry? Compute full or upper; for small M=64/128, full is tiny & avoids atomic/branch
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    x_base = X_ptr + pid_b * stride_xb
    for k0 in range(0, N, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a_ptrs = x_base + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xn
        b_ptrs = x_base + offs_n[None, :] * stride_xm + offs_k[:, None] * stride_xn
        mask_a = (offs_m[:, None] < M) & (offs_k[None, :] < N)
        mask_b = (offs_n[None, :] < M) & (offs_k[:, None] < N)
        a = tl.load(a_ptrs, mask=mask_a, other=0.0)
        b = tl.load(b_ptrs, mask=mask_b, other=0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)

    g_ptrs = G_ptr + pid_b * stride_gb + offs_m[:, None] * stride_gm1 + offs_n[None, :] * stride_gm2
    mask_g = (offs_m[:, None] < M) & (offs_n[None, :] < M)
    tl.store(g_ptrs, acc, mask=mask_g)


def batched_gram_bf16_to_fp32(X: torch.Tensor) -> torch.Tensor:
    # X: (B, M, N) bf16, contiguous
    B, M, N = X.shape
    G = torch.empty((B, M, M), device=X.device, dtype=torch.float32)
    BM = 32 if M <= 64 else 64
    BN = 32 if M <= 64 else 64
    BK = 64
    grid = (B, triton.cdiv(M, BM), triton.cdiv(M, BN))
    _batched_gram_bf16_to_fp32_kernel[grid](
        X, G, M, N,
        X.stride(0), X.stride(1), X.stride(2),
        G.stride(0), G.stride(1), G.stride(2),
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        num_warps=4, num_stages=2,
    )
    return G


# ============================================================================
# 3. Hadamard Matrices (bit-exact in bf16 for m=64, scaled fp32 for m=128)
# ============================================================================
_HADAMARD_CACHE = {}

def get_hadamard(m, device, dtype=torch.bfloat16):
    key = (m, device, dtype)
    if key not in _HADAMARD_CACHE:
        H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while H.shape[0] < m:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        H = H / math.sqrt(m)
        _HADAMARD_CACHE[key] = H.to(dtype).contiguous()
    return _HADAMARD_CACHE[key]


# ============================================================================
# 4. All Methods (inputs: batched (B, M, N) in fp32, M <= N)
# ============================================================================
def _norm_init(G, safety=1.01, dtype=torch.bfloat16, norm_in_fp32=True):
    if norm_in_fp32:
        X = G.float()
        nrm = X.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
        X = (X / (nrm * safety)).to(dtype)
    else:
        X = G.to(dtype)
        X = X / (X.norm(dim=(-2, -1), keepdim=True) * safety + 1e-7)
    return X


def pe_bf16(G, coeffs=PE_S1, steps=8, safety=1.01):
    # Reference Polar Express implementation (exact match to polar_express.py & arXiv:2612.08388)
    X = G.to(torch.bfloat16)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * safety + 1e-7)
    for a, b, c in coeffs[:steps]:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


def pe_fp16_naive(G, coeffs=PE_S1, steps=8, safety=1.01):
    # Naive cast-then-norm in fp16 (exposes underflow/overflow on tiny/huge norms!)
    X = G.to(torch.float16)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * safety + 1e-7)
    for a, b, c in coeffs[:steps]:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


def pe_fp16_safe_norm(G, coeffs=PE_S1, steps=8, safety=1.01):
    # Norm in fp32 first, then fp16 iteration
    X = _norm_init(G, safety=safety, dtype=torch.float16, norm_in_fp32=True)
    for a, b, c in coeffs[:steps]:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


def pe_fp32_exact(G, coeffs=PE_S1, steps=8, safety=1.01):
    # Full FP32 (TF32 disabled locally)
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        X = _norm_init(G, safety=safety, dtype=torch.float32, norm_in_fp32=True)
        for a, b, c in coeffs[:steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        return X
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def ns5_bf16(G, steps=5):
    X = _norm_init(G, safety=1.0, dtype=torch.bfloat16, norm_in_fp32=True)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


# --- Cross-Field 1A: Pure BF16 Vertex-Shifted Sum-of-Squares ---
def vertex_bf16(G, coeffs=PE_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.bfloat16, norm_in_fp32=True)
    M = X.shape[-2]
    eye = torch.eye(M, device=X.device, dtype=torch.bfloat16).unsqueeze(0)
    for a, b, c in coeffs[:steps]:
        t0 = -b / (2.0 * c)
        qmin = a - (b * b) / (4.0 * c)
        A = X @ X.mT
        D = A - t0 * eye
        P = qmin * eye + c * (D @ D)
        X = P @ X
    return X


# --- Cross-Field 1B: FP32-Gram Accumulator + Vertex-SoS (all m x n GEMMs in BF16!) ---
def vertex_fp32gram(G, coeffs=PE_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.bfloat16, norm_in_fp32=True)
    M = X.shape[-2]
    eye = torch.eye(M, device=X.device, dtype=torch.float32).unsqueeze(0)
    for a, b, c in coeffs[:steps]:
        t0 = -b / (2.0 * c)
        qmin = a - (b * b) / (4.0 * c)
        A = batched_gram_bf16_to_fp32(X)  # BF16 inputs -> FP32 Tensor Core accumulator!
        D = A - t0 * eye
        P = (qmin * eye + c * (D @ D)).to(torch.bfloat16)  # tiny m x m in FP32
        X = P @ X  # BF16 GEMM
    return X


# --- Ablation 1C: FP32-Gram Accumulator + Monomial (isolates FP32-Gram vs Vertex-SoS) ---
def mono_fp32gram(G, coeffs=PE_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.bfloat16, norm_in_fp32=True)
    M = X.shape[-2]
    eye = torch.eye(M, device=X.device, dtype=torch.float32).unsqueeze(0)
    for a, b, c in coeffs[:steps]:
        A = batched_gram_bf16_to_fp32(X)
        P = (a * eye + b * A + c * (A @ A)).to(torch.bfloat16)
        X = P @ X
    return X


# --- Cross-Field 1D: Vertex-SoS + 2-Slice Ozaki BF16 Gram Squaring (ZERO FP32 GEMMs!) ---
def vertex_ozaki2(G, coeffs=PE_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.bfloat16, norm_in_fp32=True)
    M = X.shape[-2]
    eye = torch.eye(M, device=X.device, dtype=torch.float32).unsqueeze(0)
    for a, b, c in coeffs[:steps]:
        t0 = -b / (2.0 * c)
        qmin = a - (b * b) / (4.0 * c)
        A = batched_gram_bf16_to_fp32(X)
        D = A - t0 * eye
        D0 = D.to(torch.bfloat16)
        D1 = (D - D0.float()).to(torch.bfloat16)
        P0 = batched_gram_bf16_to_fp32(D0)  # D0 @ D0^T = D0 @ D0 (symmetric!)
        # For D0 @ D1, use bf16 matmul (accum in fp32, small error on D1 slice)
        P1 = (D0 @ D1).float()
        D2 = P0 + P1 + P1.mT
        P = (qmin * eye + c * D2).to(torch.bfloat16)
        X = P @ X
    return X


# --- Cross-Field 2: Left-Only Randomized Hadamard Transform (RWHT) + PE BF16 ---
def rwht_pe_bf16(G, coeffs=PE_S1, steps=8, safety=1.01, double=False):
    B, M, N = G.shape
    X = _norm_init(G, safety=safety, dtype=torch.float32, norm_in_fp32=True)
    H = get_hadamard(M, G.device, dtype=torch.float32)  # exact fp32 orthogonal H
    s1 = (torch.randint(0, 2, (B, M, 1), device=G.device, dtype=torch.float32) * 2.0 - 1.0)
    Y = torch.matmul(H, X * s1)
    if double:
        s2 = (torch.randint(0, 2, (B, M, 1), device=G.device, dtype=torch.float32) * 2.0 - 1.0)
        Y = torch.matmul(H, Y * s2)
    Y = Y.to(torch.bfloat16)
    for a, b, c in coeffs[:steps]:
        A = Y @ Y.mT
        B_m = b * A + c * (A @ A)
        Y = a * Y + B_m @ Y
    # Invert in bf16 (or fp32)
    H_bf = get_hadamard(M, G.device, dtype=torch.bfloat16)
    if double:
        Y = torch.matmul(H_bf, Y) * s2.to(torch.bfloat16)
    Y = torch.matmul(H_bf, Y) * s1.to(torch.bfloat16)
    return Y


# --- Cross-Field 3: Gram-Space Dynamically Weighted Halley (DWH, 5 steps, BF16 m x n GEMMs + FP32 tiny Cholesky) ---
def _dwh_schedule(l0=1e-3, steps=5):
    sched = []
    l = l0
    for _ in range(steps):
        d = (4.0 * (1.0 - l * l) / (l ** 4)) ** (1.0 / 3.0)
        s1 = math.sqrt(1.0 + d)
        a = s1 + 0.5 * math.sqrt(8.0 - 4.0 * d + 8.0 * (2.0 - l * l) / (l * l * s1))
        b = ((a - 1.0) ** 2) / 4.0
        c = a + b - 1.0
        sched.append((a, b, c))
        l = l * (a + b * l * l) / (1.0 + c * l * l)
    return sched

DWH_SCHED_5 = _dwh_schedule(l0=1e-3, steps=5)
DWH_SCHED_4 = _dwh_schedule(l0=1e-3, steps=4)


def dwh_bf16(G, steps=5):
    # Initialize X in bf16 with Frobenius norm <= 1 (NO safety factor needed — DWH contracts ALL sigma > 1!)
    X = _norm_init(G, safety=1.0, dtype=torch.bfloat16, norm_in_fp32=True)
    M = X.shape[-2]
    eye = torch.eye(M, device=X.device, dtype=torch.float32).unsqueeze(0)
    sched = DWH_SCHED_5 if steps == 5 else DWH_SCHED_4
    for a, b, c in sched:
        Gram = batched_gram_bf16_to_fp32(X)  # guaranteed mathematically PSD!
        S = eye + c * Gram
        # Tiny M x M Cholesky inverse in FP32
        L = torch.linalg.cholesky(S)
        S_inv = torch.cholesky_inverse(L)
        # M_mat = (b/c)*I + (a - b/c)*S_inv — BOTH COEFFICIENTS STRICTLY POSITIVE (kappa = 1.00)!
        P = ((b / c) * eye + (a - b / c) * S_inv).to(torch.bfloat16)
        X = P @ X  # BF16 Tensor Core GEMM
    return X


# --- Cross-Field 3B: Control-Filtered (DT-CBF) Pure BF16 Polar Express ---
def dtcbf_pe_bf16(G, coeffs=PE_S1, u_edges=U_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.bfloat16, norm_in_fp32=True)
    B, M, _ = X.shape
    # Warm-started 2-vector block power iteration on A = X @ X.T (no host sync!)
    v = torch.randn((B, M, 2), device=X.device, dtype=torch.float32)
    v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
    for k, (a, b, c) in enumerate(coeffs[:steps]):
        A = X @ X.mT
        Af = A.float()
        # 3 steps of block power iteration on tiny M x M Af
        for _ in range(3):
            v = torch.bmm(Af, v)
            v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
        Av = torch.bmm(Af, v)
        lam_max = (v * Av).sum(dim=1).max(dim=1).values.clamp_min(1e-12)  # (B,)
        sig_hat = torch.sqrt(lam_max)
        u_safe = 0.995 * u_edges[k]  # keep strictly inside design interval
        gamma = torch.clamp(u_safe / sig_hat, max=1.0).view(B, 1, 1)
        g_bf = gamma.to(torch.bfloat16)
        g2 = (gamma * gamma).to(torch.bfloat16)
        g3 = (gamma ** 3).to(torch.bfloat16)
        g5 = (gamma ** 5).to(torch.bfloat16)
        B_m = (b * g3) * A + (c * g5) * (A @ A)
        X = (a * g_bf) * X + B_m @ X
    return X


# --- Cross-Field 4: Direct Tiny-Gram Eigh (Scout 4 Trap A/B test!) ---
def direct_gram_eigh(G, eps=1e-6):
    X = _norm_init(G, safety=1.0, dtype=torch.float32, norm_in_fp32=True)
    Gram = X @ X.mT  # (B, M, M) FP32
    evals, U = torch.linalg.eigh(Gram)
    inv_sqrt = torch.where(evals > eps * evals.max(dim=-1, keepdim=True).values,
                           evals.clamp_min(1e-30).rsqrt(), torch.zeros_like(evals))
    W = (U * inv_sqrt.unsqueeze(-2)) @ U.mT
    return (W @ X).to(torch.bfloat16)


# ============================================================================
# 5. Stress Test Suite (7 Regimes)
# ============================================================================
def make_block_batch(B, M, N, regime, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    if regime == "isotropic":
        # Random orthogonal U, V, log-spaced spectrum cond=10^2.5
        A = torch.randn((B, M, M), generator=g, device=device)
        U, _ = torch.linalg.qr(A)
        V_raw = torch.randn((B, N, M), generator=g, device=device)
        V, _ = torch.linalg.qr(V_raw)
        s = torch.logspace(0, -2.5, M, device=device).unsqueeze(0).expand(B, M)
        return (U * s.unsqueeze(1)) @ V.mT

    elif regime == "coherent_kda":
        # Matches arXiv:2612.08388 KDA query/key head blocks:
        # cond 10^2.4..10^2.8, top left singular vector localized on 1..3 coords (coherence 60..120),
        # top singular value carries 65%-98% of Fro norm (so sigma_1(X_0) lands near edge!)
        mats = []
        for i in range(B):
            # Random orthogonal V
            V_raw = torch.randn((N, M), generator=g, device=device)
            V, _ = torch.linalg.qr(V_raw)
            # Construct U with high coherence on top 1-2 left singular vectors
            U = torch.eye(M, device=device)
            # Small perturbation on top rows so coherence is in [60, M] (i.e. max u_1i^2 in [0.5, 0.999])
            eps_rot = float(10 ** (-1.0 - 2.0 * torch.rand(1, generator=g, device=device).item()))
            noise = torch.randn((M, M), generator=g, device=device) * eps_rot
            # Keep first few rows nearly axis-aligned, rotate the rest freely
            rest_q, _ = torch.linalg.qr(torch.randn((M - 2, M - 2), generator=g, device=device))
            U[2:, 2:] = rest_q
            U, _ = torch.linalg.qr(U + noise)
            # Ensure top singular vector is aligned with coordinate 0
            # Spectrum: steep top singular value + cond 10^2.4..10^2.8
            cond = 10 ** (2.4 + 0.4 * torch.rand(1, generator=g, device=device).item())
            # Mix of sharp top-1 dominance (sigma_1 / ||s||_2 in [0.7, 0.999])
            alpha = 0.02 + 0.5 * torch.rand(1, generator=g, device=device).item()
            s_rest = torch.logspace(math.log10(alpha), -math.log10(cond), M - 1, device=device)
            s = torch.cat([torch.ones(1, device=device), s_rest])
            mats.append((U * s.unsqueeze(0)) @ V.T)
        return torch.stack(mats, dim=0)

    elif regime == "adversarial_edge":
        # Worst-case axis-aligned rank-1-dominant blocks targeting Polar Express edge!
        mats = []
        for i in range(B):
            V_raw = torch.randn((N, M), generator=g, device=device)
            V, _ = torch.linalg.qr(V_raw)
            # Exact axis-aligned or nearly axis-aligned U
            U = torch.eye(M, device=device)
            if i % 2 == 1:
                # Slight perturbation + permute
                perm = torch.randperm(M, generator=g, device=device)
                U = U[perm]
                U, _ = torch.linalg.qr(U + 1e-2 * torch.randn((M, M), generator=g, device=device))
            # Sweep sigma_1 / ||s||_2 across [0.85, 0.9999] to hit the exact bf16 rounding sweet spots!
            ratio = 0.85 + 0.1499 * (i / max(1, B - 1))
            rest_norm = math.sqrt(max(1e-8, 1.0 - ratio * ratio))
            s_rest = torch.logspace(0, -2.5, M - 1, device=device)
            s_rest = s_rest / s_rest.norm() * rest_norm
            s = torch.cat([torch.tensor([ratio], device=device), s_rest])
            # Also apply a power-of-2-adversarial scale factor
            scale = 1.0 + 0.003 * (i % 17)
            mats.append(scale * (U * s.unsqueeze(0)) @ V.T)
        return torch.stack(mats, dim=0)

    elif regime == "ill_cond_1e5":
        # Condition number 10^5, coherent left vectors
        mats = []
        for i in range(B):
            V_raw = torch.randn((N, M), generator=g, device=device)
            V, _ = torch.linalg.qr(V_raw)
            U = torch.eye(M, device=device)
            U, _ = torch.linalg.qr(U + 0.05 * torch.randn((M, M), generator=g, device=device))
            s = torch.logspace(0, -5.0, M, device=device)
            mats.append((U * s.unsqueeze(0)) @ V.T)
        return torch.stack(mats, dim=0)

    elif regime == "tiny_norm":
        # Tiny norm 1e-8..1e-5 (rarely routed MoE experts — exposes fp16 underflow!)
        base = make_block_batch(B, M, N, "coherent_kda", seed=seed + 100)
        scales = (10.0 ** (-5.0 - 4.0 * torch.rand((B, 1, 1), generator=g, device=device)))
        return base * scales

    elif regime == "walsh_aligned":
        # Adversarially aligned to Walsh-Hadamard basis (tests fixed vs random Hadamard!)
        H = get_hadamard(M, device, dtype=torch.float32)
        mats = []
        for i in range(B):
            V_raw = torch.randn((N, M), generator=g, device=device)
            V, _ = torch.linalg.qr(V_raw)
            ratio = 0.90 + 0.099 * (i / max(1, B - 1))
            rest_norm = math.sqrt(max(1e-8, 1.0 - ratio * ratio))
            s_rest = torch.logspace(0, -2.5, M - 1, device=device)
            s_rest = s_rest / s_rest.norm() * rest_norm
            s = torch.cat([torch.tensor([ratio], device=device), s_rest])
            mats.append((H * s.unsqueeze(0)) @ V.T)
        return torch.stack(mats, dim=0)


def eval_method(fn, G_batch, polar_ref):
    O = fn(G_batch).float()
    nonfinite = (~torch.isfinite(O)).any(dim=(-2, -1))
    max_entry = torch.where(torch.isfinite(O), O.abs(), torch.full_like(O, float("inf"))).amax(dim=(-2, -1))
    flagged = nonfinite | (max_entry > 1.5)

    # For finite blocks, compute singular value error and polar factor error
    # Replace non-finite with zeros just to call svdvals safely
    O_safe = torch.where(nonfinite.view(-1, 1, 1), torch.zeros_like(O), O)
    sv = torch.linalg.svdvals(O_safe)  # (B, M)
    max_sv_err = (sv - 1.0).abs().amax(dim=-1)
    # Relative polar Frobenius error ||O - UV^T||_F / sqrt(M)
    M = G_batch.shape[-2]
    frob_err = (O_safe - polar_ref).norm(dim=(-2, -1)) / math.sqrt(M)

    valid = ~flagged
    return {
        "flagged": int(flagged.sum().item()),
        "total": int(G_batch.shape[0]),
        "nonfinite": int(nonfinite.sum().item()),
        "max_entry_all": float(max_entry.max().item()) if not nonfinite.all() else float("inf"),
        "med_sv_err": float(max_sv_err[valid].median().item()) if valid.any() else float("nan"),
        "p95_sv_err": float(max_sv_err[valid].quantile(0.95).item()) if valid.any() else float("nan"),
        "med_frob_err": float(frob_err[valid].median().item()) if valid.any() else float("nan"),
    }


METHODS = {
    "pe_bf16_s1": lambda G: pe_bf16(G, PE_S1, 8, 1.01),
    "pe_bf16_s2": lambda G: pe_bf16(G, PE_S2, 8, 1.02),
    "pe_bf16_s5": lambda G: pe_bf16(G, PE_S5, 8, 1.05),
    "pe_fp16_naive": lambda G: pe_fp16_naive(G, PE_S1, 8, 1.01),
    "pe_fp16_safe": lambda G: pe_fp16_safe_norm(G, PE_S1, 8, 1.01),
    "pe_fp32_exact": lambda G: pe_fp32_exact(G, PE_S1, 8, 1.01),
    "ns5_bf16": lambda G: ns5_bf16(G, 5),
    "vertex_bf16": lambda G: vertex_bf16(G, PE_S1, 8, 1.01),
    "mono_fp32gram": lambda G: mono_fp32gram(G, PE_S1, 8, 1.01),
    "vertex_fp32gram": lambda G: vertex_fp32gram(G, PE_S1, 8, 1.01),
    "vertex_ozaki2": lambda G: vertex_ozaki2(G, PE_S1, 8, 1.01),
    "rwht_pe_bf16": lambda G: rwht_pe_bf16(G, PE_S1, 8, 1.01, double=False),
    "rwht2_pe_bf16": lambda G: rwht_pe_bf16(G, PE_S1, 8, 1.01, double=True),
    "dwh5_bf16": lambda G: dwh_bf16(G, steps=5),
    "dwh4_bf16": lambda G: dwh_bf16(G, steps=4),
    "dtcbf_pe_bf16": lambda G: dtcbf_pe_bf16(G, PE_S1, U_S1, 8, 1.01),
    "direct_eigh": lambda G: direct_gram_eigh(G),
}

print("\n================ STRESS TEST RESULTS ================")
regimes = [
    ("coherent_kda_128x768", 128, 128, 768, "coherent_kda"),
    ("coherent_moe_64x384", 128, 64, 384, "coherent_kda"),
    ("adv_edge_64x384", 128, 64, 384, "adversarial_edge"),
    ("adv_edge_128x768", 128, 128, 768, "adversarial_edge"),
    ("ill_cond_1e5_64x384", 64, 64, 384, "ill_cond_1e5"),
    ("tiny_norm_64x384", 64, 64, 384, "tiny_norm"),
    ("walsh_aligned_64x384", 64, 64, 384, "walsh_aligned"),
    ("isotropic_64x384", 64, 64, 384, "isotropic"),
]

all_results = {}
for label, B, M, N, reg in regimes:
    G_batch = make_block_batch(B, M, N, reg, seed=42)
    U, S, Vh = torch.linalg.svd(G_batch.double(), full_matrices=False)
    polar_ref = (U @ Vh).float()
    print(f"\n--- Regime: {label} (B={B}, {M}x{N}) ---")
    print(f"{'method':<18} {'flag/tot':>9} {'nan/inf':>7} {'max_ent':>10} {'med|s-1|':>9} {'p95|s-1|':>9} {'frob_err':>9}")
    all_results[label] = {}
    for name, fn in METHODS.items():
        res = eval_method(fn, G_batch, polar_ref)
        all_results[label][name] = res
        print(f"{name:<18} {res['flagged']:>4}/{res['total']:<4} {res['nonfinite']:>7} {res['max_entry_all']:>10.3g} "
              f"{res['med_sv_err']:>9.4f} {res['p95_sv_err']:>9.4f} {res['med_frob_err']:>9.4f}")

# ============================================================================
# 6. Wall-Clock Latency Benchmark on L4 GPU
# ============================================================================
print("\n================ WALL-CLOCK LATENCY (ms) ON L4 ================")
shapes = [
    ("KDA_6x128x768", (6, 128, 768)),
    ("KDA_8x128x1024", (8, 128, 1024)),
    ("MoE_64x64x384", (64, 64, 384)),
    ("MoE_128x64x384", (128, 64, 384)),
]

bench_results = {}
for slabel, (B, M, N) in shapes:
    G_bench = torch.randn((B, M, N), device=device, dtype=torch.float32)
    print(f"\n--- Shape: {slabel} ({B} x {M} x {N}) ---")
    bench_results[slabel] = {}
    base_ms = None
    for name, fn in METHODS.items():
        # Warmup
        for _ in range(15):
            _ = fn(G_bench)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        iters = 50
        start.record()
        for _ in range(iters):
            _ = fn(G_bench)
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / iters
        if name == "pe_bf16_s1":
            base_ms = ms
        ratio = ms / base_ms if base_ms else 1.0
        bench_results[slabel][name] = ms
        print(f"  {name:<18}: {ms:7.3f} ms  ({ratio:5.2f}x vs pe_bf16_s1)")
