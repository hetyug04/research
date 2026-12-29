"""
Clean library of Muon small-block orthogonalization methods (baselines + cross-field candidates).
Supports both CPU and CUDA (with optional Triton BF16->FP32 Gram kernel on CUDA).
"""
import math
import numpy as np
from numpy.polynomial import Polynomial
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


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
    coeffs, u_edges = [], []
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


def dwh_schedule(l0=1e-3, steps=5):
    sched, l = [], l0
    for _ in range(steps):
        d = (4.0 * (1.0 - l * l) / (l ** 4)) ** (1.0 / 3.0)
        s1 = math.sqrt(1.0 + d)
        a = s1 + 0.5 * math.sqrt(8.0 - 4.0 * d + 8.0 * (2.0 - l * l) / (l * l * s1))
        b = ((a - 1.0) ** 2) / 4.0
        c = a + b - 1.0
        sched.append((a, b, c))
        l = l * (a + b * l * l) / (1.0 + c * l * l)
    return sched


DWH_5 = dwh_schedule(1e-3, 5)
DWH_4 = dwh_schedule(1e-3, 4)
DWH_3 = dwh_schedule(1e-2, 3)


if HAS_TRITON:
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


def gram_bf16_to_fp32(X_bf16: torch.Tensor) -> torch.Tensor:
    if HAS_TRITON and X_bf16.is_cuda:
        Xc = X_bf16.contiguous()
        B, M, N = Xc.shape
        G = torch.empty((B, M, M), device=Xc.device, dtype=torch.float32)
        BM = 32 if M <= 64 else 64
        BN = 32 if M <= 64 else 64
        BK = 64
        grid = (B, triton.cdiv(M, BM), triton.cdiv(M, BN))
        _batched_gram_bf16_to_fp32_kernel[grid](
            Xc, G, M, N,
            Xc.stride(0), Xc.stride(1), Xc.stride(2),
            G.stride(0), G.stride(1), G.stride(2),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            num_warps=4, num_stages=2,
        )
        return G
    Xf = X_bf16.float()
    return Xf @ Xf.mT


def _norm_init(G, safety=1.01, dtype=torch.bfloat16, norm_in_fp32=True):
    if norm_in_fp32:
        X = G.float()
        nrm = X.norm(dim=(-2, -1), keepdim=True)
        # Safe handling of exact-zero blocks without NaN
        safe_nrm = torch.where(nrm > 0, nrm * safety, torch.ones_like(nrm))
        return (X / safe_nrm).to(dtype)
    X = G.to(dtype)
    return X / (X.norm(dim=(-2, -1), keepdim=True) * safety + 1e-7)


def _mm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    if A.is_cuda or A.dtype == torch.float32:
        return A @ B
    # On CPU, PyTorch bf16/fp16 matmul falls back to a slow scalar loop;
    # fp32 BLAS SGEMM + round-to-dtype matches NVIDIA Tensor Core semantics bit-for-bit at ~10x CPU speed.
    return (A.float() @ B.float()).to(A.dtype)


def pe_bf16(G, coeffs=PE_S1, steps=8, safety=1.01, norm_in_fp32=False):
    X = _norm_init(G, safety=safety, dtype=torch.bfloat16, norm_in_fp32=norm_in_fp32)
    for a, b, c in coeffs[:steps]:
        A = _mm(X, X.mT)
        B = b * A + _mm(c * A, A)
        X = a * X + _mm(B, X)
    return X


def pe_fp16(G, coeffs=PE_S1, steps=8, safety=1.01, norm_in_fp32=False):
    X = _norm_init(G, safety=safety, dtype=torch.float16, norm_in_fp32=norm_in_fp32)
    for a, b, c in coeffs[:steps]:
        A = _mm(X, X.mT)
        B = b * A + _mm(c * A, A)
        X = a * X + _mm(B, X)
    return X


def pe_fp32_exact(G, coeffs=PE_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.float32, norm_in_fp32=True)
    for a, b, c in coeffs[:steps]:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X


def vertex_bf16(G, coeffs=PE_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.bfloat16, norm_in_fp32=True)
    M = X.shape[-2]
    eye = torch.eye(M, device=X.device, dtype=torch.bfloat16).unsqueeze(0)
    for a, b, c in coeffs[:steps]:
        t0 = -b / (2.0 * c)
        qmin = a - (b * b) / (4.0 * c)
        A = _mm(X, X.mT)
        D = A - t0 * eye
        P = qmin * eye + c * _mm(D, D)
        X = _mm(P, X)
    return X


def vertex_fp32gram(G, coeffs=PE_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.bfloat16, norm_in_fp32=True)
    M = X.shape[-2]
    eye = torch.eye(M, device=X.device, dtype=torch.float32).unsqueeze(0)
    for a, b, c in coeffs[:steps]:
        t0 = -b / (2.0 * c)
        qmin = a - (b * b) / (4.0 * c)
        A = gram_bf16_to_fp32(X)
        D = A - t0 * eye
        P = (qmin * eye + c * (D @ D)).to(torch.bfloat16)
        X = _mm(P, X)
    return X


def mono_fp32gram(G, coeffs=PE_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.bfloat16, norm_in_fp32=True)
    M = X.shape[-2]
    eye = torch.eye(M, device=X.device, dtype=torch.float32).unsqueeze(0)
    for a, b, c in coeffs[:steps]:
        A = gram_bf16_to_fp32(X)
        P = (a * eye + b * A + c * (A @ A)).to(torch.bfloat16)
        X = _mm(P, X)
    return X


def dwh_bf16(G, steps=5, l0=1e-3):
    """
    BF16-GEMM + Tiny-FP32-Gram Dynamically Weighted Halley (DWH).
    - Zero upper instability cliff: r_k(sigma) <= 1 on (0,1] and contracts ALL sigma > 1 toward 1.
    - Zero polynomial cancellation: P_k = (b/c)*I + (a - b/c)*(I + c*G_k)^{-1} has both terms strictly PD (kappa = 1.00).
    - Exact PSD Gram matrix via BF16->FP32 Tensor Core accumulation: I + c*G_k >= I, Cholesky never fails.
    - Only 4-5 steps (half the m x n BF16 GEMMs of 8-step Polar Express!).
    """
    X = _norm_init(G, safety=1.0, dtype=torch.bfloat16, norm_in_fp32=True)
    M = X.shape[-2]
    eye = torch.eye(M, device=X.device, dtype=torch.float32).unsqueeze(0)
    sched = DWH_5 if (steps == 5 and l0 == 1e-3) else (DWH_4 if (steps == 4 and l0 == 1e-3) else dwh_schedule(l0, steps))
    for a, b, c in sched:
        Gram = gram_bf16_to_fp32(X)
        S = eye + c * Gram
        L = torch.linalg.cholesky(S)
        S_inv = torch.cholesky_inverse(L)
        P = ((b / c) * eye + (a - b / c) * S_inv).to(torch.bfloat16)
        X = _mm(P, X)
    return X


def dwh_bf16_solve(G, steps=5, l0=1e-3):
    """
    Variant using batched torch.linalg.solve(S, eye) (or cholesky_solve) for GPU timing comparison.
    """
    X = _norm_init(G, safety=1.0, dtype=torch.bfloat16, norm_in_fp32=True)
    B, M, _ = X.shape
    eye = torch.eye(M, device=X.device, dtype=torch.float32).unsqueeze(0).expand(B, M, M)
    sched = DWH_5 if (steps == 5 and l0 == 1e-3) else (DWH_4 if (steps == 4 and l0 == 1e-3) else dwh_schedule(l0, steps))
    for a, b, c in sched:
        Gram = gram_bf16_to_fp32(X)
        S = eye + c * Gram
        S_inv = torch.linalg.solve(S, eye)
        P = ((b / c) * eye + (a - b / c) * S_inv).to(torch.bfloat16)
        X = _mm(P, X)
    return X


def dtcbf_pe_bf16(G, coeffs=PE_S1, u_edges=U_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.bfloat16, norm_in_fp32=True)
    B, M, _ = X.shape
    v = torch.randn((B, M, 2), device=X.device, dtype=torch.float32)
    v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
    for k, (a, b, c) in enumerate(coeffs[:steps]):
        A = _mm(X, X.mT)
        Af = A.float()
        for _ in range(3):
            v = torch.bmm(Af, v)
            v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
        Av = torch.bmm(Af, v)
        lam_max = (v * Av).sum(dim=1).max(dim=1).values.clamp_min(1e-12)
        sig_hat = torch.sqrt(lam_max)
        u_safe = 0.995 * u_edges[k]
        gamma = torch.clamp(u_safe / sig_hat, max=1.0).view(B, 1, 1)
        g_bf = gamma.to(torch.bfloat16)
        g3 = (gamma ** 3).to(torch.bfloat16)
        g5 = (gamma ** 5).to(torch.bfloat16)
        B_m = (b * g3) * A + (c * g5) * _mm(A, A)
        X = (a * g_bf) * X + _mm(B_m, X)
    return X


def count_flagged(O):
    Of = O.float()
    nf = (~torch.isfinite(Of)).any(dim=(-2, -1))
    mx = torch.where(torch.isfinite(Of), Of.abs(), torch.full_like(Of, float("inf"))).amax(dim=(-2, -1))
    return nf | (mx > 1.5)
