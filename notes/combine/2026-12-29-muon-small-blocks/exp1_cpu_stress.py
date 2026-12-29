"""
Experiment 1 (Numerical Stress Test - Device Agnostic):
Reproduce Muon/Polar-Express bf16 small-block blow-up, test simple fixes
(safety=1.02/1.05, fp16, fp32), and evaluate all cross-field candidates
(Vertex-SoS, FP32-Gram, 2-Slice Ozaki, RWHT, DWH, DT-CBF, Direct Eigh)
across 8 stress regimes.
"""
import math
import json
import numpy as np
from numpy.polynomial import Polynomial
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, "PyTorch:", torch.__version__)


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


def gram_bf16_to_fp32(X_bf16: torch.Tensor) -> torch.Tensor:
    # Exact semantics of Tensor Core bf16 x bf16 -> fp32 accumulator:
    # inputs are exact bf16 values, inner products accumulated in fp32 without rounding output to bf16.
    Xf = X_bf16.float()
    return Xf @ Xf.mT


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
    X = G.to(torch.bfloat16)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * safety + 1e-7)
    for a, b, c in coeffs[:steps]:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


def pe_fp16_naive(G, coeffs=PE_S1, steps=8, safety=1.01):
    X = G.to(torch.float16)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * safety + 1e-7)
    for a, b, c in coeffs[:steps]:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


def pe_fp16_safe_norm(G, coeffs=PE_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.float16, norm_in_fp32=True)
    for a, b, c in coeffs[:steps]:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


def pe_fp32_exact(G, coeffs=PE_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.float32, norm_in_fp32=True)
    for a, b, c in coeffs[:steps]:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


def ns5_bf16(G, steps=5):
    X = _norm_init(G, safety=1.0, dtype=torch.bfloat16, norm_in_fp32=True)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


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
        X = P @ X
    return X


def mono_fp32gram(G, coeffs=PE_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.bfloat16, norm_in_fp32=True)
    M = X.shape[-2]
    eye = torch.eye(M, device=X.device, dtype=torch.float32).unsqueeze(0)
    for a, b, c in coeffs[:steps]:
        A = gram_bf16_to_fp32(X)
        P = (a * eye + b * A + c * (A @ A)).to(torch.bfloat16)
        X = P @ X
    return X


def vertex_ozaki2(G, coeffs=PE_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.bfloat16, norm_in_fp32=True)
    M = X.shape[-2]
    eye = torch.eye(M, device=X.device, dtype=torch.float32).unsqueeze(0)
    for a, b, c in coeffs[:steps]:
        t0 = -b / (2.0 * c)
        qmin = a - (b * b) / (4.0 * c)
        A = gram_bf16_to_fp32(X)
        D = A - t0 * eye
        D0 = D.to(torch.bfloat16)
        D1 = (D - D0.float()).to(torch.bfloat16)
        P0 = gram_bf16_to_fp32(D0)
        P1 = (D0.float() @ D1.float())  # exact bf16 x bf16 -> fp32
        D2 = P0 + P1 + P1.mT
        P = (qmin * eye + c * D2).to(torch.bfloat16)
        X = P @ X
    return X


def rwht_pe_bf16(G, coeffs=PE_S1, steps=8, safety=1.01, double=False):
    B, M, N = G.shape
    X = _norm_init(G, safety=safety, dtype=torch.float32, norm_in_fp32=True)
    H = get_hadamard(M, G.device, dtype=torch.float32)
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
    H_bf = get_hadamard(M, G.device, dtype=torch.bfloat16)
    if double:
        Y = torch.matmul(H_bf, Y) * s2.to(torch.bfloat16)
    Y = torch.matmul(H_bf, Y) * s1.to(torch.bfloat16)
    return Y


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


def dwh_bf16(G, steps=5, gram_in_bf16=False):
    X = _norm_init(G, safety=1.0, dtype=torch.bfloat16, norm_in_fp32=True)
    M = X.shape[-2]
    eye = torch.eye(M, device=X.device, dtype=torch.float32).unsqueeze(0)
    sched = DWH_SCHED_5 if steps == 5 else DWH_SCHED_4
    for a, b, c in sched:
        if gram_in_bf16:
            Gram = (X @ X.mT).float()
            Gram = 0.5 * (Gram + Gram.mT)
        else:
            Gram = gram_bf16_to_fp32(X)
        S = eye + c * Gram
        L, info = torch.linalg.cholesky_ex(S)
        if (info > 0).any():
            # Fallback ridge if bf16 rounding gave a negative eigenvalue
            S = S + 1e-2 * eye
            L = torch.linalg.cholesky(S)
        S_inv = torch.cholesky_inverse(L)
        P = ((b / c) * eye + (a - b / c) * S_inv).to(torch.bfloat16)
        X = P @ X
    return X


def dtcbf_pe_bf16(G, coeffs=PE_S1, u_edges=U_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.bfloat16, norm_in_fp32=True)
    B, M, _ = X.shape
    v = torch.randn((B, M, 2), device=X.device, dtype=torch.float32)
    v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
    for k, (a, b, c) in enumerate(coeffs[:steps]):
        A = X @ X.mT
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
        B_m = (b * g3) * A + (c * g5) * (A @ A)
        X = (a * g_bf) * X + B_m @ X
    return X


def direct_gram_eigh(G, eps=1e-6):
    X = _norm_init(G, safety=1.0, dtype=torch.float32, norm_in_fp32=True)
    Gram = X @ X.mT
    evals, U = torch.linalg.eigh(Gram)
    inv_sqrt = torch.where(evals > eps * evals.max(dim=-1, keepdim=True).values,
                           evals.clamp_min(1e-30).rsqrt(), torch.zeros_like(evals))
    W = (U * inv_sqrt.unsqueeze(-2)) @ U.mT
    return (W @ X).to(torch.bfloat16)


def make_block_batch(B, M, N, regime, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    if regime == "isotropic":
        A = torch.randn((B, M, M), generator=g, device=device)
        U, _ = torch.linalg.qr(A)
        V_raw = torch.randn((B, N, M), generator=g, device=device)
        V, _ = torch.linalg.qr(V_raw)
        s = torch.logspace(0, -2.5, M, device=device).unsqueeze(0).expand(B, M)
        return (U * s.unsqueeze(1)) @ V.mT

    elif regime == "coherent_kda":
        mats = []
        for i in range(B):
            V_raw = torch.randn((N, M), generator=g, device=device)
            V, _ = torch.linalg.qr(V_raw)
            U = torch.eye(M, device=device)
            eps_rot = float(10 ** (-1.0 - 2.0 * torch.rand(1, generator=g, device=device).item()))
            noise = torch.randn((M, M), generator=g, device=device) * eps_rot
            rest_q, _ = torch.linalg.qr(torch.randn((M - 2, M - 2), generator=g, device=device))
            U[2:, 2:] = rest_q
            U, _ = torch.linalg.qr(U + noise)
            cond = 10 ** (2.4 + 0.4 * torch.rand(1, generator=g, device=device).item())
            alpha = 0.02 + 0.5 * torch.rand(1, generator=g, device=device).item()
            s_rest = torch.logspace(math.log10(alpha), -math.log10(cond), M - 1, device=device)
            s = torch.cat([torch.ones(1, device=device), s_rest])
            mats.append((U * s.unsqueeze(0)) @ V.T)
        return torch.stack(mats, dim=0)

    elif regime == "adversarial_edge":
        mats = []
        for i in range(B):
            V_raw = torch.randn((N, M), generator=g, device=device)
            V, _ = torch.linalg.qr(V_raw)
            U = torch.eye(M, device=device)
            if i % 2 == 1:
                perm = torch.randperm(M, generator=g, device=device)
                U = U[perm]
                U, _ = torch.linalg.qr(U + 1e-2 * torch.randn((M, M), generator=g, device=device))
            ratio = 0.85 + 0.1499 * (i / max(1, B - 1))
            rest_norm = math.sqrt(max(1e-8, 1.0 - ratio * ratio))
            s_rest = torch.logspace(0, -2.5, M - 1, device=device)
            s_rest = s_rest / s_rest.norm() * rest_norm
            s = torch.cat([torch.tensor([ratio], device=device), s_rest])
            scale = 1.0 + 0.003 * (i % 17)
            mats.append(scale * (U * s.unsqueeze(0)) @ V.T)
        return torch.stack(mats, dim=0)

    elif regime == "ill_cond_1e5":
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
        base = make_block_batch(B, M, N, "coherent_kda", seed=seed + 100)
        scales = (10.0 ** (-5.0 - 4.0 * torch.rand((B, 1, 1), generator=g, device=device)))
        return base * scales

    elif regime == "walsh_aligned":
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

    O_safe = torch.where(nonfinite.view(-1, 1, 1), torch.zeros_like(O), O)
    sv = torch.linalg.svdvals(O_safe)
    max_sv_err = (sv - 1.0).abs().amax(dim=-1)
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
    "dwh5_fp32gram": lambda G: dwh_bf16(G, steps=5, gram_in_bf16=False),
    "dwh5_bf16gram": lambda G: dwh_bf16(G, steps=5, gram_in_bf16=True),
    "dwh4_fp32gram": lambda G: dwh_bf16(G, steps=4, gram_in_bf16=False),
    "dtcbf_pe_bf16": lambda G: dtcbf_pe_bf16(G, PE_S1, U_S1, 8, 1.01),
    "direct_eigh": lambda G: direct_gram_eigh(G),
}

regimes = [
    ("coherent_kda_128x768", 64, 128, 768, "coherent_kda"),
    ("coherent_moe_64x384", 64, 64, 384, "coherent_kda"),
    ("adv_edge_64x384", 64, 64, 384, "adversarial_edge"),
    ("ill_cond_1e5_64x384", 32, 64, 384, "ill_cond_1e5"),
    ("tiny_norm_64x384", 32, 64, 384, "tiny_norm"),
    ("walsh_aligned_64x384", 32, 64, 384, "walsh_aligned"),
    ("isotropic_64x384", 32, 64, 384, "isotropic"),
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

with open("exp1_cpu_results.json", "w") as f:
    json.dump(all_results, f, indent=2)
print("\nSaved exp1_cpu_results.json")
