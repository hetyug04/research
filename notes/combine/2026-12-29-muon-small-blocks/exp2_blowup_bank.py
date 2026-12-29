"""
Experiment 2: Head-to-head stress & ablation test across:
  (A) Real 2-row-coherent blow-up bank (exact geometry matching arXiv:2612.08388)
  (B) Dedicated hunt probing whether safety=2% / safety=5% / pure-bf16 Vertex-SoS / RWHT can still blow up
  (C) Extreme regimes: tiny-norm (fp16 underflow!), ill-conditioned (1e5), Walsh-aligned, isotropic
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


def gram_bf16_to_fp32(X_bf16: torch.Tensor) -> torch.Tensor:
    Xf = X_bf16.float()
    return Xf @ Xf.mT


_H_CACHE = {}
def get_hadamard(m, dev, dtype=torch.float32):
    k = (m, dev, dtype)
    if k not in _H_CACHE:
        H = torch.tensor([[1.0]], device=dev, dtype=torch.float32)
        while H.shape[0] < m:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        _H_CACHE[k] = (H / math.sqrt(m)).to(dtype).contiguous()
    return _H_CACHE[k]


def _norm_init(G, safety=1.01, dtype=torch.bfloat16, norm_in_fp32=True):
    if norm_in_fp32:
        X = G.float()
        nrm = X.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
        return (X / (nrm * safety)).to(dtype)
    X = G.to(dtype)
    return X / (X.norm(dim=(-2, -1), keepdim=True) * safety + 1e-7)


def pe_bf16(G, coeffs=PE_S1, steps=8, safety=1.01, norm_in_fp32=False):
    X = _norm_init(G, safety=safety, dtype=torch.bfloat16, norm_in_fp32=norm_in_fp32)
    for a, b, c in coeffs[:steps]:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X


def pe_fp16(G, coeffs=PE_S1, steps=8, safety=1.01, norm_in_fp32=False):
    X = _norm_init(G, safety=safety, dtype=torch.float16, norm_in_fp32=norm_in_fp32)
    for a, b, c in coeffs[:steps]:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X


def pe_fp32_exact(G, coeffs=PE_S1, steps=8, safety=1.01):
    X = _norm_init(G, safety=safety, dtype=torch.float32, norm_in_fp32=True)
    for a, b, c in coeffs[:steps]:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X


def ns5_bf16(G, steps=5):
    X = _norm_init(G, safety=1.0, dtype=torch.bfloat16, norm_in_fp32=True)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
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
        P1 = D0.float() @ D1.float()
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
        B_m = b * A + c * A @ A
        Y = a * Y + B_m @ Y
    H_bf = get_hadamard(M, G.device, dtype=torch.bfloat16)
    if double:
        Y = torch.matmul(H_bf, Y) * s2.to(torch.bfloat16)
    Y = torch.matmul(H_bf, Y) * s1.to(torch.bfloat16)
    return Y


def _dwh_schedule(l0=1e-3, steps=5):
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

DWH_5 = _dwh_schedule(1e-3, 5)
DWH_4 = _dwh_schedule(1e-3, 4)


def dwh_bf16(G, steps=5):
    X = _norm_init(G, safety=1.0, dtype=torch.bfloat16, norm_in_fp32=True)
    M = X.shape[-2]
    eye = torch.eye(M, device=X.device, dtype=torch.float32).unsqueeze(0)
    for a, b, c in (DWH_5 if steps == 5 else DWH_4):
        Gram = gram_bf16_to_fp32(X)
        S = eye + c * Gram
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


def direct_eigh(G, eps=1e-6):
    X = _norm_init(G, safety=1.0, dtype=torch.float32, norm_in_fp32=True)
    Gram = X @ X.mT
    evals, U = torch.linalg.eigh(Gram)
    inv_sqrt = torch.where(evals > eps * evals.max(dim=-1, keepdim=True).values,
                           evals.clamp_min(1e-30).rsqrt(), torch.zeros_like(evals))
    W = (U * inv_sqrt.unsqueeze(-2)) @ U.mT
    return (W @ X).to(torch.bfloat16)


def count_flagged(O):
    Of = O.float()
    nf = (~torch.isfinite(Of)).any(dim=(-2, -1))
    mx = torch.where(torch.isfinite(Of), Of.abs(), torch.full_like(Of, float("inf"))).amax(dim=(-2, -1))
    return nf | (mx > 1.5)


def eval_method(fn, G_batch, polar_ref):
    O = fn(G_batch).float()
    nf = (~torch.isfinite(O)).any(dim=(-2, -1))
    mx = torch.where(torch.isfinite(O), O.abs(), torch.full_like(O, float("inf"))).amax(dim=(-2, -1))
    flagged = nf | (mx > 1.5)
    O_safe = torch.where(nf.view(-1, 1, 1), torch.zeros_like(O), O)
    sv = torch.linalg.svdvals(O_safe)
    max_sv_err = (sv - 1.0).abs().amax(dim=-1)
    frob_err = (O_safe - polar_ref).norm(dim=(-2, -1)) / math.sqrt(G_batch.shape[-2])
    valid = ~flagged
    return {
        "flagged": int(flagged.sum().item()),
        "total": int(G_batch.shape[0]),
        "nonfinite": int(nf.sum().item()),
        "max_ent": float(mx.max().item()) if not nf.all() else float("inf"),
        "med_sv": float(max_sv_err[valid].median().item()) if valid.any() else float("nan"),
        "p95_sv": float(max_sv_err[valid].quantile(0.95).item()) if valid.any() else float("nan"),
        "med_frob": float(frob_err[valid].median().item()) if valid.any() else float("nan"),
    }


def make_two_row_coherent(B, M=64, N=384, seed=7):
    g = torch.Generator(device=device).manual_seed(seed)
    G = torch.randn(B, M, N, generator=g, device=device)
    row_scales = torch.exp(-2.5 * torch.rand(B, M, 1, generator=g, device=device))
    s0 = 10.0 ** (1.0 + 0.9 * torch.rand(B, 1, 1, generator=g, device=device))
    r1 = 0.25 + 0.65 * torch.rand(B, 1, 1, generator=g, device=device)
    row_scales[:, 0:1, :] = s0
    row_scales[:, 1:2, :] = s0 * r1
    G = G * row_scales
    low_rank = torch.randn(B, M, 4, generator=g, device=device) * row_scales
    basis = torch.randn(B, 4, N, generator=g, device=device)
    G[:B//2] = G[:B//2] * 0.2 + low_rank[:B//2] @ basis[:B//2]
    return G


METHODS = {
    "pe_bf16_s1": lambda G: pe_bf16(G, PE_S1, 8, 1.01, norm_in_fp32=False),
    "pe_bf16_s1_f32n": lambda G: pe_bf16(G, PE_S1, 8, 1.01, norm_in_fp32=True),
    "pe_bf16_s2": lambda G: pe_bf16(G, PE_S2, 8, 1.02, norm_in_fp32=False),
    "pe_bf16_s5": lambda G: pe_bf16(G, PE_S5, 8, 1.05, norm_in_fp32=False),
    "pe_fp16_naive": lambda G: pe_fp16(G, PE_S1, 8, 1.01, norm_in_fp32=False),
    "pe_fp16_safe": lambda G: pe_fp16(G, PE_S1, 8, 1.01, norm_in_fp32=True),
    "pe_fp32_exact": lambda G: pe_fp32_exact(G, PE_S1, 8, 1.01),
    "ns5_bf16": lambda G: ns5_bf16(G, 5),
    "vertex_bf16": lambda G: vertex_bf16(G, PE_S1, 8, 1.01),
    "mono_fp32gram": lambda G: mono_fp32gram(G, PE_S1, 8, 1.01),
    "vertex_fp32gram": lambda G: vertex_fp32gram(G, PE_S1, 8, 1.01),
    "vertex_ozaki2": lambda G: vertex_ozaki2(G, PE_S1, 8, 1.01),
    "rwht_pe_bf16": lambda G: rwht_pe_bf16(G, PE_S1, 8, 1.01, double=False),
    "rwht2_pe_bf16": lambda G: rwht_pe_bf16(G, PE_S1, 8, 1.01, double=True),
    "dwh5_fp32gram": lambda G: dwh_bf16(G, steps=5),
    "dwh4_fp32gram": lambda G: dwh_bf16(G, steps=4),
    "dtcbf_pe_bf16": lambda G: dtcbf_pe_bf16(G, PE_S1, U_S1, 8, 1.01),
    "direct_eigh": lambda G: direct_eigh(G),
}

# --- PART A: Large-scale 2-row-coherent screening (N=2000) ---
print("=== PART A: 2,000 2-row-coherent 64x384 blocks (probing 1%, 2%, 5% safety & Vertex-BF16!) ===")
G_cand = make_two_row_coherent(2000, 64, 384, seed=7)
for tag, fn in [
    ("pe_bf16_s1", METHODS["pe_bf16_s1"]),
    ("pe_bf16_s1_f32n", METHODS["pe_bf16_s1_f32n"]),
    ("pe_bf16_s2", METHODS["pe_bf16_s2"]),
    ("pe_bf16_s5", METHODS["pe_bf16_s5"]),
    ("vertex_bf16", METHODS["vertex_bf16"]),
    ("vertex_fp32gram", METHODS["vertex_fp32gram"]),
    ("rwht_pe_bf16", METHODS["rwht_pe_bf16"]),
    ("dwh5_fp32gram", METHODS["dwh5_fp32gram"]),
    ("dtcbf_pe_bf16", METHODS["dtcbf_pe_bf16"]),
]:
    bad = count_flagged(fn(G_cand))
    print(f"  {tag:<18}: {int(bad.sum()):>4} / 2000 flagged ({100*bad.float().mean():.2f}%)")
    if tag == "pe_bf16_s1":
        bad_s1 = bad

# --- PART B: Full evaluation on confirmed blow-up bank + extreme regimes ---
G_h = torch.load("harvested_blowups.pt").to(device)
blow_bank = torch.cat([G_h, G_cand[bad_s1][:63]], dim=0)

# Build tiny-norm, ill-cond 1e5, Walsh-aligned regimes
g = torch.Generator(device=device).manual_seed(99)
tiny_bank = blow_bank[:32] * (10.0 ** (-5.0 - 4.0 * torch.rand((32, 1, 1), generator=g, device=device)))

ill_list = []
for i in range(32):
    V, _ = torch.linalg.qr(torch.randn(384, 64, generator=g, device=device))
    U = torch.eye(64, device=device)
    U, _ = torch.linalg.qr(U + 0.05 * torch.randn(64, 64, generator=g, device=device))
    s = torch.logspace(0, -5.0, 64, device=device)
    ill_list.append((U * s.unsqueeze(0)) @ V.T)
ill_bank = torch.stack(ill_list)

H64 = get_hadamard(64, device, torch.float32)
walsh_bank = torch.matmul(H64, blow_bank[:32])  # exact Hadamard-rotated blow-up blocks!

banks = [
    ("confirmed_blowups_64x384", blow_bank),
    ("tiny_norm_1e-9..1e-5", tiny_bank),
    ("ill_cond_1e5_64x384", ill_bank),
    ("walsh_rotated_blowups", walsh_bank),
]

results = {}
for bname, G_b in banks:
    U, S, Vh = torch.linalg.svd(G_b.double(), full_matrices=False)
    polar_ref = (U @ Vh).float()
    print(f"\n=== BANK: {bname} (B={G_b.shape[0]}, {G_b.shape[1]}x{G_b.shape[2]}) ===")
    print(f"{'method':<18} {'flag/tot':>9} {'nan/inf':>7} {'max_ent':>10} {'med|s-1|':>9} {'p95|s-1|':>9} {'frob_err':>9}")
    results[bname] = {}
    for name, fn in METHODS.items():
        res = eval_method(fn, G_b, polar_ref)
        results[bname][name] = res
        print(f"{name:<18} {res['flagged']:>4}/{res['total']:<4} {res['nonfinite']:>7} {res['max_ent']:>10.3g} "
              f"{res['med_sv']:>9.4f} {res['p95_sv']:>9.4f} {res['med_frob']:>9.4f}")

with open("exp2_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved exp2_results.json")
