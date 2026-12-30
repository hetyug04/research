# test_transplant_gdn.py
# H2 Execution Falsifier for Hunt Cards T1 (Subspace-Degree Whitening / CG m=7) & T2 (EMA-Centering + deg-3 TensorSketch D=1024 fp8)
# Runs on AMD Radeon RX 6750 XT (gfx1031) via PyTorch ROCm (no bf16!).
# Evaluates:
#   - T1: d=256, M=256, T=1284, chunk B=32 (both nonzero-mean SiLU-like cone AND zero-mean cone, plus real-stream structure)
#   - T2: d=256, M=384, T=1924, chunk B=32/64, D=1024 fp8
#   Includes mandatory ablation control: EMA-centering + GDN alongside GDN and FD-SON(r=32)!

import json
import math
import time
import torch
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)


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


def gdn_chunkwise_state(k, v, g_log, beta, chunk_size=32, fp8_state=False):
    """Exact GDN chunkwise recurrence returning final state S."""
    k, v, g_log, beta = k.float(), v.float(), g_log.float(), beta.float()
    B, H, T, Dk = k.shape
    Dv = v.shape[-1]
    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad > 0:
        k, v = F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad))
        g_log, beta = F.pad(g_log, (0, pad), value=0.0), F.pad(beta, (0, pad), value=0.0)
    N, C = k.shape[2] // chunk_size, chunk_size
    kc, vc = k.view(B, H, N, C, Dk), v.view(B, H, N, C, Dv)
    glc, bc = g_log.view(B, H, N, C), beta.view(B, H, N, C)
    cum_g = torch.cumsum(glc, dim=-1)
    g_exp = torch.exp(cum_g)
    tril_strict = torch.tril(torch.ones(C, C, device=k.device, dtype=torch.bool), diagonal=-1)
    diff_g = cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)
    G_strict = torch.exp(diff_g.masked_fill(~tril_strict, -1e9)) * tril_strict
    KK = torch.matmul(kc, kc.transpose(-1, -2))
    M = torch.eye(C, device=k.device) + bc.unsqueeze(-1) * G_strict * KK
    sol = torch.linalg.solve_triangular(
        M, torch.cat([bc.unsqueeze(-1) * vc, (bc * g_exp).unsqueeze(-1) * kc], dim=-1),
        upper=False, unitriangular=True
    )
    U, P = sol[..., :Dv], sol[..., Dv:]
    g_end = g_exp[..., -1:]
    k_scaled = kc * torch.exp(cum_g[..., -1:] - cum_g).unsqueeze(-1)
    S = k.new_zeros(B, H, Dk, Dv)
    for c in range(N):
        Wc = U[:, :, c] - torch.matmul(P[:, :, c], S)
        S = g_end[:, :, c].unsqueeze(-1) * S + torch.matmul(k_scaled[:, :, c].transpose(-1, -2), Wc)
        if fp8_state:
            S = quantize_e4m3(S)
    return S


def fd_son_state(k, v, g_log, beta, chunk_size=32, delta=0.25, rank=32):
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
    eye_C = torch.eye(C, device=k.device)
    eye_r = torch.eye(rank, device=k.device)
    S = k.new_zeros(B, H, Dk, Dv)
    B_sketch = k.new_zeros(B, H, rank, Dk)
    for c in range(N):
        kc_i, vc_i, bc_i, ge_i, cg_i = kc[:, :, c], vc[:, :, c], bc[:, :, c], g_exp[:, :, c], cum_g[:, :, c]
        g_end = ge_i[..., -1:]
        ratio_end = torch.exp(cg_i[..., -1:] - cg_i)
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
        B_sketch = fd_compress_gpu(torch.cat([B_eff, K_dec], dim=-2), rank=rank)
    return S


def cg_solve_spd_pure_gemm(A_mat, B_rhs, n_iters=7):
    """
    Pure-GEMM batched Conjugate Gradient for SPD A_mat (..., n, n), B_rhs (..., n, m).
    Zero SVD / solve / cholesky!
    """
    X = torch.zeros_like(B_rhs)
    R = B_rhs.clone()
    P = R.clone()
    rz_old = (R * R).sum(dim=-2, keepdim=True)  # (..., 1, m)
    for _ in range(n_iters):
        AP = torch.matmul(A_mat, P)
        denom = (P * AP).sum(dim=-2, keepdim=True).clamp(min=1e-12)
        alpha = rz_old / denom
        X = X + alpha * P
        R = R - alpha * AP
        rz_new = (R * R).sum(dim=-2, keepdim=True)
        beta_cg = rz_new / rz_old.clamp(min=1e-12)
        P = R + beta_cg * P
        rz_old = rz_new
    return X


def t1_cg_whitening_state(k, v, g_log, beta, chunk_size=32, delta=0.25, m_cg=7, pure_gemm_inner=False):
    """
    Card T1: Subspace-Degree Whitening via m=7 pure-GEMM CG/MSWF steps per chunk!
    Outer whitening: solve (delta I_d + g_end * C_cov) P_K = K_c^T via m=7 CG steps.
    Inner chunk step: either Cholesky on C x C or pure-GEMM CG on M_c = I_C + ... (if pure_gemm_inner=True, zero solve/chol anywhere!).
    """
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
    eye_C = torch.eye(C, device=k.device)
    eye_D = torch.eye(Dk, device=k.device)
    S = k.new_zeros(B, H, Dk, Dv)
    C_cov = k.new_zeros(B, H, Dk, Dk)

    for c in range(N):
        kc_i, vc_i, bc_i, ge_i, cg_i = kc[:, :, c], vc[:, :, c], bc[:, :, c], g_exp[:, :, c], cum_g[:, :, c]
        g_end = ge_i[..., -1:]
        ratio_end = torch.exp(cg_i[..., -1:] - cg_i)

        A_prev = delta * eye_D + g_end.unsqueeze(-1) * C_cov
        P_K = cg_solve_spd_pure_gemm(A_prev, kc_i.transpose(-1, -2), n_iters=m_cg)

        sw = torch.sqrt(bc_i.clamp(min=0.0))
        KPK = torch.matmul(kc_i, P_K) * E_sym[:, :, c]
        M_c = eye_C + sw.unsqueeze(-1) * KPK * sw.unsqueeze(-2)
        Z_in = P_K.transpose(-1, -2) * sw.unsqueeze(-1)
        resid = (vc_i - ge_i.unsqueeze(-1) * torch.matmul(kc_i, S)) * sw.unsqueeze(-1)

        if pure_gemm_inner:
            # Pure GEMM: S += (Z_in * ratio_end)^T @ M_c^{-1} resid
            W_orth = cg_solve_spd_pure_gemm(M_c, resid, n_iters=m_cg)
            S = g_end.unsqueeze(-1) * S + torch.matmul((Z_in * ratio_end.unsqueeze(-1)).transpose(-1, -2), W_orth)
        else:
            L = torch.linalg.cholesky(M_c)
            sol = torch.linalg.solve_triangular(L, torch.cat([Z_in, resid], dim=-1), upper=False)
            Z_orth, E_orth = sol[..., :Dk], sol[..., Dk:]
            S = g_end.unsqueeze(-1) * S + torch.matmul((Z_orth * ratio_end.unsqueeze(-1)).transpose(-1, -2), E_orth)

        K_dec = kc_i * torch.sqrt((bc_i * ratio_end).clamp(min=0.0)).unsqueeze(-1)
        C_cov = g_end.unsqueeze(-1) * C_cov + torch.matmul(K_dec.transpose(-1, -2), K_dec)
    return S


# Check fp8 support on ROCm PyTorch, else exact E4M3 quantization simulation
HAS_NATIVE_FP8 = False
try:
    _t8 = torch.randn(4, 4, device=device).to(torch.float8_e4m3fn)
    _ = _t8.float()
    HAS_NATIVE_FP8 = True
except Exception:
    HAS_NATIVE_FP8 = False


def quantize_e4m3(x):
    if HAS_NATIVE_FP8:
        # Clamp to e4m3fn range [-448, 448] to prevent NaN
        return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    # Simulated E4M3 (1 sign, 4 exp, 3 mantissa) with per-tensor scale
    xmax = x.abs().amax().clamp(min=1e-12)
    scale = xmax / 448.0
    xs = (x / scale).clamp(-448.0, 448.0)
    # Round to nearest 3-bit mantissa in float32
    ax = xs.abs().clamp(min=2.0 ** -9)
    exp = torch.floor(torch.log2(ax)).clamp(-6, 8)
    step = torch.pow(2.0, exp - 3.0)
    q = torch.round(xs / step) * step
    return q * scale


def ema_center_keys(k, Q_eval, eta=0.05):
    """
    Vectorized strictly causal EMA centering via exponential convolution / Toeplitz matmul (zero Python loop!).
    k_bar_t = (1-eta)^t * k_0 + sum_{s=1}^t eta*(1-eta)^{t-s} k_s; k_tilde_t = normalize(k_t - k_bar_{t-1}).
    """
    B, H, T, D = k.shape
    idx = torch.arange(T, device=k.device, dtype=torch.float32)
    # Causal weight matrix W[t, s] for k_bar_t (t >= s):
    # W[t, 0] = (1-eta)^t, W[t, s>0] = eta * (1-eta)^{t-s}
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # (T, T)
    tril = (diff >= 0)
    alpha = 1.0 - eta
    W = torch.where(tril, eta * (alpha ** diff.clamp(min=0.0)), torch.zeros_like(diff))
    W[:, 0] = alpha ** idx
    # Strictly causal prior mean: k_bar_prev[t] = k_bar[t-1] for t >= 1
    k_bar_all = torch.matmul(W, k)  # (B, H, T, D)
    k_tilde = k.clone()
    k_tilde[:, :, 1:] = F.normalize(k[:, :, 1:] - k_bar_all[:, :, :-1], dim=-1)
    # Q_eval: (M, D) or (B, H, M, D)
    k_bar_end = k_bar_all[:, :, -1:]  # (B, H, 1, D)
    if Q_eval.ndim == 2:
        Q_tilde = F.normalize(Q_eval - k_bar_end[0, 0], dim=-1)
    else:
        Q_tilde = F.normalize(Q_eval - k_bar_end, dim=-1)
    return k_tilde, Q_tilde


class TensorSketchDeg3:
    """Degree-3 CountSketch + FFT convolution (Pham & Pagh 2013) mapping R^d -> R^D."""
    def __init__(self, d=256, D=1024, seed=42, device="cuda"):
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.d = d
        self.D = D
        # 3 independent CountSketch hash maps (h_j in [0..D-1], s_j in {-1, +1})
        self.hs = [torch.randint(0, D, (d,), generator=g).to(device) for _ in range(3)]
        self.ss = [(torch.randint(0, 2, (d,), generator=g).float() * 2 - 1).to(device) for _ in range(3)]

    def forward(self, x):
        # x: (..., d) -> returns normalized (..., D)
        orig_shape = x.shape[:-1]
        xf = x.reshape(-1, self.d)
        N = xf.shape[0]
        prod_fft = None
        for j in range(3):
            cs = xf.new_zeros(N, self.D)
            cs.index_add_(1, self.hs[j], xf * self.ss[j].unsqueeze(0))
            f = torch.fft.rfft(cs, dim=-1)
            prod_fft = f if prod_fft is None else (prod_fft * f)
        out = torch.fft.irfft(prod_fft, n=self.D, dim=-1)
        out = F.normalize(out, dim=-1)
        return out.view(*orig_shape, self.D)


def make_cone_stream(d=256, M=256, T=1284, seed=123, cone_mean_strength=0.65):
    """
    Generate realistic GDN cone stream:
      sigma_i^2 prop i^{-2.5} + 1e-3, plus optional shared cone mean (matching real GDN coh~0.6-0.8).
      M distinct fact (k, v) pairs placed every 5 tokens (matching Dictionary: K: V\n length T=5*M+4),
      interleaved with shared template/filler tokens drawn from the same cone with lower beta!
      Unit-norm values (as specified in h1_transplant.md).
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.arange(1, d + 1, dtype=torch.float32)
    sig = torch.sqrt((idx ** -2.5) + 1e-3)
    Q_rot, _ = torch.linalg.qr(torch.randn(d, d, generator=g))

    mu = F.normalize(torch.randn(d, generator=g), dim=0) * cone_mean_strength
    # M distinct fact keys & unit values
    Z_fact = torch.randn(M, d, generator=g) * sig.unsqueeze(0)
    K_fact = F.normalize(mu.unsqueeze(0) + Z_fact @ Q_rot, dim=-1).to(device)
    V_fact = F.normalize(torch.randn(M, d, generator=g), dim=-1).to(device)

    # Interleave fillers + facts up to length T
    K_stream = torch.empty(1, 1, T, d, device=device)
    V_stream = torch.empty(1, 1, T, d, device=device)
    beta = torch.empty(1, 1, T, device=device)
    g_log = torch.full((1, 1, T), -0.0002, device=device)  # near-zero decay retrieval head L17H2

    Z_fill = torch.randn(T, d, generator=g) * sig.unsqueeze(0)
    K_fill = F.normalize(mu.unsqueeze(0) + 0.5 * (Z_fill @ Q_rot), dim=-1).to(device)
    V_fill = F.normalize(torch.randn(T, d, generator=g), dim=-1).to(device)

    K_stream[0, 0] = K_fill
    V_stream[0, 0] = V_fill
    beta[0, 0] = 0.25

    fact_positions = [4 + 5 * m for m in range(M)]
    for m, pos in enumerate(fact_positions):
        if pos < T:
            K_stream[0, 0, pos] = K_fact[m]
            V_stream[0, 0, pos] = V_fact[m]
            beta[0, 0, pos] = 0.85

    return K_stream, V_stream, g_log, beta, K_fact, V_fact


def score_recall(V_pred, V_true):
    cos = F.cosine_similarity(V_pred, V_true, dim=-1).mean().item()
    sim = F.normalize(V_pred, dim=-1) @ F.normalize(V_true, dim=-1).T
    top1 = (sim.argmax(dim=-1) == torch.arange(V_true.shape[0], device=V_true.device)).float().mean().item()
    return cos, top1


def time_fn(fn, warmup=2, reps=5):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2], out


def main():
    print(f"HAS_NATIVE_FP8 = {HAS_NATIVE_FP8}", flush=True)
    # Warmup GPU
    _w = torch.randn(512, 512, device=device)
    for _ in range(5): _ = _w @ _w
    torch.cuda.synchronize()
    del _w

    out_json = {"gpu": torch.cuda.get_device_name(0), "has_native_fp8": HAS_NATIVE_FP8, "T1": [], "T2": []}
    ts3 = TensorSketchDeg3(d=256, D=1024, seed=42, device=device)

    for regime_name, mean_s in [("nonzero_mean_cone", 0.65), ("zero_mean_cone", 0.0)]:
        # =====================================================================
        # T1 Test: d=256, M=256, T=1284, chunk B=32
        # =====================================================================
        K_s, V_s, gl_s, b_s, Q_ev, V_tr = make_cone_stream(d=256, M=256, T=1284, seed=101, cone_mean_strength=mean_s)
        coh = (Q_ev @ Q_ev.T).fill_diagonal_(0).mean().item()
        print(f"\n=== T1 [{regime_name}, mean_cos={coh:.3f}] (d=256, M=256, T=1284, C=32) ===", flush=True)

        t_gdn, S_gdn = time_fn(lambda: gdn_chunkwise_state(K_s, V_s, gl_s, b_s, chunk_size=32))
        c_gdn, r_gdn = score_recall(Q_ev @ S_gdn[0, 0], V_tr)

        def run_ema_gdn():
            Kt, Qt = ema_center_keys(K_s, Q_ev, eta=0.05)
            return gdn_chunkwise_state(Kt, V_s, gl_s, b_s, chunk_size=32), Qt
        t_ema, (S_ema, Qt_ema) = time_fn(run_ema_gdn)
        c_ema, r_ema = score_recall(Qt_ema @ S_ema[0, 0], V_tr)

        t_fd, S_fd = time_fn(lambda: fd_son_state(K_s, V_s, gl_s, b_s, chunk_size=32, delta=0.25, rank=32))
        c_fd, r_fd = score_recall(Q_ev @ S_fd[0, 0], V_tr)

        t_t1, S_t1 = time_fn(lambda: t1_cg_whitening_state(K_s, V_s, gl_s, b_s, chunk_size=32, delta=0.25, m_cg=7, pure_gemm_inner=False))
        c_t1, r_t1 = score_recall(Q_ev @ S_t1[0, 0], V_tr)

        t_t1p, S_t1p = time_fn(lambda: t1_cg_whitening_state(K_s, V_s, gl_s, b_s, chunk_size=32, delta=0.25, m_cg=7, pure_gemm_inner=True))
        c_t1p, r_t1p = score_recall(Q_ev @ S_t1p[0, 0], V_tr)

        for nm, tt, cc, rr in [
            ("GDN", t_gdn, c_gdn, r_gdn),
            ("EMA_Center+GDN", t_ema, c_ema, r_ema),
            ("FD-SON(r=32)", t_fd, c_fd, r_fd),
            ("T1_CG7_CholInner", t_t1, c_t1, r_t1),
            ("T1_CG7_PureGEMM", t_t1p, c_t1p, r_t1p),
        ]:
            ratio = tt / t_gdn
            print(f"  {nm:18s}: top1={rr:.4f}, cos={cc:.4f}, time={tt*1000:6.2f}ms ({ratio:.2f}x GDN)", flush=True)
            out_json["T1"].append({
                "regime": regime_name, "mean_cos": round(coh, 4), "method": nm,
                "top1_recall": round(rr, 4), "cos": round(cc, 4),
                "time_ms": round(tt * 1000.0, 3), "ratio_vs_gdn": round(ratio, 3)
            })

        # =====================================================================
        # T2 Test: d=256, M=384, T=1924, chunk C=64, D=1024 fp8
        # =====================================================================
        K_s2, V_s2, gl_s2, b_s2, Q_ev2, V_tr2 = make_cone_stream(d=256, M=384, T=1924, seed=202, cone_mean_strength=mean_s)
        coh2 = (Q_ev2 @ Q_ev2.T).fill_diagonal_(0).mean().item()
        print(f"\n=== T2 [{regime_name}, mean_cos={coh2:.3f}] (d=256, M=384, T=1924, D=1024 fp8) ===", flush=True)

        t2_gdn, S2_gdn = time_fn(lambda: gdn_chunkwise_state(K_s2, V_s2, gl_s2, b_s2, chunk_size=64))
        c2_gdn, r2_gdn = score_recall(Q_ev2 @ S2_gdn[0, 0], V_tr2)

        def run_ema_gdn2():
            Kt, Qt = ema_center_keys(K_s2, Q_ev2, eta=0.05)
            return gdn_chunkwise_state(Kt, V_s2, gl_s2, b_s2, chunk_size=64), Qt
        t2_ema, (S2_ema, Qt2_ema) = time_fn(run_ema_gdn2)
        c2_ema, r2_ema = score_recall(Qt2_ema @ S2_ema[0, 0], V_tr2)

        t2_fd, S2_fd = time_fn(lambda: fd_son_state(K_s2, V_s2, gl_s2, b_s2, chunk_size=64, delta=0.25, rank=32))
        c2_fd, r2_fd = score_recall(Q_ev2 @ S2_fd[0, 0], V_tr2)

        def run_t2():
            Kt, Qt = ema_center_keys(K_s2, Q_ev2, eta=0.05)
            Phi_k = ts3.forward(Kt)
            Phi_q = ts3.forward(Qt)
            return gdn_chunkwise_state(Phi_k, V_s2, gl_s2, b_s2, chunk_size=64, fp8_state=True), Phi_q
        t2_ts, (S2_ts, Pq2) = time_fn(run_t2)
        c2_ts, r2_ts = score_recall(Pq2 @ S2_ts[0, 0], V_tr2)

        # Also test T2 WITHOUT fp8 quantization (fp32 state) to isolate TensorSketch vs fp8 loss!
        def run_t2_fp32():
            Kt, Qt = ema_center_keys(K_s2, Q_ev2, eta=0.05)
            Phi_k = ts3.forward(Kt)
            Phi_q = ts3.forward(Qt)
            return gdn_chunkwise_state(Phi_k, V_s2, gl_s2, b_s2, chunk_size=64, fp8_state=False), Phi_q
        t2_ts32, (S2_ts32, Pq2_32) = time_fn(run_t2_fp32)
        c2_ts32, r2_ts32 = score_recall(Pq2_32 @ S2_ts32[0, 0], V_tr2)

        for nm, tt, cc, rr in [
            ("GDN", t2_gdn, c2_gdn, r2_gdn),
            ("EMA_Center+GDN", t2_ema, c2_ema, r2_ema),
            ("FD-SON(r=32)", t2_fd, c2_fd, r2_fd),
            ("T2_EMA_TS3_fp8", t2_ts, c2_ts, r2_ts),
            ("T2_EMA_TS3_fp32", t2_ts32, c2_ts32, r2_ts32),
        ]:
            ratio = tt / t2_gdn
            print(f"  {nm:18s}: top1={rr:.4f}, cos={cc:.4f}, time={tt*1000:6.2f}ms ({ratio:.2f}x GDN)", flush=True)
            out_json["T2"].append({
                "regime": regime_name, "mean_cos": round(coh2, 4), "method": nm,
                "top1_recall": round(rr, 4), "cos": round(cc, 4),
                "time_ms": round(tt * 1000.0, 3), "ratio_vs_gdn": round(ratio, 3)
            })

    # Also benchmark compute-bound multi-head (B=4, H=8, 32 heads in parallel, matching 1.3B GDN batch/head throughput)
    print("\n=== Multi-Head Throughput Check (B=4, H=8, d=256, T=1284, C=32 for T1; T=1924, C=64 for T2) ===", flush=True)
    K_mh1 = K_s.expand(4, 8, -1, -1).contiguous()
    V_mh1 = V_s.expand(4, 8, -1, -1).contiguous()
    gl_mh1 = gl_s.expand(4, 8, -1).contiguous()
    b_mh1 = b_s.expand(4, 8, -1).contiguous()
    Q_mh1 = Q_ev.view(1, 1, -1, 256).expand(4, 8, -1, -1).contiguous()

    tmh_gdn1, _ = time_fn(lambda: gdn_chunkwise_state(K_mh1, V_mh1, gl_mh1, b_mh1, chunk_size=32))
    tmh_fd1, _ = time_fn(lambda: fd_son_state(K_mh1, V_mh1, gl_mh1, b_mh1, chunk_size=32, delta=0.25, rank=32))
    tmh_t1, _ = time_fn(lambda: t1_cg_whitening_state(K_mh1, V_mh1, gl_mh1, b_mh1, chunk_size=32, delta=0.25, m_cg=7, pure_gemm_inner=False))
    tmh_t1p, _ = time_fn(lambda: t1_cg_whitening_state(K_mh1, V_mh1, gl_mh1, b_mh1, chunk_size=32, delta=0.25, m_cg=7, pure_gemm_inner=True))

    K_mh2 = K_s2.expand(4, 8, -1, -1).contiguous()
    V_mh2 = V_s2.expand(4, 8, -1, -1).contiguous()
    gl_mh2 = gl_s2.expand(4, 8, -1).contiguous()
    b_mh2 = b_s2.expand(4, 8, -1).contiguous()
    Q_mh2 = Q_ev2.view(1, 1, -1, 256).expand(4, 8, -1, -1).contiguous()

    tmh_gdn2, _ = time_fn(lambda: gdn_chunkwise_state(K_mh2, V_mh2, gl_mh2, b_mh2, chunk_size=64))
    tmh_ema2, _ = time_fn(lambda: gdn_chunkwise_state(ema_center_keys(K_mh2, Q_mh2, eta=0.05)[0], V_mh2, gl_mh2, b_mh2, chunk_size=64))
    tmh_fd2, _ = time_fn(lambda: fd_son_state(K_mh2, V_mh2, gl_mh2, b_mh2, chunk_size=64, delta=0.25, rank=32))
    tmh_t2, _ = time_fn(lambda: gdn_chunkwise_state(ts3.forward(ema_center_keys(K_mh2, Q_mh2, eta=0.05)[0]), V_mh2, gl_mh2, b_mh2, chunk_size=64, fp8_state=True))

    out_json["multihead_throughput"] = {
        "T1_B4H8_ms": {"GDN": round(tmh_gdn1*1000, 2), "FD-SON": round(tmh_fd1*1000, 2),
                       "T1_CG7_Chol": round(tmh_t1*1000, 2), "T1_CG7_PureGEMM": round(tmh_t1p*1000, 2),
                       "T1_Chol_vs_GDN": round(tmh_t1/tmh_gdn1, 3), "T1_Pure_vs_GDN": round(tmh_t1p/tmh_gdn1, 3)},
        "T2_B4H8_ms": {"GDN": round(tmh_gdn2*1000, 2), "EMA_GDN": round(tmh_ema2*1000, 2),
                       "FD-SON": round(tmh_fd2*1000, 2), "T2_TS3_fp8": round(tmh_t2*1000, 2),
                       "T2_vs_GDN": round(tmh_t2/tmh_gdn2, 3)}
    }
    print(f"  [B4H8 T1] GDN={tmh_gdn1*1000:.2f}ms | FD-SON={tmh_fd1*1000:.2f}ms | T1_Chol={tmh_t1*1000:.2f}ms ({tmh_t1/tmh_gdn1:.2f}x) | T1_Pure={tmh_t1p*1000:.2f}ms ({tmh_t1p/tmh_gdn1:.2f}x)", flush=True)
    print(f"  [B4H8 T2] GDN={tmh_gdn2*1000:.2f}ms | EMA+GDN={tmh_ema2*1000:.2f}ms | FD-SON={tmh_fd2*1000:.2f}ms | T2_fp8={tmh_t2*1000:.2f}ms ({tmh_t2/tmh_gdn2:.2f}x)", flush=True)

    out_path = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\hunt\2026-12-29-test-hunt\t1_t2_raw.json"
    with open(out_path, "w") as f:
        json.dump(out_json, f, indent=2)
    print("\nSaved:", out_path, flush=True)

if __name__ == "__main__":
    main()
