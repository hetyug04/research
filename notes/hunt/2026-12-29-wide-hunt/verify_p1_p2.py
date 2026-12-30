# verify_p1_p2.py
# Stress-check P1 baselines (stronger SL beta_n02=1..4 + exact CBS sign) & diagnose P2 -80 dB blowup.
import json, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la
from scipy.fft import dstn, idstn

def check_p1():
    N = 128; h = 1.0 / (N + 1); k0 = 20.0
    rng = np.random.default_rng(42)
    xs = (np.arange(N) + 1) * h; ys = (np.arange(N) + 1) * h
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    n_field = np.ones((N, N), dtype=np.complex128) + 0.05j
    for _ in range(12):
        cx, cy = rng.uniform(0.18, 0.82, 2)
        rad = rng.uniform(0.05, 0.11); nr = rng.uniform(1.8, 4.0)
        n_field[(X - cx)**2 + (Y - cy)**2 <= rad**2] = nr + 0.05j
    sponge_w = 0.12
    dx_b = np.maximum(0.0, np.maximum(sponge_w - X, X - (1.0 - sponge_w))) / sponge_w
    dy_b = np.maximum(0.0, np.maximum(sponge_w - Y, Y - (1.0 - sponge_w))) / sponge_w
    sigma = 4.0 * (dx_b**2 + dy_b**2)
    k2_full = (k0**2) * (n_field**2 + 1j * sigma)
    n02 = float(np.mean(np.real(k2_full)))
    V = k2_full - n02; Vf = V.ravel()
    e1 = np.ones(N)
    L1 = sp.diags([e1, -2*e1, e1], [-1, 0, 1], shape=(N, N), format="csc") / (h*h)
    I1 = sp.eye(N, format="csc")
    A_sp = (sp.kron(L1, I1, format="csc") + sp.kron(I1, L1, format="csc") + sp.diags(k2_full.ravel(), 0, format="csc")).tocsc()
    f = np.exp(-((X - 0.5)**2 + (Y - 0.5)**2) / (0.03**2)).astype(np.complex128).ravel()
    fnorm = np.linalg.norm(f)
    idx = np.arange(1, N + 1)
    lam1 = -(4.0 / (h*h)) * np.sin(idx * np.pi / (2.0 * (N + 1)))**2
    H0_eig = lam1[:, None] + lam1[None, :] + n02
    def solve_H0(rhs, s): return idstn(dstn(rhs.reshape(N, N), type=1, norm="ortho") / (H0_eig + s), type=1, norm="ortho").ravel()
    def rr(u): return float(np.linalg.norm(A_sp @ u - f) / fnorm)

    print("=== P1 Baseline Stress-Check ===", flush=True)
    sl_out = []
    # 1. SL with larger beta_n02 AND using exact real shifted Laplacian (-Lap - (1+i*b)*k0^2*n0^2)
    for b in [0.8, 1.0, 1.5, 2.0, 3.0, 5.0]:
        s = 1j * b * n02
        M_sl = spla.LinearOperator(A_sp.shape, matvec=lambda x, sh=s: solve_H0(x, sh), dtype=np.complex128)
        it = [0]
        t0 = time.perf_counter()
        u, info = spla.gmres(A_sp, f, M=M_sl, restart=30, maxiter=60, rtol=1e-9, atol=0.0, callback=lambda _: it.__setitem__(0, it[0]+1), callback_type="pr_norm")
        dt = (time.perf_counter() - t0) * 1000
        r = rr(u)
        sl_out.append({"beta_n02": b, "ms": dt, "iters": it[0], "info": int(info), "relres": r})
        print(f"  SL beta_n02={b:.1f}: {dt:7.1f}ms it={it[0]:4d} rr={r:.2e}", flush=True)

    # 2. Exact Osnabrugge CBS: with H = H0 + V, Im(V) >= 0, eps = 1.05 * max|V|:
    #    u_{k+1} = u_k + gamma * (G0 * (f - A u_k)) where gamma = -i*V/eps (check BOTH signs of gamma!)
    #    Proof: A = H0 + V = (H0 + i*eps) + (V - i*eps). Let G0 = (H0 + i*eps)^{-1}.
    #    If gamma = i*V/eps: iteration matrix is I - (i*V/eps)*G0*A = (1 - i*V/eps) - (i*V/eps)*G0*(V - i*eps)
    #    = (V - i*eps)/(-i*eps) ... Wait: Osnabrugge uses M = G0 * (V - i*eps) with ||G0|| <= 1/eps and ||V - i*eps|| <= eps!
    #    Check |V - i*eps|^2 = (Re V)^2 + (Im V - eps)^2 = |V|^2 - 2*eps*Im V + eps^2!
    #    For Im V >= 0 and eps > max|V|^2 / (2 min Im V)? No, for ANY Im V >= 0, |V - i*eps|^2 <= eps^2 iff |V|^2 <= 2*eps*Im(V)!
    #    In our problem, min(Im V) = 0.05*2*400 = 40, max|V| ~ 4950, so we need eps > 4950^2 / 80 = 306,000!!
    #    Wait: with gamma = i*V/eps, M = (i*V/eps) * (1 - G0*(i*eps - V)) = ...
    #    Actually Osnabrugge's theorem requires: (1 - |V|/eps) or eps >= max|k^2 - k0^2| with preconditioning!
    #    Let's test Osnabrugge's exact recurrence: u_{k+1} = M u_k + gamma G0 f where
    #    gamma = i*V/eps (sign flips with H = -Lap - k^2!), checking BOTH +i and -i AND eps = 1.05*max|V|!
    cbs_out = []
    V_max = float(np.max(np.abs(V)))
    for sgn, label in [(1.0, "+iV/eps"), (-1.0, "-iV/eps")]:
        eps = 1.05 * V_max
        gamma = sgn * 1j * Vf / eps
        u = np.zeros_like(f)
        t0 = time.perf_counter()
        for it in range(1, 601):
            r_rhs = f - A_sp @ u
            if it % 20 == 0 and np.linalg.norm(r_rhs) / fnorm <= 1e-8: break
            u = u + gamma * solve_H0(r_rhs, 1j * eps)
            if not np.isfinite(u[0]): break
        dt = (time.perf_counter() - t0) * 1000
        r = rr(u) if np.all(np.isfinite(u)) else float("inf")
        cbs_out.append({"sign": label, "eps": eps, "ms": dt, "iters": it, "relres": r})
        print(f"  CBS ({label}, eps=1.05*max|V|): {dt:7.1f}ms it={it:4d} rr={r:.2e}", flush=True)

    # Also test Cayley with H0 + i*eps + exact Osnabrugge CBS with GMRES(30) accelerator (fair comparison!)
    eps_best = 0.70 * V_max
    # Wait: Shifted-Laplacian GMRES(30) with eps = 0.70 * V_max = SAME left preconditioner as Cayley, minus right B_+^{-1}!
    s_same = 1j * eps_best
    M_same = spla.LinearOperator(A_sp.shape, matvec=lambda x, sh=s_same: solve_H0(x, sh), dtype=np.complex128)
    it = [0]; t0 = time.perf_counter()
    u_s, info_s = spla.gmres(A_sp, f, M=M_same, restart=30, maxiter=60, rtol=1e-9, atol=0.0, callback=lambda _: it.__setitem__(0, it[0]+1), callback_type="pr_norm")
    dt_s = (time.perf_counter() - t0) * 1000
    r_s = rr(u_s)
    print(f"  SL (exact same eps=0.70*max|V|): {dt_s:7.1f}ms it={it[0]:4d} rr={r_s:.2e}", flush=True)

    # Also test exact Osnabrugge CBS preconditioned with GMRES(30): M_cbs * x = gamma * G0 * (A x)
    # Wait: with eps = 1.05 * V_max, does left-preconditioner gamma * G0 * A beat Cayley?
    gamma_p = 1j * Vf / (1.05 * V_max)
    M_cbs_l = spla.LinearOperator(A_sp.shape, matvec=lambda x: gamma_p * solve_H0(x, 1j * 1.05 * V_max), dtype=np.complex128)
    it = [0]; t0 = time.perf_counter()
    u_cb, info_cb = spla.gmres(A_sp, f, M=M_cbs_l, restart=30, maxiter=60, rtol=1e-9, atol=0.0, callback=lambda _: it.__setitem__(0, it[0]+1), callback_type="pr_norm")
    dt_cb = (time.perf_counter() - t0) * 1000
    r_cb = rr(u_cb)
    print(f"  CBS-GMRES30 (left gamma*G0, eps=1.05*max|V|): {dt_cb:7.1f}ms it={it[0]:4d} rr={r_cb:.2e}", flush=True)

    # Osnabrugge TRUE CBS (real shift k0^2 -> here eps = 1.05*max|V| WITH gamma = i*V/(eps), where G0 = (H0 + i*eps)^{-1}
    # and the paper says M = gamma * (I - G0 * (V - i*eps)) Wait: check the paper's sign of G0:
    # (-Lap - k^2) u = f -> (-Lap - k0^2 - i*eps) u = f + (k^2 - k0^2 - i*eps) u = f + (V_neg - i*eps) u.
    # For our sign H = Lap + k^2 = H0 + V (Im V >= 0): (H0 + i*eps) u = f - (V - i*eps) u.
    # Set M_step = gamma * G0 * (i*eps - V) + (1 - gamma) where gamma = i * (V) / eps -> check max|gamma| = max|V|/eps!
    # Wait: CBS convergence holds when Im(k^2) = eps_bg > 0 AND V_tilde = V - i*eps_bg satisfies |V_tilde| < eps!
    # Here we set V_max = max|V| and checked pure fixed point -> it diverged because Im(V)=40 << 4950 so |V - i*eps| > eps?
    # No! Let's check exact max|V - i*eps| / eps!
    max_ratio = float(np.max(np.abs(V - 1j * (1.05 * V_max))) / (1.05 * V_max))
    # For our real+positive-imag V, Im(V) >= 40 > 0, so |V - i*eps| < eps iff 2*eps*Im(V) > |V|^2!
    # So CBS (exact fixed-point) literally CANNOT satisfy |V - i*eps| <= eps for eps = 1.05*max|V| unless V is purely imaginary or eps > 306k!
    print(f"  [diag] max|V - i*eps|/eps at eps=1.05*max|V| = {max_ratio:.4f} (>1 violates CBS bound when Re(V) != 0!)", flush=True)

    # Also test Cayley GMRES(30) at eps = 0.70 * V_max and 1.0 * V_max and 1.5 * V_max for exact apples-to-apples
    cay_out = []
    for er in [0.5, 0.7, 1.0, 1.5, 2.5]:
        eps = er * V_max
        S0_eig = (H0_eig - 1j * eps) / (H0_eig + 1j * eps)
        R_V = (Vf - 1j * eps) / (Vf + 1j * eps)
        inv_Bp = 1.0 / (Vf + 1j * eps)
        rhs_p = (2j * eps) * solve_H0(f, 1j * eps)
        op_cay = spla.LinearOperator(A_sp.shape, matvec=lambda p, s0=S0_eig, rv=R_V: p - idstn(s0 * dstn((rv * p).reshape(N, N), type=1, norm="ortho"), type=1, norm="ortho").ravel(), dtype=np.complex128)
        it = [0]; t0 = time.perf_counter()
        ps, info_c = spla.gmres(op_cay, rhs_p, restart=30, maxiter=60, rtol=1e-9, atol=0.0, callback=lambda _: it.__setitem__(0, it[0]+1), callback_type="pr_norm")
        u_c = ps * inv_Bp
        dt_c = (time.perf_counter() - t0) * 1000
        rc = rr(u_c)
        cay_out.append({"eps_ratio": er, "ms": dt_c, "iters": it[0], "info": int(info_c), "relres": rc})
        print(f"  Cayley eps_ratio={er:.2f}: {dt_c:7.1f}ms it={it[0]:4d} rr={rc:.2e}", flush=True)
    return {"SL_sweep": sl_out, "SL_same_eps": {"eps_ratio": 0.70, "ms": dt_s, "iters": it[0], "relres": r_s}, "CBS_fixed": cbs_out, "CBS_GMRES30": {"ms": dt_cb, "relres": r_cb}, "CBS_bound_ratio": max_ratio, "Cayley_sweep": cay_out}

def check_p2():
    print("\n=== P2 -80 dB Diagnostic ===", flush=True)
    N = 4096; B = 1024; K = 16
    rng = np.random.default_rng(12345)
    t = np.arange(N) / N
    sig = np.exp(2j * np.pi * (40.0 * t + 380.0 * t * t)) + 0.5 * np.exp(2j * np.pi * (120.0 * t + 180.0 * t * t))
    X = np.fft.fft(sig); X[B:] = 0.0
    x_clean = np.fft.ifft(X); x_norm = np.linalg.norm(x_clean)
    locs = np.sort(rng.choice(N, size=K, replace=False))
    amps = rng.uniform(0.8, 3.0, size=K) * np.exp(1j * rng.uniform(0, 2 * np.pi, size=K))
    e_true = np.zeros(N, dtype=np.complex128); e_true[locs] = amps
    noise_std = (x_norm / np.sqrt(N)) * (10.0 ** (-80.0 / 20.0))
    y = x_clean + e_true + (rng.normal(0, noise_std / np.sqrt(2), N) + 1j * rng.normal(0, noise_std / np.sqrt(2), N))
    y_err_db = 20.0 * np.log10(np.linalg.norm(y - x_clean) / x_norm)

    def run_syn_fixed(use_local_min=True, L=32, M_rows=64):
        t0 = time.perf_counter()
        Y = np.fft.fft(y); k0 = B
        S = Y[k0 : k0 + M_rows + L]
        H = la.hankel(S[:M_rows], S[M_rows - 1 : M_rows + L - 1])
        _, sv, vh = la.svd(H, full_matrices=False)
        null_vecs = vh[K:, :]
        poly_pad = np.zeros((null_vecs.shape[0], N), dtype=np.complex128)
        poly_pad[:, :L] = null_vecs
        spec = np.sum(np.abs(np.fft.fft(poly_pad, axis=1)) ** 2, axis=0)
        if use_local_min:
            # Strict circular local minima (prevents picking l and l+1 from the same deep root valley!)
            lmin = (spec <= np.roll(spec, 1)) & (spec <= np.roll(spec, -1))
            cand = np.where(lmin)[0]
            est_locs = np.sort(cand[np.argsort(spec[cand])[:K]])
        else:
            est_locs = np.sort(np.argsort(spec)[:K])
        R_amp = 4 * K
        r_idx = (k0 + np.arange(R_amp))[:, None]
        V = np.exp(-2j * np.pi * r_idx * est_locs[None, :] / N)
        e_hat, *_ = la.lstsq(V, Y[k0 : k0 + R_amp])
        xh = y.copy(); xh[est_locs] -= e_hat
        dt = (time.perf_counter() - t0) * 1000
        err = float(np.linalg.norm(xh - x_clean) / x_norm)
        hits = len(set(est_locs.tolist()) & set(locs.tolist()))
        return dt, err, y_err_db - 20.0 * np.log10(max(err, 1e-18)), hits

    for use_lm in [False, True]:
        dt, err, gdb, hits = run_syn_fixed(use_lm)
        print(f"  local_min={str(use_lm):5s} | {dt:.3f}ms | hits={hits}/{K} | rel_err={err:.2e} | gain={gdb:.2f} dB", flush=True)
    # Also test regularized KxK Hankel solve (what the H1 card literally wrote!)
    t0 = time.perf_counter()
    Y = np.fft.fft(y); k0 = B; S = Y[k0 : k0 + 2 * K]
    H = la.hankel(S[:K], S[K - 1 : 2 * K - 1])
    c = la.solve(H + 1e-10 * np.eye(K), -S[K : 2 * K])
    poly = np.zeros(N, dtype=np.complex128); poly[:K] = c; poly[K] = 1.0
    spec = np.abs(np.fft.fft(poly))
    lmin = (spec <= np.roll(spec, 1)) & (spec <= np.roll(spec, -1))
    cand = np.where(lmin)[0]
    est_locs = np.sort(cand[np.argsort(spec[cand])[:K]])
    r_idx = (k0 + np.arange(4 * K))[:, None]
    V = np.exp(-2j * np.pi * r_idx * est_locs[None, :] / N)
    e_hat, *_ = la.lstsq(V, Y[k0 : k0 + 4 * K])
    xh = y.copy(); xh[est_locs] -= e_hat
    dt = (time.perf_counter() - t0) * 1000
    err = float(np.linalg.norm(xh - x_clean) / x_norm)
    hits = len(set(est_locs.tolist()) & set(locs.tolist()))
    print(f"  reg_Hankel_KxK  | {dt:.3f}ms | hits={hits}/{K} | rel_err={err:.2e} | gain={y_err_db - 20*np.log10(max(err,1e-18)):.2f} dB", flush=True)
    # Also test min distance between true clicks
    print(f"  true min click spacing = {int(np.min(np.diff(locs)))}", flush=True)

if __name__ == "__main__":
    p1 = check_p1()
    check_p2()
    with open(r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\hunt\2026-12-29-wide-hunt\p1_p2_verify.json", "w") as f:
        json.dump(p1, f, indent=2)
