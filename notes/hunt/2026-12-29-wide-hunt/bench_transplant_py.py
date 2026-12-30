# bench_transplant_py.py
# H2 Execution Falsifier for Wide-Hunt Draw #3 Cards P1 & P2:
#   P1: Helmholtz PDE x Scattering Cayley Transform
#   P2: Click Restoration x Coding-Theory Syndrome Lift

import json
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la

# =============================================================================
# P1: 128x128 FD Helmholtz with 12 high-contrast inclusions (n in [1,4]+0.05i)
# =============================================================================
def bench_p1():
    N = 128
    h = 1.0 / (N + 1)
    k0 = 20.0
    rng = np.random.default_rng(42)

    xs = (np.arange(N) + 1) * h
    ys = (np.arange(N) + 1) * h
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    # 12 high-contrast passive inclusions n in [1, 4] + 0.05i
    n_field = np.ones((N, N), dtype=np.complex128) + 0.05j
    for _ in range(12):
        cx, cy = rng.uniform(0.18, 0.82, 2)
        rad = rng.uniform(0.05, 0.11)
        nr = rng.uniform(1.8, 4.0)
        mask = (X - cx) ** 2 + (Y - cy) ** 2 <= rad ** 2
        n_field[mask] = nr + 0.05j

    # Absorbing sponge layer (passive: Im(k^2) >= 0 -> note sign convention!)
    # Convention: (-Lap - k0^2 n^2) u = f. Wait: for passive medium with e^{-iwt} wave exp(ikx),
    # k = k0*(nr + i*ni) with ni >= 0 => k^2 = k0^2 (nr^2 - ni^2 + 2i nr ni) has Im(k^2) >= 0.
    # Then H = -Lap - k^2 has Im(V) = -Im(k^2) <= 0! Flip sign to H = Lap + k^2 so Im(V) >= 0!
    # Check: H = Lap + k0^2 * n^2 = H0 + V where H0 = Lap + k0^2 * n0^2 (Hermitian!), V = k0^2 * (n^2 - n0^2) with Im(V) >= 0!
    sponge_w = 0.12
    dx_b = np.maximum(0.0, np.maximum(sponge_w - X, X - (1.0 - sponge_w))) / sponge_w
    dy_b = np.maximum(0.0, np.maximum(sponge_w - Y, Y - (1.0 - sponge_w))) / sponge_w
    sigma = 4.0 * (dx_b ** 2 + dy_b ** 2)
    n_eff2 = n_field ** 2 + 1j * sigma

    # Choose background k_bg^2 = mean(Re(k0^2 * n_eff2)) (real! so H0 is Hermitian and diagonal in DST!)
    k2_full = (k0 ** 2) * n_eff2
    n02 = float(np.mean(np.real(k2_full)))
    H0_shift = n02
    V = k2_full - H0_shift  # Check Im(V) >= 0 everywhere!
    assert np.all(np.imag(V) >= -1e-12), "Im(V) must be >= 0 for passive medium"

    # Build exact 2D 5-point FD Laplacian (Dirichlet BCs on [0,1]^2)
    # Eigenvalues of 2D FD Lap: lam_{p,q} = -(4/h^2)*(sin^2(p*pi/(2*(N+1))) + sin^2(q*pi/(2*(N+1))))
    e1 = np.ones(N)
    L1 = sp.diags([e1, -2 * e1, e1], [-1, 0, 1], shape=(N, N), format="csc") / (h * h)
    I1 = sp.eye(N, format="csc")
    Lap = sp.kron(L1, I1, format="csc") + sp.kron(I1, L1, format="csc")
    A_sp = (Lap + sp.diags(k2_full.ravel(), 0, format="csc")).tocsc()

    # Point-like Gaussian RHS
    f2d = np.exp(-((X - 0.5) ** 2 + (Y - 0.5) ** 2) / (0.03 ** 2)).astype(np.complex128)
    f = f2d.ravel()
    fnorm = np.linalg.norm(f)

    # Exact oracle: scipy sparse LU
    t0 = time.perf_counter()
    u_exact = spla.spsolve(A_sp, f)
    t_lu = time.perf_counter() - t0
    relres_lu = float(np.linalg.norm(A_sp @ u_exact - f) / fnorm)

    # Fast exact 2D DST-I solver for (Lap + c) using FFT (real-to-real via odd extension OR scipy.fft.dstn!)
    from scipy.fft import dstn, idstn
    idx = np.arange(1, N + 1)
    lam1 = -(4.0 / (h * h)) * np.sin(idx * np.pi / (2.0 * (N + 1))) ** 2
    lam2d = lam1[:, None] + lam1[None, :]
    H0_eig = lam2d + H0_shift  # real eigenvalues of H0

    def solve_H0_plus_shift(rhs_flat, c_shift):
        R = rhs_flat.reshape(N, N)
        # Note: dstn handles complex arrays cleanly in scipy >= 1.4
        coeff = dstn(R, type=1, norm="ortho")
        sol = coeff / (H0_eig + c_shift)
        return idstn(sol, type=1, norm="ortho").ravel()

    # Helper: measure true relres ||A u - f|| / ||f||
    def true_relres(u):
        return float(np.linalg.norm(A_sp @ u - f) / fnorm)

    results = {"N": N, "k0": k0, "max_abs_V": float(np.max(np.abs(V))), "oracle_lu_ms": t_lu * 1000, "oracle_lu_relres": relres_lu, "methods": {}}

    # 1. BiCGSTAB + Jacobi
    M_jac = spla.LinearOperator(A_sp.shape, matvec=lambda x: x / A_sp.diagonal(), dtype=np.complex128)
    it_bi = [0]
    t0 = time.perf_counter()
    u_bi, info_bi = spla.bicgstab(A_sp, f, rtol=1e-9, atol=0.0, maxiter=1000, M=M_jac, callback=lambda _: it_bi.__setitem__(0, it_bi[0] + 1))
    t_bi = time.perf_counter() - t0
    results["methods"]["BiCGSTAB_Jacobi"] = {"ms": t_bi * 1000, "iters": it_bi[0], "info": int(info_bi), "relres": true_relres(u_bi)}
    print(f"  [done] BiCGSTAB_Jacobi: {t_bi*1000:.1f}ms it={it_bi[0]} rr={results['methods']['BiCGSTAB_Jacobi']['relres']:.2e}", flush=True)

    # 2. Tuned Shifted-Laplacian GMRES(30): sweep beta in [0.1..2.0]
    best_sl = None
    for beta in [0.1, 0.25, 0.5, 1.0, 2.0]:
        shift = 1j * beta * (k0 ** 2)
        M_sl = spla.LinearOperator(A_sp.shape, matvec=lambda x, s=shift: solve_H0_plus_shift(x, s), dtype=np.complex128)
        it = [0]
        t0 = time.perf_counter()
        u_sl, info_sl = spla.gmres(A_sp, f, M=M_sl, restart=30, maxiter=60, rtol=1e-9, atol=0.0, callback=lambda _: it.__setitem__(0, it[0] + 1), callback_type="pr_norm")
        t_sl = time.perf_counter() - t0
        rr = true_relres(u_sl)
        print(f"  [sweep] SL beta={beta}: {t_sl*1000:.1f}ms it={it[0]} rr={rr:.2e}", flush=True)
        rec = {"beta": beta, "ms": t_sl * 1000, "iters": it[0], "info": int(info_sl), "relres": rr}
        if best_sl is None or (rr <= 1e-8 and (best_sl["relres"] > 1e-8 or rec["ms"] < best_sl["ms"])):
            best_sl = rec
    # Also try shifted Laplacian using shifted background (H = Lap + (1+i*beta)*k0^2*n0^2) - exact same DST!
    for beta in [0.05, 0.15, 0.3, 0.5, 0.8]:
        shift = 1j * beta * n02
        M_sl = spla.LinearOperator(A_sp.shape, matvec=lambda x, s=shift: solve_H0_plus_shift(x, s), dtype=np.complex128)
        it = [0]
        t0 = time.perf_counter()
        u_sl, info_sl = spla.gmres(A_sp, f, M=M_sl, restart=30, maxiter=60, rtol=1e-9, atol=0.0, callback=lambda _: it.__setitem__(0, it[0] + 1), callback_type="pr_norm")
        t_sl = time.perf_counter() - t0
        rr = true_relres(u_sl)
        print(f"  [sweep] SL beta_n02={beta}: {t_sl*1000:.1f}ms it={it[0]} rr={rr:.2e}", flush=True)
        rec = {"beta_n02": beta, "ms": t_sl * 1000, "iters": it[0], "info": int(info_sl), "relres": rr}
        if rr <= 1e-8 and (best_sl["relres"] > 1e-8 or rec["ms"] < best_sl["ms"]):
            best_sl = rec
    results["methods"]["ShiftedLaplacian_GMRES30_best"] = best_sl

    # 3. Convergent Born Series (CBS, Osnabrugge et al. 2016): eps = max|V| * 1.05
    eps_cbs = float(np.max(np.abs(V))) * 1.05
    V_flat = V.ravel()
    gamma_cbs = (1j * V_flat) / eps_cbs
    inv_Ap_cbs = 1.0 / (H0_eig + 1j * eps_cbs)
    t0 = time.perf_counter()
    u_cbs = np.zeros_like(f)
    it_cbs = 0
    for it_cbs in range(1, 1001):
        r_rhs = f - A_sp @ u_cbs
        if it_cbs % 10 == 0 and np.linalg.norm(r_rhs) / fnorm <= 1e-8:
            break
        u_cbs = u_cbs + gamma_cbs * solve_H0_plus_shift(r_rhs, 1j * eps_cbs)
    t_cbs = time.perf_counter() - t0
    results["methods"]["CBS_fixed_point"] = {"ms": t_cbs * 1000, "iters": it_cbs, "eps": eps_cbs, "relres": true_relres(u_cbs)}
    print(f"  [done] CBS: {t_cbs*1000:.1f}ms it={it_cbs} rr={results['methods']['CBS_fixed_point']['relres']:.2e}", flush=True)

    # 4. Card P1: Scattering Cayley Transform GMRES(30)
    best_cay = None
    eps_grid = [0.05 * np.max(np.abs(V)), 0.1 * np.max(np.abs(V)), 0.2 * np.max(np.abs(V)), 0.4 * np.max(np.abs(V)), 0.7 * np.max(np.abs(V)), 1.0 * np.max(np.abs(V))]
    for eps in eps_grid:
        S0_eig = (H0_eig - 1j * eps) / (H0_eig + 1j * eps)
        R_V = (V_flat - 1j * eps) / (V_flat + 1j * eps)
        inv_Bp = 1.0 / (V_flat + 1j * eps)
        rhs_p = (2j * eps) * solve_H0_plus_shift(f, 1j * eps)
        def matvec_cay(p, s0=S0_eig, rv=R_V):
            q = (rv * p).reshape(N, N)
            sq = idstn(s0 * dstn(q, type=1, norm="ortho"), type=1, norm="ortho").ravel()
            return p - sq
        op_cay = spla.LinearOperator(A_sp.shape, matvec=matvec_cay, dtype=np.complex128)
        it = [0]
        t0 = time.perf_counter()
        p_sol, info_c = spla.gmres(op_cay, rhs_p, restart=30, maxiter=60, rtol=1e-9, atol=0.0, callback=lambda _: it.__setitem__(0, it[0] + 1), callback_type="pr_norm")
        u_cay = p_sol * inv_Bp
        t_cay = time.perf_counter() - t0
        rr = true_relres(u_cay)
        print(f"  [sweep] Cayley eps_ratio={eps/np.max(np.abs(V)):.2f}: {t_cay*1000:.1f}ms it={it[0]} rr={rr:.2e}", flush=True)
        rec = {"eps": float(eps), "eps_ratio": float(eps / np.max(np.abs(V))), "ms": t_cay * 1000, "iters": it[0], "info": int(info_c), "relres": rr}
        if best_cay is None or (rr <= 1e-8 and (best_cay["relres"] > 1e-8 or rec["ms"] < best_cay["ms"])):
            best_cay = rec
    results["methods"]["Cayley_GMRES30_best"] = best_cay

    print("=== P1: Helmholtz 128x128 (high contrast n in [1,4]+0.05i) ===")
    print(f"  Oracle LU      : {results['oracle_lu_ms']:7.2f} ms | relres={results['oracle_lu_relres']:.2e}")
    for k, v in results["methods"].items():
        print(f"  {k:30s}: {v['ms']:7.2f} ms | it={v['iters']:4d} | relres={v['relres']:.2e} | extra={ {kk:vv for kk,vv in v.items() if kk not in ('ms','iters','relres')} }")
    return results

# =============================================================================
# P2: Click Restoration x Coding-Theory Syndrome Lift
# =============================================================================
def bench_p2():
    N = 4096
    B = 1024       # passband DFT bins [0..B-1] (actually low-pass [-B/2..B/2-1])
    K = 16         # clicks
    rng = np.random.default_rng(12345)

    # Bandlimited harmonic chirp (exact support in [0..B-1] -> wait: real or complex? Use complex analytic chirp with bins 0..B-1!)
    t = np.arange(N) / N
    sig = np.exp(2j * np.pi * (40.0 * t + 380.0 * t * t)) + 0.5 * np.exp(2j * np.pi * (120.0 * t + 180.0 * t * t))
    X = np.fft.fft(sig)
    X[B:] = 0.0  # strictly bandlimited to [0..B-1]!
    x_clean = np.fft.ifft(X)
    x_norm = np.linalg.norm(x_clean)

    # Plant K=16 clicks
    locs = np.sort(rng.choice(N, size=K, replace=False))
    amps = rng.uniform(0.8, 3.0, size=K) * np.exp(1j * rng.uniform(0, 2 * np.pi, size=K))
    e_true = np.zeros(N, dtype=np.complex128)
    e_true[locs] = amps

    out = {"N": N, "B": B, "K": K, "regimes": {}}

    for regime in ["noiseless", "noise_m80dB"]:
        y = x_clean + e_true
        if regime == "noise_m80dB":
            noise_std = (x_norm / np.sqrt(N)) * (10.0 ** (-80.0 / 20.0))
            y = y + (rng.normal(0, noise_std / np.sqrt(2), N) + 1j * rng.normal(0, noise_std / np.sqrt(2), N))
        y_err_db = 20.0 * np.log10(np.linalg.norm(y - x_clean) / x_norm)

        # --- Card P2: Syndrome Lift (Hankel + padded FFT root finding + Forney/LS amplitude solve) ---
        def run_syndrome():
            Y = np.fft.fft(y)
            k0 = B  # stopband starts at B, length R = N - B = 3072 >> 2K
            # Use M >= K+1 (e.g. R_used = 2*K for noiseless, or slightly overdetermined 4*K SVD for -80 dB!)
            if regime == "noiseless":
                # Exact K-by-K Hankel H[p,q] = S[p+q], p,q=0..K-1, rhs = -S[K..2K-1]
                S = Y[k0 : k0 + 2 * K]
                H = la.hankel(S[:K], S[K - 1 : 2 * K - 1])
                c = la.solve(H, -S[K : 2 * K])
                # Locator polynomial Lambda(z) = 1 + sum_{j=1}^K c_{K-j} z^j -> check convention!
                # H[p,q] = S[p+q] = sum_m e_m alpha_m^{p+q}. If sum_{q=0}^{K-1} lambda_q S[p+q] + S[p+K] = 0,
                # then P(z) = z^K + sum_{q=0}^{K-1} lambda_q z^q has roots at z = alpha_m = omega_N^{-ell_m}!
                # So evaluating P(omega_N^{-l}) = 0 via FFT(P_padded)[l] finds all click locations l directly!
                poly = np.zeros(N, dtype=np.complex128)
                poly[:K] = c
                poly[K] = 1.0
                vals = np.fft.fft(poly)  # vals[l] = sum_q poly[q] e^{-2pi i q l / N} = P(omega_N^{-l})!
                est_locs = np.argsort(np.abs(vals))[:K]
            else:
                # Overdetermined Hankel + SVD/least-squares for -80 dB robustness
                L = 2 * K
                M_rows = 4 * K
                S = Y[k0 : k0 + M_rows + L]
                H = la.hankel(S[:M_rows], S[M_rows - 1 : M_rows + L - 1])
                # Total-least-squares nullspace via SVD (small 64x32 matrix!)
                _, sv, vh = la.svd(H, full_matrices=False)
                # Note: numpy/scipy SVD returns V^H so H @ vh[K:].conj().T == 0!
                null_vecs = vh[K:, :].conj()  # (L-K) x L
                # Pad each null vector and sum |FFT|^2 (super fast batched FFT)
                poly_pad = np.zeros((null_vecs.shape[0], N), dtype=np.complex128)
                poly_pad[:, :L] = null_vecs
                spec = np.sum(np.abs(np.fft.fft(poly_pad, axis=1)) ** 2, axis=0)
                lmin = (spec <= np.roll(spec, 1)) & (spec <= np.roll(spec, -1))
                cand = np.where(lmin)[0]
                est_locs = cand[np.argsort(spec[cand])[:K]]
            est_locs = np.sort(est_locs)
            # Recover amplitudes via stopband linear system (Vandermonde on K*2 or 4*K bins)
            R_amp = 4 * K
            r_idx = (k0 + np.arange(R_amp))[:, None]
            V = np.exp(-2j * np.pi * r_idx * est_locs[None, :] / N)
            e_hat, *_ = la.lstsq(V, Y[k0 : k0 + R_amp])
            x_hat = y.copy()
            x_hat[est_locs] -= e_hat
            return x_hat

        # Warmup + time
        run_syndrome()
        t0 = time.perf_counter()
        for _ in range(20): x_syn = run_syndrome()
        t_syn = (time.perf_counter() - t0) / 20.0
        err_syn = float(np.linalg.norm(x_syn - x_clean) / x_norm)
        gain_syn = float(y_err_db - 20.0 * np.log10(max(err_syn, 1e-18)))

        # --- Baseline 1: FFT-OMP (greedy support selection on stopband residual) ---
        def run_omp():
            Y = np.fft.fft(y)
            r = np.zeros(N, dtype=np.complex128)
            r[B:] = Y[B:]
            supp = []
            for _ in range(K):
                corr = np.abs(np.fft.ifft(r))
                if supp: corr[supp] = -1.0
                supp.append(int(np.argmax(corr)))
                supp_arr = np.array(supp)
                r_idx = (B + np.arange(N - B))[:, None]
                V = np.exp(-2j * np.pi * r_idx * supp_arr[None, :] / N)
                e_hat, *_ = la.lstsq(V, Y[B:])
                r_stop = Y[B:] - V @ e_hat
                r[B:] = r_stop
            x_hat = y.copy()
            x_hat[supp_arr] -= e_hat
            return x_hat

        run_omp()
        t0 = time.perf_counter()
        for _ in range(5): x_omp = run_omp()
        t_omp = (time.perf_counter() - t0) / 5.0
        err_omp = float(np.linalg.norm(x_omp - x_clean) / x_norm)
        gain_omp = float(y_err_db - 20.0 * np.log10(max(err_omp, 1e-18)))

        # --- Baseline 2: L1-ADMM on stopband projection P_S (e) = P_S (y) ---
        def run_admm():
            Y_stop = np.fft.fft(y)[B:]
            rho = 1.0
            lam = 0.05 if regime == "noiseless" else 0.02
            e = np.zeros(N, dtype=np.complex128)
            z = np.zeros(N, dtype=np.complex128)
            u = np.zeros(N, dtype=np.complex128)
            for _ in range(60):
                # e-step: min 0.5 ||P_S e - Y_stop||^2 + 0.5 rho ||e - z + u||^2
                v = z - u
                Fv = np.fft.fft(v)
                Fv[B:] = (Y_stop + rho * Fv[B:]) / (1.0 + rho)
                e = np.fft.ifft(Fv)
                # z-step: complex soft threshold
                w = e + u
                aw = np.abs(w)
                thr = lam / rho
                z = np.where(aw > thr, w * (1.0 - thr / np.maximum(aw, 1e-30)), 0.0)
                u = u + e - z
            return y - z

        run_admm()
        t0 = time.perf_counter()
        for _ in range(5): x_admm = run_admm()
        t_admm = (time.perf_counter() - t0) / 5.0
        err_admm = float(np.linalg.norm(x_admm - x_clean) / x_norm)
        gain_admm = float(y_err_db - 20.0 * np.log10(max(err_admm, 1e-18)))

        # --- Baseline 3: MAD-median on stopband residual (high-pass) ---
        def run_mad():
            Y = np.fft.fft(y)
            Yh = np.zeros(N, dtype=np.complex128)
            Yh[B:] = Y[B:]
            hp = np.fft.ifft(Yh)
            mag = np.abs(hp)
            med = np.median(mag)
            mad = np.median(np.abs(mag - med)) * 1.4826 + 1e-18
            mask = mag > med + 6.0 * mad
            locs_m = np.where(mask)[0]
            if len(locs_m) == 0: return y.copy()
            r_idx = (B + np.arange(N - B))[:, None]
            V = np.exp(-2j * np.pi * r_idx * locs_m[None, :] / N)
            e_hat, *_ = la.lstsq(V, Y[B:])
            xh = y.copy(); xh[locs_m] -= e_hat
            return xh

        t0 = time.perf_counter()
        for _ in range(10): x_mad = run_mad()
        t_mad = (time.perf_counter() - t0) / 10.0
        err_mad = float(np.linalg.norm(x_mad - x_clean) / x_norm)
        gain_mad = float(y_err_db - 20.0 * np.log10(max(err_mad, 1e-18)))

        out["regimes"][regime] = {
            "SyndromeLift": {"ms": t_syn * 1000, "rel_err": err_syn, "gain_db": gain_syn},
            "FFT_OMP":      {"ms": t_omp * 1000, "rel_err": err_omp, "gain_db": gain_omp},
            "L1_ADMM":      {"ms": t_admm * 1000, "rel_err": err_admm, "gain_db": gain_admm},
            "MAD_median":   {"ms": t_mad * 1000, "rel_err": err_mad, "gain_db": gain_mad},
        }
        print(f"\n=== P2: Click Restoration ({regime}) ===")
        for m, v in out["regimes"][regime].items():
            print(f"  {m:15s}: {v['ms']:7.3f} ms | rel_err={v['rel_err']:.2e} | gain={v['gain_db']:6.2f} dB")
    return out

if __name__ == "__main__":
    res = {"P1": bench_p1(), "P2": bench_p2()}
    p = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\hunt\2026-12-29-wide-hunt\transplant_py_raw.json"
    with open(p, "w") as f:
        json.dump(res, f, indent=2)
    print("\nSaved:", p)
