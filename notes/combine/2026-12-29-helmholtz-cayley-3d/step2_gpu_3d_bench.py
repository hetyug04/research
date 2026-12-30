"""
Step 2: 3D Variable-Coefficient FD Helmholtz on AMD Radeon RX 6750 XT (ROCm/HIP).
Fair apples-to-apples comparison at matched FFT count & GPU wall-clock,
checking TRUE unpreconditioned PDE residual ||(H0 + V)u - f||_2 / ||f||_2 <= 1e-8!

Methods tested:
  1. SL-left GMRES(30)           : A_+^{-1} A u = A_+^{-1} f
  2. SL-right GMRES(30)          : A A_+^{-1} y = f, u = A_+^{-1} y
  3. CBS-16 Fixed-Point (TRUE!)  : gamma = 1 + iV/eps, eps = 1.05 * max|V|
  4. CBS-16 GMRES(30) valid      : gamma = 1 + iV/eps, eps = 1.05 * max|V|
  5. CBS-16 GMRES(30) unconstr.  : gamma = 1 + iV/eps, sweeping eps < max|V|
  6. CBS-unit (diag-sim Cayley)  : gamma = 2i*eps / (V + i*eps), left-prec GMRES(30)
  7. Cayley sym (I - S0 R_V)     : GMRES(30), sweeping eps
  8. Cayley Fixed-Point (alpha=0.5): Krasnoselskii-Mann p <- 0.5*(p + S0 R_V p + rhs)
  9. Right-Diag SL (control)     : A B_+^{-1} p = f (no A_+^{-1}!)
"""
import json, time, math
import numpy as np
import torch

def build_problem_gpu(N, k0, seed=42, n_hi=4.0, im_n=0.05, sponge_amp=4.0,
                      sponge_w=0.12, n_inc=12, mode="inclusions", dtype=torch.complex128):
    device = torch.device("cuda")
    h = 1.0 / N
    xs = np.arange(N, dtype=np.float64) * h
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    rng = np.random.default_rng(seed)

    if mode == "inclusions":
        n_field = np.ones((N, N, N), dtype=np.complex128) + 1j * im_n
        for _ in range(n_inc):
            cx, cy, cz = rng.uniform(0.18, 0.82, 3)
            rad = rng.uniform(0.06, 0.12)
            nr = rng.uniform(1.8, n_hi)
            mask = (X - cx)**2 + (Y - cy)**2 + (Z - cz)**2 <= rad**2
            n_field[mask] = nr + 1j * im_n
    elif mode == "random_smooth":
        # Random heterogeneous medium n in [1, n_hi]
        g = rng.standard_normal((N, N, N))
        # Low-pass filter in Fourier space
        kf = np.fft.fftfreq(N) * N
        K2 = kf[:, None, None]**2 + kf[None, :, None]**2 + kf[None, None, :]**2
        gf = np.fft.ifftn(np.fft.fftn(g) * np.exp(-K2 / 18.0)).real
        gf = (gf - gf.min()) / (gf.max() - gf.min() + 1e-12)
        n_field = (1.0 + (n_hi - 1.0) * gf).astype(np.complex128) + 1j * im_n
    elif mode == "layered":
        # Marmousi-like tilted sinusoidal velocity/index layers + high-index lens
        s = 0.5 + 0.5 * np.sin(2.0 * np.pi * (4.0 * Z + 0.4 * np.sin(2.0 * np.pi * X)))
        nr = 1.0 + (n_hi - 1.0) * (s > 0.35).astype(np.float64) * (0.4 + 0.6 * s)
        lens = (X - 0.55)**2 + (Y - 0.45)**2 + (Z - 0.52)**2 <= 0.14**2
        nr[lens] = n_hi
        n_field = nr.astype(np.complex128) + 1j * im_n
    else:
        raise ValueError(mode)

    dx = np.minimum(X, 1.0 - X)
    dy = np.minimum(Y, 1.0 - Y)
    dz = np.minimum(Z, 1.0 - Z)
    sx = np.maximum(0.0, (sponge_w - dx) / sponge_w)
    sy = np.maximum(0.0, (sponge_w - dy) / sponge_w)
    sz = np.maximum(0.0, (sponge_w - dz) / sponge_w)
    sigma = sponge_amp * (sx**2 + sy**2 + sz**2)

    k2 = (k0**2) * (n_field**2 + 1j * sigma)
    # Minimax real background (Osnabrugge 2016 optimal choice)
    k2_re_min = float(np.min(np.real(k2)))
    k2_re_max = float(np.max(np.real(k2)))
    k02 = 0.5 * (k2_re_min + k2_re_max)
    V = k2 - k02

    m = np.arange(N, dtype=np.float64)
    lam1 = -(4.0 / (h*h)) * np.sin(np.pi * m / N)**2
    lam3 = lam1[:, None, None] + lam1[None, :, None] + lam1[None, None, :]
    H0_eig = lam3 + k02

    r2 = (X - 0.5)**2 + (Y - 0.5)**2 + (Z - 0.5)**2
    f = np.exp(-r2 / (0.04**2)).astype(np.complex128)

    real_dt = torch.float64 if dtype == torch.complex128 else torch.float32
    return {
        "N": N, "k0": k0, "k02": k02,
        "V_max": float(np.max(np.abs(V))),
        "k2_re_range": [k2_re_min, k2_re_max],
        "min_im_V_interior": float(np.min(np.imag(V[sigma == 0]))),
        "H0_eig": torch.tensor(H0_eig, device=device, dtype=real_dt),
        "k2": torch.tensor(k2, device=device, dtype=dtype),
        "V": torch.tensor(V, device=device, dtype=dtype),
        "f": torch.tensor(f, device=device, dtype=dtype),
        "lam3": torch.tensor(lam3, device=device, dtype=real_dt),
        "dtype": dtype,
    }

def gmres_restarted(matvec, b, restart=30, max_iters=1500, tol=1e-8,
                    recover_u=None, true_relres=None, true_tol=1e-8,
                    fft_counter=None):
    """
    Clean GPU-native restarted GMRES(m) with modified Gram-Schmidt (2x reorth optional: no, MGS is great).
    Stops when preconditioned relres <= tol (and if true_relres provided, double-checks true relres <= true_tol
    at convergence and lowers tol if needed, so EVERY reported converged solve satisfies true PDE relres <= true_tol!).
    """
    bnorm = torch.linalg.norm(b).item()
    if bnorm == 0.0:
        return torch.zeros_like(b), 0, 0.0, True
    shape = b.shape
    x = torch.zeros_like(b)
    dtype = b.dtype
    device = b.device
    total_mv = 0
    cur_tol = tol
    converged = False
    last_rr = 1.0

    # Pre-allocate Krylov basis flattened
    n = b.numel()
    V = torch.empty((restart + 1, n), device=device, dtype=dtype)
    H = np.zeros((restart + 1, restart), dtype=np.complex128)
    g = np.zeros(restart + 1, dtype=np.complex128)
    cs = np.zeros(restart, dtype=np.complex128)
    sn = np.zeros(restart, dtype=np.complex128)

    while total_mv < max_iters:
        r = b - matvec(x)
        total_mv += 1
        beta = torch.linalg.norm(r).item()
        rel = beta / bnorm
        if rel <= cur_tol:
            if true_relres is not None:
                u_chk = recover_u(x) if recover_u is not None else x
                trr = true_relres(u_chk)
                last_rr = trr
                if trr <= true_tol:
                    converged = True
                    break
                cur_tol = max(1e-13, cur_tol * (true_tol / trr) * 0.5)
            else:
                converged = True
                last_rr = rel
                break

        V[0].copy_((r / beta).reshape(-1))
        H.fill(0.0)
        g.fill(0.0)
        g[0] = beta
        k_done = 0

        for j in range(restart):
            if total_mv >= max_iters:
                break
            w = matvec(V[j].view(shape)).reshape(-1)
            total_mv += 1
            # Modified Gram-Schmidt
            for i in range(j + 1):
                hij = torch.vdot(V[i], w).item()
                H[i, j] = hij
                w.add_(V[i], alpha=-hij)
            hj = torch.linalg.norm(w).item()
            H[j + 1, j] = hj
            if hj > 1e-14:
                V[j + 1].copy_(w / hj)

            # Apply previous Givens rotations
            for i in range(j):
                tmp = cs[i].conj() * H[i, j] + sn[i].conj() * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = tmp
            a, b_val = H[j, j], H[j + 1, j]
            denom = math.hypot(abs(a), abs(b_val))
            if denom == 0.0:
                cs[j], sn[j] = 1.0, 0.0
            else:
                cs[j] = a / denom
                sn[j] = b_val / denom
            H[j, j] = cs[j].conj() * a + sn[j].conj() * b_val
            H[j + 1, j] = 0.0
            g_j = g[j]
            g[j] = cs[j].conj() * g_j
            g[j + 1] = -sn[j] * g_j

            k_done = j + 1
            if abs(g[j + 1]) / bnorm <= cur_tol:
                break

        if k_done > 0:
            y = np.linalg.solve(H[:k_done, :k_done], g[:k_done])
            y_t = torch.tensor(y, device=device, dtype=dtype)
            # x += y @ V[:k_done]
            x_flat = x.reshape(-1)
            x_flat.add_(y_t @ V[:k_done])

        if k_done > 0 and abs(g[k_done]) / bnorm <= cur_tol:
            if true_relres is not None:
                u_chk = recover_u(x) if recover_u is not None else x
                trr = true_relres(u_chk)
                last_rr = trr
                if trr <= true_tol:
                    converged = True
                    break
                cur_tol = max(1e-13, cur_tol * (true_tol / trr) * 0.5)
            else:
                converged = True
                last_rr = abs(g[k_done]) / bnorm
                break

    u_final = recover_u(x) if recover_u is not None else x
    if true_relres is not None:
        last_rr = true_relres(u_final)
        converged = last_rr <= true_tol
    return u_final, total_mv, last_rr, converged

def run_solver(name, prob, eps, restart=30, max_iters=1500, true_tol=1e-8):
    H0 = prob["H0_eig"]
    k2 = prob["k2"]
    V = prob["V"]
    f = prob["f"]
    lam3 = prob["lam3"]
    fnorm = torch.linalg.norm(f).item()
    inv_Ap = 1.0 / (H0 + 1j * eps)
    S0 = (H0 - 1j * eps) * inv_Ap
    Bp = V + 1j * eps
    inv_Bp = 1.0 / Bp
    RV = (V - 1j * eps) * inv_Bp
    gamma_osn = 1.0 + 1j * V / eps
    gamma_unit = (2j * eps) * inv_Bp

    def apply_A(u):
        return torch.fft.ifftn(lam3 * torch.fft.fftn(u)) + k2 * u

    def true_relres(u):
        return (torch.linalg.norm(apply_A(u) - f).item()) / fnorm

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    if name == "SL_left":
        def mv(u):
            # A_+^{-1} (H0 + V) u = u + A_+^{-1} ((V - i*eps) u)  [2 FFTs!]
            return u + torch.fft.ifftn(inv_Ap * torch.fft.fftn((V - 1j * eps) * u))
        rhs = torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        u, mv_cnt, rr, conv = gmres_restarted(mv, rhs, restart=restart, max_iters=max_iters,
                                              tol=1e-9, true_relres=true_relres, true_tol=true_tol)
        ffts = mv_cnt * 2 + 2
    elif name == "SL_right":
        def mv(y):
            # (H0 + V) A_+^{-1} y = y + (V - i*eps) A_+^{-1} y  [2 FFTs!]
            return y + (V - 1j * eps) * torch.fft.ifftn(inv_Ap * torch.fft.fftn(y))
        def rec(y):
            return torch.fft.ifftn(inv_Ap * torch.fft.fftn(y))
        u, mv_cnt, rr, conv = gmres_restarted(mv, f, restart=restart, max_iters=max_iters,
                                              tol=1e-9, recover_u=rec, true_relres=true_relres, true_tol=true_tol)
        ffts = mv_cnt * 2 + 2
    elif name == "RightDiag_SL":
        # Control: A B_+^{-1} p = f (NO A_+^{-1}, full 2-FFT A)
        def mv(p):
            return apply_A(p * inv_Bp)
        def rec(p):
            return p * inv_Bp
        u, mv_cnt, rr, conv = gmres_restarted(mv, f, restart=restart, max_iters=max_iters,
                                              tol=1e-9, recover_u=rec, true_relres=true_relres, true_tol=true_tol)
        ffts = mv_cnt * 2
    elif name == "CBS16_fp":
        # TRUE Osnabrugge (2016) fixed point: u_{k+1} = M u_k + gamma G f
        # Wait: M u = (1 - gamma)*u - gamma * A_+^{-1}((V - i*eps)*u)  [2 FFTs/iter!]
        # Check: u - M u = gamma*(u + A_+^{-1}((V-i*eps)u)) = gamma*A_+^{-1}*A*u!
        rhs = gamma_osn * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        u = torch.zeros_like(f)
        conv = False
        mv_cnt = 0
        rr = 1.0
        for it in range(1, max_iters + 1):
            u = (1.0 - gamma_osn) * u - gamma_osn * torch.fft.ifftn(inv_Ap * torch.fft.fftn((V - 1j * eps) * u)) + rhs
            mv_cnt = it
            if it % 20 == 0 or it == max_iters:
                if not torch.isfinite(u.reshape(-1)[0]):
                    rr = float("inf")
                    break
                rr = true_relres(u)
                if rr <= true_tol:
                    conv = True
                    break
        ffts = mv_cnt * 2 + 2
    elif name == "CBS16_gmres":
        def mv(u):
            # (I - M_osn) u = gamma_osn * (u + A_+^{-1}((V - i*eps) u))  [2 FFTs!]
            return gamma_osn * (u + torch.fft.ifftn(inv_Ap * torch.fft.fftn((V - 1j * eps) * u)))
        rhs = gamma_osn * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        u, mv_cnt, rr, conv = gmres_restarted(mv, rhs, restart=restart, max_iters=max_iters,
                                              tol=1e-9, true_relres=true_relres, true_tol=true_tol)
        ffts = mv_cnt * 2 + 2
    elif name == "CBS_unit_gmres":
        # Left-preconditioned diagonal-similarity twin of Cayley!
        # (I - M_unit) u = gamma_unit * (u + A_+^{-1}((V - i*eps) u))  [2 FFTs!]
        def mv(u):
            return gamma_unit * (u + torch.fft.ifftn(inv_Ap * torch.fft.fftn((V - 1j * eps) * u)))
        rhs = gamma_unit * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        u, mv_cnt, rr, conv = gmres_restarted(mv, rhs, restart=restart, max_iters=max_iters,
                                              tol=1e-9, true_relres=true_relres, true_tol=true_tol)
        ffts = mv_cnt * 2 + 2
    elif name == "Cayley_gmres":
        # Symmetric (I - S0 R_V) p = 2i*eps * A_+^{-1} f, u = B_+^{-1} p  [2 FFTs!]
        def mv(p):
            return p - torch.fft.ifftn(S0 * torch.fft.fftn(RV * p))
        def rec(p):
            return p * inv_Bp
        rhs = (2j * eps) * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        u, mv_cnt, rr, conv = gmres_restarted(mv, rhs, restart=restart, max_iters=max_iters,
                                              tol=1e-9, recover_u=rec, true_relres=true_relres, true_tol=true_tol)
        ffts = mv_cnt * 2 + 2
    elif name == "Cayley_fp":
        # Unconditional Krasnoselskii-Mann fixed point (alpha=0.5): p <- 0.5*(p + S0 R_V p + rhs)
        rhs = (2j * eps) * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        p = torch.zeros_like(f)
        conv = False
        mv_cnt = 0
        rr = 1.0
        for it in range(1, max_iters + 1):
            p = 0.5 * (p + torch.fft.ifftn(S0 * torch.fft.fftn(RV * p)) + rhs)
            mv_cnt = it
            if it % 20 == 0 or it == max_iters:
                rr = true_relres(p * inv_Bp)
                if rr <= true_tol:
                    conv = True
                    break
        u = p * inv_Bp
        ffts = mv_cnt * 2 + 2
    else:
        raise ValueError(name)

    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "method": name, "eps_ratio": float(eps / prob["V_max"]), "eps": float(eps),
        "mv": int(mv_cnt), "ffts": int(ffts), "ms": float(ms),
        "true_relres": float(rr), "converged": bool(conv),
    }

def bench_fft_rates():
    rates = {}
    for N in [64, 128]:
        for dt_name, dt in [("complex64", torch.complex64), ("complex128", torch.complex128)]:
            x = torch.randn((N, N, N), device="cuda", dtype=dt)
            for _ in range(5):
                y = torch.fft.ifftn(torch.fft.fftn(x))
            torch.cuda.synchronize()
            reps = 30 if N == 64 else 10
            t0 = time.perf_counter()
            for _ in range(reps):
                y = torch.fft.ifftn(torch.fft.fftn(x))
            torch.cuda.synchronize()
            ms_pair = (time.perf_counter() - t0) * 1000.0 / reps
            rates[f"{N}_{dt_name}"] = round(ms_pair, 3)
    return rates

def main():
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    rates = bench_fft_rates()
    print("3D FFT+IFFT pair latency (ms):", rates, flush=True)

    # Step 2 baseline suite on 64^3 high-contrast inclusions (n in [1, 4] + 0.05i, k0=16)
    N = 64
    k0 = 16.0
    prob = build_problem_gpu(N, k0=k0, n_hi=4.0, im_n=0.05, sponge_amp=4.0, dtype=torch.complex128)
    print(f"\n=== Step 2: 3D Helmholtz {N}^3 ({N**3} DOFs), k0={k0}, n in [1,4]+0.05i, "
          f"max|V|={prob['V_max']:.1f}, min Im(V_int)={prob['min_im_V_interior']:.1f} ===", flush=True)

    # Warmup
    _ = run_solver("Cayley_gmres", prob, 0.5 * prob["V_max"], max_iters=10)

    eps_ratios = [0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.05, 1.5, 2.5]
    results = {"fft_rates_ms": rates, "config": {"N": N, "k0": k0, "n_hi": 4.0, "im_n": 0.05, "V_max": prob["V_max"]}, "runs": []}

    # 1. SL-left & SL-right sweep
    for meth in ["SL_left", "SL_right"]:
        for er in eps_ratios:
            r = run_solver(meth, prob, er * prob["V_max"], max_iters=1200)
            results["runs"].append(r)
            print(f"  {meth:15s} er={er:4.2f} | mv={r['mv']:4d} | {r['ms']:7.1f} ms | rr={r['true_relres']:.2e} | ok={r['converged']}", flush=True)

    # 2. CBS-16 fixed-point (valid eps=1.05*V_max)
    for er in [0.5, 1.05, 1.5]:
        r = run_solver("CBS16_fp", prob, er * prob["V_max"], max_iters=1500)
        results["runs"].append(r)
        print(f"  {'CBS16_fp':15s} er={er:4.2f} | mv={r['mv']:4d} | {r['ms']:7.1f} ms | rr={r['true_relres']:.2e} | ok={r['converged']}", flush=True)

    # 3. CBS-16 GMRES(30) (both unconstrained AND valid!)
    for er in eps_ratios:
        r = run_solver("CBS16_gmres", prob, er * prob["V_max"], max_iters=1200)
        results["runs"].append(r)
        print(f"  {'CBS16_gmres':15s} er={er:4.2f} | mv={r['mv']:4d} | {r['ms']:7.1f} ms | rr={r['true_relres']:.2e} | ok={r['converged']}", flush=True)

    # 4. CBS-unit GMRES(30) (diagonal-similarity twin of Cayley)
    for er in eps_ratios:
        r = run_solver("CBS_unit_gmres", prob, er * prob["V_max"], max_iters=1200)
        results["runs"].append(r)
        print(f"  {'CBS_unit_gmres':15s} er={er:4.2f} | mv={r['mv']:4d} | {r['ms']:7.1f} ms | rr={r['true_relres']:.2e} | ok={r['converged']}", flush=True)

    # 5. Cayley GMRES(30)
    for er in eps_ratios:
        r = run_solver("Cayley_gmres", prob, er * prob["V_max"], max_iters=1200)
        results["runs"].append(r)
        print(f"  {'Cayley_gmres':15s} er={er:4.2f} | mv={r['mv']:4d} | {r['ms']:7.1f} ms | rr={r['true_relres']:.2e} | ok={r['converged']}", flush=True)

    # 6. Cayley Fixed-Point (alpha=0.5) & RightDiag_SL control
    for er in [0.2, 0.5, 1.05]:
        r = run_solver("Cayley_fp", prob, er * prob["V_max"], max_iters=1500)
        results["runs"].append(r)
        print(f"  {'Cayley_fp':15s} er={er:4.2f} | mv={r['mv']:4d} | {r['ms']:7.1f} ms | rr={r['true_relres']:.2e} | ok={r['converged']}", flush=True)
    r = run_solver("RightDiag_SL", prob, 0.35 * prob["V_max"], max_iters=1200)
    results["runs"].append(r)
    print(f"  {'RightDiag_SL':15s} er=0.35 | mv={r['mv']:4d} | {r['ms']:7.1f} ms | rr={r['true_relres']:.2e} | ok={r['converged']}", flush=True)

    # Summary: best per method
    print("\n=== STEP 2 BEST PER METHOD (64^3, n in [1,4]+0.05i, true PDE relres <= 1e-8) ===")
    for meth in ["SL_left", "SL_right", "CBS16_fp", "CBS16_gmres", "CBS_unit_gmres", "Cayley_gmres", "Cayley_fp", "RightDiag_SL"]:
        sub = [r for r in results["runs"] if r["method"] == meth and r["converged"]]
        if sub:
            b = min(sub, key=lambda x: x["ms"])
            print(f"  {meth:15s}: BEST er={b['eps_ratio']:.2f} | mv={b['mv']:4d} | ffts={b['ffts']:4d} | {b['ms']:7.1f} ms | rr={b['true_relres']:.2e}")
        else:
            sub_all = [r for r in results["runs"] if r["method"] == meth]
            b = min(sub_all, key=lambda x: x["true_relres"])
            print(f"  {meth:15s}: FAILED (best er={b['eps_ratio']:.2f}, mv={b['mv']}, rr={b['true_relres']:.2e})")

    p = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-helmholtz-cayley-3d\step2_64_baseline.json"
    with open(p, "w") as fp:
        json.dump(results, fp, indent=2)
    print("Saved:", p)

if __name__ == "__main__":
    main()
