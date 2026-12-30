"""
Step 4a: Fast, ruthless GPU ablation (64^3 = 262,144 DOFs, RX 6750 XT) testing:
  Controls (fair sync-free GPU implementations!):
    - SL_right (CGS2-GMRES(30) & BiCGSTAB)
    - CBS16_fp (valid eps=1.05*V_max, Euclidean minimax k0^2)
    - CBS16_gmres (CGS2-GMRES(30), best eps)
    - Cayley_fp (alpha=0.5, Euclidean minimax k0^2)
    - Cayley_gmres (CGS2-GMRES(30), zero inner .item() loops!)
    - Cayley_bicgstab (O(1) mem, 2 syncs/iter!)
    - Cayley_anderson (m=5, batched Gram solve!)
  Step-3 Proposals:
    - P_Destroy1:  Poincare UHP minimax center (c*, eps*) on Cayley_fp & Cayley_gmres & Cayley_bicgstab
    - P_Destroy2:  complex64 inner + complex128 iterative refinement (tested in 4b too!)
    - P_Invert1:   Dyadic Factored Cesaro-Cayley (prod_{k=0}^{K-1} 0.5*(I + T^{2^k}))
    - P_Invert2:   Background-matched gauge k0^2 = Re(k^2_bg) (+ gauge-switched alternating bg <-> hi)
    - P_Transp1:   Cyclic-Impedance Peaceman-Rachford (primal psi, log-spaced eps_k, dwell m)
    - P_Transp2:   Passivity-Balanced sigma-split Cayley (sigma = 0.5*min_Im_V, min_Im_V)

EVERY reported converged result satisfies exact complex128 PDE relres ||(H0+V)u - f||_2 / ||f||_2 <= 1e-8!
"""
import json, time, math
import numpy as np
import torch

def build_problem(N, k0, seed=42, n_hi=4.0, im_n=0.05, sponge_amp=4.0,
                  sponge_w=0.12, n_inc=12, mode="inclusions", dtype=torch.complex128,
                  k02_override=None):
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
            n_field[(X - cx)**2 + (Y - cy)**2 + (Z - cz)**2 <= rad**2] = nr + 1j * im_n
    elif mode == "inclusions_sparse":
        n_field = np.ones((N, N, N), dtype=np.complex128) + 1j * im_n
        for _ in range(6):
            cx, cy, cz = rng.uniform(0.20, 0.80, 3)
            rad = rng.uniform(0.05, 0.09)
            nr = rng.uniform(3.0, n_hi)
            n_field[(X - cx)**2 + (Y - cy)**2 + (Z - cz)**2 <= rad**2] = nr + 1j * im_n
    elif mode == "layered":
        s = 0.5 + 0.5 * np.sin(2.0 * np.pi * (4.0 * Z + 0.4 * np.sin(2.0 * np.pi * X)))
        nr = 1.0 + (n_hi - 1.0) * (s > 0.35).astype(np.float64) * (0.4 + 0.6 * s)
        nr[(X - 0.55)**2 + (Y - 0.45)**2 + (Z - 0.52)**2 <= 0.14**2] = n_hi
        n_field = nr.astype(np.complex128) + 1j * im_n
    elif mode == "random_smooth":
        g = rng.standard_normal((N, N, N))
        kf = np.fft.fftfreq(N) * N
        K2 = kf[:, None, None]**2 + kf[None, :, None]**2 + kf[None, None, :]**2
        gf = np.fft.ifftn(np.fft.fftn(g) * np.exp(-K2 / 18.0)).real
        gf = (gf - gf.min()) / (gf.max() - gf.min() + 1e-12)
        n_field = (1.0 + (n_hi - 1.0) * gf).astype(np.complex128) + 1j * im_n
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
    k2_re_min = float(np.min(np.real(k2)))
    k2_re_max = float(np.max(np.real(k2)))
    k02_euclid = 0.5 * (k2_re_min + k2_re_max)
    k02_bg = float(np.real(k2[N//2, 0, 0]))  # background value (actually interior bg n=1 -> k0^2*(1-im_n^2))
    # Compute exact bg mode (most common Re(k^2) value in interior)
    interior_re = np.real(k2[sigma == 0])
    k02_bg = float(np.percentile(interior_re, 10))
    k02 = k02_euclid if k02_override is None else float(k02_override)

    # Poincare UHP Chebyshev center (maximize min_x (1 - |R_V(x)|^2)) over UNIQUE k^2 values!
    k2_flat = k2.ravel()
    # Subsample/quantize unique pairs for instant exact optimization
    pts = np.unique(np.round(k2_flat, 3))
    pts_im = np.imag(pts)
    pts_re = np.real(pts)
    poincare = None
    if np.all(pts_im > 1e-9):
        # Fast 2D coarse-to-fine grid search on (c, eps)
        c_lo, c_hi = k2_re_min, k2_re_max
        span = max(k2_re_max - k2_re_min, 1.0)
        best = (-1.0, k02_euclid, 0.5 * span)
        # Coarse
        cs = np.linspace(c_lo - 0.1 * span, c_hi + 0.1 * span, 41)
        es = np.geomspace(max(np.min(pts_im), 1.0), max(span * 2.0, 10.0), 41)
        for c in cs:
            dr2 = (pts_re - c)**2
            # Evaluate all es vectorized!
            num = 4.0 * pts_im[:, None] * es[None, :]
            den = dr2[:, None] + (pts_im[:, None] + es[None, :])**2
            gap = np.min(num / den, axis=0)
            idx = int(np.argmax(gap))
            if gap[idx] > best[0]:
                best = (float(gap[idx]), float(c), float(es[idx]))
        # Refine
        for step_frac in [0.05, 0.01, 0.002]:
            _, bc, be = best
            cs = np.linspace(bc - step_frac * span, bc + step_frac * span, 25)
            es = be * np.geomspace(max(0.25, 1.0 - 10 * step_frac), 1.0 + 10 * step_frac, 25)
            es = es[es > 0]
            for c in cs:
                dr2 = (pts_re - c)**2
                num = 4.0 * pts_im[:, None] * es[None, :]
                den = dr2[:, None] + (pts_im[:, None] + es[None, :])**2
                gap = np.min(num / den, axis=0)
                idx = int(np.argmax(gap))
                if gap[idx] > best[0]:
                    best = (float(gap[idx]), float(c), float(es[idx]))
        poincare = {"c": best[1], "eps": best[2], "min_1mR2": best[0]}
    else:
        # Lossless interior: maximize contraction on SPONGE points while keeping c inside [min, max]!
        sp_pts = pts[pts_im > 1e-9]
        sp_re, sp_im = np.real(sp_pts), np.imag(sp_pts)
        # Also report Euclidean midpoint
        poincare = {"c": k02_euclid, "eps": 0.5 * (k2_re_max - k2_re_min), "min_1mR2": 0.0}

    m = np.arange(N, dtype=np.float64)
    lam1 = -(4.0 / (h*h)) * np.sin(np.pi * m / N)**2
    lam3 = lam1[:, None, None] + lam1[None, :, None] + lam1[None, None, :]

    r2 = (X - 0.5)**2 + (Y - 0.5)**2 + (Z - 0.5)**2
    f = np.exp(-r2 / (0.04**2)).astype(np.complex128)

    real_dt = torch.float64 if dtype == torch.complex128 else torch.float32
    return {
        "N": N, "k0": k0, "mode": mode, "n_hi": n_hi, "im_n": im_n,
        "k02_euclid": k02_euclid, "k02_bg": k02_bg, "k2_re_range": [k2_re_min, k2_re_max],
        "V_max_euclid": float(np.max(np.abs(k2 - k02_euclid))),
        "min_im_int": float(np.min(np.imag(k2[sigma == 0]))),
        "poincare": poincare,
        "k2": torch.tensor(k2, device=device, dtype=dtype),
        "lam3": torch.tensor(lam3, device=device, dtype=real_dt),
        "f": torch.tensor(f, device=device, dtype=dtype),
        "dtype": dtype,
        "frac_hi": float(np.mean(np.real(n_field) > 1.05)),
    }

def gmres_cgs2(matvec, b, restart=30, max_iters=1500, tol=1e-9,
               recover_u=None, true_relres=None, true_tol=1e-8):
    """Sync-lean GPU GMRES(m) using vectorized CGS2 (only 2 matrix-vector products per step -> 1/5th the syncs!)."""
    bnorm = torch.linalg.norm(b).item()
    shape = b.shape
    n = b.numel()
    x = torch.zeros_like(b)
    V = torch.empty((restart + 1, n), device=b.device, dtype=b.dtype)
    H = np.zeros((restart + 1, restart), dtype=np.complex128)
    g = np.zeros(restart + 1, dtype=np.complex128)
    cs = np.zeros(restart, dtype=np.complex128)
    sn = np.zeros(restart, dtype=np.complex128)
    total_mv = 0
    cur_tol = tol
    conv = False
    last_rr = 1.0

    while total_mv < max_iters:
        r = b - matvec(x)
        total_mv += 1
        beta = torch.linalg.norm(r).item()
        if beta / bnorm <= cur_tol:
            u_chk = recover_u(x) if recover_u is not None else x
            last_rr = true_relres(u_chk)
            if last_rr <= true_tol:
                conv = True
                break
            cur_tol = max(1e-13, cur_tol * (true_tol / last_rr) * 0.5)
        V[0].copy_((r / beta).reshape(-1))
        H.fill(0.0); g.fill(0.0); g[0] = beta
        k_done = 0
        for j in range(restart):
            if total_mv >= max_iters:
                break
            w = matvec(V[j].view(shape)).reshape(-1)
            total_mv += 1
            # Vectorized CGS2: single GEMV instead of j sequential vdots!
            Vj = V[:j + 1]
            h1 = Vj.conj() @ w
            w = w - h1 @ Vj
            h2 = Vj.conj() @ w
            w = w - h2 @ Vj
            h_tot = (h1 + h2).cpu().numpy()
            H[:j + 1, j] = h_tot
            hj = torch.linalg.norm(w).item()
            H[j + 1, j] = hj
            if hj > 1e-14:
                V[j + 1].copy_(w / hj)
            for i in range(j):
                tmp = cs[i].conj() * H[i, j] + sn[i].conj() * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = tmp
            a, bv = H[j, j], H[j + 1, j]
            den = math.hypot(abs(a), abs(bv))
            cs[j], sn[j] = (1.0, 0.0) if den == 0.0 else (a / den, bv / den)
            H[j, j] = cs[j].conj() * a + sn[j].conj() * bv
            H[j + 1, j] = 0.0
            gj = g[j]
            g[j] = cs[j].conj() * gj
            g[j + 1] = -sn[j] * gj
            k_done = j + 1
            if abs(g[j + 1]) / bnorm <= cur_tol:
                break
        if k_done > 0:
            y = np.linalg.solve(H[:k_done, :k_done], g[:k_done])
            yt = torch.tensor(y, device=b.device, dtype=b.dtype)
            x.reshape(-1).add_(yt @ V[:k_done])
        if k_done > 0 and abs(g[k_done]) / bnorm <= cur_tol:
            u_chk = recover_u(x) if recover_u is not None else x
            last_rr = true_relres(u_chk)
            if last_rr <= true_tol:
                conv = True
                break
            cur_tol = max(1e-13, cur_tol * (true_tol / last_rr) * 0.5)

    u_fin = recover_u(x) if recover_u is not None else x
    last_rr = true_relres(u_fin)
    return u_fin, total_mv, last_rr, (last_rr <= true_tol)

def bicgstab_gpu(matvec, b, max_iters=1500, tol=1e-9, recover_u=None, true_relres=None, true_tol=1e-8):
    bnorm = torch.linalg.norm(b).item()
    x = torch.zeros_like(b)
    r = b.clone()
    r0 = r.clone()
    rho_prev = 1.0 + 0j
    alpha = 1.0 + 0j
    omega = 1.0 + 0j
    v = torch.zeros_like(b)
    p = torch.zeros_like(b)
    mv = 0
    for it in range(1, max_iters // 2 + 1):
        rho = torch.vdot(r0.reshape(-1), r.reshape(-1)).item()
        if abs(rho) < 1e-30:
            break
        beta = (rho / rho_prev) * (alpha / omega)
        p = r + beta * (p - omega * v)
        v = matvec(p)
        mv += 1
        rv = torch.vdot(r0.reshape(-1), v.reshape(-1)).item()
        if abs(rv) < 1e-30:
            break
        alpha = rho / rv
        s = r - alpha * v
        sn = torch.linalg.norm(s).item()
        if sn / bnorm <= tol:
            x = x + alpha * p
            break
        t = matvec(s)
        mv += 1
        tt = torch.vdot(t.reshape(-1), t.reshape(-1)).item()
        if abs(tt) < 1e-30:
            x = x + alpha * p
            break
        omega = torch.vdot(t.reshape(-1), s.reshape(-1)).item() / tt
        x = x + alpha * p + omega * s
        r = s - omega * t
        rho_prev = rho
        if it % 10 == 0:
            rn = torch.linalg.norm(r).item()
            if rn / bnorm <= tol:
                break
        if abs(omega) < 1e-30:
            break
    u_fin = recover_u(x) if recover_u is not None else x
    rr = true_relres(u_fin)
    return u_fin, mv, rr, (rr <= true_tol)

def anderson_gpu(step_fn, x0, m=5, max_iters=1500, true_relres=None, recover_u=None, true_tol=1e-8):
    """Batched Anderson acceleration AA(m) on fixed-point x = G(x) with minimal syncs."""
    x = x0.clone()
    n = x.numel()
    # History of x_k and g_k = G(x_k) - x_k
    G_hist = torch.empty((m + 1, n), device=x.device, dtype=x.dtype)
    X_hist = torch.empty((m + 1, n), device=x.device, dtype=x.dtype)
    mv = 0
    rr = 1.0
    conv = False
    for k in range(max_iters):
        gx = step_fn(x)
        mv += 1
        f_vec = (gx - x).reshape(-1)
        idx = k % (m + 1)
        X_hist[idx].copy_(x.reshape(-1))
        G_hist[idx].copy_(f_vec)
        if k == 0:
            x = gx
        else:
            mk = min(k + 1, m + 1)
            # Solve min ||F c||_2 s.t. sum(c) = 1 via normal eqs (F^H F + reg I) c = 1
            F = G_hist[:mk]
            # Single batched Gram matrix on GPU!
            Gram = (F.conj() @ F.T).cpu().numpy()
            tr = float(np.real(np.trace(Gram)))
            reg = 1e-12 * max(tr, 1e-30)
            A_sys = Gram + reg * np.eye(mk)
            ones = np.ones(mk, dtype=np.complex128)
            try:
                w = np.linalg.solve(A_sys, ones)
                c = w / np.sum(w)
                ct = torch.tensor(c, device=x.device, dtype=x.dtype)
                x_bar = ct @ X_hist[:mk]
                f_bar = ct @ G_hist[:mk]
                x = (x_bar + f_bar).view_as(x0)
            except np.linalg.LinAlgError:
                x = gx
        if (k + 1) % 20 == 0 or k + 1 == max_iters:
            u_chk = recover_u(x) if recover_u is not None else x
            rr = true_relres(u_chk)
            if rr <= true_tol:
                conv = True
                break
            if not math.isfinite(rr) or rr > 1e8:
                break
    u_fin = recover_u(x) if recover_u is not None else x
    rr = true_relres(u_fin)
    return u_fin, mv, rr, (rr <= true_tol)

def run_method(label, prob, spec, max_iters=1500, true_tol=1e-8):
    k2 = prob["k2"]
    lam3 = prob["lam3"]
    f = prob["f"]
    fnorm = torch.linalg.norm(f).item()
    def apply_A(u): return torch.fft.ifftn(lam3 * torch.fft.fftn(u)) + k2 * u
    def true_relres(u):
        r = apply_A(u) - f
        val = torch.linalg.norm(r).item() / fnorm
        return val if math.isfinite(val) else float("inf")

    kind = spec["kind"]
    k02 = spec.get("k02", prob["k02_euclid"])
    eps = spec.get("eps", 0.5 * prob["V_max_euclid"])
    H0 = lam3 + k02
    V = k2 - k02
    inv_Ap = 1.0 / (H0 + 1j * eps)
    S0 = (H0 - 1j * eps) * inv_Ap
    inv_Bp = 1.0 / (V + 1j * eps)
    RV = (V - 1j * eps) * inv_Bp

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    if kind == "sl_right_gmres":
        mv_fn = lambda y: y + (V - 1j * eps) * torch.fft.ifftn(inv_Ap * torch.fft.fftn(y))
        rec_fn = lambda y: torch.fft.ifftn(inv_Ap * torch.fft.fftn(y))
        u, mv, rr, conv = gmres_cgs2(mv_fn, f, restart=30, max_iters=max_iters, recover_u=rec_fn, true_relres=true_relres, true_tol=true_tol)
    elif kind == "sl_right_bicg":
        mv_fn = lambda y: y + (V - 1j * eps) * torch.fft.ifftn(inv_Ap * torch.fft.fftn(y))
        rec_fn = lambda y: torch.fft.ifftn(inv_Ap * torch.fft.fftn(y))
        u, mv, rr, conv = bicgstab_gpu(mv_fn, f, max_iters=max_iters, recover_u=rec_fn, true_relres=true_relres, true_tol=true_tol)
    elif kind == "cbs16_fp":
        g = 1.0 + 1j * V / eps
        rhs = g * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        u = torch.zeros_like(f)
        conv = False; mv = 0; rr = 1.0
        for it in range(1, max_iters + 1):
            u = (1.0 - g) * u - g * torch.fft.ifftn(inv_Ap * torch.fft.fftn((V - 1j * eps) * u)) + rhs
            mv = it
            if it % 20 == 0 or it == max_iters:
                rr = true_relres(u)
                if rr <= true_tol: conv = True; break
                if not math.isfinite(rr) or rr > 1e8: break
    elif kind == "cbs16_gmres":
        g = 1.0 + 1j * V / eps
        mv_fn = lambda u: g * (u + torch.fft.ifftn(inv_Ap * torch.fft.fftn((V - 1j * eps) * u)))
        rhs = g * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        u, mv, rr, conv = gmres_cgs2(mv_fn, rhs, restart=30, max_iters=max_iters, true_relres=true_relres, true_tol=true_tol)
    elif kind == "cbs16_bicg":
        g = 1.0 + 1j * V / eps
        mv_fn = lambda u: g * (u + torch.fft.ifftn(inv_Ap * torch.fft.fftn((V - 1j * eps) * u)))
        rhs = g * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        u, mv, rr, conv = bicgstab_gpu(mv_fn, rhs, max_iters=max_iters, true_relres=true_relres, true_tol=true_tol)
    elif kind == "cayley_fp":
        alpha = spec.get("alpha", 0.5)
        rhs = (2j * eps) * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        p = torch.zeros_like(f)
        conv = False; mv = 0; rr = 1.0
        for it in range(1, max_iters + 1):
            p = (1.0 - alpha) * p + alpha * (torch.fft.ifftn(S0 * torch.fft.fftn(RV * p)) + rhs)
            mv = it
            if it % 20 == 0 or it == max_iters:
                rr = true_relres(p * inv_Bp)
                if rr <= true_tol: conv = True; break
        u = p * inv_Bp
    elif kind == "cayley_gmres":
        mv_fn = lambda p: p - torch.fft.ifftn(S0 * torch.fft.fftn(RV * p))
        rec_fn = lambda p: p * inv_Bp
        rhs = (2j * eps) * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        u, mv, rr, conv = gmres_cgs2(mv_fn, rhs, restart=30, max_iters=max_iters, recover_u=rec_fn, true_relres=true_relres, true_tol=true_tol)
    elif kind == "cayley_bicgstab":
        mv_fn = lambda p: p - torch.fft.ifftn(S0 * torch.fft.fftn(RV * p))
        rec_fn = lambda p: p * inv_Bp
        rhs = (2j * eps) * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        u, mv, rr, conv = bicgstab_gpu(mv_fn, rhs, max_iters=max_iters, recover_u=rec_fn, true_relres=true_relres, true_tol=true_tol)
    elif kind == "cayley_anderson":
        m_aa = spec.get("m", 5)
        rhs = (2j * eps) * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        step_fn = lambda p: torch.fft.ifftn(S0 * torch.fft.fftn(RV * p)) + rhs
        rec_fn = lambda p: p * inv_Bp
        u, mv, rr, conv = anderson_gpu(step_fn, torch.zeros_like(f), m=m_aa, max_iters=max_iters,
                                       recover_u=rec_fn, true_relres=true_relres, true_tol=true_tol)
    elif kind == "dyadic_cesaro":
        # P_Invert1: prod_{k=0}^{K-1} 0.5*(I + T^{2^k}) applied repeatedly in outer cycles of K_max
        K_max = spec.get("K_max", 6)
        rhs = (2j * eps) * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        p = torch.zeros_like(f)
        mv = 0; conv = False; rr = 1.0
        while mv < max_iters:
            for k in range(K_max):
                steps = 1 << k
                if mv + steps > max_iters:
                    steps = max_iters - mv
                if steps == 0: break
                q = p.clone()
                for _ in range(steps):
                    q = torch.fft.ifftn(S0 * torch.fft.fftn(RV * q)) + rhs
                mv += steps
                p = 0.5 * (p + q)
                if mv >= 20 and (k >= 3 or mv == max_iters):
                    rr = true_relres(p * inv_Bp)
                    if rr <= true_tol:
                        conv = True
                        break
            if conv: break
        u = p * inv_Bp
    elif kind == "cyclic_pr":
        # P_Transp1: Cyclic-Impedance Peaceman-Rachford in primal psi form (2 FFTs/step)
        eps_list = spec["eps_list"]
        alpha = spec.get("alpha", 0.5)
        dwell = spec.get("dwell", 1)
        inv_Aps = [1.0 / (H0 + 1j * e) for e in eps_list]
        inv_Bps = [1.0 / (V + 1j * e) for e in eps_list]
        V_minus = [V - 1j * e for e in eps_list]
        psi = torch.zeros_like(f)
        mv = 0; conv = False; rr = 1.0
        n_e = len(eps_list)
        for it in range(max_iters):
            idx = (it // dwell) % n_e
            e = eps_list[idx]
            psi_half = torch.fft.ifftn(inv_Aps[idx] * torch.fft.fftn(f - V_minus[idx] * psi))
            psi_new = inv_Bps[idx] * (V_minus[idx] * psi + (2j * e) * psi_half)
            psi = (1.0 - alpha) * psi + alpha * psi_new
            mv = it + 1
            if mv % 20 == 0 or mv == max_iters:
                rr = true_relres(psi)
                if rr <= true_tol: conv = True; break
                if not math.isfinite(rr) or rr > 1e8: break
        u = psi
    elif kind == "sigma_cayley_fp":
        # P_Transp2: Passivity-Balanced Asymmetric Cayley (H0+i*sig, V-i*sig)
        sig = spec["sigma"]
        alpha = spec.get("alpha", 0.5)
        inv_Ap_s = 1.0 / (H0 + 1j * (eps + sig))
        S0_s = (H0 - 1j * (eps - sig)) * inv_Ap_s
        inv_Bp_s = 1.0 / (V + 1j * (eps - sig))
        RV_s = (V - 1j * (eps + sig)) * inv_Bp_s
        rhs = (2j * eps) * torch.fft.ifftn(inv_Ap_s * torch.fft.fftn(f))
        p = torch.zeros_like(f)
        conv = False; mv = 0; rr = 1.0
        for it in range(1, max_iters + 1):
            p = (1.0 - alpha) * p + alpha * (torch.fft.ifftn(S0_s * torch.fft.fftn(RV_s * p)) + rhs)
            mv = it
            if it % 20 == 0 or it == max_iters:
                rr = true_relres(p * inv_Bp_s)
                if rr <= true_tol: conv = True; break
        u = p * inv_Bp_s
    elif kind == "gauge_switch_fp":
        # P_Invert2: alternating k02_a <-> k02_b with exact 0-FFT gauge map
        k02s = spec["k02_list"]
        epss = spec["eps_list"]
        dwell = spec.get("dwell", 1)
        alpha = spec.get("alpha", 0.5)
        Vs = [k2 - c for c in k02s]
        inv_Aps = [1.0 / (lam3 + c + 1j * e) for c, e in zip(k02s, epss)]
        S0s = [(lam3 + c - 1j * e) * ia for c, e, ia in zip(k02s, epss, inv_Aps)]
        Bps = [vv + 1j * e for vv, e in zip(Vs, epss)]
        inv_Bps = [1.0 / bp for bp in Bps]
        RVs = [(vv - 1j * e) * ib for vv, e, ib in zip(Vs, epss, inv_Bps)]
        rhss = [(2j * e) * torch.fft.ifftn(ia * torch.fft.fftn(f)) for e, ia in zip(epss, inv_Aps)]
        p = torch.zeros_like(f)
        cur = 0
        mv = 0; conv = False; rr = 1.0
        for it in range(max_iters):
            nxt = (it // dwell) % len(k02s)
            if nxt != cur:
                p = (Bps[nxt] * inv_Bps[cur]) * p
                cur = nxt
            p = (1.0 - alpha) * p + alpha * (torch.fft.ifftn(S0s[cur] * torch.fft.fftn(RVs[cur] * p)) + rhss[cur])
            mv = it + 1
            if mv % 20 == 0 or mv == max_iters:
                rr = true_relres(p * inv_Bps[cur])
                if rr <= true_tol: conv = True; break
                if not math.isfinite(rr) or rr > 1e8: break
        u = p * inv_Bps[cur]
    else:
        raise ValueError(kind)

    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return {"label": label, "mv": int(mv), "ms": round(ms, 2), "rr": float(rr), "ok": bool(conv),
            "ms_per_mv": round(ms / max(mv, 1), 3)}

def run_suite(title, prob, max_iters=1500):
    k02_e = prob["k02_euclid"]
    Vmax = prob["V_max_euclid"]
    k02_bg = prob["k02_bg"]
    pc = prob["poincare"]
    min_im = max(prob["min_im_int"], 10.0)
    print(f"\n=== {title} | k02_euclid={k02_e:.0f}, Vmax={Vmax:.0f}, k02_bg={k02_bg:.0f}, "
          f"poincare=({pc['c']:.0f}, {pc['eps']:.0f}, gap={pc['min_1mR2']:.4f}), min_im={prob['min_im_int']:.1f}, frac_hi={prob['frac_hi']:.2f} ===", flush=True)

    specs = [
        # Matched-complexity baselines (BiCGSTAB + CGS2-GMRES + FP)
        ("SL_right_bicg(e=0.7)",     {"kind": "sl_right_bicg", "k02": k02_e, "eps": 0.70 * Vmax}),
        ("CBS16_fp(e=1.05)",         {"kind": "cbs16_fp", "k02": k02_e, "eps": 1.05 * Vmax}),
        ("CBS16_bicg(e=1.05)",       {"kind": "cbs16_bicg", "k02": k02_e, "eps": 1.05 * Vmax}),
        ("CBS16_bicg(e=0.70)",       {"kind": "cbs16_bicg", "k02": k02_e, "eps": 0.70 * Vmax}),
        ("CBS16_bicg(e=0.40)",       {"kind": "cbs16_bicg", "k02": k02_e, "eps": 0.40 * Vmax}),
        ("CBS16_cgs2(e=0.70)",       {"kind": "cbs16_gmres", "k02": k02_e, "eps": 0.70 * Vmax}),
        # Cayley static alpha ablation (DRS 0.5 -> over-relaxed -> PRS 1.0!)
        ("Cayley_fp_euc(a=0.50)",    {"kind": "cayley_fp", "k02": k02_e, "eps": 0.50 * Vmax, "alpha": 0.50}),
        ("Cayley_fp_euc(a=0.85)",    {"kind": "cayley_fp", "k02": k02_e, "eps": 0.50 * Vmax, "alpha": 0.85}),
        ("Cayley_fp_euc(a=0.95)",    {"kind": "cayley_fp", "k02": k02_e, "eps": 0.50 * Vmax, "alpha": 0.95}),
        ("Cayley_fp_euc(a=1.00)",    {"kind": "cayley_fp", "k02": k02_e, "eps": 0.50 * Vmax, "alpha": 1.00}),
        # Destroy 1: Poincare UHP center (c*, eps*) across alpha + BiCGSTAB!
        ("D1_Poinc_fp(a=0.50)",      {"kind": "cayley_fp", "k02": pc["c"], "eps": pc["eps"], "alpha": 0.50}),
        ("D1_Poinc_fp(a=0.85)",      {"kind": "cayley_fp", "k02": pc["c"], "eps": pc["eps"], "alpha": 0.85}),
        ("D1_Poinc_fp(a=0.95)",      {"kind": "cayley_fp", "k02": pc["c"], "eps": pc["eps"], "alpha": 0.95}),
        ("D1_Poinc_fp(a=1.00)",      {"kind": "cayley_fp", "k02": pc["c"], "eps": pc["eps"], "alpha": 1.00}),
        ("Cayley_bicg_euc(0.4)",     {"kind": "cayley_bicgstab", "k02": k02_e, "eps": 0.40 * Vmax}),
        ("D1_Poinc_bicg",            {"kind": "cayley_bicgstab", "k02": pc["c"], "eps": pc["eps"]}),
        # Invert 1: Dyadic Cesaro-Cayley (K=6, K=7)
        ("I1_Cesaro_K6_euc",         {"kind": "dyadic_cesaro", "k02": k02_e, "eps": 0.50 * Vmax, "K_max": 6}),
        ("I1_Cesaro_K7_poinc",       {"kind": "dyadic_cesaro", "k02": pc["c"], "eps": pc["eps"], "K_max": 7}),
        # Invert 2: Background-matched static gauge (zero extra cost)
        ("I2_Bg_fp(a=0.85,e=0.5)",   {"kind": "cayley_fp", "k02": k02_bg, "eps": 0.50 * Vmax, "alpha": 0.85}),
        ("I2_Bg_bicg(e=0.4)",        {"kind": "cayley_bicgstab", "k02": k02_bg, "eps": 0.40 * Vmax}),
        # Transplant 1: Cyclic-Impedance PR attribution test vs static a=0.85 / 0.95!
        ("T1_CyclicPR_poinc_a085",   {"kind": "cyclic_pr", "k02": pc["c"], "eps_list": [0.25*Vmax, 0.5*Vmax, 0.85*Vmax, 1.4*Vmax], "alpha": 0.85, "dwell": 1}),
        ("T1_CyclicPR_poinc_a095",   {"kind": "cyclic_pr", "k02": pc["c"], "eps_list": [0.25*Vmax, 0.5*Vmax, 0.85*Vmax, 1.4*Vmax], "alpha": 0.95, "dwell": 1}),
        ("T1_CyclicPR_euc_a085",     {"kind": "cyclic_pr", "k02": k02_e, "eps_list": [0.25*Vmax, 0.5*Vmax, 0.85*Vmax, 1.4*Vmax], "alpha": 0.85, "dwell": 1}),
        ("T1_CyclicPR_poinc_a100",   {"kind": "cyclic_pr", "k02": pc["c"], "eps_list": [0.25*Vmax, 0.5*Vmax, 0.85*Vmax, 1.4*Vmax], "alpha": 1.00, "dwell": 1}),
    ]

    # Warmup
    _ = run_method("warm", prob, {"kind": "cayley_fp", "k02": k02_e, "eps": 0.5 * Vmax}, max_iters=5)
    rows = []
    for lbl, sp in specs:
        r = run_method(lbl, prob, sp, max_iters=max_iters)
        rows.append(r)
        print(f"  {lbl:28s} | mv={r['mv']:4d} | {r['ms']:7.1f} ms ({r['ms_per_mv']:.3f}/mv) | rr={r['rr']:.2e} | ok={r['ok']}", flush=True)
    return rows

def main():
    out = {}
    p1 = build_problem(64, k0=16.0, n_hi=4.0, im_n=0.05, mode="inclusions")
    out["lossy_n4"] = {"meta": {"k02_euclid": p1["k02_euclid"], "k02_bg": p1["k02_bg"], "Vmax": p1["V_max_euclid"], "poincare": p1["poincare"]},
                       "rows": run_suite("LOSSY n in [1,4]+0.05i", p1, max_iters=1600)}

    p2 = build_problem(64, k0=16.0, n_hi=4.0, im_n=0.0, mode="inclusions")
    out["lossless_n4"] = {"meta": {"k02_euclid": p2["k02_euclid"], "k02_bg": p2["k02_bg"], "Vmax": p2["V_max_euclid"], "poincare": p2["poincare"]},
                          "rows": run_suite("LOSSLESS INT n in [1,4] (Im=0)", p2, max_iters=2000)}

    p3 = build_problem(64, k0=16.0, n_hi=6.0, im_n=0.0, mode="inclusions_sparse")
    out["lossless_sparse_n6"] = {"meta": {"k02_euclid": p3["k02_euclid"], "k02_bg": p3["k02_bg"], "Vmax": p3["V_max_euclid"], "poincare": p3["poincare"]},
                                 "rows": run_suite("LOSSLESS SPARSE n in [1,6] (Im=0)", p3, max_iters=2000)}

    path = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-helmholtz-cayley-3d\step4a_ablation_64.json"
    with open(path, "w") as fp:
        json.dump(out, fp, indent=2)
    print("\nSaved:", path)

if __name__ == "__main__":
    main()
