"""
Step 4b: Full stress-test & 128^3 (2.1M DOF) showcase on RX 6750 XT.
  1. Clean attribution of I1_Cesaro (K=5,6,7,8 vs Cayley_fp a=0.5,0.85) at MATCHED eps
     on strictly lossless interior n in [1,4] (Im=0).
  2. Multi-seed spread (3 seeds) + Marmousi-like layered + random_smooth + extreme n in [1,6]
     (both lossy and strictly lossless interior!).
  3. Wavenumber scaling (k0 = 8, 12, 16, 24 at fixed PPW = 4*k0 -> N = 32, 48, 64, 96).
  4. Mixed-precision complex64 inner + complex128 iterative refinement verified to
     EXACT complex128 PDE relres ||(H0+V)u - f||_2 / ||f||_2 <= 1e-8 on 64^3 AND 128^3 (2,097,152 DOFs)!
  5. Explicit break-point probe: lossless n in [1,6] & ultra-weak sponge (amp=0.5).
"""
import json, time, math
import numpy as np
import torch

from step4a_ablation_64 import build_problem, bicgstab_gpu

def run_fast(prob, kind, k02, eps, max_iters=3000, true_tol=1e-8, alpha=0.95, K_max=7,
             check_every=20, apply_A_fp64=None, f_fp64=None, fnorm_fp64=None):
    """Unified fast GPU runner (works in both complex128 and complex64)."""
    k2 = prob["k2"]
    lam3 = prob["lam3"]
    f = prob["f"]
    fnorm = torch.linalg.norm(f).item()
    H0 = lam3 + k02
    V = k2 - k02
    inv_Ap = 1.0 / (H0 + 1j * eps)
    S0 = (H0 - 1j * eps) * inv_Ap
    inv_Bp = 1.0 / (V + 1j * eps)
    RV = (V - 1j * eps) * inv_Bp

    def apply_A(u): return torch.fft.ifftn(lam3 * torch.fft.fftn(u)) + k2 * u
    def trr(u):
        val = torch.linalg.norm(apply_A(u) - f).item() / fnorm
        return val if math.isfinite(val) else float("inf")

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    if kind == "sl_right_bicg":
        mv_fn = lambda y: y + (V - 1j * eps) * torch.fft.ifftn(inv_Ap * torch.fft.fftn(y))
        rec_fn = lambda y: torch.fft.ifftn(inv_Ap * torch.fft.fftn(y))
        u, mv, rr, conv = bicgstab_gpu(mv_fn, f, max_iters=max_iters, tol=min(1e-9, true_tol*0.3),
                                       recover_u=rec_fn, true_relres=trr, true_tol=true_tol)
    elif kind == "cbs16_fp":
        g = 1.0 + 1j * V / eps
        rhs = g * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        u = torch.zeros_like(f)
        mv = 0; conv = False; rr = 1.0
        for it in range(1, max_iters + 1):
            u = (1.0 - g) * u - g * torch.fft.ifftn(inv_Ap * torch.fft.fftn((V - 1j * eps) * u)) + rhs
            mv = it
            if it % check_every == 0 or it == max_iters:
                rr = trr(u)
                if rr <= true_tol: conv = True; break
                if not math.isfinite(rr) or rr > 1e8: break
    elif kind == "cbs16_bicg":
        g = 1.0 + 1j * V / eps
        mv_fn = lambda u: g * (u + torch.fft.ifftn(inv_Ap * torch.fft.fftn((V - 1j * eps) * u)))
        rhs = g * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        u, mv, rr, conv = bicgstab_gpu(mv_fn, rhs, max_iters=max_iters, tol=min(1e-9, true_tol*0.3),
                                       true_relres=trr, true_tol=true_tol)
    elif kind == "cayley_fp":
        rhs = (2j * eps) * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        p = torch.zeros_like(f)
        mv = 0; conv = False; rr = 1.0
        for it in range(1, max_iters + 1):
            p = (1.0 - alpha) * p + alpha * (torch.fft.ifftn(S0 * torch.fft.fftn(RV * p)) + rhs)
            mv = it
            if it % check_every == 0 or it == max_iters:
                rr = trr(p * inv_Bp)
                if rr <= true_tol: conv = True; break
        u = p * inv_Bp
    elif kind == "cayley_bicg":
        mv_fn = lambda p: p - torch.fft.ifftn(S0 * torch.fft.fftn(RV * p))
        rec_fn = lambda p: p * inv_Bp
        rhs = (2j * eps) * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        u, mv, rr, conv = bicgstab_gpu(mv_fn, rhs, max_iters=max_iters, tol=min(1e-9, true_tol*0.3),
                                       recover_u=rec_fn, true_relres=trr, true_tol=true_tol)
    elif kind == "dyadic_cesaro":
        rhs = (2j * eps) * torch.fft.ifftn(inv_Ap * torch.fft.fftn(f))
        p = torch.zeros_like(f)
        mv = 0; conv = False; rr = 1.0
        while mv < max_iters:
            for k in range(K_max):
                steps = min(1 << k, max_iters - mv)
                if steps == 0: break
                q = p.clone()
                for _ in range(steps):
                    q = torch.fft.ifftn(S0 * torch.fft.fftn(RV * q)) + rhs
                mv += steps
                p = 0.5 * (p + q)
                if mv >= 20 and (k >= 3 or mv == max_iters):
                    rr = trr(p * inv_Bp)
                    if rr <= true_tol:
                        conv = True
                        break
            if conv: break
        u = p * inv_Bp
    else:
        raise ValueError(kind)

    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return u, {"mv": int(mv), "ms": round(ms, 2), "rr": float(rr), "ok": bool(conv)}

def run_mixed_precision(prob64, prob32, kind, k02, eps, max_iters=4000,
                        inner_tol=1e-4, true_tol=1e-8, max_outer=4, **kw):
    """
    Wilkinson/Higham mixed-precision iterative refinement:
      - Solve defect equation in complex64 (2.0-2.65x faster FFT on RX 6750 XT!)
      - Compute exact residual & accumulate u in complex128!
      - Verify EXACT complex128 PDE residual <= 1e-8!
    """
    lam3_64, k2_64, f64 = prob64["lam3"], prob64["k2"], prob64["f"]
    fnorm = torch.linalg.norm(f64).item()
    def apply_A64(x): return torch.fft.ifftn(lam3_64 * torch.fft.fftn(x)) + k2_64 * x

    u = torch.zeros_like(f64)
    total_mv = 0
    outer = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    rr = 1.0
    for outer in range(1, max_outer + 1):
        r64 = f64 - apply_A64(u)
        rnorm = torch.linalg.norm(r64).item()
        rr = rnorm / fnorm
        if rr <= true_tol:
            break
        # Scale RHS to unit norm for optimal float32 dynamic range
        prob32_rhs = dict(prob32)
        prob32_rhs["f"] = (r64 / rnorm).to(torch.complex64)
        rem = max_iters - total_mv
        if rem <= 0:
            break
        du32, info = run_fast(prob32_rhs, kind, k02, eps, max_iters=rem,
                              true_tol=inner_tol, **kw)
        total_mv += info["mv"]
        if not math.isfinite(info["rr"]) or info["rr"] > 1e6:
            rr = float("inf")
            break
        u = u + du32.to(torch.complex128) * rnorm
        rr = torch.linalg.norm(f64 - apply_A64(u)).item() / fnorm
        if rr <= true_tol:
            break
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return {"mv": int(total_mv), "outer": int(outer), "ms": round(ms, 2),
            "rr": float(rr), "ok": bool(rr <= true_tol)}

def main():
    out = {}

    # 1. Clean attribution of I1_Cesaro on LOSSLESS n in [1,4] (matched eps = 0.45*Vmax!)
    print("=== 1. Attribution: I1_Cesaro vs Cayley_fp (MATCHED eps=0.45*Vmax, lossless n in [1,4]) ===", flush=True)
    p_ll = build_problem(64, k0=16.0, n_hi=4.0, im_n=0.0, mode="inclusions")
    k02_e, Vmax = p_ll["k02_euclid"], p_ll["V_max_euclid"]
    eps_m = 0.45 * Vmax
    att = []
    for lbl, kind, kw in [
        ("Cayley_fp(a=0.50)",   "cayley_fp",     {"alpha": 0.50}),
        ("Cayley_fp(a=0.85)",   "cayley_fp",     {"alpha": 0.85}),
        ("I1_Cesaro(K=5)",      "dyadic_cesaro", {"K_max": 5}),
        ("I1_Cesaro(K=6)",      "dyadic_cesaro", {"K_max": 6}),
        ("I1_Cesaro(K=7)",      "dyadic_cesaro", {"K_max": 7}),
        ("I1_Cesaro(K=8)",      "dyadic_cesaro", {"K_max": 8}),
        ("Cayley_bicg",         "cayley_bicg",   {}),
    ]:
        _, r = run_fast(p_ll, kind, k02_e, eps_m, max_iters=3000, **kw)
        r["label"] = lbl; att.append(r)
        print(f"  {lbl:22s} | mv={r['mv']:4d} | {r['ms']:7.1f} ms | rr={r['rr']:.2e} | ok={r['ok']}", flush=True)
    out["cesaro_attribution"] = att

    # 2. Multi-seed spread (3 seeds, 64^3 lossy n in [1,4]+0.05i) + complex64+fp64 ref on seed 42
    print("\n=== 2. Multi-seed Spread (64^3 lossy n in [1,4]+0.05i, 3 seeds) ===", flush=True)
    ms_out = []
    for seed in [42, 43, 44]:
        p = build_problem(64, k0=16.0, seed=seed, n_hi=4.0, im_n=0.05, mode="inclusions")
        k02_e, Vmax, pc = p["k02_euclid"], p["V_max_euclid"], p["poincare"]
        row = {"seed": seed, "poincare": pc}
        for lbl, kind, c, e, kw in [
            ("SL_right_bicg",    "sl_right_bicg", k02_e, 0.70*Vmax, {}),
            ("CBS16_fp",         "cbs16_fp",      k02_e, 1.05*Vmax, {}),
            ("CBS16_bicg",       "cbs16_bicg",    k02_e, 1.05*Vmax, {}),
            ("Cayley_fp_euc05",  "cayley_fp",     k02_e, 0.50*Vmax, {"alpha": 0.50}),
            ("D1_Poinc_fp095",   "cayley_fp",     pc["c"], pc["eps"], {"alpha": 0.95}),
            ("Cayley_bicg",      "cayley_bicg",   pc["c"], pc["eps"], {}),
        ]:
            _, r = run_fast(p, kind, c, e, max_iters=2500, **kw)
            row[lbl] = r
        ms_out.append(row)
        print(f"  seed={seed} | SL={row['SL_right_bicg']['mv']}({row['SL_right_bicg']['ms']:.0f}ms) | "
              f"CBSfp={row['CBS16_fp']['mv']}({row['CBS16_fp']['ms']:.0f}ms) | "
              f"CBSbi={row['CBS16_bicg']['mv']}({row['CBS16_bicg']['ms']:.0f}ms) | "
              f"Cay05={row['Cayley_fp_euc05']['mv']}({row['Cayley_fp_euc05']['ms']:.0f}ms) | "
              f"Poinc95={row['D1_Poinc_fp095']['mv']}({row['D1_Poinc_fp095']['ms']:.0f}ms) | "
              f"CayBi={row['Cayley_bicg']['mv']}({row['Cayley_bicg']['ms']:.0f}ms)", flush=True)
    out["multiseed_lossy_n4"] = ms_out

    # 3. Hardest 64^3 Media: layered Marmousi-like, random_smooth, extreme n in [1,6], weak sponge
    print("\n=== 3. Hardest 64^3 Regimes (max_iters=4000, true PDE relres <= 1e-8) ===", flush=True)
    hard_configs = [
        ("layered_n4_lossy",     dict(N=64, k0=16.0, n_hi=4.0, im_n=0.05, mode="layered")),
        ("layered_n4_lossless",  dict(N=64, k0=16.0, n_hi=4.0, im_n=0.0,  mode="layered")),
        ("randsm_n4_lossless",   dict(N=64, k0=16.0, n_hi=4.0, im_n=0.0,  mode="random_smooth")),
        ("inc_n6_lossy",         dict(N=64, k0=16.0, n_hi=6.0, im_n=0.05, mode="inclusions")),
        ("inc_n6_lossless",      dict(N=64, k0=16.0, n_hi=6.0, im_n=0.0,  mode="inclusions")),
        ("inc_n4_weaksp_ll",     dict(N=64, k0=16.0, n_hi=4.0, im_n=0.0,  mode="inclusions", sponge_amp=0.5)),
    ]
    hard_out = {}
    for name, cfg in hard_configs:
        p = build_problem(**cfg)
        k02_e, Vmax, pc = p["k02_euclid"], p["V_max_euclid"], p["poincare"]
        is_ll = (cfg["im_n"] == 0.0)
        print(f"  -- {name} (Vmax={Vmax:.0f}, poinc=({pc['c']:.0f},{pc['eps']:.0f})) --", flush=True)
        rows = {}
        cands = [
            ("SL_right_bicg",  "sl_right_bicg", k02_e, 0.70*Vmax, {}),
            ("CBS16_fp",       "cbs16_fp",      k02_e, 1.05*Vmax, {}),
            ("CBS16_bicg",     "cbs16_bicg",    k02_e, 1.05*Vmax, {}),
            ("Cayley_fp05",    "cayley_fp",     k02_e, 0.50*Vmax, {"alpha": 0.50}),
            ("D1_Poinc_fp095", "cayley_fp",     pc["c"], pc["eps"], {"alpha": 0.95}),
            ("I1_Cesaro_K7",   "dyadic_cesaro", pc["c"], pc["eps"], {"K_max": 7}),
            ("I1_Cesaro_K8",   "dyadic_cesaro", pc["c"], pc["eps"], {"K_max": 8}),
            ("Cayley_bicg",    "cayley_bicg",   k02_e, 0.40*Vmax, {}),
        ]
        for lbl, kind, c, e, kw in cands:
            _, r = run_fast(p, kind, c, e, max_iters=4000, **kw)
            rows[lbl] = r
            print(f"    {lbl:16s} | mv={r['mv']:4d} | {r['ms']:7.1f} ms | rr={r['rr']:.2e} | ok={r['ok']}", flush=True)
        hard_out[name] = rows
    out["hard_64"] = hard_out

    # 4. Wavenumber scaling at fixed PPW (N = 4 * k0 -> ~4*pi*... fixed grid/wavelength)
    print("\n=== 4. Wavenumber Scaling (fixed PPW, n in [1,4]+0.05i AND lossless Im=0) ===", flush=True)
    k_out = []
    for N, k0 in [(32, 8.0), (48, 12.0), (64, 16.0), (96, 24.0)]:
        for im_n in [0.05, 0.0]:
            p = build_problem(N, k0=k0, n_hi=4.0, im_n=im_n, mode="inclusions")
            k02_e, Vmax, pc = p["k02_euclid"], p["V_max_euclid"], p["poincare"]
            rec = {"N": N, "k0": k0, "im_n": im_n, "Vmax": Vmax}
            for lbl, kind, c, e, kw in [
                ("CBS16_fp",       "cbs16_fp",      k02_e, 1.05*Vmax, {}),
                ("Cayley_fp05",    "cayley_fp",     k02_e, 0.50*Vmax, {"alpha": 0.50}),
                ("D1_Poinc_fp095", "cayley_fp",     pc["c"], pc["eps"], {"alpha": 0.95}),
                ("I1_Cesaro_K7",   "dyadic_cesaro", pc["c"], pc["eps"], {"K_max": 7}),
                ("Cayley_bicg",    "cayley_bicg",   k02_e, 0.40*Vmax, {}),
            ]:
                _, r = run_fast(p, kind, c, e, max_iters=4000, **kw)
                rec[lbl] = r
            k_out.append(rec)
            print(f"  N={N:2d} k0={k0:4.1f} im={im_n:.2f} | CBSfp={rec['CBS16_fp']['mv']:4d}({rec['CBS16_fp']['ok']}) "
                  f"| Cay05={rec['Cayley_fp05']['mv']:4d}({rec['Cayley_fp05']['ok']}) "
                  f"| Poinc95={rec['D1_Poinc_fp095']['mv']:4d}({rec['D1_Poinc_fp095']['ok']}) "
                  f"| Ces7={rec['I1_Cesaro_K7']['mv']:4d}({rec['I1_Cesaro_K7']['ok']}) "
                  f"| CayBi={rec['Cayley_bicg']['mv']:4d}({rec['Cayley_bicg']['ok']})", flush=True)
    out["wavenumber_scaling"] = k_out

    # 5. Mixed-Precision Showcase on 64^3 AND 128^3 (2,097,152 DOFs!) — verified to exact complex128 <= 1e-8!
    print("\n=== 5. Mixed-Precision (complex64 inner + complex128 outer refinement) on 64^3 & 128^3 (2.1M DOFs!) ===", flush=True)
    mp_out = {}
    for N, k0 in [(64, 16.0), (128, 24.0)]:
        for im_n, tag in [(0.05, "lossy"), (0.0, "lossless")]:
            key = f"{N}_{tag}"
            p64 = build_problem(N, k0=k0, n_hi=4.0, im_n=im_n, mode="inclusions", dtype=torch.complex128)
            p32 = build_problem(N, k0=k0, n_hi=4.0, im_n=im_n, mode="inclusions", dtype=torch.complex64)
            k02_e, Vmax, pc = p64["k02_euclid"], p64["V_max_euclid"], p64["poincare"]
            print(f"  -- {key} ({N**3:,} DOFs, k0={k0}, n in [1,4]+{im_n}i) --", flush=True)
            rows = {}
            cands = [
                ("SL_right_bicg_MP",  "sl_right_bicg", k02_e, 0.70*Vmax, {}),
                ("CBS16_fp_MP",       "cbs16_fp",      k02_e, 1.05*Vmax, {}),
                ("CBS16_bicg_MP",     "cbs16_bicg",    k02_e, 1.05*Vmax, {}),
                ("Cayley_fp05_MP",    "cayley_fp",     k02_e, 0.50*Vmax, {"alpha": 0.50}),
                ("D1_Poinc_fp095_MP", "cayley_fp",     pc["c"], pc["eps"], {"alpha": 0.95}),
                ("I1_Cesaro_K7_MP",   "dyadic_cesaro", pc["c"], pc["eps"], {"K_max": 7}),
                ("Cayley_bicg_MP",    "cayley_bicg",   k02_e, 0.40*Vmax, {}),
            ]
            # Also benchmark pure complex128 winner for speedup check!
            win_lbl, win_k, win_c, win_e, win_kw = (
                ("D1_Poinc_fp095_FP64", "cayley_fp", pc["c"], pc["eps"], {"alpha": 0.95})
                if im_n > 0 else
                ("I1_Cesaro_K7_FP64", "dyadic_cesaro", pc["c"], pc["eps"], {"K_max": 7})
            )
            _, r_fp64 = run_fast(p64, win_k, win_c, win_e, max_iters=3500, **win_kw)
            rows[win_lbl] = r_fp64
            print(f"    {win_lbl:20s} | mv={r_fp64['mv']:4d} | {r_fp64['ms']:8.1f} ms | rr={r_fp64['rr']:.2e} | ok={r_fp64['ok']}", flush=True)
            for lbl, kind, c, e, kw in cands:
                r = run_mixed_precision(p64, p32, kind, c, e, max_iters=3500, **kw)
                rows[lbl] = r
                print(f"    {lbl:20s} | mv={r['mv']:4d} (o={r['outer']}) | {r['ms']:8.1f} ms | rr={r['rr']:.2e} | ok={r['ok']}", flush=True)
            mp_out[key] = rows
            del p64, p32
            torch.cuda.empty_cache()
    out["mixed_precision"] = mp_out

    path = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-helmholtz-cayley-3d\step4b_stress_and_128.json"
    with open(path, "w") as fp:
        json.dump(out, fp, indent=2)
    print("\nSaved:", path)

if __name__ == "__main__":
    main()
