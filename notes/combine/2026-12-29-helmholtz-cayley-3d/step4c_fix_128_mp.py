"""
Step 4c: Verify 128^3 (2,097,152 DOFs) mixed-precision with inner_tol=1e-3 (avoiding
float32 stagnation floor ~1.25e-4 at k0=24) + test inc_n4_weaksp_ll & 128_lossless Cesaro
at higher budget (max_iters=6000) to nail exact crossover/break points.
"""
import json, time
import torch
from step4a_ablation_64 import build_problem
from step4b_stress_and_128 import run_fast, run_mixed_precision

def main():
    out = {}

    # 1. 128^3 lossy (k0=24, n in [1,4]+0.05i) — inner_tol=1e-3, max_outer=6
    print("=== 128^3 lossy (2,097,152 DOFs, k0=24, n in [1,4]+0.05i, inner_tol=1e-3) ===", flush=True)
    p64 = build_problem(128, k0=24.0, n_hi=4.0, im_n=0.05, mode="inclusions", dtype=torch.complex128)
    p32 = build_problem(128, k0=24.0, n_hi=4.0, im_n=0.05, mode="inclusions", dtype=torch.complex64)
    k02_e, Vmax, pc = p64["k02_euclid"], p64["V_max_euclid"], p64["poincare"]
    rows = {}
    # Baseline pure FP64 winner
    _, r64 = run_fast(p64, "cayley_fp", pc["c"], pc["eps"], max_iters=2000, alpha=0.95)
    rows["D1_Poinc_fp095_FP64"] = r64
    print(f"  {'D1_Poinc_fp095_FP64':22s} | mv={r64['mv']:4d} | {r64['ms']:8.1f} ms | rr={r64['rr']:.2e} | ok={r64['ok']}", flush=True)
    for lbl, kind, c, e, kw in [
        ("CBS16_fp_MP",       "cbs16_fp",      k02_e, 1.05*Vmax, {}),
        ("Cayley_fp05_MP",    "cayley_fp",     k02_e, 0.50*Vmax, {"alpha": 0.50}),
        ("D1_Poinc_fp095_MP", "cayley_fp",     pc["c"], pc["eps"], {"alpha": 0.95}),
        ("I1_Cesaro_K7_MP",   "dyadic_cesaro", pc["c"], pc["eps"], {"K_max": 7}),
        ("Cayley_bicg_MP",    "cayley_bicg",   k02_e, 0.40*Vmax, {}),
    ]:
        r = run_mixed_precision(p64, p32, kind, c, e, max_iters=2500, inner_tol=1e-3, max_outer=6, **kw)
        rows[lbl] = r
        print(f"  {lbl:22s} | mv={r['mv']:4d} (o={r['outer']}) | {r['ms']:8.1f} ms | rr={r['rr']:.2e} | ok={r['ok']}", flush=True)
    out["128_lossy_mp_tol1e3"] = rows
    del p64, p32
    torch.cuda.empty_cache()

    # 2. 128^3 lossy pure FP64 comparison (to verify exact FP64 speedup independent of MP!)
    print("\n=== 128^3 lossy pure FP64 (to verify exact FP64 ratios) ===", flush=True)
    p64 = build_problem(128, k0=24.0, n_hi=4.0, im_n=0.05, mode="inclusions", dtype=torch.complex128)
    k02_e, Vmax, pc = p64["k02_euclid"], p64["V_max_euclid"], p64["poincare"]
    rows_fp64 = {}
    for lbl, kind, c, e, kw in [
        ("CBS16_fp",       "cbs16_fp",      k02_e, 1.05*Vmax, {}),
        ("Cayley_fp05",    "cayley_fp",     k02_e, 0.50*Vmax, {"alpha": 0.50}),
        ("D1_Poinc_fp095", "cayley_fp",     pc["c"], pc["eps"], {"alpha": 0.95}),
        ("Cayley_bicg",    "cayley_bicg",   k02_e, 0.40*Vmax, {}),
    ]:
        _, r = run_fast(p64, kind, c, e, max_iters=2500, **kw)
        rows_fp64[lbl] = r
        print(f"  {lbl:22s} | mv={r['mv']:4d} | {r['ms']:8.1f} ms | rr={r['rr']:.2e} | ok={r['ok']}", flush=True)
    out["128_lossy_fp64"] = rows_fp64
    del p64
    torch.cuda.empty_cache()

    # 3. 128^3 lossless exactness/break-point check (max_iters=6000 for Cesaro K=7 vs Cayley_bicg!)
    print("\n=== 128^3 lossless (2,097,152 DOFs, k0=24, n in [1,4]+0.0i, MP inner_tol=1e-3) ===", flush=True)
    p64 = build_problem(128, k0=24.0, n_hi=4.0, im_n=0.0, mode="inclusions", dtype=torch.complex128)
    p32 = build_problem(128, k0=24.0, n_hi=4.0, im_n=0.0, mode="inclusions", dtype=torch.complex64)
    k02_e, Vmax, pc = p64["k02_euclid"], p64["V_max_euclid"], p64["poincare"]
    rows_ll = {}
    for lbl, kind, c, e, kw in [
        ("CBS16_fp_MP",     "cbs16_fp",      k02_e, 1.05*Vmax, {}),
        ("Cayley_fp05_MP",  "cayley_fp",     k02_e, 0.50*Vmax, {"alpha": 0.50}),
        ("I1_Cesaro_K7_MP", "dyadic_cesaro", pc["c"], pc["eps"], {"K_max": 7}),
        ("Cayley_bicg_MP",  "cayley_bicg",   k02_e, 0.40*Vmax, {}),
    ]:
        r = run_mixed_precision(p64, p32, kind, c, e, max_iters=6000, inner_tol=1e-3, max_outer=6, **kw)
        rows_ll[lbl] = r
        print(f"  {lbl:22s} | mv={r['mv']:4d} (o={r['outer']}) | {r['ms']:8.1f} ms | rr={r['rr']:.2e} | ok={r['ok']}", flush=True)
    out["128_lossless_mp_tol1e3"] = rows_ll

    # 4. Also check 64^3 lossless inc_n6 with max_iters=8000 (does I1_Cesaro_K7/K8 converge or does BiCGSTAB?)
    del p64, p32
    torch.cuda.empty_cache()
    print("\n=== 64^3 extreme inc_n6_lossless (max_iters=8000) ===", flush=True)
    p = build_problem(64, k0=16.0, n_hi=6.0, im_n=0.0, mode="inclusions", dtype=torch.complex128)
    k02_e, Vmax, pc = p["k02_euclid"], p["V_max_euclid"], p["poincare"]
    rows_n6 = {}
    for lbl, kind, c, e, kw in [
        ("CBS16_bicg",    "cbs16_bicg",    k02_e, 1.05*Vmax, {}),
        ("Cayley_bicg",   "cayley_bicg",   k02_e, 0.40*Vmax, {}),
        ("I1_Cesaro_K7",  "dyadic_cesaro", pc["c"], pc["eps"], {"K_max": 7}),
        ("I1_Cesaro_K8",  "dyadic_cesaro", pc["c"], pc["eps"], {"K_max": 8}),
    ]:
        _, r = run_fast(p, kind, c, e, max_iters=8000, **kw)
        rows_n6[lbl] = r
        print(f"  {lbl:22s} | mv={r['mv']:4d} | {r['ms']:8.1f} ms | rr={r['rr']:.2e} | ok={r['ok']}", flush=True)
    out["64_inc_n6_lossless_8k"] = rows_n6

    path = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-helmholtz-cayley-3d\step4c_128_mp_fixed.json"
    with open(path, "w") as fp:
        json.dump(out, fp, indent=2)
    print("\nSaved:", path)

if __name__ == "__main__":
    main()
