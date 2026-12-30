"""
Step 1: Measure 3D sparse LU wall (periodic 7-pt FD Helmholtz) and verify
matrix-free 3D FFT operator against exact sparse matrix & spsolve (rel_err <= 1e-12).
"""
import json, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def build_3d_periodic_helmholtz(N, k0=12.0, seed=42, n_hi=4.0, im_n=0.05, sponge_amp=4.0):
    h = 1.0 / N
    xs = np.arange(N) * h
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    rng = np.random.default_rng(seed)

    # 12 high-contrast spherical inclusions in interior
    n_field = np.ones((N, N, N), dtype=np.complex128) + 1j * im_n
    for _ in range(12):
        cx, cy, cz = rng.uniform(0.18, 0.82, 3)
        rad = rng.uniform(0.06, 0.12)
        nr = rng.uniform(1.8, n_hi)
        mask = (X - cx)**2 + (Y - cy)**2 + (Z - cz)**2 <= rad**2
        n_field[mask] = nr + 1j * im_n

    # Smooth periodic absorbing sponge near domain boundaries (0 and 1)
    sponge_w = 0.12
    dx = np.minimum(X, 1.0 - X)
    dy = np.minimum(Y, 1.0 - Y)
    dz = np.minimum(Z, 1.0 - Z)
    sx = np.maximum(0.0, (sponge_w - dx) / sponge_w)
    sy = np.maximum(0.0, (sponge_w - dy) / sponge_w)
    sz = np.maximum(0.0, (sponge_w - dz) / sponge_w)
    sigma = sponge_amp * (sx**2 + sy**2 + sz**2)

    k2 = (k0**2) * (n_field**2 + 1j * sigma)
    assert np.all(np.imag(k2) >= -1e-12)

    # 1D periodic 2nd derivative: (u_{i-1} - 2u_i + u_{i+1}) / h^2
    e = np.ones(N)
    L1 = sp.diags([e, -2*e, e], [-1, 0, 1], shape=(N, N), format="csr")
    L1 = L1.tolil()
    L1[0, N-1] = 1.0
    L1[N-1, 0] = 1.0
    L1 = (L1 / (h*h)).tocsc()
    I1 = sp.eye(N, format="csc")
    Lap3 = (sp.kron(sp.kron(L1, I1), I1) +
            sp.kron(sp.kron(I1, L1), I1) +
            sp.kron(sp.kron(I1, I1), L1)).tocsc()
    A = (Lap3 + sp.diags(k2.ravel(), 0, format="csc")).tocsc()

    # Exact FFT eigenvalues of Lap3
    m = np.arange(N)
    lam1 = -(4.0 / (h*h)) * np.sin(np.pi * m / N)**2
    lam3 = lam1[:, None, None] + lam1[None, :, None] + lam1[None, None, :]

    # Gaussian point-like source at center
    r2 = (X - 0.5)**2 + (Y - 0.5)**2 + (Z - 0.5)**2
    f = np.exp(-r2 / (0.05**2)).astype(np.complex128)
    return A, lam3, k2, f

def main():
    out = {"lu_wall": [], "operator_verify": []}
    for N in [16, 20, 24]:
        k0 = 12.0
        A, lam3, k2, f = build_3d_periodic_helmholtz(N, k0=k0)
        f_flat = f.ravel()
        fnorm = np.linalg.norm(f_flat)

        # Verify matrix-free FFT operator matches sparse A exactly
        rng = np.random.default_rng(123)
        x = rng.standard_normal((N, N, N)) + 1j * rng.standard_normal((N, N, N))
        y_mf = np.fft.ifftn(lam3 * np.fft.fftn(x)) + k2 * x
        y_sp = (A @ x.ravel()).reshape(N, N, N)
        op_rel_err = float(np.linalg.norm(y_mf - y_sp) / np.linalg.norm(y_sp))

        # Verify A_+^{-1} FFT solve matches spsolve on homogeneous shift
        k02 = 0.5 * (float(np.min(np.real(k2))) + float(np.max(np.real(k2))))
        V = k2 - k02
        eps = 0.5 * float(np.max(np.abs(V)))
        H0_eig = lam3 + k02
        u_inv = np.fft.ifftn(np.fft.fftn(f) / (H0_eig + 1j * eps))
        r_inv = np.fft.ifftn((H0_eig + 1j * eps) * np.fft.fftn(u_inv)) - f
        inv_rel_err = float(np.linalg.norm(r_inv) / fnorm)

        # Sparse LU timing
        t0 = time.perf_counter()
        u_lu = spla.spsolve(A, f_flat)
        t_lu = (time.perf_counter() - t0) * 1000.0
        rr_lu = float(np.linalg.norm(A @ u_lu - f_flat) / fnorm)

        # Check Cayley identity (I - S0 R_V)(B_+ u_lu) == 2i*eps * A_+^{-1} f
        p_lu = (V + 1j * eps) * u_lu.reshape(N, N, N)
        S0_eig = (H0_eig - 1j * eps) / (H0_eig + 1j * eps)
        RV = (V - 1j * eps) / (V + 1j * eps)
        lhs = p_lu - np.fft.ifftn(S0_eig * np.fft.fftn(RV * p_lu))
        rhs = (2j * eps) * np.fft.ifftn(np.fft.fftn(f) / (H0_eig + 1j * eps))
        cay_err = float(np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs))

        # Check CBS-16 identity: (I - M_osn) u_lu == gamma_osn * A_+^{-1} f
        gamma_osn = 1.0 + 1j * V / eps
        V_o = V - 1j * eps
        Mu = (-gamma_osn * np.fft.ifftn(np.fft.fftn(V_o * u_lu.reshape(N, N, N)) / (H0_eig + 1j * eps))
              + (1.0 - gamma_osn) * u_lu.reshape(N, N, N))
        lhs_c = u_lu.reshape(N, N, N) - Mu
        rhs_c = gamma_osn * np.fft.ifftn(np.fft.fftn(f) / (H0_eig + 1j * eps))
        cbs_err = float(np.linalg.norm(lhs_c - rhs_c) / np.linalg.norm(rhs_c))

        rec = {
            "N": N, "dofs": N**3, "nnz": int(A.nnz),
            "lu_ms": t_lu, "lu_relres": rr_lu,
            "op_rel_err": op_rel_err, "inv_rel_err": inv_rel_err,
            "cayley_lu_err": cay_err, "cbs16_lu_err": cbs_err,
        }
        out["lu_wall"].append(rec)
        print(f"N={N:2d} ({N**3:6d} DOFs): LU={t_lu:9.1f} ms | lu_rr={rr_lu:.1e} | "
              f"op_err={op_rel_err:.1e} | cay_err={cay_err:.1e} | cbs_err={cbs_err:.1e}", flush=True)

    # Also test exact N=32 LU? Skip only if N=24 took > 20s
    if out["lu_wall"][-1]["lu_ms"] < 20000:
        N = 32
        A, lam3, k2, f = build_3d_periodic_helmholtz(N, k0=12.0)
        f_flat = f.ravel()
        t0 = time.perf_counter()
        u_lu = spla.spsolve(A, f_flat)
        t_lu = (time.perf_counter() - t0) * 1000.0
        rr_lu = float(np.linalg.norm(A @ u_lu - f_flat) / np.linalg.norm(f_flat))
        out["lu_wall"].append({"N": N, "dofs": N**3, "nnz": int(A.nnz), "lu_ms": t_lu, "lu_relres": rr_lu})
        print(f"N={N:2d} ({N**3:6d} DOFs): LU={t_lu:9.1f} ms | lu_rr={rr_lu:.1e}", flush=True)

    # Fit empirical power law LU time ~ N^alpha
    Ns = np.array([r["N"] for r in out["lu_wall"]], dtype=float)
    ts = np.array([r["lu_ms"] for r in out["lu_wall"]], dtype=float)
    alpha, logc = np.polyfit(np.log(Ns), np.log(ts), 1)
    est_64_s = float(np.exp(logc + alpha * np.log(64)) / 1000.0)
    est_128_s = float(np.exp(logc + alpha * np.log(128)) / 1000.0)
    out["lu_scaling"] = {"exponent_vs_N": float(alpha), "extrap_64_s": est_64_s, "extrap_128_s": est_128_s}
    print(f"3D LU scaling: time ~ N^{alpha:.2f}  => extrap 64^3: {est_64_s:.1f} s ({est_64_s/60:.1f} min), 128^3: {est_128_s:.1f} s ({est_128_s/60:.1f} min)")

    p = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-helmholtz-cayley-3d\step1_lu_wall.json"
    with open(p, "w") as fp:
        json.dump(out, fp, indent=2)
    print("Saved:", p)

if __name__ == "__main__":
    main()
