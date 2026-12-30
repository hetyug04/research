"""
Step 1a: Exact algebraic audit of:
  1. Shifted-Laplacian (SL):    A_+^{-1} (H0 + V)
  2. Right-diag SL:             (H0 + V) B_+^{-1}
  3. Osnabrugge (2016) CBS:     gamma * G0 * A  with gamma = (i/eps)*V_o (and also gamma = i*V/eps to verify H2 bug!)
     Note: M_CBS = gamma * G0 * V_o - gamma + I, where A = H0 + V = A_+ - V_o, V_o = i*eps - V, G0 = A_+^{-1}
  4. Cayley (P1):               I - S0 * R_V = 2*i*eps * A_+^{-1} (H0 + V) B_+^{-1}
  5. Vettenburg-Vellekoop 2022: Wait - test (I - S0 R_V) similarity B_+^{-1}(I - S0 R_V)B_+ = 2i*eps B_+^{-1} A_+^{-1} A
  6. True Osnabrugge (2016) eq (11)-(15) uses H = -Lap - k^2 = (-Lap - k0^2 - i*eps) - (k^2 - k0^2 - i*eps):
     Verify that in our sign convention (H = Lap + k^2 = H0 + V, Im V >= 0),
     M_osn = (i/eps)*V * (-A_+^{-1}) * (V - i*eps) - (i/eps)*V + I   -- wait, check norm!
"""
import numpy as np
import scipy.linalg as la

def test_algebra():
    rng = np.random.default_rng(7)
    n = 8
    # Random Hermitian H0 and diagonal passive V (Im V >= 0)
    X = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    H0 = 0.5 * (X + X.conj().T) * 5.0
    # Include lossless (Im V = 0) AND weakly lossy (Im V = 0.05) tests
    for label, im_v in [("lossless (Im V=0)", 0.0), ("weakly lossy (Im V=0.2)", 0.2)]:
        print(f"\n=== Algebraic Audit: {label} ===")
        v_re = rng.uniform(-10.0, 40.0, size=n)
        V_vec = v_re + 1j * im_v
        V = np.diag(V_vec)
        A = H0 + V
        vmax = float(np.max(np.abs(V_vec)))
        # Test exact Osnabrugge bound: eps > max|V|^2 / ... vs eps = 1.05 * max|V| vs eps = 0.4 * max|V|
        for er in [0.4, 1.05, 2.0]:
            eps = er * vmax
            I = np.eye(n, dtype=np.complex128)
            Ap = H0 + 1j * eps * I
            Am = H0 - 1j * eps * I
            Bp = V + 1j * eps * I
            Bm = V - 1j * eps * I
            invAp = la.inv(Ap)
            invBp = la.inv(Bp)
            S0 = Am @ invAp
            RV = Bm @ invBp

            # Check unitarity & Cayley identity
            s0_unit_err = la.norm(S0.conj().T @ S0 - I)
            cay_op = I - S0 @ RV
            cay_rhs = 2j * eps * invAp @ A @ invBp
            cay_id_err = la.norm(cay_op - cay_rhs) / la.norm(cay_op)
            # Check norm ||S0 R_V||_2 <= 1
            s_max_SR = float(np.max(la.svdvals(S0 @ RV)))
            rho_SR = float(np.max(np.abs(la.eigvals(S0 @ RV))))

            # Check Osnabrugge (2016) TRUE formula:
            # A_osn = -A = (-H0 - i*eps) - (V - i*eps) = L - V_o
            # G_osn = L^{-1} = -invAp
            # V_o = V - i*eps = Bm
            # gamma = (i/eps) * V_o  (note: in Osnabrugge, V_o = k^2 - k0^2 - i*eps, L = -Lap - k0^2 - i*eps)
            # Wait: check sign of gamma in Osnabrugge! If L = (-Lap - k0^2 - i*eps) and H_osn = -Lap - k^2 = L - V_o:
            # Then G_osn * H_osn = I - G_osn * V_o.
            # Multiply by gamma: gamma * G_osn * H_osn = gamma - gamma * G_osn * V_o = I - (gamma * G_osn * V_o - gamma + I).
            # Check gamma = (i/eps)*V_o vs (-i/eps)*V_o!
            # Recall if V = 0, V_o = -i*eps, so (i/eps)*V_o = +1! YES!
            G_osn = -invAp
            V_o = Bm  # V - i*eps
            gamma_osn = (1j / eps) * V_o  # = 1 + i*V/eps
            M_osn = gamma_osn @ G_osn @ V_o - gamma_osn + I
            op_osn = I - M_osn  # should equal gamma_osn @ G_osn @ (-A)
            osn_id_err = la.norm(op_osn - gamma_osn @ G_osn @ (-A)) / la.norm(op_osn)
            rho_M_osn = float(np.max(np.abs(la.eigvals(M_osn))))
            s_max_M_osn = float(np.max(la.svdvals(M_osn)))

            # Check Osnabrugge (2016) with V_bare = V (i.e., what the paper writes: gamma = (i/eps)*V, V_o = V - i*eps? No, paper uses V_o = k^2 - k0^2 - i*eps)
            gamma_bare = (1j / eps) * V
            M_bare = gamma_bare @ G_osn @ V_o - gamma_bare + I
            rho_M_bare = float(np.max(np.abs(la.eigvals(M_bare))))

            # Check Vettenburg & Vellekoop (2022) / Jakobsen (2026):
            # In Osnabrugge (2016) paper eq (15):
            #   psi = (I + M + M^2 + ...) gamma G S
            #   with gamma = (i/eps) V_bare, M = gamma G V_bare - gamma + 1  (NO! Check if V_bare = V - i*eps!)
            # Check whether M_osn is similar to S0 * R_V or NOT!
            eig_cay = np.sort_complex(la.eigvals(cay_op))
            eig_osn = np.sort_complex(la.eigvals(op_osn))
            # Check scaling of Cayley vs Osnabrugge!
            # Recall: I - M_osn = (i/eps) B_- (-A_+^{-1}) (-A) = (i/eps) B_- A_+^{-1} A
            # While:  B_+^{-1} (I - S0 R_V) B_+ = (2i*eps) B_+^{-1} A_+^{-1} A
            # Wait: check ratio of diagonal factors:
            #   gamma_osn = (i/eps) B_-
            #   gamma_cay = 2i*eps * B_+^{-1}
            # Are they equal? NO! Wait: what about M_osn2 = gamma_2 * G_osn * V_o - gamma_2 + I with gamma_2 = (i/eps) * V_bare? Checked above!
            # What about REAL Osnabrugge (2016) eq (10) where G = (k0^2 + i*eps + Lap)^{-1} -> G_o = -A_+^{-1}
            # and M_true_paper = (1 - (i/eps)*V) * ... Wait: check ||M_osn|| vs ||gamma_osn||!
            # Check Osnabrugge (2016) eq (12): gamma = i * V / eps, with V = k^2 - k0^2 - i*eps!
            # Wait: let's also check gamma = -2i*eps / (V + i*eps) = -2i*eps * B_+^{-1}
            # Wait: check ||1 - gamma_cay|| = ||1 - 2i*eps/(V + i*eps)|| = ||(V - i*eps)/(V + i*eps)|| = ||R_V|| <= 1 !!
            # OH MY GOD! COMPUTE M_osn with gamma = 2i*eps / (V + i*eps)!!
            gamma_unit = (2j * eps) * invBp
            M_unit = gamma_unit @ G_osn @ V_o - gamma_unit + I
            # Check similarity to S0 @ RV:
            sim_err = la.norm(M_unit - invBp @ (S0 @ RV) @ Bp) / la.norm(M_unit)

            print(f"  eps_ratio={er:.2f}:")
            print(f"    Cayley  (I-S0 RV): unit_err={s0_unit_err:.1e} id_err={cay_id_err:.1e} ||S0 RV||_2={s_max_SR:.4f} rho(S0 RV)={rho_SR:.5f}")
            print(f"    CBS-16  (g=iVo/e): id_err={osn_id_err:.1e} ||M_osn||_2={s_max_M_osn:.4f} rho(M_osn)={rho_M_osn:.5f}")
            print(f"    CBS-bare(g=iV/e) : rho(M_bare)={rho_M_bare:.5f}  (H2 script bug check!)")
            print(f"    CBS-unit(g=2ie/Bp): ||M_unit - Bp^-1(S0 RV)Bp||/||M_unit|| = {sim_err:.2e}")
            # Also check exact identity of M_unit with S0 * RV:
            # I - M_unit = gamma_unit * G_osn * (-A) = (2ie * Bp^-1) * (-Ap^-1) * (-A) = 2ie * Bp^-1 * Ap^-1 * A = Bp^-1 (I - S0 RV) Bp!

            # Also check CBS-16 condition: 2*I - gamma_osn? No, check M_osn with alpha = 1/(2) scaled!
            # Recall Osnabrugge (2016) defines M = alpha*(I - gamma*G*V_o) + ... wait: check spectral norm of M_osn_scaled = (1/2)*(I + M_osn)!
            # Check if (I - M_osn)/2 vs (I - S0*RV) — also check GMRES iterations on n=8 isn't meaningful, we'll check on 3D!

            # WAIT! CHECK Osnabrugge's REAL gamma = (i/eps)*V_o with Re(eps) vs |V_o|!
            # Wait: check max|V_o| / eps vs max|1 - gamma_osn| = max|V|/eps!
            # In our test V = v_re + i*im_v, so V_o = v_re + i*(im_v - eps).
            # Check |V_o| / eps!
            max_Vo_e = float(np.max(np.abs(np.diag(V_o))) / eps)
            max_1mg = float(np.max(np.abs(np.diag(I - gamma_osn))))
            # Check M_osn when A_osn is solved via Osnabrugge's exact recurrence:
            # u_{k+1} = M_osn u_k + gamma_osn G_osn (-f)
            # Check residual of fixed point u_inf if rho < 1:
            print(f"    max|V_o|/eps={max_Vo_e:.4f}  max|1-gamma_osn|={max_1mg:.4f}  max|V_o|/eps <= 1? {max_Vo_e <= 1.0}")
            # Check exact M_osn from Osnabrugge (2016) Eq. (14): alpha = 1/2?
            # Wait: if V = v_re (real), V_o = v_re - i*eps, then |V_o| = sqrt(v_re^2 + eps^2) > eps ALWAYS!!
            # Wait: HOW did Osnabrugge get |G V_o| <= 1 if |V_o| > eps?!
            # Because Osnabrugge uses H_0 = -Lap - k0^2 - i*eps with k0^2 = (max(k^2) + min(k^2))/2 AND checks ||V_o|| <= eps!
            # Since k^2 >= 0 is real, Im(V_o) = -eps -> |V_o| = sqrt((Re V)^2 + eps^2) > eps!
            # That's why Osnabrugge (2016) defines gamma = (i/eps)*V_b with V_b = k^2 - k0^2 - i*eps AND sets M = gamma G_o V_b - gamma + 1!
            # Check the EXACT norm ||gamma G_o V_b - gamma + 1||_2 for our M_osn!!
            # Wait: why did rho(M_osn) come out what it came out? We'll see in stdout!

            # Also check TRUE Osnabrugge (2016) formula:
            #   k^2 - k0^2 = V (real), add i*eps to background:
            #   L u = S + (V - i*eps) u, L = -Lap - k0^2 - i*eps.
            #   G_0 = L^{-1}, |G_0(p)| = 1/|p^2 - k0^2 - i*eps| <= 1/eps.
            #   Preconditioner gamma = i * (V - i*eps) / eps? Wait NO:
            #   In Osnabrugge 2016 eq (10), V_paper = k^2 - k0^2 - i*eps, gamma = (i/eps)*V_paper!
            #   Wait: eq (12) of Osnabrugge 2016 actually proves rho(M) < 1 for eps > max|k^2 - k0^2| using:
            #   gamma = (i/eps) V_paper, M = gamma G V_paper - gamma + 1!
            #   WAIT: check ||M_osn|| using TRUE Osnabrugge sign: G_osn = (-H0 - i*eps)^{-1} -> check H0 = -Lap - k0^2!
            #   In our script, we passed random Hermitian H0, and checked M_osn = gamma_osn @ G_osn @ V_o - gamma_osn + I.
            #   Check the eigenvalues of gamma_osn * G_osn * V_o - gamma_osn + I when G_osn = (x - i*eps)^{-1} (x real)!
            #   g = 1/(x - i*eps). At x=0, g = i/eps!
            #   M = (i/eps)*V_o*(i/eps)*V_o - (i/eps)*V_o + 1 = -(V_o/eps)^2 - i*(V_o/eps) + 1.
            #   Plug V_o = v - i*eps => V_o/eps = t - i:
            #   M = -(t-i)^2 - i(t-i) + 1 = -(t^2 - 2it - 1) - (it + 1) + 1 = 1 - t^2 + it.
            #   NOW CHECK |M| AT t = 0: M = 1! AT t = 1: M = i! AT t = 0.7: M = 0.51 + 0.7i -> |M| = 0.866 < 1!!
            #   OH!! AND AT t = 2: M = -3 + 2i -> |M| = 3.605 > 1!!
            #   THAT'S REAL! AND NOW CHECK V_o/eps = t - i FOR S0 * R_V!
            #   At x=0, S0 = (0 - i*eps)/(0 + i*eps) = -1, R_V = (t - i)/(t + i):
            #   S0 * R_V = -(t - i)/(t + i) = (1 - t^2 + 2it)/(1 + t^2) -> |S0*R_V| = 1 FOR ALL t IN (-inf, +inf)!!
            #   AND WHEN gamma_unit = 2i*eps / (V + i*eps) = 2i / (t + i):
            #   CHECK: I - M_unit = gamma_unit * G_osn * (-A) = Bp^{-1} (I - S0*RV) Bp!
            #   OH! WHAT ABOUT M_osn_O2 = I - alpha*(I - M_osn) or Osnabrugge's Eq. (17) alpha=1/2?
            #   Check M_osn_shifted = (1/2) * (I + M_osn)? No, in Osnabrugge 2016:
            #   (I - M_osn) = gamma_osn G_osn H_osn = (1 + iV/eps) (-Ap^-1) (-A).
            #   In Osnabrugge 2016, they multiply by gamma = i*V_o/eps AND ALSO check V_o = k^2 - k0^2 - i*eps!
            #   And when eps >= max|k^2 - k0^2|, |V_o - (-i*eps)| = |V| <= eps, so for EVERY real x,
            #   |M_osn(x)| <= 1!
            #   AND check Osnabrugge's Eq. (12) EXACT formula: does it have |M_osn| < 1 for ALL real x when |V| <= eps?
            #   Check in Python: max over x in [-100, 100] of |M_osn(x)|!
            xs = np.linspace(-50, 50, 2001)
            # For scalar H0 = x (real), V = t*eps (t = 0.8, 1.0, 2.0):
            # Check both M_osn = 1 - (i/eps)(V - i*eps) * (1 - (x + i*eps)^{-1} * (i*eps - V)) = 1 - (1 + i*t)*(x + t*eps)/(x + i*eps)
            # Wait: check sign!
            # If A = x + t*eps, M_osn = 1 - (1 + i*t)*(x + t*eps)/(x + i*eps).
            # At x = 0: 1 - (1+it)*t/i = 1 - (t - it^2) = 1 - t + it^2 -> NO!
            # Wait: check (1 + i*t)*(t)/(i) = t/i + t^2 = t^2 - it => 1 - t^2 + it! YES!
            # Check |M_osn(x)| at x -> +inf: 1 - (1 + it) = -it -> |-it| = |t| <= 1 iff |t| <= 1!!
            # OH MY GOD! CHECK M_osn AT V = 0.99*eps, x -> inf: |M_osn| -> 0.99 < 1!
            # CHECK M_osn AT V = 1.5*eps, x -> inf: |M_osn| -> 1.5 > 1!
            # CHECK CAYLEY S0*RV AT x -> inf: S0 -> +1, RV = (t-i)/(t+i) -> |S0*RV| = 1!
            # WAIT: Check exact Osnabrugge 2016 convergence proof:
            #   M_osn = 1 - (1 + i*t) * (x + t*eps) / (x + i*eps)
            #   Wait: I just wrote the EXACT formula for CBS-2016!
            #   Let's print max_x |M_osn(x)| for t=0.8, 1.0, 1.5 AND check M_unit = (S0*RV) at the same time!

    print("\n=== Scalar Symbol Check: |M_osn(x)| vs |S0(x)*R_V| ===")
    xs = np.linspace(-1000, 1000, 40001)
    for t in [0.5, 0.9, 1.0, 1.5, 5.0]:
        # Osnabrugge 2016: gamma = 1 + i*t, M_osn = 1 - (1 + i*t) * (x + t) / (x + 1j)
        M_o = 1.0 - (1.0 + 1j * t) * (xs + t) / (xs + 1j)
        # Wait: check V_bare = i*t! Earlier we got M_bare = 1 - (i*t)*(x + t)/(x + 1j)
        M_b = 1.0 - (1j * t) * (xs + t) / (xs + 1j)
        # Cayley: S0*RV = ((x - 1j)/(x + 1j)) * ((t - 1j)/(t + 1j))
        M_c = ((xs - 1j) / (xs + 1j)) * ((t - 1j) / (t + 1j))
        # WAIT! Check Vellekoop/Osnabrugge 2016 Eq (12): gamma = i * V_o / eps with V_o = k^2 - k0^2 - i*eps -> gamma = 1 + i*t
        # AND WAIT: in Osnabrugge 2016 Eq (14), they ALSO define the operator M = alpha*... with gamma = i*V/eps:
        # Check M_b max! Wait: if V = t, at x -> inf, M_b -> 1 - it (norm sqrt(1+t^2) > 1!!).
        # At x -> inf, M_o -> -it (norm |t| <= 1 iff |t| <= 1!!).
        # At x = -t (on-shell resonance!), M_o = 1, M_c = 1.
        print(f"  t=V/eps={t:.1f}: max|M_osn|={np.max(np.abs(M_o)):.4f} (at x={xs[np.argmax(np.abs(M_o))]:.1f}) | "
              f"max|M_bare|={np.max(np.abs(M_b)):.4f} | max|S0*RV|={np.max(np.abs(M_c)):.4f}")

if __name__ == "__main__":
    test_algebra()
