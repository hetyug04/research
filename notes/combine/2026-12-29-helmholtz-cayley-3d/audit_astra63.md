# External scientific & code audit

## Executive summary

**VERDICT: `BASELINE_CONFOUND`**

The numerical results are real. The claimed novelty and magnitude of superiority are not established.

I inspected all six Python files, the report, all five JSON files, and the original H2 verification script. I checked all 287 saved iterative-solver records and independently reproduced the principal numerical results using CPU implementations, including a separate seven-point finite-difference residual calculation.

**Four decisive findings:**

1. **The mathematics works.** The Helmholtz operator, corrected CBS-16 recurrence, Cayley factorization and final unpreconditioned residual are correct. The dyadic solver genuinely converges to the PDE solution. There is no evidence of residual cheating.

2. **The mixed-precision Krylov baselines are materially handicapped.** A stopping-rule error forces their inner iterations toward `1e-9` even when the requested inner tolerance is `1e-3` or `1e-4`. Correcting this reduced independently measured 64³ CBS16-BiCGSTAB work from **1,382 to 674 matvecs**, while retaining the required final accuracy.

3. **The Poincaré optimization is not necessary to reproduce the headline results.** A simple, search-free parameter choice, \(c=4k_0^2,\ \epsilon=5k_0^2\), reproduced **440 matvecs at 64³, 480 at 128³, and 560 mixed-precision matvecs at 128³**. The underlying minimax objective also has direct prior art in ADI parameter selection.

4. **The dyadic method is mathematically equivalent to restarted Halpern iteration for affine maps.** I independently implemented the latter and reproduced **1,905 matvecs and \(9.806905\times10^{-9}\)**, essentially identical to the reported result. The potentially useful contribution is cheaper evaluation of an existing iteration, not a new convergence mechanism.

The strongest surviving result is a useful, inexpensive implementation of relaxed reflection splitting for these particular lossy Helmholtz problems, plus an efficient implementation of restarted averaging for selected lossless problems.

**Do not claim a new solver, a proven optimal parameter rule, or a validated 12.6× advantage over competitive baselines.**

---

# 1. Audit coverage and evidence quality

| Artifact | Lines / records | Status |
|---|---:|---|
| `report.md` | 82 lines | Audited |
| `step0_algebra_audit.py` | 196 lines | Read and rerun |
| `step1_lu_wall_and_verify.py` | 145 lines | Read and checked |
| `step2_gpu_3d_bench.py` | 429 lines | Read and checked |
| `step4a_ablation_64.py` | 580 lines | Read and independently tested |
| `step4b_stress_and_128.py` | 304 lines | Read and independently tested |
| `step4c_fix_128_mp.py` | 97 lines | Read and independently tested |
| `step1_lu_wall.json` | 3 direct solves | Checked |
| `step2_64_baseline.json` | 52 solver records | Checked |
| `step4a_ablation_64.json` | 72 solver records | Checked |
| `step4b_stress_and_128.json` | 145 solver records | Checked |
| `step4c_128_mp_fixed.json` | 18 solver records | Checked |

All **287** iterative records have convergence flags consistent with their recorded residuals. Of these, **178 pass** the \(10^{-8}\) threshold.

The available Python environment has CPU-only PyTorch. I therefore independently reproduced the numerical behavior and tested alternative parameters on CPU. **I did not independently reproduce the AMD GPU timings.** Those are audited against the saved records and timing code.

No files were modified.

# 2. Mathematical audit

## 2.1 Helmholtz discretization — PASS

**Relevant lines:** Step 1: 10–59; Step 2: 21–91; Step 4a: 25–146.

The implemented problem is

\[
Au=(\Delta_h+K)u=f,
\]

where

\[
K(x)=k_0^2\left[n(x)^2+i\sigma(x)\right].
\]

The periodic seven-point Laplacian has Fourier symbol

\[
\lambda_{\mathbf m}
=-4h^{-2}\sum_{j=1}^3
\sin^2\left(\frac{\pi m_j}{N}\right).
\]

The sparse Kronecker construction and FFT symbol agree. The signs of the imaginary absorption and shifted inverse are consistent.

### Independent verification

I reconstructed the inclusion geometry and checked the final solutions using the direct stencil

\[
(Au)_x=(K_x-6N^2)u_x+
N^2\sum_{y\sim x}u_y.
\]

This avoids verifying the FFT implementation exclusively against itself.

| Case | Saved matvecs | Independent matvecs | Independent PDE residual |
|---|---:|---:|---:|
| 64³ D1 lossy | 440 | 440 | \(8.80527\times10^{-9}\) |
| 64³ CBS16 lossy | 1,440 | 1,440 | \(9.17494\times10^{-9}\) |
| 64³ K7 matched lossless | 1,905 | 1,905 | \(9.80691\times10^{-9}\) |
| 64³ K8 matched lossless | 2,358 | 2,358 | \(7.81002\times10^{-9}\) |
| 128³ D1 lossy | 480 | 480 | \(6.84218\times10^{-9}\) |

**No discretization or sign bug found.**

### Physical limitations

- This is a periodic discrete problem with a volumetric sponge, not a validated outgoing-wave or PML problem.
- The centered Gaussian source is reused throughout the main experiments.
- The inclusion seed labelled \(n\in[1,4]\) actually reaches \(3.63097\); the extreme seed reaches \(5.29549\), not 6.
- A small discrete residual does not demonstrate small continuum solution error, low numerical dispersion or low artificial boundary reflection.

The report establishes discrete-solver accuracy, not physical simulation accuracy.

---

## 2.2 CBS-16 baseline — PASS mathematically, FAIL as an optimized control

**Relevant lines:** Step 0: 52–74; Step 2: 260–288; Step 4a: 357–378; Step 4b: 45–62.

Set

\[
H=\Delta_h+cI,\qquad V=K-cI,\qquad
G=(H+i\epsilon I)^{-1}.
\]

The corrected CBS-16 multiplier is

\[
\gamma_{16}
=\frac{i}{\epsilon}(V-i\epsilon I)
=I+\frac{iV}{\epsilon}.
\]

The correct iteration is

\[
u_{j+1}
=u_j+\gamma_{16}G(f-Au_j).
\]

Expanding it gives

\[
u_{j+1}
=(I-\gamma_{16})u_j
-\gamma_{16}G(V-i\epsilon I)u_j
+\gamma_{16}Gf.
\]

That is precisely what the implementation computes.

This agrees with [Osnabrugge, Horstmeyer & Vellekoop (2016)](https://arxiv.org/pdf/1601.05997), after accounting for the opposite Helmholtz sign convention.

### Original H2 bug confirmed

I located the original `verify_p1_p2.py` in the neighboring Wide-Hunt directory.

Lines 69 and 95 genuinely omit the identity term in \(\gamma\).

I reran the original two-dimensional test with and without that correction:

| Original H2 problem | Matvecs | Residual |
|---|---:|---:|
| Incorrect bare multiplier | 600 | \(2.6994365\times10^{101}\) |
| Correct CBS16 multiplier | 600 | \(9.81827\times10^{-6}\) |
| Correct CBS16 multiplier | 1,080 | \(8.54942\times10^{-9}\) |

The earlier catastrophic divergence was exclusively evidence against the incorrect implementation.

### Important qualification

The report's CBS convergence discussion is too categorical. The usual contrast bound is a sufficient design condition, subject to the relevant convergence assumptions. Violating it does not universally imply divergence.

One random eight-dimensional matrix is not proof of the general convergence boundary.

---

## 2.3 Shifted Laplacian — PASS algebraically, incomplete baseline

**Relevant lines:** Step 2: 234–259; Step 4a: 349–356; Step 4b: 40–44.

The code implements

\[
AG=I+(V-i\epsilon I)G,
\qquad u=Gy.
\]

Correct.

However, this is a **constant-coefficient shifted-background FFT preconditioner**.

The established heterogeneous shifted-Laplacian literature also considers spatially varying shifted operators, approximately inverted with multigrid. See [Erlangga, Oosterlee & Vuik, equations (7)–(8)](https://diamhomes.ewi.tudelft.nl/~kvuik/papers/Erl04OV.pdf).

The report therefore does not establish superiority over shifted-Laplacian methods generally. It establishes superiority over this particular homogeneous FFT implementation with selected parameters.

---

## 2.4 Cayley / CBS-unit identity — PASS

**Relevant lines:** Step 0: 33–50, 96–107; Step 4a: 336–344; Step 4b: 25–30.

Define

\[
A_\pm=H\pm i\epsilon I,\qquad
B_\pm=V\pm i\epsilon I,
\]

\[
S=A_-A_+^{-1},\qquad R=B_-B_+^{-1}.
\]

Then

\[
\begin{aligned}
I-SR
&=A_+^{-1}(A_+B_+-A_-B_-)B_+^{-1}\\
&=2i\epsilon A_+^{-1}AB_+^{-1}.
\end{aligned}
\]

This derivation does **not** require \(H\) and \(V\) to commute.

Setting \(p=B_+u\) gives

\[
(I-SR)p=2i\epsilon A_+^{-1}f.
\]

The code implements this correctly.

The diagonal similarity also holds exactly:

\[
B_+^{-1}(I-SR)B_+
=2i\epsilon B_+^{-1}A_+^{-1}A.
\]

I reproduced the reported \(2.94\times10^{-16}\) numerical similarity error.

Two qualifications:

- \(S\) is unitary. \(R\) is generally contractive, not unitary, in absorbing media.
- Diagonal similarity preserves eigenvalues but does not guarantee identical GMRES behavior, since it need not preserve Euclidean residual norms.

The observed close GMRES counts are empirical, not a general consequence of similarity.

---

## 2.5 Poincaré center — PASS objective, overstated optimization

**Relevant lines:** Step 4a: 71–125.

For \(K=x+iy\),

\[
\left|\frac{K-c-i\epsilon}{K-c+i\epsilon}\right|^2
=\frac{(x-c)^2+(y-\epsilon)^2}
{(x-c)^2+(y+\epsilon)^2}.
\]

Therefore,

\[
1-|R|^2
=\frac{4y\epsilon}{(x-c)^2+(y+\epsilon)^2}.
\]

Because \(S\) is unitary,

\[
\|SR\|_2=\max_x |R(x)|.
\]

The proposed minimax objective is mathematically correct.

### Bug in the description: it is not an exact optimization

Lines 84–119:

- Round complex material values to three decimal places.
- Search a finite grid.
- Perform three local refinements.
- Return the best sampled point.

There is no global optimality certificate.

For the seed-42 64³ case, the two active interior endpoints determine the exact hyperbolic center. I computed it analytically and checked the remaining material points, including the sponge.

| Parameter | Reported search | Exact center |
|---|---:|---:|
| \(c\) | 905.690755 | 928.888720 |
| \(\epsilon\) | 1,317.543497 | 1,284.342997 |
| Minimum gap | 0.060583117 | 0.060618193 |
| Matvecs, \(\alpha=.95\) | 440 | 440 |

The approximation is good, but the exact-center claim is false.

### The stronger objection: the optimization is unnecessary in the headline cases

I independently tested the following fixed, search-free control:

\[
\boxed{c=4k_0^2,\qquad \epsilon=5k_0^2,\qquad\alpha=.95.}
\]

| Case | Poincaré search | Simple fixed rule |
|---|---:|---:|
| 64³ seed 42 | 440 | **440** |
| 64³ seed 43 | **600** | 660 |
| 64³ seed 44 | 440 | **420** |
| 128³ seed 42 | 480 | **480** |
| 128³ seed 42 MP | 560 | **560** |

The simple rule is a post-hoc control, not a claimed universal optimum. Nevertheless, it directly falsifies the inference that the expensive hyperbolic optimization is necessary to achieve the reported headline performance.

For the extreme \(n\le6\) case, another simple choice,

\[
c=6k_0^2,\qquad \epsilon=10k_0^2,
\]

required **820 matvecs**, beating the reported Poincaré result of 860.

### The \(\alpha=.95\) issue

The method actually applies

\[
T_\alpha=(1-\alpha)I+\alpha T.
\]

The center minimizes \(\|T\|\), not the actual asymptotic convergence factor of \(T_\alpha\).

Indeed,

\[
\|T_\alpha\|\le 1-\alpha+\alpha\|T\|.
\]

This upper bound favors \(\alpha=1\), not .95.

The empirical .95 improvement is real for the tested case, but it is not derived from the minimax argument.

### Lossless fallback is mislabeled

Step 4a lines 120–125 claim to optimize the sponge points. The code computes those points, then ignores them.

It simply returns

\[
c=\tfrac12(x_{\min}+x_{\max}),\qquad
\epsilon=\tfrac12(x_{\max}-x_{\min}).
\]

Consequently, every lossless `D1_Poinc` label is misleading. No Poincaré optimization occurs.

For lossless interior points the objective is degenerate anyway: \(|R|=1\) independently of the center.

---

## 2.6 Dyadic Factored Cesàro — PASS, but exactly equivalent to a known iteration

**Relevant lines:** Step 4a: 408–431; Step 4b: 80–99.

This is the most important mathematical distinction in the audit.

Define the affine map

\[
F(p)=Tp+b,
\qquad T=SR,\qquad b=2i\epsilon A_+^{-1}f.
\]

The code executes:

```python
q = p.clone()
for _ in range(steps):
    q = T(q) + rhs
p = 0.5 * (p + q)
```

Hence each stage is

\[
p\leftarrow\frac12\left(p+F^{2^k}(p)\right).
\]

**It does not apply the normalized Neumann polynomial directly to \(b\).**

Let \(p_*\) satisfy \(F(p_*)=p_*\). Then

\[
F^m(p)-p_*=T^m(p-p_*).
\]

Therefore a complete cycle gives

\[
e_{\rm new}
=\prod_{k=0}^{K-1}\frac{I+T^{2^k}}2e_{\rm old},
\]

where \(e=p-p_*\).

Using the elementary binary factorization,

\[
\boxed{
e_{\rm new}
=\frac1{2^K}\sum_{j=0}^{2^K-1}T^je_{\rm old}.
}
\]

Thus the polynomial acts on the **error**, not directly as the proposed solution.

Equivalently, writing \(L=2^K\),

\[
p_{\rm new}=\frac1L\sum_{j=0}^{L-1}F^j(p_{\rm old}).
\]

This is a restarted affine-orbit Cesàro average.

### Does it converge to the correct solution?

Yes, for the finite nonsingular passive problem under consideration.

If \(\|T\|\le1\) and \(1\notin\sigma(T)\), then for every eigenvalue,

\[
\left|\frac1L\sum_{j=0}^{L-1}\lambda^j\right|<1.
\]

The full-cycle error operator therefore has spectral radius below one.

However, eigenvalues sufficiently close to one produce extremely slow convergence. This explains why finite-budget failures are plausible.

The reported stalls do not prove mathematical divergence.

### Exact prior-art equivalence: restarted Halpern

Consider the ordinary Halpern iteration with fixed anchor \(a\):

\[
x_0=a,\qquad
x_m=\frac{a+mF(x_{m-1})}{m+1}.
\]

Because \(F\) is affine,

\[
x_m=\frac1{m+1}\sum_{j=0}^{m}F^j(a).
\]

Restarting every 127 applications is therefore mathematically identical to the K7 dyadic cycle.

I implemented that independent recurrence.

| Implementation | Matvecs | True residual |
|---|---:|---:|
| Saved dyadic K7 | 1,905 | \(9.8069\times10^{-9}\) |
| Independent dyadic K7 | 1,905 | \(9.8069063\times10^{-9}\) |
| Independent restarted Halpern, 127 | 1,905 | \(9.8069053\times10^{-9}\) |

**The new convergence mechanism disappears under this control.**

There is still an implementation advantage worth testing: one dyadic cycle needs only seven averaging operations, whereas straightforward Halpern performs 127 weighted updates.

That is a potential memory-bandwidth improvement, not a new error polynomial.

# 3. Baseline fairness audit

## 3.1 CBS16 was not given its actual minimax real center

**Severity: High**

Step 4a lines 72–74 label the real midpoint as Euclidean minimax.

That is correct for a purely real interval. It need not be correct for complex-valued material points with a strong imaginary sponge.

The actual objective is

\[
\min_{c\in\mathbb R}\max_x |K(x)-c|.
\]

For the seed-42 64³ lossy problem:

| Center choice | \(c\) | Maximum contrast |
|---|---:|---:|
| Report midpoint | 1,814.906 | 3,468.041 |
| Report Poincaré center | 905.691 | 3,165.131 |
| Actual real minimax | 278.163 | 3,097.684 |

I tested the corresponding corrected baselines.

### Independent CBS16 ablation

| Method | \(c\) | \(\epsilon\) | Matvecs |
|---|---:|---:|---:|
| Report CBS16 | 1,814.91 | 3,641.44 | 1,440 |
| CBS16 with Poincaré \(c\), valid shift | 905.69 | 3,323.39 | 1,260 |
| CBS16 actual real minimax, factor 1.05 | 278.16 | 3,252.57 | 1,220 |
| CBS16 actual real minimax, factor 1.015 | 278.16 | 3,144.15 | **1,160** |
| Vettenburg–Vellekoop-style complex bias | \(1782.47+1561.6i\) | 2,279.95 | **960** |
| D1 | 905.69 | 1,317.54 | **440** |

All passing cases were checked against \(10^{-8}\).

The complex-bias control uses the smallest enclosing Euclidean circle and the published normalized contrast choice of .95.

**Conclusion:** D1 retains a genuine stationary-iteration advantage here, but the reported control exaggerates its magnitude.

The matvec advantage falls from

\[
1440/440=3.27
\]

to

\[
960/440=2.18
\]

against the stronger tested complex-bias control.

### What if CBS16 gets exactly the same Poincaré pair?

I tested that too.

At \(c=905.69,\epsilon=1317.54\), CBS16 fixed-point reached a residual of approximately

\[
1.57\times10^{11}
\]

after only 40 iterations.

That shift violates the classical CBS16 contrast condition. Giving both methods identical numerical parameters is not necessarily a fair comparison when their admissible parameter domains differ.

The correct comparison is independently optimized parameters under equally strong tuning budgets.

---

## 3.2 Mixed-precision Krylov stopping bug

**Severity: Critical**

Step 4b lines 43, 61 and 78:

```python
tol=min(1e-9, true_tol*0.3)
```

For the intended MP inner tolerances:

| Requested inner tolerance | Actual recursive Krylov tolerance |
|---|---:|
| \(10^{-3}\) | \(10^{-9}\) |
| \(10^{-4}\) | \(10^{-9}\) |
| \(10^{-8}\) | \(10^{-9}\) |

The fixed-point solvers instead check the requested inner residual directly.

Consequently, CBS16-BiCGSTAB, SL-BiCGSTAB and Cayley-BiCGSTAB are driven toward substantially tighter recursive residuals than necessary.

This is particularly inappropriate in complex64, where the recursively updated residual can differ substantially from the explicitly recomputed one.

### Independent correction experiment

I changed only the inner Krylov tolerance expression in memory to `0.3*true_tol`, retaining the outer double-precision acceptance criterion.

**64³, seed 42, inner tolerance \(10^{-4}\):**

| Solver | Original CPU matvecs | Corrected CPU matvecs | Corrected final residual |
|---|---:|---:|---:|
| SL-right BiCGSTAB | 2,442 | **1,314** | \(8.97\times10^{-10}\) |
| CBS16 BiCGSTAB | 1,382 | **674** | \(5.25\times10^{-9}\) |
| Cayley BiCGSTAB | 944 | **480** | \(4.68\times10^{-9}\) |
| D1 fixed-point | 460 | 460 | \(4.21\times10^{-9}\) |

**128³, inner tolerance \(10^{-3}\):**

| Solver | Saved GPU matvecs | Corrected CPU matvecs | Corrected final residual |
|---|---:|---:|---:|
| SL-right BiCGSTAB | 3,426 | 2,073 | \(1.56\times10^{-11}\) |
| CBS16 BiCGSTAB | 1,527 | 899 | \(6.90\times10^{-11}\) |
| Cayley BiCGSTAB | 1,036 | **641** | \(1.43\times10^{-10}\) |
| D1 | 560 | **560** | \(3.81\times10^{-10}\) |

The 128³ columns involve different hardware and, for some saved baselines, different requested inner tolerances. They are diagnostic, not an isolated GPU speed measurement.

The controlled 64³ CPU experiment alone establishes the confound.

**The reported MP Krylov speedup factors must be withdrawn pending corrected GPU measurements.**

---

## 3.3 The claimed synchronization counts are false

**Severity: High**

Step 4a `bicgstab_gpu`, lines 227–273.

| Line | Operation requiring scalar extraction |
|---:|---|
| 239 | `rho.item()` |
| 246 | `rv.item()` |
| 251 | `norm(s).item()` |
| 257 | `tt.item()` |
| 261 | `vdot(t,s).item()` |
| 266 | Additional residual norm every tenth iteration |

This is normally **five host scalar extractions per complete BiCGSTAB iteration**, plus periodic monitoring, not two.

Likewise:

- Fixed-point methods synchronize during residual checks.
- Dyadic K7 synchronizes at selected stage boundaries.
- CGS2-GMRES transfers its coefficient vector to CPU and extracts a norm each Arnoldi step.
- Anderson acceleration transfers the Gram matrix to CPU.

The claimed “zero sync” characterization is only defensible for the arithmetic between checkpoints.

The GPU implementation is not a competitive demonstration of synchronization-minimized Krylov methods.

---

## 3.4 CBS16 does unnecessary work inside its timed loop

Step 4a line 363 and Step 4b line 51 repeatedly evaluate:

```python
(1.0 - g)
(V - 1j * eps)
```

Both are invariant.

The Cayley implementation explicitly precomputes `S0` and `RV` before timing.

CBS16 could likewise precompute its analogous coefficients and use fused pointwise operations.

This matters for a bandwidth-sensitive GPU. It does not explain the entire matvec difference, but it contaminates wall-clock attribution.

---

## 3.5 Why did 128³ FP64 take both 2,374.6 and 1,577.3 ms?

There are actually **three** recorded timings.

| Source | Matvecs | Residual | Time |
|---|---:|---:|---:|
| Step 4b `128_lossy` | 480 | \(6.8421763367\times10^{-9}\) | 2,422.22 ms |
| Step 4c first FP64 solve | 480 | \(6.8421763367\times10^{-9}\) | 2,374.62 ms |
| Step 4c later FP64 suite | 480 | \(6.8421763367\times10^{-9}\) | **1,577.32 ms** |

The numerical outputs match exactly.

The timing discrepancy is **50.55%** between the two Step 4c runs.

### Most plausible explanation

Step 4c line 21 runs the first solver without explicit warmup. Line 49 runs the later solver after several large FFT workloads.

Possible causes include FFT planning, runtime initialization, device clocks, caching or external contention.

The saved artifacts cannot distinguish them.

There is corroborating evidence of timing contamination in Step 4b:

| Case | CBS16 time | Time/matvec |
|---|---:|---:|
| 32³ lossy, first method | 5,983.32 ms | 7.123 ms |
| 32³ lossless | 281.44 ms | 0.120 ms |
| 48³ lossy, first method | 4,416.04 ms | 3.680 ms |
| 48³ lossless | 827.39 ms | 0.207 ms |

Those discrepancies are incompatible with treating these measurements as stable steady-state throughput.

### Effect on the headline comparison

| Comparator | Using 1,577.32 ms | Using 2,374.62 ms |
|---|---:|---:|
| CBS16 FP64 | 3.71× | 2.46× |
| Cayley FP05 | 2.59× | 1.72× |
| Cayley BiCGSTAB | 1.46× | **0.97×** |

Using the earlier timing actually reverses the last comparison.

Neither number should be selected as authoritative without repeated, randomized, warmed measurements.

---

# 4. Prior-art and novelty audit

## 4.1 The existing rejection of Cayley novelty is directionally correct, but its citations are imprecise

[Jakobsen (2026), arXiv:2604.20282](https://arxiv.org/pdf/2604.20282) develops a Cayley-transform analysis of CBS using a self-adjoint background resolvent.

However, equations 14–17 analyze the classical Osnabrugge multiplier. They are not, by themselves, publication of the exact rational `CBS-unit` multiplier used in this project.

Similarly, [Vettenburg & Vellekoop, arXiv:2207.14222](https://arxiv.org/pdf/2207.14222) develop a general split preconditioner with

\[
\Gamma=(L+I)(I-V)^{-1}\alpha^{-1},
\]

including complex-valued background optimization.

That is related but does not justify automatically identifying every rational Cayley splitting with their specific preconditioner.

The stronger prior-art connection is classical reflected-resolvent splitting.

For the accretive operators

\[
P=-iH/\epsilon,\qquad Q=-iV/\epsilon,
\]

the reflected resolvents satisfy

\[
2(I+P)^{-1}-I=-S,
\]

\[
2(I+Q)^{-1}-I=-R.
\]

Their product is exactly \(SR\).

Thus the solver is a Peaceman–Rachford reflection product, and its relaxed version is standard Douglas–Rachford/Krasnosel'skii–Mann territory.

See [Giselsson & Boyd, Section 3](https://arxiv.org/pdf/1410.8479).

**Novelty verdict: rejected at the operator level.**

---

## 4.2 Survivor A: Poincaré center + \(\alpha=.95\)

### Direct prior art: ADI rational minimax shifts

This is the strongest missing citation.

[Benner, Li & Truhar (2009), *On the ADI Method for Sylvester Equations*, equation (3.2)](https://cscproxy.mpi-magdeburg.mpg.de/mpcsc/benner/pub/BenLiTru08.pdf) give the minimax problem

\[
\min_{\alpha_j}\max_{x\in E}
\prod_j\left|\frac{x-\alpha_j}{x+\overline{\alpha_j}}\right|.
\]

Take a single shift and rotate the upper half-plane into the left half-plane:

\[
x=iz,\qquad \alpha=i(c+i\epsilon).
\]

The objective becomes exactly

\[
\min_{c,\epsilon}
\max_z
\left|\frac{z-c-i\epsilon}{z-c+i\epsilon}\right|.
\]

**This is the proposed Poincaré objective.**

It is not merely analogous. It is the same one-shift rational minimax problem under a change of coordinates.

Other direct connections:

- Osnabrugge 2016: minimizing contrast through the real reference wavenumber.
- Vettenburg–Vellekoop: optimizing a complex-valued reference through the smallest enclosing Euclidean circle.
- Standard hyperbolic minimum-enclosing-ball geometry.
- Relaxed Douglas–Rachford parameter selection.

I did not establish a prior publication using this exact combination on precisely this Helmholtz benchmark.

That leaves possible **application-level novelty**, not mathematical novelty.

The selection of .95 remains ordinary empirical tuning.

---

## 4.3 Survivor B: Dyadic Factored Cesàro–Cayley

Three established results undermine the algorithmic novelty claim.

### 1. Kirk iteration, 1971

[W. A. Kirk, *On successive approximations for nonexpansive mappings in Banach spaces*](https://doi.org/10.1017/S0017089500001063) studies iterations formed by convex combinations of powers of a nonexpansive mapping.

The proposed full-cycle method is an equal-weight instance of that construction.

### 2. Halpern iteration for affine operators

[Contreras & Cominetti, *Optimal error bounds for nonexpansive fixed-point iterations in normed spaces*, Section 4.2, Proposition 4.5](https://arxiv.org/pdf/2108.10969) explicitly derive the affine-map Halpern weights \(k/(k+1)\).

Those are exactly the weights in the independent recurrence that reproduced K7.

### 3. Restarted reflected Halpern methods

[Liu, Cao, Yin & Wen, *Restarted Reflected Halpern Acceleration for Augmented Primal-Dual Methods*](https://arxiv.org/abs/2606.16552) provide close contemporary precedent for restarting Halpern acceleration on reflection-based operators.

Their application is different, but the general acceleration concept is established.

### What is potentially original?

The specific use of the binary factorization to reduce full-vector averaging operations in a GPU Helmholtz solver may be a worthwhile implementation contribution.

I did not establish an earlier paper implementing precisely this GPU schedule.

It is **not** a new polynomial, a new fixed-point method, or a new general convergence theorem.

It is also not classical Chebyshev semi-iteration: its polynomial has uniform Cesàro coefficients rather than Chebyshev minimax coefficients.

# 5. Complete headline-number verification

## 5.1 Sections 1–3 of `report.md`

| Report line | Claim | Audit |
|---:|---|---|
| 15 | Operator error ≤ \(5.0\times10^{-16}\) | **Slightly false:** maximum \(5.01725\times10^{-16}\) |
| 15 | Cayley error ≤ \(1.0\times10^{-14}\) | **Slightly false:** maximum \(1.01378\times10^{-14}\) |
| 15 | CBS error ≤ \(9.8\times10^{-15}\) | Correct |
| 16 | LU 3,323.5 / 17,290.9 / 35,178.8 ms | Correct |
| 16 | Exponent 5.88 | Correct fitted value: 5.87691 |
| 16 | 3.5 hours / 8.7 days | Correct extrapolation arithmetic; unsupported prediction |
| 17 | FFT rates .080/.163/.641/1.700 ms | Correct |
| 20 | Bare CBS spectral radius 1.049 | Reproduced |
| 20 | CBS norm .9986, radius .99836 | Reproduced |
| 20 | CBS norm 4.95 at .40 | Reproduced; actual radius 3.74879 |
| 20 | CBS 1,440 / 502.7 ms | Correct Step 4a; Step 2 recorded 538.96 ms |
| 21 | Similarity \(2.94\times10^{-16}\) | Reproduced |
| 21 | GMRES differences 0–2 matvecs | Correct for the eight stated ratios |
| 22 | 2.585 vs .279 ms/mv, 9.3× | Correct selected measurements |
| 22 | CGS2 2.21 ms/mv | **Unsupported:** saved lossy control is 2.741 ms/mv |
| 22 | BiCGSTAB two syncs/iteration | **False** |
| 25 | Five hypotheses tested | Inconsistent: table contains six named mechanisms |
| 29 | 1,240 → 800 → 440 | Correct |
| 29 | 137.4 ms; 3.66× / 6.17× | Correct from Step 4a |
| 30 | K7 1,905 / 439.9 ms / \(9.81\times10^{-9}\) | Correct |
| 30 | 1.98× vs 871.5 ms | Correct for recorded timing |
| 31 | 75.8 ms, 1.76× | Correct against 133.28 ms |
| 31 | 566.0 ms, \(3.81\times10^{-10}\) | Correct |
| 32 | Cyclic PR 580 / 236.6 vs 480 / 142.9 | Correct |
| 33 | Sigma split 1,260–1,300 | Missing from saved JSON; independently reproduced |
| 34 | Gauge switching \(1.37\times10^{-3}\) | **Not supported by supplied artifacts** |

The small rounding violations on line 15 are scientifically immaterial, but the literal inequalities are inaccurate.

### LU extrapolation problem

The adjacent fitted exponents are approximately:

- 16→20: **7.39**
- 20→24: **3.90**

Fitting three timings and projecting to 128³ cannot support a reliable wall-clock prediction.

The reported extrapolation is not an experimentally demonstrated LU wall.

---

## 5.2 All three-seed 64³ numbers

Actual saved values, in `matvecs / milliseconds`:

| Solver | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| SL-right | 1097 / 804.57 | 2043 / 1444.12 | 1015 / 856.46 |
| CBS16 FP | 1440 / 509.34 | 1440 / 554.52 | 1300 / 447.18 |
| CBS16 BiCG | 675 / 501.67 | 777 / 726.22 | 685 / 504.93 |
| Cayley .50 | 1240 / 379.64 | 1400 / 435.20 | 1080 / 320.47 |
| Cayley BiCG | 433 / 312.63 | 481 / 393.04 | 363 / 288.74 |
| **D1 .95** | **440 / 136.75** | **600 / 203.40** | **440 / 128.95** |

Report lines 39–45 accurately transcribe the iteration counts and rounded timings.

The precise speedup ranges are:

| Comparator | Report | Recalculated |
|---|---:|---:|
| CBS16 FP | 2.73–3.72× | 2.73–3.72× |
| SL-right | 5.88–7.11× | **5.88–7.10×** |
| Cayley BiCG | 1.94–2.28× | **1.93–2.29×** |

Minor arithmetic errors, not material fabrication.

---

## 5.3 Stress tests and scaling

Report lines 46–50:

| Claim | Audit |
|---|---|
| Extreme lossy D1 860 / 290.8 | Correct |
| CBS16 1,740 / 651.5 | Correct |
| Cayley .50 2,660 / 807.3 | Correct |
| Cayley BiCG 1,145 / 783.3 | Correct |
| SL failed at .0665 | Correct |
| Layered lossy D1 400 / 118.8 | Correct |
| Scaling D1 380→420→440→480 | Correct |
| Scaling CBS16 840→1200→1440→1540 | Correct |
| Lossless K7 1666→2794→1905→2476 | Correct |
| Stated failure sequences | Correct at the imposed budgets |

The \(27\times\) DOF increase and \(1.26\times\) iteration increase are arithmetically correct.

They do not establish general wavenumber-independent convergence. The study uses one geometry realization, one source family, fixed material absorption, and four grid sizes.

The 128³ experiment is not part of that same constant-PPW sequence: \(128/24\ne4\).

---

## 5.4 All 128³ lossy headline measurements

Report lines 53–63.

| Method | Matvecs | Saved ms | Saved residual | Audit |
|---|---:|---:|---:|---|
| CBS16 FP64 | 1,560 | 5,846.19 | \(8.53e{-9}\) | Correct |
| Cayley .50 FP64 | 1,300 | 4,088.30 | \(9.73e{-9}\) | Correct |
| Cayley BiCG FP64 | 517 | 2,303.80 | \(6.07e{-9}\) | Correct |
| D1 FP64 | 480 | 1,577.32 | \(6.84e{-9}\) | Correct, selected fastest run |
| SL MP | 3,426 | 7,118.85 | \(3.35e{-10}\) | Correct, different configuration |
| CBS16 MP 4b | 1,580 | 1,799.57 | \(7.17e{-9}\) | Correct |
| CBS16 MP 4c | 1,780 | 2,753.12 | \(8.02e{-10}\) | Correct |
| Cayley BiCG MP 4c | 1,036 | 1,848.15 | \(7.21e{-10}\) | Correct |
| Cayley .50 MP 4c | 1,480 | 1,434.72 | \(7.43e{-10}\) | Correct |
| **D1 MP 4c** | **560** | **565.95** | **\(3.81e{-10}\)** | **Correct** |

The stated ratios of 12.6×, 10.3×, 3.18× and 3.27× are arithmetically reproducible from those selected entries.

They are not equally defensible comparisons.

### Selective reporting

The report uses the faster Step 4b CBS16 MP result but the slower Step 4c Cayley-BiCG MP result.

Step 4b Cayley-BiCG MP achieved exactly the same 1,036 matvecs and residual in **1,718.69 ms**, making the corresponding ratio **3.04×**, not 3.27×.

More importantly:

- Step 4b uses `inner_tol=1e-4`.
- Step 4c uses `inner_tol=1e-3`.
- Step 4c omits SL and CBS16-BiCG entirely.
- Step 4b D1 MP actually failed at 3,500 matvecs with residual \(1.2836\times10^{-4}\).

The later D1 recovery is valid. The comparison suite was not rerun comprehensively after the recovery.

---

## 5.5 Break points

Report lines 65–68 are numerically accurate.

| Case | Verified result |
|---|---|
| 128³ lossless Cayley BiCG MP | 5,999 / 9,827.03 ms / \(6.3416e{-9}\) |
| 128³ lossless K7 MP | 6,000 / \(1.8884e{-5}\) |
| 128³ lossless CBS16 MP | 6,000 / \(5.2816e{-4}\) |
| Extreme lossless Cayley BiCG | 4,059 / 2,913.79 ms |
| Extreme lossless CBS16 BiCG | 5,427 / 5,310.60 ms |
| Extreme lossless K7/K8 | \(1.2259e{-4}\) / \(6.7427e{-5}\) |
| Weak sponge CBS16/Cayley BiCG | 2,075 / 2,543 matvecs |
| Weak sponge K7 | \(1.1108e{-8}\) |
| Smooth lossless Cayley .50 | 340 / 101.84 ms |
| Smooth lossless K7 | 825 / 191.21 ms |

### Omitted negative result

The layered lossless case is absent from the conclusion even though it contradicts the broad rule recommending K7 for moderate lossless media.

| Method | Matvecs | ms |
|---|---:|---:|
| **Cayley .50** | **900** | **268.23** |
| K7 | 1,143 | 291.00 |
| K8 | 1,657 | 397.31 |
| D1 .95 | 1,580 | 497.66 |

Another omitted result: the 64³ lossless K7 mixed-precision run misses the target at 3,500 matvecs, reaching \(1.401\times10^{-8}\).

The regime-selection rule is less reliable than presented.

# 6. Remaining code-level findings

| File and lines | Finding | Severity |
|---|---|---|
| Step 0: 5–11, 109–176 | Contradictory exploratory comments and incorrect intermediate formulas remain in the artifact. Executed principal identities are correct. | Low |
| Step 1: 76–83 | Comment claims comparison against `spsolve`; shifted inverse is actually checked by FFT round-trip. | Medium |
| Step 1: 62 | `operator_verify` remains an empty JSON array. | Low |
| Step 2: 93–208 | Complex GMRES rotations and orthogonalization are fundamentally consistent; happy-breakdown handling is incomplete. | Low |
| Step 2: 241–324 | FFT accounting omits true-residual checks and some recovery evaluations. | Medium |
| Step 2 JSON | Contains literal `Infinity`, invalid under strict JSON. | Low |
| Step 4a: 75–79 | Background “mode” is actually a tenth percentile; `k02_override` is computed but not propagated. | Medium |
| Step 4a: 81–119 | Poincaré preprocessing excluded from timing. | High |
| Step 4a: 148–225 | CGS2 is not synchronization-free; CPU coefficient handling remains. | Medium |
| Step 4a: 227–273 | Recursive stopping with only final true-residual validation; no residual replacement or recovery after premature termination. | High |
| Step 4a: 275–323 | Anderson implemented but absent from the executed suite. | Medium |
| Step 4a: 432–454 | Cyclic PR formula preserves the correct fixed point; parameter sweep is small. | Low |
| Step 4a: 455–472 | Sigma splitting algebra is correct; no calls in the saved suite. | Medium |
| Step 4a: 473–500 | Gauge transformation is correct; no executed gauge-switch specification supports the reported number. | Medium |
| Step 4a: 518–549 | Several advertised controls are never invoked, including SL CGS2 and Cayley Anderson. | High |
| Step 4b: 18–19 | Advertised FP64 checking arguments are unused. Final outer validation nevertheless works. | Low |
| Step 4b: 107–150 | Outer refinement is correct; inner convergence status is ignored if the returned correction is finite. | Medium |
| Step 4b: 125–150 | `outer` counts loop entries, potentially overstating completed corrections when the remaining budget is exhausted. | Medium |
| Step 4c: 21–52 | No proper repeated warmup-controlled timing protocol. | High |
| Step 4c: 24–31 | Critical MP controls dropped from the corrected experiment. | High |

### The “zero extra FLOPs” claim

False as an end-to-end characterization.

I separately timed only the existing center-search implementation, excluding problem generation:

| Grid | CPU preprocessing observed |
|---|---:|
| 64³ | 25–32 ms |
| 128³ | 229–248 ms |

These are diagnostic CPU measurements, not additional measured GPU solver times.

The search is especially problematic for continuously varying absorbing media because the number of distinct rounded material points can become large.

The accurate claim is **no additional FFTs per stationary iteration once the parameters have been selected**.

Likewise, the one-buffer claim is not representative of the actual PyTorch implementation, which maintains coefficient arrays, solution state, RHS and FFT temporaries.

# 7. Final classification

| Component | Finding |
|---|---|
| Discrete PDE implementation | Correct |
| Corrected CBS16 algebra | Correct |
| Cayley identity | Correct |
| Final residual acceptance | Correct |
| Poincaré minimax derivation | Correct |
| Exact Poincaré optimization | Incorrect |
| Poincaré mathematical novelty | Rejected |
| Necessity of the optimized center | Contradicted by independent controls |
| Dyadic convergence mechanism | Correct |
| Dyadic mathematical novelty | Rejected through Halpern/Kirk equivalence |
| Dyadic implementation novelty | Unresolved, potentially narrow |
| GPU timing reproducibility | Insufficient |
| Baseline fairness | Failed |
| General solver superiority | Unsupported |

## The single sharpest killer test

**Run one preregistered, blinded, equal-budget GPU tournament against the mathematically equivalent and stronger controls.**

Use previously unseen inclusion seeds and source positions, including lossy, weakly absorbing and lossless cases. Freeze all tuning rules before evaluating them.

The mandatory competitors are:

1. Reported Poincaré D1.
2. Search-free fixed and endpoint-derived Cayley parameters, with matched relaxation.
3. Complex-bias Vettenburg–Vellekoop CBS with appropriately optimized shift and relaxation.
4. Corrected, synchronization-minimized CBS16, SL and Cayley BiCGSTAB.
5. Dyadic K7.
6. Ordinary restarted Halpern with the identical anchor, operator and 127-step restart length.

Require identical final FP64 residual certification, separate preprocessing and solve times, randomized execution order, warm FFT plans, repeated measurements and recorded failures.

The decisive question is:

> **After removing parameter, stopping-rule and GPU implementation advantages, does either proposed mechanism deliver a reproducible advantage over its closest existing equivalent?**

If D1 cannot beat simple predetermined shifts, abandon the Poincaré discovery claim.

If K7 cannot beat equivalent restarted Halpern in wall time, abandon that discovery claim too.

If either survives, the defensible contribution is an efficient Helmholtz-specific implementation or parameter-selection technique.

---

**Final verdict: `BASELINE_CONFOUND`.**

The experiment contains genuine numerical performance improvements. It does not currently establish that those improvements arise from the claimed inventions.