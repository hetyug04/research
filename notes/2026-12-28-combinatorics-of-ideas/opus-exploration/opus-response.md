I found something you can use today. Below are the method, a worked example on your looped-net problem, and a measurement script. One limitation up front: file writes were denied in this session (it's in "don't ask" mode), so nothing was saved to the working directory. Everything is here instead, and the script has never been run because I had no shell.

## 1. The method: a two-column table

The clearest primary source on the Alpöge–Claude proof shows how the combination actually happened. In his exposition ([Banks, arXiv 2612.09198](https://arxiv.org/abs/2612.09198)), §2.2 puts the new proof next to an old solved one in a two-column table:

- **The old proof:** Stepanov's proof of the Riemann hypothesis for curves over finite fields.
- **The table:** each row says what plays the same role in the new setting.

What the source says:
- "The analogy is Alpöge's own." Alpöge's note calls the argument "a descendant of Stepanov's."
- One row had nothing to fill it: "the integers offer no evident notion of multiplicity." The substitute is that "a chain of lifts imitates vanishing to high order."
- The chain length mirrors a number in the old proof. Stepanov's order of vanishing is about √q, so the new proof uses about √X theta lifts. "The suggestion to take a chain of about √X lifts came from Claude."
- Banks marks the table as heuristic: "every correspondence asserted here is an analogy and not a statement of the Lean source."
- He also says where the analogy breaks: "The analogy ends at the Frobenius map." A curve has one Frobenius map, but over ℚ every prime has its own. The proof handles this with a separate twist for each prime, and "We do not know whether the twist must vary."
- The actual proof still needed four bodies of known theory and three long theorems (his Figure 1).

What I take from this (my inference): the table didn't produce the proof. It pointed at the one missing piece and fixed the key parameter. That is the useful, repeatable part, and you can do it in an afternoon.

**The steps:**
1. **Restate the problem with no domain words.** Write down only the math object and the quantity you measure.
2. **Search using those bare words** to find a field that already solved a problem about the same object.
3. **Make the table.** Each row pairs something in the solved problem with what plays that role in yours.
4. **Use the rows that fill cleanly.** Each one gives you a known tool or a prediction for free. A row that won't fill is the real research question.
5. **Check one prediction cheaply,** and write down where the table breaks.

I chose this over cataloging papers or building a benchmark because it starts from a problem you're actually stuck on and ends in a check you can run.

## 2. Worked example: your looped net

**Step 1, bare words.** You repeat a map z ← F(z; W) until it reaches a fixed point z\*. You add Gaussian noise ΔW either to every entry of W, or only to the entries where W ≠ 0. You measure how much the state changes as a function of the step count t.

**Step 2, what the search found.** Searching "stability radius" and "sparsity pattern" instead of "looped net" leads to an existing literature on this exact distinction:
- **Control theory:** perturbations that may change any entry ("unstructured") versus perturbations limited to a fixed set of entries ("structured"). The structured stability radius goes back to Hinrichsen and Pritchard (1986). [Zhang et al. (Pasqualetti), *On the real stability radius of sparse systems*](https://arxiv.org/html/1810.10578) treats sparsity patterns directly.
  - Their 2×2 example: allowing all four entries to change gives a radius of 0.5159. Allowing only the diagonal gives 0.5653.
  - Their footnote shows a pattern where "no perturbation with the given sparsity structure can make the system unstable."
- **Ecology:** [May 1972](https://gwern.net/doc/sociology/1972-may.pdf) (Nature 238:413). I read the original page. A random system is stable if α < (nC)^(-1/2), where C is the fraction of nonzero entries and α is the typical interaction strength. His eq. 7 says systems with equal α²C have similar stability.
- **Random matrices:** [Bandeira & van Handel](https://arxiv.org/abs/1408.6185) show the spectral norm of a matrix with independent entries is set by the largest row ℓ2 norm (plus a √log n term). For sparse noise, that norm scales with √(number of nonzeros per row), not √n.
- **Looped models:** [Krishna et al. 2026](https://arxiv.org/abs/2609.26487) find that recursive models, once they solve a task, contract along the direction they are moving in, while "the same local Jacobian retains strongly expanding directions."

**Step 3, the table.**

| Solved setting (control theory / ecology / linear algebra) | Your looped net |
|---|---|
| Stable matrix A, all eigenvalues inside the unit circle | J = ∂F/∂z at z\* |
| Powers Aᵗ; the perturbation sum Σₖ Jᵏb | Extra loop steps |
| Unstructured perturbation (any entry) | Dense weight noise |
| Perturbation restricted to a sparsity pattern | Noise only on nonzero weights |
| Connectance C; equal α²C means similar stability | Density of W; per-entry σ is **not** a matched size |
| Stability radius: the smallest perturbation that pushes an eigenvalue to modulus 1 | The noise level at which "more steps" starts to hurt |
| **No counterpart:** in those papers, A itself is perturbed | You perturb W. J changes as diag(φ′)·ΔW, and z\* moves too |

**Step 4, what the combination gives.** Two known facts combine into a prediction (the combination is my inference; each fact is standard):

1. **Eigenvalues depend only on cycles.** The eigenvalues of J depend only on the cycles in the directed graph of J's nonzero entries (the determinant expands over cycle covers). Noise on existing nonzeros can only reweight cycles that already exist. Noise on the zeros can create new feedback loops.
2. **First-order eigenvalue sensitivity.** For a simple eigenvalue, the first-order change is dλ = Σᵢⱼ Gᵢⱼ ΔJᵢⱼ, where G = ȳxᵀ/(yᴴx), and x and y are the right and left eigenvectors. When J is far from normal (it has strong one-way chains), G can be large exactly at zero positions. Noschese & Pasquini (2006) compare this zero-structured sensitivity with the usual kind. I found only their abstract; the formula above is my own derivation.

Then the iteration finishes the story. If the noise pushes |λ| close to 1, the error Σₖ Jᵏb keeps growing for about 1/(1−|λ|) steps, long after the clean net has converged. If |λ| passes 1, the error grows without limit. Noise that stays on the support moves λ much less, so its curve stays flat.

**A toy example, computed by hand:** W = [[0.5, 10], [0, 0.4]], with the loop z ← Wz + x and x = (1, 1). The nonzeros form an upper triangle, so the graph has no cycles except self-loops.
- **Eigenvalue sensitivity:** G for λ = 0.5 is [[1, 0], [100, 0]]. 99.99% of the sensitivity sits on the one zero entry, (2,1).
- **Noise ε at (2,1):** λ = 0.45 + √(0.0025 + 10ε).
  - ε = 0.02 gives λ = 0.90.
  - ε = 0.029 gives λ ≈ 0.991.
  - ε = 0.03 gives λ = 1.
- **Noise on the support:** an entry change of size ε moves λ by at most ε (diagonal) or not at all (off-diagonal). Reaching |λ| = 1 needs ε = 0.5, about 17 times more.
- **Fixed-point shift at size 0.02:** about 200% with ε at (2,1); 4% on (1,1); 0.2% on (1,2).
- **Steps:** the clean loop converges by about step 15. With ε = 0.029 at (2,1), the perturbed loop needs about 110 steps. Its deviation from the clean run grows about 7× between steps 15 and 240, while support-only noise stays flat after about step 15.

That matches your signature. But I built this example to show the mechanism; it is not evidence about your network.

**The row with no counterpart (your actual research question).** Map weight noise to Jacobian noise, ΔJ ≈ diag(φ′(a\*))·ΔW, and ask whether the trained net's sensitivity G lies mostly off the support.
- For ReLU nets, z\* moving doesn't change J to first order.
- For smooth activations it does, and you'd need to add that term.

## 3. The check

There are three explanations, and each predicts something different:
- **(A) Size.** At the same per-entry σ, dense noise has about √(1/density) times the spectral norm of support noise.
- **(B) Location.** The zeros close new feedback loops.
- **(C) Near-marginal mode.** J has an eigenvalue near 1, which dense noise excites.

Run four masks, scaled to the **same spectral norm**:
- dense
- support
- zeros-only
- random entries, same count as the support

| What you see | What it means |
|---|---|
| Curves coincide once the norms match | (A). The original comparison mostly measured size. |
| zeros-only and dense grow, support stays flat, f_S ≪ √density | (B) |
| Top \|λ\| of the clean J is already ≈ 1, and every mask grows somewhat | (C). Check the state residual, not just the output. |
| Growth rises and then levels off, while ρ(J′) < 1 | Short-term growth from expanding directions (as in Krishna et al.), not instability |

The script measures:
1. The fixed-point residual and the top eigenvalues.
2. f_S, the share of the top eigenvalue's sensitivity that falls on nonzero weights.
3. The norm ratio between masks at equal σ.
4. Curves at matched norm, plus the spectral radius of the perturbed net at its own fixed point.

```python
# probe_looped.py -- UNTESTED (never run). Needs torch>=2.0, numpy, scipy.
# You supply step(z, x, params)->z_next, params (dict of tensors), the weight name, x, z0.
import numpy as np, scipy.linalg as sla, torch
from scipy.sparse.linalg import LinearOperator, eigs
from torch.func import jvp, vjp

@torch.no_grad()
def run(step, P, x, z0, T, keep=()):
    z, saved = z0, {}
    for t in range(1, T + 1):
        z = step(z, x, P)
        if t in keep: saved[t] = z.clone()
    return z, saved

@torch.no_grad()
def fixed_point(step, P, x, z0, T):
    z, _ = run(step, P, x, z0, T)
    return z, ((step(z, x, P) - z).norm() / (z.norm() + 1e-12)).item()

def matnorm(D, kind):
    M = D.reshape(D.shape[0], -1)            # conv kernels: (out, in*k*k) as a proxy
    return torch.linalg.matrix_norm(M, ord=2 if kind == "spec" else "fro")

def eig_left_right(step, P, x, zs, k=6, dense_max=3000):
    """top-k eigenvalues of J at zs; right vecs X, and Wl with Wl^T J = lam Wl^T"""
    n, shape, dt = zs.numel(), zs.shape, zs.dtype
    f = lambda z: step(z, x, P)
    if n <= dense_max:
        Jm = torch.autograd.functional.jacobian(lambda v: f(v.reshape(shape)).reshape(-1),
                                                zs.reshape(-1)).detach().cpu().double().numpy()
        lam, vl, vr = sla.eig(Jm, left=True, right=True)
        i = np.argsort(-np.abs(lam))[:k]
        return lam[i], vr[:, i], np.conj(vl[:, i])
    _, vjp_fn = vjp(f, zs)
    T = lambda v: torch.as_tensor(v, dtype=dt, device=zs.device).reshape(shape)
    mv  = lambda v: jvp(f, (zs,), (T(v),))[1].reshape(-1).detach().cpu().double().numpy()
    rmv = lambda v: vjp_fn(T(v))[0].reshape(-1).detach().cpu().double().numpy()
    lam, X  = eigs(LinearOperator((n, n), matvec=mv,  dtype=np.float64), k=k, which="LM")
    mu,  Wl = eigs(LinearOperator((n, n), matvec=rmv, dtype=np.float64), k=k, which="LM")
    pair = [int(np.argmin(np.abs(mu - l))) for l in lam]
    i = np.argsort(-np.abs(lam))
    return lam[i], X[:, i], Wl[:, [pair[j] for j in i]]

def spectral_radius(step, P, x, zs):
    return float(np.abs(eig_left_right(step, P, x, zs, k=3)[0]).max())

def _bilinear(step, P, x, zs, u, v):          # u^T J(P) v, differentiable in P
    z = zs.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(step(z, x, P), z, grad_outputs=u, create_graph=True)
    return (g * v).sum()

def eig_sensitivity(step, params, name, x, zs, xv, wv):
    """G with dlam ~= sum(G*dW), state held at zs (exact 1st order for ReLU)."""
    W = params[name].detach().clone().requires_grad_(True); P = dict(params); P[name] = W
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=zs.dtype, device=zs.device).reshape(zs.shape)
    xr, xi, wr, wi = T(xv.real), T(xv.imag), T(wv.real), T(wv.imag)
    s_re = _bilinear(step,P,x,zs,wr,xr) - _bilinear(step,P,x,zs,wi,xi)
    s_im = _bilinear(step,P,x,zs,wr,xi) + _bilinear(step,P,x,zs,wi,xr)
    gr = torch.autograd.grad(s_re, W, retain_graph=True, allow_unused=True)[0]
    gi = torch.autograd.grad(s_im, W, allow_unused=True)[0]
    to = lambda g: (g if g is not None else torch.zeros_like(W)).detach().cpu().double().numpy()
    return (to(gr) + 1j * to(gi)) / complex(np.dot(wv, xv))

def make_masks(W, thr=0.0, seed=0):
    s = W.abs() > thr; k = int(s.sum())
    r = torch.zeros(W.numel(), dtype=torch.bool)
    r[torch.randperm(W.numel(), generator=torch.Generator().manual_seed(seed))[:k]] = True
    return {"dense": torch.ones_like(s), "support": s, "zeros_only": ~s,
            "random_same_size": r.reshape(W.shape).to(W.device)}

def probe(step, params, name, x, z0, T_conv, T_list, target=None, norm="spec",
          seeds=range(8), thr=0.0):
    W = params[name]; masks = make_masks(W, thr)
    dens = masks["support"].float().mean().item()
    zs, res = fixed_point(step, params, x, z0, T_conv)
    lam, X, Wl = eig_left_right(step, params, x, zs)
    print(f"[{name}] density={dens:.3f}  residual@T={T_conv}: {res:.2e}  top|lam|={np.round(np.abs(lam),4)}")
    G = eig_sensitivity(step, params, name, x, zs, X[:, 0], Wl[:, 0])
    fS = np.linalg.norm(G * masks["support"].cpu().numpy()) / (np.linalg.norm(G) + 1e-30)
    print(f"f_S={fS:.3f}  (no-structure baseline ~ sqrt(density)={np.sqrt(dens):.3f})")
    E = torch.randn(W.shape, generator=torch.Generator().manual_seed(123)).to(W)
    nr = {m: matnorm(E * mk, "spec").item() for m, mk in masks.items()}
    print("||dW||_2 at equal sigma / support:", {m: round(v / nr["support"], 2) for m, v in nr.items()})
    target = target or 0.1 * matnorm(W, norm).item()
    Tmax = max(T_list); _, base = run(step, params, x, z0, Tmax, keep=set(T_list))
    print(f"matched {norm}-norm={target:.4g}; median relative state change")
    print("mask".ljust(18) + "".join(f"t={t}".rjust(11) for t in T_list) + "   rho(J')/residual")
    for m, mk in masks.items():
        rows = {t: [] for t in T_list}
        for j, s in enumerate(seeds):
            D = torch.randn(W.shape, generator=torch.Generator().manual_seed(1000 + s)).to(W) * mk
            P = dict(params); P[name] = W + D * (target / (matnorm(D, norm) + 1e-30))
            _, tr = run(step, P, x, z0, Tmax, keep=set(T_list))
            for t in T_list: rows[t].append(((tr[t] - base[t]).norm() / base[t].norm()).item())
            if j == 0:
                zp, rp = fixed_point(step, P, x, z0, 4 * Tmax)
                rho = spectral_radius(step, P, x, zp) if rp < 1e-4 else float("nan")
        print(m.ljust(18) + "".join(f"{np.median(rows[t]):11.3e}" for t in T_list) + f"   {rho:.4f}/{rp:.1e}")

if __name__ == "__main__":
    # toy from section 2; hand-computed expectation: f_S ~ 0.01, density 0.75
    W = torch.tensor([[0.5, 10.0], [0.0, 0.4]], dtype=torch.float64)
    probe(lambda z, x, P: P["W"] @ z + x, {"W": W}, "W",
          torch.ones(2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64),
          T_conv=60, T_list=[15, 30, 60, 120, 240], target=0.029, norm="fro", seeds=range(16))
```

**Reading the toy's output.** In the toy, random dense noise only destabilizes when the (2,1) entry has the same sign as the 10. A positive product makes a positive feedback loop; a negative one gives complex eigenvalues with modulus around 0.6. So the curves will vary across seeds. Look at the maximum, not just the median.

## 4. Where this comparison can mislead

- **Matching per-entry σ doesn't match size.** May's α²C and Bandeira–van Handel's row norms both say dense noise is about √(1/density) larger. Compare at matched spectral norm, or the dense-versus-support gap may just be size.
- **Size and location are mixed together** in the plain dense-versus-support comparison. The zeros-only and random-same-size masks separate them.
- **The eigenvalue argument is local.** Large noise flips ReLU activation patterns and changes J. Sweep the noise size and check that the effect scales smoothly at small sizes.
- **Eigenvalues miss short-term growth.** A highly non-normal J can amplify for many steps while ρ < 1 (Krishna et al.'s expanding directions). Rising-then-leveling growth is not instability.
- **"Converged" output isn't a converged state.** Check the state residual. [Anil et al. 2022](https://arxiv.org/abs/2211.09961) find that path-dependent models get worse with extra test-time steps, and [Bansal et al. 2022](https://arxiv.org/abs/2202.05826) call this "overthinking."
- **Loops with several layers or residual connections.** The cycles run through the whole block, so run f_S on each weight matrix. With a residual connection, J = I + …, which pushes eigenvalues toward 1, and explanation (C) becomes likely.
- **The toy was built to be acyclic.** Trained supports have many cycles. f_S tells you how big the effect really is in your net; don't assume the 17× from the toy.

## 5. Reusable template (for your next stuck problem)

```
Bare object: <map / matrix / set / graph + the quantity measured, no domain words>
Search terms used: <bare-object terms>
Solved setting: <paper>
| Solved setting | Mine | Fills cleanly? |
Empty row(s): <this is the question>
One cheap check + the prediction it tests:
Where the table breaks:
```

Over time, rows that keep showing up in different tables are the reusable operations. In this example: per-entry noise versus norm, cycles versus eigenvalues, and linearizing at a fixed point.

## Sources and access notes

- [Banks, arXiv 2612.09198](https://arxiv.org/abs/2612.09198): I read pp. 1–9 only. I did not check whether the proof is correct.
- [Rubinstein's Waterloo page](https://www.math.uwaterloo.ca/~mrubinst/alpoge_claude_grh/): document list only.
- [alpo.ge](https://alpo.ge): the fetched page didn't show Alpöge's note, so its contents come from Banks's description.
- Secondary coverage, not relied on: [Marcus](https://garymarcus.substack.com/p/levent-alpoge-has-solved-the-riemann), [Science](https://www.science.org/content/article/ai-may-have-solved-math-s-greatest-mystery-can-humans-understand-answer).
- [May 1972](https://gwern.net/doc/sociology/1972-may.pdf): I read the original pages.
- [Zhang et al., sparse stability radius](https://arxiv.org/html/1810.10578): read through the HTML version.
- [Bandeira & van Handel](https://arxiv.org/abs/1408.6185): abstract only.
- [Krishna et al. 2026](https://arxiv.org/abs/2609.26487): pp. 1–4.
- [Bai, Koltun, Kolter 2021](https://arxiv.org/abs/2106.14342): abstract only; the PDF text didn't extract.
- [Anil et al. 2022](https://arxiv.org/abs/2211.09961), [Bansal et al. 2022](https://arxiv.org/abs/2202.05826): search summaries only.
- [Karow, structured condition numbers](https://page.math.tu-berlin.de/~karow/publications_karow/karow07b.pdf): not read.
- Noschese & Pasquini, J. Comput. Appl. Math. 185 (2006), [doi:10.1016/j.cam.2005.01.032](https://doi.org/10.1016/j.cam.2005.01.032): citation and abstract only.
- [Allesina & Tang 2012](https://www.nature.com/articles/nature10832): result summary only, not used in the argument.
