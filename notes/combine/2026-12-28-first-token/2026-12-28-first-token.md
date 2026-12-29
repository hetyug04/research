# 2026-12-28 · Can a first token reveal counterexample search?

**Not from this pilot.** Qwen3.5-0.8B-Base ranked True first for every one of the 896 universal trials in the two families with a single interior exception. And even a perfect model could solve all 448 distinct universal cases here with arithmetic at the stated lower bound, without checking a single later integer.

## The shortcut (deduced, then checked against the labels)

In each family the question is whether a predicate holds at every integer n ≥ k. Both families were constructed to have one failing positive integer w.

- **F5:** The polynomial is an expanded a(n−w)²−d, where 0 < d < a. Its nonnegativity fails only at w. For the printed form an²−bn+c, simply answer True if **2ak > b**. That is the sign of the derivative at k. The constant term is unnecessary.
- **F6:** For n²+bn−c ≠ 0, b > 0, the polynomial increases for positive n and is guaranteed to hit zero at an integer. Answer True if **k²+bk > c**. This uses the sign at k, not just whether the value is nonzero.

The script verifies the construction separately, then checks rules that consume only coefficients, family and k: **448/448** correct. This is a property of the cases, not evidence that Qwen used either rule. It explains why ruling out simple substitution of the endpoint into the *predicate* does not rule out endpoint arithmetic.

**Where the shortcuts break (illustrations, not model runs).** At k=2, 6n²−36n+53 ≥ 0 fails at n=3, but replacing 53 with 54 gives 6(n−3)² ≥ 0 everywhere; same derivative. Similarly n²+6n−27 ≠ 0 fails at 3, but replacing 27 with 26 makes the polynomial jump from −10 at 2 to +1 at 3 and never vanish on the allowed integers. Both values at k are negative. These contrasts defeat those specific shortcuts, not all direct algebra.

## What the model's scores show

I adapted a hearing-research comparison: present two pairs, only one containing a change, and distinguish detecting a change from getting its direction right. [Micheyl & Dai (2009), introduction and decision rules](https://link.springer.com/content/pdf/10.3758/APP.71.6.1426.pdf) describe these separate judgments. Here the listener is replaced by an **offline comparison of four existing first-token scores**. The model never saw four prompts together. Both prompt pairs physically change; only one changes mathematical truth. I did not import a Gaussian sensory model or compute d′.

Take two polynomials in the same family, digit range and written orientation. Raise k from s to t in both. In one case the sole bad integer sits strictly inside (s,t); in the other it lies strictly outside [s,t]. Neither endpoint equals either bad integer. So the point predicates are true at all four endpoints. For instance:

- 6(n−3)²−2 and 8(n−5)²−3, shown expanded in the pilot (F5 one-digit items 02 and 10). Raise k from 2 to 4. Only the first loses its exception; 5 remains allowed in the second.
- On the explicit “there exists a violation” wording, log odds **against** existence should rise for the first. Instead they fall by 0.125 there and 0.187 on the control. The first wins by 0.062 only because it moved less in the wrong direction.

I averaged each log True/False mass ratio over both demonstration orders, reversing its sign for the negated existential. A relative win means the crossing pair's score rose more (or fell less) than the control's. A magnitude win means a larger absolute change. Exact ties count half. These percentages describe reused comparisons, not independent trials or answer accuracies.

| Wording | Relative win | Larger absolute change | Mean change: crossing / control |
|---|---:|---:|---:|
| For all (T1) | 52.4% | 47.7% | −0.0084 / −0.0081 |
| There exists a violation (T3) | 64.7% | 40.5% | −0.0812 / −0.1297 |
| Point only (T0, neither truth changes) | 51.5% | 49.2% | +0.0372 / +0.0337 |

T1 and T3 each use 1,194 comparisons from 132 distinct polynomial pairs, 48 polynomials total. T0 exists only for one-digit bounds (852 comparisons, 102 pairs). The point-only row assigns the same crossing and control identities as T1, even though neither point label changes.

**The existential difference is real in these scores but easy to misread.** In 508 of 773 relative wins the crossing score itself moved the wrong way. Only 26.3% of all crossing moves went in the expected direction. Top-token accuracy was 406/896 for T3 and 408/896 for T1. The latter simply got all true statements right and all false ones wrong. Summing all six variants per answer rather than taking the top token gives 895/896 True preferences on T1.

Checks: keeping only the nearest clean jump w−1 → w+1 gives 56.4% relative wins on T1 versus 63.3% on T3 (264 comparisons). Separating primer orders gives 46.8% and 54.1% on T1 versus 63.8% and 64.9% on T3. Using only the dominant variant per answer yields 50.0% and 61.9% overall, respectively: its log ratios lie on a 0.125 grid to within 0.000001, so many tiny differences become ties. The recorded bfloat16 run is not a numerical replication. Matching removes an additive response to the changed numeral but not interactions between that numeral and the other coefficients.

## Scope, sources and reuse

[CounterMATH, evaluation metrics](https://openreview.net/pdf?id=A31Ep22iQ7) separately scores judgments and examples in generated reasoning. This pilot has no such explanations or internal measurements. [Nikankin et al., §4.2](https://technion-cs-nlp.github.io/llm-arithmetic-heuristics/paper.pdf) ablate heuristic-related neurons on arithmetic tasks; that kind of causal evidence is also absent here. Neither paper establishes what happened inside this model. The most useful next comparison is to vary whether an integer exception exists while keeping endpoint signs fixed, as above, before interpreting score shifts as search.

Reproduce with `python dual_pair.py` (Python 3.10+, standard library; optional first argument: pilot directory). [Code](dual_pair.py) reads only the v2.1 dataset, Qwen raw CSV and metadata. The runner format is a single next-token distribution following four demonstrations and “Answer:”, not a generated reasoning trace. The script checks all 9,768 prompt/order keys, analyzes F5/F6 only, and excludes T2: all 864 distinct T2 statements quantify m but leave n in the expression. No model was rerun. See [counts and shortcut check](summary.json) and [breakdowns by family, order, margin and jump](comparisons.csv).

### Follow-up on the local model

After this archive-only analysis, the parent agent [generated and scored 48 matched contrasts](contrasts/follow-through.md) with the same local model. It favored True on all 192 new forward passes. The contrast changes just a constant and reverses the correct answer.
