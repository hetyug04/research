# Start with one problem and a solved example

1. Describe what you want to do without naming your field. Keep the constraint that makes it hard.
2. Find a worked solution elsewhere. Pair each step with what would play the same role here.
3. Find the first step that is not obvious. Work it out on one real case. If a required property is false, say where it fails.

This is the useful part of Opus’s reading of [Banks, §2.2](https://arxiv.org/pdf/2612.09198#page=7). The table is an explanation, not evidence that a table historically generated the proof.

## Example you can reuse now

| What a compiler does | What to do in the maze model |
|---|---|
| Find expensive repeated work | The loop recomputes attention weights every step. |
| Check if the loop can change any input to it | The state changes, but which columns feed the queries and keys? |
| Compute once if those inputs stay fixed | The loop never writes columns 0–3. Reuse the attention weights but recalculate the values. |

[Runnable example and results](compiler-example.md). For your next exploration: in shuffled_objects, the check works for 10 of 13 heads. What does each of the other three actually read? A possible write is not proof of a change.

## A different use of the same approach

Opus found [structured perturbations in control theory](https://arxiv.org/abs/1810.10578). Instead of asking only how big a change is, ask what new connection it permits.

Take two quantities updated simultaneously: x becomes 0.5x + 10y + 1, and y becomes 0.4y + 1. Only y influences the other variable. Add 0.029 to the coefficient on y in the first equation: the final x changes from 35.33 to 35.43. Instead add 0.029x to the second equation. Now each variable influences the other. The final x becomes 1,060. These numbers are fixed points obtained by solving the two linear equations. No neural network is needed to see the difference.

The limit: a weight in a nonlinear transformer is not an entry in this two-variable update matrix. This illustrates what to look for, not why the maze network lost accuracy. The compiler example checks the actual weights.

## Prompt for the next problem

> Here is something I want to do: ___. The part I cannot do is ___. Find a worked solution from another field that faces the same constraint. Show me what each step would mean here. Do the first non-obvious step on my example, and show me where the comparison stops working. Don’t propose a research program.

[Unedited Opus response](opus-exploration/opus-response.md) · [Search activity](opus-exploration/actions.log) · [Run record](opus-exploration/run.json)

The raw response includes an untested script and speculative explanations. Its stability claims do not generally follow from eigenvalue magnitude alone. The original run already normalized perturbations globally. Use the worked examples above rather than taking the raw response as established findings.
