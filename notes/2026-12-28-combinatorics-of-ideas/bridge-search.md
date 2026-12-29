# The combinatorics of ideas: a working notebook

Exploration only. This is not a registered study or a claim of novelty. Aim: identify the small piece of reasoning that unlocks many independently testable consequences.

## 1. A prompt for blind search

Write your own one-sentence guess before seeing any answers. In a fresh session, give the model the measurements but not your story.

> Observation: [measurements, including a surprising negative result].
> Goal: [decision a better explanation would change].
> Constraints: [available measurements, interventions, budget].
> Already ruled out: [what failed and by how much].
>
> Describe the missing capability without the field's vocabulary. Find three mechanisms from different fields that could supply it. They must disagree on at least one intervention. For each:
> - What exactly maps to what? Specify the objects, operation, and quantity preserved or changed.
> - What has to be true for the import to work? Give a case where it breaks.
> - Construct the smallest working example and the nearest counterexample.
> - Predict a sign, ordering, or scaling law for a measurement not in my observation.
> - Name the simplest competing explanation. Give one cheap test where the explanations disagree and say what each result would rule out.
>
> Merge proposals that predict the same outcomes on all available tests. If none can be distinguished, tell me which measurement is missing. Do not claim novelty from unfamiliar terminology.

Repeat separately with your guess as an optional lead, not a fact. Preserve disagreements.

## 2. Worked example: LoopedWSP

Source: [December 28 run](../2026-12-28-looped-wsp-tail-instability/04_gate3_summary_and_verdict.md). The original 3x criterion failed. Do not change that verdict. This question is different.

**Observation.** Across six seeds the median ratio of the estimated failure radius at convergence to that after 250 extra loops was 1.60 for dense perturbations and 1.00 for support-only perturbations. Clean and support-only finite-time growth estimates were both positive. The masks have different sizes and locations. No causal identification of structural zeros follows.

**Missing capability.** Tell whether a persistent perturbation reaches a decision boundary, rather than whether some internal direction can grow.

**Transfer from control theory.** A change to a shared weight is applied every loop. Treat it as repeated forcing, the hidden state as the system, and a correct-minus-rival logit margin as the output. Growth, excitation, and observability are distinct.

For h[t+1] = F(h[t],theta), at a clean fixed point, set A = dF/dh, B = dF/dtheta and c = gradient of the margin with respect to h. With an identical starting state and no direct change to the readout, the linearized margin response after T extra steps is

    delta m[T] = c^T (I + A + ... + A^(T-1)) B delta theta.

For a drifting trajectory propagate v[t+1] = A[t] v[t] + B[t] delta theta, v[0] = 0, and project with c[t]. Use a fixed rival for the local derivative. Changing the starting state or readout adds separate terms. A first-order approximation may fail near a switch or at large radius.

**Small model.** A = diag(1,0), c = (1,1). Two equal-size repeated inputs (-a,0) and (0,-a) both lower the margin by a at step 1. After T steps they lower it by Ta and a respectively. No exponentially growing mode is necessary. If the readout ignores the first coordinate, accumulation becomes invisible: the analogy needs both access and visibility.

**Discriminating test.** Cache a clean converged state. Change only the shared update, not the embedding or readout. Compare perturbations restricted to existing nonzero weights with ones restricted to originally zero weights in the same blocks. Match number of altered entries, norm, and initial margin impact where possible; report unmatched cases. Compare a single perturbed step followed by clean updates with the same perturbation repeated every step. Track signed margin change, not just accuracy.

- If the difference is mostly larger first-step damage, it should shrink after matching first-step impact.
- If repeated forcing selectively drives susceptible directions, the repeated versus single-pulse gap should grow more for those directions. Predict which directions will drift from clean derivatives before looking at long runs on held-out mazes.
- If the full-run effect disappears when starting from clean convergence, investigate what happens before convergence. If the derivative prediction fails, do not infer that all recurrence explanations fail.

**Next transfer.** Try the same one-pulse versus repeated-change distinction in a different weight-tied solver. Do not assume that the same structural mask matters there.

## 3. Find your own division of labor

Use fresh private anomalies with a measurable follow-up. Withhold notes containing the answer. Give each arm the same observations, tools, total inference budget and number of final predictions. Log human time separately.

| Arm | Extra guidance | Question |
| --- | --- | --- |
| A | None; free search | Can it find the connection unaided? |
| B | A human description of the missing function, without a proposed method | Does reframing help? |
| C | B plus a human-suggested mechanism | Does naming the mechanism help beyond reframing? |
| D | The model generates its own framing and mechanism before solving, within the same budget | Is the benefit human input or just splitting the task into stages? |

Take one prediction per arm per case. Lock predictions before observing the withheld result. Blind the source when judging, merge equivalent tests, and count an untestable prediction as a miss. Record correct discriminating predictions per case and human minutes. Compare arms on the same cases. A small pilot guides workflow choices, not general claims about models. Retrospective hints written knowing the outcome measure the value of privileged information, not human foresight.

    Case | Arm | Hint | Rival | Intervention | Prediction | Rival prediction | Locked at | Observed | Score | Human min | Cost

When a bridge works, store the reusable operation, its assumptions, a passing example, and a breaking example. Search both ways: which other problems need this operation, and which other operations could satisfy this need?

## Reading

- [Alpöge's account](https://alpo.ge/remark.pdf), pp. 1, 3-4: attribution and timeline.
- [Lean and Mathlib verification](https://leanprover-community.github.io/blog/posts/riemann-hypothesis/): what was checked.
- [Kombine](https://schapiro.ai/combinatorial-creativity/): the shared-abstraction bottleneck; conditional success is not an intervention.
- [ResearchBench](https://arxiv.org/abs/2503.21248): retrieval, composition and ranking as separate tasks.
- [Claude-shaped science](https://www.anthropic.com/research/claude-shaped-science): a practitioner account of taking one computational toolkit across fields.
