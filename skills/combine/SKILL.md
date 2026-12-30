---
name: combine
description: Borrow one cross-field lens or single-step operator and test it on a real bottleneck. Use for /combine, a hard problem needing an outside method, a technique seeking uses, or open exploration. Work on real artifacts, not literature lists or toy proofs.
---

# Combine

Borrow **one** cross-field lens or operator and test whether it earns its keep on a real target. Known results, clean diagnoses, exact break points, and simpler fixes that discard the imported math all count. Plain language; no forced novelty or preregistration.

## 1. Anchor in the target regime
Start from real logs, data, or a **converged** model at the regime your claim concerns. Shrink sample count for speed, not system maturity (16 real examples beat a full run on an undertrained proxy). For open exploration, find one concrete failure with accessible evidence first. No fitting artifact in budget? Say so and stop (label synthetic work illustration-only).

## 2. Measure the residual
Run the strongest cheap in-field fix first under the same evaluator and budget. Verify the evaluator (identity scores zero; constraints hold). Measure what remains: size and *shape*. If small or structureless, stop and report that—it is a result.

## 3. Borrow for that shape
Anchor on one measured surprise (or Step 4 kill) and constraints. Try three cheap passes, isolated if possible:
- **Invert** roles or turn error into signal.
- **Destroy** something supposedly necessary.
- **Transplant** another field's invariant or diagnostic.

Before naming methods, show what survives or what observation separates explanations. Name the nearest textbook move and its delta; reject mere relabeling. Search other fields and closest home-field work; read primary sources (no private inputs). Prefer one lens or primitive; adapt or drop at the first broken assumption.

## 4. Test where it should break
Write the result that would kill the idea. Test first where the borrowed method and cheap fix predict differently, in the hardest realistic regime, against both the cheap fix and a matched-complexity control (e.g., scalar/diagonal). Tune only on unreported data; check tails and seed spread; verify headline numbers against saved code and raw outputs.

## 5. Simplify and report
Cut to the smallest piece that keeps the gain; if the principle survives without the borrowed algorithm, report the principle. `worked`: held-out primary win in the hard regime. `partial`: proxy, toy, or reused splits. `failed`: name the break point. Save runnable code, raw outputs, and a short note (`date, operation, constraints, borrowed_from, applied_to, break_point, status`) in `~/.gemini/antigravity/scratch/research-vault/notes/combine/` (or `combine-notes/`; for fresh runs, skip prior notes). End by appending one row to `OBSTRUCTIONS.md` and either one compressed row to `LAWS.md` or `none` (every claim must cite a `run_id`).
