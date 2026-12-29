---
name: combine
description: Explore how existing techniques from different fields can be combined. Use for /combine, a problem needing an outside method, a technique looking for new uses, or open exploration between fields. Work through a real example, not a literature list, novelty review, or hypothesis test.
---

# Combine

Find a useful connection and actually use it. Keep the explanation simple. No invented metaphors, mandatory hypotheses, preregistration, or automatic handoff to other research workflows. A known result can be worthwhile.

## Choose a starting point

- **Problem first:** What specific step is difficult? Find a different field that has solved that step under comparable constraints.
- **Technique first:** What does the method deliver, and what must be true for it to work? Look for problems that need that output but use different terminology.
- **Open exploration:** Within the first step, pick one concrete failure mode, dataset, or benchmark from one of the requested areas, then work it as problem-first. If no topic is given, use a relevant open question from the user's research notes if available.

## Work the connection

- Start with actual artifacts when available. When reusing results, match them to the inputs actually used and check an example from each relevant format before trusting labels. Describe the operation in ordinary words, preserving the constraints, what is measured and what is unknown. Search by that description as well as by domain terms. Keep private inputs out of public search queries.
- **Solve the obvious part first.** Apply the simplest established solution. Identify a concrete problem it leaves unsolved. Don't assume why it remains. If you cannot measure it, distinguish observed limitations from guesses.
- **Search in two directions.** Use existing read-only scouts when available. Give 2–3 scouts the remaining problem in plain words without domain terminology; send them to different fields. Give one independent scout only the original objective and constraints, without revealing the current solution. Ask for a different way to achieve the objective. Without scouts, explore both directions yourself.
  - Scouts return the operation, assumptions, primary source, and what it enables. Keep framing, selection, math, coding and verification with the lead. Check the closest home-field work and spot-check important evidence.
- **Look for enabling combinations.** Prefer techniques that remove another technique's limitation or make something previously impractical possible.
- Search live literature unless the user requests offline work. Read the relevant sections of original papers, code, or technical sources—not just snippets, especially when a retrieved paper closely overlaps the connection. Compare plausible options by what each lets you do now. Cite the closest prior work without making novelty a requirement. If access is limited, say exactly what you could and could not verify.
- Put the solved case beside this one. Match the objects, steps, and assumptions. Find the first step that doesn't transfer directly. Work it out, modify it, or choose a better method. Don't force a correspondence because the words sound similar.
- Apply the most useful combination now in your own thread: calculate a quantity, run code on available data, derive a result, or work through a specific example. For ML, optimization, or algorithmic problems without supplied logs, prefer measuring the borrowed quantity on a minimally trained or real system (even a small, fast task) over hand-constructing a toy example designed to exhibit the phenomenon. Check it against the original problem and the simple solution. If only a synthetic illustration is possible, label it and state what it cannot prove about the real system. Do not replace a requested application with a proposed experiment.
- **Test against the simple solution.** Establish what the combination actually contributes. Remove a component where that comparison makes sense. If it adds little, keep the simple solution and explore another direction. Stop when useful leads run out. Don't force a discovery; report what failed and where.

## Keep useful work

Use the user's chosen location. Otherwise use `~/.gemini/antigravity/scratch/research-vault/notes/combine/` if that vault exists, or a local `combine-notes/` in the working directory. Respect requests for fresh, private, or no-write runs. For a fresh run, skip prior combination notes, not the supplied raw data.

For ordinary runs, search past notes by abstract structure as well as topic so you build on prior pairings rather than repeating them. Keep a small searchable Markdown note per run, named by date and topic (avoid overwriting prior runs), starting with compact YAML frontmatter:

```yaml
---
date: YYYY-MM-DD
operation: <plain-language structural operation>
constraints: <key constraints>
borrowed_from: <source field and method>
applied_to: <target problem or system>
break_point: <first assumption that failed to transfer>
status: worked | partial | failed_transfer
---
```
