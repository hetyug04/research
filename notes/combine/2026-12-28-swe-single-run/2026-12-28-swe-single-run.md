# SWE-bench: does the textbook agent solve better, or leave a patch more often?
2026-12-28 · Combine · coding agents × clinical trial sensitivity analysis

**In both batches, the entire net lead after grading leftover patches came from issues on which the self-improved agent left no patch.** This locates the gap in these runs. It does not tell us who would write better code if every run finished.

## What the records show

Tomar compared the initial Darwin Gödel Machine agent plus three standard engineering changes (“textbook”) against DGM's reported best self-improved agent, both using Claude Sonnet 4.5. The harness counts an interrupted run as a failure even if a working patch was sitting in the repository. The paper also graded those patches separately. First two rows below reproduce those endpoints. Remaining rows are my comparisons, joining both agents by issue ID, not by row position. Scores are **textbook : DGM**, in tasks solved.

| Which issues are counted? | Original fresh set (246) | Equal output cap (65) |
|---|---:|---:|
| All, as submitted | 181 : 106 | 49 : 27 |
| All, also crediting passing leftovers | 186 : 152 | 50 : 39 |
| DGM left no patch, with leftover credit | 34 : 0 of 49 | 11 : 0 of 13 |
| DGM left a patch, with leftover credit | 152 : 152 of 197 | 39 : 39 of 52 |
| Both left patches, with leftover credit | 152 : 151 of 195 | 39 : 39 of 51 |
| Neither agent ended early | 97 : 103 of 118 | 25 : 25 of 32 |

Rows 3 and 4 partition row 2. Rows 5 and 6 are alternative checks, not additional tasks. The 65 are drawn from the 246, not an independent second sample. In the larger batch DGM allowed 4,096 tokens per tool-calling request versus 16,000 for textbook; both allowed 16,000 in the smaller batch. That does not equalize total computation.

The ties hide disagreements. Among the 52 equal-cap issues with a DGM patch, each solved four the other missed. The analogous count was 11 each on the 197. Appendix G counts a textbook evaluation timeout and a DGM patch without a grading report as unresolved in the larger batch. Let either verdict change and that 152–152 tie could move by one either way. The equal-cap result has no such exception.

**Why not just compare finished runs?** An agent may finish only easier tasks. Even picking the *same* issues on which both finished selects on the observed runs. A single try cannot tell which issues both agents would reliably finish. These splits are descriptive, not a causal estimate of coding skill or a claim of equivalence.

## The borrowed step: how many missing successes would change the winner?

In [Liublinska & Rubin, §3 and Figure 1](https://www.asasrms.org/Proceedings/y2012/Files/304348_72965.pdf#page=3), clinical researchers vary the number of successes among people lost to follow-up in each trial arm. Instead of guessing one success rate, they inspect every possible pair. Here I check a tie in *solve counts*, not statistical significance. Each issue was attempted by both agents; paired records tell us where the wins came from.

The analogy fails if used on the published score: **an early failure is observed, not missing**. The missing outcome is what would have happened if that run could continue. Scoring the patch at interruption is observable; continuing can fix a failure or spoil a pass. [Yang et al.](https://arxiv.org/pdf/2611.22901) studied intermediate SWE-bench patches and showed both repairs and regressions. Replaying an observed patch cannot reveal unseen later edits.

Hold all non-interrupted outcomes fixed. On 65 tasks there were 4 textbook and 30 DGM interruptions. If x and y of those respectively would ultimately solve, the textbook lead is **22 + x − y**. With no assumptions about those outcomes, the range is **−8 to +26**. On 246 tasks it is **75 + x − y**, with 9 and 122 interruptions, or **−47 to +84**. These are the extreme possible counts for these runs, not confidence intervals or forecasts. A wholesale rerun could also change the non-interrupted results.

A more specific question: **could better handling of existing DGM patches alone close the gap?** Keep all current passes, freeze textbook at its leftover-credit score, and improve only interrupted DGM runs.

| DGM changes | Formerly empty runs that must now solve to tie, 246 | Same, 65 |
|---|---:|---:|
| No other verdict changes | 34 of 49 | 11 of 13 |
| Every interrupted nonempty non-pass becomes a pass | 7 of 49 | 6 of 13 |

One more solve wins. In the equal-cap case only five interrupted DGM patches failed grading. Even turning **all five** into successes leaves six solves to find. In the full set there were 26 graded failures and one missing report. Even giving DGM all 27 leaves seven. These are deliberately favorable scenarios, not predictions. A patch-saving feature alone cannot recover work that was never present at shutdown.

## Are the empty cases impossible?

No. Of those 13 empty equal-cap DGM runs, the earlier DGM batch produced **nine passing patches on the same issues** (five submitted, four recovered), two failing patches and two empty runs. For example, on `django__django-15037` both DGM runs ended early; the earlier one left a passing patch and the later one left none. Different cap, load and parallelism prevent interpreting 9/13 as a retry probability. This is evidence against labeling all 13 issues intrinsically unsolvable.

The useful next measurement is how often an interrupted run with nothing saved can be made to produce a passing patch. Log the first nonempty diff and later snapshots, then repeat matched runs at fixed settings, including ordinary completions as a comparison. The current data cannot separate random variation, the cause of termination and the effects of any intervention.

## Sources and reproduction

- Tejasvi S. Tomar, [Do Self-Improving Coding Agents Beat Textbook Baselines?](https://www.alphaxiv.org/abs/2612.self-improving-agents-textbook-baselines) · [paper DOI](https://doi.org/10.5281/zenodo.25673367). I read the released manuscript source: [§6.1](https://github.com/tejasvi/self-improving-agents-textbook-baselines/blob/v5/paper/sec_published_v2.tex), [equal-cap paragraph](https://github.com/tejasvi/self-improving-agents-textbook-baselines/blob/v5/paper/sec_swe_equal_v3.tex), [limitations](https://github.com/tejasvi/self-improving-agents-textbook-baselines/blob/v5/paper/sec_discussion_v2.tex), [Appendix G](https://github.com/tejasvi/self-improving-agents-textbook-baselines/blob/v5/paper/sec_appendix_v2.tex).
- Public inputs in [data/](data/) are nine unchanged files from Tomar's [v5 archive](https://github.com/tejasvi/self-improving-agents-textbook-baselines/tree/v5/flagship) ([data DOI](https://doi.org/10.5281/zenodo.25673368), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The checksum list is the corresponding subset of the [source manifest](https://github.com/tejasvi/self-improving-agents-textbook-baselines/blob/v5/SHA256SUMS). The paired splits and scenarios above are my calculations from those data.
- Run `python analyze.py` here (Python 3.10+, standard library). [Code](analyze.py) verifies hashes, task IDs, interruption-to-snapshot joins, nonempty normal predictions and published totals. Original batch verdicts use the final TSV rather than pre-regrade JSONL; equal-cap uses the [study's JSONL rules](https://github.com/tejasvi/self-improving-agents-textbook-baselines/blob/v5/analysis/r3_swe.py). No agent calls, patch tests or author scripts are run.
- [Paired records](paired.csv) · [counts](summary.json) · all count combinations [246](full246_all_interruptions.csv) / [65](equal65_all_interruptions.csv) · DGM repair thresholds [246](full246_tipping.csv) / [65](equal65_tipping.csv). The scenario cells have no probability weights.
