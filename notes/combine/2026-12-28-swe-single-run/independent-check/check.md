# Rechecking the same 65 tasks

I joined the [v5 data](https://github.com/tejasvi/self-improving-agents-textbook-baselines/tree/v5/flagship) by instance ID for the 65 tasks in both rounds, using the official scoring convention (an agent exit before recording a patch counts as unsolved). No new agents were benchmarked.

| Agent | Round 2 solved | Round 3 solved | Lost a solve | Gained a solve | Status flips involving early termination |
|---|---:|---:|---:|---:|---:|
| Self-improved DGM | 26 | 27 | 10 | 11 | 20 of 21 |
| Textbook changes | 50 | 49 | 4 | 3 | 4 of 7 |

DGM's count increased by one. But ten previously solved tasks ended early, ten previously interrupted tasks were solved, and one other previously unsolved task was solved. The net count hides substantial turnover.

**Limit:** This is not an estimate of randomness under identical conditions. Round 3 raised DGM's output limit from 4,096 to 16,000 and changed load and parallelism. The comparison describes what changed, not why. It does not tell us how a stopped task would have ended. See [§6.1 and Appendix A, item 14](https://www.alphaxiv.org/abs/2612.self-improving-agents-textbook-baselines.pdf#page=23).

Run `python repeat.py` beside same65.csv, or pass the root of a local v5 release as an argument to also verify the compact extract against the original rows. Raw paths: flagship/swe/{fresh_gold,r3_fresh65}.json, flagship/runs_full/flag_{moves,dgm_best}_s45/results.jsonl, flagship/runs_r3/r3_{moves,dgm_best_16k}/results.jsonl. Columns 2 and 3 mean rounds 2 and 3. “Early” is failed_step == agent, “solved” is resolved, “other” means neither.

## Did the same agent ever solve the problems where it left nothing?

The 65-task equal-cap batch had 13 cases where DGM terminated early without leaving a patch. The textbook agent solved 11 of them when the authors credited salvaged patches. Of those **11** tasks, the prior DGM configuration had already produced a passing patch on **9** in the earlier batch (5 official solves, 4 more recovered from interrupted runs). It did not resolve either of the other two tasks on which the textbook agent failed.

This is evidence against treating all these tasks as beyond the system's ability. It is not evidence that a retry would have the same recovery rate or that the changed output cap caused the interruptions.

Run `python repeat.py ../data` and then `python check_recovery.py` to recreate [the 13-task breakdown](no_patch_replay.csv). The second command joins the first extract to the authors' sensitivity/sens_results.jsonl in both runs_full and runs_r3.
