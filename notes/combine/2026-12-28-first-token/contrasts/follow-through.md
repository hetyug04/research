## Follow-through: same question, one number different

I generated 48 pairs from the actual version 2.1 statements, with one original and one new statement per polynomial. In each pair the original is false and its companion true. A model sees **one statement at a time**. Neither the labels nor the other statement are included. This is an illustration of what breaks the two rules, not an inference about model internals.

For example, for every integer n ≥ 2:

| Statement | Value at 2 | Ground truth |
|---|---:|---|
| n² + 6n − 27 ≠ 0 | −11 | False: n = 3 gives 0 |
| n² + 6n − 28 ≠ 0 | −12 | True: the value jumps from −1 at 3 to 12 at 4 and keeps increasing |

The lower-bound signs agree. The correct answers differ. For F5 pairs I changed just the constant to put the minimum above instead of below zero. For F6 I moved the integer root off the integers by changing the constant by one. Algebra can still solve these; passing them would not establish exhaustive search.

### Local model run

Qwen ranked **True** first for all 192 inputs. In each demonstration order, it got 48 of 96 statements right but **0 of 48 pairs** entirely right. Changing the number did move the probability: the true companion received higher normalized True probability in 30/48 pairs (TFFT) and 28/48 (FTTF). The median signed changes were about +0.0010 and +0.00083 percentage points respectively. These orders reuse the same 48 pairs.

On the example above, normalized True probability went from 67.9052% to 67.9033% in TFFT and 73.0939% to 73.0946% in FTTF. Normalization uses the combined mass of six True spellings divided by the combined True and False mass. This is descriptive, not evidence for or against a particular internal algorithm. The immediate obstacle is the model's answer bias on this wording.

[48 checked pairs](pairs.csv) · [Model responses](scored.csv) · [Generator](make_pairs.py) · [Offline model runner](score_pairs.py) · [Run log](local-run.txt)

Both sides were scored anew, using the four demonstrations in each of their two original orders. Qwen3.5-0.8B-Base, local weights, CPU float32, no training or decoding of intermediate text. The earlier archive used GPU bfloat16, so compare the two sides **within** this run rather than comparing raw probabilities between runs. The adjacent scripts use this PC's original project paths, not copies of the model or the archived data.

Reproduce from this folder in PowerShell, using the locally bundled Transformers 5.4.0 rather than the older system version:

```powershell
python make_pairs.py
$env:PYTHONPATH = "$HOME\Documents\Codex\2026-12-26\in\work\qwen\hf"
python -u score_pairs.py
```

[Fresh agent's analysis of the archive](../2026-12-28-first-token.md)
