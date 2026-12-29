# Worked example: compiler optimization on the maze network

**Question:** Which calculation is the model repeating even though its inputs never change?

Compilers call this [loop-invariant code motion](https://llvm.org/docs/Passes.html#licm-loop-invariant-code-motion). [Reusing attention scores](https://arxiv.org/abs/2110.06821) also has precedent in ML. The useful part here is checking when reuse is exact for the specific weights already on disk, without retraining.

In LoopedWSP's maze model, the attention queries and keys read only state columns 0 through 3. The two residual updates write only to columns 7 through 34. No operation in the repeated block changes columns 0 through 3. With fixed input, finite states, fixed parameters and a fixed mask, the queries and keys stay the same. So the attention weights stay the same too. The values do change: recompute those.

**What ran.** [fixed_attention.py](fixed_attention.py) reads the local weights and compares two versions of the same NumPy loop, using the 5×5 neighborhood in LoopedWSP's run_grid.py. Only the second version stores the attention weights after step 1. Both produced the exact same final state, stopping step and answer for each of the first three 30×30 test mazes. Each answer matched its dataset label.

| Maze | Steps | Recompute | Reuse |
|---|---:|---:|---:|
| 0 | 224 | 1.505 s | 0.649 s |
| 1 | 238 | 1.540 s | 0.725 s |
| 2 | 220 | 1.316 s | 0.593 s |

One local timing per variant per maze, alternating order. About 2.2× in aggregate (4.361 s / 1.967 s). This is illustrative, not a benchmark of the original package or full attention. See [run output](fixed_attention_results.txt). No original files were changed.

**Another use of the same check.** [attention_mask.py](attention_mask.py) identifies 2,460 of the 12,546 initially zero entries in the active 30×30 model that suffice to preserve the fixed-attention property if kept zero:

- Keep all writes into columns 0–3 zero in Wo, W2, and b2 (128 + 344 + 4 entries).
- Keep all reads from columns 4–34 zero in Wq and Wk (992 each).

This permits the other 10,086 zero entries to change while still guaranteeing that attention weights remain constant *over iterations for a given input and fixed parameter set*. The weights can still differ between parameter sets. This is sufficient, not necessarily minimal. It says nothing by itself about accuracy or robustness. [Mask check](attention_mask_results.txt)

**Use it on another model:** The same check passes for 10 of 13 attention heads in shuffled_objects and none of the two in dyck_languages. A failed check just means this argument cannot guarantee reuse. The code checks all layers for potential writes; it doesn't assume an unused column in layer one stays unused elsewhere.

To rerun with Python and NumPy, in this folder:
```
python fixed_attention.py
python attention_mask.py
```
The scripts default to your local looped-wsp-probe folder. The first argument optionally overrides that path.
