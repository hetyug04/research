# Local-LLM Wide-Hunt H1 — Draw #4 (`Adversarial / DP`)

Cached local artifacts: Qwen3 BPE (`tokenizer.json`, `merges.txt`, `V=151,936` in `models--dllm-hub--Qwen3-0.6B-diffusion-mdlm-v0.1`), `models--HuggingFaceTB--SmolLM2-135M`, `openai/gsm8k`, `google-research-datasets/mbpp`.

## Card 1 — BPE-Merge DAG Wave DP
- **Problem:** Exact JSON/regex mask compilation over Qwen3's `V=151,936` vocab scans ~600k bytes or ~350k trie nodes per state.
- **Core Identity:** Each BPE token merges `c=a·b` above 256 byte leaves. For any DFA `(Q,δ)` with sink `⊥`, `T[c,q]=T[b,T[a,q]]`. Grouping merges by DAG depth yields ~12 vectorized gathers giving exact `M[q,t]=(T[t,q]≠⊥)` and next states.
- **Nearest Textbook Move & Delta:** Outlines/XGrammar run byte-trie DFS. Delta: composes on the tokenizer's binary merge DAG—wave-vectorized, no trie stack.
- **30s Kill Test:** Cached Qwen3 `tokenizer.json`/`merges.txt`, 3 JSON-schema DFAs. Oracle: `0` mismatches vs byte DFA across `|Q|×V`. Baseline: byte-trie builder (warm median-of-5, setup-inclusive). Pass: `≥2×` faster.

## Card 2 — Bellman Probe-Schedule DP
- **Problem:** Dynamic/cold constraints (per-request JSON `uniqueItems`, live enums) pay full `V`-mask cost even when top logits are valid.
- **Core Identity:** For greedy or Gumbel-max `argmax_{t:M_t=1}(z_t+g_t)` (exact `softmax(z|M)`), the first valid descending candidate is exact. Given probe cost `c_0` and check cost `c_1`, optimal ranks satisfy `V(i)=min_{j>i}[c_0+c_1(j-i)+(1-F_i(j))V(j)]`.
- **Nearest Textbook Move & Delta:** Rejection sampling checks 1-by-1/fixed `k`; Outlines/XGrammar compile full masks. Delta: Bellman-optimal batching, zero full-mask compile.
- **30s Kill Test:** Cached `SmolLM2-135M` `mbpp`/JSON logits + Qwen3 `V=151,936` regex. Oracle: 100% match to full-mask `argmax(z+g)`, `0` violations. Baseline: full-mask and fixed `k=64` (warm median-of-5, setup-inclusive). Pass: `≥2×` faster.

## Card 3 — Post-Hoc Prefix-Tree DP (GRPO)
- **Problem:** On-device GRPO applies flat `A_i=(R_i-μ)/σ` to every token, giving opposite gradients on shared prefixes of passing/failing `GSM8K`/`MBPP` rollouts.
- **Core Identity:** Rollouts form prefix tree `T`. Bottom-up DP computes `V̂(u)=win(u)/count(u)` and `A(u→v)=V̂(v)-V̂(u)`. Exact invariants: path sum `∑A=R_i-V̂(root)`, sibling count-weighted sums `0`, unbranched prefixes `A=0`.
- **Nearest Textbook Move & Delta:** Flat GRPO fights shared prefixes; VinePPO/TreeRPO add rollout branches. Delta: `O(tokens)` post-hoc DP—zero extra rollouts or critic.
- **30s Kill Test:** Cached `SmolLM2-135M`, `gsm8k`/`mbpp` (`G=8`). Oracle: conservation `<1e-6` + held-out exact-match/pass@1. Baseline: flat GRPO, same rollouts/budget (warm median-of-5). Pass: `≥1.5×` lower prefix variance and higher reward.
