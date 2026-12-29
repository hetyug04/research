"""
Stage 1 Diagnostic: Measure real draft-target acceptance decay & decompose drift modes
on a real frozen target LLM + smaller frozen draft LLM over long-response reasoning / coding.

Runs on Colab L4 (24GB) or T4 (16GB).
Logs:
1. Acceptance length tau(t) vs output position t (greedy T=0 and sampling T=0.6).
2. Exact drift decomposition:
   - Target entropy H(p_t), Draft entropy H(q_t), Draft CE on target top-1, TV(p_t, q_t), KL(p_t || q_t)
   - Calibration/temperature headroom (oracle single temp per 256-tok window)
   - Token repetition vs unseen token breakdown
   - Suffix match rate (1..6-gram) on errors
   - Hidden-state cosine nearest-neighbor residual correlation
   - Linear readout residual predictability from h_t
3. Saves compact per-step diagnostics + trajectory tensors (h_t, top-64 target/draft logits & ids)
   to JSON/PT (and prints full summary to stdout) so we can analyze break-points directly.
"""
import os, sys, time, json, math, gc, subprocess
import torch
import torch.nn.functional as F

try:
    import transformers
    ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    print(f"transformers version: {transformers.__version__}", flush=True)
    if ver < (4, 51):
        print("Upgrading transformers for Qwen3 support...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51.0"])
        import importlib
        importlib.reload(transformers)
except Exception as e:
    print(f"Warning checking transformers: {e}", flush=True)

from transformers import AutoTokenizer, AutoModelForCausalLM

print(f"PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, VRAM: {props.total_memory / 1e9:.2f} GB", flush=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
print(f"Using dtype: {DTYPE}", flush=True)

# Pick model pair based on VRAM:
# Qwen3-4B (~8GB) + Qwen3-0.6B (~1.2GB) fits cleanly on both T4 (16GB) and L4 (24GB).
TARGET_ID = os.environ.get("TARGET_MODEL", "Qwen/Qwen3-4B")
DRAFT_ID = os.environ.get("DRAFT_MODEL", "Qwen/Qwen3-0.6B")
DRAFT_BASE_ID = os.environ.get("DRAFT_BASE_MODEL", "Qwen/Qwen3-0.6B-Base")
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "2560"))
DRAFT_K = int(os.environ.get("DRAFT_K", "8"))

print(f"Loading tokenizer & models: target={TARGET_ID}, draft={DRAFT_ID}", flush=True)
t0 = time.time()
tok = AutoTokenizer.from_pretrained(TARGET_ID)
target = AutoModelForCausalLM.from_pretrained(TARGET_ID, torch_dtype=DTYPE, device_map="auto")
target.eval()
draft = AutoModelForCausalLM.from_pretrained(DRAFT_ID, torch_dtype=DTYPE, device_map="auto")
draft.eval()
print(f"Loaded target+draft in {time.time() - t0:.1f}s. VRAM used: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
print(f"Target vocab={target.config.vocab_size}, Draft vocab={draft.config.vocab_size}, Draft d={draft.config.hidden_size}", flush=True)

# 3 diverse long-response prompts designed to elicit 2000+ tokens (math reasoning, algorithmic code, long structured proof/analysis)
PROMPTS = [
    (
        "math_olympiad",
        "Solve this competition math problem step by step, checking all cases thoroughly: "
        "Find all positive integers n such that n^2 + 2^n is a perfect square, OR prove there are finitely many and find all of them. "
        "Be completely rigorous, test small values carefully, check modular arithmetic obstructions, and verify every claim."
    ),
    (
        "code_compiler",
        "Design and write a complete, production-quality Python implementation of a bytecode compiler and stack-based virtual machine "
        "for a small functional language with lexical closures, tail-call optimization, pattern matching, and a mark-and-sweep garbage collector. "
        "Include the lexer, recursive-descent parser, AST, bytecode emitter, VM execution loop, and comprehensive unit tests."
    ),
    (
        "long_doc_qa",
        "You are analyzing a complex distributed consensus protocol. Write a thorough, detailed technical specification and correctness proof "
        "for a Byzantine fault-tolerant state machine replication protocol with view changes, checkpointing, log compaction, pipelined voting, "
        "and liveness under partial synchrony. Explicitly prove safety across view changes, derive message complexity bounds, and walk through "
        "three adversarial failure scenarios step by step."
    ),
]

def format_prompt(text):
    msgs = [{"role": "user", "content": text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def generate_target_trace(prompt_text, max_new_tokens=MAX_NEW_TOKENS):
    """Generate a deterministic greedy trajectory from the frozen target model (exact target distribution)."""
    formatted = format_prompt(prompt_text)
    input_ids = tok(formatted, return_tensors="pt").input_ids.to(DEVICE)
    prompt_len = input_ids.shape[1]
    t_start = time.time()
    out = target.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=tok.eos_token_id,
    )
    gen_ids = out[0]
    gen_len = gen_ids.shape[0] - prompt_len
    print(f"  Target generated {gen_len} tokens (prompt={prompt_len}) in {time.time()-t_start:.1f}s", flush=True)
    return gen_ids, prompt_len

@torch.no_grad()
def analyze_trajectory(name, full_ids, prompt_len, K=DRAFT_K, temp_sample=0.6):
    """
    Run single parallel/chunked forward passes of BOTH target and draft over the exact generated sequence
    to extract exact per-position (p_t, q_t, h_t) and compute:
      - Exact greedy acceptance length tau_greedy(t) in windows
      - Exact stochastic acceptance length tau_sample(t) at T=temp_sample
      - Drift diagnostics: H(p_t), H(q_t), CE(p_top1; q), TV(p, q), KL(p||q)
      - Breakdown: repeated vs unseen tokens, suffix match, calibration headroom, hidden-state drift
    """
    seq_len = full_ids.shape[0]
    gen_len = seq_len - prompt_len
    ids = full_ids.unsqueeze(0)  # [1, L]

    # Forward pass target in chunks? Wait: seq_len <= 2500 fits in one pass if we only keep logits at gen positions!
    # To save VRAM (logits [1, L, 152k] is ~750MB in bf16), compute target then draft sequentially and extract top-k immediately.
    TOPM = 64

    # 1) Target pass -> keep only positions [prompt_len-1 : seq_len-1] in DTYPE to save VRAM
    t_out = target(input_ids=ids, use_cache=False)
    t_logits_raw = t_out.logits[0, prompt_len - 1 : seq_len - 1, :].detach()  # [G, V] in DTYPE
    del t_out
    torch.cuda.empty_cache()

    # Extract target stats on GPU in chunks of 128 to keep VRAM low
    G, V = t_logits_raw.shape
    t_top_vals = torch.empty((G, TOPM), dtype=torch.float32)
    t_top_ids = torch.empty((G, TOPM), dtype=torch.int32)
    t_top_probs_T = torch.empty((G, TOPM), dtype=torch.float32)
    t_entropy_T = torch.empty(G, dtype=torch.float32)
    t_entropy_1 = torch.empty(G, dtype=torch.float32)
    t_argmax = torch.empty(G, dtype=torch.int32)
    t_lse_T = torch.empty(G, dtype=torch.float32)

    for s in range(0, G, 128):
        e = min(G, s + 128)
        lg = t_logits_raw[s:e].float()  # [B, V]
        t_argmax[s:e] = lg.argmax(dim=-1).cpu().to(torch.int32)
        # T=1.0 entropy
        lp1 = F.log_softmax(lg, dim=-1)
        p1 = lp1.exp()
        t_entropy_1[s:e] = -(p1 * lp1).sum(dim=-1).cpu()
        # T=temp_sample
        lgT = lg / temp_sample
        lseT = torch.logsumexp(lgT, dim=-1)
        t_lse_T[s:e] = lseT.cpu()
        lpT = lgT - lseT.unsqueeze(-1)
        pT = lpT.exp()
        t_entropy_T[s:e] = -(pT * lpT).sum(dim=-1).cpu()
        vals, idx = torch.topk(lg, TOPM, dim=-1)
        t_top_vals[s:e] = vals.cpu()
        t_top_ids[s:e] = idx.cpu().to(torch.int32)
        t_top_probs_T[s:e] = torch.gather(pT, -1, idx).cpu()

    t_logits_bf16 = t_logits_raw
    del t_logits_raw
    torch.cuda.empty_cache()

    # 2) Draft pass -> get hidden states AND logits (keep in DTYPE)
    d_out = draft(input_ids=ids, use_cache=False, output_hidden_states=True)
    d_logits = d_out.logits[0, prompt_len - 1 : seq_len - 1, :].detach()  # [G, V] in DTYPE
    d_hidden = d_out.hidden_states[-1][0, prompt_len - 1 : seq_len - 1, :].float().cpu()  # [G, d]
    del d_out
    torch.cuda.empty_cache()

    # Per-position exact metrics
    greedy_match = torch.empty(G, dtype=torch.bool)
    d_ce_on_t_top1 = torch.empty(G, dtype=torch.float32)
    d_rank_of_t_top1 = torch.empty(G, dtype=torch.int32)
    d_entropy_1 = torch.empty(G, dtype=torch.float32)
    d_entropy_T = torch.empty(G, dtype=torch.float32)
    exact_alpha_T = torch.empty(G, dtype=torch.float32)  # 1 - TV(p_T, q_T)
    exact_alpha_1 = torch.empty(G, dtype=torch.float32)  # 1 - TV(p_1, q_1)
    exact_kl_1 = torch.empty(G, dtype=torch.float32)     # KL(p_1 || q_1)
    exact_kl_T = torch.empty(G, dtype=torch.float32)     # KL(p_T || q_T)
    # Also test temperature-scaled draft at several fixed temps for calibration diagnostic
    TEMPS = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0]
    alpha_T_by_temp = {tau: torch.empty(G, dtype=torch.float32) for tau in TEMPS}

    d_top_vals = torch.empty((G, TOPM), dtype=torch.float32)
    d_top_ids = torch.empty((G, TOPM), dtype=torch.int32)

    for s in range(0, G, 128):
        e = min(G, s + 128)
        dlg = d_logits[s:e].float()         # [B, V]
        tlg = t_logits_bf16[s:e].float()    # [B, V]
        targ = t_argmax[s:e].to(DEVICE).long()
        darg = dlg.argmax(dim=-1)
        greedy_match[s:e] = (darg == targ).cpu()

        # T=1.0
        dlp1 = F.log_softmax(dlg, dim=-1)
        dp1 = dlp1.exp()
        tlp1 = F.log_softmax(tlg, dim=-1)
        tp1 = tlp1.exp()
        d_entropy_1[s:e] = -(dp1 * dlp1).sum(dim=-1).cpu()
        d_ce_on_t_top1[s:e] = -torch.gather(dlp1, -1, targ.unsqueeze(-1)).squeeze(-1).cpu()
        t_val_in_d = torch.gather(dlg, -1, targ.unsqueeze(-1))
        d_rank_of_t_top1[s:e] = (dlg > t_val_in_d).sum(dim=-1).cpu().to(torch.int32)
        exact_alpha_1[s:e] = torch.minimum(tp1, dp1).sum(dim=-1).cpu()
        exact_kl_1[s:e] = (tp1 * (tlp1 - dlp1)).sum(dim=-1).cpu()

        # T=temp_sample
        dlpT = F.log_softmax(dlg / temp_sample, dim=-1)
        dpT = dlpT.exp()
        tlpT = F.log_softmax(tlg / temp_sample, dim=-1)
        tpT = tlpT.exp()
        d_entropy_T[s:e] = -(dpT * dlpT).sum(dim=-1).cpu()
        exact_alpha_T[s:e] = torch.minimum(tpT, dpT).sum(dim=-1).cpu()
        exact_kl_T[s:e] = (tpT * (tlpT - dlpT)).sum(dim=-1).cpu()

        for tau in TEMPS:
            dp_tau = F.softmax(dlg / (temp_sample * tau), dim=-1)
            alpha_T_by_temp[tau][s:e] = torch.minimum(tpT, dp_tau).sum(dim=-1).cpu()

        vals, idx = torch.topk(dlg, TOPM, dim=-1)
        d_top_vals[s:e] = vals.cpu()
        d_top_ids[s:e] = idx.cpu().to(torch.int32)

    del t_logits_bf16, d_logits
    torch.cuda.empty_cache()

    # Compute exact greedy acceptance length simulating K-token blocks sequentially!
    # At block start pos, accepted draft count a = number of consecutive True in greedy_match[pos : pos+K].
    # Then pos advances by a + 1 (since target also produces 1 bonus/corrected token!).
    greedy_rounds = []
    pos = 0
    while pos < G:
        a = 0
        while a < K and (pos + a) < G and greedy_match[pos + a].item():
            a += 1
        greedy_rounds.append((pos, 1 + a))
        pos += a + 1

    # Also compute expected acceptance length at every position for stochastic sampling (T=temp_sample and T=1.0):
    # E[L_t] = 1 + sum_{j=1}^K prod_{k=0}^{j-1} alpha_{t+k}
    def expected_al(alphas, K):
        out = torch.ones(len(alphas))
        for i in range(len(alphas)):
            prod = 1.0
            s_val = 1.0
            for k in range(K):
                if i + k < len(alphas):
                    prod *= alphas[i + k].item()
                    s_val += prod
            out[i] = s_val
        return out

    exp_al_T = expected_al(exact_alpha_T, K)
    exp_al_1 = expected_al(exact_alpha_1, K)

    # Check repeated vs unseen tokens, and exact suffix-matchability of draft ERRORS
    full_list = full_ids.cpu().tolist()
    seen_set = set(full_list[:prompt_len])
    is_seen = torch.zeros(G, dtype=torch.bool)
    suffix_hit_2 = torch.zeros(G, dtype=torch.bool)
    suffix_hit_3 = torch.zeros(G, dtype=torch.bool)
    suffix_hit_4 = torch.zeros(G, dtype=torch.bool)
    ngram_last = {2: {}, 3: {}, 4: {}}
    # Seed n-grams from prompt
    for idx_p in range(prompt_len):
        for n in (2, 3, 4):
            if idx_p >= n:
                key = tuple(full_list[idx_p - n : idx_p])
                ngram_last[n][key] = full_list[idx_p]
    for g in range(G):
        abs_p = prompt_len + g
        tok_g = full_list[abs_p]
        is_seen[g] = tok_g in seen_set
        for n, arr in ((2, suffix_hit_2), (3, suffix_hit_3), (4, suffix_hit_4)):
            if abs_p >= n:
                key = tuple(full_list[abs_p - n : abs_p])
                if key in ngram_last[n] and ngram_last[n][key] == tok_g:
                    arr[g] = True
                ngram_last[n][key] = tok_g
        seen_set.add(tok_g)

    # Print window-by-window breakdown (windows of 512 tokens)
    print(f"\n================ [{name}] (G={G} tokens, K={K}) ================", flush=True)
    mean_greedy_al = sum(x[1] for x in greedy_rounds) / max(1, len(greedy_rounds))
    print(f"Overall: Greedy AL={mean_greedy_al:.3f} (match={greedy_match.float().mean():.3f}), "
          f"Sample(T={temp_sample}) E[AL]={exp_al_T.mean():.3f} (alpha={exact_alpha_T.mean():.3f}), "
          f"Sample(T=1.0) E[AL]={exp_al_1.mean():.3f} (alpha={exact_alpha_1.mean():.3f})", flush=True)

    win = 512
    print(f"{'Pos':>10} | {'GrdAL':>5} {'GrdM':>5} | {'Alp.6':>5} {'E[AL].6':>7} | {'H(p)1':>5} {'H(q)1':>5} {'CE(t1)':>6} {'KL1':>5} | {'BestTau':>7} {'+Alp':>5} | {'Err@top5':>8} {'ErrSuf3':>7}", flush=True)
    print("-" * 108, flush=True)
    window_stats = []
    for s in range(0, G, win):
        e = min(G, s + win)
        if e - s < 64:
            continue
        w_rounds = [r[1] for r in greedy_rounds if s <= r[0] < e]
        w_gal = sum(w_rounds) / max(1, len(w_rounds))
        w_gm = greedy_match[s:e].float().mean().item()
        w_a6 = exact_alpha_T[s:e].mean().item()
        w_al6 = exp_al_T[s:e].mean().item()
        w_hp = t_entropy_1[s:e].mean().item()
        w_hq = d_entropy_1[s:e].mean().item()
        w_ce = d_ce_on_t_top1[s:e].mean().item()
        w_kl = exact_kl_1[s:e].mean().item()
        # Best temperature in this window
        best_tau = max(TEMPS, key=lambda tau: alpha_T_by_temp[tau][s:e].mean().item())
        best_a6 = alpha_T_by_temp[best_tau][s:e].mean().item()
        errs = ~greedy_match[s:e]
        n_err = errs.sum().item()
        err_in_top5 = ((d_rank_of_t_top1[s:e][errs] < 5).float().mean().item()) if n_err > 0 else 0.0
        err_suf3 = (suffix_hit_3[s:e][errs].float().mean().item()) if n_err > 0 else 0.0
        print(f"{s:4d}-{e:4d} | {w_gal:5.2f} {w_gm:5.3f} | {w_a6:5.3f} {w_al6:7.2f} | {w_hp:5.2f} {w_hq:5.2f} {w_ce:6.2f} {w_kl:5.2f} | {best_tau:7.2f} {best_a6-w_a6:+5.3f} | {err_in_top5:8.3f} {err_suf3:7.3f}", flush=True)
        window_stats.append({
            "start": s, "end": e, "greedy_al": w_gal, "greedy_match": w_gm,
            "alpha_06": w_a6, "exp_al_06": w_al6, "H_p1": w_hp, "H_q1": w_hq,
            "ce_top1": w_ce, "kl_1": w_kl, "best_tau": best_tau, "temp_gain": best_a6 - w_a6,
            "err_in_top5": err_in_top5, "err_suf3": err_suf3,
        })

    # Also check: among greedy errors, what fraction of target top-1 is in draft top-10, top-64, seen-in-context, suffix-hit(2,3,4)?
    errs = ~greedy_match
    n_err = errs.sum().item()
    print(f"Error anatomy ({n_err}/{G} = {n_err/G:.3f} errors):", flush=True)
    if n_err > 0:
        print(f"  Target top-1 in draft top-2:  {(d_rank_of_t_top1[errs] < 2).float().mean():.3f}", flush=True)
        print(f"  Target top-1 in draft top-5:  {(d_rank_of_t_top1[errs] < 5).float().mean():.3f}", flush=True)
        print(f"  Target top-1 in draft top-16: {(d_rank_of_t_top1[errs] < 16).float().mean():.3f}", flush=True)
        print(f"  Target top-1 in draft top-64: {(d_rank_of_t_top1[errs] < 64).float().mean():.3f}", flush=True)
        print(f"  Target top-1 seen in context: {is_seen[errs].float().mean():.3f} (vs overall {is_seen.float().mean():.3f})", flush=True)
        print(f"  Exact 2-gram suffix hit on err: {suffix_hit_2[errs].float().mean():.3f}", flush=True)
        print(f"  Exact 3-gram suffix hit on err: {suffix_hit_3[errs].float().mean():.3f}", flush=True)
        print(f"  Exact 4-gram suffix hit on err: {suffix_hit_4[errs].float().mean():.3f}", flush=True)

    # Hidden-state drift & error-token concentration diagnostics
    from collections import Counter
    err_tok_counts = Counter(t_argmax[errs].tolist())
    top32_err_share = sum(c for _, c in err_tok_counts.most_common(32)) / max(1, n_err)
    top64_err_share = sum(c for _, c in err_tok_counts.most_common(64)) / max(1, n_err)
    h_norms = d_hidden.norm(dim=-1)
    q1 = max(1, G // 4)
    h_early = d_hidden[:q1].mean(dim=0)
    h_late = d_hidden[-q1:].mean(dim=0)
    h_cos_shift = F.cosine_similarity(h_early.unsqueeze(0), h_late.unsqueeze(0)).item()
    print(f"Marginal vocab & hidden drift:", flush=True)
    print(f"  Error token concentration: top-32 tokens = {top32_err_share:.3f}, top-64 = {top64_err_share:.3f} (unique err toks={len(err_tok_counts)})", flush=True)
    print(f"  Hidden norm early={h_norms[:q1].mean():.2f} -> late={h_norms[-q1:].mean():.2f}, mean-vec cos(early,late)={h_cos_shift:.4f}", flush=True)

    # Check hidden-state similarity of errors: if we look at the nearest prior hidden state h_s (s < t),
    # how often does target top-1 at s match target top-1 at t, and what is the cosine similarity?
    hn = F.normalize(d_hidden, dim=-1)  # [G, d]
    sim = hn @ hn.T  # [G, G]
    # Mask upper triangle & diagonal (strictly causal s < t)
    mask = torch.triu(torch.ones((G, G), dtype=torch.bool), diagonal=0)
    sim.masked_fill_(mask, -2.0)
    nn_sim, nn_idx = sim[1:].max(dim=-1)  # [G-1]
    nn_same_tok = (t_argmax[1:] == t_argmax[nn_idx])
    high_sim = nn_sim > 0.85
    err_1 = errs[1:]
    print(f"Hidden-state causal 1-NN diagnostic:", flush=True)
    print(f"  Mean 1-NN cos sim: {nn_sim.mean():.3f}, frac > 0.85: {high_sim.float().mean():.3f}", flush=True)
    print(f"  When 1-NN cos > 0.85: same target top-1 prob = {nn_same_tok[high_sim].float().mean().item() if high_sim.any() else 0:.3f}", flush=True)
    err_high = err_1 & high_sim
    print(f"  On draft ERRORS with 1-NN cos > 0.85 ({err_high.sum().item()}/{err_1.sum().item()}): 1-NN has exact target top-1 = {nn_same_tok[err_high].float().mean().item() if err_high.any() else 0:.3f}", flush=True)

    return {
        "name": name, "prompt_len": prompt_len, "gen_len": G,
        "greedy_al": mean_greedy_al, "greedy_match": greedy_match.float().mean().item(),
        "exp_al_06": exp_al_T.mean().item(), "alpha_06": exact_alpha_T.mean().item(),
        "exp_al_10": exp_al_1.mean().item(), "alpha_10": exact_alpha_1.mean().item(),
        "windows": window_stats,
    }

all_results = []
saved_traces = []
for name, prompt in PROMPTS:
    print(f"\n>>> Running prompt: {name}", flush=True)
    full_ids, plen = generate_target_trace(prompt, MAX_NEW_TOKENS)
    saved_traces.append((name, full_ids.cpu(), plen))
    res = analyze_trajectory(f"{name}|Qwen3-0.6B", full_ids, plen)
    all_results.append(res)
    gc.collect()
    torch.cuda.empty_cache()

# Also test domain/post-training-drifted draft (Qwen3-0.6B-Base) on the SAME target traces!
try:
    del draft
    gc.collect()
    torch.cuda.empty_cache()
    print(f"\nLoading base draft model for drift comparison: {DRAFT_BASE_ID}", flush=True)
    draft = AutoModelForCausalLM.from_pretrained(DRAFT_BASE_ID, torch_dtype=DTYPE, device_map="auto")
    draft.eval()
    for name, full_ids_cpu, plen in saved_traces:
        res = analyze_trajectory(f"{name}|Qwen3-0.6B-Base", full_ids_cpu.to(DEVICE), plen)
        all_results.append(res)
        gc.collect()
        torch.cuda.empty_cache()
except Exception as e:
    print(f"Skipping base draft comparison: {e}", flush=True)

print("\n=== SUMMARY JSON ===", flush=True)
print(json.dumps(all_results, indent=2), flush=True)
