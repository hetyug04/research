import json
import os
import re
import time
import math
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask
import rocm_opt

OUT_DIR = r"C:\Users\Het\.gemini\antigravity\scratch\dllm-parallel-unmasking"
os.makedirs(OUT_DIR, exist_ok=True)


def load_a2d_qwen3(repo: str, dtype: torch.dtype):
    cfg = Qwen3Config.from_pretrained(repo)
    model = Qwen3ForCausalLM.from_pretrained(repo, config=cfg, dtype=dtype)
    for layer in model.model.layers:
        layer.self_attn.is_causal = False
    rocm_opt.transpose_linear_weights(model)
    model = model.to("cuda").eval()
    return model


@torch.no_grad()
def forward_bidir(model, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
    B, S = input_ids.shape
    device = input_ids.device
    if attention_mask is None:
        attention_mask = torch.ones((B, S), dtype=torch.long, device=device)
    mask_4d = _prepare_4d_attention_mask(attention_mask, model.dtype)
    mask_map = {"full_attention": mask_4d, "sliding_attention": mask_4d}
    out = model.model(input_ids=input_ids, attention_mask=mask_map, use_cache=False)
    logits = model.lm_head(out.last_hidden_state)
    return logits, out.last_hidden_state


def extract_gsm8k_gold(answer_text: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", answer_text)
    if m:
        return m.group(1).replace(",", "").strip()
    return ""


def extract_pred_number(text: str) -> str:
    # Check #### first, then \boxed{}, then last number
    m = re.search(r"####\s*\$?\s*([-+]?[\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    m = re.search(r"\\boxed\{\s*\$?\s*([-+]?[\d,\.]+)\s*\}", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").strip().rstrip(".")
    return ""


def numeric_match(pred: str, gold: str) -> bool:
    if not pred or not gold:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred == gold


def ngram_repeat_rate(token_ids, n=4):
    if len(token_ids) < n:
        return 0.0
    ngrams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def build_prompts(tokenizer, questions):
    encoded = []
    for q in questions:
        msgs = [
            {"role": "system", "content": "You are a helpful AI assistant. Solve the math problem step by step and put the final numerical answer after ####."},
            {"role": "user", "content": q},
        ]
        out = tokenizer.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False
        )
        ids = out["input_ids"] if hasattr(out, "keys") else list(out)
        encoded.append(ids)
    return encoded


@torch.no_grad()
def generate_batch(
    model,
    encoded_prompts,
    tokenizer,
    max_new_tokens=192,
    block_size=64,
    mode="fixed_k",
    k_per_step=1,
    conf_thresh=0.9,
    entropy_budget=0.5,
    log_trace=False,
):
    device = model.device
    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    B = len(encoded_prompts)
    prompt_lens = [len(e) for e in encoded_prompts]
    max_p = max(prompt_lens)
    total_len = max_p + max_new_tokens

    x = torch.full((B, total_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((B, total_len), dtype=torch.long, device=device)
    for i, ids in enumerate(encoded_prompts):
        L = len(ids)
        x[i, :L] = torch.tensor(ids, dtype=torch.long, device=device)
        x[i, L : L + max_new_tokens] = mask_id
        attn_mask[i, : L + max_new_tokens] = 1

    num_blocks = max_new_tokens // block_size
    nfe_per_sample = [0] * B
    total_batch_nfe = 0
    step_commit_counts = [[] for _ in range(B)]
    traces = [[] for _ in range(B)] if log_trace else None

    t0 = time.perf_counter()
    for blk in range(num_blocks):
        b_starts = [p + blk * block_size for p in prompt_lens]
        b_ends = [s + block_size for s in b_starts]

        # Run until all samples have finished this block
        while True:
            active_samples = []
            for i in range(B):
                if (x[i, b_starts[i] : b_ends[i]] == mask_id).any():
                    active_samples.append(i)
            if not active_samples:
                break

            # Forward pass on active samples only
            sub_x = x[active_samples]
            sub_attn = attn_mask[active_samples]
            logits, _ = forward_bidir(model, sub_x, sub_attn)
            total_batch_nfe += 1

            for idx_in_sub, i in enumerate(active_samples):
                nfe_per_sample[i] += 1
                s, e = b_starts[i], b_ends[i]
                blk_x = x[i, s:e]
                blk_mask = blk_x == mask_id
                rem_positions = torch.nonzero(blk_mask, as_tuple=False).squeeze(-1)
                if rem_positions.numel() == 0:
                    continue

                blk_logits = logits[idx_in_sub, s:e].float()
                probs = F.softmax(blk_logits, dim=-1)
                conf, pred = probs.max(dim=-1)

                # Compute entropy for masked positions
                rem_probs = probs[rem_positions]
                rem_ent = -(rem_probs * (rem_probs.clamp_min(1e-12)).log()).sum(dim=-1)
                rem_conf = conf[rem_positions]
                rem_pred = pred[rem_positions]

                if mode == "fixed_k":
                    k = min(k_per_step, rem_positions.numel())
                    _, top_idx = torch.topk(rem_conf, k=k)
                    chosen_local = rem_positions[top_idx]
                elif mode == "conf_thresh":
                    above = torch.nonzero(rem_conf >= conf_thresh, as_tuple=False).squeeze(-1)
                    if above.numel() == 0:
                        best = torch.argmax(rem_conf).unsqueeze(0)
                        chosen_local = rem_positions[best]
                    else:
                        chosen_local = rem_positions[above]
                elif mode == "eb_sampler":
                    # Sort by entropy ascending; add while cumulative entropy <= budget (at least 1)
                    order = torch.argsort(rem_ent, descending=False)
                    cum_ent = torch.cumsum(rem_ent[order], dim=0)
                    keep = cum_ent <= entropy_budget
                    keep[0] = True
                    chosen_local = rem_positions[order[keep]]
                else:
                    raise ValueError(mode)

                chosen_global = s + chosen_local
                chosen_tokens = pred[chosen_local]
                x[i, chosen_global] = chosen_tokens
                step_commit_counts[i].append(int(chosen_local.numel()))

                if log_trace:
                    traces[i].append({
                        "block": blk,
                        "positions": [int(p.item()) for p in chosen_local],
                        "tokens": [int(t.item()) for t in chosen_tokens],
                        "confs": [round(float(conf[p].item()), 4) for p in chosen_local],
                        "ents": [round(float(-(probs[p] * probs[p].clamp_min(1e-12).log()).sum().item()), 4) for p in chosen_local],
                        "rem_before": int(rem_positions.numel()),
                    })

        # Early-stop subsequent blocks if sample already produced EOS inside this block
        # (Still keep uniform comparison: if EOS appeared in completed blocks, fill remaining masks with EOS)
        for i in range(B):
            gen_so_far = x[i, prompt_lens[i] : b_ends[i]]
            if (gen_so_far == eos_id).any():
                x[i, b_ends[i] : prompt_lens[i] + max_new_tokens] = eos_id

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    outputs = []
    for i in range(B):
        toks = x[i, prompt_lens[i] : prompt_lens[i] + max_new_tokens].tolist()
        if eos_id in toks:
            toks = toks[: toks.index(eos_id)]
        txt = tokenizer.decode(toks, skip_special_tokens=True)
        outputs.append({
            "text": txt,
            "tokens": toks,
            "gen_len": len(toks),
            "nfe": nfe_per_sample[i],
            "avg_k": (sum(step_commit_counts[i]) / max(1, len(step_commit_counts[i]))),
            "rep4": ngram_repeat_rate(toks, 4),
            "trace": traces[i] if log_trace else None,
        })
    return outputs, elapsed, total_batch_nfe


@torch.no_grad()
def measure_parallel_flip_diagnostics(model, encoded_prompts, tokenizer, conf_thresh=0.80, max_new_tokens=128, block_size=64):
    """
    Run conf_thresh decoding on a small batch and directly measure:
    Whenever |S| >= 2 tokens are committed simultaneously at a step,
    compare parallel predictions against:
    (a) Sequential unmasking of the SAME set S in descending confidence order (1 token at a time)
    Record:
      - flip rate (argmax token changes after earlier tokens in S are committed)
      - KL / log-prob drop of committed token
      - distance between flipping position and committed positions
      - whether flipping position is adjacent, duplicate token, or far-downstream
    """
    device = model.device
    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    flip_events = []
    total_parallel_tokens = 0
    total_parallel_steps = 0
    total_flips = 0
    flip_by_dist = {"adj_1": [0, 0], "near_2_4": [0, 0], "mid_5_16": [0, 0], "far_17+": [0, 0]}
    flip_by_offset_ahead = {"front_0_3": [0, 0], "mid_4_15": [0, 0], "far_16+": [0, 0]}
    same_tok_adj_flips = [0, 0]  # [flips, total] when parallel predicts identical token to adjacent committed pos

    for s_idx, ids in enumerate(encoded_prompts):
        L = len(ids)
        total_len = L + max_new_tokens
        x = torch.full((1, total_len), pad_id, dtype=torch.long, device=device)
        x[0, :L] = torch.tensor(ids, dtype=torch.long, device=device)
        x[0, L : L + max_new_tokens] = mask_id

        num_blocks = max_new_tokens // block_size
        for blk in range(num_blocks):
            s = L + blk * block_size
            e = s + block_size
            while (x[0, s:e] == mask_id).any():
                logits_full, _ = forward_bidir(model, x)
                logits = logits_full[0, s:e].float()
                probs = F.softmax(logits, dim=-1)
                conf, pred = probs.max(dim=-1)
                rem = torch.nonzero(x[0, s:e] == mask_id, as_tuple=False).squeeze(-1)
                rem_conf = conf[rem]

                above = torch.nonzero(rem_conf >= conf_thresh, as_tuple=False).squeeze(-1)
                if above.numel() == 0:
                    chosen = rem[torch.argmax(rem_conf).unsqueeze(0)]
                else:
                    # sort descending confidence
                    sub = rem[above]
                    order = torch.argsort(conf[sub], descending=True)
                    chosen = sub[order]

                # First leftmost remaining mask position (frontier)
                frontier = int(rem.min().item())

                if chosen.numel() >= 2:
                    total_parallel_steps += 1
                    # Simulate sequential unmasking of chosen[0], then check chosen[1:]
                    # To stay fast, test full sequential unmasking for up to first 6 chosen tokens (or all if <=6)
                    x_seq = x.clone()
                    committed_so_far = []
                    committed_toks = {}
                    for m_idx in range(min(chosen.numel(), 8)):
                        pos = int(chosen[m_idx].item())
                        par_tok = int(pred[pos].item())
                        par_p = float(probs[pos, par_tok].item())
                        if m_idx == 0:
                            x_seq[0, s + pos] = par_tok
                            committed_so_far.append(pos)
                            committed_toks[pos] = par_tok
                            continue

                        total_parallel_tokens += 1
                        seq_logits_full, _ = forward_bidir(model, x_seq)
                        seq_logits = seq_logits_full[0, s + pos].float()
                        seq_probs = F.softmax(seq_logits, dim=-1)
                        seq_tok = int(seq_probs.argmax().item())
                        seq_p_of_par = float(seq_probs[par_tok].item())
                        seq_p_top = float(seq_probs[seq_tok].item())
                        flipped = (seq_tok != par_tok)

                        min_dist = min(abs(pos - c) for c in committed_so_far)
                        if min_dist == 1:
                            db = "adj_1"
                        elif min_dist <= 4:
                            db = "near_2_4"
                        elif min_dist <= 16:
                            db = "mid_5_16"
                        else:
                            db = "far_17+"
                        flip_by_dist[db][1] += 1
                        if flipped:
                            flip_by_dist[db][0] += 1
                            total_flips += 1

                        off = pos - frontier
                        if off <= 3:
                            ob = "front_0_3"
                        elif off <= 15:
                            ob = "mid_4_15"
                        else:
                            ob = "far_16+"
                        flip_by_offset_ahead[ob][1] += 1
                        if flipped:
                            flip_by_offset_ahead[ob][0] += 1

                        adj_same = any(abs(pos - c) <= 2 and committed_toks[c] == par_tok for c in committed_so_far)
                        if adj_same:
                            same_tok_adj_flips[1] += 1
                            if flipped:
                                same_tok_adj_flips[0] += 1

                        if flipped and len(flip_events) < 40:
                            flip_events.append({
                                "sample": s_idx,
                                "blk": blk,
                                "pos": pos,
                                "frontier": frontier,
                                "min_dist": min_dist,
                                "par_tok": tokenizer.decode([par_tok]),
                                "par_p": round(par_p, 4),
                                "seq_tok": tokenizer.decode([seq_tok]),
                                "seq_p": round(seq_p_top, 4),
                                "seq_p_of_par": round(seq_p_of_par, 4),
                                "adj_same": adj_same,
                                "batch_size": int(chosen.numel()),
                            })

                        x_seq[0, s + pos] = seq_tok
                        committed_so_far.append(pos)
                        committed_toks[pos] = seq_tok

                # Actually apply parallel commit to x
                x[0, s + chosen] = pred[chosen]

            if (x[0, L:e] == eos_id).any():
                break

    return {
        "total_parallel_steps": total_parallel_steps,
        "total_checked_parallel_tokens": total_parallel_tokens,
        "total_flips": total_flips,
        "flip_rate": total_flips / max(1, total_parallel_tokens),
        "flip_by_dist": flip_by_dist,
        "flip_by_offset_ahead": flip_by_offset_ahead,
        "same_tok_adj_flips": same_tok_adj_flips,
        "sample_flip_events": flip_events[:25],
    }


def main():
    print("GPU:", rocm_opt.gpu_info())
    dtype = rocm_opt.preferred_dtype()
    assert dtype == torch.float16, f"Expected float16 on RDNA2, got {dtype}"

    repo = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
    print(f"Loading {repo} in {dtype}...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(repo)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_a2d_qwen3(repo, dtype)
    print(f"Loaded in {time.perf_counter()-t0:.2f}s, mask_token_id={tokenizer.mask_token_id}, eos={tokenizer.eos_token_id}")

    # Sanity check 1: bidirectional attention truly active
    test_a = torch.tensor([[100, 200, 300, 400]], device="cuda")
    test_b = torch.tensor([[100, 200, 300, 500]], device="cuda")
    la, _ = forward_bidir(model, test_a)
    lb, _ = forward_bidir(model, test_b)
    bidir_diff = (la[0, 0] - lb[0, 0]).abs().max().item()
    print(f"Sanity bidir diff at pos 0 when pos 3 changes: {bidir_diff:.4f}")
    assert bidir_diff > 1e-2, "Attention is NOT bidirectional!"

    # Sanity check 2: check one README math prompt
    smoke_enc = build_prompts(tokenizer, ["Lily can run 12 kilometers per hour for 4 hours. After that, she runs 10 kilometers per hour. How many kilometers can she run in 10 hours?"])
    smoke_out, smoke_t, _ = generate_batch(model, smoke_enc, tokenizer, max_new_tokens=128, block_size=64, mode="fixed_k", k_per_step=1)
    print(f"Sanity Lily ({smoke_t:.2f}s): {smoke_out[0]['text'][:260].replace(chr(10), ' | ')}")

    # Load GSM8K test split; reserve first 16 for dev diagnosis, 16..115 for held-out test
    ds = load_dataset("openai/gsm8k", "main", split="test")
    dev_items = [ds[i] for i in range(16)]
    questions = [x["question"] for x in dev_items]
    golds = [extract_gsm8k_gold(x["answer"]) for x in dev_items]
    encoded = build_prompts(tokenizer, questions)

    configs = [
        ("k1_ref", dict(mode="fixed_k", k_per_step=1)),
        ("fixed_k4", dict(mode="fixed_k", k_per_step=4)),
        ("conf_0.90", dict(mode="conf_thresh", conf_thresh=0.90)),
        ("conf_0.80", dict(mode="conf_thresh", conf_thresh=0.80)),
        ("conf_0.70", dict(mode="conf_thresh", conf_thresh=0.70)),
        ("eb_0.50", dict(mode="eb_sampler", entropy_budget=0.50)),
        ("eb_1.00", dict(mode="eb_sampler", entropy_budget=1.00)),
    ]

    summary = {}
    all_outputs = {}
    for name, kwargs in configs:
        outs, elapsed, batch_nfe = generate_batch(
            model, encoded, tokenizer, max_new_tokens=192, block_size=64, log_trace=(name in ("k1_ref", "conf_0.80", "eb_1.00")), **kwargs
        )
        correct = 0
        for o, g in zip(outs, golds):
            pred_num = extract_pred_number(o["text"])
            ok = numeric_match(pred_num, g)
            o["pred_num"] = pred_num
            o["gold"] = g
            o["correct"] = ok
            correct += int(ok)
        acc = correct / len(golds)
        avg_nfe = sum(o["nfe"] for o in outs) / len(outs)
        avg_k = sum(o["avg_k"] for o in outs) / len(outs)
        avg_rep4 = sum(o["rep4"] for o in outs) / len(outs)
        avg_len = sum(o["gen_len"] for o in outs) / len(outs)
        summary[name] = {
            "acc": acc,
            "correct": correct,
            "n": len(golds),
            "avg_nfe": round(avg_nfe, 2),
            "batch_nfe": batch_nfe,
            "avg_k": round(avg_k, 2),
            "avg_rep4": round(avg_rep4, 4),
            "avg_len": round(avg_len, 1),
            "elapsed_s": round(elapsed, 2),
        }
        all_outputs[name] = outs
        print(
            f"[{name:10s}] acc={correct:2d}/{len(golds)} ({acc*100:5.1f}%) | "
            f"avg_nfe={avg_nfe:5.1f} (batch={batch_nfe:3d}) | avg_k={avg_k:4.2f} | "
            f"rep4={avg_rep4:.3f} | len={avg_len:5.1f} | {elapsed:5.2f}s"
        )

    # Show concrete disagreements where k1_ref got it right and conf_0.80 or conf_0.70 failed
    print("\n=== CONCRETE FAILURES (k1_ref right vs conf_0.80 / conf_0.70 wrong) ===")
    for idx in range(len(golds)):
        if all_outputs["k1_ref"][idx]["correct"] and (not all_outputs["conf_0.80"][idx]["correct"] or not all_outputs["conf_0.70"][idx]["correct"]):
            print(f"\n--- Sample {idx} (gold={golds[idx]}) ---")
            print("Q:", questions[idx][:180])
            print("k1_ref  :", all_outputs["k1_ref"][idx]["text"][:320].replace("\n", " | "))
            print("conf_0.8:", all_outputs["conf_0.80"][idx]["text"][:320].replace("\n", " | "))
            print("conf_0.7:", all_outputs["conf_0.70"][idx]["text"][:320].replace("\n", " | "))

    # Measure direct parallel-vs-sequential token flips on first 6 dev samples at conf_0.80 and conf_0.70
    print("\n=== DIRECT PARALLEL-VS-SEQUENTIAL FLIP DIAGNOSTIC (6 dev samples) ===")
    diag_080 = measure_parallel_flip_diagnostics(model, encoded[:6], tokenizer, conf_thresh=0.80, max_new_tokens=128, block_size=64)
    diag_070 = measure_parallel_flip_diagnostics(model, encoded[:6], tokenizer, conf_thresh=0.70, max_new_tokens=128, block_size=64)
    for tag, d in [("conf_0.80", diag_080), ("conf_0.70", diag_070)]:
        print(f"\n[{tag}] steps={d['total_parallel_steps']}, checked={d['total_checked_parallel_tokens']}, flips={d['total_flips']} ({d['flip_rate']*100:.2f}%)")
        print("  by_dist:", {k: f"{v[0]}/{v[1]} ({100*v[0]/max(1,v[1]):.1f}%)" for k, v in d["flip_by_dist"].items()})
        print("  by_offset_ahead:", {k: f"{v[0]}/{v[1]} ({100*v[0]/max(1,v[1]):.1f}%)" for k, v in d["flip_by_offset_ahead"].items()})
        print("  adj_same_tok:", d["same_tok_adj_flips"])
        print("  example flips:")
        for ev in d["sample_flip_events"][:10]:
            print("   ", ev)

    with open(os.path.join(OUT_DIR, "diag_baseline.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "diag_080": diag_080, "diag_070": diag_070}, f, indent=2)
    print("\nSaved diag_baseline.json")


if __name__ == "__main__":
    main()
