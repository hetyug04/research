import json
import os
import re
import time
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask
import rocm_opt

OUT_DIR = r"C:\Users\Het\.gemini\antigravity\scratch\dllm-parallel-unmasking"
os.makedirs(OUT_DIR, exist_ok=True)


def extract_gsm8k_gold(answer_text: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", answer_text)
    return m.group(1).replace(",", "").strip() if m else ""


def extract_pred_number(text: str) -> str:
    m = re.search(r"####\s*\$?\s*([-+]?[\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    m = re.search(r"\\boxed\{\s*\$?\s*([-+]?[\d,\.]+)\s*\}", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip().rstrip(".") if nums else ""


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


def load_a2d_qwen3(repo: str, dtype: torch.dtype):
    cfg = Qwen3Config.from_pretrained(repo)
    model = Qwen3ForCausalLM.from_pretrained(repo, config=cfg, dtype=dtype)
    for layer in model.model.layers:
        layer.self_attn.is_causal = False
    rocm_opt.transpose_linear_weights(model)
    return model.to("cuda").eval()


@torch.no_grad()
def forward_bidir_slice(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, slice_start: int, slice_end: int):
    mask_4d = _prepare_4d_attention_mask(attention_mask, model.dtype)
    mask_map = {"full_attention": mask_4d, "sliding_attention": mask_4d}
    out = model.model(input_ids=input_ids, attention_mask=mask_map, use_cache=False)
    h_slice = out.last_hidden_state[:, slice_start:slice_end, :]
    logits_slice = model.lm_head(h_slice)
    return logits_slice, h_slice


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
    batch_chunk=16,
):
    device = model.device
    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    all_outs = []
    total_elapsed = 0.0
    for c0 in range(0, len(encoded_prompts), batch_chunk):
        chunk = encoded_prompts[c0 : c0 + batch_chunk]
        B = len(chunk)
        prompt_lens = [len(e) for e in chunk]
        max_p = max(prompt_lens)
        total_len = max_p + max_new_tokens

        x = torch.full((B, total_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((B, total_len), dtype=torch.long, device=device)
        for i, ids in enumerate(chunk):
            L = len(ids)
            x[i, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            x[i, L : L + max_new_tokens] = mask_id
            attn_mask[i, : L + max_new_tokens] = 1

        num_blocks = max_new_tokens // block_size
        nfe_per_sample = [0] * B
        step_commit_counts = [[] for _ in range(B)]

        t0 = time.perf_counter()
        for blk in range(num_blocks):
            b_starts = [p + blk * block_size for p in prompt_lens]
            b_ends = [s + block_size for s in b_starts]
            while True:
                active = [i for i in range(B) if (x[i, b_starts[i] : b_ends[i]] == mask_id).any()]
                if not active:
                    break
                s_min = min(b_starts[i] for i in active)
                e_max = max(b_ends[i] for i in active)
                sub_x = x[active]
                sub_attn = attn_mask[active]
                logits_sl, _ = forward_bidir_slice(model, sub_x, sub_attn, s_min, e_max)

                for idx_sub, i in enumerate(active):
                    nfe_per_sample[i] += 1
                    s, e = b_starts[i], b_ends[i]
                    rel_s, rel_e = s - s_min, e - s_min
                    blk_x = x[i, s:e]
                    rem = torch.nonzero(blk_x == mask_id, as_tuple=False).squeeze(-1)
                    if rem.numel() == 0:
                        continue
                    blk_logits = logits_sl[idx_sub, rel_s:rel_e].float()
                    probs = F.softmax(blk_logits, dim=-1)
                    conf, pred = probs.max(dim=-1)
                    rem_conf = conf[rem]

                    if mode == "fixed_k":
                        k = min(k_per_step, rem.numel())
                        _, top_idx = torch.topk(rem_conf, k=k)
                        chosen = rem[top_idx]
                    elif mode == "conf_thresh":
                        above = torch.nonzero(rem_conf >= conf_thresh, as_tuple=False).squeeze(-1)
                        if above.numel() == 0:
                            chosen = rem[torch.argmax(rem_conf).unsqueeze(0)]
                        else:
                            chosen = rem[above]
                    elif mode == "eb_sampler":
                        rem_probs = probs[rem]
                        rem_ent = -(rem_probs * rem_probs.clamp_min(1e-12).log()).sum(dim=-1)
                        order = torch.argsort(rem_ent, descending=False)
                        keep = torch.cumsum(rem_ent[order], dim=0) <= entropy_budget
                        keep[0] = True
                        chosen = rem[order[keep]]
                    else:
                        raise ValueError(mode)

                    x[i, s + chosen] = pred[chosen]
                    step_commit_counts[i].append(int(chosen.numel()))

            for i in range(B):
                if (x[i, prompt_lens[i] : b_ends[i]] == eos_id).any():
                    x[i, b_ends[i] : prompt_lens[i] + max_new_tokens] = eos_id

        torch.cuda.synchronize()
        total_elapsed += time.perf_counter() - t0

        for i in range(B):
            toks = x[i, prompt_lens[i] : prompt_lens[i] + max_new_tokens].tolist()
            if eos_id in toks:
                toks = toks[: toks.index(eos_id)]
            all_outs.append({
                "text": tokenizer.decode(toks, skip_special_tokens=True),
                "tokens": toks,
                "gen_len": len(toks),
                "nfe": nfe_per_sample[i],
                "avg_k": sum(step_commit_counts[i]) / max(1, len(step_commit_counts[i])),
                "rep4": ngram_repeat_rate(toks, 4),
            })
    return all_outs, total_elapsed


@torch.no_grad()
def deep_flip_anatomy(model, encoded_prompts, tokenizer, mode="conf_thresh", conf_thresh=0.45, k_per_step=8, max_new_tokens=128, block_size=64):
    """
    Measure exact anatomy of parallel-vs-sequential token flips:
    1) Flip rate by distance to previously committed token in same step
    2) Whether flipping token is a 1-token or 2-token SHIFT of a neighboring parallel prediction (alignment/phase slip!)
    3) Whether flipping token is detected by:
       - unmasked-position self-echo check on next step (does model(x_next) still predict the committed token, or disagree?)
       - cosine similarity of last hidden states between simultaneously committed tokens
       - token confidence / margin p1-p2
    """
    device = model.device
    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    stats = {
        "checked": 0, "flips": 0,
        "by_dist": {"d1": [0, 0], "d2": [0, 0], "d3_4": [0, 0], "d5_8": [0, 0], "d9+": [0, 0]},
        "by_conf": {"<0.5": [0, 0], "0.5-0.7": [0, 0], "0.7-0.85": [0, 0], ">=0.85": [0, 0]},
        "shift_slip_count": 0,  # seq_tok equals par_tok of pos-1 or pos+1
        "dup_adj_count": 0,     # par_tok equals committed par_tok at distance 1
        "next_step_self_disagree_on_flip": [0, 0],    # [disagreed, total_flips]
        "next_step_self_disagree_on_nonflip": [0, 0], # [disagreed, total_nonflips]
        "cos_sim_flip_sum": 0.0, "cos_sim_nonflip_sum": 0.0,
        "examples": [],
    }

    for s_idx, ids in enumerate(encoded_prompts):
        L = len(ids)
        total_len = L + max_new_tokens
        x = torch.full((1, total_len), pad_id, dtype=torch.long, device=device)
        attn = torch.ones((1, total_len), dtype=torch.long, device=device)
        x[0, :L] = torch.tensor(ids, dtype=torch.long, device=device)
        x[0, L : L + max_new_tokens] = mask_id

        for blk in range(max_new_tokens // block_size):
            s = L + blk * block_size
            e = s + block_size
            while (x[0, s:e] == mask_id).any():
                logits_sl, h_sl = forward_bidir_slice(model, x, attn, s, e)
                logits = logits_sl[0].float()
                h = F.normalize(h_sl[0].float(), dim=-1)
                probs = F.softmax(logits, dim=-1)
                conf, pred = probs.max(dim=-1)
                rem = torch.nonzero(x[0, s:e] == mask_id, as_tuple=False).squeeze(-1)

                if mode == "conf_thresh":
                    above = torch.nonzero(conf[rem] >= conf_thresh, as_tuple=False).squeeze(-1)
                    if above.numel() == 0:
                        chosen = rem[torch.argmax(conf[rem]).unsqueeze(0)]
                    else:
                        sub = rem[above]
                        chosen = sub[torch.argsort(conf[sub], descending=True)]
                else:
                    k = min(k_per_step, rem.numel())
                    _, top_idx = torch.topk(conf[rem], k=k)
                    chosen = rem[top_idx]

                # Apply parallel step on x_next to check next-step unmasked-position logits
                x_next = x.clone()
                x_next[0, s + chosen] = pred[chosen]

                if chosen.numel() >= 2:
                    # Check next-step self-consistency at unmasked positions!
                    next_logits_sl, _ = forward_bidir_slice(model, x_next, attn, s, e)
                    next_pred = next_logits_sl[0].argmax(dim=-1)

                    # Sequential ground-truth check for up to first 6 chosen tokens
                    x_seq = x.clone()
                    committed = []
                    par_pred_map = {int(p.item()): int(pred[p].item()) for p in chosen}
                    for m_idx in range(min(chosen.numel(), 6)):
                        pos = int(chosen[m_idx].item())
                        par_tok = int(pred[pos].item())
                        par_p = float(conf[pos].item())
                        if m_idx == 0:
                            x_seq[0, s + pos] = par_tok
                            committed.append(pos)
                            continue

                        seq_logits_sl, _ = forward_bidir_slice(model, x_seq, attn, s + pos, s + pos + 1)
                        seq_probs = F.softmax(seq_logits_sl[0, 0].float(), dim=-1)
                        seq_tok = int(seq_probs.argmax().item())
                        flipped = (seq_tok != par_tok)

                        min_dist = min(abs(pos - c) for c in committed)
                        max_cos = max(float((h[pos] * h[c]).sum().item()) for c in committed)
                        next_disagree = (int(next_pred[pos].item()) != par_tok)

                        stats["checked"] += 1
                        db = "d1" if min_dist == 1 else ("d2" if min_dist == 2 else ("d3_4" if min_dist <= 4 else ("d5_8" if min_dist <= 8 else "d9+")))
                        stats["by_dist"][db][1] += 1
                        cb = "<0.5" if par_p < 0.5 else ("0.5-0.7" if par_p < 0.7 else ("0.7-0.85" if par_p < 0.85 else ">=0.85"))
                        stats["by_conf"][cb][1] += 1

                        if flipped:
                            stats["flips"] += 1
                            stats["by_dist"][db][0] += 1
                            stats["by_conf"][cb][0] += 1
                            stats["cos_sim_flip_sum"] += max_cos
                            stats["next_step_self_disagree_on_flip"][1] += 1
                            stats["next_step_self_disagree_on_flip"][0] += int(next_disagree)
                            # Check shift slip: did seq_tok match par_pred of neighbor +-1 or +-2?
                            is_shift = any(par_pred_map.get(pos + d) == seq_tok for d in (-2, -1, 1, 2))
                            is_dup_adj = any(abs(pos - c) == 1 and par_pred_map.get(c) == par_tok for c in committed)
                            stats["shift_slip_count"] += int(is_shift)
                            stats["dup_adj_count"] += int(is_dup_adj)
                            if len(stats["examples"]) < 20:
                                stats["examples"].append({
                                    "s": s_idx, "blk": blk, "pos": pos, "min_d": min_dist,
                                    "par": tokenizer.decode([par_tok]), "par_p": round(par_p, 3),
                                    "seq": tokenizer.decode([seq_tok]), "seq_p": round(float(seq_probs[seq_tok].item()), 3),
                                    "next_pred": tokenizer.decode([int(next_pred[pos].item())]),
                                    "next_disagree": next_disagree, "is_shift": is_shift, "is_dup_adj": is_dup_adj,
                                    "max_cos": round(max_cos, 3),
                                })
                        else:
                            stats["cos_sim_nonflip_sum"] += max_cos
                            stats["next_step_self_disagree_on_nonflip"][1] += 1
                            stats["next_step_self_disagree_on_nonflip"][0] += int(next_disagree)

                        x_seq[0, s + pos] = seq_tok
                        committed.append(pos)

                x = x_next
            if (x[0, L:e] == eos_id).any():
                break

    n_fl = max(1, stats["flips"])
    n_nf = max(1, stats["checked"] - stats["flips"])
    stats["flip_rate"] = stats["flips"] / max(1, stats["checked"])
    stats["mean_cos_flip"] = stats["cos_sim_flip_sum"] / n_fl
    stats["mean_cos_nonflip"] = stats["cos_sim_nonflip_sum"] / n_nf
    return stats


def main():
    dtype = rocm_opt.preferred_dtype()
    repo = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
    tokenizer = AutoTokenizer.from_pretrained(repo)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_a2d_qwen3(repo, dtype)

    ds = load_dataset("openai/gsm8k", "main", split="test")
    dev_items = [ds[i] for i in range(32)]
    questions = [x["question"] for x in dev_items]
    golds = [extract_gsm8k_gold(x["answer"]) for x in dev_items]
    encoded = build_prompts(tokenizer, questions)

    configs = [
        ("k1_ref", dict(mode="fixed_k", k_per_step=1)),
        ("conf_0.80", dict(mode="conf_thresh", conf_thresh=0.80)),
        ("conf_0.60", dict(mode="conf_thresh", conf_thresh=0.60)),
        ("conf_0.50", dict(mode="conf_thresh", conf_thresh=0.50)),
        ("conf_0.40", dict(mode="conf_thresh", conf_thresh=0.40)),
        ("conf_0.30", dict(mode="conf_thresh", conf_thresh=0.30)),
        ("fixed_k4", dict(mode="fixed_k", k_per_step=4)),
        ("fixed_k8", dict(mode="fixed_k", k_per_step=8)),
        ("fixed_k16", dict(mode="fixed_k", k_per_step=16)),
    ]

    summary = {}
    saved_texts = {}
    print("=== 32-SAMPLE GSM8K DEV PARALLEL-SPEEDUP FRONTIER ===", flush=True)
    for name, kwargs in configs:
        outs, elapsed = generate_batch(
            model, encoded, tokenizer, max_new_tokens=192, block_size=64, batch_chunk=16, **kwargs
        )
        correct = sum(numeric_match(extract_pred_number(o["text"]), g) for o, g in zip(outs, golds))
        avg_nfe = sum(o["nfe"] for o in outs) / len(outs)
        avg_k = sum(o["avg_k"] for o in outs) / len(outs)
        avg_rep4 = sum(o["rep4"] for o in outs) / len(outs)
        summary[name] = {
            "acc": correct / len(golds), "correct": correct, "n": len(golds),
            "avg_nfe": round(avg_nfe, 2), "avg_k": round(avg_k, 2),
            "rep4": round(avg_rep4, 4), "elapsed_s": round(elapsed, 2),
        }
        saved_texts[name] = [o["text"] for o in outs]
        print(
            f"[{name:10s}] acc={correct:2d}/32 ({100*correct/32:5.1f}%) | "
            f"nfe={avg_nfe:5.1f} ({192/avg_nfe:4.2f}x) | avg_k={avg_k:5.2f} | rep4={avg_rep4:.3f} | {elapsed:5.1f}s",
            flush=True,
        )

    print("\n=== DEEP FLIP ANATOMY (6 dev samples) ===", flush=True)
    anat_conf45 = deep_flip_anatomy(model, encoded[:6], tokenizer, mode="conf_thresh", conf_thresh=0.45)
    anat_k8 = deep_flip_anatomy(model, encoded[:6], tokenizer, mode="fixed_k", k_per_step=8)
    for tag, st in [("conf_0.45", anat_conf45), ("fixed_k8", anat_k8)]:
        print(f"\n[{tag}] flips={st['flips']}/{st['checked']} ({100*st['flip_rate']:.1f}%)", flush=True)
        print("  by_dist:", {k: f"{v[0]}/{v[1]} ({100*v[0]/max(1,v[1]):.1f}%)" for k, v in st["by_dist"].items()}, flush=True)
        print("  by_conf:", {k: f"{v[0]}/{v[1]} ({100*v[0]/max(1,v[1]):.1f}%)" for k, v in st["by_conf"].items()}, flush=True)
        print(f"  shift_slips={st['shift_slip_count']}/{st['flips']}, dup_adj={st['dup_adj_count']}/{st['flips']}", flush=True)
        print(f"  next_step_self_disagree: on_flip={st['next_step_self_disagree_on_flip']}, on_nonflip={st['next_step_self_disagree_on_nonflip']}", flush=True)
        print(f"  mean_max_cos: flip={st['mean_cos_flip']:.3f} vs nonflip={st['mean_cos_nonflip']:.3f}", flush=True)
        for ex in st["examples"][:8]:
            print("   ", ex, flush=True)

    # Print 3 concrete failure cases where k1_ref succeeded and conf_0.40 or fixed_k8 failed
    print("\n=== CONCRETE FAILURE EXAMPLES (k1_ref right vs conf_0.40 / fixed_k8 wrong) ===", flush=True)
    shown = 0
    for i in range(32):
        ok1 = numeric_match(extract_pred_number(saved_texts["k1_ref"][i]), golds[i])
        ok4 = numeric_match(extract_pred_number(saved_texts["conf_0.40"][i]), golds[i])
        ok8 = numeric_match(extract_pred_number(saved_texts["fixed_k8"][i]), golds[i])
        if ok1 and (not ok4 or not ok8):
            print(f"\n--- Sample {i} (gold={golds[i]}) ---", flush=True)
            print("k1_ref  :", saved_texts["k1_ref"][i][:300].replace("\n", " | "), flush=True)
            print("conf_0.4:", saved_texts["conf_0.40"][i][:300].replace("\n", " | "), flush=True)
            print("fixed_k8:", saved_texts["fixed_k8"][i][:300].replace("\n", " | "), flush=True)
            shown += 1
            if shown >= 4:
                break

    with open(os.path.join(OUT_DIR, "diag_aggressive.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "anat_conf45": anat_conf45, "anat_k8": anat_k8}, f, indent=2)
    print("\nSaved diag_aggressive.json", flush=True)


if __name__ == "__main__":
    main()
