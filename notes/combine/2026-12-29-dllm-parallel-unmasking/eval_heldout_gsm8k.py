import json
import os
import re
import time
import math
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from scipy.stats import binomtest
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask
import rocm_opt

from exp_dev_screen import (
    extract_gsm8k_gold,
    extract_pred_number,
    numeric_match,
    ngram_repeat_rate,
    load_a2d_qwen3,
    forward_bidir_slice,
    build_prompts,
    compute_lecam_overlap_gpu,
    select_tokens_step,
)

OUT_DIR = r"C:\Users\Het\.gemini\antigravity\scratch\dllm-parallel-unmasking"
OUT_JSON = os.path.join(OUT_DIR, "heldout_gsm8k_96.json")


@torch.no_grad()
def evaluate_heldout_arm(
    model,
    encoded_prompts,
    golds,
    tokenizer,
    method: str,
    cfg: dict,
    max_new_tokens=192,
    block_size=64,
    batch_chunk=16,
):
    device = model.device
    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    need_cos = (method == "cos_nms")
    need_ov = (method in ("dob_lecam", "dob_lecam_resbp") and cfg.get("beta_lc", 0.0) > 0.0)
    need_dh = (cfg.get("kappa_dh", 0.0) > 0.0)

    # Sort by prompt length to minimize padding (mapping back to original indices afterwards)
    N = len(encoded_prompts)
    order_by_len = sorted(range(N), key=lambda idx: len(encoded_prompts[idx]))
    results_per_idx = [None] * N

    total_elapsed = 0.0
    total_aux_s = 0.0
    total_steps_samples = 0

    for c0 in range(0, N, batch_chunk):
        orig_indices = order_by_len[c0 : c0 + batch_chunk]
        chunk = [encoded_prompts[i] for i in orig_indices]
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
        step_ks = [[] for _ in range(B)]

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for blk in range(num_blocks):
            b_starts = [p + blk * block_size for p in prompt_lens]
            b_ends = [s + block_size for s in b_starts]
            prev_ent_blk = [None] * B

            while True:
                active = [i for i in range(B) if (x[i, b_starts[i] : b_ends[i]] == mask_id).any()]
                if not active:
                    break
                s_min = min(b_starts[i] for i in active)
                e_max = max(b_ends[i] for i in active)
                logits_sl, h_sl = forward_bidir_slice(model, x[active], attn_mask[active], s_min, e_max)

                # Sync before timing auxiliary selection so we measure true aux overhead only!
                torch.cuda.synchronize()
                t_aux0 = time.perf_counter()
                for idx_sub, i in enumerate(active):
                    nfe_per_sample[i] += 1
                    total_steps_samples += 1
                    s, e = b_starts[i], b_ends[i]
                    rel_s = s - s_min
                    blk_x = x[i, s:e]
                    blk_mask = (blk_x == mask_id)
                    rem = torch.nonzero(blk_mask, as_tuple=False).squeeze(-1)
                    if rem.numel() == 0:
                        continue

                    rem_logits = logits_sl[idx_sub, rel_s + rem].float()
                    rem_probs = F.softmax(rem_logits, dim=-1)
                    K_top = 16 if need_ov else 2
                    topv, topi = torch.topk(rem_probs, k=K_top, dim=-1)
                    conf_t = topv[:, 0]
                    margin_t = topv[:, 0] - topv[:, 1]
                    pred_t = topi[:, 0]

                    rem_np = rem.cpu().numpy()
                    if need_dh:
                        ent_full = -(rem_probs * rem_probs.clamp_min(1e-12).log()).sum(dim=-1).cpu().numpy()
                        if prev_ent_blk[i] is None:
                            dH_np = np.zeros(len(rem_np), dtype=np.float32)
                        else:
                            dH_np = ent_full - prev_ent_blk[i][rem_np]
                        cur_ent_blk = np.zeros(block_size, dtype=np.float32)
                        cur_ent_blk[rem_np] = ent_full
                        prev_ent_blk[i] = cur_ent_blk
                    else:
                        ent_full = np.zeros(len(rem_np), dtype=np.float32)
                        dH_np = np.zeros(len(rem_np), dtype=np.float32)

                    cos_mat = None
                    if need_cos:
                        h_rem = F.normalize(h_sl[idx_sub, rel_s + rem].float(), dim=-1)
                        cos_mat = (h_rem @ h_rem.T).cpu().numpy()

                    ov_mat = None
                    if need_ov:
                        ov_mat = compute_lecam_overlap_gpu(topv, topi).cpu().numpy()

                    chosen_rel = select_tokens_step(
                        rem_pos=rem_np,
                        conf=conf_t.cpu().numpy(),
                        margin=margin_t.cpu().numpy(),
                        ent=ent_full,
                        delta_H=dH_np,
                        cos_mat=cos_mat,
                        ov_mat=ov_mat,
                        fixed_mask=(~blk_mask).cpu().numpy(),
                        method=method,
                        cfg=cfg,
                    )
                    chosen_idx = torch.tensor(chosen_rel, dtype=torch.long, device=device)
                    chosen_pos = rem[chosen_idx]
                    x[i, s + chosen_pos] = pred_t[chosen_idx]
                    step_ks[i].append(len(chosen_rel))
                torch.cuda.synchronize()
                total_aux_s += time.perf_counter() - t_aux0

            for i in range(B):
                if (x[i, prompt_lens[i] : b_ends[i]] == eos_id).any():
                    x[i, b_ends[i] : prompt_lens[i] + max_new_tokens] = eos_id

        torch.cuda.synchronize()
        total_elapsed += time.perf_counter() - t0

        for i, orig_i in enumerate(orig_indices):
            toks = x[i, prompt_lens[i] : prompt_lens[i] + max_new_tokens].tolist()
            if eos_id in toks:
                toks = toks[: toks.index(eos_id)]
            txt = tokenizer.decode(toks, skip_special_tokens=True)
            pred_num = extract_pred_number(txt)
            ok = numeric_match(pred_num, golds[orig_i])
            results_per_idx[orig_i] = {
                "idx": 32 + orig_i,
                "gold": golds[orig_i],
                "pred": pred_num,
                "correct": bool(ok),
                "nfe": nfe_per_sample[i],
                "avg_k": round(sum(step_ks[i]) / max(1, len(step_ks[i])), 3),
                "rep4": round(ngram_repeat_rate(toks, 4), 4),
                "gen_len": len(toks),
                "text": txt,
            }

    correct = sum(r["correct"] for r in results_per_idx)
    avg_nfe = sum(r["nfe"] for r in results_per_idx) / N
    avg_k = sum(r["avg_k"] for r in results_per_idx) / N
    avg_rep4 = sum(r["rep4"] for r in results_per_idx) / N
    aux_ms_per_step = 1000.0 * total_aux_s / max(1, total_steps_samples)
    return {
        "method": method,
        "cfg": cfg,
        "n": N,
        "correct": correct,
        "acc": round(correct / N, 4),
        "avg_nfe": round(avg_nfe, 2),
        "speedup": round(max_new_tokens / avg_nfe, 2),
        "avg_k": round(avg_k, 2),
        "rep4": round(avg_rep4, 4),
        "elapsed_s": round(total_elapsed, 2),
        "aux_s": round(total_aux_s, 2),
        "aux_ms_per_sample_step": round(aux_ms_per_step, 3),
        "per_sample": results_per_idx,
    }


def paired_stats(arm_a, arm_b):
    ca = np.array([int(r["correct"]) for r in arm_a["per_sample"]])
    cb = np.array([int(r["correct"]) for r in arm_b["per_sample"]])
    diff = ca - cb
    n10 = int(((ca == 1) & (cb == 0)).sum())
    n01 = int(((ca == 0) & (cb == 1)).sum())
    pval = binomtest(n10, n10 + n01, 0.5).pvalue if (n10 + n01) > 0 else 1.0
    rng = np.random.default_rng(12345)
    boot = [diff[rng.integers(0, len(diff), size=len(diff))].mean() for _ in range(5000)]
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return {
        "delta_acc": round(float(diff.mean()), 4),
        "wins_a": n10, "wins_b": n01,
        "mcnemar_p": round(float(pval), 5),
        "boot95_ci": [round(lo, 4), round(hi, 4)],
    }


def main():
    dtype = rocm_opt.preferred_dtype()
    repo = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
    tokenizer = AutoTokenizer.from_pretrained(repo)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_a2d_qwen3(repo, dtype)

    # STRICTLY HELD-OUT GSM8K TEST SPLIT: indices 32..127 (96 problems, never touched in dev!)
    ds = load_dataset("openai/gsm8k", "main", split="test")
    test_items = [ds[i] for i in range(32, 128)]
    questions = [x["question"] for x in test_items]
    golds = [extract_gsm8k_gold(x["answer"]) for x in test_items]
    encoded = build_prompts(tokenizer, questions)

    arms = [
        # Baselines
        ("conf_0.60",       "conf_thresh",     {"tau": 0.60}),
        ("conf_0.40",       "conf_thresh",     {"tau": 0.40}),
        ("conf_0.35",       "conf_thresh",     {"tau": 0.35}),
        ("margin_0.25",     "margin_thresh",   {"tau": 0.25}),
        ("space_r4_t25",    "naive_spacing",   {"tau": 0.25, "radius": 4, "c_hi": 0.85, "block_from_all": False}),
        ("cos_nms_t25",     "cos_nms",         {"tau": 0.25, "radius": 8, "cos_th": 0.78, "c_hi": 0.85}),
        # Ablation ladder (frozen hyperparams from dev)
        ("dob_only",        "dobrushin",       {"xi": 4.0, "eta": 0.80, "gamma_min": 0.10, "c_min": 0.20}),
        ("dob_lecam",       "dob_lecam",       {"xi": 4.0, "eta": 1.00, "beta_lc": 1.5, "gamma_min": 0.08, "c_min": 0.18}),
        ("dob_resbp",       "dob_resbp",       {"xi": 4.0, "eta": 0.80, "kappa_dh": 1.0, "gamma_min": 0.10, "c_min": 0.20}),
        ("dob_lc_rbp",      "dob_lecam_resbp", {"xi": 4.0, "eta": 1.00, "beta_lc": 1.5, "kappa_dh": 1.0, "gamma_min": 0.08, "c_min": 0.18}),
        ("dob_lc_rbp_fast", "dob_lecam_resbp", {"xi": 4.0, "eta": 1.20, "beta_lc": 1.5, "kappa_dh": 1.0, "gamma_min": 0.07, "c_min": 0.16}),
    ]

    all_results = {}
    print("=== HELD-OUT GSM8K TEST (N=96, indices 32..127, 192 tok, blk=64) ===", flush=True)
    print(f"{'Arm':16s} | {'Acc':>13s} | {'NFE':>6s} | {'Spd':>5s} | {'AvgK':>5s} | {'Rep4':>6s} | {'Time(aux)':>13s} | {'aux/st':>7s}", flush=True)
    print("-" * 92, flush=True)

    for name, method, cfg in arms:
        r = evaluate_heldout_arm(model, encoded, golds, tokenizer, method, cfg)
        all_results[name] = r
        print(
            f"{name:16s} | {r['correct']:2d}/96 ({100*r['acc']:5.1f}%) | {r['avg_nfe']:6.1f} | {r['speedup']:4.2f}x | {r['avg_k']:5.2f} | {r['rep4']:6.3f} | {r['elapsed_s']:5.1f}s({r['aux_s']:4.1f}s) | {r['aux_ms_per_sample_step']:5.2f}ms",
            flush=True,
        )
        # Incremental save
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)

    print("\n=== PAIRED SIGNIFICANCE TESTS (HELD-OUT N=96) ===", flush=True)
    comparisons = [
        ("dob_lc_rbp", "conf_0.40"),
        ("dob_lc_rbp", "conf_0.35"),
        ("dob_lc_rbp", "margin_0.25"),
        ("dob_lc_rbp", "space_r4_t25"),
        ("dob_lc_rbp", "cos_nms_t25"),
        ("dob_lc_rbp", "dob_only"),
        ("dob_lc_rbp", "dob_lecam"),
        ("dob_lc_rbp", "dob_resbp"),
        ("dob_only", "conf_0.40"),
        ("dob_only", "margin_0.25"),
        ("dob_only", "space_r4_t25"),
        ("dob_lc_rbp_fast", "conf_0.35"),
    ]
    paired_summary = {}
    for a, b in comparisons:
        ps = paired_stats(all_results[a], all_results[b])
        paired_summary[f"{a}_vs_{b}"] = ps
        print(
            f"{a:16s} vs {b:13s}: delta={100*ps['delta_acc']:+5.1f}% | "
            f"W/L={ps['wins_a']:2d}/{ps['wins_b']:2d} | p={ps['mcnemar_p']:.4f} | "
            f"95%CI=[{100*ps['boot95_ci'][0]:+5.1f}%, {100*ps['boot95_ci'][1]:+5.1f}%]",
            flush=True,
        )

    # Tail failure inspection: cases where conf_0.60 was right and dob_lc_rbp failed
    print("\n=== TAIL FAILURE INSPECTION (conf_0.60 right, dob_lc_rbp wrong) ===", flush=True)
    shown = 0
    for i in range(len(test_items)):
        r60 = all_results["conf_0.60"]["per_sample"][i]
        rd = all_results["dob_lc_rbp"]["per_sample"][i]
        if r60["correct"] and not rd["correct"]:
            print(f"[idx={rd['idx']} gold={rd['gold']} pred={rd['pred']} nfe={rd['nfe']} rep4={rd['rep4']}] {rd['text'][:240].replace(chr(10), ' | ')}", flush=True)
            shown += 1
            if shown >= 5:
                break

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"arms": all_results, "paired": paired_summary}, f, indent=2)
    print("\nSaved heldout_gsm8k_96.json", flush=True)


if __name__ == "__main__":
    main()
