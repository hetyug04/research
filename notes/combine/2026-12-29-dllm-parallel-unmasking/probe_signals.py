import json
import os
import time
import math
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask
import rocm_opt

OUT_DIR = r"C:\Users\Het\.gemini\antigravity\scratch\dllm-parallel-unmasking"


def load_a2d_qwen3(repo: str, dtype: torch.dtype):
    cfg = Qwen3Config.from_pretrained(repo)
    model = Qwen3ForCausalLM.from_pretrained(repo, config=cfg, dtype=dtype)
    for layer in model.model.layers:
        layer.self_attn.is_causal = False
    rocm_opt.transpose_linear_weights(model)
    return model.to("cuda").eval()


@torch.no_grad()
def forward_bidir_slice(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, s: int, e: int):
    mask_4d = _prepare_4d_attention_mask(attention_mask, model.dtype)
    mask_map = {"full_attention": mask_4d, "sliding_attention": mask_4d}
    out = model.model(input_ids=input_ids, attention_mask=mask_map, use_cache=False)
    h_sl = out.last_hidden_state[:, s:e, :]
    return model.lm_head(h_sl), h_sl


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
        encoded.append(out["input_ids"] if hasattr(out, "keys") else list(out))
    return encoded


def topk_tv_and_overlap(p_a_vals, p_a_idx, p_b_vals, p_b_idx):
    # Compute approximate TV distance and Le Cam overlap (sum min) from top-K distributions + tail
    d_a = {int(k): float(v) for k, v in zip(p_a_idx, p_a_vals)}
    d_b = {int(k): float(v) for k, v in zip(p_b_idx, p_b_vals)}
    tail_a = max(0.0, 1.0 - sum(d_a.values()))
    tail_b = max(0.0, 1.0 - sum(d_b.values()))
    keys = set(d_a.keys()) | set(d_b.keys())
    l1 = abs(tail_a - tail_b)
    ov = min(tail_a, tail_b)
    for k in keys:
        va = d_a.get(k, 0.0)
        vb = d_b.get(k, 0.0)
        l1 += abs(va - vb)
        ov += min(va, vb)
    return 0.5 * l1, ov


@torch.no_grad()
def collect_signal_dataset(model, encoded_prompts, tokenizer, conf_thresh=0.40, max_new_tokens=128, block_size=64, K_top=32):
    """
    Run conf_thresh decoding on dev samples; for every parallel step (|S| >= 2),
    evaluate sequential ground-truth flips and record ALL candidate cross-field signals
    available BEFORE committing S (zero extra NFE).
    """
    device = model.device
    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    rows = []
    t0 = time.perf_counter()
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
            prev_topv = None
            prev_topi = None
            prev_pred = None
            prev_ent = None
            prev_h = None

            step_in_blk = 0
            while (x[0, s:e] == mask_id).any():
                logits_sl, h_sl = forward_bidir_slice(model, x, attn, s, e)
                logits = logits_sl[0].float()
                h = F.normalize(h_sl[0].float(), dim=-1)
                probs = F.softmax(logits, dim=-1)
                topv, topi = torch.topk(probs, k=K_top, dim=-1)
                conf = topv[:, 0]
                margin = topv[:, 0] - topv[:, 1]
                pred = topi[:, 0]
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)

                blk_mask = (x[0, s:e] == mask_id)
                rem = torch.nonzero(blk_mask, as_tuple=False).squeeze(-1)
                above = torch.nonzero(conf[rem] >= conf_thresh, as_tuple=False).squeeze(-1)
                if above.numel() == 0:
                    chosen = rem[torch.argmax(conf[rem]).unsqueeze(0)]
                else:
                    sub = rem[above]
                    chosen = sub[torch.argsort(conf[sub], descending=True)]

                # Compute fixed-position array for domain-wall & boundary-peeling check
                fixed_mask_np = (~blk_mask).cpu().numpy()  # True where fixed inside block
                # Also position -1 (left of block) is fixed!
                fixed_positions = [-1] + [idx for idx, f in enumerate(fixed_mask_np) if f]

                topv_np = topv.cpu().numpy()
                topi_np = topi.cpu().numpy()
                h_np = h.cpu().numpy()

                if chosen.numel() >= 2:
                    x_seq = x.clone()
                    committed = []
                    for m_idx in range(min(chosen.numel(), 8)):
                        pos = int(chosen[m_idx].item())
                        par_tok = int(pred[pos].item())
                        if m_idx == 0:
                            x_seq[0, s + pos] = par_tok
                            committed.append(pos)
                            continue

                        # Ground-truth sequential check
                        seq_l, _ = forward_bidir_slice(model, x_seq, attn, s + pos, s + pos + 1)
                        seq_p = F.softmax(seq_l[0, 0].float(), dim=-1)
                        seq_tok = int(seq_p.argmax().item())
                        flipped = int(seq_tok != par_tok)

                        # Compute ALL cross-field signals (using ONLY step-t & step-(t-1) info!)
                        c_i = float(conf[pos].item())
                        gam_i = float(margin[pos].item())
                        H_i = float(ent[pos].item())

                        dists = [abs(pos - c) for c in committed]
                        min_dist = min(dists)
                        # Domain walls between pos and each committed c
                        same_gap_any = False
                        min_eff_dist = 999.0
                        for c in committed:
                            lo, hi = min(pos, c), max(pos, c)
                            n_fixed_between = int(fixed_mask_np[lo + 1 : hi].sum())
                            if n_fixed_between == 0:
                                same_gap_any = True
                            eff_d = (hi - lo) + 3.0 * n_fixed_between
                            if eff_d < min_eff_dist:
                                min_eff_dist = eff_d

                        # Distance to nearest already-fixed token (boundary peeling!)
                        dist_to_fixed = min(abs(pos - fp) for fp in fixed_positions)

                        # Hidden cosine similarity to committed
                        cos_list = [float(np.dot(h_np[pos], h_np[c])) for c in committed]
                        max_cos = max(cos_list)
                        max_cos_near = max([float(np.dot(h_np[pos], h_np[c])) for c in committed if abs(pos - c) <= 8] or [0.0])

                        # Multi-channel CLEAN cross-prob p_j(v_i) and Le Cam overlap with committed
                        clean_cross_max = 0.0
                        clean_beam_sum = 0.0
                        lecam_ov_max = 0.0
                        lecam_ov_near = 0.0
                        dobrushin_load = 0.0
                        dobrushin_load_screened = 0.0
                        dobrushin_load_pure_dist = 0.0
                        for c in committed:
                            d = abs(pos - c)
                            lo, hi = min(pos, c), max(pos, c)
                            n_fix = int(fixed_mask_np[lo + 1 : hi].sum())
                            p_c_of_vi = float(probs[c, par_tok].item())
                            cos_ic = max(0.0, float(np.dot(h_np[pos], h_np[c])))
                            if d <= 8:
                                clean_cross_max = max(clean_cross_max, p_c_of_vi)
                                clean_beam_sum += math.exp(-(d * d) / (2 * 3.0 * 3.0)) * (cos_ic ** 2) * p_c_of_vi
                            _, ov = topk_tv_and_overlap(topv_np[pos], topi_np[pos], topv_np[c], topi_np[c])
                            lecam_ov_max = max(lecam_ov_max, ov)
                            if d <= 8:
                                lecam_ov_near = max(lecam_ov_near, ov)
                            emit = 1.0 - float(conf[c].item())
                            dobrushin_load_pure_dist += emit * math.exp(-d / 4.0)
                            dobrushin_load += emit * math.exp(-d / 4.0) * (0.25 + 0.75 * cos_ic)
                            dobrushin_load_screened += emit * math.exp(-(d + 2.0 * n_fix) / 4.0) * (0.25 + 0.75 * cos_ic)

                        dobrushin_ratio = (2.0 * dobrushin_load) / max(gam_i, 1e-4)
                        dobrushin_ratio_screened = (2.0 * dobrushin_load_screened) / max(gam_i, 1e-4)
                        dobrushin_ratio_dist = (2.0 * dobrushin_load_pure_dist) / max(gam_i, 1e-4)

                        # Temporal Residual BP signals from step t-1 -> t
                        if prev_topv is not None:
                            tv_drift, _ = topk_tv_and_overlap(topv_np[pos], topi_np[pos], prev_topv[pos], prev_topi[pos])
                            argmax_changed_prev = int(int(prev_pred[pos]) != par_tok)
                            delta_H = H_i - float(prev_ent[pos])
                            h_drift = 1.0 - float(np.dot(h_np[pos], prev_h[pos]))
                        else:
                            tv_drift = 0.0
                            argmax_changed_prev = 0
                            delta_H = 0.0
                            h_drift = 0.0

                        rows.append({
                            "flip": flipped,
                            "step_in_blk": step_in_blk,
                            "inv_conf": 1.0 - c_i,
                            "inv_margin": 1.0 - gam_i,
                            "entropy": H_i,
                            "inv_min_dist": 1.0 / min_dist,
                            "inv_min_eff_dist": 1.0 / min_eff_dist,
                            "same_gap": int(same_gap_any),
                            "dist_to_fixed": dist_to_fixed,
                            "max_cos": max_cos,
                            "max_cos_near": max_cos_near,
                            "clean_cross_max": clean_cross_max,
                            "clean_beam_sum": clean_beam_sum,
                            "clean_vuln_beam": max(0.0, 0.85 - c_i) * clean_beam_sum,
                            "lecam_ov_near": lecam_ov_near,
                            "lecam_vuln": max(0.0, 0.85 - c_i) * lecam_ov_near,
                            "dobrushin_load": dobrushin_load,
                            "dobrushin_ratio": dobrushin_ratio,
                            "dobrushin_ratio_screened": dobrushin_ratio_screened,
                            "dobrushin_ratio_dist": dobrushin_ratio_dist,
                            "tv_drift": tv_drift,
                            "argmax_changed_prev": argmax_changed_prev,
                            "delta_H": delta_H,
                            "h_drift": h_drift,
                            # Also record raw c_i and min_dist for stratification
                            "c_i": c_i,
                            "min_dist": min_dist,
                            "n_fix_min": int(min(fixed_mask_np[min(pos,c)+1:max(pos,c)].sum() for c in committed)),
                        })

                        x_seq[0, s + pos] = seq_tok
                        committed.append(pos)

                prev_topv = topv_np
                prev_topi = topi_np
                prev_pred = pred.cpu().numpy()
                prev_ent = ent.cpu().numpy()
                prev_h = h_np

                x[0, s + chosen] = pred[chosen]
                step_in_blk += 1

            if (x[0, L:e] == eos_id).any():
                break

    print(f"Collected {len(rows)} parallel commit events in {time.perf_counter()-t0:.1f}s", flush=True)
    return rows


def main():
    dtype = rocm_opt.preferred_dtype()
    repo = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
    tokenizer = AutoTokenizer.from_pretrained(repo)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_a2d_qwen3(repo, dtype)

    ds = load_dataset("openai/gsm8k", "main", split="test")
    questions = [ds[i]["question"] for i in range(10)]
    encoded = build_prompts(tokenizer, questions)

    rows = collect_signal_dataset(model, encoded, tokenizer, conf_thresh=0.40, max_new_tokens=128, block_size=64)
    y = np.array([r["flip"] for r in rows])
    print(f"Total events: {len(y)}, total flips: {y.sum()} ({100*y.mean():.2f}%)", flush=True)

    # Subset: moderate-confidence events (0.40 <= c_i < 0.85) where flips actually happen!
    mod_mask = np.array([r["c_i"] < 0.85 for r in rows])
    y_mod = y[mod_mask]
    print(f"Moderate (c < 0.85) events: {len(y_mod)}, flips: {y_mod.sum()} ({100*y_mod.mean():.2f}%)", flush=True)

    # Subset: step_in_blk >= 1 (where temporal signals exist) & moderate
    t1_mask = np.array([r["c_i"] < 0.85 and r["step_in_blk"] >= 1 for r in rows])
    y_t1 = y[t1_mask]

    signals = [
        "inv_conf", "inv_margin", "entropy",
        "inv_min_dist", "inv_min_eff_dist", "same_gap", "dist_to_fixed",
        "max_cos", "max_cos_near",
        "clean_cross_max", "clean_beam_sum", "clean_vuln_beam",
        "lecam_ov_near", "lecam_vuln",
        "dobrushin_load", "dobrushin_ratio", "dobrushin_ratio_screened", "dobrushin_ratio_dist",
        "tv_drift", "argmax_changed_prev", "delta_H", "h_drift",
    ]

    print("\n=== AUROC FOR PREDICTING PARALLEL->SEQUENTIAL FLIPS ===", flush=True)
    print(f"{'Signal':26s} | {'All AUROC':>10s} | {'Mod(c<.85)':>10s} | {'Mod t>=1':>10s}", flush=True)
    print("-" * 66, flush=True)
    results = {}
    for sig in signals:
        v_all = np.array([r[sig] for r in rows])
        a_all = roc_auc_score(y, v_all)
        a_mod = roc_auc_score(y_mod, v_all[mod_mask])
        a_t1 = roc_auc_score(y_t1, v_all[t1_mask])
        results[sig] = {"all": round(a_all, 4), "mod": round(a_mod, 4), "mod_t1": round(a_t1, 4)}
        print(f"{sig:26s} | {a_all:10.4f} | {a_mod:10.4f} | {a_t1:10.4f}", flush=True)

    # Key assumption checks!
    print("\n=== DIRECT ASSUMPTION CHECKS (MODERATE c < 0.85) ===", flush=True)
    # 1. Domain wall screening: same_gap vs separated by fixed token, matched on min_dist <= 8!
    near_same = [r["flip"] for r in rows if r["c_i"] < 0.85 and r["min_dist"] <= 8 and r["n_fix_min"] == 0]
    near_wall = [r["flip"] for r in rows if r["c_i"] < 0.85 and r["min_dist"] <= 8 and r["n_fix_min"] >= 1]
    print(f"1. Domain-wall screening (d<=8): no wall={sum(near_same)}/{len(near_same)} ({100*np.mean(near_same):.1f}%) vs wall>=1={sum(near_wall)}/{len(near_wall)} ({100*np.mean(near_wall) if near_wall else 0:.1f}%)", flush=True)

    # 2. Boundary peeling: dist_to_fixed == 1 vs >= 2
    b1 = [r["flip"] for r in rows if r["c_i"] < 0.85 and r["dist_to_fixed"] == 1]
    b2 = [r["flip"] for r in rows if r["c_i"] < 0.85 and r["dist_to_fixed"] >= 2]
    print(f"2. Boundary peeling: dist_to_fixed==1: {sum(b1)}/{len(b1)} ({100*np.mean(b1) if b1 else 0:.1f}%) vs >=2: {sum(b2)}/{len(b2)} ({100*np.mean(b2) if b2 else 0:.1f}%)", flush=True)

    # 3. CLEAN symbol-selectivity at d=1..2: high cross_prob (>=0.10) vs low cross_prob (<0.02)
    cl_hi = [r["flip"] for r in rows if r["c_i"] < 0.85 and r["min_dist"] <= 2 and r["clean_cross_max"] >= 0.10]
    cl_lo = [r["flip"] for r in rows if r["c_i"] < 0.85 and r["min_dist"] <= 2 and r["clean_cross_max"] < 0.02]
    print(f"3. CLEAN symbol selectivity (d<=2): p_j(v_i)>=0.10: {sum(cl_hi)}/{len(cl_hi)} ({100*np.mean(cl_hi) if cl_hi else 0:.1f}%) vs <0.02: {sum(cl_lo)}/{len(cl_lo)} ({100*np.mean(cl_lo) if cl_lo else 0:.1f}%)", flush=True)

    # 4. Residual BP temporal gate (t>=1, c<0.85): argmax_changed_prev == 1 vs 0
    ac1 = [r["flip"] for r in rows if r["c_i"] < 0.85 and r["step_in_blk"] >= 1 and r["argmax_changed_prev"] == 1]
    ac0 = [r["flip"] for r in rows if r["c_i"] < 0.85 and r["step_in_blk"] >= 1 and r["argmax_changed_prev"] == 0]
    print(f"4. Residual BP argmax-changed (t>=1): changed={sum(ac1)}/{len(ac1)} ({100*np.mean(ac1) if ac1 else 0:.1f}%) vs stable={sum(ac0)}/{len(ac0)} ({100*np.mean(ac0) if ac0 else 0:.1f}%)", flush=True)

    # 5. High-confidence sanity check: c >= 0.85
    hi_c = [r["flip"] for r in rows if r["c_i"] >= 0.85]
    print(f"5. Frozen regime (c>=0.85): {sum(hi_c)}/{len(hi_c)} ({100*np.mean(hi_c) if hi_c else 0:.2f}%)", flush=True)

    with open(os.path.join(OUT_DIR, "probe_signals.json"), "w", encoding="utf-8") as f:
        json.dump({"auroc": results, "n_events": len(rows), "n_flips": int(y.sum())}, f, indent=2)
    print("Saved probe_signals.json", flush=True)


if __name__ == "__main__":
    main()
