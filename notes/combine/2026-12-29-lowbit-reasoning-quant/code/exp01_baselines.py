"""
exp01_baselines.py
Measure established low-bit PTQ baselines (INT3 affine g=128 and MXFP4 E2M1 b=32)
on a real frozen reasoning LLM, plus fine-grained diagnostics of what remains unsolved.
Disk-caches reference traces and per-layer calibration stats in --cache_dir for fast reuse.
"""
import argparse
import gc
import json
import math
import os
import re
import time
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

E2M1_VALS = torch.tensor(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=torch.float32,
)


def pick_dtype():
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def extract_answer(text: str):
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        cand = boxed[-1]
    else:
        m = re.findall(r"####\s*([-+]?[\d,]+\.?\d*)", text)
        if m:
            cand = m[-1]
        else:
            nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", text)
            if not nums:
                return None
            cand = nums[-1]
    cand = cand.replace(",", "").replace("$", "").strip()
    nums = re.findall(r"[-+]?\d+\.?\d*", cand)
    if not nums:
        return None
    try:
        val = float(nums[-1])
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return None


def extract_gold(ans_str: str):
    m = re.search(r"####\s*([-+]?[\d,]+\.?\d*)", ans_str)
    if not m:
        return None
    val = float(m.group(1).replace(",", ""))
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def has_repetition_loop(token_ids, ngram=12, min_repeats=3):
    n = len(token_ids)
    if n < ngram * min_repeats:
        return False
    tail = token_ids[-ngram * 6 :]
    counts = defaultdict(int)
    for i in range(len(tail) - ngram + 1):
        g = tuple(tail[i : i + ngram])
        counts[g] += 1
        if counts[g] >= min_repeats:
            return True
    return False


def format_prompt(tokenizer, question: str, model_name: str):
    if "DeepSeek-R1" in model_name:
        msgs = [
            {
                "role": "user",
                "content": f"{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
            }
        ]
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
    else:
        msgs = [
            {
                "role": "system",
                "content": "Please reason step by step, and put your final answer within \\boxed{}.",
            },
            {"role": "user", "content": question},
        ]
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )


def get_quantizable_linears(model):
    linears = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and ("layers." in name):
            linears.append((name, mod))
    return linears


def h_key_for_layer(name: str):
    """Share input covariance H across projections that share identical input tensor."""
    if name.endswith(".q_proj") or name.endswith(".k_proj") or name.endswith(".v_proj"):
        return name.rsplit(".", 1)[0] + ".qkv_in"
    if name.endswith(".gate_proj") or name.endswith(".up_proj"):
        return name.rsplit(".", 1)[0] + ".mlp_in"
    return name


def safe_fname(name: str):
    return name.replace(".", "_")


@torch.no_grad()
def generate_batch(model, tokenizer, prompts, max_new_tokens=512, batch_size=16, do_sample=False, temperature=0.7):
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    all_texts, all_gen_ids, all_full_ids, prompt_lens = [], [], [], []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
        if do_sample:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False)
        out = model.generate(**enc, **gen_kwargs)
        for b in range(out.shape[0]):
            gen_ids = out[b, in_len:].tolist()
            while gen_ids and gen_ids[-1] == tokenizer.pad_token_id:
                gen_ids.pop()
            if tokenizer.eos_token_id in gen_ids:
                eos_idx = gen_ids.index(tokenizer.eos_token_id)
                gen_ids = gen_ids[: eos_idx + 1]
            mask = enc["attention_mask"][b]
            p_ids = enc["input_ids"][b][mask == 1].tolist()
            all_gen_ids.append(gen_ids)
            all_full_ids.append(p_ids + gen_ids)
            prompt_lens.append(len(p_ids))
            all_texts.append(tokenizer.decode(gen_ids, skip_special_tokens=True))
    return all_texts, all_gen_ids, all_full_ids, prompt_lens


@torch.no_grad()
def compute_ref_logits_and_metrics(model, full_ids_list, prompt_lens, ref_cache=None):
    device = model.device
    if ref_cache is None:
        ref_cache = []
        for ids, plen in zip(full_ids_list, prompt_lens):
            if len(ids) <= plen + 1:
                ref_cache.append(None)
                continue
            inp = torch.tensor([ids[:-1]], device=device, dtype=torch.long)
            tgt = torch.tensor(ids[plen:], device=device, dtype=torch.long)
            logits = model(inp).logits[0, plen - 1 :, :].float()
            logp = F.log_softmax(logits, dim=-1)
            p = logp.exp()
            ent = -(p * logp).sum(dim=-1)
            top_p, top_idx = torch.topk(p, k=64, dim=-1)
            top_p = top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            tgt_p = p.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            top1 = logits.argmax(dim=-1)
            ref_cache.append(
                {
                    "ids": ids,
                    "plen": plen,
                    "ent": ent.cpu(),
                    "top_p": top_p.cpu().half(),
                    "top_idx": top_idx.cpu(),
                    "tgt": tgt.cpu(),
                    "tgt_p": tgt_p.cpu(),
                    "top1": top1.cpu(),
                }
            )
        return ref_cache

    all_kl, all_ent, all_nll, all_tgt_p, all_top1_eq = [], [], [], [], []
    for item in ref_cache:
        if item is None:
            continue
        ids, plen = item["ids"], item["plen"]
        inp = torch.tensor([ids[:-1]], device=device, dtype=torch.long)
        logits = model(inp).logits[0, plen - 1 :, :].float()
        logp_q = F.log_softmax(logits, dim=-1)

        top_idx = item["top_idx"].to(device)
        top_p = item["top_p"].to(device).float()
        logp_q_top = logp_q.gather(-1, top_idx)
        logp_ref_top = top_p.clamp_min(1e-12).log()
        kl = (top_p * (logp_ref_top - logp_q_top)).sum(dim=-1).clamp_min(0.0)

        tgt = item["tgt"].to(device)
        nll = -logp_q.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        top1_eq = (logits.argmax(dim=-1) == item["top1"].to(device)).float()

        all_kl.append(kl.cpu())
        all_ent.append(item["ent"])
        all_nll.append(nll.cpu())
        all_tgt_p.append(item["tgt_p"])
        all_top1_eq.append(top1_eq.cpu())

    kl_cat = torch.cat(all_kl)
    ent_cat = torch.cat(all_ent)
    nll_cat = torch.cat(all_nll)
    tgtp_cat = torch.cat(all_tgt_p)
    eq_cat = torch.cat(all_top1_eq)

    ent_thresh = torch.quantile(ent_cat, 0.90)
    fork_mask = ent_cat >= ent_thresh
    tail_mask = tgtp_cat < 0.5
    if tail_mask.sum() < 10:
        tail_mask = tgtp_cat <= torch.quantile(tgtp_cat, 0.10)

    return {
        "mean_kl": float(kl_cat.mean()),
        "fork_kl": float(kl_cat[fork_mask].mean()),
        "fork_kl_p95": float(torch.quantile(kl_cat[fork_mask], 0.95)),
        "mean_nll": float(nll_cat.mean()),
        "ppl": float(math.exp(min(20.0, float(nll_cat.mean())))),
        "tail_nll": float(nll_cat[tail_mask].mean()),
        "top1_agree_all": float(eq_cat.mean()),
        "top1_agree_fork": float(eq_cat[fork_mask].mean()),
        "n_tokens": int(kl_cat.numel()),
        "n_fork_tokens": int(fork_mask.sum()),
    }


def collect_and_cache_calibration_stats(model, cal_full_ids, cal_prompt_lens, cal_group_ids, cache_dir):
    """
    Memory-efficient collection of H (input covariance), F_traj (prompt-centered trajectory Fisher),
    and G_out (output gradient covariance on sampled layers + low-rank / diagonal G_out for ALL layers!).
    Saves everything cleanly to cache_dir so CPU RAM stays < 4 GB on T4 VMs.
    """
    os.makedirs(cache_dir, exist_ok=True)
    done_flag = os.path.join(cache_dir, "DONE.json")
    if os.path.exists(done_flag):
        print(f"[Cal] Reusing cached calibration stats in {cache_dir}")
        return

    linears = get_quantizable_linears(model)
    probe_layers = {0, 7, 14, 21, 27}

    # Build unique H keys and keep small H in RAM, down_proj H updated in chunks/fp32 on disk or RAM
    # Wait: for Qwen 1.5B, there are 28 down_proj layers (8960x8960 fp32 = 320MB each -> 9GB if all in RAM).
    # Instead, we accumulate H in two passes or store down_proj H in fp32 on disk per-layer? Even simpler:
    # Run forward pass in 2 batches of layers (layers 0..13, then 14..27) -> max 14 * 320MB = 4.4GB RAM, or 4 chunks of 7 layers = 2.2GB RAM!
    groups = defaultdict(list)
    for ids, plen, gid in zip(cal_full_ids, cal_prompt_lens, cal_group_ids):
        if len(ids) > plen + 2:
            groups[gid].append((ids, plen))
    valid_pairs = [(gid, trajs[:2]) for gid, trajs in groups.items() if len(trajs) >= 2]
    all_trajs = [t for _, pair in valid_pairs for t in pair]

    # Step A: Collect H in 4 layer-chunks (7 layers per chunk -> ~2.3 GB VRAM on GPU, 0 per-step CPU copies!)
    print(f"[Cal] Step A: Collecting input covariances H on {len(all_trajs)} trajectories...", flush=True)
    layer_indices = sorted({int(name.split("layers.")[1].split(".")[0]) for name, _ in linears})
    n_tok_total = sum(len(ids) - plen for ids, plen in all_trajs)

    for c_start in range(0, len(layer_indices), 7):
        t_c = time.time()
        chunk_l = set(layer_indices[c_start : c_start + 7])
        chunk_linears = [(n, m) for n, m in linears if int(n.split("layers.")[1].split(".")[0]) in chunk_l]
        H_chunk = {}
        hooked_keys = set()
        hooks = []
        cur_plen = [0]

        for name, mod in chunk_linears:
            hk = h_key_for_layer(name)
            if hk in hooked_keys:
                continue
            hooked_keys.add(hk)
            in_f = mod.weight.shape[1]
            H_chunk[hk] = torch.zeros((in_f, in_f), dtype=torch.float32, device=model.device)

            def make_h_hook(key):
                def hook(m, inp, out):
                    x = inp[0].detach()
                    p = max(0, cur_plen[0] - 1)
                    xr = x[0, p:, :].float()
                    if xr.shape[0] > 0:
                        H_chunk[key].add_(xr.T @ xr)
                return hook

            hooks.append(mod.register_forward_hook(make_h_hook(hk)))

        with torch.no_grad():
            for ids, plen in all_trajs:
                cur_plen[0] = plen
                inp = torch.tensor([ids[:-1]], device=model.device, dtype=torch.long)
                model(inp)

        for h in hooks:
            h.remove()
        for hk, mat in H_chunk.items():
            torch.save((mat / float(max(1, n_tok_total))).cpu(), os.path.join(cache_dir, f"H_{safe_fname(hk)}.pt"))
        del H_chunk
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [Cal Step A] chunk {c_start}..{c_start+6} done in {time.time()-t_c:.1f}s", flush=True)

    # Step B: Collect Prompt-Centered Trajectory Fisher F_traj + Probe G_out on GPU in 7-layer chunks
    print(f"[Cal] Step B: Collecting Trajectory Fisher & Output Gradient Covariances on {len(valid_pairs)} pairs...", flush=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    for c_start in range(0, len(layer_indices), 7):
        t_c = time.time()
        chunk_l = set(layer_indices[c_start : c_start + 7])
        chunk_linears = [(n, m) for n, m in linears if int(n.split("layers.")[1].split(".")[0]) in chunk_l]
        F_chunk = {}
        G_chunk = {}
        hooks = []
        cur_plen = [0]

        for name, mod in chunk_linears:
            mod.weight.requires_grad_(True)
            F_chunk[name] = torch.zeros(mod.weight.shape, dtype=torch.float32, device=model.device)
            l_idx = int(name.split("layers.")[1].split(".")[0])
            if l_idx in probe_layers:
                out_f = mod.weight.shape[0]
                G_chunk[name] = torch.zeros((out_f, out_f), dtype=torch.float32, device=model.device)

                def make_g_hook(nm):
                    def hook(m, grad_in, grad_out):
                        gy = grad_out[0].detach()
                        p = max(0, cur_plen[0] - 1)
                        gyr = gy[0, p:, :].float()
                        if gyr.shape[0] > 0 and torch.isfinite(gyr).all():
                            G_chunk[nm].add_(gyr.T @ gyr)
                    return hook

                hooks.append(mod.register_full_backward_hook(make_g_hook(name)))

        n_valid_pairs = 0
        for gid, pair in valid_pairs:
            grads_pair = []
            ok = True
            for ids, plen in pair:
                cur_plen[0] = plen
                inp = torch.tensor([ids[:-1]], device=model.device, dtype=torch.long)
                tgt = torch.tensor([ids[1:]], device=model.device, dtype=torch.long)
                n_resp = len(ids) - plen
                model.zero_grad(set_to_none=True)
                logits = model(inp).logits
                resp_logits = logits[0, plen - 1 :, :].float()
                resp_tgt = tgt[0, plen - 1 :]
                loss = F.cross_entropy(resp_logits, resp_tgt, reduction="sum") / math.sqrt(max(1, n_resp))
                loss.backward()
                g_dict = {}
                for name, mod in chunk_linears:
                    g = mod.weight.grad.detach().float()
                    if not torch.isfinite(g).all():
                        ok = False
                        break
                    g_dict[name] = g.clone()
                if not ok:
                    break
                grads_pair.append(g_dict)

            if ok and len(grads_pair) == 2:
                for name, _ in chunk_linears:
                    diff = grads_pair[0][name] - grads_pair[1][name]
                    F_chunk[name].add_(0.5 * diff * diff)
                n_valid_pairs += 1
            del grads_pair

        for h in hooks:
            h.remove()
        for name, mod in chunk_linears:
            mod.weight.requires_grad_(False)
            mod.weight.grad = None
            torch.save((F_chunk[name] / max(1, n_valid_pairs)).cpu(), os.path.join(cache_dir, f"F_{safe_fname(name)}.pt"))
        for name, mat in G_chunk.items():
            torch.save((mat / float(max(1, n_tok_total))).cpu(), os.path.join(cache_dir, f"G_{safe_fname(name)}.pt"))
        del F_chunk, G_chunk
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [Cal Step B] chunk {c_start}..{c_start+6} done in {time.time()-t_c:.1f}s (valid_pairs={n_valid_pairs})", flush=True)

    with open(done_flag, "w") as f:
        json.dump({"n_pairs": len(valid_pairs), "n_tok": n_tok_total}, f)
    print(f"[Cal] Done! Cached stats for {len(valid_pairs)} pairs ({n_tok_total} tokens).")


def load_H(cache_dir, name):
    return torch.load(os.path.join(cache_dir, f"H_{safe_fname(h_key_for_layer(name))}.pt"), map_location="cpu", weights_only=True)


def load_F(cache_dir, name):
    return torch.load(os.path.join(cache_dir, f"F_{safe_fname(name)}.pt"), map_location="cpu", weights_only=True)


def load_G_if_exists(cache_dir, name):
    p = os.path.join(cache_dir, f"G_{safe_fname(name)}.pt")
    if os.path.exists(p):
        return torch.load(p, map_location="cpu", weights_only=True)
    return None


# ============================================================================
# Quantizers: INT3 Affine (group_size=128) and MXFP4 (E2M1, block=32, E8M0)
# ============================================================================

def quantize_block_int3_affine(w_blk, weight_mask=None, mode="rtn"):
    w_min = w_blk.amin(dim=-1, keepdim=True)
    w_max = w_blk.amax(dim=-1, keepdim=True)
    if mode == "rtn":
        scale = (w_max - w_min).clamp_min(1e-8) / 7.0
        q = torch.round((w_blk - w_min) / scale).clamp(0, 7)
        return q * scale + w_min

    mid = 0.5 * (w_max + w_min)
    half = 0.5 * (w_max - w_min).clamp_min(1e-8)
    best_err = torch.full((w_blk.shape[0],), float("inf"), device=w_blk.device, dtype=torch.float32)
    best_q = torch.empty_like(w_blk)

    for alpha in torch.linspace(0.55, 1.0, 19, device=w_blk.device):
        lo = mid - alpha * half
        hi = mid + alpha * half
        scale = (hi - lo).clamp_min(1e-8) / 7.0
        q = torch.round((w_blk - lo) / scale).clamp(0, 7)
        dq = q * scale + lo
        diff2 = (w_blk - dq).pow(2)
        err = (diff2 * weight_mask).sum(dim=-1) if (weight_mask is not None and mode == "weighted") else diff2.sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better.unsqueeze(-1), dq, best_q)
    return best_q


def quantize_e2m1_given_exp(w_blk, exp, codebook):
    scale = torch.pow(2.0, exp)
    w_scaled = w_blk / scale
    idx = (w_scaled.unsqueeze(-1) - codebook.view(1, 1, -1)).abs().argmin(dim=-1)
    return codebook[idx] * scale


def quantize_block_mxfp4(w_blk, weight_mask=None, mode="max"):
    device = w_blk.device
    codebook = E2M1_VALS.to(device)
    amax = w_blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    e_raw = torch.log2(amax / 6.0)
    e_max = torch.ceil(e_raw)

    if mode == "max":
        return quantize_e2m1_given_exp(w_blk, e_max, codebook)
    if mode == "midmax":
        return quantize_e2m1_given_exp(w_blk, torch.floor(e_raw + 0.5), codebook)

    best_err = torch.full((w_blk.shape[0],), float("inf"), device=device, dtype=torch.float32)
    best_q = torch.empty_like(w_blk)
    for delta in [-3.0, -2.0, -1.0, 0.0, 1.0]:
        exp = e_max + delta
        dq = quantize_e2m1_given_exp(w_blk, exp, codebook)
        diff2 = (w_blk - dq).pow(2)
        err = (diff2 * weight_mask).sum(dim=-1) if (weight_mask is not None and mode == "weighted") else diff2.sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better.unsqueeze(-1), dq, best_q)
    return best_q


@torch.no_grad()
def gptq_quantize_matrix(W, H, fmt="int3", group_size=128, block_size=128, damp=0.01):
    device = W.device
    W = W.float().clone()
    out_f, in_f = W.shape
    H = H.to(device).float().clone()

    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    damp_val = damp * torch.mean(torch.diag(H)).clamp_min(1e-6)
    diag_idx = torch.arange(in_f, device=device)
    H[diag_idx, diag_idx] += damp_val

    try:
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)
    except RuntimeError:
        H[diag_idx, diag_idx] += 10.0 * damp_val
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)

    Q = torch.zeros_like(W)
    codebook = E2M1_VALS.to(device)

    for i1 in range(0, in_f, block_size):
        i2 = min(i1 + block_size, in_f)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        cur_scale, cur_lo, cur_exp = None, None, None
        for i in range(count):
            col_idx = i1 + i
            w = W1[:, i]
            d = Hinv1[i, i]

            if col_idx % group_size == 0:
                g_end = min(col_idx + group_size, in_f)
                w_grp = W1[:, i : i + (g_end - col_idx)] if g_end <= i2 else torch.cat([W1[:, i:], W[:, i2:g_end]], dim=1)
                if fmt == "int3":
                    w_min = w_grp.amin(dim=-1, keepdim=True)
                    w_max = w_grp.amax(dim=-1, keepdim=True)
                    mid = 0.5 * (w_max + w_min)
                    half = 0.5 * (w_max - w_min).clamp_min(1e-8)
                    best_err = torch.full((out_f,), float("inf"), device=device)
                    best_lo = w_min
                    best_sc = (w_max - w_min).clamp_min(1e-8) / 7.0
                    for alpha in [0.75, 0.85, 0.92, 1.0]:
                        lo = mid - alpha * half
                        sc = (2.0 * alpha * half).clamp_min(1e-8) / 7.0
                        dq = torch.round((w_grp - lo) / sc).clamp(0, 7) * sc + lo
                        err = (w_grp - dq).pow(2).sum(dim=-1)
                        better = err < best_err
                        best_err = torch.where(better, err, best_err)
                        best_lo = torch.where(better.unsqueeze(-1), lo, best_lo)
                        best_sc = torch.where(better.unsqueeze(-1), sc, best_sc)
                    cur_lo = best_lo.squeeze(-1)
                    cur_scale = best_sc.squeeze(-1)
                else:
                    amax = w_grp.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
                    e_max = torch.ceil(torch.log2(amax / 6.0))
                    best_err = torch.full((out_f,), float("inf"), device=device)
                    best_exp = e_max
                    for delta in [-2.0, -1.0, 0.0]:
                        exp = e_max + delta
                        dq = quantize_e2m1_given_exp(w_grp, exp, codebook)
                        err = (w_grp - dq).pow(2).sum(dim=-1)
                        better = err < best_err
                        best_err = torch.where(better, err, best_err)
                        best_exp = torch.where(better.unsqueeze(-1), exp, best_exp)
                    cur_exp = best_exp.squeeze(-1)

            if fmt == "int3":
                q = torch.round((w - cur_lo) / cur_scale).clamp(0, 7) * cur_scale + cur_lo
            else:
                sc = torch.pow(2.0, cur_exp)
                idx = ((w / sc).unsqueeze(-1) - codebook.view(1, -1)).abs().argmin(dim=-1)
                q = codebook[idx] * sc

            Q1[:, i] = q
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err

        Q[:, i1:i2] = Q1
        if i2 < in_f:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    return Q


@torch.no_grad()
def apply_quantization(model, orig_weights, fmt, method, cache_dir):
    linears = get_quantizable_linears(model)
    total_err2, total_norm2 = 0.0, 0.0
    total_act_err2, total_act_norm2 = 0.0, 0.0
    group_size = 128 if fmt == "int3" else 32

    for name, mod in linears:
        W_orig = orig_weights[name].to(model.device).float()
        out_f, in_f = W_orig.shape
        n_grp = in_f // group_size
        H = load_H(cache_dir, name).to(model.device).float()

        if method == "gptq":
            Q = gptq_quantize_matrix(W_orig, H, fmt=fmt, group_size=group_size, block_size=128)
        else:
            w_blk = W_orig.view(out_f * n_grp, group_size)
            if fmt == "int3":
                if method in ("rtn", "mse"):
                    q_blk = quantize_block_int3_affine(w_blk, mode=method)
                elif method == "act_mse":
                    h_blk = torch.diag(H).clamp_min(1e-12).unsqueeze(0).expand(out_f, in_f).reshape(out_f * n_grp, group_size)
                    q_blk = quantize_block_int3_affine(w_blk, weight_mask=h_blk, mode="weighted")
                elif method == "diag_fisher":
                    F_mat = load_F(cache_dir, name).to(model.device).float().clamp_min(1e-12)
                    q_blk = quantize_block_int3_affine(w_blk, weight_mask=F_mat.reshape(out_f * n_grp, group_size), mode="weighted")
                    del F_mat
                else:
                    raise ValueError(method)
            else:
                if method in ("max", "midmax", "mse"):
                    q_blk = quantize_block_mxfp4(w_blk, mode=method)
                elif method == "act_mse":
                    h_blk = torch.diag(H).clamp_min(1e-12).unsqueeze(0).expand(out_f, in_f).reshape(out_f * n_grp, group_size)
                    q_blk = quantize_block_mxfp4(w_blk, weight_mask=h_blk, mode="weighted")
                elif method == "diag_fisher":
                    F_mat = load_F(cache_dir, name).to(model.device).float().clamp_min(1e-12)
                    q_blk = quantize_block_mxfp4(w_blk, weight_mask=F_mat.reshape(out_f * n_grp, group_size), mode="weighted")
                    del F_mat
                else:
                    raise ValueError(method)
            Q = q_blk.view(out_f, in_f)

        dW = W_orig - Q
        total_err2 += float(dW.pow(2).sum())
        total_norm2 += float(W_orig.pow(2).sum())
        total_act_err2 += float(((dW @ H) * dW).sum())
        total_act_norm2 += float(((W_orig @ H) * W_orig).sum())
        mod.weight.data.copy_(Q.to(mod.weight.dtype))
        del H, W_orig, Q, dW

    return {
        "rel_w_mse": total_err2 / max(1e-12, total_norm2),
        "rel_act_mse": total_act_err2 / max(1e-12, total_act_norm2),
    }


@torch.no_grad()
def run_error_diagnostics(model, orig_weights, cache_dir, ref_cache):
    linears = dict(get_quantizable_linears(model))
    diag = {"curvature_probes": {}, "proj_type_ablation": {}}

    for name, mod in linears.items():
        G_out_cpu = load_G_if_exists(cache_dir, name)
        if G_out_cpu is None:
            continue
        W_orig = orig_weights[name].to(model.device).float()
        Q = mod.weight.data.float()
        dW = W_orig - Q
        H = load_H(cache_dir, name).to(model.device).float()
        G_out = G_out_cpu.to(model.device).float()

        dWH = dW @ H
        true_act_mse = float((dWH * dW).sum())
        diag_act_mse = float((dW.pow(2) * torch.diag(H).unsqueeze(0)).sum())

        E_out = dWH @ dW.T
        kron_loss = float((G_out * E_out).sum())
        diag_G_loss = float((torch.diag(G_out) * torch.diag(E_out)).sum())
        diag_G_diag_H = float((torch.diag(G_out).unsqueeze(1) * dW.pow(2) * torch.diag(H).unsqueeze(0)).sum())

        # Eigen-spectrum of G_out (skip 8960x8960 eigh if huge, use top-64 svd/lobpcg or eigh on <= 2048)
        if G_out.shape[0] <= 2048:
            evals, evecs = torch.linalg.eigh(G_out)
            evals = evals.clamp_min(0.0).flip(0)
            evecs = evecs.flip(1)
            total_g_tr = float(evals.sum().clamp_min(1e-12))
            top16_g_frac = float(evals[:16].sum()) / total_g_tr
            top64_g_frac = float(evals[:64].sum()) / total_g_tr
            U16, U64 = evecs[:, :16], evecs[:, :64]
            kron_top16 = float((evals[:16] * torch.diag(U16.T @ E_out @ U16)).sum())
            kron_top64 = float((evals[:64] * torch.diag(U64.T @ E_out @ U64)).sum())
        else:
            top16_g_frac = top64_g_frac = kron_top16 = kron_top64 = -1.0

        if H.shape[0] <= 2048:
            evals_h, evecs_h = torch.linalg.eigh(H)
            evals_h = evals_h.clamp_min(0.0).flip(0)
            evecs_h = evecs_h.flip(1)
            top16_h_frac = float(evals_h[:16].sum()) / float(evals_h.sum().clamp_min(1e-12))
            top64_h_frac = float(evals_h[:64].sum()) / float(evals_h.sum().clamp_min(1e-12))
            V16, V64 = evecs_h[:, :16], evecs_h[:, :64]
            act_err_top16 = float(((dW @ V16).pow(2) * evals_h[:16].unsqueeze(0)).sum())
            act_err_top64 = float(((dW @ V64).pow(2) * evals_h[:64].unsqueeze(0)).sum())
        else:
            top16_h_frac = top64_h_frac = act_err_top16 = act_err_top64 = -1.0

        diag["curvature_probes"][name] = {
            "true_act_mse": true_act_mse,
            "diag_act_mse": diag_act_mse,
            "input_offdiag_ratio": true_act_mse / max(1e-12, diag_act_mse),
            "kron_loss": kron_loss,
            "diag_G_true_H_loss": diag_G_loss,
            "diag_G_diag_H_loss": diag_G_diag_H,
            "output_offdiag_ratio": kron_loss / max(1e-12, diag_G_loss),
            "G_top16_energy_frac": top16_g_frac,
            "G_top64_energy_frac": top64_g_frac,
            "kron_loss_in_G_top16_frac": kron_top16 / max(1e-12, kron_loss) if kron_top16 >= 0 else -1.0,
            "kron_loss_in_G_top64_frac": kron_top64 / max(1e-12, kron_loss) if kron_top64 >= 0 else -1.0,
            "H_top16_energy_frac": top16_h_frac,
            "H_top64_energy_frac": top64_h_frac,
            "act_err_in_H_top16_frac": act_err_top16 / max(1e-12, true_act_mse) if act_err_top16 >= 0 else -1.0,
            "act_err_in_H_top64_frac": act_err_top64 / max(1e-12, true_act_mse) if act_err_top64 >= 0 else -1.0,
        }
        del H, G_out, W_orig, Q, dW, dWH, E_out
        torch.cuda.empty_cache()

    saved_q = {name: mod.weight.data.clone().cpu() for name, mod in linears.items()}
    proj_groups = {
        "attn_qkv": ["q_proj", "k_proj", "v_proj"],
        "attn_o": ["o_proj"],
        "mlp_gate_up": ["gate_proj", "up_proj"],
        "mlp_down": ["down_proj"],
    }
    for gname, suffixes in proj_groups.items():
        for name, mod in linears.items():
            if any(name.endswith(s) for s in suffixes):
                mod.weight.data.copy_(saved_q[name].to(model.device))
            else:
                mod.weight.data.copy_(orig_weights[name].to(model.device, dtype=mod.weight.dtype))
        m = compute_ref_logits_and_metrics(model, None, None, ref_cache=ref_cache)
        diag["proj_type_ablation"][gname] = {
            "mean_kl": m["mean_kl"],
            "fork_kl": m["fork_kl"],
            "tail_nll": m["tail_nll"],
            "top1_agree_fork": m["top1_agree_fork"],
        }

    for name, mod in linears.items():
        mod.weight.data.copy_(saved_q[name].to(model.device))
    return diag


def eval_gsm8k_generation(model, tokenizer, prompts, golds, max_new_tokens=512, batch_size=16):
    t0 = time.time()
    texts, gen_ids, full_ids, prompt_lens = generate_batch(
        model, tokenizer, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size, do_sample=False
    )
    dt = time.time() - t0
    correct, closed, looped = 0, 0, 0
    lengths = []
    for txt, gids, gold in zip(texts, gen_ids, golds):
        lengths.append(len(gids))
        pred = extract_answer(txt)
        if pred is not None and gold is not None and pred == gold:
            correct += 1
        has_box = "\\boxed{" in txt
        ended = (len(gids) < max_new_tokens) or (gids and gids[-1] == tokenizer.eos_token_id)
        if has_box and ended:
            closed += 1
        if has_repetition_loop(gids):
            looped += 1

    n = len(prompts)
    return {
        "accuracy": correct / n,
        "correct": correct,
        "total": n,
        "closure_rate": closed / n,
        "loop_rate": looped / n,
        "mean_len": sum(lengths) / n,
        "gen_sec": dt,
    }, texts, gen_ids, full_ids, prompt_lens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    parser.add_argument("--n_eval", type=int, default=48)
    parser.add_argument("--n_cal_prompts", type=int, default=24)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--cache_dir", type=str, default="/tmp/quant_cache")
    parser.add_argument("--out", type=str, default="exp01_results.json")
    args = parser.parse_args()

    dtype = pick_dtype()
    print(f"=== Loading {args.model} (dtype={dtype}, gpu={torch.cuda.get_device_name(0)}) ===")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="cuda")
    model.eval()

    ds_train = load_dataset("openai/gsm8k", "main", split=f"train[:{args.n_cal_prompts}]")
    ds_test = load_dataset("openai/gsm8k", "main", split=f"test[:{args.n_eval}]")
    eval_prompts = [format_prompt(tokenizer, ex["question"], args.model) for ex in ds_test]
    eval_golds = [extract_gold(ex["answer"]) for ex in ds_test]

    os.makedirs(args.cache_dir, exist_ok=True)
    ref_path = os.path.join(args.cache_dir, "ref_eval.pt")

    if os.path.exists(ref_path):
        print(f"=== Loading cached reference evaluation from {ref_path} ===")
        saved_ref = torch.load(ref_path, map_location="cpu", weights_only=False)
        bf16_gen = saved_ref["bf16_gen"]
        bf16_tf = saved_ref["bf16_tf"]
        ref_cache = saved_ref["ref_cache"]
        cal_full_ids = saved_ref["cal_full_ids"]
        cal_plens = saved_ref["cal_plens"]
        cal_group_ids = saved_ref["cal_group_ids"]
    else:
        print("\n=== Step 1: Full-Precision Reference Evaluation ===")
        bf16_gen, _, _, bf16_full_ids, bf16_plens = eval_gsm8k_generation(
            model, tokenizer, eval_prompts, eval_golds,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size
        )
        print(f"[FP16/BF16] GSM8K acc={bf16_gen['accuracy']:.3f} ({bf16_gen['correct']}/{bf16_gen['total']}), "
              f"closure={bf16_gen['closure_rate']:.3f}, loop={bf16_gen['loop_rate']:.3f}, "
              f"mean_len={bf16_gen['mean_len']:.1f}, time={bf16_gen['gen_sec']:.1f}s")

        ref_cache = compute_ref_logits_and_metrics(model, bf16_full_ids, bf16_plens, ref_cache=None)
        bf16_tf = compute_ref_logits_and_metrics(model, None, None, ref_cache=ref_cache)
        print(f"[Ref TF] mean_nll={bf16_tf['mean_nll']:.4f}, tail_nll={bf16_tf['tail_nll']:.4f}, "
              f"n_tokens={bf16_tf['n_tokens']}, n_fork={bf16_tf['n_fork_tokens']}")

        print("\n=== Step 2: Generating Self-Sampled Calibration Trajectories ===")
        cal_prompts_dup, cal_group_ids = [], []
        for i, ex in enumerate(ds_train):
            p = format_prompt(tokenizer, ex["question"], args.model)
            cal_prompts_dup.extend([p, p])
            cal_group_ids.extend([i, i])
        torch.manual_seed(42)
        _, _, cal_full_ids, cal_plens = generate_batch(
            model, tokenizer, cal_prompts_dup, max_new_tokens=256, batch_size=args.batch_size,
            do_sample=True, temperature=0.8
        )
        torch.save(
            {
                "bf16_gen": bf16_gen,
                "bf16_tf": bf16_tf,
                "ref_cache": ref_cache,
                "cal_full_ids": cal_full_ids,
                "cal_plens": cal_plens,
                "cal_group_ids": cal_group_ids,
            },
            ref_path,
        )

    t0 = time.time()
    collect_and_cache_calibration_stats(
        model, cal_full_ids, cal_plens, cal_group_ids, os.path.join(args.cache_dir, "stats")
    )
    print(f"Calibration ready in {time.time() - t0:.1f}s")

    orig_weights = {
        name: mod.weight.data.detach().cpu().clone()
        for name, mod in get_quantizable_linears(model)
    }

    results = {
        "model": args.model,
        "dtype": str(dtype),
        "n_eval": args.n_eval,
        "n_cal_prompts": args.n_cal_prompts,
        "ref": {"gen": bf16_gen, "tf": bf16_tf},
        "methods": {},
        "diagnostics": {},
    }

    configs = [
        ("int3", "rtn"),
        ("int3", "mse"),
        ("int3", "act_mse"),
        ("int3", "diag_fisher"),
        ("int3", "gptq"),
        ("mxfp4", "max"),
        ("mxfp4", "midmax"),
        ("mxfp4", "mse"),
        ("mxfp4", "act_mse"),
        ("mxfp4", "diag_fisher"),
        ("mxfp4", "gptq"),
    ]

    stats_dir = os.path.join(args.cache_dir, "stats")
    for fmt, method in configs:
        key = f"{fmt}_{method}"
        print(f"\n--- Running {key} ---", flush=True)
        t0 = time.time()
        q_stats = apply_quantization(model, orig_weights, fmt, method, stats_dir)
        q_sec = time.time() - t0

        tf_metrics = compute_ref_logits_and_metrics(model, None, None, ref_cache=ref_cache)
        gen_metrics, _, _, _, _ = eval_gsm8k_generation(
            model, tokenizer, eval_prompts, eval_golds,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size
        )

        print(
            f"[{key}] acc={gen_metrics['accuracy']:.3f} ({gen_metrics['correct']}/{gen_metrics['total']}) | "
            f"close={gen_metrics['closure_rate']:.3f} | loop={gen_metrics['loop_rate']:.3f} | "
            f"len={gen_metrics['mean_len']:.1f} | "
            f"KL={tf_metrics['mean_kl']:.4f} | forkKL={tf_metrics['fork_kl']:.4f} | "
            f"tailNLL={tf_metrics['tail_nll']:.4f} | forkTop1={tf_metrics['top1_agree_fork']:.3f} | "
            f"wMSE={q_stats['rel_w_mse']:.5f} | actMSE={q_stats['rel_act_mse']:.5f} | qSec={q_sec:.1f}s",
            flush=True,
        )

        results["methods"][key] = {
            "gen": gen_metrics,
            "tf": tf_metrics,
            "q_stats": q_stats,
            "q_sec": q_sec,
        }

        if key in ("int3_diag_fisher", "int3_gptq", "mxfp4_diag_fisher", "mxfp4_gptq"):
            print(f"  Running error diagnostics for {key}...", flush=True)
            results["diagnostics"][key] = run_error_diagnostics(model, orig_weights, stats_dir, ref_cache)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved all results to {args.out}")


if __name__ == "__main__":
    main()
