"""
run_final_eval.py
Self-contained, ephemeral-Colab-ready evaluation of our cross-field PTQ combination:
  SQUID-MIMO:
    Stage 1 (Digital Comms — Jacobsson et al. 2017):
      - INT3 (g=128): Per-block l_inf^2 water-filling Douglas-Rachford peak-shaving
      - MXFP4 (b=32, E8M0): Power-of-2 Cliff-Aware box-DR peak-shaving
    Stage 2 (Control Theory — Azuma & Sugie 2008; Derpich et al. 2008):
      - Two-Sided Weighted MIMO Spectral-Band Error-Feedback Dynamic Quantizer
        (mode-optimal ridge mu_k = mu_base / gamma_k across orthogonal eigenspaces of G)

Runs cleanly on a single ephemeral Colab L4/T4 VM (`colab run --gpu L4 run_final_eval.py`)
with zero disk-bloat, FP32-exact spectral ops, and full apples-to-apples ablation against:
  FP16/BF16 Ref, RTN/Max, MSE-Opt, Diag-Fisher (FisherQuant-style), GPTQ(0.01),
  Ridge-GPTQ(0.15), SQUID-only, MIMO-Band-only, SQUID+Ridge-GPTQ, and SQUID-MIMO.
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
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    msgs = [
        {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def get_quantizable_linears(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and ("layers." in n)]


def h_key_for_layer(name: str):
    if name.endswith(".q_proj") or name.endswith(".k_proj") or name.endswith(".v_proj"):
        return name.rsplit(".", 1)[0] + ".qkv_in"
    if name.endswith(".gate_proj") or name.endswith(".up_proj"):
        return name.rsplit(".", 1)[0] + ".mlp_in"
    return name


def safe_fname(name: str):
    return name.replace(".", "_")


@torch.no_grad()
def generate_batch(model, tokenizer, prompts, max_new_tokens=512, batch_size=32, do_sample=False, temperature=0.8):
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
                gen_ids = gen_ids[: gen_ids.index(tokenizer.eos_token_id) + 1]
            mask = enc["attention_mask"][b]
            p_ids = enc["input_ids"][b][mask == 1].tolist()
            all_gen_ids.append(gen_ids)
            all_full_ids.append(p_ids + gen_ids)
            prompt_lens.append(len(p_ids))
            all_texts.append(tokenizer.decode(gen_ids, skip_special_tokens=True))
    return all_texts, all_gen_ids, all_full_ids, prompt_lens


@torch.no_grad()
def eval_gsm8k_generation(model, tokenizer, prompts, golds, max_new_tokens=512, batch_size=32):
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
    }, full_ids, prompt_lens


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
        "tail_nll": float(nll_cat[tail_mask].mean()),
        "top1_agree_all": float(eq_cat.mean()),
        "top1_agree_fork": float(eq_cat[fork_mask].mean()),
        "n_tokens": int(kl_cat.numel()),
        "n_fork_tokens": int(fork_mask.sum()),
    }


# ============================================================================
# Calibration Collector: H, G (exact full <=2048, exact diag >2048), F_traj
# ============================================================================

def collect_all_stats(model, cal_full_ids, cal_plens, cal_group_ids, stats_dir):
    os.makedirs(stats_dir, exist_ok=True)
    linears = get_quantizable_linears(model)
    layer_indices = sorted({int(n.split("layers.")[1].split(".")[0]) for n, _ in linears})

    groups = defaultdict(list)
    for ids, plen, gid in zip(cal_full_ids, cal_plens, cal_group_ids):
        if len(ids) > plen + 2:
            groups[gid].append((ids, plen))
    valid_pairs = [(gid, trajs[:2]) for gid, trajs in groups.items() if len(trajs) >= 2]
    all_trajs = [t for _, pair in valid_pairs for t in pair]
    n_tok = sum(len(ids) - plen for ids, plen in all_trajs)
    print(f"[Cal] Collecting H, G, and Trajectory Fisher on {len(valid_pairs)} pairs ({n_tok} tokens)...", flush=True)

    t0 = time.time()
    # Pass 1: H (on GPU in 7-layer chunks, saves normalized H to disk)
    for c_start in range(0, len(layer_indices), 7):
        chunk_l = set(layer_indices[c_start : c_start + 7])
        chunk_linears = [(n, m) for n, m in linears if int(n.split("layers.")[1].split(".")[0]) in chunk_l]
        H_chunk, hooked, hooks, cur_plen = {}, set(), [], [0]
        for name, mod in chunk_linears:
            hk = h_key_for_layer(name)
            if hk in hooked:
                continue
            hooked.add(hk)
            in_f = mod.weight.shape[1]
            H_chunk[hk] = torch.zeros((in_f, in_f), dtype=torch.float32, device=model.device)

            def make_h(key):
                def hook(m, inp, out):
                    x = inp[0].detach()
                    p = max(0, cur_plen[0] - 1)
                    xr = x[0, p:, :].float()
                    if xr.shape[0] > 0 and torch.isfinite(xr).all():
                        H_chunk[key].add_(xr.T @ xr)
                return hook
            hooks.append(mod.register_forward_hook(make_h(hk)))

        with torch.no_grad():
            for ids, plen in all_trajs:
                cur_plen[0] = plen
                model(torch.tensor([ids[:-1]], device=model.device, dtype=torch.long))

        for h in hooks:
            h.remove()
        for hk, mat in H_chunk.items():
            mat = 0.5 * (mat + mat.T) / float(max(1, n_tok))
            torch.save(mat.cpu(), os.path.join(stats_dir, f"H_{safe_fname(hk)}.pt"))
        del H_chunk
        torch.cuda.empty_cache()

    print(f"  [Cal] H collected in {time.time()-t0:.1f}s", flush=True)

    # Pass 2: G (exact full for out_f <= 2048, exact diag for out_f > 2048) + Prompt-Centered Trajectory Fisher F_traj
    t1 = time.time()
    for p in model.parameters():
        p.requires_grad_(False)

    for c_start in range(0, len(layer_indices), 7):
        chunk_l = set(layer_indices[c_start : c_start + 7])
        chunk_linears = [(n, m) for n, m in linears if int(n.split("layers.")[1].split(".")[0]) in chunk_l]
        F_chunk, G_full, G_diag, hooks, cur_plen = {}, {}, {}, [], [0]

        for name, mod in chunk_linears:
            mod.weight.requires_grad_(True)
            F_chunk[name] = torch.zeros(mod.weight.shape, dtype=torch.float32, device=model.device)
            out_f = mod.weight.shape[0]
            if out_f <= 2048:
                G_full[name] = torch.zeros((out_f, out_f), dtype=torch.float32, device=model.device)
            else:
                G_diag[name] = torch.zeros((out_f,), dtype=torch.float32, device=model.device)

            def make_g(nm, of):
                def hook(m, grad_in, grad_out):
                    gy = grad_out[0].detach()
                    p = max(0, cur_plen[0] - 1)
                    gyr = gy[0, p:, :].float()
                    if gyr.shape[0] == 0 or not torch.isfinite(gyr).all() or float(gyr.abs().max()) > 1e4:
                        return
                    if of <= 2048:
                        G_full[nm].add_(gyr.T @ gyr)
                    else:
                        G_diag[nm].add_(gyr.pow(2).sum(dim=0))
                return hook
            hooks.append(mod.register_full_backward_hook(make_g(name, out_f)))

        n_vp = 0
        for gid, pair in valid_pairs:
            grads_pair, ok = [], True
            for ids, plen in pair:
                cur_plen[0] = plen
                inp = torch.tensor([ids[:-1]], device=model.device, dtype=torch.long)
                tgt = torch.tensor([ids[1:]], device=model.device, dtype=torch.long)
                n_resp = len(ids) - plen
                model.zero_grad(set_to_none=True)
                logits = model(inp).logits
                loss = F.cross_entropy(logits[0, plen - 1 :, :].float(), tgt[0, plen - 1 :], reduction="sum") / math.sqrt(max(1, n_resp))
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
                n_vp += 1
            del grads_pair

        for h in hooks:
            h.remove()
        for name, mod in chunk_linears:
            mod.weight.requires_grad_(False)
            mod.weight.grad = None
            torch.save((F_chunk[name] / max(1, n_vp)).cpu(), os.path.join(stats_dir, f"F_{safe_fname(name)}.pt"))
            if name in G_full:
                mat = 0.5 * (G_full[name] + G_full[name].T) / float(max(1, n_tok))
                ev, U = torch.linalg.eigh(mat)
                ev = ev.clamp_min(0.0)
                torch.save({"mode": "full", "evals": ev.cpu(), "U": U.cpu()}, os.path.join(stats_dir, f"G_{safe_fname(name)}.pt"))
            else:
                gd = (G_diag[name] / float(max(1, n_tok))).clamp_min(0.0)
                torch.save({"mode": "diag", "g": gd.cpu()}, os.path.join(stats_dir, f"G_{safe_fname(name)}.pt"))
        del F_chunk, G_full, G_diag
        gc.collect()
        torch.cuda.empty_cache()

    print(f"  [Cal] G + Trajectory Fisher collected in {time.time()-t1:.1f}s (total cal={time.time()-t0:.1f}s)", flush=True)


# ============================================================================
# Quantization Primitives (Exact FP32, Strict INT3-g128 & MXFP4-b32)
# ============================================================================

def quantize_e2m1_given_exp(w_blk, exp, codebook):
    scale = torch.pow(2.0, exp)
    idx = ((w_blk / scale).unsqueeze(-1) - codebook.view(1, 1, -1)).abs().argmin(dim=-1)
    return codebook[idx] * scale


@torch.no_grad()
def quantize_block_int3_affine(w_blk, weight_mask=None, mode="rtn"):
    w_min = w_blk.amin(dim=-1, keepdim=True)
    w_max = w_blk.amax(dim=-1, keepdim=True)
    if mode == "rtn":
        sc = (w_max - w_min).clamp_min(1e-8) / 7.0
        return torch.round((w_blk - w_min) / sc).clamp(0, 7) * sc + w_min
    mid = 0.5 * (w_max + w_min)
    half = 0.5 * (w_max - w_min).clamp_min(1e-8)
    best_err = torch.full((w_blk.shape[0],), float("inf"), device=w_blk.device, dtype=torch.float32)
    best_q = torch.empty_like(w_blk)
    for alpha in torch.linspace(0.60, 1.0, 17, device=w_blk.device):
        lo = mid - alpha * half
        sc = (2.0 * alpha * half).clamp_min(1e-8) / 7.0
        dq = torch.round((w_blk - lo) / sc).clamp(0, 7) * sc + lo
        d2 = (w_blk - dq).pow(2)
        err = (d2 * weight_mask).sum(dim=-1) if (weight_mask is not None and mode == "weighted") else d2.sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better.unsqueeze(-1), dq, best_q)
    return best_q


@torch.no_grad()
def quantize_block_mxfp4(w_blk, weight_mask=None, mode="max"):
    codebook = E2M1_VALS.to(w_blk.device)
    amax = w_blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    e_max = torch.ceil(torch.log2(amax / 6.0))
    if mode == "max":
        return quantize_e2m1_given_exp(w_blk, e_max, codebook)
    best_err = torch.full((w_blk.shape[0],), float("inf"), device=w_blk.device, dtype=torch.float32)
    best_q = torch.empty_like(w_blk)
    for delta in (-2.0, -1.0, 0.0, 1.0):
        dq = quantize_e2m1_given_exp(w_blk, e_max + delta, codebook)
        d2 = (w_blk - dq).pow(2)
        err = (d2 * weight_mask).sum(dim=-1) if (weight_mask is not None and mode == "weighted") else d2.sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better.unsqueeze(-1), dq, best_q)
    return best_q


@torch.no_grad()
def prox_block_linf2(V, tau, group_size):
    if tau <= 0.0:
        return V
    out_f, in_f = V.shape
    v = V.reshape(-1, group_size)
    abs_v = v.abs()
    s_abs, _ = torch.sort(abs_v, dim=-1, descending=True)
    cs = torch.cumsum(s_abs, dim=-1)
    k = torch.arange(1, group_size + 1, device=v.device, dtype=torch.float32).unsqueeze(0)
    cand_t = cs / (tau + k)
    next_s = torch.cat([s_abs[:, 1:], torch.zeros((v.shape[0], 1), device=v.device, dtype=torch.float32)], dim=-1)
    valid = (s_abs > cand_t) & (cand_t >= next_s - 1e-12)
    has_valid = valid.any(dim=-1)
    idx = valid.float().argmax(dim=-1, keepdim=True)
    t_star = torch.where(has_valid.unsqueeze(-1), cand_t.gather(-1, idx), torch.zeros((v.shape[0], 1), device=v.device))
    return (torch.sign(v) * torch.minimum(abs_v, t_star)).reshape(out_f, in_f)


@torch.no_grad()
def spectral_sylvester_solve(R, rho, lam, eig_H, eig_G):
    """Exact FP32 closed-form solver for G E H + (lam + rho) E = rho R."""
    U_H, lam_H = eig_H["U"], eig_H["evals"]
    Rt = R @ U_H
    if eig_G is None:
        Et = Rt * (rho / (lam_H.unsqueeze(0) + (lam + rho)))
        return Et @ U_H.T
    if eig_G["mode"] == "diag":
        g = eig_G["g"].unsqueeze(1)
        Et = Rt * (rho / (g * lam_H.unsqueeze(0) + (lam + rho)))
        return Et @ U_H.T
    # full exact
    U_G, lam_G = eig_G["U"], eig_G["evals"]
    R_hat = U_G.T @ Rt
    E_hat = R_hat * (rho / (lam_G.unsqueeze(1) * lam_H.unsqueeze(0) + (lam + rho)))
    return (U_G @ E_hat) @ U_H.T


@torch.no_grad()
def squid_peak_shave(W, eig_H, eig_G, fmt, lam=0.15, alpha_sq=0.15, beta_cliff=1.22, n_iters=15):
    """
    Stage 1 (Digital Comms — Jacobsson et al. 2017):
    - INT3: Uniform per-block l_inf^2 water-filling DR peak shaving
    - MXFP4: Power-of-2 Cliff-Aware box-DR peak shaving
    Includes strict FP32 non-expansiveness sanity check.
    """
    out_f, in_f = W.shape
    if fmt == "mxfp4":
        w_blk = W.reshape(-1, 32)
        amax = w_blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        e_max = torch.ceil(torch.log2(amax / 6.0))
        cliff = 3.0 * torch.pow(2.0, e_max)
        ratio = amax / cliff
        eligible = (ratio > 1.0) & (ratio <= beta_cliff)
        cap = torch.where(eligible, cliff * 0.998, torch.full_like(cliff, 1e9))

    Z = W.clone()
    X = W.clone()
    for _ in range(n_iters):
        E = spectral_sylvester_solve(Z - W, rho=1.0, lam=lam, eig_H=eig_H, eig_G=eig_G)
        X = W + E
        V = 2.0 * X - Z
        if fmt == "int3":
            Y = prox_block_linf2(V, tau=alpha_sq, group_size=128)
        else:
            Y = V.reshape(-1, 32).clamp(-cap, cap).reshape(out_f, in_f)
        Z = Z + Y - X

    rel = float((X - W).pow(2).sum() / W.pow(2).sum().clamp_min(1e-12))
    if (not torch.isfinite(X).all()) or rel > 0.25:
        print(f"  [WARN] SQUID fallback triggered (rel={rel:.4f})", flush=True)
        return W, 0.0
    return X, rel


@torch.no_grad()
def compute_hinv_bank(H_raw, rungs=(0.02, 0.08, 0.25, 1.00)):
    device = H_raw.device
    in_f = H_raw.shape[0]
    h_mean = float(torch.diag(H_raw).mean().clamp_min(1e-8))
    diag_idx = torch.arange(in_f, device=device)
    dead = torch.diag(H_raw) <= 0
    bank = {}
    for mu in rungs:
        Hk = H_raw.clone()
        Hk[dead, dead] = h_mean
        Hk[diag_idx, diag_idx] += mu * h_mean
        try:
            L = torch.linalg.cholesky(Hk)
            Hi = torch.cholesky_inverse(L)
            Hi = torch.linalg.cholesky(Hi, upper=True)
        except RuntimeError:
            Hk[diag_idx, diag_idx] += max(0.05, mu) * h_mean
            L = torch.linalg.cholesky(Hk)
            Hi = torch.cholesky_inverse(L)
            Hi = torch.linalg.cholesky(Hi, upper=True)
        bank[mu] = Hi
    return bank


@torch.no_grad()
def mimo_band_quantize(W, Hinv_bank, eig_G, fmt="int3", group_size=128, mu_base=0.15, block_size=128):
    """
    Stage 2 (Control Theory — Azuma & Sugie 2008; Derpich et al. 2008):
    Two-Sided Weighted MIMO Spectral-Band Error-Feedback Dynamic Quantizer.
    Supports exact full G eigendecomposition (orthogonal spectral projectors U_k U_k^T)
    AND exact diagonal G (row-partitioned ridge rungs for 8960-row gate/up layers).
    """
    device = W.device
    W_cur = W.float().clone()
    out_f, in_f = W_cur.shape
    rungs = sorted(Hinv_bank.keys())
    log_rungs = torch.tensor([math.log(r) for r in rungs], device=device)

    mode = "none" if eig_G is None else eig_G["mode"]
    bands = []  # for 'none'/'full': (U_k or None, mu); for 'diag': (row_idx, mu)
    if mode == "none":
        nearest = rungs[int((log_rungs - math.log(mu_base)).abs().argmin())]
        bands.append((None, nearest))
    elif mode == "full":
        evals_g = eig_G["evals"].clamp_min(1e-4)
        U_g = eig_G["U"]
        log_mu_i = math.log(mu_base) - torch.log(evals_g)
        assign = (log_mu_i.unsqueeze(1) - log_rungs.unsqueeze(0)).abs().argmin(dim=1)
        counts = [(assign == k).sum().item() for k in range(len(rungs))]
        res_k = int(max(range(len(rungs)), key=lambda k: counts[k]))
        for k, mu in enumerate(rungs):
            if k == res_k or counts[k] == 0:
                continue
            bands.append((U_g[:, assign == k].contiguous(), mu))
        bands.append((None, rungs[res_k]))
    elif mode == "diag":
        g = eig_G["g"].clamp_min(1e-4)
        log_mu_i = math.log(mu_base) - torch.log(g)
        assign = (log_mu_i.unsqueeze(1) - log_rungs.unsqueeze(0)).abs().argmin(dim=1)
        for k, mu in enumerate(rungs):
            idx_k = torch.nonzero(assign == k, as_tuple=False).squeeze(-1)
            if idx_k.numel() > 0:
                bands.append((idx_k, mu))
    else:
        raise ValueError(mode)

    codebook = E2M1_VALS.to(device)
    Q = torch.zeros_like(W_cur)

    # Fast exact row-decoupled path for mode == "diag" or single-band mode == "none"!
    if mode in ("none", "diag"):
        for rows_k, mu in bands:
            Hi = Hinv_bank[mu]
            W_sub = W_cur if rows_k is None else W_cur[rows_k].clone()
            n_r = W_sub.shape[0]
            Q_sub = torch.zeros_like(W_sub)
            for i1 in range(0, in_f, block_size):
                i2 = min(i1 + block_size, in_f)
                count = i2 - i1
                W1 = W_sub[:, i1:i2].clone()
                Q1 = torch.zeros_like(W1)
                Err1 = torch.zeros_like(W1)
                Hi1 = Hi[i1:i2, i1:i2]
                cur_lo, cur_sc, cur_exp = None, None, None
                for i in range(count):
                    col_idx = i1 + i
                    w = W1[:, i]
                    if col_idx % group_size == 0:
                        g_end = min(col_idx + group_size, in_f)
                        w_grp = W1[:, i : i + (g_end - col_idx)] if g_end <= i2 else torch.cat([W1[:, i:], W_sub[:, i2:g_end]], dim=1)
                        if fmt == "int3":
                            w_min, w_max = w_grp.amin(dim=-1, keepdim=True), w_grp.amax(dim=-1, keepdim=True)
                            mid, half = 0.5 * (w_max + w_min), 0.5 * (w_max - w_min).clamp_min(1e-8)
                            best_e = torch.full((n_r,), float("inf"), device=device)
                            best_lo, best_sc = w_min, (w_max - w_min).clamp_min(1e-8) / 7.0
                            for alpha in (0.78, 0.86, 0.93, 1.0):
                                lo = mid - alpha * half
                                sc = (2.0 * alpha * half).clamp_min(1e-8) / 7.0
                                dq = torch.round((w_grp - lo) / sc).clamp(0, 7) * sc + lo
                                err = (w_grp - dq).pow(2).sum(dim=-1)
                                b = err < best_e
                                best_e = torch.where(b, err, best_e)
                                best_lo = torch.where(b.unsqueeze(-1), lo, best_lo)
                                best_sc = torch.where(b.unsqueeze(-1), sc, best_sc)
                            cur_lo, cur_sc = best_lo.squeeze(-1), best_sc.squeeze(-1)
                        else:
                            amax = w_grp.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
                            e_max = torch.ceil(torch.log2(amax / 6.0))
                            best_e = torch.full((n_r,), float("inf"), device=device)
                            best_exp = e_max
                            for delta in (-2.0, -1.0, 0.0):
                                exp = e_max + delta
                                dq = quantize_e2m1_given_exp(w_grp, exp, codebook)
                                err = (w_grp - dq).pow(2).sum(dim=-1)
                                b = err < best_e
                                best_e = torch.where(b, err, best_e)
                                best_exp = torch.where(b.unsqueeze(-1), exp, best_exp)
                            cur_exp = best_exp.squeeze(-1)
                    if fmt == "int3":
                        q = torch.round((w - cur_lo) / cur_sc).clamp(0, 7) * cur_sc + cur_lo
                    else:
                        sc = torch.pow(2.0, cur_exp)
                        idx = ((w / sc).unsqueeze(-1) - codebook.view(1, -1)).abs().argmin(dim=-1)
                        q = codebook[idx] * sc
                    Q1[:, i] = q
                    err = (w - q) / Hi1[i, i]
                    W1[:, i:] -= err.unsqueeze(1) * Hi1[i, i:].unsqueeze(0)
                    Err1[:, i] = err
                Q_sub[:, i1:i2] = Q1
                if i2 < in_f:
                    W_sub[:, i2:] -= Err1 @ Hi[i1:i2, i2:]
            if rows_k is None:
                Q = Q_sub
            else:
                Q[rows_k] = Q_sub
        return Q

    # Full cross-row coupled MIMO Spectral-Band path (mode == "full")
    Hinv_list = [Hinv_bank[mu] for _, mu in bands]
    has_residual = any(U_k is None for U_k, _ in bands)
    for i1 in range(0, in_f, block_size):
        i2 = min(i1 + block_size, in_f)
        count = i2 - i1
        W1 = W_cur[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1_bands = [torch.zeros_like(W1) for _ in bands]
        cur_lo, cur_sc, cur_exp = None, None, None
        for i in range(count):
            col_idx = i1 + i
            w = W1[:, i]
            if col_idx % group_size == 0:
                g_end = min(col_idx + group_size, in_f)
                w_grp = W1[:, i : i + (g_end - col_idx)] if g_end <= i2 else torch.cat([W1[:, i:], W_cur[:, i2:g_end]], dim=1)
                if fmt == "int3":
                    w_min, w_max = w_grp.amin(dim=-1, keepdim=True), w_grp.amax(dim=-1, keepdim=True)
                    mid, half = 0.5 * (w_max + w_min), 0.5 * (w_max - w_min).clamp_min(1e-8)
                    best_e = torch.full((out_f,), float("inf"), device=device)
                    best_lo, best_sc = w_min, (w_max - w_min).clamp_min(1e-8) / 7.0
                    for alpha in (0.78, 0.86, 0.93, 1.0):
                        lo = mid - alpha * half
                        sc = (2.0 * alpha * half).clamp_min(1e-8) / 7.0
                        dq = torch.round((w_grp - lo) / sc).clamp(0, 7) * sc + lo
                        err = (w_grp - dq).pow(2).sum(dim=-1)
                        b = err < best_e
                        best_e = torch.where(b, err, best_e)
                        best_lo = torch.where(b.unsqueeze(-1), lo, best_lo)
                        best_sc = torch.where(b.unsqueeze(-1), sc, best_sc)
                    cur_lo, cur_sc = best_lo.squeeze(-1), best_sc.squeeze(-1)
                else:
                    amax = w_grp.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
                    e_max = torch.ceil(torch.log2(amax / 6.0))
                    best_e = torch.full((out_f,), float("inf"), device=device)
                    best_exp = e_max
                    for delta in (-2.0, -1.0, 0.0):
                        exp = e_max + delta
                        dq = quantize_e2m1_given_exp(w_grp, exp, codebook)
                        err = (w_grp - dq).pow(2).sum(dim=-1)
                        b = err < best_e
                        best_e = torch.where(b, err, best_e)
                        best_exp = torch.where(b.unsqueeze(-1), exp, best_exp)
                    cur_exp = best_exp.squeeze(-1)
            if fmt == "int3":
                q = torch.round((w - cur_lo) / cur_sc).clamp(0, 7) * cur_sc + cur_lo
            else:
                sc = torch.pow(2.0, cur_exp)
                idx = ((w / sc).unsqueeze(-1) - codebook.view(1, -1)).abs().argmin(dim=-1)
                q = codebook[idx] * sc
            Q1[:, i] = q
            e_col = w - q
            e_rem = e_col.clone() if has_residual else None
            for b_idx, ((U_k, _), Hi) in enumerate(zip(bands, Hinv_list)):
                if U_k is not None:
                    ek = U_k @ (U_k.T @ e_col)
                    if e_rem is not None:
                        e_rem = e_rem - ek
                else:
                    ek = e_rem
                err_k = ek / Hi[col_idx, col_idx]
                W1[:, i:] -= err_k.unsqueeze(1) * Hi[col_idx, col_idx:i2].unsqueeze(0)
                Err1_bands[b_idx][:, i] = err_k
        Q[:, i1:i2] = Q1
        if i2 < in_f:
            for Err1_k, Hi in zip(Err1_bands, Hinv_list):
                W_cur[:, i2:] -= Err1_k @ Hi[i1:i2, i2:]
    return Q


def load_norm_G(stats_dir, name, device):
    obj = torch.load(os.path.join(stats_dir, f"G_{safe_fname(name)}.pt"), map_location=device, weights_only=True)
    if obj["mode"] == "full":
        ev = obj["evals"].float().clamp_min(0.0)
        mean_g = float(ev.mean().clamp_min(1e-12))
        return {"mode": "full", "evals": ev / mean_g, "U": obj["U"].float()}
    g = obj["g"].float().clamp_min(0.0)
    mean_g = float(g.mean().clamp_min(1e-12))
    gn = (g / mean_g).clamp(min=0.05, max=20.0)
    gn = gn / gn.mean()
    return {"mode": "diag", "g": gn}


@torch.no_grad()
def apply_method(model, orig_weights, fmt, spec, stats_dir):
    linears = get_quantizable_linears(model)
    gs = 128 if fmt == "int3" else 32
    kind = spec["kind"]
    rungs_small = (0.02, 0.08, 0.25, 1.00)
    rungs_big = (0.04, 0.15, 0.60)

    total_err2, total_norm2 = 0.0, 0.0
    total_act_err2, total_act_norm2 = 0.0, 0.0
    max_squid_rel = 0.0

    last_hk = None
    cached_H = None
    cached_eig_H = None
    cached_bank = None

    for name, mod in linears:
        W_orig = orig_weights[name].to(model.device).float()
        out_f, in_f = W_orig.shape
        n_grp = in_f // gs
        hk = h_key_for_layer(name)

        if hk != last_hk:
            del cached_H, cached_eig_H, cached_bank
            cached_H = torch.load(os.path.join(stats_dir, f"H_{safe_fname(hk)}.pt"), map_location=model.device, weights_only=True).float()
            if spec.get("squid", False):
                ev_h, U_h = torch.linalg.eigh(cached_H)
                ev_h = ev_h.clamp_min(0.0)
                cached_eig_H = {"evals": ev_h / float(ev_h.mean().clamp_min(1e-12)), "U": U_h}
            else:
                cached_eig_H = None
            fb = spec.get("fb", "none")
            if fb == "mimo":
                cached_bank = compute_hinv_bank(cached_H, rungs=(rungs_big if in_f > 2048 else rungs_small))
            elif fb == "gptq":
                cached_bank = compute_hinv_bank(cached_H, rungs=(spec["mu"],))
            else:
                cached_bank = None
            last_hk = hk

        if kind == "block":
            w_blk = W_orig.reshape(out_f * n_grp, gs)
            mode = spec["mode"]
            if mode == "diag_fisher":
                F_mat = torch.load(os.path.join(stats_dir, f"F_{safe_fname(name)}.pt"), map_location=model.device, weights_only=True).float().clamp_min(1e-12)
                wm = F_mat.reshape(out_f * n_grp, gs)
                q_blk = quantize_block_int3_affine(w_blk, wm, "weighted") if fmt == "int3" else quantize_block_mxfp4(w_blk, wm, "weighted")
                del F_mat, wm
            else:
                q_blk = quantize_block_int3_affine(w_blk, None, mode) if fmt == "int3" else quantize_block_mxfp4(w_blk, None, mode)
            Q = q_blk.reshape(out_f, in_f)
        elif kind == "pipeline":
            eig_G = load_norm_G(stats_dir, name, model.device) if (spec.get("squid", False) or spec.get("fb") == "mimo") else None
            W_in = W_orig
            if spec.get("squid", False):
                W_in, rel = squid_peak_shave(
                    W_orig, cached_eig_H, eig_G, fmt=fmt,
                    lam=spec.get("lam", 0.15), alpha_sq=spec.get("alpha_sq", 0.15),
                    beta_cliff=spec.get("beta", 1.22), n_iters=15
                )
                max_squid_rel = max(max_squid_rel, rel)
            fb = spec.get("fb", "none")
            if fb == "none":
                w_blk = W_in.reshape(out_f * n_grp, gs)
                q_blk = quantize_block_int3_affine(w_blk, None, "mse") if fmt == "int3" else quantize_block_mxfp4(w_blk, None, "mse")
                Q = q_blk.reshape(out_f, in_f)
            elif fb == "gptq":
                Q = mimo_band_quantize(W_in, cached_bank, None, fmt=fmt, group_size=gs, mu_base=spec["mu"])
            elif fb == "mimo":
                Q = mimo_band_quantize(W_in, cached_bank, eig_G, fmt=fmt, group_size=gs, mu_base=spec["mu"])
            else:
                raise ValueError(fb)
            del eig_G, W_in
        else:
            raise ValueError(kind)

        dW = W_orig - Q
        total_err2 += float(dW.pow(2).sum())
        total_norm2 += float(W_orig.pow(2).sum())
        total_act_err2 += float(((dW @ cached_H) * dW).sum())
        total_act_norm2 += float(((W_orig @ cached_H) * W_orig).sum())
        mod.weight.data.copy_(Q.to(mod.weight.dtype))
        del W_orig, Q, dW

    del cached_H, cached_eig_H, cached_bank
    torch.cuda.empty_cache()
    return {
        "rel_w_mse": total_err2 / max(1e-12, total_norm2),
        "rel_act_mse": total_act_err2 / max(1e-12, total_act_norm2),
        "max_squid_rel": max_squid_rel,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    parser.add_argument("--n_eval", type=int, default=64)
    parser.add_argument("--n_cal", type=int, default=24)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--fmts", type=str, default="int3,mxfp4")
    parser.add_argument("--subset", type=str, default="all", choices=["all", "core"])
    args = parser.parse_args()

    dtype = pick_dtype()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Final Combine Eval: {args.model} | GPU={gpu_name} | dtype={dtype} | n_eval={args.n_eval} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="cuda")
    model.eval()

    ds_train = load_dataset("openai/gsm8k", "main", split=f"train[:{args.n_cal}]")
    ds_test = load_dataset("openai/gsm8k", "main", split=f"test[:{args.n_eval}]")
    eval_prompts = [format_prompt(tokenizer, ex["question"], args.model) for ex in ds_test]
    eval_golds = [extract_gold(ex["answer"]) for ex in ds_test]

    # 1. Full-Precision Reference
    ref_gen, ref_full_ids, ref_plens = eval_gsm8k_generation(
        model, tokenizer, eval_prompts, eval_golds, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size
    )
    ref_cache = compute_ref_logits_and_metrics(model, ref_full_ids, ref_plens, ref_cache=None)
    ref_tf = compute_ref_logits_and_metrics(model, None, None, ref_cache=ref_cache)
    print(
        f"[REF {dtype}] acc={ref_gen['accuracy']:.3f} ({ref_gen['correct']}/{ref_gen['total']}) "
        f"close={ref_gen['closure_rate']:.3f} loop={ref_gen['loop_rate']:.3f} len={ref_gen['mean_len']:.1f} | "
        f"tailNLL={ref_tf['tail_nll']:.4f} n_tok={ref_tf['n_tokens']} ({ref_gen['gen_sec']:.1f}s)",
        flush=True,
    )

    # 2. Self-sampled calibration traces (no gold answers used)
    cal_prompts, cal_gids = [], []
    for i, ex in enumerate(ds_train):
        p = format_prompt(tokenizer, ex["question"], args.model)
        cal_prompts.extend([p, p])
        cal_gids.extend([i, i])
    torch.manual_seed(42)
    _, _, cal_full_ids, cal_plens = generate_batch(
        model, tokenizer, cal_prompts, max_new_tokens=256, batch_size=args.batch_size, do_sample=True, temperature=0.8
    )

    stats_dir = "/tmp/final_cal_stats"
    collect_all_stats(model, cal_full_ids, cal_plens, cal_gids, stats_dir)

    orig_weights = {n: m.weight.data.detach().cpu().clone() for n, m in get_quantizable_linears(model)}
    out = {"model": args.model, "gpu": gpu_name, "dtype": str(dtype), "n_eval": args.n_eval, "ref": {"gen": ref_gen, "tf": ref_tf}, "results": {}}

    for fmt in args.fmts.split(","):
        out["results"][fmt] = {}
        print(f"\n==================== FORMAT: {fmt.upper()} ====================", flush=True)
        if args.subset == "core":
            specs = [
                ("mse",         dict(kind="block", mode="mse")),
                ("diag_fisher", dict(kind="block", mode="diag_fisher")),
                ("gptq_d01",    dict(kind="pipeline", squid=False, fb="gptq", mu=0.01)),
                ("gptq_d15",    dict(kind="pipeline", squid=False, fb="gptq", mu=0.15)),
                ("mimo_band",   dict(kind="pipeline", squid=False, fb="mimo", mu=0.15)),
                ("squid_mimo",  dict(kind="pipeline", squid=True,  fb="mimo", mu=0.15, lam=0.15, alpha_sq=0.15, beta=1.22)),
            ]
        else:
            specs = [
                ("rtn",         dict(kind="block", mode=("rtn" if fmt == "int3" else "max"))),
                ("mse",         dict(kind="block", mode="mse")),
                ("diag_fisher", dict(kind="block", mode="diag_fisher")),
                ("gptq_d01",    dict(kind="pipeline", squid=False, fb="gptq", mu=0.01)),
                ("gptq_d15",    dict(kind="pipeline", squid=False, fb="gptq", mu=0.15)),
                ("squid_only",  dict(kind="pipeline", squid=True,  fb="none", lam=0.15, alpha_sq=0.15, beta=1.22)),
                ("mimo_band",   dict(kind="pipeline", squid=False, fb="mimo", mu=0.15)),
                ("squid_gptq",  dict(kind="pipeline", squid=True,  fb="gptq", mu=0.15, lam=0.15, alpha_sq=0.15, beta=1.22)),
                ("squid_mimo",  dict(kind="pipeline", squid=True,  fb="mimo", mu=0.15, lam=0.15, alpha_sq=0.15, beta=1.22)),
            ]

        for tag, spec in specs:
            t0 = time.time()
            q_stats = apply_method(model, orig_weights, fmt, spec, stats_dir)
            q_sec = time.time() - t0
            tf = compute_ref_logits_and_metrics(model, None, None, ref_cache=ref_cache)
            gen, _, _ = eval_gsm8k_generation(
                model, tokenizer, eval_prompts, eval_golds, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size
            )
            print(
                f"[{fmt}_{tag:12s}] acc={gen['accuracy']:.3f} ({gen['correct']:2d}/{gen['total']}) "
                f"close={gen['closure_rate']:.3f} loop={gen['loop_rate']:.3f} len={gen['mean_len']:5.1f} | "
                f"KL={tf['mean_kl']:.4f} | forkKL={tf['fork_kl']:.4f} | p95={tf['fork_kl_p95']:.4f} | "
                f"tailNLL={tf['tail_nll']:.4f} | forkTop1={tf['top1_agree_fork']:.3f} | "
                f"wMSE={q_stats['rel_w_mse']:.5f} | actMSE={q_stats['rel_act_mse']:.5f} | "
                f"sqRel={q_stats['max_squid_rel']:.3f} | qSec={q_sec:.1f}s",
                flush=True,
            )
            out["results"][fmt][tag] = {"gen": gen, "tf": tf, "q_stats": q_stats, "q_sec": q_sec}

    print("\n=== JSON_RESULTS_START ===")
    print(json.dumps(out))
    print("=== JSON_RESULTS_END ===", flush=True)


if __name__ == "__main__":
    main()
