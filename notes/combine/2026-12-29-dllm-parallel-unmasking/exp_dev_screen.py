import json
import os
import re
import time
import math
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask
import rocm_opt

OUT_DIR = r"C:\Users\Het\.gemini\antigravity\scratch\dllm-parallel-unmasking"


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


def compute_lecam_overlap_gpu(topv: torch.Tensor, topi: torch.Tensor) -> torch.Tensor:
    """
    Vectorized Le Cam phase-swap overlap O_ij = sum_v min(p_i(v), p_j(v)) over top-K + residual tail.
    topv: (M, K) float, topi: (M, K) long. Returns (M, M) float in [0, 1].
    """
    eq = (topi[:, None, :, None] == topi[None, :, None, :])
    minv = torch.minimum(topv[:, None, :, None], topv[None, :, None, :])
    ov = (eq * minv).sum(dim=(-1, -2))
    tail = (1.0 - topv.sum(dim=-1)).clamp_min(0.0)
    ov = ov + torch.minimum(tail[:, None], tail[None, :])
    return ov.clamp(0.0, 1.0)


def select_tokens_step(
    rem_pos: np.ndarray,        # (M,) int positions in [0, block_size)
    conf: np.ndarray,           # (M,) float p1
    margin: np.ndarray,         # (M,) float p1 - p2
    ent: np.ndarray,            # (M,) float H
    delta_H: np.ndarray,        # (M,) float H_t - H_{t-1}
    cos_mat: np.ndarray | None, # (M, M) float
    ov_mat: np.ndarray | None,  # (M, M) float Le Cam overlap
    fixed_mask: np.ndarray,     # (block_size,) bool
    method: str,
    cfg: dict,
) -> np.ndarray:
    """
    Returns array of local indices in [0, M) to commit at this step.
    Always returns at least 1 index.
    """
    M = len(rem_pos)
    if M == 1:
        return np.array([0], dtype=np.int64)

    if method == "conf_thresh":
        tau = cfg["tau"]
        chosen = np.where(conf >= tau)[0]
        if len(chosen) == 0:
            chosen = np.array([int(np.argmax(conf))], dtype=np.int64)
        return chosen

    elif method == "margin_thresh":
        tau = cfg["tau"]
        chosen = np.where(margin >= tau)[0]
        if len(chosen) == 0:
            chosen = np.array([int(np.argmax(margin))], dtype=np.int64)
        return chosen

    elif method == "naive_spacing":
        tau = cfg["tau"]
        radius = cfg["radius"]
        c_hi = cfg.get("c_hi", 0.85)
        order = np.argsort(-conf)
        chosen = []
        for idx in order:
            if conf[idx] < tau:
                break
            if conf[idx] >= c_hi:
                chosen.append(int(idx))
                continue
            # Check spacing against already-chosen moderate tokens (or all chosen if strict)
            ok = True
            for j in chosen:
                if abs(int(rem_pos[idx]) - int(rem_pos[j])) <= radius:
                    # If j is high-conf, does it still block? Test both: strict_all vs mod_only
                    if cfg.get("block_from_all", True) or conf[j] < c_hi:
                        ok = False
                        break
            if ok:
                chosen.append(int(idx))
        if not chosen:
            chosen = [int(np.argmax(conf))]
        return np.array(chosen, dtype=np.int64)

    elif method == "cos_nms":
        tau = cfg["tau"]
        radius = cfg.get("radius", 8)
        cos_th = cfg.get("cos_th", 0.78)
        c_hi = cfg.get("c_hi", 0.85)
        order = np.argsort(-conf)
        chosen = []
        for idx in order:
            if conf[idx] < tau:
                break
            if conf[idx] >= c_hi:
                chosen.append(int(idx))
                continue
            ok = True
            for j in chosen:
                d = abs(int(rem_pos[idx]) - int(rem_pos[j]))
                if d <= radius and cos_mat[idx, j] >= cos_th:
                    ok = False
                    break
            if ok:
                chosen.append(int(idx))
        if not chosen:
            chosen = [int(np.argmax(conf))]
        return np.array(chosen, dtype=np.int64)

    elif method in ("dobrushin", "dob_lecam", "dob_resbp", "dob_lecam_resbp", "dob_screened"):
        # Dobrushin Margin-Stability Certificate:
        # For every i in S: sum_{j in S\{i}} (1 - c_j) * M_ij <= eta * (gamma_i_eff / 2)
        xi = cfg.get("xi", 4.0)
        eta = cfg.get("eta", 0.60)
        gamma_min = cfg.get("gamma_min", 0.10)
        c_min = cfg.get("c_min", 0.20)
        beta_lc = cfg.get("beta_lc", 0.0)
        kappa_dh = cfg.get("kappa_dh", 0.0)
        beta_wall = cfg.get("beta_wall", 0.0)

        dist = np.abs(rem_pos[:, None] - rem_pos[None, :]).astype(np.float32)
        if beta_wall > 0.0:
            # Count intervening fixed positions via prefix sum
            csum = np.concatenate([[0], np.cumsum(fixed_mask.astype(np.int32))])
            lo = np.minimum(rem_pos[:, None], rem_pos[None, :])
            hi = np.maximum(rem_pos[:, None], rem_pos[None, :])
            n_fix = np.maximum(0, csum[hi] - csum[lo + 1]).astype(np.float32)
            eff_dist = dist + beta_wall * n_fix
        else:
            eff_dist = dist

        K = np.exp(-eff_dist / xi)
        np.fill_diagonal(K, 0.0)
        if beta_lc > 0.0 and ov_mat is not None:
            K = K * (1.0 + beta_lc * ov_mat)

        emit = 1.0 - conf  # (M,)
        # Effective receiver armor: gamma_i / 2, optionally attenuated by positive entropy drift [delta_H]_+
        if kappa_dh > 0.0:
            dh_pos = np.maximum(0.0, delta_H)
            gamma_eff = margin * np.exp(-kappa_dh * dh_pos)
        else:
            gamma_eff = margin
        cap = 0.5 * eta * gamma_eff  # max tolerable incoming TV perturbation per site

        # Order by descending effective margin (or confidence)
        order = np.argsort(-gamma_eff)
        chosen = []
        loads = np.zeros(M, dtype=np.float32)  # current incoming load on every node from chosen

        for idx in order:
            idx = int(idx)
            if conf[idx] < c_min or gamma_eff[idx] < gamma_min:
                continue
            if not chosen:
                chosen.append(idx)
                loads += emit[idx] * K[:, idx]
                continue
            # Check incoming safety for idx
            if loads[idx] > cap[idx]:
                continue
            # Check outgoing safety for all already-chosen i in S
            inc_on_S = emit[idx] * K[chosen, idx]
            if np.all(loads[chosen] + inc_on_S <= cap[chosen] + 1e-7):
                chosen.append(idx)
                loads += emit[idx] * K[:, idx]

        if not chosen:
            chosen = [int(np.argmax(gamma_eff))]
        return np.array(chosen, dtype=np.int64)

    elif method == "gibbs_dp":
        # Exact 1D Banded Gibbs/Strauss Transfer-Matrix MAP (R=8, 2^8=256 states)
        # Maximizes sum_{i in S} u_i - sum_{0 < j-i <= R} phi_{ij}
        R = cfg.get("R", 8)
        tau = cfg.get("tau", 0.30)
        beta = cfg.get("beta", 3.5)
        xi = cfg.get("xi", 4.0)
        beta_lc = cfg.get("beta_lc", 1.5)
        kappa_dh = cfg.get("kappa_dh", 0.0)
        c_hi = cfg.get("c_hi", 0.85)

        # Build dense block-length array of utilities & pairwise penalties
        L_blk = len(fixed_mask)
        u_dense = np.full(L_blk, -1e9, dtype=np.float32)
        pos_to_m = {}
        logit_tau = math.log(tau / (1.0 - tau))
        for m_i, p in enumerate(rem_pos):
            p = int(p)
            pos_to_m[p] = m_i
            c_clamped = float(np.clip(conf[m_i], 1e-5, 1.0 - 1e-5))
            u_val = math.log(c_clamped / (1.0 - c_clamped)) - logit_tau
            if kappa_dh > 0.0:
                u_val -= kappa_dh * max(0.0, float(delta_H[m_i]))
            u_dense[p] = u_val

        # Precompute phi[p, d] = penalty between position p and position p - d (for d=1..R)
        phi = np.zeros((L_blk, R), dtype=np.float32)
        for m_i, p in enumerate(rem_pos):
            p = int(p)
            for d in range(1, R + 1):
                q = p - d
                if q in pos_to_m:
                    m_j = pos_to_m[q]
                    # Dobrushin-symmetrized vulnerability * spatial decay * (1 + Le Cam overlap)
                    # Vanishes cleanly when both are frozen (c >= c_hi)
                    e_i = max(0.0, 1.0 - float(conf[m_i]))
                    e_j = max(0.0, 1.0 - float(conf[m_j]))
                    g_i = max(float(margin[m_i]), 0.05)
                    g_j = max(float(margin[m_j]), 0.05)
                    # If both >= c_hi, zero penalty
                    if conf[m_i] >= c_hi and conf[m_j] >= c_hi:
                        pen = 0.0
                    else:
                        ov = float(ov_mat[m_i, m_j]) if ov_mat is not None else 0.0
                        k_ij = math.exp(-d / xi) * (1.0 + beta_lc * ov)
                        # Bidirectional Dobrushin hazard: (e_j/g_i + e_i/g_j) * k_ij
                        pen = beta * k_ij * (e_j / g_i + e_i / g_j)
                    phi[p, d - 1] = pen

        # Vectorized DP over 2^R = 256 states
        n_states = 1 << R
        mask_mod = n_states - 1
        states = np.arange(n_states, dtype=np.int32)
        bits = np.stack([(states >> d) & 1 for d in range(R)], axis=1).astype(np.float32)  # (256, R)
        next_m0 = (states << 1) & mask_mod
        next_m1 = ((states << 1) | 1) & mask_mod

        dp = np.full(n_states, -1e18, dtype=np.float32)
        dp[0] = 0.0
        back_state = np.zeros((L_blk, n_states), dtype=np.int16)
        back_act = np.zeros((L_blk, n_states), dtype=np.int8)

        for p in range(L_blk):
            new_dp = np.full(n_states, -1e18, dtype=np.float32)
            # Option 0: skip p -> m0 has even indices; each m0 has 2 predecessors: (m0>>1) and (m0>>1)|(1<<(R-1))
            half = n_states >> 1
            pred_a = np.arange(half, dtype=np.int32)
            pred_b = pred_a | half
            even_states = pred_a << 1
            va = dp[pred_a]
            vb = dp[pred_b]
            take_b = vb > va
            new_dp[even_states] = np.where(take_b, vb, va)
            back_state[p, even_states] = np.where(take_b, pred_b, pred_a)
            back_act[p, even_states] = 0

            # Option 1: commit p (only if p in rem_pos and u_dense[p] > 0)
            if u_dense[p] > 0.0:
                odd_states = even_states | 1
                pen_all = bits @ phi[p]  # (256,)
                va1 = dp[pred_a] + u_dense[p] - pen_all[pred_a]
                vb1 = dp[pred_b] + u_dense[p] - pen_all[pred_b]
                take_b1 = vb1 > va1
                new_dp[odd_states] = np.where(take_b1, vb1, va1)
                back_state[p, odd_states] = np.where(take_b1, pred_b, pred_a)
                back_act[p, odd_states] = 1

            dp = new_dp

        cur = int(np.argmax(dp))
        chosen_pos = []
        for p in range(L_blk - 1, -1, -1):
            if back_act[p, cur] == 1:
                chosen_pos.append(p)
            cur = int(back_state[p, cur])
        if not chosen_pos:
            return np.array([int(np.argmax(conf))], dtype=np.int64)
        return np.array([pos_to_m[p] for p in reversed(chosen_pos)], dtype=np.int64)

    else:
        raise ValueError(f"Unknown method: {method}")


def run_unit_checks():
    # 1. Vectorized Le Cam overlap == exact dictionary Le Cam overlap
    torch.manual_seed(0)
    logits = torch.randn(8, 200, device="cuda")
    probs = F.softmax(logits, dim=-1)
    topv, topi = torch.topk(probs, k=16, dim=-1)
    ov_gpu = compute_lecam_overlap_gpu(topv, topi).cpu().numpy()
    assert np.allclose(np.diag(ov_gpu), 1.0, atol=1e-5), "Identity Le Cam overlap must be 1.0"
    for i in range(8):
        for j in range(8):
            da = {int(k): float(v) for k, v in zip(topi[i].cpu(), topv[i].cpu())}
            db = {int(k): float(v) for k, v in zip(topi[j].cpu(), topv[j].cpu())}
            ta = max(0.0, 1.0 - sum(da.values()))
            tb = max(0.0, 1.0 - sum(db.values()))
            exact = min(ta, tb) + sum(min(da.get(k, 0.0), db.get(k, 0.0)) for k in set(da) | set(db))
            assert abs(ov_gpu[i, j] - exact) < 1e-5, f"Le Cam mismatch {ov_gpu[i,j]} vs {exact}"

    # 2. Dobrushin constraint check + single-item identity check
    rem_pos = np.array([0, 1, 2, 3, 12, 13, 25], dtype=np.int64)
    conf = np.array([0.55, 0.54, 0.52, 0.92, 0.60, 0.58, 0.62], dtype=np.float32)
    margin = np.array([0.25, 0.22, 0.20, 0.88, 0.35, 0.30, 0.40], dtype=np.float32)
    ent = np.zeros_like(conf)
    dH = np.zeros_like(conf)
    fixed = np.zeros(32, dtype=bool)
    ov_id = np.eye(len(rem_pos), dtype=np.float32)
    chosen = select_tokens_step(rem_pos, conf, margin, ent, dH, None, ov_id, fixed, "dobrushin", {"xi": 4.0, "eta": 0.60, "gamma_min": 0.10, "c_min": 0.20})
    # Verify Dobrushin constraint holds strictly on returned batch!
    if len(chosen) > 1:
        for i in chosen:
            load = sum((1.0 - conf[j]) * math.exp(-abs(int(rem_pos[i]) - int(rem_pos[j])) / 4.0) for j in chosen if j != i)
            assert load <= 0.5 * 0.60 * margin[i] + 1e-5, f"Dobrushin violated: {load} > {0.3*margin[i]}"

    # 3. Gibbs DP matches brute-force over all 2^10 subsets on L=10
    rng = np.random.default_rng(42)
    L_test = 10
    rem_p = np.arange(L_test, dtype=np.int64)
    c_t = rng.uniform(0.25, 0.90, size=L_test).astype(np.float32)
    m_t = (c_t * rng.uniform(0.4, 0.9, size=L_test)).astype(np.float32)
    ov_t = rng.uniform(0.0, 0.5, size=(L_test, L_test)).astype(np.float32)
    ov_t = 0.5 * (ov_t + ov_t.T)
    np.fill_diagonal(ov_t, 1.0)
    cfg_dp = {"R": 8, "tau": 0.30, "beta": 2.0, "xi": 4.0, "beta_lc": 1.0, "c_hi": 0.85}
    dp_sel = set(select_tokens_step(rem_p, c_t, m_t, np.zeros(L_test), np.zeros(L_test), None, ov_t, np.zeros(L_test, dtype=bool), "gibbs_dp", cfg_dp).tolist())

    # Brute force
    logit_tau = math.log(0.30 / 0.70)
    u = [math.log(float(c) / (1.0 - float(c))) - logit_tau for c in c_t]
    best_val, best_set = -1e18, set()
    for mask in range(1, 1 << L_test):
        s_idx = [i for i in range(L_test) if (mask >> i) & 1]
        val = sum(u[i] for i in s_idx)
        for a_i in range(len(s_idx)):
            for b_i in range(a_i + 1, len(s_idx)):
                i, j = s_idx[a_i], s_idx[b_i]
                d = j - i
                if d <= 8 and not (c_t[i] >= 0.85 and c_t[j] >= 0.85):
                    k_ij = math.exp(-d / 4.0) * (1.0 + 1.0 * float(ov_t[i, j]))
                    val -= 2.0 * k_ij * ((1.0 - float(c_t[j])) / max(float(m_t[i]), 0.05) + (1.0 - float(c_t[i])) / max(float(m_t[j]), 0.05))
        if val > best_val:
            best_val = val
            best_set = set(s_idx)
    assert dp_sel == best_set, f"Gibbs DP {dp_sel} != brute-force {best_set}"
    print("ALL UNIT & SANITY CHECKS PASSED (Le Cam exact, Dobrushin certified, Gibbs DP == brute-force)!", flush=True)


@torch.no_grad()
def evaluate_method(model, encoded_prompts, golds, tokenizer, method: str, cfg: dict, max_new_tokens=192, block_size=64, batch_chunk=16):
    device = model.device
    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    need_cos = (method == "cos_nms")
    need_ov = (method in ("dob_lecam", "dob_lecam_resbp", "gibbs_dp") and cfg.get("beta_lc", 0.0) > 0.0)
    need_dh = (cfg.get("kappa_dh", 0.0) > 0.0)

    all_outs = []
    total_elapsed = 0.0
    aux_time = 0.0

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
        step_ks = [[] for _ in range(B)]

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

                t_aux0 = time.perf_counter()
                for idx_sub, i in enumerate(active):
                    nfe_per_sample[i] += 1
                    s, e = b_starts[i], b_ends[i]
                    rel_s, rel_e = s - s_min, e - s_min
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

                    if need_dh:
                        ent_full = -(rem_probs * rem_probs.clamp_min(1e-12).log()).sum(dim=-1).cpu().numpy()
                        rem_np = rem.cpu().numpy()
                        if prev_ent_blk[i] is None:
                            dH_np = np.zeros(len(rem_np), dtype=np.float32)
                        else:
                            dH_np = ent_full - prev_ent_blk[i][rem_np]
                        cur_ent_blk = np.zeros(block_size, dtype=np.float32)
                        cur_ent_blk[rem_np] = ent_full
                        prev_ent_blk[i] = cur_ent_blk
                    else:
                        ent_full = np.zeros(rem.numel(), dtype=np.float32)
                        dH_np = np.zeros(rem.numel(), dtype=np.float32)
                        rem_np = rem.cpu().numpy()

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
                aux_time += time.perf_counter() - t_aux0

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
                "nfe": nfe_per_sample[i],
                "avg_k": sum(step_ks[i]) / max(1, len(step_ks[i])),
                "rep4": ngram_repeat_rate(toks, 4),
            })

    correct = sum(numeric_match(extract_pred_number(o["text"]), g) for o, g in zip(all_outs, golds))
    avg_nfe = sum(o["nfe"] for o in all_outs) / len(all_outs)
    avg_k = sum(o["avg_k"] for o in all_outs) / len(all_outs)
    avg_rep4 = sum(o["rep4"] for o in all_outs) / len(all_outs)
    return {
        "correct": correct, "n": len(golds), "acc": correct / len(golds),
        "avg_nfe": round(avg_nfe, 2), "speedup": round(max_new_tokens / avg_nfe, 2),
        "avg_k": round(avg_k, 2), "rep4": round(avg_rep4, 4),
        "elapsed_s": round(total_elapsed, 2), "aux_s": round(aux_time, 2),
    }


def main():
    run_unit_checks()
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

    # Focused, budget-matched dev sweep around the 4x-6x collapse cliff (nfe ~ 28..50)
    arms = [
        # Repro anchor + cheap baselines
        ("conf_0.35",        "conf_thresh",     {"tau": 0.35}),
        ("margin_0.25",      "margin_thresh",   {"tau": 0.25}),
        ("margin_0.18",      "margin_thresh",   {"tau": 0.18}),
        ("space_r4_t25",     "naive_spacing",   {"tau": 0.25, "radius": 4, "c_hi": 0.85, "block_from_all": False}),
        ("space_r6_t25",     "naive_spacing",   {"tau": 0.25, "radius": 6, "c_hi": 0.85, "block_from_all": False}),
        ("cos_nms_t25",      "cos_nms",         {"tau": 0.25, "radius": 8, "cos_th": 0.78, "c_hi": 0.85}),
        # Cross-field mechanisms
        ("dob_eta0.50",      "dobrushin",       {"xi": 4.0, "eta": 0.50, "gamma_min": 0.12, "c_min": 0.25}),
        ("dob_eta0.80",      "dobrushin",       {"xi": 4.0, "eta": 0.80, "gamma_min": 0.10, "c_min": 0.20}),
        ("dob_eta1.10",      "dobrushin",       {"xi": 4.0, "eta": 1.10, "gamma_min": 0.08, "c_min": 0.18}),
        ("dob_lecam_0.80",   "dob_lecam",       {"xi": 4.0, "eta": 0.80, "beta_lc": 1.5, "gamma_min": 0.10, "c_min": 0.20}),
        ("dob_lecam_1.20",   "dob_lecam",       {"xi": 4.0, "eta": 1.20, "beta_lc": 1.5, "gamma_min": 0.08, "c_min": 0.18}),
        ("dob_resbp_0.80",   "dob_resbp",       {"xi": 4.0, "eta": 0.80, "kappa_dh": 1.0, "gamma_min": 0.10, "c_min": 0.20}),
        ("dob_lc_rbp_1.0",   "dob_lecam_resbp", {"xi": 4.0, "eta": 1.00, "beta_lc": 1.5, "kappa_dh": 1.0, "gamma_min": 0.08, "c_min": 0.18}),
        ("gibbs_dp_b1.5",    "gibbs_dp",        {"R": 8, "tau": 0.28, "beta": 1.5, "xi": 4.0, "beta_lc": 1.5, "c_hi": 0.85}),
        ("gibbs_dp_b2.5",    "gibbs_dp",        {"R": 8, "tau": 0.25, "beta": 2.5, "xi": 4.0, "beta_lc": 1.5, "c_hi": 0.85}),
    ]

    print(f"\n=== 32-SAMPLE GSM8K DEV SCREEN (192 tok, blk=64) ===", flush=True)
    print(f"{'Arm':18s} | {'Acc':>11s} | {'NFE':>6s} | {'Spd':>5s} | {'AvgK':>5s} | {'Rep4':>6s} | {'Time(aux)':>11s}", flush=True)
    print("-" * 82, flush=True)
    results = {}
    for name, method, cfg in arms:
        r = evaluate_method(model, encoded, golds, tokenizer, method, cfg)
        results[name] = {"method": method, "cfg": cfg, **r}
        print(
            f"{name:18s} | {r['correct']:2d}/32 ({100*r['acc']:4.1f}%) | {r['avg_nfe']:6.1f} | {r['speedup']:4.2f}x | {r['avg_k']:5.2f} | {r['rep4']:6.3f} | {r['elapsed_s']:5.1f}s({r['aux_s']:3.1f}s)",
            flush=True,
        )

    with open(os.path.join(OUT_DIR, "exp_dev_screen.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved exp_dev_screen.json", flush=True)


if __name__ == "__main__":
    main()
