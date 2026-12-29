"""
Established training-free baselines for causal streaming KV-cache compression
under the exact entry-budget framework of arXiv:2612.33628.
"""

import heapq
import math
import time
from typing import Callable, Dict, List, Optional, Tuple

import numba
import numpy as np
import torch
import torch.nn.functional as F

from kv_harness import (
    BlockContext,
    CompressedBlock,
    StreamingKVRunner,
    build_retrieval_suite,
    identity_compressor,
    kl_and_agree,
    load_model_and_info,
    load_wikitext_passages,
)


# ---------------------------------------------------------------------------
# Helpers for write-time statistics & global budget allocation
# ---------------------------------------------------------------------------

def compute_write_time_read_scores(ctx: BlockContext, mode: str = "paper_s_max") -> torch.Tensor:
    """
    Compute per-(head, token) importance score matrix of shape [H_total, n]
    strictly from causal lookahead history.
    Modes:
      - 'h2o': sum of attention from all causal queries in [b, b+1], max over Q-group
      - 'snapkv': mean attention from lookahead chunk b+1 (64 queries), max-pooled k=5, max over Q-group
      - 'paper_s_max': paper Eq. (4) s_{r,q,t} = max_{m in Q(r)} alpha_{q,t}^m ||W_O^m v_t|| / ||h_q||,
                       taking max over lookahead queries q in chunk b+1 (distances >= 1..127, out-of-local)
      - 'paper_s_far': same as paper_s_max, but only over queries with distance q - t >= 16
      - 'paper_s_sum': sum of s_{r,q,t} over lookahead chunk b+1
    """
    L, H_kv, g, n = ctx.num_layers, ctx.num_kv_heads, ctx.num_q_heads // ctx.num_kv_heads, ctx.n
    H = L * H_kv
    scores = torch.zeros((H, n), dtype=torch.float32)

    for l in range(L):
        # attn_block[l]: [H_q, 2n, n]
        attn = ctx.attn_block[l]
        if mode == "h2o":
            # Sum over all causal queries in [0..2n), mean or max over Q heads in group
            # Wait: normalize by number of causal queries seeing token t? Standard H2O uses raw sum.
            a_sum = attn.sum(dim=1)  # [H_q, n]
            a_kv = a_sum.view(H_kv, g, n).mean(dim=1)  # [H_kv, n]
            scores[l * H_kv : (l + 1) * H_kv] = a_kv
        elif mode == "snapkv":
            # Observation window = lookahead chunk b+1 (last 64 queries, or last 32 queries)
            a_obs = attn[:, n:, :].mean(dim=1)  # [H_q, n]
            # Local max-pool kernel=5 (SnapKV)
            a_pool = F.max_pool1d(a_obs.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
            a_kv = a_pool.view(H_kv, g, n).mean(dim=1)
            scores[l * H_kv : (l + 1) * H_kv] = a_kv
        elif mode in ("paper_s_max", "paper_s_far", "paper_s_sum"):
            # ||W_O^m v_t|| for each m in [0..H_q), t in [0..n)
            # wo_grams[l]: [H_q, d, d], v[l]: [H_kv, n, d]
            G = ctx.model_info["wo_grams"][l]  # [H_q, d, d]
            v_rep = ctx.v[l].repeat_interleave(g, dim=0)  # [H_q, n, d]
            # ||W_O^m v_t|| = sqrt(v^T G v)
            wv_sq = torch.einsum("mnd,mde,mne->mn", v_rep, G, v_rep).clamp_min(1e-12)
            wv_norm = torch.sqrt(wv_sq)  # [H_q, n]
            h_q_norm = ctx.h_norm_win[l].clamp_min(1e-6)  # [2n]
            # s_{m, q, t} = attn[m, q, t] * wv_norm[m, t] / h_q_norm[q]
            s_mqt = attn * (wv_norm.unsqueeze(1) / h_q_norm.view(1, 2 * n, 1))  # [H_q, 2n, n]
            # max over Q heads sharing each KV head -> [H_kv, 2n, n]
            s_rqt = s_mqt.view(H_kv, g, 2 * n, n).max(dim=1).values
            if mode == "paper_s_max":
                # Queries in lookahead chunk b+1 (q in [n, 2n))
                sc = s_rqt[:, n:, :].max(dim=1).values
            elif mode == "paper_s_far":
                # Only queries with q - t >= 16
                q_idx = torch.arange(2 * n).unsqueeze(1)
                t_idx = torch.arange(n).unsqueeze(0)
                mask = (q_idx - t_idx) >= 16
                sc = (s_rqt * mask.unsqueeze(0).float()).max(dim=1).values
            else:
                sc = s_rqt[:, n:, :].sum(dim=1)
            scores[l * H_kv : (l + 1) * H_kv] = sc
        else:
            raise ValueError(mode)
    return scores


def select_global_topk_indices(scores: torch.Tensor, K_total: int, min_per_head: int = 1,
                               max_per_head: Optional[int] = None) -> List[List[int]]:
    """
    Pick exactly `K_total` (head, token) indices with highest scores globally,
    respecting `min_per_head` and `max_per_head` per head.
    """
    H, n = scores.shape
    if max_per_head is None:
        max_per_head = n
    assert H * min_per_head <= K_total <= H * max_per_head
    sc_np = scores.numpy().copy()
    selected = [[] for _ in range(H)]
    # Step 1: guarantee min_per_head highest per head
    if min_per_head > 0:
        for r in range(H):
            top_r = np.argpartition(-sc_np[r], min_per_head - 1)[:min_per_head]
            for t in top_r:
                selected[r].append(int(t))
                sc_np[r, t] = -1e30
    rem = K_total - H * min_per_head
    if rem > 0:
        # Mask out heads already at max_per_head
        if max_per_head < n:
            # Sort each head's remaining and only allow up to (max_per_head - min_per_head)
            cap = max_per_head - min_per_head
            for r in range(H):
                if cap <= 0:
                    sc_np[r, :] = -1e30
                else:
                    # Keep only top `cap` entries of head r eligible
                    idx_order = np.argsort(-sc_np[r])
                    sc_np[r, idx_order[cap:]] = -1e30
        flat = sc_np.reshape(-1)
        if rem < flat.size:
            top_flat = np.argpartition(-flat, rem - 1)[:rem]
        else:
            top_flat = np.arange(flat.size)
        for idx in top_flat:
            r, t = divmod(int(idx), n)
            selected[r].append(t)
    for r in range(H):
        selected[r].sort()
    return selected


# ---------------------------------------------------------------------------
# Baseline 1, 2, 3: Pure Eviction (Uniform & Global Budget)
# ---------------------------------------------------------------------------

def make_eviction_compressor(score_mode: str, global_budget: bool = True) -> Callable[[BlockContext], CompressedBlock]:
    def compress(ctx: BlockContext) -> CompressedBlock:
        scores = compute_write_time_read_scores(ctx, mode=score_mode)
        H, n = scores.shape
        if global_budget:
            chosen = select_global_topk_indices(scores, ctx.budget, min_per_head=1, max_per_head=n)
        else:
            per_h = ctx.budget // H
            chosen = [sorted(torch.topk(scores[r], per_h).indices.tolist()) for r in range(H)]
        k_t = [[None] * ctx.num_kv_heads for _ in range(ctx.num_layers)]
        v_t = [[None] * ctx.num_kv_heads for _ in range(ctx.num_layers)]
        b_t = [[None] * ctx.num_kv_heads for _ in range(ctx.num_layers)]
        for l in range(ctx.num_layers):
            for kh in range(ctx.num_kv_heads):
                r = l * ctx.num_kv_heads + kh
                idx = chosen[r]
                k_t[l][kh] = ctx.k_post[l][kh, idx]
                v_t[l][kh] = ctx.v[l][kh, idx]
                b_t[l][kh] = torch.zeros((len(idx),), dtype=torch.float32)
        return CompressedBlock(k_t, v_t, b_t)
    return compress


# ---------------------------------------------------------------------------
# Fast agglomerative conflict/distance clustering for one head
# ---------------------------------------------------------------------------

@numba.njit
def _agglom_numba(W: np.ndarray):
    m = W.shape[0]
    if m <= 1:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    sz_max = 2 * m - 1
    C = np.full((sz_max, sz_max), np.inf, dtype=np.float64)
    for i in range(m):
        for j in range(m):
            if i != j:
                C[i, j] = W[i, j]
    active = np.zeros(sz_max, dtype=np.bool_)
    for i in range(m):
        active[i] = True

    costs = np.empty(m - 1, dtype=np.float64)
    as_arr = np.empty(m - 1, dtype=np.int64)
    bs_arr = np.empty(m - 1, dtype=np.int64)
    running_max = 0.0

    for step in range(m - 1):
        sz = m + step
        best_c = np.inf
        best_a = 0
        best_b = 1
        for i in range(sz):
            if not active[i]:
                continue
            for j in range(i + 1, sz):
                if active[j] and C[i, j] < best_c:
                    best_c = C[i, j]
                    best_a = i
                    best_b = j
        if best_c > running_max:
            running_max = best_c
        costs[step] = running_max
        as_arr[step] = best_a
        bs_arr[step] = best_b
        new_id = sz
        for k in range(sz):
            if active[k] and k != best_a and k != best_b:
                val = C[best_a, k] + C[best_b, k]
                C[new_id, k] = val
                C[k, new_id] = val
        active[best_a] = False
        active[best_b] = False
        active[new_id] = True
    return costs, as_arr, bs_arr


def agglomerative_joins_for_head(W: np.ndarray) -> List[Tuple[float, int, int]]:
    """Fast Numba-compiled agglomerative clustering returning (monotone_cost, a, b)."""
    costs, as_arr, bs_arr = _agglom_numba(np.ascontiguousarray(W, dtype=np.float64))
    return [(float(costs[i]), int(as_arr[i]), int(bs_arr[i])) for i in range(len(costs))]


def materialize_clusters(m: int, joins: List[Tuple[float, int, int]], n_joins: int) -> List[List[int]]:
    """Apply the first `n_joins` joins out of `joins` to initial singletons [0..m-1]."""
    clusters = {i: [i] for i in range(m)}
    for step in range(n_joins):
        _, a, b = joins[step]
        clusters[m + step] = clusters.pop(a) + clusters.pop(b)
    return list(clusters.values())


def fast_sq_dists(X: np.ndarray) -> np.ndarray:
    """Fast pairwise squared Euclidean distance matrix [m, m] via Gram matrix."""
    x2 = np.sum(X * X, axis=1)
    D = x2[:, None] + x2[None, :] - 2.0 * (X @ X.T)
    np.maximum(D, 0.0, out=D)
    np.fill_diagonal(D, 0.0)
    return D


def make_expected_attention_compressor(global_budget: bool = True) -> Callable[[BlockContext], CompressedBlock]:
    """
    Training-free Expected Attention baseline (Devoto, Jeblick, Jegou 2025, arXiv:2510.00636):
    Estimates expected future attention weight per token in closed form using a Gaussian
    fit (mu_q, Sigma_q) to causal window queries Q_obs:
      log E[exp(tau q^T k_t)] = tau mu_q^T k_t + 0.5 tau^2 k_t^T Sigma_q k_t
    Normalized via softmax over the block (and weighted by ||W_O v_t|| optionally? Standard EA
    uses expected softmax weight; we implement clean standard EA per KV head).
    """
    def compress(ctx: BlockContext) -> CompressedBlock:
        L, H_kv, g, n, d = ctx.num_layers, ctx.num_kv_heads, ctx.num_q_heads // ctx.num_kv_heads, ctx.n, ctx.head_dim
        H = L * H_kv
        tau = ctx.model_info["scaling"]
        scores = torch.zeros((H, n), dtype=torch.float32)
        for l in range(L):
            q_all = ctx.q_win[l]  # [H_q, 2n, d]
            for kh in range(H_kv):
                # Pool all 3 Q heads in this KV group across lookahead window: [3*2n, d]
                qs = q_all[kh * g : (kh + 1) * g].reshape(-1, d)
                mu = qs.mean(dim=0)  # [d]
                qc = qs - mu
                cov = (qc.T @ qc) / max(1, qs.shape[0] - 1)  # [d, d]
                kb = ctx.k_post[l][kh]  # [n, d]
                # Closed-form Gaussian MGF log expected exp(tau q^T k_t)
                mean_term = tau * (kb @ mu)  # [n]
                var_term = 0.5 * (tau ** 2) * ((kb @ cov) * kb).sum(dim=-1)  # [n]
                log_ea = mean_term + var_term
                ea_prob = F.softmax(log_ea, dim=0)
                scores[l * H_kv + kh] = ea_prob
        if global_budget:
            chosen = select_global_topk_indices(scores, ctx.budget, min_per_head=1, max_per_head=n)
        else:
            per_h = ctx.budget // H
            chosen = [sorted(torch.topk(scores[r], per_h).indices.tolist()) for r in range(H)]
        k_t = [[None] * H_kv for _ in range(L)]
        v_t = [[None] * H_kv for _ in range(L)]
        b_t = [[None] * H_kv for _ in range(L)]
        for l in range(L):
            for kh in range(H_kv):
                idx = chosen[l * H_kv + kh]
                k_t[l][kh] = ctx.k_post[l][kh, idx]
                v_t[l][kh] = ctx.v[l][kh, idx]
                b_t[l][kh] = torch.zeros((len(idx),), dtype=torch.float32)
        return CompressedBlock(k_t, v_t, b_t)
    return compress


def make_compactor_leverage_compressor(global_budget: bool = False) -> Callable[[BlockContext], CompressedBlock]:
    """
    Training-free Compactor-style statistical ridge-leverage baseline (Chari & Van Durme 2025):
    Scores tokens purely query-agnostically by statistical ridge-leverage of centered keys.
    """
    def compress(ctx: BlockContext) -> CompressedBlock:
        L, H_kv, n, d = ctx.num_layers, ctx.num_kv_heads, ctx.n, ctx.head_dim
        H = L * H_kv
        scores = torch.zeros((H, n), dtype=torch.float32)
        eye_d = torch.eye(d, dtype=torch.float32)
        for l in range(L):
            for kh in range(H_kv):
                kb = ctx.k_post[l][kh]
                kc = kb - kb.mean(dim=0, keepdim=True)
                lam = 0.05 * (kc.pow(2).sum() / n).clamp_min(1e-6)
                lev = torch.diagonal(kc @ torch.linalg.solve(kc.T @ kc + lam * eye_d, kc.T))
                scores[l * H_kv + kh] = lev
        if global_budget:
            chosen = select_global_topk_indices(scores, ctx.budget, min_per_head=1, max_per_head=n)
        else:
            per_h = ctx.budget // H
            chosen = [sorted(torch.topk(scores[r], per_h).indices.tolist()) for r in range(H)]
        k_t = [[None] * H_kv for _ in range(L)]
        v_t = [[None] * H_kv for _ in range(L)]
        b_t = [[None] * H_kv for _ in range(L)]
        for l in range(L):
            for kh in range(H_kv):
                idx = chosen[l * H_kv + kh]
                k_t[l][kh] = ctx.k_post[l][kh, idx]
                v_t[l][kh] = ctx.v[l][kh, idx]
                b_t[l][kh] = torch.zeros((len(idx),), dtype=torch.float32)
        return CompressedBlock(k_t, v_t, b_t)
    return compress


# ---------------------------------------------------------------------------
# Baseline 4: Pure Key-Similarity Merging (ToMe / CentroidKV style)
# ---------------------------------------------------------------------------

def make_key_merge_compressor(global_budget: bool = True, exact_frac: float = 0.0,
                              score_mode: str = "paper_s_max") -> Callable[[BlockContext], CompressedBlock]:
    """
    Merge tokens with smallest normalized post-RoPE key distance delta^K_{ij}.
    Uses uniform average inside each group and ToMe bias beta_S = log|S|.
    If exact_frac > 0, keeps exact_frac * B highest-scored tokens exact first.
    """
    def compress(ctx: BlockContext) -> CompressedBlock:
        L, H_kv, n = ctx.num_layers, ctx.num_kv_heads, ctx.n
        H = L * H_kv
        B = ctx.budget
        B_exact = int(round(exact_frac * B))
        B_groups = B - B_exact
        assert B_groups >= H

        if B_exact > 0:
            scores = compute_write_time_read_scores(ctx, mode=score_mode)
            exact_sel = select_global_topk_indices(scores, B_exact, min_per_head=0, max_per_head=n - 1)
        else:
            exact_sel = [[] for _ in range(H)]

        all_joins = []  # (cost, r, step_idx)
        head_rem = []
        head_joins = []
        total_initial_groups = 0

        for l in range(L):
            for kh in range(H_kv):
                r = l * H_kv + kh
                ex_set = set(exact_sel[r])
                rem = [t for t in range(n) if t not in ex_set]
                head_rem.append(rem)
                m = len(rem)
                total_initial_groups += m
                k_all = ctx.k_post[l][kh].numpy()  # [n, d]
                mean_k2 = float(np.mean(np.sum(k_all ** 2, axis=-1))) + 1e-12
                k_rem = k_all[rem]  # [m, d]
                dK = fast_sq_dists(k_rem) / mean_k2
                joins = agglomerative_joins_for_head(dK)
                head_joins.append(joins)
                for step_i, (cost, _, _) in enumerate(joins):
                    all_joins.append((cost, r, step_i))

        n_joins_needed = total_initial_groups - B_groups
        joins_per_head = [0] * H
        if global_budget:
            all_joins.sort(key=lambda x: x[0])
            for cost, r, step_i in all_joins[:n_joins_needed]:
                joins_per_head[r] += 1
        else:
            per_h = B // H
            for r in range(H):
                target_g = max(1, per_h - len(exact_sel[r]))
                joins_per_head[r] = max(0, len(head_rem[r]) - target_g)

        k_t = [[None] * H_kv for _ in range(L)]
        v_t = [[None] * H_kv for _ in range(L)]
        b_t = [[None] * H_kv for _ in range(L)]
        for l in range(L):
            for kh in range(H_kv):
                r = l * H_kv + kh
                ks, vs, bs = [], [], []
                for t in exact_sel[r]:
                    ks.append(ctx.k_post[l][kh, t])
                    vs.append(ctx.v[l][kh, t])
                    bs.append(0.0)
                clusters = materialize_clusters(len(head_rem[r]), head_joins[r], joins_per_head[r])
                for cl in clusters:
                    toks = [head_rem[r][i] for i in cl]
                    ks.append(ctx.k_post[l][kh, toks].mean(dim=0))
                    vs.append(ctx.v[l][kh, toks].mean(dim=0))
                    bs.append(math.log(len(toks)))
                k_t[l][kh] = torch.stack(ks, dim=0)
                v_t[l][kh] = torch.stack(vs, dim=0)
                b_t[l][kh] = torch.tensor(bs, dtype=torch.float32)
        return CompressedBlock(k_t, v_t, b_t)
    return compress


# ---------------------------------------------------------------------------
# Baseline 5: Training-Free Proxy of arXiv:2612.33628 Conflict Groups
# ---------------------------------------------------------------------------

def make_paper_proxy_compressor(
    score_mode: str = "paper_s_max",
    exact_frac: float = 0.6,
    weight_mode: str = "read",  # 'read' (paper Eq.13-14 proxy) or 'uniform' (ToMe)
    use_rho_in_conflict: bool = True,
) -> Callable[[BlockContext], CompressedBlock]:
    """
    Direct training-free adaptation of arXiv:2612.33628 Algorithm 1:
      - rho_{r,t} = observed causal write-time read score (no learned neural scorer)
      - Keep top `exact_frac * B` tokens globally as exact entries
      - Conflict w_{ij} = (rho_i * rho_j) * delta^K_{ij} * delta^V_{ij}
      - Global pooled bottom-up agglomerative clustering across all H=90 heads
      - Inside each merged group S:
          'read':    omega_t = rho_t / sum rho, k_tilde = sum omega k_hat, v_tilde = sum omega v,
                     beta_S = log(sum rho_t) - sum omega_t log(rho_t)   (paper Eq. 14 exact proxy!)
          'uniform': omega_t = 1/|S|, beta_S = log|S|
    """
    def compress(ctx: BlockContext) -> CompressedBlock:
        L, H_kv, n = ctx.num_layers, ctx.num_kv_heads, ctx.n
        H = L * H_kv
        B = ctx.budget
        B_exact = int(round(exact_frac * B))
        B_groups = B - B_exact
        assert B_groups >= H

        scores = compute_write_time_read_scores(ctx, mode=score_mode)  # [H, n]
        # Floor rho slightly to avoid exact 0 log issues
        rho_all = scores.clamp_min(1e-6).numpy()
        exact_sel = select_global_topk_indices(scores, B_exact, min_per_head=0, max_per_head=n - 1)

        all_joins = []
        head_rem = []
        head_joins = []
        total_initial_groups = 0

        for l in range(L):
            for kh in range(H_kv):
                r = l * H_kv + kh
                ex_set = set(exact_sel[r])
                rem = [t for t in range(n) if t not in ex_set]
                head_rem.append(rem)
                m = len(rem)
                total_initial_groups += m

                k_all = ctx.k_post[l][kh].numpy()
                v_all = ctx.v[l][kh].numpy()
                mean_k2 = float(np.mean(np.sum(k_all ** 2, axis=-1))) + 1e-12
                mean_v2 = float(np.mean(np.sum(v_all ** 2, axis=-1))) + 1e-12

                k_rem = k_all[rem]
                v_rem = v_all[rem]
                dK = fast_sq_dists(k_rem) / mean_k2
                dV = fast_sq_dists(v_rem) / mean_v2
                if use_rho_in_conflict:
                    rr = rho_all[r, rem]
                    W = (rr[:, None] * rr[None, :]) * dK * dV
                else:
                    W = dK * dV
                np.fill_diagonal(W, 0.0)
                joins = agglomerative_joins_for_head(W)
                head_joins.append(joins)
                for step_i, (cost, _, _) in enumerate(joins):
                    all_joins.append((cost, r, step_i))

        n_joins_needed = total_initial_groups - B_groups
        all_joins.sort(key=lambda x: x[0])
        joins_per_head = [0] * H
        for _, r, _ in all_joins[:n_joins_needed]:
            joins_per_head[r] += 1

        k_t = [[None] * H_kv for _ in range(L)]
        v_t = [[None] * H_kv for _ in range(L)]
        b_t = [[None] * H_kv for _ in range(L)]
        for l in range(L):
            for kh in range(H_kv):
                r = l * H_kv + kh
                ks, vs, bs = [], [], []
                for t in exact_sel[r]:
                    ks.append(ctx.k_post[l][kh, t])
                    vs.append(ctx.v[l][kh, t])
                    bs.append(0.0)
                clusters = materialize_clusters(len(head_rem[r]), head_joins[r], joins_per_head[r])
                for cl in clusters:
                    toks = [head_rem[r][i] for i in cl]
                    if len(toks) == 1:
                        ks.append(ctx.k_post[l][kh, toks[0]])
                        vs.append(ctx.v[l][kh, toks[0]])
                        bs.append(0.0)
                    elif weight_mode == "uniform":
                        ks.append(ctx.k_post[l][kh, toks].mean(dim=0))
                        vs.append(ctx.v[l][kh, toks].mean(dim=0))
                        bs.append(math.log(len(toks)))
                    elif weight_mode == "read":
                        rr = torch.tensor(rho_all[r, toks], dtype=torch.float32)
                        w = rr / rr.sum()
                        ks.append((w.unsqueeze(-1) * ctx.k_post[l][kh, toks]).sum(dim=0))
                        vs.append((w.unsqueeze(-1) * ctx.v[l][kh, toks]).sum(dim=0))
                        # Paper Eq. (14) bias with z = log(rho): log(sum e^z) - sum w z
                        z = torch.log(rr)
                        beta = float(torch.logsumexp(z, dim=0) - (w * z).sum())
                        bs.append(beta)
                    else:
                        raise ValueError(weight_mode)
                k_t[l][kh] = torch.stack(ks, dim=0)
                v_t[l][kh] = torch.stack(vs, dim=0)
                b_t[l][kh] = torch.tensor(bs, dtype=torch.float32)
        return CompressedBlock(k_t, v_t, b_t)
    return compress


# ---------------------------------------------------------------------------
# Reusable Val/Test Evaluator
# ---------------------------------------------------------------------------

class SplitEvaluator:
    def __init__(self, runner: StreamingKVRunner, tok, split: str,
                 n_lm_passages: int = 12, n_ret_haystacks: int = 8):
        self.runner = runner
        self.split = split
        self.lm_passages = load_wikitext_passages(tok, split, n_passages=n_lm_passages, seq_len=1028)
        self.ret_items = build_retrieval_suite(tok, split, n_haystacks=n_ret_haystacks, facts_per_haystack=4)
        print(f"[{split}] Precomputing full-cache references for {len(self.lm_passages)} LM passages "
              f"and {len(self.ret_items)} retrieval haystacks ({len(self.ret_items)*4} queries)...")
        t0 = time.perf_counter()
        self.lm_ref_logits = []
        for ids in self.lm_passages:
            res = self.runner.stream_sequence(ids, identity_compressor, rate=1, verify_budget=False)
            self.lm_ref_logits.append(res["logits"])

        self.ret_ref_probs = []
        self.ret_ref_hits = []
        self.ret_ref_logits = []
        for item in self.ret_items:
            res_h = self.runner.stream_sequence(item["hay_ids"], identity_compressor, rate=1,
                                                return_final_cache=True, verify_budget=False)
            item_probs, item_hits, item_logits = [], [], []
            for q in item["queries"]:
                ql = self.runner.run_continuation(res_h["final_cache"], q["q_ids"])[-1]
                p = F.softmax(ql, dim=-1)
                item_probs.append(float(p[q["ans_id"]]))
                item_hits.append(int(int(ql.argmax()) == q["ans_id"]))
                item_logits.append(ql)
            self.ret_ref_probs.append(item_probs)
            self.ret_ref_hits.append(item_hits)
            self.ret_ref_logits.append(item_logits)
        flat_hits = [h for sub in self.ret_ref_hits for h in sub]
        flat_probs = [p for sub in self.ret_ref_probs for p in sub]
        print(f"[{split}] Full-cache reference ready in {time.perf_counter()-t0:.1f}s | "
              f"Ret recall={100*np.mean(flat_hits):.1f}% ({sum(flat_hits)}/{len(flat_hits)}), "
              f"mean_p={np.mean(flat_probs):.3f}")

    def evaluate(self, name: str, compressor: Callable[[BlockContext], CompressedBlock], rate: int) -> Dict:
        lm_kls, lm_agrees = [], []
        comp_times, n_blocks = 0.0, 0
        for ids, ref_l in zip(self.lm_passages, self.lm_ref_logits):
            res = self.runner.stream_sequence(ids, compressor, rate=rate, verify_budget=True)
            kl, ag = kl_and_agree(ref_l, res["logits"], start_pos=256)
            lm_kls.append(kl)
            lm_agrees.append(ag)
            comp_times += res["compress_time_s"]
            n_blocks += res["num_compressed_blocks"]

        ret_hits, ret_probs, ret_kls = [], [], []
        for item, ref_ls in zip(self.ret_items, self.ret_ref_logits):
            res_h = self.runner.stream_sequence(item["hay_ids"], compressor, rate=rate,
                                                return_final_cache=True, verify_budget=True)
            comp_times += res_h["compress_time_s"]
            n_blocks += res_h["num_compressed_blocks"]
            for q, ref_ql in zip(item["queries"], ref_ls):
                ql = self.runner.run_continuation(res_h["final_cache"], q["q_ids"])[-1]
                p = F.softmax(ql, dim=-1)
                ret_hits.append(int(int(ql.argmax()) == q["ans_id"]))
                ret_probs.append(float(p[q["ans_id"]]))
                # KL on answer distribution
                lp_f = F.log_softmax(ref_ql, dim=-1)
                lp_c = F.log_softmax(ql, dim=-1)
                ret_kls.append(float((torch.exp(lp_f) * (lp_f - lp_c)).sum() * 1000.0))

        ms_per_blk = 1000.0 * comp_times / max(1, n_blocks)
        return {
            "name": name,
            "rate": rate,
            "lm_kl_mean": float(np.mean(lm_kls)),
            "lm_kl_se": float(np.std(lm_kls, ddof=1) / math.sqrt(len(lm_kls))),
            "lm_agree_mean": float(np.mean(lm_agrees)),
            "ret_recall": float(100.0 * np.mean(ret_hits)),
            "ret_prob": float(np.mean(ret_probs)),
            "ret_kl_mean": float(np.mean(ret_kls)),
            "ms_per_block": ms_per_blk,
            "per_passage_kl": lm_kls,
            "per_passage_agree": lm_agrees,
            "per_query_hit": ret_hits,
            "per_query_prob": ret_probs,
            "per_query_kl": ret_kls,
        }


def print_result(r: Dict):
    print(f"R={r['rate']:2d} | {r['name']:28s} | LM KL={r['lm_kl_mean']:6.1f}±{r['lm_kl_se']:4.1f} "
          f"| Agree={r['lm_agree_mean']:5.1f}% | RetRec={r['ret_recall']:5.1f}% "
          f"| RetP={r['ret_prob']:.3f} | RetKL={r['ret_kl_mean']:6.1f} | {r['ms_per_block']:5.1f} ms/blk")


if __name__ == "__main__":
    import json, os
    model, tok, info = load_model_and_info()
    runner = StreamingKVRunner(info)
    ev = SplitEvaluator(runner, tok, "val", n_lm_passages=10, n_ret_haystacks=8)

    methods = [
        ("h2o_evict_uniform", make_eviction_compressor("h2o", global_budget=False)),
        ("h2o_evict_global", make_eviction_compressor("h2o", global_budget=True)),
        ("snapkv_evict_global", make_eviction_compressor("snapkv", global_budget=True)),
        ("paper_s_evict_global", make_eviction_compressor("paper_s_max", global_budget=True)),
        ("expected_attn_uniform", make_expected_attention_compressor(global_budget=False)),
        ("expected_attn_global", make_expected_attention_compressor(global_budget=True)),
        ("compactor_lev_uniform", make_compactor_leverage_compressor(global_budget=False)),
        ("tome_key_merge_uniform", make_key_merge_compressor(global_budget=False, exact_frac=0.0)),
        ("paper_proxy_conflict_read", make_paper_proxy_compressor("paper_s_max", exact_frac=0.6, weight_mode="read")),
    ]

    all_res = []
    for rate in (8, 16):
        print(f"\n=== VAL BASELINES AT R={rate} ===", flush=True)
        for name, comp in methods:
            res = ev.evaluate(name, comp, rate=rate)
            print_result(res)
            all_res.append(res)
    out_path = os.path.join(os.path.dirname(__file__), "val_baselines.json")
    with open(out_path, "w") as f:
        json.dump(all_res, f, indent=2)
    print("Saved:", out_path)
