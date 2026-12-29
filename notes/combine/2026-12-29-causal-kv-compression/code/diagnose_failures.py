"""
Empirical diagnostic script on val split to MEASURE (not guess!) why established
training-free baselines fail on:
  1. Short-fact retrieval (90.6% -> 0-3%)
  2. Long-context WikiText KL (why merging hurt vs eviction; why global H2O hurt vs uniform)
"""

import math
import numpy as np
import torch
import torch.nn.functional as F

from kv_harness import (
    S_SINK, BLOCK_SIZE,
    load_model_and_info, StreamingKVRunner,
    load_wikitext_passages, build_retrieval_suite,
)

model, tok, info = load_model_and_info()
L, H_q, H_kv, d, g = info["num_layers"], info["num_q_heads"], info["num_kv_heads"], info["head_dim"], info["group_size"]
scaling = info["scaling"]

# ---------------------------------------------------------------------------
# Diagnostic 1: Full-cache attention dissection on val retrieval queries
# Which (layer, kv_head) actually read the hidden fact tokens at query time,
# and what were those tokens' write-time stats (lookahead attn, key geometry,
# value norm, uniqueness/leverage)?
# ---------------------------------------------------------------------------
print("=== DIAGNOSTIC 1: RETRIEVAL FAILURE ANATOMY (VAL) ===")
ret_val = build_retrieval_suite(tok, "val", n_haystacks=4, facts_per_haystack=4)

# Run full forward on haystack + query and inspect attention from the LAST query token (which predicts the secret word!)
head_fact_attn = np.zeros((L, H_kv))
head_fact_contrib = np.zeros((L, H_kv))
fact_write_rank_attn = []
fact_write_rank_s = []
fact_write_rank_knorm = []
fact_write_rank_vnorm = []
fact_write_rank_kdist = []
fact_write_rank_surprisal = []
fact_write_rank_leverage = []

for item in ret_val[:2]:
    hay = item["hay_ids"]
    # Run exact model once on haystack to get all K, V, Q, h_in, logits
    with torch.no_grad():
        ids_h = torch.tensor([hay], dtype=torch.long)
        pos_ids = torch.arange(len(hay)).unsqueeze(0)
        h = model.model.embed_tokens(ids_h)
        cos, sin = model.model.rotary_emb(h, pos_ids)
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
        k_all_l, v_all_l, q_all_l, hin_l = [], [], [], []
        for l in range(L):
            layer = model.model.layers[l]
            hin_l.append(h[0].clone())
            hn = layer.input_layernorm(h)
            q = layer.self_attn.q_proj(hn).view(1, -1, H_q, d).transpose(1, 2)
            k = layer.self_attn.k_proj(hn).view(1, -1, H_kv, d).transpose(1, 2)
            v = layer.self_attn.v_proj(hn).view(1, -1, H_kv, d).transpose(1, 2)
            qp, kp = apply_rotary_pos_emb(q, k, cos, sin)
            k_all_l.append(kp[0])
            v_all_l.append(v[0])
            q_all_l.append(qp[0])
            # Exact causal attention
            k_rep = kp[0].repeat_interleave(g, dim=0)
            v_rep = v[0].repeat_interleave(g, dim=0)
            scores = torch.matmul(qp[0], k_rep.transpose(-2, -1)) * scaling
            T = len(hay)
            mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
            aw = F.softmax(scores + mask, dim=-1)
            ao = torch.matmul(aw, v_rep).transpose(0, 1).contiguous().view(1, T, H_q * d)
            h = h + layer.self_attn.o_proj(ao)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        hay_logits = model.lm_head(model.model.norm(h))[0]
        # Token surprisal: -log p(x_t | x_{<t})
        logp = F.log_softmax(hay_logits[:-1], dim=-1)
        surprisal = torch.zeros(len(hay))
        surprisal[1:] = -logp[torch.arange(len(hay) - 1), ids_h[0, 1:]]

    # Now run each query on top of haystack
    for qinfo in item["queries"]:
        full_ids = hay + qinfo["q_ids"]
        T_full = len(full_ids)
        s0, s1 = qinfo["fact_span"]  # positions of "\nThe secret word for NAME is OBJ.\n"
        # Specifically the OBJ token is right before ".\n"
        obj_pos = None
        for p_idx in range(s0, s1):
            if hay[p_idx] == qinfo["ans_id"]:
                obj_pos = p_idx
        assert obj_pos is not None
        with torch.no_grad():
            ids_f = torch.tensor([full_ids], dtype=torch.long)
            pos_f = torch.arange(T_full).unsqueeze(0)
            hf = model.model.embed_tokens(ids_f)
            cosf, sinf = model.model.rotary_emb(hf, pos_f)
            mask_f = torch.triu(torch.full((T_full, T_full), float("-inf")), diagonal=1)
            for l in range(L):
                layer = model.model.layers[l]
                hn = layer.input_layernorm(hf)
                q = layer.self_attn.q_proj(hn).view(1, -1, H_q, d).transpose(1, 2)
                k = layer.self_attn.k_proj(hn).view(1, -1, H_kv, d).transpose(1, 2)
                v = layer.self_attn.v_proj(hn).view(1, -1, H_kv, d).transpose(1, 2)
                qp, kp = apply_rotary_pos_emb(q, k, cosf, sinf)
                k_rep = kp[0].repeat_interleave(g, dim=0)
                v_rep = v[0].repeat_interleave(g, dim=0)
                scores = torch.matmul(qp[0], k_rep.transpose(-2, -1)) * scaling
                aw = F.softmax(scores + mask_f, dim=-1)
                # Last query token's attention to fact span [s0, s1) and specifically obj_pos
                a_last = aw[:, -1, s0:s1].sum(dim=-1)  # [H_q]
                a_obj = aw[:, -1, obj_pos]  # [H_q]
                # Output norm contribution of obj_pos
                G = info["wo_grams"][l]
                v_obj = v_rep[:, obj_pos, :]  # [H_q, d]
                wv = torch.sqrt(torch.einsum("md,mde,me->m", v_obj, G, v_obj).clamp_min(1e-12))
                contrib = (a_obj * wv) / hf[0, -1].norm().clamp_min(1e-6)
                for kh in range(H_kv):
                    head_fact_attn[l, kh] += float(a_last[kh*g:(kh+1)*g].max())
                    head_fact_contrib[l, kh] += float(contrib[kh*g:(kh+1)*g].max())
                ao = torch.matmul(aw, v_rep).transpose(0, 1).contiguous().view(1, T_full, H_q * d)
                hf = hf + layer.self_attn.o_proj(ao)
                hf = hf + layer.mlp(layer.post_attention_layernorm(hf))

        # Check where obj_pos ranks inside its 64-token block on the TOP retrieval heads!
        b_idx = (obj_pos - S_SINK) // BLOCK_SIZE
        b_start = S_SINK + b_idx * BLOCK_SIZE
        b_end = b_start + BLOCK_SIZE
        loc = obj_pos - b_start
        # Lookahead window: [b_end, b_end + 64)
        la_end = b_end + BLOCK_SIZE
        # Rank of surprisal within block (0 = highest, 63 = lowest)
        b_surp = surprisal[b_start:b_end]
        fact_write_rank_surprisal.append(int((b_surp > b_surp[loc]).sum()))

# Find top-10 retrieval (layer, kv_head) pairs
flat_order = np.argsort(-head_fact_contrib.reshape(-1))
print("Top 12 (layer, kv_head) by output-weighted retrieval contribution on obj_pos:")
top_heads = []
for idx in flat_order[:12]:
    l, kh = divmod(int(idx), H_kv)
    top_heads.append((l, kh))
    print(f"  L={l:2d} KV={kh} | sum_fact_attn={head_fact_attn[l,kh]/8:.3f} | mean_obj_contrib={head_fact_contrib[l,kh]/8:.3f}")

# Check write-time ranks of obj_pos in those top-5 retrieval heads on item 0!
item = ret_val[0]
hay = item["hay_ids"]
with torch.no_grad():
    ids_h = torch.tensor([hay], dtype=torch.long)
    pos_ids = torch.arange(len(hay)).unsqueeze(0)
    h = model.model.embed_tokens(ids_h)
    cos, sin = model.model.rotary_emb(h, pos_ids)
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    k_all_l, v_all_l, q_all_l, hin_l = [], [], [], []
    T = len(hay)
    mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
    aw_all_l = []
    for l in range(L):
        layer = model.model.layers[l]
        hin_l.append(h[0].clone())
        hn = layer.input_layernorm(h)
        q = layer.self_attn.q_proj(hn).view(1, -1, H_q, d).transpose(1, 2)
        k = layer.self_attn.k_proj(hn).view(1, -1, H_kv, d).transpose(1, 2)
        v = layer.self_attn.v_proj(hn).view(1, -1, H_kv, d).transpose(1, 2)
        qp, kp = apply_rotary_pos_emb(q, k, cos, sin)
        k_all_l.append(kp[0]); v_all_l.append(v[0]); q_all_l.append(qp[0])
        k_rep = kp[0].repeat_interleave(g, dim=0)
        v_rep = v[0].repeat_interleave(g, dim=0)
        aw = F.softmax(torch.matmul(qp[0], k_rep.transpose(-2, -1)) * scaling + mask, dim=-1)
        aw_all_l.append(aw)
        ao = torch.matmul(aw, v_rep).transpose(0, 1).contiguous().view(1, T, H_q * d)
        h = h + layer.self_attn.o_proj(ao)
        h = h + layer.mlp(layer.post_attention_layernorm(h))

print("\nWrite-time rank of `obj_pos` inside its 64-tok block (0=highest, 63=lowest) for top-5 retrieval heads:")
for l, kh in top_heads[:5]:
    r_attn, r_knorm, r_vnorm, r_kdist, r_lev = [], [], [], [], []
    for qinfo in item["queries"]:
        s0, s1 = qinfo["fact_span"]
        obj_pos = [p for p in range(s0, s1) if hay[p] == qinfo["ans_id"]][0]
        b_start = S_SINK + ((obj_pos - S_SINK) // BLOCK_SIZE) * BLOCK_SIZE
        b_end = b_start + BLOCK_SIZE
        loc = obj_pos - b_start
        # Lookahead attention from [b_end, b_end+64) to [b_start, b_end)
        la = aw_all_l[l][kh*g:(kh+1)*g, b_end:b_end+64, b_start:b_end].max(dim=0).values.max(dim=0).values
        kb = k_all_l[l][kh, b_start:b_end]  # [64, 64]
        vb = v_all_l[l][kh, b_start:b_end]
        kn = kb.norm(dim=-1)
        vn = vb.norm(dim=-1)
        k_center = kb.mean(dim=0, keepdim=True)
        kd = (kb - k_center).norm(dim=-1)
        # Statistical leverage score of k_b: diag(K (K^T K + lam I)^{-1} K^T)
        Kc = kb - k_center
        lam = 0.05 * (Kc.pow(2).sum() / 64.0)
        lev = torch.diagonal(Kc @ torch.linalg.solve(Kc.T @ Kc + lam * torch.eye(d), Kc.T))
        r_attn.append(int((la > la[loc]).sum()))
        r_knorm.append(int((kn > kn[loc]).sum()))
        r_vnorm.append(int((vn > vn[loc]).sum()))
        r_kdist.append(int((kd > kd[loc]).sum()))
        r_lev.append(int((lev > lev[loc]).sum()))
    print(f"  L={l:2d} KV={kh} | la_attn_rank={r_attn} | k_norm_rank={r_knorm} | v_norm_rank={r_vnorm} "
          f"| k_dist_rank={r_kdist} | k_leverage_rank={r_lev}")
print(f"  Token surprisal rank within block (across 8 facts): {fact_write_rank_surprisal}")

# ---------------------------------------------------------------------------
# Diagnostic 2: Why did merging HURT LM KL vs eviction?
# Measure key norm shrinkage under post-RoPE averaging, attention mass error,
# and per-head lookahead vs future-read correlation across all 90 heads!
# ---------------------------------------------------------------------------
print("\n=== DIAGNOSTIC 2: WHY MERGING HURT LM KL & HEAD HETEROGENEITY (VAL) ===")
val_pass = load_wikitext_passages(tok, "val", n_passages=2, seq_len=1028)
ids = val_pass[0]
with torch.no_grad():
    ids_t = torch.tensor([ids], dtype=torch.long)
    pos_ids = torch.arange(len(ids)).unsqueeze(0)
    h = model.model.embed_tokens(ids_t)
    cos, sin = model.model.rotary_emb(h, pos_ids)
    T = len(ids)
    mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)

    head_far_share = np.zeros((L, H_kv))   # How much attention queries q >= b_end+128 pay to blocks!
    head_la_share = np.zeros((L, H_kv))    # How much attention lookahead queries pay to block!
    head_k_cos = np.zeros((L, H_kv))       # Mean pairwise cosine similarity of post-RoPE keys in a block
    head_k_rank = np.zeros((L, H_kv))      # Effective rank (participation ratio) of post-RoPE keys
    head_v_rank = np.zeros((L, H_kv))      # Effective rank of values
    head_future_la_corr = np.zeros((L, H_kv))  # Spearman/Pearson corr between lookahead attn & TRUE future attn (q > b_end+128)!
    head_evict_err = np.zeros((L, H_kv))   # True future output error if block is dropped completely
    head_merge1_err = np.zeros((L, H_kv))  # True future output error if whole block merged into 1 ToMe entry

    for l in range(L):
        layer = model.model.layers[l]
        hin = h[0].clone()
        hn = layer.input_layernorm(h)
        q = layer.self_attn.q_proj(hn).view(1, -1, H_q, d).transpose(1, 2)
        k = layer.self_attn.k_proj(hn).view(1, -1, H_kv, d).transpose(1, 2)
        v = layer.self_attn.v_proj(hn).view(1, -1, H_kv, d).transpose(1, 2)
        qp, kp = apply_rotary_pos_emb(q, k, cos, sin)
        k_rep = kp[0].repeat_interleave(g, dim=0)
        v_rep = v[0].repeat_interleave(g, dim=0)
        logits_full = torch.matmul(qp[0], k_rep.transpose(-2, -1)) * scaling + mask
        aw = F.softmax(logits_full, dim=-1)  # [H_q, T, T]
        ao = torch.matmul(aw, v_rep).transpose(0, 1).contiguous().view(1, T, H_q * d)
        h = h + layer.self_attn.o_proj(ao)
        h = h + layer.mlp(layer.post_attention_layernorm(h))

        # Inspect blocks 0..7 (positions 4..516) evaluated on future queries q in [644, 1028)
        G = info["wo_grams"][l]
        for kh in range(H_kv):
            # Take block 2: [132, 196), lookahead [196, 260), future [324, 1028)
            b0, b1 = 132, 196
            la_a = aw[kh*g:(kh+1)*g, b1:b1+64, b0:b1].sum(dim=-1).mean()
            fut_a = aw[kh*g:(kh+1)*g, b1+128:, b0:b1].sum(dim=-1).mean()
            head_la_share[l, kh] = float(la_a)
            head_far_share[l, kh] = float(fut_a)

            # Correlation between lookahead token importance and future token importance
            la_tok = aw[kh*g:(kh+1)*g, b1:b1+64, b0:b1].mean(dim=(0, 1))
            fut_tok = aw[kh*g:(kh+1)*g, b1+128:, b0:b1].mean(dim=(0, 1))
            if la_tok.std() > 1e-9 and fut_tok.std() > 1e-9:
                c = float(torch.corrcoef(torch.stack([la_tok, fut_tok]))[0, 1])
            else:
                c = 0.0
            head_future_la_corr[l, kh] = c

            # Key and value geometry in block 2
            kb = kp[0, kh, b0:b1]  # [64, 64]
            vb = v[0, kh, b0:b1]
            kn = F.normalize(kb, dim=-1)
            head_k_cos[l, kh] = float((kn @ kn.T).mean())
            sk = torch.linalg.svdvals(kb - kb.mean(0))
            sv = torch.linalg.svdvals(vb - vb.mean(0))
            head_k_rank[l, kh] = float((sk.pow(2).sum() ** 2) / (sk.pow(4).sum() + 1e-12))
            head_v_rank[l, kh] = float((sv.pow(2).sum() ** 2) / (sv.pow(4).sum() + 1e-12))

            # Compare 1-entry ToMe merge vs complete drop on future queries [b1+128:, ]
            # True block contribution vs ToMe-1 vs Drop
            k_mean = kb.mean(dim=0, keepdim=True)  # [1, d]
            v_mean = vb.mean(dim=0, keepdim=True)
            # Compute softmax attention mass to block [b0:b1] vs replaced by (k_mean, v_mean, beta=log(64))
            q_fut = qp[0, kh*g:(kh+1)*g, b1+128:]  # [g, Q, d]
            l_true = logits_full[kh*g:(kh+1)*g, b1+128:, b0:b1]  # [g, Q, 64]
            l_other = torch.cat([logits_full[kh*g:(kh+1)*g, b1+128:, :b0],
                                 logits_full[kh*g:(kh+1)*g, b1+128:, b1:]], dim=-1)
            lse_other = torch.logsumexp(l_other, dim=-1)  # [g, Q]
            lse_true = torch.logsumexp(logits_full[kh*g:(kh+1)*g, b1+128:, :], dim=-1)  # [g, Q]
            # True mass on block: exp(logsumexp(l_true) - lse_true)
            lse_blk_true = torch.logsumexp(l_true, dim=-1)
            # ToMe-1 logit: q^T k_mean / sqrt(d) + log(64)
            l_tome = torch.matmul(q_fut, k_mean.T).squeeze(-1) * scaling + math.log(64.0)
            # Compare lse_blk_true vs l_tome! (How much does ToMe-1 underestimate or overestimate block log-partition?)
            head_evict_err[l, kh] = float(torch.exp(lse_blk_true - lse_true).mean())
            head_merge1_err[l, kh] = float((l_tome - lse_blk_true).mean())  # signed bias in log-mass!

print(f"Across all 90 KV heads (block 2 -> future q >= 324):")
print(f"  Mean lookahead-vs-future token importance corr: {head_future_la_corr.mean():.3f} (median {np.median(head_future_la_corr):.3f})")
print(f"  Corr between head lookahead mass and head future mass: {np.corrcoef(head_la_share.ravel(), head_far_share.ravel())[0,1]:.3f}")
print(f"  Mean post-RoPE key pairwise cosine: {head_k_cos.mean():.3f} (min {head_k_cos.min():.3f}, max {head_k_cos.max():.3f})")
print(f"  Effective rank of block keys: mean={head_k_rank.mean():.1f}, values: mean={head_v_rank.mean():.1f}")
print(f"  ToMe-1 log-partition error (l_tome - lse_true): mean={head_merge1_err.mean():+.3f}, "
      f"min={head_merge1_err.min():+.3f}, max={head_merge1_err.max():+.3f}")
print("  Top-10 heads by TRUE future block attention mass:")
for idx in np.argsort(-head_far_share.ravel())[:10]:
    l, kh = divmod(int(idx), H_kv)
    print(f"    L={l:2d} KV={kh} | fut_mass={head_far_share[l,kh]:.4f} | la_mass={head_la_share[l,kh]:.4f} "
          f"| tok_corr={head_future_la_corr[l,kh]:+.2f} | k_cos={head_k_cos[l,kh]:.2f} "
          f"| k_rk={head_k_rank[l,kh]:4.1f} | tome_lse_bias={head_merge1_err[l,kh]:+.2f}")
