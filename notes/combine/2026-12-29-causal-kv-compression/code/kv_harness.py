"""
Verified causal streaming KV-cache compression harness for SmolLM2-135M.
Follows the exact streaming block-compression framework of arXiv:2612.33628:
  - Keep first S_SINK = 4 tokens exact.
  - Keep last W = 128 tokens (2 blocks) exact.
  - Stream in blocks of n = 64 tokens.
  - Block b = [4 + 64*b, 4 + 64*(b+1)) is compressed immediately after chunk b+1
    (64 further tokens) finishes, using ONLY causal history up to 4 + 64*(b+2).
  - Compressed entries of block b replace its exact tokens starting at chunk b+3,
    when the entire block has left the W = 128 exact window.
  - Exact entry budget per block across all H = 90 KV heads:
      sum_r E_r <= B = n * H // R,  with E_r >= 1 for every head r.
    Each entry holds (k_tilde in R^d, v_tilde in R^d, beta in R).
"""

import math
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TQDM_DISABLE"] = "1"
from transformers.utils import logging as hf_logging
hf_logging.disable_progress_bar()

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
WIKI_DIR = (
    r"C:\Users\Het\.cache\huggingface\hub\datasets--Salesforce--wikitext"
    r"\snapshots\b08601e04326c79dfdd32d625aee71d232d685c3\wikitext-103-raw-v1"
)

S_SINK = 4
BLOCK_SIZE = 64
WINDOW_SIZE = 128  # 2 blocks


@dataclass
class BlockContext:
    """Strictly causal information available at write time for block `block_idx`
    (after lookahead chunk `block_idx + 1` has been read)."""
    block_idx: int
    n: int                   # 64
    num_layers: int          # 30
    num_kv_heads: int        # 3
    num_q_heads: int         # 9
    head_dim: int            # 64
    budget: int              # B = n * H // R
    rate: int                # R
    # Per-layer tensors for the block being compressed (length n = 64):
    #   k_post[l]: [H_kv, n, d]  (keys AFTER RoPE)
    #   k_pre[l]:  [H_kv, n, d]  (keys BEFORE RoPE)
    #   v[l]:      [H_kv, n, d]  (values)
    #   h_in[l]:   [n, hidden]   (layer input hidden state before norm)
    #   h_norm[l]: [n, hidden]   (layer input hidden state after input_layernorm)
    k_post: List[torch.Tensor]
    k_pre: List[torch.Tensor]
    v: List[torch.Tensor]
    h_in: List[torch.Tensor]
    h_norm: List[torch.Tensor]
    # Causal window queries & attention observed during block b and lookahead chunk b+1:
    #   q_win[l]:        [H_q, 2*n, d]   (queries after RoPE for [block b, block b+1])
    #   attn_block[l]:   [H_q, 2*n, n]   (exact softmax attention weights from [b, b+1] -> block b;
    #                                     0 for non-causal pairs q < t)
    #   logits_block[l]: [H_q, 2*n, n]   (pre-softmax scaled dot products q^T k / sqrt(d) for [b, b+1] -> block b)
    #   lse_win[l]:      [H_q, 2*n]      (logsumexp over ALL attended keys for each query in [b, b+1])
    #   h_norm_win[l]:   [2*n]           (||h_in||_2 for each query position in [b, b+1])
    q_win: List[torch.Tensor]
    attn_block: List[torch.Tensor]
    logits_block: List[torch.Tensor]
    lse_win: List[torch.Tensor]
    h_norm_win: List[torch.Tensor]
    # Frozen model reference (read-only access to weights like W_O, W_Q, W_K, W_V)
    model_info: Dict
    # Mutable streaming state persisted across strictly earlier blocks of the same sequence
    stream_state: Dict
    # Causal token surprisal -log p(x_t | x_{<t}) for the n tokens in block b (shape [n])
    surprisal: Optional[torch.Tensor] = None


@dataclass
class CompressedBlock:
    """Compressed entries for all L layers, H_kv heads."""
    # k_tilde[l][h]: [E_{l,h}, d]
    # v_tilde[l][h]: [E_{l,h}, d]
    # beta[l][h]:    [E_{l,h}]
    k_tilde: List[List[torch.Tensor]]
    v_tilde: List[List[torch.Tensor]]
    beta: List[List[torch.Tensor]]


def load_model_and_info():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, local_files_only=True, dtype=torch.float32
    ).eval()
    cfg = model.config
    L = cfg.num_hidden_layers
    H_q = cfg.num_attention_heads
    H_kv = cfg.num_key_value_heads
    d = cfg.hidden_size // H_q
    g = H_q // H_kv
    # Precompute W_O norms and blocks per (layer, q_head) for fast access
    # W_O in LlamaAttention is o_proj.weight of shape [hidden, H_q * d]
    wo_blocks = []
    for l in range(L):
        W_O = model.model.layers[l].self_attn.o_proj.weight.detach()  # [hidden, H_q*d]
        # Reshape to [H_q, hidden, d]
        blocks = W_O.view(cfg.hidden_size, H_q, d).permute(1, 0, 2).contiguous()
        wo_blocks.append(blocks)
    # Also precompute Gram matrices G_{l,m} = W_{O,l,m}^T W_{O,l,m} [d, d]
    # (for measuring exact output-space distance ||W_O (v_i - v_j)||^2 cheaply!)
    wo_grams = []
    for l in range(L):
        # blocks: [H_q, hidden, d] -> grams: [H_q, d, d]
        G = torch.einsum("mhd,mhe->mde", wo_blocks[l], wo_blocks[l])
        wo_grams.append(G)
    model_info = {
        "model": model,
        "tokenizer": tok,
        "num_layers": L,
        "num_q_heads": H_q,
        "num_kv_heads": H_kv,
        "head_dim": d,
        "group_size": g,
        "scaling": d ** -0.5,
        "wo_blocks": wo_blocks,
        "wo_grams": wo_grams,
    }
    return model, tok, model_info


def verify_compressed_block(cb: CompressedBlock, num_layers: int, num_kv_heads: int,
                            head_dim: int, budget: int):
    total = 0
    for l in range(num_layers):
        assert len(cb.k_tilde[l]) == num_kv_heads
        for h in range(num_kv_heads):
            k = cb.k_tilde[l][h]
            v = cb.v_tilde[l][h]
            b = cb.beta[l][h]
            E = k.shape[0]
            assert E >= 1, f"Head ({l},{h}) has 0 entries"
            assert k.shape == (E, head_dim) and v.shape == (E, head_dim) and b.shape == (E,)
            assert torch.isfinite(k).all() and torch.isfinite(v).all() and torch.isfinite(b).all()
            total += E
    assert total <= budget, f"Budget violated: {total} > {budget}"


class StreamingKVRunner:
    """
    Runs SmolLM2-135M strictly causally in chunks of BLOCK_SIZE=64 after S_SINK=4.
    Supports appending arbitrary query continuations on top of a frozen compressed
    haystack cache (for zero-leakage retrieval evaluation).
    """

    def __init__(self, model_info: Dict):
        self.info = model_info
        self.model = model_info["model"]
        self.L = model_info["num_layers"]
        self.H_q = model_info["num_q_heads"]
        self.H_kv = model_info["num_kv_heads"]
        self.d = model_info["head_dim"]
        self.g = model_info["group_size"]
        self.scaling = model_info["scaling"]

    def _run_chunk(
        self,
        chunk_ids: torch.Tensor,  # [1, C]
        pos_start: int,
        k_prefix: List[List[torch.Tensor]],   # [L][H_kv] -> [M_{l,h}, d]
        v_prefix: List[List[torch.Tensor]],   # [L][H_kv] -> [M_{l,h}, d]
        beta_prefix: List[List[torch.Tensor]],  # [L][H_kv] -> [M_{l,h}]
        record_attn_slice: Optional[Tuple[int, int]] = None,
    ):
        """
        Forward pass for `chunk_ids` attending to prefix cache + causal chunk.
        If `record_attn_slice = (start_offset_from_end_of_prefix, n_slice)` is given,
        Wait: since different heads can have different prefix lengths M_{l,h},
        exact window blocks always sit at the END of k_prefix!
        So we pass `block_offset_from_end`: e.g. if the target block is the
        last exact block in prefix (length 64), its slice in `all_k` is
        `[M_{l,h} - offset : M_{l,h} - offset + n]`, or if offset == 0 it's the
        current chunk itself `[M_{l,h} : M_{l,h} + C]`.
        Returns:
          logits: [C, vocab]
          chunk_data: dict with per-layer k_post, k_pre, v, q_post, h_in, h_norm,
                      attn_to_cur, logits_to_cur, lse, and optionally
                      attn_to_prev, logits_to_prev (when prev block is in prefix).
        """
        C = chunk_ids.shape[1]
        pos_ids = torch.arange(pos_start, pos_start + C, dtype=torch.long).unsqueeze(0)
        h = self.model.model.embed_tokens(chunk_ids)  # [1, C, hidden]
        cos, sin = self.model.model.rotary_emb(h, pos_ids)

        # Causal mask for current chunk against itself: [C, C]
        cur_mask = torch.triu(
            torch.full((C, C), float("-inf"), dtype=torch.float32), diagonal=1
        )

        k_post_list, k_pre_list, v_list, q_post_list = [], [], [], []
        h_in_list, h_norm_list = [], []
        attn_cur_list, logits_cur_list = [], []
        attn_prev_list, logits_prev_list = [], []
        lse_list = []

        for l in range(self.L):
            layer = self.model.model.layers[l]
            attn_mod = layer.self_attn

            h_in_list.append(h[0].detach())
            h_normed = layer.input_layernorm(h)
            h_norm_list.append(h_normed[0].detach())

            # Projections
            q = attn_mod.q_proj(h_normed).view(1, C, self.H_q, self.d).transpose(1, 2)
            k_pre = attn_mod.k_proj(h_normed).view(1, C, self.H_kv, self.d).transpose(1, 2)
            v = attn_mod.v_proj(h_normed).view(1, C, self.H_kv, self.d).transpose(1, 2)

            q_post, k_post = apply_rotary_pos_emb(q, k_pre, cos, sin)
            # Squeeze batch dim -> [H_q, C, d], [H_kv, C, d]
            q_s = q_post[0]
            k_s = k_post[0]
            k_pre_s = k_pre[0]
            v_s = v[0]

            k_post_list.append(k_s.detach())
            k_pre_list.append(k_pre_s.detach())
            v_list.append(v_s.detach())
            q_post_list.append(q_s.detach())

            # Per KV-head attention (3 heads per layer)
            out_heads = []
            a_cur_h, l_cur_h = [], []
            a_prev_h, l_prev_h = [], []
            lse_h = []

            for kh in range(self.H_kv):
                q_grp = q_s[kh * self.g : (kh + 1) * self.g]  # [g, C, d]
                kp = k_prefix[l][kh]  # [M, d]
                vp = v_prefix[l][kh]  # [M, d]
                bp = beta_prefix[l][kh]  # [M]
                M = kp.shape[0]

                k_all = torch.cat([kp, k_s[kh]], dim=0)  # [M+C, d]
                v_all = torch.cat([vp, v_s[kh]], dim=0)  # [M+C, d]

                # Raw scaled dot-product logits: [g, C, M+C]
                raw_logits = torch.matmul(q_grp, k_all.transpose(0, 1)) * self.scaling
                logits = raw_logits.clone()
                if M > 0:
                    logits[:, :, :M] = logits[:, :, :M] + bp.view(1, 1, M)
                logits[:, :, M:] = logits[:, :, M:] + cur_mask.unsqueeze(0)

                lse = torch.logsumexp(logits, dim=-1)  # [g, C]
                attn_w = torch.exp(logits - lse.unsqueeze(-1))  # [g, C, M+C]
                out_g = torch.matmul(attn_w, v_all)  # [g, C, d]
                out_heads.append(out_g)

                lse_h.append(lse.detach())
                a_cur_h.append(attn_w[:, :, M:].detach())
                l_cur_h.append(raw_logits[:, :, M:].detach())
                if record_attn_slice is not None:
                    off, n_sl = record_attn_slice
                    # off is distance from end of prefix (e.g., off=64, n_sl=64 -> [M-64 : M])
                    s0 = M - off
                    s1 = s0 + n_sl
                    a_prev_h.append(attn_w[:, :, s0:s1].detach())
                    l_prev_h.append(raw_logits[:, :, s0:s1].detach())

            attn_out = torch.cat(out_heads, dim=0)  # [H_q, C, d]
            attn_out = attn_out.transpose(0, 1).contiguous().view(1, C, self.H_q * self.d)
            attn_out = attn_mod.o_proj(attn_out)

            h = h + attn_out
            h = h + layer.mlp(layer.post_attention_layernorm(h))

            lse_list.append(torch.cat(lse_h, dim=0))
            attn_cur_list.append(torch.cat(a_cur_h, dim=0))
            logits_cur_list.append(torch.cat(l_cur_h, dim=0))
            if record_attn_slice is not None:
                attn_prev_list.append(torch.cat(a_prev_h, dim=0))
                logits_prev_list.append(torch.cat(l_prev_h, dim=0))

        h_final = self.model.model.norm(h)
        logits_out = self.model.lm_head(h_final)[0].detach()  # [C, vocab]

        data = {
            "k_post": k_post_list,
            "k_pre": k_pre_list,
            "v": v_list,
            "q_post": q_post_list,
            "h_in": h_in_list,
            "h_norm": h_norm_list,
            "attn_cur": attn_cur_list,
            "logits_cur": logits_cur_list,
            "attn_prev": attn_prev_list if record_attn_slice is not None else None,
            "logits_prev": logits_prev_list if record_attn_slice is not None else None,
            "lse": lse_list,
        }
        return logits_out, data

    @torch.no_grad()
    def stream_sequence(
        self,
        input_ids: List[int],
        compressor: Callable[[BlockContext], CompressedBlock],
        rate: int,
        return_final_cache: bool = False,
        verify_budget: bool = True,
    ):
        """
        Stream `input_ids` causally with S_SINK=4, BLOCK_SIZE=64, WINDOW_SIZE=128.
        Returns dict with:
          logits: [T, vocab]
          compress_time_s: total wall-clock seconds spent inside `compressor`
          total_time_s: total wall-clock seconds
          num_compressed_blocks: int
          final_cache (optional): (k_prefix, v_prefix, beta_prefix, pos_end)
        """
        t_start = time.perf_counter()
        T = len(input_ids)
        assert T >= S_SINK, f"Sequence too short: {T}"
        ids_t = torch.tensor([input_ids], dtype=torch.long)

        # Prefix cache components:
        #   sinks: [L][H_kv] -> [4, d]
        #   compressed_blocks: list of CompressedBlock (for blocks 0 .. c-3)
        #   exact_window_blocks: list of (block_idx, k_post[L], v[L]) for exact blocks in window
        k_empty = [[torch.empty((0, self.d)) for _ in range(self.H_kv)] for _ in range(self.L)]
        v_empty = [[torch.empty((0, self.d)) for _ in range(self.H_kv)] for _ in range(self.L)]
        b_empty = [[torch.empty((0,)) for _ in range(self.H_kv)] for _ in range(self.L)]

        # 1. Process sink tokens [0, S_SINK)
        sink_logits, sink_data = self._run_chunk(
            ids_t[:, :S_SINK], 0, k_empty, v_empty, b_empty
        )
        all_logits = [sink_logits]

        k_sink = [[sink_data["k_post"][l][kh] for kh in range(self.H_kv)] for l in range(self.L)]
        v_sink = [[sink_data["v"][l][kh] for kh in range(self.H_kv)] for l in range(self.L)]
        b_sink = [[torch.zeros((S_SINK,)) for _ in range(self.H_kv)] for _ in range(self.L)]

        # Active compressed blocks (already moved out of exact window)
        k_comp = [[torch.empty((0, self.d)) for _ in range(self.H_kv)] for _ in range(self.L)]
        v_comp = [[torch.empty((0, self.d)) for _ in range(self.H_kv)] for _ in range(self.L)]
        b_comp = [[torch.empty((0,)) for _ in range(self.H_kv)] for _ in range(self.L)]

        # Precomputed compressed blocks waiting to replace exact tokens when leaving window
        pending_compressed: Dict[int, CompressedBlock] = {}
        # Exact blocks currently kept verbatim (at most 2 blocks = 128 tokens before current chunk)
        exact_blocks: List[Tuple[int, List[torch.Tensor], List[torch.Tensor]]] = []
        # Last full block's chunk_data (needed when next block finishes to form lookahead context)
        prev_block_info: Optional[Tuple[int, Dict, torch.Tensor]] = None
        last_prev_logit = sink_logits[-1].detach()  # logit at pos S_SINK-1 predicting pos S_SINK

        stream_state: Dict = {}
        compress_time_s = 0.0
        num_compressed = 0
        H_total = self.L * self.H_kv
        budget = (BLOCK_SIZE * H_total) // rate

        pos = S_SINK
        block_idx = 0

        while pos < T:
            c_end = min(T, pos + BLOCK_SIZE)
            C = c_end - pos

            # If we have > 2 exact blocks (meaning oldest exact block has left W=128 window),
            # evict/replace oldest exact block with its already-computed compressed entries!
            # Note: since each exact block is 64 tokens, before chunk c we keep at most 2 exact blocks (128 tokens).
            while len(exact_blocks) > 2:
                evict_bidx, _, _ = exact_blocks.pop(0)
                cb = pending_compressed.pop(evict_bidx)
                for l in range(self.L):
                    for kh in range(self.H_kv):
                        k_comp[l][kh] = torch.cat([k_comp[l][kh], cb.k_tilde[l][kh]], dim=0)
                        v_comp[l][kh] = torch.cat([v_comp[l][kh], cb.v_tilde[l][kh]], dim=0)
                        b_comp[l][kh] = torch.cat([b_comp[l][kh], cb.beta[l][kh]], dim=0)

            # Assemble prefix cache: [sinks] + [compressed] + [exact_blocks]
            k_pref = [[None] * self.H_kv for _ in range(self.L)]
            v_pref = [[None] * self.H_kv for _ in range(self.L)]
            b_pref = [[None] * self.H_kv for _ in range(self.L)]
            for l in range(self.L):
                for kh in range(self.H_kv):
                    ks = [k_sink[l][kh], k_comp[l][kh]] + [eb[1][l][kh] for eb in exact_blocks]
                    vs = [v_sink[l][kh], v_comp[l][kh]] + [eb[2][l][kh] for eb in exact_blocks]
                    bs = [b_sink[l][kh], b_comp[l][kh]] + [
                        torch.zeros((eb[1][l][kh].shape[0],)) for eb in exact_blocks
                    ]
                    k_pref[l][kh] = torch.cat(ks, dim=0)
                    v_pref[l][kh] = torch.cat(vs, dim=0)
                    b_pref[l][kh] = torch.cat(bs, dim=0)

            # Record attention to previous block if prev_block_info exists and this is a full 64-tok lookahead chunk
            rec_slice = (BLOCK_SIZE, BLOCK_SIZE) if (prev_block_info is not None and C == BLOCK_SIZE) else None
            chunk_logits, chunk_data = self._run_chunk(
                ids_t[:, pos:c_end], pos, k_pref, v_pref, b_pref, record_attn_slice=rec_slice
            )
            all_logits.append(chunk_logits)

            # Strictly causal token surprisal for current chunk tokens:
            # token at pos+i is predicted by logit at pos+i-1 (last_prev_logit for i=0, chunk_logits[i-1] for i>0)
            pred_logits_cur = torch.cat([last_prev_logit.unsqueeze(0), chunk_logits[:-1]], dim=0)  # [C, vocab]
            logp_cur = F.log_softmax(pred_logits_cur, dim=-1)
            cur_surprisal = -logp_cur[torch.arange(C), ids_t[0, pos:c_end]].detach()
            last_prev_logit = chunk_logits[-1].detach()

            # If we just completed a full 64-token lookahead chunk after prev_block_info,
            # compress prev_block_info NOW (strictly causal: only saw up to c_end = block_end + 64!)
            if prev_block_info is not None and C == BLOCK_SIZE:
                pb_idx, pb_data, pb_surp = prev_block_info
                # Build BlockContext for block `pb_idx`
                q_win = [torch.cat([pb_data["q_post"][l], chunk_data["q_post"][l]], dim=1) for l in range(self.L)]
                attn_blk = [torch.cat([pb_data["attn_cur"][l], chunk_data["attn_prev"][l]], dim=1) for l in range(self.L)]
                logits_blk = [torch.cat([pb_data["logits_cur"][l], chunk_data["logits_prev"][l]], dim=1) for l in range(self.L)]
                lse_win = [torch.cat([pb_data["lse"][l], chunk_data["lse"][l]], dim=1) for l in range(self.L)]
                h_norm_win = [
                    torch.cat([
                        pb_data["h_in"][l].norm(dim=-1),
                        chunk_data["h_in"][l].norm(dim=-1),
                    ], dim=0)
                    for l in range(self.L)
                ]
                ctx = BlockContext(
                    block_idx=pb_idx,
                    n=BLOCK_SIZE,
                    num_layers=self.L,
                    num_kv_heads=self.H_kv,
                    num_q_heads=self.H_q,
                    head_dim=self.d,
                    budget=budget,
                    rate=rate,
                    k_post=pb_data["k_post"],
                    k_pre=pb_data["k_pre"],
                    v=pb_data["v"],
                    h_in=pb_data["h_in"],
                    h_norm=pb_data["h_norm"],
                    q_win=q_win,
                    attn_block=attn_blk,
                    logits_block=logits_blk,
                    lse_win=lse_win,
                    h_norm_win=h_norm_win,
                    model_info=self.info,
                    stream_state=stream_state,
                    surprisal=pb_surp,
                )
                tc0 = time.perf_counter()
                cb = compressor(ctx)
                compress_time_s += time.perf_counter() - tc0
                if verify_budget:
                    verify_compressed_block(cb, self.L, self.H_kv, self.d, budget)
                pending_compressed[pb_idx] = cb
                num_compressed += 1

            # Append current chunk to exact_blocks
            exact_blocks.append((block_idx, chunk_data["k_post"], chunk_data["v"]))
            prev_block_info = (block_idx, chunk_data, cur_surprisal) if C == BLOCK_SIZE else None
            pos = c_end
            block_idx += 1

        out = {
            "logits": torch.cat(all_logits, dim=0),
            "compress_time_s": compress_time_s,
            "total_time_s": time.perf_counter() - t_start,
            "num_compressed_blocks": num_compressed,
        }
        if return_final_cache:
            # Evict any exact blocks beyond 2 so continuation sees exact W=128 window + compressed older blocks
            while len(exact_blocks) > 2:
                evict_bidx, _, _ = exact_blocks.pop(0)
                if evict_bidx in pending_compressed:
                    cb = pending_compressed.pop(evict_bidx)
                    for l in range(self.L):
                        for kh in range(self.H_kv):
                            k_comp[l][kh] = torch.cat([k_comp[l][kh], cb.k_tilde[l][kh]], dim=0)
                            v_comp[l][kh] = torch.cat([v_comp[l][kh], cb.v_tilde[l][kh]], dim=0)
                            b_comp[l][kh] = torch.cat([b_comp[l][kh], cb.beta[l][kh]], dim=0)
            k_pref = [[None] * self.H_kv for _ in range(self.L)]
            v_pref = [[None] * self.H_kv for _ in range(self.L)]
            b_pref = [[None] * self.H_kv for _ in range(self.L)]
            for l in range(self.L):
                for kh in range(self.H_kv):
                    ks = [k_sink[l][kh], k_comp[l][kh]] + [eb[1][l][kh] for eb in exact_blocks]
                    vs = [v_sink[l][kh], v_comp[l][kh]] + [eb[2][l][kh] for eb in exact_blocks]
                    bs = [b_sink[l][kh], b_comp[l][kh]] + [
                        torch.zeros((eb[1][l][kh].shape[0],)) for eb in exact_blocks
                    ]
                    k_pref[l][kh] = torch.cat(ks, dim=0)
                    v_pref[l][kh] = torch.cat(vs, dim=0)
                    b_pref[l][kh] = torch.cat(bs, dim=0)
            out["final_cache"] = (k_pref, v_pref, b_pref, T)
        return out

    @torch.no_grad()
    def run_continuation(self, cache_tuple, cont_ids: List[int]) -> torch.Tensor:
        """Run a short continuation (e.g., retrieval question) on top of a frozen cache."""
        k_pref, v_pref, b_pref, pos_start = cache_tuple
        ids_t = torch.tensor([cont_ids], dtype=torch.long)
        logits, _ = self._run_chunk(ids_t, pos_start, k_pref, v_pref, b_pref)
        return logits


def identity_compressor(ctx: BlockContext) -> CompressedBlock:
    """R = 1 identity compressor (keeps every token exact with beta = 0)."""
    k_t = [[ctx.k_post[l][kh].clone() for kh in range(ctx.num_kv_heads)] for l in range(ctx.num_layers)]
    v_t = [[ctx.v[l][kh].clone() for kh in range(ctx.num_kv_heads)] for l in range(ctx.num_layers)]
    b_t = [[torch.zeros((ctx.n,)) for _ in range(ctx.num_kv_heads)] for l in range(ctx.num_layers)]
    return CompressedBlock(k_t, v_t, b_t)


def kl_and_agree(logits_full: torch.Tensor, logits_comp: torch.Tensor, start_pos: int = 256):
    """
    Compute mean KL(p_full || p_comp) * 1e3 and top-1 agreement (%) over positions [start_pos, T).
    """
    lf = logits_full[start_pos:]
    lc = logits_comp[start_pos:]
    log_pf = F.log_softmax(lf, dim=-1)
    log_pc = F.log_softmax(lc, dim=-1)
    pf = torch.exp(log_pf)
    kl_per_pos = (pf * (log_pf - log_pc)).sum(dim=-1)  # [N]
    agree = (lf.argmax(dim=-1) == lc.argmax(dim=-1)).float()
    return float(kl_per_pos.mean() * 1000.0), float(agree.mean() * 100.0)


# --- Strictly disjoint dataset builders (val vs test) ---

VAL_NAMES = [
    "Alice", "Brian", "David", "Emma", "Frank", "Grace", "Henry", "Laura",
    "Oscar", "Paula", "Roger", "Sarah", "Victor", "Helen", "Kevin", "Peter",
    "Julia", "Simon", "Diana", "Bruce",
]
VAL_OBJS = [
    "tiger", "eagle", "whale", "panda", "zebra", "shark", "camel", "horse",
    "river", "tower", "piano", "crown", "sword", "pearl", "apple", "lemon",
    "stone", "clock", "bridge", "garden",
]

TEST_NAMES = [
    "Arthur", "Carol", "Daniel", "Ellen", "George", "Hannah", "Isaac", "Karen",
    "Lucas", "Martha", "Nathan", "Olivia", "Philip", "Rachel", "Samuel", "Thomas",
    "Walter", "Martin", "Robert", "Edward",
]
TEST_OBJS = [
    "wolf", "bear", "deer", "duck", "goat", "lion", "frog", "bird",
    "castle", "forest", "island", "mirror", "silver", "golden", "orange", "cherry",
    "hammer", "shield", "candle", "violin",
]


def load_wikitext_passages(tok, split: str, n_passages: int, seq_len: int = 1028) -> List[List[int]]:
    """
    Load strictly disjoint contiguous WikiText-103 passages from validation or test parquet.
    Default seq_len = 1028 = 4 sinks + 16 blocks of 64 tokens.
    """
    assert split in ("val", "test")
    fname = "validation-00000-of-00001.parquet" if split == "val" else "test-00000-of-00001.parquet"
    df = pd.read_parquet(os.path.join(WIKI_DIR, fname))
    # Filter empty lines, join with newlines, tokenize in chunks to avoid HF warning
    texts = [t for t in df["text"].tolist() if t.strip()]
    all_ids = []
    # Stride through articles cleanly
    for t in texts:
        all_ids.extend(tok.encode(t + "\n", add_special_tokens=False))
        if len(all_ids) >= (n_passages + 4) * seq_len:
            break
    passages = []
    # Space passages with a small gap so they never share boundary text
    stride = seq_len + 64
    for i in range(n_passages):
        s = i * stride
        passages.append(all_ids[s : s + seq_len])
    return passages


def build_retrieval_suite(tok, split: str, n_haystacks: int, facts_per_haystack: int = 4) -> List[Dict]:
    """
    Build hidden short-fact retrieval items inside real WikiText-103 haystacks.
    Strictly disjoint between 'val' and 'test' in both WikiText text and name/object pools!
    All 4 facts are placed in early compressed blocks (positions ~80..600) of a 1028-token
    haystack so ALL 4 facts are guaranteed to be inside compressed blocks when queried!
    """
    assert split in ("val", "test")
    fname = "validation-00000-of-00001.parquet" if split == "val" else "test-00000-of-00001.parquet"
    df = pd.read_parquet(os.path.join(WIKI_DIR, fname))
    texts = [t for t in df["text"].tolist() if len(t.strip()) > 40]
    # Use the SECOND half of validation/test parquet so haystacks don't even overlap with LM passages!
    half = len(texts) // 2
    all_ids = []
    for t in texts[half:]:
        all_ids.extend(tok.encode(t + "\n", add_special_tokens=False))
        if len(all_ids) >= (n_haystacks + 4) * 1100:
            break

    raw_names = VAL_NAMES if split == "val" else TEST_NAMES
    raw_objs = VAL_OBJS if split == "val" else TEST_OBJS
    names = [n for n in raw_names if len(tok.encode(" " + n, add_special_tokens=False)) == 1]
    objs = [o for o in raw_objs if len(tok.encode(" " + o, add_special_tokens=False)) == 1]
    assert len(names) >= 12 and len(objs) >= 12, f"Too few 1-tok entities: {len(names)}, {len(objs)}"

    rng = np.random.RandomState(1001 if split == "val" else 2002)
    items = []
    for h_idx in range(n_haystacks):
        base = h_idx * 1050
        # Pick 4 distinct names and 4 distinct objects
        n_perm = rng.choice(len(names), size=facts_per_haystack, replace=False)
        o_perm = rng.choice(len(objs), size=facts_per_haystack, replace=False)
        facts = [(names[n_perm[i]], objs[o_perm[i]]) for i in range(facts_per_haystack)]

        # Build 1028-token haystack:
        #   chunk0: ~90 tok WikiText + fact0 (~11 tok)
        #   chunk1: ~140 tok WikiText + fact1 (~11 tok)
        #   chunk2: ~140 tok WikiText + fact2 (~11 tok)
        #   chunk3: ~140 tok WikiText + fact3 (~11 tok)
        #   tail:   fill up to exact 1028 tokens (so tail is >450 tokens after last fact!
        #           Every fact is well outside the W=128 exact window!)
        hay_ids = []
        cursor = base
        fact_positions = []
        gap_lens = [90, 140, 140, 140]
        for fi, (name, obj) in enumerate(facts):
            g_len = gap_lens[fi]
            hay_ids.extend(all_ids[cursor : cursor + g_len])
            cursor += g_len
            f_str = f"\nThe secret word for {name} is {obj}.\n"
            f_ids = tok.encode(f_str, add_special_tokens=False)
            fact_positions.append((len(hay_ids), len(hay_ids) + len(f_ids)))
            hay_ids.extend(f_ids)
        rem = 1028 - len(hay_ids)
        assert rem >= 300, f"Tail too short: {rem}"
        hay_ids.extend(all_ids[cursor : cursor + rem])
        assert len(hay_ids) == 1028
        # Verify all facts lie in compressed blocks (< 1028 - 128 = 900)
        for s0, s1 in fact_positions:
            assert s1 <= 1028 - WINDOW_SIZE - BLOCK_SIZE

        queries = []
        for qi, (name, obj) in enumerate(facts):
            # 2-shot direct induction cue using TWO OTHER facts (zero leakage of queried fact!)
            d1_n, d1_o = facts[(qi + 1) % facts_per_haystack]
            d2_n, d2_o = facts[(qi + 2) % facts_per_haystack]
            q_str = (
                f"\nThe secret word for {d1_n} is {d1_o}."
                f"\nThe secret word for {d2_n} is {d2_o}."
                f"\nThe secret word for {name} is"
            )
            q_ids = tok.encode(q_str, add_special_tokens=False)
            ans_id = tok.encode(" " + obj, add_special_tokens=False)[0]
            queries.append({
                "name": name,
                "obj": obj,
                "q_ids": q_ids,
                "ans_id": ans_id,
                "fact_span": fact_positions[qi],
            })
        items.append({
            "haystack_idx": h_idx,
            "hay_ids": hay_ids,
            "facts": facts,
            "queries": queries,
        })
    return items


if __name__ == "__main__":
    print("Loading SmolLM2-135M and verifying R=1 identity...")
    model, tok, info = load_model_and_info()
    runner = StreamingKVRunner(info)

    val_passages = load_wikitext_passages(tok, "val", n_passages=2, seq_len=1028)
    ids = val_passages[0]
    with torch.no_grad():
        ref_logits = model(torch.tensor([ids])).logits[0]
    res = runner.stream_sequence(ids, identity_compressor, rate=1, verify_budget=True)
    max_diff = float((ref_logits - res["logits"]).abs().max())
    kl, agree = kl_and_agree(ref_logits, res["logits"], start_pos=256)
    print(f"R=1 identity check: max_abs_diff={max_diff:.2e}, KL*1e3={kl:.6f}, agree={agree:.2f}%, "
          f"blocks={res['num_compressed_blocks']}, time={res['total_time_s']:.2f}s")
    assert max_diff < 5e-4 and kl < 1e-4, "R=1 identity check FAILED!"

    # Also verify retrieval suite full-cache ceiling on 8 val haystacks (32 queries)
    ret_val = build_retrieval_suite(tok, "val", n_haystacks=8, facts_per_haystack=4)
    hits, total, probs = 0, 0, []
    for item in ret_val:
        res_h = runner.stream_sequence(item["hay_ids"], identity_compressor, rate=1,
                                       return_final_cache=True, verify_budget=False)
        for q in item["queries"]:
            ql = runner.run_continuation(res_h["final_cache"], q["q_ids"])[-1]
            p = F.softmax(ql, dim=-1)
            hits += int(int(ql.argmax()) == q["ans_id"])
            probs.append(float(p[q["ans_id"]]))
            total += 1
    print(f"Val retrieval full-cache (R=1, {total} queries): recall={100*hits/total:.1f}% ({hits}/{total}), "
          f"mean_p={np.mean(probs):.3f}")
