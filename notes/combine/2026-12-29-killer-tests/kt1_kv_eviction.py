#!/usr/bin/env python3
"""
Killer Test #1: Causal KV Eviction Core (Attribution Factorial + 1.5B 4K Scale Check)

Part 1A — Clean Attribution Factorial on SmolLM2-135M (seq_len=1028, R=8 and R=16):
  - Allocators crossed with Selectors in {top-k, Pre-RoPE MAP-DPP} (identical within-head
    score inputs q_all & kernel S_all, pure eviction, exact entry budgets verified per block):
      * Uniform:        equal budget per head
      * AdaKV_BlockL1:  within-block L1-normalized attention (diagnostic showing why re-norming
                        inside a block inflates local/sink heads)
      * AdaKV_FullCtx:  TRUE Ada-KV (Feng et al. 2024): full-context softmax attention a_obs
                        (naturally L1-normalized over ALL past tokens so block sum = block_mass_la)
      * AdaKV_SqrtMass: Ada-KV with matched mass_floor=0.04, mass_power=0.5 (zero eigendecomp!)
      * SpectralTail:   output-weighted response-Gram eigenvalue water-filling
  - Plus reference baselines through the exact same harness:
      * AdaKV_PureAttn:          textbook Ada-KV (AdaKV_FullCtx alloc + top-k on a_obs)
      * ExpectedAttn_Unif:       RoPE lag-averaged + ||W_O v_t|| Expected Attention (uniform)
      * ExpectedAttn_AdaKV:      RoPE lag-averaged + ||W_O v_t|| Expected Attention (full-ctx AdaKV alloc)
      * RawGlobal_Read_BugCtrl:  unnormalized raw s_max global alloc (prior baselines.py bug)
  - Strictly disjoint WikiText-103 test split: 32 LM passages + 48 independent haystacks x 4
    uniformly randomized hidden facts (192 queries), haystack-clustered 95% bootstrap CIs & tails.

Part 1B — Real Scale Test on Qwen/Qwen2.5-1.5B-Instruct (seq_len=4104, R=8 and R=16):
  - Strictly disjoint WikiText-103 test split: 16 LM passages (4K context) + 32 independent
    haystacks x 2 RULER-style 5-digit passkey needles (64 queries, random depths 5%-85%).
  - Head-to-head: Uniform+topk, AdaKV_PureAttn, AdaKV_FullCtx+{topk,DPP},
    AdaKV_SqrtMass+{topk,DPP}, SpectralTail+{topk,DPP}, ExpectedAttn_AdaKV.
"""

import gc
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

for pkg in ("datasets", "numba", "accelerate"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import numba
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CC_MAJOR = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
DTYPE_135M = torch.float32
DTYPE_15B = torch.bfloat16 if CC_MAJOR >= 8 else (torch.float16 if torch.cuda.is_available() else torch.float32)

print(f"[env] device={DEVICE}, gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}, "
      f"cc_major={CC_MAJOR}, dtype_135m={DTYPE_135M}, dtype_15b={DTYPE_15B}", flush=True)


# ---------------------------------------------------------------------------
# RoPE Helpers
# ---------------------------------------------------------------------------

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    return (q * cos_u) + (rotate_half(q) * sin_u), (k * cos_u) + (rotate_half(k) * sin_u)


def apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    return (x * cos) + (rotate_half(x) * sin)


# ---------------------------------------------------------------------------
# Data Structures (Tensors stay on GPU; only tiny eigh/solve/chol touch CPU!)
# ---------------------------------------------------------------------------

@dataclass
class BlockContext:
    block_idx: int
    n: int
    num_layers: int
    num_kv_heads: int
    num_q_heads: int
    head_dim: int
    budget: int
    rate: int
    k_post: List[torch.Tensor]      # [L] -> [H_kv, n, d] float32 GPU
    k_pre: List[torch.Tensor]       # [L] -> [H_kv, n, d] float32 GPU
    v: List[torch.Tensor]           # [L] -> [H_kv, n, d] float32 GPU
    h_in_norm: List[torch.Tensor]   # [L] -> [n] float32 GPU
    q_win: List[torch.Tensor]       # [L] -> [H_q, 2n, d] float32 GPU
    q_pre_win: List[torch.Tensor]   # [L] -> [H_q, 2n, d] float32 GPU
    attn_block: List[torch.Tensor]  # [L] -> [H_q, 2n, n] float32 GPU
    h_norm_win: List[torch.Tensor]  # [L] -> [2n] float32 GPU
    model_info: Dict
    stream_state: Dict


@dataclass
class CompressedBlock:
    k_tilde: List[List[torch.Tensor]]
    v_tilde: List[List[torch.Tensor]]
    beta: List[List[torch.Tensor]]


def load_model_and_info(model_id: str, dtype: torch.dtype):
    print(f"[load] Loading {model_id} ({dtype}) on {DEVICE}...", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = model.config
    L = cfg.num_hidden_layers
    H_q = cfg.num_attention_heads
    H_kv = cfg.num_key_value_heads
    d = getattr(cfg, "head_dim", cfg.hidden_size // H_q)
    g = H_q // H_kv

    wo_grams = []
    for l in range(L):
        W_O = model.model.layers[l].self_attn.o_proj.weight.detach().float()
        blocks = W_O.view(cfg.hidden_size, H_q, d).permute(1, 0, 2).contiguous()
        G = torch.einsum("mhd,mhe->mde", blocks, blocks)
        wo_grams.append(G)
    wo_grams_gpu = torch.stack(wo_grams, dim=0)  # [L, H_q, d, d] on DEVICE

    dummy = torch.zeros((1, 1, cfg.hidden_size), dtype=dtype, device=DEVICE)
    max_lag_pos = torch.arange(0, 4096, dtype=torch.long, device=DEVICE).unsqueeze(0)
    cos_lags, sin_lags = model.model.rotary_emb(dummy, max_lag_pos)
    cos_lags_gpu = cos_lags[0].float()
    sin_lags_gpu = sin_lags[0].float()

    info = {
        "model_id": model_id,
        "model": model,
        "tokenizer": tok,
        "dtype": dtype,
        "num_layers": L,
        "num_q_heads": H_q,
        "num_kv_heads": H_kv,
        "head_dim": d,
        "group_size": g,
        "scaling": d ** -0.5,
        "wo_grams": wo_grams_gpu,
        "cos_lags": cos_lags_gpu,
        "sin_lags": sin_lags_gpu,
    }
    print(f"[load] Ready in {time.perf_counter()-t0:.1f}s | L={L}, H_q={H_q}, H_kv={H_kv}, d={d}, H_total={L*H_kv}", flush=True)
    return model, tok, info


def verify_compressed_block(cb: CompressedBlock, num_layers: int, num_kv_heads: int,
                            head_dim: int, budget: int) -> int:
    total = 0
    for l in range(num_layers):
        for h in range(num_kv_heads):
            k = cb.k_tilde[l][h]
            v = cb.v_tilde[l][h]
            b = cb.beta[l][h]
            E = k.shape[0]
            assert E >= 1, f"Head ({l},{h}) has 0 entries"
            assert k.shape == (E, head_dim) and v.shape == (E, head_dim) and b.shape == (E,)
            total += E
    assert total == budget, f"Budget mismatch: {total} != {budget}"
    return total


# ---------------------------------------------------------------------------
# Batched GPU Streaming KV Runner
# ---------------------------------------------------------------------------

class StreamingKVRunner:
    def __init__(self, model_info: Dict, s_sink: int = 4, block_size: int = 64, window_blocks: int = 2):
        self.info = model_info
        self.model = model_info["model"]
        self.dtype = model_info["dtype"]
        self.L = model_info["num_layers"]
        self.H_q = model_info["num_q_heads"]
        self.H_kv = model_info["num_kv_heads"]
        self.d = model_info["head_dim"]
        self.g = model_info["group_size"]
        self.scaling = model_info["scaling"]
        self.s_sink = s_sink
        self.block_size = block_size
        self.window_blocks = window_blocks

    def _run_chunk_batch(
        self,
        chunk_ids: torch.Tensor,
        pos_start: int,
        k_prefix: List[List[torch.Tensor]],
        v_prefix: List[List[torch.Tensor]],
        beta_prefix: List[List[torch.Tensor]],
        prev_block_slice: Optional[Tuple[int, int]] = None,
        record_stats: bool = True,
        compute_logits: bool = True,
    ):
        B, C = chunk_ids.shape
        pos_ids = torch.arange(pos_start, pos_start + C, dtype=torch.long, device=DEVICE).unsqueeze(0).expand(B, C)
        h = self.model.model.embed_tokens(chunk_ids)
        cos, sin = self.model.model.rotary_emb(h, pos_ids)

        cur_mask = torch.triu(
            torch.full((C, C), float("-inf"), dtype=torch.float32, device=DEVICE), diagonal=1
        )

        k_post_list, k_pre_list, v_list = [], [], []
        q_post_list, q_pre_list = [], []
        h_in_norm_list = []
        attn_cur_list, attn_prev_list = [], []

        for l in range(self.L):
            layer = self.model.model.layers[l]
            attn_mod = layer.self_attn

            if record_stats:
                h_in_norm_list.append(h.float().norm(dim=-1))
            h_normed = layer.input_layernorm(h)

            q_pre = attn_mod.q_proj(h_normed).view(B, C, self.H_q, self.d).transpose(1, 2)
            k_pre = attn_mod.k_proj(h_normed).view(B, C, self.H_kv, self.d).transpose(1, 2)
            v = attn_mod.v_proj(h_normed).view(B, C, self.H_kv, self.d).transpose(1, 2)

            q_post, k_post = apply_rope(q_pre, k_pre, cos, sin)

            if record_stats:
                k_post_list.append(k_post)
                k_pre_list.append(k_pre)
                v_list.append(v)
                q_post_list.append(q_post)
                q_pre_list.append(q_pre)

            out_heads = []
            a_cur_h, a_prev_h = [], []

            for kh in range(self.H_kv):
                q_grp = q_post[:, kh * self.g : (kh + 1) * self.g]
                kp = k_prefix[l][kh]
                vp = v_prefix[l][kh]
                bp = beta_prefix[l][kh]
                M = kp.shape[1]

                k_all = torch.cat([kp, k_post[:, kh]], dim=1)
                v_all = torch.cat([vp, v[:, kh]], dim=1)

                logits = torch.matmul(q_grp.float(), k_all.float().unsqueeze(1).transpose(-1, -2)) * self.scaling
                if M > 0:
                    logits[:, :, :, :M] = logits[:, :, :, :M] + bp.view(B, 1, 1, M)
                logits[:, :, :, M:] = logits[:, :, :, M:] + cur_mask.view(1, 1, C, C)

                attn_w = F.softmax(logits, dim=-1)
                out_g = torch.matmul(attn_w.to(self.dtype), v_all.unsqueeze(1))
                out_heads.append(out_g)

                if record_stats:
                    a_cur_h.append(attn_w[:, :, :, M:])
                    if prev_block_slice is not None:
                        s0, s1 = prev_block_slice
                        a_prev_h.append(attn_w[:, :, :, s0:s1])

            attn_out = torch.cat(out_heads, dim=1)
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, C, self.H_q * self.d)
            attn_out = attn_mod.o_proj(attn_out)

            h = h + attn_out
            h = h + layer.mlp(layer.post_attention_layernorm(h))

            if record_stats:
                attn_cur_list.append(torch.cat(a_cur_h, dim=1))
                if prev_block_slice is not None:
                    attn_prev_list.append(torch.cat(a_prev_h, dim=1))

        logits_out = None
        if compute_logits:
            h_final = self.model.model.norm(h)
            logits_out = self.model.lm_head(h_final).float()

        data = None
        if record_stats:
            data = {
                "k_post": k_post_list,
                "k_pre": k_pre_list,
                "v": v_list,
                "q_post": q_post_list,
                "q_pre": q_pre_list,
                "h_in_norm": h_in_norm_list,
                "attn_cur": attn_cur_list,
                "attn_prev": attn_prev_list if prev_block_slice is not None else None,
            }
        return logits_out, data

    def _assemble_prefix_batch(self, B: int, k_sink, v_sink, exact_blocks, k_comp, v_comp, b_comp):
        k_pref = [[None] * self.H_kv for _ in range(self.L)]
        v_pref = [[None] * self.H_kv for _ in range(self.L)]
        b_pref = [[None] * self.H_kv for _ in range(self.L)]

        ex_len = sum(eb[1][0].shape[2] for eb in exact_blocks)
        fixed_len = self.s_sink + ex_len

        for l in range(self.L):
            for kh in range(self.H_kv):
                max_c = max(k_comp[bi][l][kh].shape[0] for bi in range(B))
                M_tot = fixed_len + max_c

                kp = torch.zeros((B, M_tot, self.d), dtype=self.dtype, device=DEVICE)
                vp = torch.zeros((B, M_tot, self.d), dtype=self.dtype, device=DEVICE)
                bp = torch.full((B, M_tot), float("-inf"), dtype=torch.float32, device=DEVICE)

                kp[:, : self.s_sink, :] = k_sink[l][:, kh, :, :]
                vp[:, : self.s_sink, :] = v_sink[l][:, kh, :, :]
                bp[:, : self.s_sink] = 0.0

                cur = self.s_sink
                for _, ek, ev in exact_blocks:
                    el = ek[l].shape[2]
                    kp[:, cur : cur + el, :] = ek[l][:, kh, :, :]
                    vp[:, cur : cur + el, :] = ev[l][:, kh, :, :]
                    bp[:, cur : cur + el] = 0.0
                    cur += el

                if max_c > 0:
                    for bi in range(B):
                        kc = k_comp[bi][l][kh]
                        mc = kc.shape[0]
                        if mc > 0:
                            kp[bi, fixed_len : fixed_len + mc, :] = kc
                            vp[bi, fixed_len : fixed_len + mc, :] = v_comp[bi][l][kh]
                            bp[bi, fixed_len : fixed_len + mc] = b_comp[bi][l][kh]

                k_pref[l][kh] = kp
                v_pref[l][kh] = vp
                b_pref[l][kh] = bp
        return k_pref, v_pref, b_pref, fixed_len

    @torch.no_grad()
    def stream_batch(
        self,
        batch_ids: List[List[int]],
        compressor: Optional[Callable[[BlockContext], CompressedBlock]],
        rate: int,
        return_final_caches: bool = False,
        verify_budget: bool = True,
        return_logits: bool = True,
        logits_start_pos: int = 0,
        logits_dtype: torch.dtype = torch.float32,
    ):
        t_start = time.perf_counter()
        B = len(batch_ids)
        T = len(batch_ids[0])
        ids_t = torch.tensor(batch_ids, dtype=torch.long, device=DEVICE)

        k_empty = [[torch.empty((B, 0, self.d), dtype=self.dtype, device=DEVICE) for _ in range(self.H_kv)] for _ in range(self.L)]
        v_empty = [[torch.empty((B, 0, self.d), dtype=self.dtype, device=DEVICE) for _ in range(self.H_kv)] for _ in range(self.L)]
        b_empty = [[torch.empty((B, 0), dtype=torch.float32, device=DEVICE) for _ in range(self.H_kv)] for _ in range(self.L)]

        need_sink_lg = return_logits and (self.s_sink > logits_start_pos)
        sink_logits, sink_data = self._run_chunk_batch(
            ids_t[:, : self.s_sink], 0, k_empty, v_empty, b_empty, record_stats=True, compute_logits=need_sink_lg
        )
        all_logits_cpu = []
        if need_sink_lg:
            s0 = max(0, logits_start_pos)
            all_logits_cpu.append(sink_logits[:, s0:, :].to(device="cpu", dtype=logits_dtype))
        del sink_logits

        k_sink = sink_data["k_post"]
        v_sink = sink_data["v"]

        k_comp = [[[torch.empty((0, self.d), dtype=self.dtype, device=DEVICE) for _ in range(self.H_kv)] for _ in range(self.L)] for _ in range(B)]
        v_comp = [[[torch.empty((0, self.d), dtype=self.dtype, device=DEVICE) for _ in range(self.H_kv)] for _ in range(self.L)] for _ in range(B)]
        b_comp = [[[torch.empty((0,), dtype=torch.float32, device=DEVICE) for _ in range(self.H_kv)] for _ in range(self.L)] for _ in range(B)]

        pending_compressed: Dict[int, List[CompressedBlock]] = {}
        exact_blocks: List[Tuple[int, List[torch.Tensor], List[torch.Tensor]]] = []
        prev_block_info: Optional[Tuple[int, Dict]] = None
        stream_states = [{} for _ in range(B)]

        compress_time_s = 0.0
        num_compressed = 0
        verified_budgets = []
        H_total = self.L * self.H_kv
        budget = (self.block_size * H_total) // rate

        pos = self.s_sink
        block_idx = 0

        while pos < T:
            c_end = min(T, pos + self.block_size)
            C = c_end - pos

            while len(exact_blocks) > self.window_blocks:
                evict_bidx, _, _ = exact_blocks.pop(0)
                cb_list = pending_compressed.pop(evict_bidx)
                for bi in range(B):
                    cb = cb_list[bi]
                    for l in range(self.L):
                        for kh in range(self.H_kv):
                            k_comp[bi][l][kh] = torch.cat([k_comp[bi][l][kh], cb.k_tilde[l][kh]], dim=0)
                            v_comp[bi][l][kh] = torch.cat([v_comp[bi][l][kh], cb.v_tilde[l][kh]], dim=0)
                            b_comp[bi][l][kh] = torch.cat([b_comp[bi][l][kh], cb.beta[l][kh]], dim=0)

            k_pref, v_pref, b_pref, fixed_len = self._assemble_prefix_batch(
                B, k_sink, v_sink, exact_blocks, k_comp, v_comp, b_comp
            )
            prev_slice = (fixed_len - self.block_size, fixed_len) if (prev_block_info is not None and C == self.block_size) else None
            need_lg = return_logits and (c_end > logits_start_pos)
            chunk_logits, chunk_data = self._run_chunk_batch(
                ids_t[:, pos:c_end], pos, k_pref, v_pref, b_pref,
                prev_block_slice=prev_slice, record_stats=True, compute_logits=need_lg,
            )
            if need_lg:
                sl = max(0, logits_start_pos - pos)
                all_logits_cpu.append(chunk_logits[:, sl:, :].to(device="cpu", dtype=logits_dtype))
            del chunk_logits

            if prev_block_info is not None and C == self.block_size:
                pb_idx, pb_data = prev_block_info
                cb_list = []
                if rate == 1:
                    for bi in range(B):
                        k_t = [[pb_data["k_post"][l][bi, kh] for kh in range(self.H_kv)] for l in range(self.L)]
                        v_t = [[pb_data["v"][l][bi, kh] for kh in range(self.H_kv)] for l in range(self.L)]
                        b_t = [[torch.zeros((self.block_size,), dtype=torch.float32, device=DEVICE) for kh in range(self.H_kv)] for l in range(self.L)]
                        cb = CompressedBlock(k_t, v_t, b_t)
                        if verify_budget:
                            verified_budgets.append(verify_compressed_block(cb, self.L, self.H_kv, self.d, budget))
                        cb_list.append(cb)
                        num_compressed += 1
                else:
                    # Keep tensors on GPU in float32 for blazing-fast GPU matmuls!
                    q_win_gpu = [torch.cat([pb_data["q_post"][l], chunk_data["q_post"][l]], dim=2).float() for l in range(self.L)]
                    q_pre_gpu = [torch.cat([pb_data["q_pre"][l], chunk_data["q_pre"][l]], dim=2).float() for l in range(self.L)]
                    attn_gpu = [torch.cat([pb_data["attn_cur"][l], chunk_data["attn_prev"][l]], dim=2) for l in range(self.L)]
                    h_win_gpu = [torch.cat([pb_data["h_in_norm"][l], chunk_data["h_in_norm"][l]], dim=1) for l in range(self.L)]
                    k_post_f = [x.float() for x in pb_data["k_post"]]
                    k_pre_f = [x.float() for x in pb_data["k_pre"]]
                    v_f = [x.float() for x in pb_data["v"]]

                    for bi in range(B):
                        ctx = BlockContext(
                            block_idx=pb_idx,
                            n=self.block_size,
                            num_layers=self.L,
                            num_kv_heads=self.H_kv,
                            num_q_heads=self.H_q,
                            head_dim=self.d,
                            budget=budget,
                            rate=rate,
                            k_post=[x[bi] for x in k_post_f],
                            k_pre=[x[bi] for x in k_pre_f],
                            v=[x[bi] for x in v_f],
                            h_in_norm=[x[bi] for x in pb_data["h_in_norm"]],
                            q_win=[x[bi] for x in q_win_gpu],
                            q_pre_win=[x[bi] for x in q_pre_gpu],
                            attn_block=[x[bi] for x in attn_gpu],
                            h_norm_win=[x[bi] for x in h_win_gpu],
                            model_info=self.info,
                            stream_state=stream_states[bi],
                        )
                        tc0 = time.perf_counter()
                        cb = compressor(ctx)
                        compress_time_s += time.perf_counter() - tc0
                        if verify_budget:
                            verified_budgets.append(verify_compressed_block(cb, self.L, self.H_kv, self.d, budget))
                        cb_list.append(cb)
                        num_compressed += 1
                pending_compressed[pb_idx] = cb_list

            exact_blocks.append((block_idx, chunk_data["k_post"], chunk_data["v"]))
            prev_block_info = (block_idx, chunk_data) if C == self.block_size else None
            pos = c_end
            block_idx += 1

        out = {
            "logits": torch.cat(all_logits_cpu, dim=1) if return_logits else None,
            "compress_time_s": compress_time_s,
            "total_time_s": time.perf_counter() - t_start,
            "num_compressed_blocks": num_compressed,
            "verified_budgets": verified_budgets,
        }

        if return_final_caches:
            while len(exact_blocks) > self.window_blocks:
                evict_bidx, _, _ = exact_blocks.pop(0)
                if evict_bidx in pending_compressed:
                    cb_list = pending_compressed.pop(evict_bidx)
                    for bi in range(B):
                        cb = cb_list[bi]
                        for l in range(self.L):
                            for kh in range(self.H_kv):
                                k_comp[bi][l][kh] = torch.cat([k_comp[bi][l][kh], cb.k_tilde[l][kh]], dim=0)
                                v_comp[bi][l][kh] = torch.cat([v_comp[bi][l][kh], cb.v_tilde[l][kh]], dim=0)
                                b_comp[bi][l][kh] = torch.cat([b_comp[bi][l][kh], cb.beta[l][kh]], dim=0)

            caches = []
            for bi in range(B):
                kp_s = [[None] * self.H_kv for _ in range(self.L)]
                vp_s = [[None] * self.H_kv for _ in range(self.L)]
                bp_s = [[None] * self.H_kv for _ in range(self.L)]
                for l in range(self.L):
                    for kh in range(self.H_kv):
                        ks = [k_sink[l][bi, kh]] + [eb[1][l][bi, kh] for eb in exact_blocks] + [k_comp[bi][l][kh]]
                        vs = [v_sink[l][bi, kh]] + [eb[2][l][bi, kh] for eb in exact_blocks] + [v_comp[bi][l][kh]]
                        bs = [torch.zeros((self.s_sink,), dtype=torch.float32, device=DEVICE)] + [
                            torch.zeros((eb[1][l].shape[2],), dtype=torch.float32, device=DEVICE) for eb in exact_blocks
                        ] + [b_comp[bi][l][kh]]
                        kp_s[l][kh] = torch.cat(ks, dim=0).unsqueeze(0)
                        vp_s[l][kh] = torch.cat(vs, dim=0).unsqueeze(0)
                        bp_s[l][kh] = torch.cat(bs, dim=0).unsqueeze(0)
                caches.append((kp_s, vp_s, bp_s, T))
            out["final_caches"] = caches
        return out

    @torch.no_grad()
    def run_continuation_single(self, cache_tuple, cont_ids: List[int]) -> torch.Tensor:
        kp, vp, bp, pos_start = cache_tuple
        ids_t = torch.tensor([cont_ids], dtype=torch.long, device=DEVICE)
        logits, _ = self._run_chunk_batch(ids_t, pos_start, kp, vp, bp, record_stats=False, compute_logits=True)
        return logits[0]

    @torch.no_grad()
    def greedy_generate_from_cache(self, cache_tuple, prompt_ids: List[int], n_new: int) -> Tuple[List[int], List[torch.Tensor]]:
        kp_0, vp_0, bp_0, pos_start = cache_tuple
        kp = [[kp_0[l][kh] for kh in range(self.H_kv)] for l in range(self.L)]
        vp = [[vp_0[l][kh] for kh in range(self.H_kv)] for l in range(self.L)]
        bp = [[bp_0[l][kh] for kh in range(self.H_kv)] for l in range(self.L)]

        ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)
        logits, data = self._run_chunk_batch(ids_t, pos_start, kp, vp, bp, record_stats=True, compute_logits=True)
        pos = pos_start + len(prompt_ids)
        z_p = torch.zeros((1, len(prompt_ids)), dtype=torch.float32, device=DEVICE)
        for l in range(self.L):
            for kh in range(self.H_kv):
                kp[l][kh] = torch.cat([kp[l][kh], data["k_post"][l][:, kh]], dim=1)
                vp[l][kh] = torch.cat([vp[l][kh], data["v"][l][:, kh]], dim=1)
                bp[l][kh] = torch.cat([bp[l][kh], z_p], dim=1)

        gen_ids = []
        step_logits = [logits[0, -1]]
        next_tok = int(logits[0, -1].argmax())
        gen_ids.append(next_tok)
        z_1 = torch.zeros((1, 1), dtype=torch.float32, device=DEVICE)
        for _ in range(n_new - 1):
            t_in = torch.tensor([[next_tok]], dtype=torch.long, device=DEVICE)
            lg, d_step = self._run_chunk_batch(t_in, pos, kp, vp, bp, record_stats=True, compute_logits=True)
            pos += 1
            for l in range(self.L):
                for kh in range(self.H_kv):
                    kp[l][kh] = torch.cat([kp[l][kh], d_step["k_post"][l][:, kh]], dim=1)
                    vp[l][kh] = torch.cat([vp[l][kh], d_step["v"][l][:, kh]], dim=1)
                    bp[l][kh] = torch.cat([bp[l][kh], z_1], dim=1)
            step_logits.append(lg[0, -1])
            next_tok = int(lg[0, -1].argmax())
            gen_ids.append(next_tok)
        return gen_ids, step_logits


def kl_and_agree(logits_full: torch.Tensor, logits_comp: torch.Tensor, start_pos: int, chunk: int = 512):
    N = logits_full.shape[0] - start_pos
    kl_sum = 0.0
    ag_sum = 0.0
    for s in range(start_pos, logits_full.shape[0], chunk):
        e = min(logits_full.shape[0], s + chunk)
        lf = logits_full[s:e].to(device=DEVICE, dtype=torch.float32)
        lc = logits_comp[s:e].to(device=DEVICE, dtype=torch.float32)
        log_pf = F.log_softmax(lf, dim=-1)
        log_pc = F.log_softmax(lc, dim=-1)
        pf = torch.exp(log_pf)
        kl_sum += float((pf * (log_pf - log_pc)).sum())
        ag_sum += float((lf.argmax(dim=-1) == lc.argmax(dim=-1)).float().sum())
    return (kl_sum / N) * 1000.0, (ag_sum / N) * 100.0


# ---------------------------------------------------------------------------
# Fast Numba FASTGREEDY MAP-DPP
# ---------------------------------------------------------------------------

@numba.njit
def _fastgreedy_dpp_batch(q_all: np.ndarray, S_all: np.ndarray, E_alloc: np.ndarray, lam: float):
    H, n = q_all.shape
    max_E = 1
    for r in range(H):
        if E_alloc[r] > max_E:
            max_E = E_alloc[r]
    out = np.full((H, max_E), -1, dtype=np.int64)

    for r in range(H):
        K_need = E_alloc[r]
        q2_mean = 0.0
        for i in range(n):
            q2_mean += q_all[r, i] * q_all[r, i]
        q_scale = math.sqrt(q2_mean / n) + 1e-12

        L = np.empty((n, n), dtype=np.float64)
        d2 = np.empty(n, dtype=np.float64)
        for i in range(n):
            qi = q_all[r, i] / q_scale
            for j in range(n):
                L[i, j] = qi * S_all[r, i, j] * (q_all[r, j] / q_scale)
            d2[i] = L[i, i]

        c_mat = np.zeros((K_need, n), dtype=np.float64)
        used = np.zeros(n, dtype=np.bool_)

        for step in range(K_need):
            best_j = -1
            best_val = -1.0
            for i in range(n):
                if not used[i] and d2[i] > best_val:
                    best_val = d2[i]
                    best_j = i
            if best_j < 0:
                for i in range(n):
                    if not used[i]:
                        best_j = i
                        best_val = 0.0
                        break
            out[r, step] = best_j
            used[best_j] = True
            if best_val <= 1e-12:
                continue
            inv_denom = 1.0 / math.sqrt(best_val + lam)
            for i in range(n):
                dot = 0.0
                for p in range(step):
                    dot += c_mat[p, best_j] * c_mat[p, i]
                e_i = (L[best_j, i] - dot) * inv_denom
                c_mat[step, i] = e_i
                nv = d2[i] - e_i * e_i
                d2[i] = nv if nv > 0.0 else 0.0
    return out


# ---------------------------------------------------------------------------
# GPU-Accelerated Feature/Score Context Builder (CPU ONLY for tiny chol/solve/eigh!)
# ---------------------------------------------------------------------------

_Z_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}


def _get_z(n_half: int, d: int) -> torch.Tensor:
    key = (n_half, d)
    if key not in _Z_CACHE:
        g = torch.Generator().manual_seed(4242)
        _Z_CACHE[key] = torch.randn((n_half, d), generator=g, dtype=torch.float32).to(DEVICE)
    return _Z_CACHE[key]


def build_shared_context(
    ctx: BlockContext,
    need_q_all: bool = True,
    need_spectral: bool = False,
    need_dpp: bool = False,
    n_real: int = 36,
    n_eb_half: int = 18,
) -> Dict[str, torch.Tensor]:
    L, H_kv, g, n, d = (
        ctx.num_layers,
        ctx.num_kv_heads,
        ctx.num_q_heads // ctx.num_kv_heads,
        ctx.n,
        ctx.head_dim,
    )
    H = L * H_kv
    tau = ctx.model_info["scaling"]

    attn_la = torch.stack([a[:, n:, :] for a in ctx.attn_block], dim=0).view(H, g, n, n)
    alpha_blk_la = attn_la.sum(dim=-1)          # [H, g, n]
    block_mass_la = alpha_blk_la.mean(dim=(1, 2))  # [H]
    a_obs = attn_la.mean(dim=(1, 2))            # [H, n] — full-context softmax attention!

    out = {"a_obs": a_obs, "block_mass_la": block_mass_la}
    if not (need_q_all or need_spectral or need_dpp):
        return out

    K_all = torch.cat(ctx.k_post, dim=0)     # [H, n, d] GPU
    K_pre = torch.cat(ctx.k_pre, dim=0)
    V_all = torch.cat(ctx.v, dim=0)

    Q_all = torch.stack(ctx.q_win, dim=0).view(H, g, 2 * n, d)
    Q_b1 = Q_all[:, :, :n, :].reshape(H, g * n, d)
    Q_b2 = Q_all[:, :, n:, :].reshape(H, g * n, d)
    Q_cat = torch.cat([Q_b1, Q_b2], dim=1)

    G_wo_all = ctx.model_info["wo_grams"].view(H, g, d, d)
    M_O = G_wo_all.mean(dim=1)
    h_blk_norm = torch.stack([ctx.h_in_norm[l].mean().clamp_min(1e-6) for l in range(L)], dim=0)
    h_blk_norm = h_blk_norm.repeat_interleave(H_kv, dim=0)
    M_O_rel = M_O / (h_blk_norm.view(H, 1, 1) ** 2)
    wv_rel = torch.sqrt(torch.einsum("hnd,hde,hne->hn", V_all, M_O_rel, V_all).clamp_min(1e-12))

    h_q_la = torch.stack([ctx.h_norm_win[l][n:].clamp_min(1e-6) for l in range(L)], dim=0)
    h_q_la = h_q_la.repeat_interleave(H_kv, dim=0)
    wv_per_m = torch.sqrt(torch.einsum("hnd,hgde,hne->hgn", V_all, G_wo_all, V_all).clamp_min(1e-12))
    s_mqt = attn_la * (wv_per_m.unsqueeze(2) / h_q_la.view(H, 1, n, 1))
    s_max = s_mqt.amax(dim=(1, 2))
    out["s_max"] = s_max

    # Empirical-Bayes shrunk Gaussian query prior on GPU
    lw_shrink = 0.25
    eb_weight = 0.35
    m1 = Q_b1.mean(dim=1)
    m2 = Q_b2.mean(dim=1)
    mu_cur = Q_cat.mean(dim=1)
    Qc = Q_cat - mu_cur.unsqueeze(1)
    S_cur = torch.bmm(Qc.transpose(1, 2), Qc) / max(1, Q_cat.shape[1] - 1)

    if "q_ema_batch" in ctx.stream_state:
        mu_prev, S_prev = ctx.stream_state["q_ema_batch"]
        mu_raw = 0.5 * mu_cur + 0.5 * mu_prev
        S_raw = 0.5 * S_cur + 0.5 * S_prev
    else:
        mu_raw, S_raw = mu_cur, S_cur
    ctx.stream_state["q_ema_batch"] = (mu_raw.detach().clone(), S_raw.detach().clone())

    rho = ((m1 * m2).sum(dim=-1) / (m1.norm(dim=-1).clamp_min(1e-6) * m2.norm(dim=-1).clamp_min(1e-6))).clamp(0.0, 1.0)
    mu_eb = rho.unsqueeze(-1) * mu_raw
    tr_s = S_raw.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / d
    eye_d = torch.eye(d, dtype=torch.float32, device=DEVICE).unsqueeze(0)
    dm = m2 - m1
    Sigma_eb = (
        (1.0 - lw_shrink) * S_raw
        + (lw_shrink * tr_s.clamp_min(1e-4)).view(H, 1, 1) * eye_d
        + (1.0 - rho ** 2).view(H, 1, 1) * torch.bmm(mu_raw.unsqueeze(2), mu_raw.unsqueeze(1))
        + 0.5 * torch.bmm(dm.unsqueeze(2), dm.unsqueeze(1))
    )
    Sigma_eb = 0.5 * (Sigma_eb + Sigma_eb.transpose(1, 2)) + (1e-3 * tr_s.clamp_min(1e-3)).view(H, 1, 1) * eye_d

    if need_q_all:
        log_ea = tau * torch.bmm(K_all, mu_eb.unsqueeze(2)).squeeze(-1) + 0.5 * (tau ** 2) * torch.einsum(
            "hnd,hde,hne->hn", K_all, Sigma_eb, K_all
        )
        ea_prob = F.softmax(log_ea, dim=-1)
        s_norm = s_max / s_max.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        ea_w = ea_prob * wv_rel
        ea_norm = ea_w / ea_w.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        p_obs = 0.5 * s_norm + 0.5 * ea_norm

        Kc = K_pre - K_pre.mean(dim=1, keepdim=True)
        Gk = torch.bmm(Kc, Kc.transpose(1, 2))  # GPU
        lam_k = 0.05 * (Kc.pow(2).sum(dim=(1, 2)) / n).clamp_min(1e-6)
        # Tiny CPU solve (100% immune to T4 cuSOLVER bug, ~1ms!)
        Gk_cpu = Gk.cpu()
        eye_n_cpu = torch.eye(n, dtype=torch.float32).unsqueeze(0)
        lev = torch.linalg.solve(Gk_cpu + lam_k.cpu().view(H, 1, 1) * eye_n_cpu, Gk_cpu).diagonal(dim1=-2, dim2=-1).clamp(1e-6, 1.0).to(DEVICE)
        cov_raw = torch.sqrt(lev) * (wv_rel / wv_rel.mean(dim=-1, keepdim=True).clamp_min(1e-8))
        p_cov = cov_raw / cov_raw.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        out["q_all"] = 0.5 * p_obs + 0.5 * p_cov

    if need_dpp:
        k2 = K_pre.pow(2).sum(dim=-1)
        D2 = (k2.unsqueeze(2) + k2.unsqueeze(1) - 2.0 * torch.bmm(K_pre, K_pre.transpose(1, 2))).clamp_min(0.0)
        med_d2 = D2.reshape(H, -1).median(dim=-1).values.clamp_min(1e-6)
        S_all = torch.exp(-D2 / (0.75 * med_d2.view(H, 1, 1)))
        S_all.diagonal(dim1=-2, dim2=-1).fill_(1.0)
        out["S_all"] = S_all

    if need_spectral:
        idx_real = torch.linspace(0, g * n - 1, n_real, device=DEVICE).long()
        Q_real = Q_b2[:, idx_real, :]
        alpha_real = alpha_blk_la.reshape(H, g * n)[:, idx_real]
        w_real = alpha_real + 0.15 * alpha_real.mean(dim=-1, keepdim=True).clamp_min(1e-4)
        w_real = w_real / w_real.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        # Tiny CPU cholesky (~0.8ms, immune to T4 cuSOLVER bug!)
        Sig_cpu = Sigma_eb.cpu()
        L_chol_cpu, info_chol = torch.linalg.cholesky_ex(Sig_cpu)
        if (info_chol != 0).any():
            bad = info_chol != 0
            Sig_cpu[bad] = Sig_cpu[bad] + 0.05 * tr_s.cpu()[bad].clamp_min(1e-2).view(-1, 1, 1) * torch.eye(d).unsqueeze(0)
            L_chol_cpu = torch.linalg.cholesky(Sig_cpu)
        L_chol = L_chol_cpu.to(DEVICE)

        Z = _get_z(n_eb_half, d)
        dz = torch.einsum("md,hed->hme", Z, L_chol)
        Q_eb = torch.cat([mu_eb.unsqueeze(1) + dz, mu_eb.unsqueeze(1) - dz], dim=1)
        Theta = torch.cat([Q_real, Q_eb], dim=1)
        w_eb = torch.full((H, 2 * n_eb_half), eb_weight / (2 * n_eb_half), dtype=torch.float32, device=DEVICE)
        w_probe = torch.cat([(1.0 - eb_weight) * w_real, w_eb], dim=1)

        logits = torch.bmm(Theta, K_all.transpose(1, 2)) * tau
        lse_blk = torch.logsumexp(logits, dim=-1)
        A = torch.exp(logits - lse_blk.unsqueeze(-1))

        out["V"] = V_all
        out["M_O_rel"] = M_O_rel
        out["w_probe"] = w_probe
        out["A"] = A

    return out


# ---------------------------------------------------------------------------
# Allocators (ALL enforce exact sum_r E_r == B, 1 <= E_r <= n)
# ---------------------------------------------------------------------------

def allocate_uniform(H: int, n: int, B: int) -> np.ndarray:
    base = B // H
    extra = B - base * H
    return np.array([base + (1 if r < extra else 0) for r in range(H)], dtype=np.int64)


def _global_topk_alloc(mat: torch.Tensor, B: int, min_per_head: int = 1) -> np.ndarray:
    """Rank mat[r, t] globally across heads with min_per_head floor."""
    H, n = mat.shape
    m_sorted, _ = torch.sort(mat, dim=-1, descending=True)
    rem_B = B - H * min_per_head
    if rem_B <= 0:
        return np.full(H, min_per_head, dtype=np.int64)
    sub = m_sorted[:, min_per_head:].reshape(-1)
    if rem_B < sub.numel():
        top_idx = torch.topk(sub, rem_B, largest=True, sorted=False).indices.cpu().numpy()
    else:
        top_idx = np.arange(sub.numel(), dtype=np.int64)
    counts = np.bincount(top_idx // (n - min_per_head), minlength=H)
    return (min_per_head + counts).astype(np.int64)


def allocate_adakv_fullctx(a_obs: torch.Tensor, B: int, min_per_head: int = 1) -> np.ndarray:
    """
    TRUE Ada-KV (Feng et al. 2024, Theorem 1):
    a_obs[r, t] = mean_{q in b+1, m in Q(r)} alpha_{q, t}^m is ALREADY L1-normalized
    over the full causal KV cache (sum_{all past t} alpha = 1.0), so its sum over block b
    equals block_mass_la[r] <= 1.0! Global top-B minimizes global L1 lost attention mass.
    """
    return _global_topk_alloc(a_obs.clamp_min(0.0), B, min_per_head=min_per_head)


def allocate_adakv_block_l1(score_mat: torch.Tensor, B: int, min_per_head: int = 1) -> np.ndarray:
    """Within-block L1-normalized allocation (inflates local/sink heads to sum=1; diagnostic)."""
    H, n = score_mat.shape
    sc = score_mat.clamp_min(0.0)
    denom = sc.sum(dim=-1, keepdim=True)
    p = torch.where(denom > 1e-12, sc / denom.clamp_min(1e-12), torch.full_like(sc, 1.0 / n))
    return _global_topk_alloc(p, B, min_per_head=min_per_head)


def allocate_adakv_sqrtmass(a_obs: torch.Tensor, block_mass_la: torch.Tensor, B: int,
                            mass_floor: float = 0.04, mass_power: float = 0.5, min_per_head: int = 1) -> np.ndarray:
    """
    Matched-floor Ada-KV control: weights within-block L1-normalized attention by
    block_mass_la.clamp_min(0.04)^0.5 — matching SpectralTail's exact head-mass scaling
    with ZERO eigendecomposition or value-Gram!
    """
    H, n = a_obs.shape
    sc = a_obs.clamp_min(0.0)
    denom = sc.sum(dim=-1, keepdim=True)
    p_blk = torch.where(denom > 1e-12, sc / denom.clamp_min(1e-12), torch.full_like(sc, 1.0 / n))
    head_w = block_mass_la.clamp_min(mass_floor) ** mass_power
    return _global_topk_alloc(p_blk * head_w.unsqueeze(-1), B, min_per_head=min_per_head)


def allocate_spectral_tail(bc: Dict[str, torch.Tensor], B: int, mass_floor: float = 0.04, mass_power: float = 0.5) -> np.ndarray:
    V = bc["V"]
    M_O = bc["M_O_rel"]
    A = bc["A"]
    w_p = bc["w_probe"]
    H, n, d = V.shape

    Y_out = torch.bmm(A, V)
    gamma2 = (w_p * torch.einsum("hmd,hde,hme->hm", Y_out, M_O, Y_out)).sum(dim=-1)
    V_gram = torch.bmm(torch.bmm(V, M_O), V.transpose(1, 2)) + gamma2.view(H, 1, 1)

    head_w = bc["block_mass_la"].clamp_min(mass_floor) ** mass_power
    Aw = torch.sqrt(w_p * head_w.unsqueeze(1)).unsqueeze(-1) * A
    K_resp = torch.bmm(Aw.transpose(1, 2), Aw)

    C_all = 0.5 * (K_resp * V_gram + (K_resp * V_gram).transpose(1, 2))
    # Tiny CPU eigvalsh (~2ms, immune to T4 cuSOLVER!)
    eigs = torch.linalg.eigvalsh(C_all.cpu()).flip(dims=[-1]).clamp_min(0.0).numpy()

    rem_B = B - H
    sub = eigs[:, 1:n]
    flat = sub.reshape(-1)
    if rem_B < flat.size:
        top_idx = np.argpartition(-flat, rem_B - 1)[:rem_B]
    else:
        top_idx = np.arange(flat.size)
    counts = np.bincount(top_idx // (n - 1), minlength=H)
    return (1 + counts).astype(np.int64)


# ---------------------------------------------------------------------------
# Faithful RoPE-Aware + Value-Norm Expected Attention (Devoto et al. 2025)
# ---------------------------------------------------------------------------

def compute_expected_attention_rope_vnorm(ctx: BlockContext) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (ea_within_scores [H, n], ea_alloc_scores [H, n]):
      - ea_prob: pre-RoPE Gaussian MGF averaged over 12 future RoPE relative lags [n..max_lag]
      - ea_within_scores = ea_prob * ||W_O v_t|| (proper value-norm weighting!)
      - ea_alloc_scores  = ea_prob * block_mass_la (proper full-context head-mass scaling!)
    """
    L, H_kv, g, n, d = ctx.num_layers, ctx.num_kv_heads, ctx.num_q_heads // ctx.num_kv_heads, ctx.n, ctx.head_dim
    H = L * H_kv
    tau = ctx.model_info["scaling"]
    cos_lags = ctx.model_info["cos_lags"]
    sin_lags = ctx.model_info["sin_lags"]

    K_pre = torch.cat(ctx.k_pre, dim=0)
    V_all = torch.cat(ctx.v, dim=0)
    Q_pre = torch.stack(ctx.q_pre_win, dim=0).view(H, g, 2 * n, d).reshape(H, g * 2 * n, d)
    attn_la = torch.stack([a[:, n:, :] for a in ctx.attn_block], dim=0).view(H, g, n, n)
    block_mass_la = attn_la.sum(dim=-1).mean(dim=(1, 2))  # [H]

    mu = Q_pre.mean(dim=1)
    Qc = Q_pre - mu.unsqueeze(1)
    Sigma = torch.bmm(Qc.transpose(1, 2), Qc) / max(1, Q_pre.shape[1] - 1)

    max_lag = min(cos_lags.shape[0] - 1, max(16 * n, 1024))
    lags = torch.linspace(n, max_lag, 12, device=DEVICE).long()
    cos_g = cos_lags[lags]
    sin_g = -sin_lags[lags]

    ea_prob_acc = torch.zeros((H, n), dtype=torch.float32, device=DEVICE)
    for li in range(len(lags)):
        k_rot = apply_rope_single(K_pre, cos_g[li].view(1, 1, d), sin_g[li].view(1, 1, d))
        mean_t = tau * torch.bmm(k_rot, mu.unsqueeze(2)).squeeze(-1)
        var_t = 0.5 * (tau ** 2) * torch.einsum("hnd,hde,hne->hn", k_rot, Sigma, k_rot)
        ea_prob_acc += F.softmax(mean_t + var_t, dim=-1)
    ea_prob = ea_prob_acc / len(lags)

    G_wo_all = ctx.model_info["wo_grams"].view(H, g, d, d)
    M_O = G_wo_all.mean(dim=1)
    wv_norm = torch.sqrt(torch.einsum("hnd,hde,hne->hn", V_all, M_O, V_all).clamp_min(1e-12))
    within_sc = ea_prob * wv_norm
    alloc_sc = ea_prob * block_mass_la.unsqueeze(-1)
    return within_sc, alloc_sc


# ---------------------------------------------------------------------------
# Unified Pure-Eviction Compressor Factory
# ---------------------------------------------------------------------------

def _pack_eviction(ctx: BlockContext, E_alloc: np.ndarray, sel_mat: np.ndarray) -> CompressedBlock:
    L, H_kv = ctx.num_layers, ctx.num_kv_heads
    dtype = ctx.model_info["dtype"]
    k_t = [[None] * H_kv for _ in range(L)]
    v_t = [[None] * H_kv for _ in range(L)]
    b_t = [[None] * H_kv for _ in range(L)]
    for l in range(L):
        for kh in range(H_kv):
            r = l * H_kv + kh
            E_r = int(E_alloc[r])
            idx = sorted(int(sel_mat[r, i]) for i in range(E_r))
            idx_t = torch.tensor(idx, dtype=torch.long, device=DEVICE)
            k_t[l][kh] = ctx.k_post[l][kh].index_select(0, idx_t).to(dtype)
            v_t[l][kh] = ctx.v[l][kh].index_select(0, idx_t).to(dtype)
            b_t[l][kh] = torch.zeros((E_r,), dtype=torch.float32, device=DEVICE)
    return CompressedBlock(k_t, v_t, b_t)


def make_factorial_eviction(alloc: str, selector: str, score_source: str = "q_all", dpp_lam: float = 0.05) -> Callable[[BlockContext], CompressedBlock]:
    need_spectral = (alloc == "spectral_tail")
    need_dpp = (selector == "dpp")
    need_q_all = (score_source == "q_all") or (alloc == "raw_global_read") or (score_source == "s_max")

    def compress(ctx: BlockContext) -> CompressedBlock:
        H = ctx.num_layers * ctx.num_kv_heads
        n = ctx.n
        B = ctx.budget

        if alloc in ("ea_uniform", "ea_adakv"):
            within_sc, alloc_sc = compute_expected_attention_rope_vnorm(ctx)
            E_alloc = allocate_uniform(H, n, B) if alloc == "ea_uniform" else allocate_adakv_fullctx(alloc_sc, B, min_per_head=1)
            scores_np = within_sc.cpu().numpy()
            max_E = int(E_alloc.max())
            sel_mat = np.full((H, max_E), -1, dtype=np.int64)
            for r in range(H):
                k_need = int(E_alloc[r])
                sel_mat[r, :k_need] = np.argsort(-scores_np[r])[:k_need]
            return _pack_eviction(ctx, E_alloc, sel_mat)

        bc = build_shared_context(ctx, need_q_all=need_q_all, need_spectral=need_spectral, need_dpp=need_dpp)
        if alloc == "uniform":
            E_alloc = allocate_uniform(H, n, B)
        elif alloc == "adakv_block_l1":
            E_alloc = allocate_adakv_block_l1(bc["a_obs"], B, min_per_head=1)
        elif alloc == "adakv_fullctx":
            E_alloc = allocate_adakv_fullctx(bc["a_obs"], B, min_per_head=1)
        elif alloc == "adakv_sqrtmass":
            E_alloc = allocate_adakv_sqrtmass(bc["a_obs"], bc["block_mass_la"], B, mass_floor=0.04, mass_power=0.5, min_per_head=1)
        elif alloc == "spectral_tail":
            E_alloc = allocate_spectral_tail(bc, B, mass_floor=0.04, mass_power=0.5)
        elif alloc == "raw_global_read":
            E_alloc = _global_topk_alloc(bc["s_max"], B, min_per_head=1)
        else:
            raise ValueError(alloc)

        sc_t = bc[score_source]
        if selector == "dpp":
            q_np = sc_t.cpu().numpy().astype(np.float64)
            S_np = bc["S_all"].cpu().numpy().astype(np.float64)
            sel_mat = _fastgreedy_dpp_batch(q_np, S_np, E_alloc, dpp_lam)
        elif selector == "topk":
            sc_np = sc_t.cpu().numpy()
            max_E = int(E_alloc.max())
            sel_mat = np.full((H, max_E), -1, dtype=np.int64)
            for r in range(H):
                k_need = int(E_alloc[r])
                sel_mat[r, :k_need] = np.argsort(-sc_np[r])[:k_need]
        else:
            raise ValueError(selector)

        return _pack_eviction(ctx, E_alloc, sel_mat)
    return compress


# ---------------------------------------------------------------------------
# Strictly Disjoint Held-Out Data Builders (WikiText-103 test parquet only!)
# ---------------------------------------------------------------------------

TEST_NAMES = [
    "Arthur", "Carol", "Daniel", "Ellen", "George", "Hannah", "Isaac", "Karen",
    "Lucas", "Martha", "Nathan", "Olivia", "Philip", "Rachel", "Samuel", "Thomas",
    "Walter", "Martin", "Robert", "Edward", "Clara", "Henry", "Julia", "Simon",
]
TEST_OBJS = [
    "wolf", "bear", "deer", "duck", "goat", "lion", "frog", "bird",
    "castle", "forest", "island", "mirror", "silver", "golden", "orange", "cherry",
    "hammer", "shield", "candle", "violin", "anchor", "harbor", "planet", "garden",
]


def load_wikitext_test_texts() -> List[str]:
    url = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/test-00000-of-00001.parquet"
    ds = load_dataset("parquet", data_files=url, split="train")
    texts = [t for t in ds["text"] if len(t.strip()) > 40 and not t.strip().startswith("=")]
    print(f"[data] Loaded WikiText-103 test parquet: {len(texts)} non-empty paragraphs", flush=True)
    return texts


def build_randomized_retrieval_suite_135m(tok, all_ids: List[int], n_haystacks: int = 48,
                                          facts_per_haystack: int = 4, seq_len: int = 1028,
                                          s_sink: int = 4, block_size: int = 64, window_blocks: int = 2):
    names = [n for n in TEST_NAMES if len(tok.encode(" " + n, add_special_tokens=False)) == 1]
    objs = [o for o in TEST_OBJS if len(tok.encode(" " + o, add_special_tokens=False)) == 1]
    assert len(names) >= 12 and len(objs) >= 12

    rng = np.random.RandomState(20261229)
    max_fact_end = seq_len - (window_blocks + 1) * block_size - 8
    min_fact_start = s_sink + 16
    items, all_depths = [], []

    for h_idx in range(n_haystacks):
        base = h_idx * (seq_len + 64)
        bg = list(all_ids[base : base + seq_len + 100])
        n_perm = rng.choice(len(names), size=facts_per_haystack, replace=False)
        o_perm = rng.choice(len(objs), size=facts_per_haystack, replace=False)
        facts = [(names[n_perm[i]], objs[o_perm[i]]) for i in range(facts_per_haystack)]

        while True:
            pos_cand = np.sort(rng.randint(min_fact_start, max_fact_end - 24, size=facts_per_haystack))
            if np.all(np.diff(pos_cand) >= 48):
                break

        hay_ids, cursor, fact_spans = [], 0, []
        for fi, (name, obj) in enumerate(facts):
            target_p = int(pos_cand[fi])
            add_bg = max(0, target_p - len(hay_ids))
            hay_ids.extend(bg[cursor : cursor + add_bg])
            cursor += add_bg
            f_str = f"\nThe secret word for {name} is {obj}.\n"
            f_ids = tok.encode(f_str, add_special_tokens=False)
            s0 = len(hay_ids)
            hay_ids.extend(f_ids)
            s1 = len(hay_ids)
            assert s1 <= max_fact_end
            fact_spans.append((s0, s1))
            all_depths.append(s0 / seq_len)

        hay_ids.extend(bg[cursor : cursor + (seq_len - len(hay_ids))])
        assert len(hay_ids) == seq_len

        queries = []
        for qi, (name, obj) in enumerate(facts):
            d1_n, d1_o = facts[(qi + 1) % facts_per_haystack]
            d2_n, d2_o = facts[(qi + 2) % facts_per_haystack]
            q_str = (
                f"\nThe secret word for {d1_n} is {d1_o}."
                f"\nThe secret word for {d2_n} is {d2_o}."
                f"\nThe secret word for {name} is"
            )
            q_ids = tok.encode(q_str, add_special_tokens=False)
            ans_id = tok.encode(" " + obj, add_special_tokens=False)[0]
            queries.append({"name": name, "obj": obj, "q_ids": q_ids, "ans_id": ans_id,
                            "depth_frac": float(fact_spans[qi][0] / seq_len)})
        items.append({"haystack_idx": h_idx, "hay_ids": hay_ids, "queries": queries})
    return items, all_depths


def build_ruler_passkey_suite_4k(tok, all_ids: List[int], n_haystacks: int = 32,
                                 needles_per_haystack: int = 2, seq_len: int = 4104,
                                 s_sink: int = 8, block_size: int = 128, window_blocks: int = 2):
    stride = seq_len + 64
    avail = (len(all_ids) - 128) // stride
    assert avail >= n_haystacks, f"Insufficient test tokens: {len(all_ids)} ({avail} haystacks)"

    rng = np.random.RandomState(20264096)
    max_pos = seq_len - (window_blocks + 1) * block_size - 40
    min_pos = s_sink + 128
    items, all_depths = [], []

    for h_idx in range(n_haystacks):
        base = h_idx * stride
        bg = list(all_ids[base : base + seq_len + 128])
        n_perm = rng.choice(len(TEST_NAMES), size=needles_per_haystack, replace=False)
        needles = [(TEST_NAMES[n_perm[i]], f"{int(rng.randint(10000, 99999))}") for i in range(needles_per_haystack)]

        while True:
            pos_cand = np.sort(rng.randint(min_pos, max_pos - 40, size=needles_per_haystack))
            if np.all(np.diff(pos_cand) >= 256):
                break

        hay_ids, cursor, spans = [], 0, []
        for ni, (name, code) in enumerate(needles):
            target_p = int(pos_cand[ni])
            add_bg = max(0, target_p - len(hay_ids))
            hay_ids.extend(bg[cursor : cursor + add_bg])
            cursor += add_bg
            n_str = f"\n[MEMO] The special passkey for {name} is {code}. Remember this passkey.\n"
            n_ids = tok.encode(n_str, add_special_tokens=False)
            s0 = len(hay_ids)
            hay_ids.extend(n_ids)
            s1 = len(hay_ids)
            assert s1 <= max_pos
            spans.append((s0, s1))
            all_depths.append(s0 / seq_len)

        hay_ids.extend(bg[cursor : cursor + (seq_len - len(hay_ids))])
        assert len(hay_ids) == seq_len

        queries = []
        for qi, (name, code) in enumerate(needles):
            q_str = (
                f"\n\nQuestion: Based on the memos in the text above, what is the special 5-digit passkey for {name}?"
                f"\nAnswer: The special passkey for {name} is "
            )
            q_ids = tok.encode(q_str, add_special_tokens=False)
            code_ids = tok.encode(code, add_special_tokens=False)
            queries.append({"name": name, "code": code, "q_ids": q_ids, "code_ids": code_ids,
                            "depth_frac": float(spans[qi][0] / seq_len)})
        items.append({"haystack_idx": h_idx, "hay_ids": hay_ids, "queries": queries})
    return items, all_depths


# ---------------------------------------------------------------------------
# Bootstrap Statistics
# ---------------------------------------------------------------------------

def summary_with_tails(vals: np.ndarray) -> Dict:
    return {
        "mean": float(np.mean(vals)),
        "se": float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0,
        "median": float(np.median(vals)),
        "p95": float(np.percentile(vals, 95)),
        "worst_max": float(np.max(vals)),
        "worst_min": float(np.min(vals)),
        "n": int(len(vals)),
    }


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 12345) -> Dict:
    rng = np.random.RandomState(seed)
    n = len(a)
    diff = a - b
    idx = rng.randint(0, n, size=(n_boot, n))
    boot_diff = diff[idx].mean(axis=1)
    boot_a = a[idx].mean(axis=1)
    boot_b = b[idx].mean(axis=1)
    boot_rel = (boot_a - boot_b) / np.maximum(np.abs(boot_b), 1e-12) * 100.0
    lo_d, hi_d = np.percentile(boot_diff, [2.5, 97.5])
    lo_r, hi_r = np.percentile(boot_rel, [2.5, 97.5])
    return {
        "delta_mean": float(diff.mean()),
        "delta_ci95": [float(lo_d), float(hi_d)],
        "rel_pct": float((a.mean() - b.mean()) / max(abs(b.mean()), 1e-12) * 100.0),
        "rel_ci95": [float(lo_r), float(hi_r)],
        "wins_a_lower": int(np.sum(a < b)),
        "wins_a_higher": int(np.sum(a > b)),
        "ties": int(np.sum(a == b)),
        "n_units": int(n),
    }


def single_arm_bootstrap_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 54321) -> List[float]:
    rng = np.random.RandomState(seed)
    n = len(vals)
    idx = rng.randint(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


# ---------------------------------------------------------------------------
# Part 1A: SmolLM2-135M Clean Attribution Factorial + References
# ---------------------------------------------------------------------------

def run_part_1a(wt_texts: List[str]) -> Dict:
    print("\n" + "=" * 78, flush=True)
    print("PART 1A: SmolLM2-135M Clean Attribution Factorial (R=8, R=16)", flush=True)
    print("=" * 78, flush=True)

    model, tok, info = load_model_and_info("HuggingFaceTB/SmolLM2-135M", DTYPE_135M)
    runner = StreamingKVRunner(info, s_sink=4, block_size=64, window_blocks=2)

    all_ids = []
    for t in wt_texts:
        all_ids.extend(tok.encode(t + "\n", add_special_tokens=False))
    SEQ_LEN = 1028
    stride = SEQ_LEN + 64
    n_lm = 32
    lm_passages = [all_ids[i * stride : i * stride + SEQ_LEN] for i in range(n_lm)]
    hay_pool = all_ids[n_lm * stride + 1024 :]
    ret_items, ret_depths = build_randomized_retrieval_suite_135m(
        tok, hay_pool, n_haystacks=48, facts_per_haystack=4, seq_len=SEQ_LEN,
        s_sink=4, block_size=64, window_blocks=2,
    )
    assert len(set(tuple(p[:32]) for p in lm_passages) & set(tuple(it["hay_ids"][:32]) for it in ret_items)) == 0

    # 1. Identity sanity check FIRST
    with torch.no_grad():
        bare_logits = model(torch.tensor(lm_passages[:2], dtype=torch.long, device=DEVICE)).logits.float().cpu()
    res_id = runner.stream_batch(lm_passages[:2], None, rate=1, verify_budget=True, return_logits=True, logits_start_pos=0)
    id_max_diff = float((bare_logits - res_id["logits"]).abs().max())
    id_kl0, id_ag0 = kl_and_agree(bare_logits[0], res_id["logits"][0], start_pos=256)
    id_kl1, id_ag1 = kl_and_agree(bare_logits[1], res_id["logits"][1], start_pos=256)
    id_kl, id_ag = 0.5 * (id_kl0 + id_kl1), 0.5 * (id_ag0 + id_ag1)
    print(f"[1A sanity] R=1 Batched Identity vs bare model: max_abs_diff={id_max_diff:.2e}, KL*1e3={id_kl:.6f}, agree={id_ag:.2f}%", flush=True)
    assert id_kl < 1e-4 and id_max_diff < 5e-4
    del bare_logits, res_id
    torch.cuda.empty_cache()

    BS_LM, BS_HAY = 8, 16
    t0 = time.perf_counter()
    ret_ref_hits_by_hay, ret_ref_probs_by_hay = [], []
    for i in range(0, len(ret_items), BS_HAY):
        batch_it = ret_items[i : i + BS_HAY]
        rh = runner.stream_batch([it["hay_ids"] for it in batch_it], None, rate=1,
                                 return_final_caches=True, verify_budget=False, return_logits=False)
        for it, cache in zip(batch_it, rh["final_caches"]):
            h_hits, h_probs = [], []
            for q in it["queries"]:
                ql = runner.run_continuation_single(cache, q["q_ids"])[-1]
                p = F.softmax(ql, dim=-1)
                h_hits.append(int(int(ql.argmax()) == q["ans_id"]))
                h_probs.append(float(p[q["ans_id"]]))
            ret_ref_hits_by_hay.append(float(np.mean(h_hits) * 100.0))
            ret_ref_probs_by_hay.append(float(np.mean(h_probs)))
        del rh
        torch.cuda.empty_cache()
    print(f"[1A ref] 48 haystacks (192 queries) ready in {time.perf_counter()-t0:.1f}s | "
          f"Full-cache RetRec={np.mean(ret_ref_hits_by_hay):.1f}%, RetP={np.mean(ret_ref_probs_by_hay):.3f}, "
          f"depth range=[{min(ret_depths):.2f}, {max(ret_depths):.2f}]", flush=True)

    # Warmup Numba
    _ = runner.stream_batch([lm_passages[0][:200]], make_factorial_eviction("spectral_tail", "dpp"),
                            rate=8, verify_budget=True, return_logits=False)

    arms = [
        # Clean 5x2 Factorial (exact same q_all & S_all!)
        ("Uniform + topk",          make_factorial_eviction("uniform",         "topk", "q_all")),
        ("Uniform + DPP",           make_factorial_eviction("uniform",         "dpp",  "q_all")),
        ("AdaKV_BlockL1 + topk",    make_factorial_eviction("adakv_block_l1",  "topk", "q_all")),
        ("AdaKV_FullCtx + topk",    make_factorial_eviction("adakv_fullctx",   "topk", "q_all")),
        ("AdaKV_FullCtx + DPP",     make_factorial_eviction("adakv_fullctx",   "dpp",  "q_all")),
        ("AdaKV_SqrtMass + topk",   make_factorial_eviction("adakv_sqrtmass",  "topk", "q_all")),
        ("AdaKV_SqrtMass + DPP",    make_factorial_eviction("adakv_sqrtmass",  "dpp",  "q_all")),
        ("SpectralTail + topk",     make_factorial_eviction("spectral_tail",   "topk", "q_all")),
        ("SpectralTail + DPP",      make_factorial_eviction("spectral_tail",   "dpp",  "q_all")),
        # Pure reference baselines
        ("AdaKV_PureAttn",          make_factorial_eviction("adakv_fullctx",   "topk", "a_obs")),
        ("ExpectedAttn_Unif",       make_factorial_eviction("ea_uniform",      "topk", "ea")),
        ("ExpectedAttn_AdaKV",      make_factorial_eviction("ea_adakv",        "topk", "ea")),
        ("RawGlobal_Read_BugCtrl",  make_factorial_eviction("raw_global_read", "topk", "s_max")),
    ]

    lm_store = {r: {nm: {"kls": [], "ags": [], "comp_t": 0.0, "n_blks": 0, "budget_ok": True} for nm, _ in arms} for r in (8, 16)}
    t_lm0 = time.perf_counter()
    for i in range(0, len(lm_passages), BS_LM):
        batch_p = lm_passages[i : i + BS_LM]
        ref_out = runner.stream_batch(batch_p, None, rate=1, verify_budget=False,
                                      return_logits=True, logits_start_pos=256, logits_dtype=torch.float32)
        ref_lgs = ref_out["logits"]
        del ref_out
        for rate in (8, 16):
            expected_b = (64 * 90) // rate
            for nm, comp in arms:
                r = runner.stream_batch(batch_p, comp, rate=rate, verify_budget=True,
                                        return_logits=True, logits_start_pos=256, logits_dtype=torch.float32)
                st = lm_store[rate][nm]
                st["comp_t"] += r["compress_time_s"]
                st["n_blks"] += r["num_compressed_blocks"]
                if any(b != expected_b for b in r["verified_budgets"]):
                    st["budget_ok"] = False
                for bi in range(len(batch_p)):
                    kl, ag = kl_and_agree(ref_lgs[bi], r["logits"][bi], start_pos=0)
                    st["kls"].append(kl)
                    st["ags"].append(ag)
                del r
        del ref_lgs
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [1A LM progress] {min(i + BS_LM, len(lm_passages))}/{len(lm_passages)} passages done ({time.perf_counter()-t_lm0:.0f}s)", flush=True)

    results_by_rate = {}
    contrasts_by_rate = {}

    for rate in (8, 16):
        expected_b = (64 * 90) // rate
        print(f"\n--- Part 1A Results at R={rate} (exact budget B={expected_b}/blk) ---", flush=True)
        arm_res = {}
        for name, comp in arms:
            t_arm = time.perf_counter()
            st = lm_store[rate][name]
            lm_kls, lm_ags = st["kls"], st["ags"]
            comp_t, n_blks, budget_ok = st["comp_t"], st["n_blks"], st["budget_ok"]

            hay_recalls, hay_probs = [], []
            for i in range(0, len(ret_items), BS_HAY):
                batch_it = ret_items[i : i + BS_HAY]
                rh = runner.stream_batch([it["hay_ids"] for it in batch_it], comp, rate=rate,
                                         return_final_caches=True, verify_budget=True, return_logits=False)
                comp_t += rh["compress_time_s"]
                n_blks += rh["num_compressed_blocks"]
                if any(b != expected_b for b in rh["verified_budgets"]):
                    budget_ok = False
                for it, cache in zip(batch_it, rh["final_caches"]):
                    h_hits, h_probs = [], []
                    for q in it["queries"]:
                        ql = runner.run_continuation_single(cache, q["q_ids"])[-1]
                        p = F.softmax(ql, dim=-1)
                        h_hits.append(int(int(ql.argmax()) == q["ans_id"]))
                        h_probs.append(float(p[q["ans_id"]]))
                    hay_recalls.append(float(np.mean(h_hits) * 100.0))
                    hay_probs.append(float(np.mean(h_probs)))
                del rh
                torch.cuda.empty_cache()

            lm_kl_arr = np.array(lm_kls)
            hay_rec_arr = np.array(hay_recalls)
            hay_prob_arr = np.array(hay_probs)
            ms_blk = 1000.0 * comp_t / max(1, n_blks)
            rec_ci = single_arm_bootstrap_ci(hay_rec_arr)
            kl_ci = single_arm_bootstrap_ci(lm_kl_arr)

            arm_res[name] = {
                "budget_exact_verified": budget_ok,
                "lm_kl": {**summary_with_tails(lm_kl_arr), "ci95": kl_ci},
                "lm_agree_mean": float(np.mean(lm_ags)),
                "ret_recall": {**summary_with_tails(hay_rec_arr), "ci95_haystack": rec_ci},
                "ret_prob": summary_with_tails(hay_prob_arr),
                "ms_per_block": float(ms_blk),
                "wall_s": float(time.perf_counter() - t_arm),
                "per_passage_kl": lm_kls,
                "per_haystack_recall": hay_recalls,
                "per_haystack_prob": hay_probs,
            }
            print(f"  {name:24s} | LM KL={lm_kl_arr.mean():6.1f} (med {np.median(lm_kl_arr):5.1f}, p95 {np.percentile(lm_kl_arr,95):5.1f}) "
                  f"| RetRec={hay_rec_arr.mean():5.1f}% [{rec_ci[0]:4.1f},{rec_ci[1]:4.1f}] (min {hay_rec_arr.min():3.0f}%) "
                  f"| P={hay_prob_arr.mean():.3f} | {ms_blk:4.1f}ms/blk ({time.perf_counter()-t_arm:.0f}s)", flush=True)

        results_by_rate[str(rate)] = arm_res

        pairs = [
            ("SpectralTail + DPP",    "AdaKV_FullCtx + DPP",    "Spectral vs TRUE AdaKV_FullCtx (both DPP)"),
            ("SpectralTail + topk",   "AdaKV_FullCtx + topk",   "Spectral vs TRUE AdaKV_FullCtx (both topk)"),
            ("SpectralTail + DPP",    "AdaKV_SqrtMass + DPP",   "Spectral vs AdaKV_SqrtMass (both DPP)"),
            ("SpectralTail + topk",   "AdaKV_SqrtMass + topk",  "Spectral vs AdaKV_SqrtMass (both topk)"),
            ("AdaKV_FullCtx + DPP",   "AdaKV_FullCtx + topk",   "DPP vs topk (under TRUE AdaKV_FullCtx)"),
            ("AdaKV_SqrtMass + DPP",  "AdaKV_SqrtMass + topk",  "DPP vs topk (under AdaKV_SqrtMass)"),
            ("SpectralTail + DPP",    "SpectralTail + topk",    "DPP vs topk (under SpectralTail)"),
            ("Uniform + DPP",         "Uniform + topk",         "DPP vs topk (under Uniform)"),
            ("AdaKV_FullCtx + topk",  "Uniform + topk",         "TRUE AdaKV_FullCtx vs Uniform (both topk)"),
            ("AdaKV_FullCtx + topk",  "AdaKV_BlockL1 + topk",   "TRUE AdaKV_FullCtx vs BlockL1 (both topk)"),
            ("AdaKV_FullCtx + topk",  "RawGlobal_Read_BugCtrl", "TRUE AdaKV_FullCtx vs Prior RawGlobal Bug"),
            ("SpectralTail + DPP",    "AdaKV_PureAttn",         "Spectral+DPP vs Textbook AdaKV"),
            ("AdaKV_FullCtx + DPP",   "AdaKV_PureAttn",         "AdaKV_FullCtx+DPP(q_all) vs Textbook AdaKV"),
            ("SpectralTail + DPP",    "ExpectedAttn_AdaKV",     "Spectral+DPP vs ExpectedAttn_AdaKV"),
        ]
        c_map = {}
        print(f"  [Paired Contrasts at R={rate}]", flush=True)
        for a_nm, b_nm, label in pairs:
            a, b = arm_res[a_nm], arm_res[b_nm]
            kl_c = paired_bootstrap_ci(np.array(a["per_passage_kl"]), np.array(b["per_passage_kl"]))
            rec_c = paired_bootstrap_ci(np.array(a["per_haystack_recall"]), np.array(b["per_haystack_recall"]))
            prob_c = paired_bootstrap_ci(np.array(a["per_haystack_prob"]), np.array(b["per_haystack_prob"]))
            c_map[f"{a_nm}__vs__{b_nm}"] = {"label": label, "lm_kl": kl_c, "ret_recall": rec_c, "ret_prob": prob_c}
            print(f"    {label:46s} | KL: {kl_c['delta_mean']:+6.1f} [{kl_c['delta_ci95'][0]:+5.1f},{kl_c['delta_ci95'][1]:+5.1f}] ({kl_c['rel_pct']:+5.1f}%) "
                  f"| Ret: {rec_c['delta_mean']:+5.1f}pp [{rec_c['delta_ci95'][0]:+5.1f},{rec_c['delta_ci95'][1]:+5.1f}]", flush=True)
        contrasts_by_rate[str(rate)] = c_map

    del model, runner, info
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_id": "HuggingFaceTB/SmolLM2-135M",
        "seq_len": SEQ_LEN,
        "s_sink": 4,
        "block_size": 64,
        "window_blocks": 2,
        "n_lm_passages": len(lm_passages),
        "n_ret_haystacks": len(ret_items),
        "n_ret_queries": len(ret_depths),
        "depth_summary": summary_with_tails(np.array(ret_depths)),
        "identity_sanity": {"max_abs_diff": id_max_diff, "kl_1e3": id_kl, "agree_pct": id_ag},
        "full_cache_ref": {
            "ret_recall_mean": float(np.mean(ret_ref_hits_by_hay)),
            "ret_prob_mean": float(np.mean(ret_ref_probs_by_hay)),
        },
        "results": results_by_rate,
        "paired_contrasts": contrasts_by_rate,
    }


# ---------------------------------------------------------------------------
# Part 1B: Qwen/Qwen2.5-1.5B-Instruct at 4K Context (R=8, R=16)
# ---------------------------------------------------------------------------

def run_part_1b(wt_texts: List[str]) -> Dict:
    print("\n" + "=" * 78, flush=True)
    print("PART 1B: Qwen/Qwen2.5-1.5B-Instruct 4K-Context Scale Test (R=8, R=16)", flush=True)
    print("=" * 78, flush=True)

    model, tok, info = load_model_and_info("Qwen/Qwen2.5-1.5B-Instruct", DTYPE_15B)
    S_SINK, BLK, WBLKS = 8, 128, 2
    SEQ_LEN = S_SINK + 32 * BLK  # 4104 tokens
    runner = StreamingKVRunner(info, s_sink=S_SINK, block_size=BLK, window_blocks=WBLKS)

    all_test_ids = []
    for t in wt_texts:
        all_test_ids.extend(tok.encode(t + "\n", add_special_tokens=False))
    stride = SEQ_LEN + 64
    n_lm = 16
    lm_passages = [all_test_ids[i * stride : i * stride + SEQ_LEN] for i in range(n_lm)]
    hay_pool = all_test_ids[n_lm * stride + 1024 :]
    n_hay = min(32, (len(hay_pool) - 128) // stride)
    print(f"[1B data] total test toks={len(all_test_ids)}, LM={n_lm}x{SEQ_LEN}, hay_pool={len(hay_pool)} -> {n_hay} haystacks", flush=True)
    ret_items, ret_depths = build_ruler_passkey_suite_4k(
        tok, hay_pool, n_haystacks=n_hay, needles_per_haystack=2, seq_len=SEQ_LEN,
        s_sink=S_SINK, block_size=BLK, window_blocks=WBLKS,
    )
    assert len(set(tuple(p[:32]) for p in lm_passages) & set(tuple(it["hay_ids"][:32]) for it in ret_items)) == 0

    # 1. Identity sanity check FIRST
    with torch.no_grad():
        bare_logits = model(torch.tensor([lm_passages[0]], dtype=torch.long, device=DEVICE)).logits[0, 512:].float().cpu()
    res_id = runner.stream_batch([lm_passages[0]], None, rate=1, verify_budget=True,
                                 return_logits=True, logits_start_pos=512, logits_dtype=torch.float32)
    id_max_diff = float((bare_logits - res_id["logits"][0]).abs().max())
    id_kl, id_ag = kl_and_agree(bare_logits, res_id["logits"][0], start_pos=0)
    print(f"[1B sanity] R=1 Identity (4104 toks) vs bare model: max_abs_diff={id_max_diff:.2e}, "
          f"KL*1e3={id_kl:.6f}, agree={id_ag:.2f}%, time={res_id['total_time_s']:.2f}s", flush=True)
    assert id_kl < 0.1 and id_ag > 99.0, f"1B Identity FAILED: kl={id_kl}, agree={id_ag}"
    del bare_logits, res_id
    gc.collect()
    torch.cuda.empty_cache()

    BS_LM, BS_HAY = 2, 4
    t0 = time.perf_counter()
    ret_ref_em_by_hay, ret_ref_prob_by_hay = [], []
    for i in range(0, len(ret_items), BS_HAY):
        batch_it = ret_items[i : i + BS_HAY]
        rh = runner.stream_batch([it["hay_ids"] for it in batch_it], None, rate=1,
                                 return_final_caches=True, verify_budget=False, return_logits=False)
        for it, cache in zip(batch_it, rh["final_caches"]):
            h_em, h_prob = [], []
            for q in it["queries"]:
                gen_ids, step_lgs = runner.greedy_generate_from_cache(cache, q["q_ids"], len(q["code_ids"]))
                gen_str = tok.decode(gen_ids, skip_special_tokens=True).strip()
                h_em.append(int(gen_str.startswith(q["code"])))
                lp_sum = sum(float(F.log_softmax(slg, dim=-1)[cid]) for slg, cid in zip(step_lgs, q["code_ids"]))
                h_prob.append(math.exp(lp_sum / len(q["code_ids"])))
            ret_ref_em_by_hay.append(float(np.mean(h_em) * 100.0))
            ret_ref_prob_by_hay.append(float(np.mean(h_prob)))
        del rh
        torch.cuda.empty_cache()
    print(f"[1B ref] {len(ret_items)} haystacks ({len(ret_depths)} passkeys) ready in {time.perf_counter()-t0:.1f}s | "
          f"Full-cache Passkey EM={np.mean(ret_ref_em_by_hay):.1f}%, P={np.mean(ret_ref_prob_by_hay):.3f}, "
          f"depth range=[{min(ret_depths):.2f}, {max(ret_depths):.2f}]", flush=True)

    arms = [
        ("Uniform + topk",        make_factorial_eviction("uniform",        "topk", "q_all")),
        ("AdaKV_PureAttn",        make_factorial_eviction("adakv_fullctx",  "topk", "a_obs")),
        ("AdaKV_FullCtx + topk",  make_factorial_eviction("adakv_fullctx",  "topk", "q_all")),
        ("AdaKV_FullCtx + DPP",   make_factorial_eviction("adakv_fullctx",  "dpp",  "q_all")),
        ("AdaKV_SqrtMass + topk", make_factorial_eviction("adakv_sqrtmass", "topk", "q_all")),
        ("AdaKV_SqrtMass + DPP",  make_factorial_eviction("adakv_sqrtmass", "dpp",  "q_all")),
        ("SpectralTail + topk",   make_factorial_eviction("spectral_tail",  "topk", "q_all")),
        ("SpectralTail + DPP",    make_factorial_eviction("spectral_tail",  "dpp",  "q_all")),
        ("ExpectedAttn_AdaKV",    make_factorial_eviction("ea_adakv",       "topk", "ea")),
    ]

    H_total = info["num_layers"] * info["num_kv_heads"]
    lm_store = {r: {nm: {"kls": [], "ags": [], "comp_t": 0.0, "n_blks": 0, "budget_ok": True} for nm, _ in arms} for r in (8, 16)}
    t_lm0 = time.perf_counter()
    for i in range(0, len(lm_passages), BS_LM):
        batch_p = lm_passages[i : i + BS_LM]
        ref_out = runner.stream_batch(batch_p, None, rate=1, verify_budget=False,
                                      return_logits=True, logits_start_pos=512, logits_dtype=torch.float16)
        ref_lgs = ref_out["logits"]
        del ref_out
        for rate in (8, 16):
            expected_b = (BLK * H_total) // rate
            for nm, comp in arms:
                r = runner.stream_batch(batch_p, comp, rate=rate, verify_budget=True,
                                        return_logits=True, logits_start_pos=512, logits_dtype=torch.float16)
                st = lm_store[rate][nm]
                st["comp_t"] += r["compress_time_s"]
                st["n_blks"] += r["num_compressed_blocks"]
                if any(b != expected_b for b in r["verified_budgets"]):
                    st["budget_ok"] = False
                for bi in range(len(batch_p)):
                    kl, ag = kl_and_agree(ref_lgs[bi], r["logits"][bi], start_pos=0)
                    st["kls"].append(kl)
                    st["ags"].append(ag)
                del r
                torch.cuda.empty_cache()
        del ref_lgs
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [1B LM progress] {min(i + BS_LM, len(lm_passages))}/{len(lm_passages)} passages done ({time.perf_counter()-t_lm0:.0f}s)", flush=True)

    results_by_rate = {}
    contrasts_by_rate = {}

    for rate in (8, 16):
        expected_b = (BLK * H_total) // rate
        print(f"\n--- Part 1B (Qwen2.5-1.5B-Instruct, 4K ctx) Results at R={rate} (exact B={expected_b}/blk) ---", flush=True)
        arm_res = {}
        for name, comp in arms:
            t_arm = time.perf_counter()
            st = lm_store[rate][name]
            lm_kls, lm_ags = st["kls"], st["ags"]
            comp_t, n_blks, budget_ok = st["comp_t"], st["n_blks"], st["budget_ok"]

            hay_ems, hay_probs = [], []
            for i in range(0, len(ret_items), BS_HAY):
                batch_it = ret_items[i : i + BS_HAY]
                rh = runner.stream_batch([it["hay_ids"] for it in batch_it], comp, rate=rate,
                                         return_final_caches=True, verify_budget=True, return_logits=False)
                comp_t += rh["compress_time_s"]
                n_blks += rh["num_compressed_blocks"]
                if any(b != expected_b for b in rh["verified_budgets"]):
                    budget_ok = False
                for it, cache in zip(batch_it, rh["final_caches"]):
                    h_em, h_prob = [], []
                    for q in it["queries"]:
                        gen_ids, step_lgs = runner.greedy_generate_from_cache(cache, q["q_ids"], len(q["code_ids"]))
                        gen_str = tok.decode(gen_ids, skip_special_tokens=True).strip()
                        h_em.append(int(gen_str.startswith(q["code"])))
                        lp_sum = sum(float(F.log_softmax(slg, dim=-1)[cid]) for slg, cid in zip(step_lgs, q["code_ids"]))
                        h_prob.append(math.exp(lp_sum / len(q["code_ids"])))
                    hay_ems.append(float(np.mean(h_em) * 100.0))
                    hay_probs.append(float(np.mean(h_prob)))
                del rh
                torch.cuda.empty_cache()

            lm_kl_arr = np.array(lm_kls)
            hay_em_arr = np.array(hay_ems)
            hay_prob_arr = np.array(hay_probs)
            ms_blk = 1000.0 * comp_t / max(1, n_blks)
            em_ci = single_arm_bootstrap_ci(hay_em_arr)
            kl_ci = single_arm_bootstrap_ci(lm_kl_arr)

            arm_res[name] = {
                "budget_exact_verified": budget_ok,
                "lm_kl": {**summary_with_tails(lm_kl_arr), "ci95": kl_ci},
                "lm_agree_mean": float(np.mean(lm_ags)),
                "passkey_em": {**summary_with_tails(hay_em_arr), "ci95_haystack": em_ci},
                "passkey_prob": summary_with_tails(hay_prob_arr),
                "ms_per_block": float(ms_blk),
                "wall_s": float(time.perf_counter() - t_arm),
                "per_passage_kl": lm_kls,
                "per_haystack_em": hay_ems,
                "per_haystack_prob": hay_probs,
            }
            print(f"  {name:22s} | LM KL={lm_kl_arr.mean():6.1f} (med {np.median(lm_kl_arr):5.1f}, p95 {np.percentile(lm_kl_arr,95):5.1f}) "
                  f"| PasskeyEM={hay_em_arr.mean():5.1f}% [{em_ci[0]:4.1f},{em_ci[1]:4.1f}] (min {hay_em_arr.min():3.0f}%) "
                  f"| P={hay_prob_arr.mean():.3f} | {ms_blk:4.1f}ms/blk ({time.perf_counter()-t_arm:.0f}s)", flush=True)

        results_by_rate[str(rate)] = arm_res

        pairs = [
            ("SpectralTail + DPP",   "AdaKV_FullCtx + DPP",   "Spectral vs TRUE AdaKV_FullCtx (both DPP)"),
            ("SpectralTail + topk",  "AdaKV_FullCtx + topk",  "Spectral vs TRUE AdaKV_FullCtx (both topk)"),
            ("SpectralTail + DPP",   "AdaKV_SqrtMass + DPP",  "Spectral vs AdaKV_SqrtMass (both DPP)"),
            ("SpectralTail + topk",  "AdaKV_SqrtMass + topk", "Spectral vs AdaKV_SqrtMass (both topk)"),
            ("AdaKV_FullCtx + DPP",  "AdaKV_FullCtx + topk",  "DPP vs topk (under TRUE AdaKV_FullCtx)"),
            ("AdaKV_SqrtMass + DPP", "AdaKV_SqrtMass + topk", "DPP vs topk (under AdaKV_SqrtMass)"),
            ("SpectralTail + DPP",   "SpectralTail + topk",   "DPP vs topk (under SpectralTail)"),
            ("AdaKV_FullCtx + topk", "Uniform + topk",        "TRUE AdaKV_FullCtx vs Uniform (both topk)"),
            ("SpectralTail + DPP",   "AdaKV_PureAttn",        "Spectral+DPP vs Textbook AdaKV"),
            ("AdaKV_FullCtx + DPP",  "AdaKV_PureAttn",        "AdaKV_FullCtx+DPP vs Textbook AdaKV"),
            ("SpectralTail + DPP",   "ExpectedAttn_AdaKV",    "Spectral+DPP vs ExpectedAttn_AdaKV"),
        ]
        c_map = {}
        print(f"  [Paired Contrasts at R={rate}]", flush=True)
        for a_nm, b_nm, label in pairs:
            a, b = arm_res[a_nm], arm_res[b_nm]
            kl_c = paired_bootstrap_ci(np.array(a["per_passage_kl"]), np.array(b["per_passage_kl"]))
            em_c = paired_bootstrap_ci(np.array(a["per_haystack_em"]), np.array(b["per_haystack_em"]))
            prob_c = paired_bootstrap_ci(np.array(a["per_haystack_prob"]), np.array(b["per_haystack_prob"]))
            c_map[f"{a_nm}__vs__{b_nm}"] = {"label": label, "lm_kl": kl_c, "passkey_em": em_c, "passkey_prob": prob_c}
            print(f"    {label:42s} | KL: {kl_c['delta_mean']:+6.1f} [{kl_c['delta_ci95'][0]:+5.1f},{kl_c['delta_ci95'][1]:+5.1f}] ({kl_c['rel_pct']:+5.1f}%) "
                  f"| EM: {em_c['delta_mean']:+5.1f}pp [{em_c['delta_ci95'][0]:+5.1f},{em_c['delta_ci95'][1]:+5.1f}]", flush=True)
        contrasts_by_rate[str(rate)] = c_map

    return {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "seq_len": SEQ_LEN,
        "s_sink": S_SINK,
        "block_size": BLK,
        "window_blocks": WBLKS,
        "n_lm_passages": len(lm_passages),
        "n_ret_haystacks": len(ret_items),
        "n_ret_queries": len(ret_depths),
        "depth_summary": summary_with_tails(np.array(ret_depths)),
        "identity_sanity": {"max_abs_diff": id_max_diff, "kl_1e3": id_kl, "agree_pct": id_ag},
        "full_cache_ref": {
            "passkey_em_mean": float(np.mean(ret_ref_em_by_hay)),
            "passkey_prob_mean": float(np.mean(ret_ref_prob_by_hay)),
        },
        "results": results_by_rate,
        "paired_contrasts": contrasts_by_rate,
    }


def main():
    t_all = time.perf_counter()
    wt_texts = load_wikitext_test_texts()

    out_1a = run_part_1a(wt_texts)
    out_1b = run_part_1b(wt_texts)

    payload = {
        "test": "killer_test_1_kv_eviction",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "total_wall_s": float(time.perf_counter() - t_all),
        "part_1a_smollm2_135m": out_1a,
        "part_1b_qwen25_1p5b_4k": out_1b,
    }
    print("\n===KT1_JSON_BEGIN===")
    print(json.dumps(payload))
    print("===KT1_JSON_END===", flush=True)


if __name__ == "__main__":
    main()
