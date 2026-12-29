#!/usr/bin/env python3
"""
Killer Test #1 — Part 1B: Real Scale Test on Qwen/Qwen2.5-1.5B-Instruct (4K Context, R=8 and R=16)

Memory-safe design for Colab T4 (15GB VRAM, 12.7GB system RAM):
  - Computes exact float32 KL & top-1 agreement ON THE FLY per 128-token chunk against
    preallocated fp16 reference logits (peak CPU RAM < 2.5GB, peak GPU VRAM < 5.5GB).
  - Evaluates 16 held-out WikiText-103 test LM passages (4104 tokens, pos [512, 4104) -> 57,472 preds)
    + 32 independent WikiText-103 test haystacks x 2 RULER 5-digit passkey needles = 64 queries
    at uniformly randomized depths [5%, 85%] (strictly inside compressed blocks).
  - Arms (exact same harness, exact verified entry budget B per block, pure eviction):
      1. Uniform + topk            (q_all)
      2. AdaKV_PureAttn            (textbook Ada-KV: full-ctx a_obs alloc + top-k on a_obs)
      3. AdaKV_FullCtx + topk      (true Ada-KV alloc + q_all top-k)
      4. AdaKV_FullCtx + DPP       (true Ada-KV alloc + Pre-RoPE MAP-DPP on q_all)
      5. AdaKV_OutNorm + topk      (output-norm-weighted Ada-KV: a_obs * ||W_O v_t||/||h||, zero eigendecomp!)
      6. AdaKV_OutNorm + DPP       (output-norm-weighted Ada-KV + Pre-RoPE MAP-DPP)
      7. SpectralTail + topk       (Spectral-Tail water-filling + q_all top-k)
      8. SpectralTail + DPP        (Spectral-Tail water-filling + Pre-RoPE MAP-DPP)
      9. ExpectedAttn_AdaKV        (faithful RoPE lag-averaged + ||W_O v_t|| Expected Attention)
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
DTYPE = torch.bfloat16 if CC_MAJOR >= 8 else (torch.float16 if torch.cuda.is_available() else torch.float32)

print(f"[env] device={DEVICE}, gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}, dtype={DTYPE}", flush=True)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    cos_u, sin_u = cos.unsqueeze(1), sin.unsqueeze(1)
    return (q * cos_u) + (rotate_half(q) * sin_u), (k * cos_u) + (rotate_half(k) * sin_u)


def apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    return (x * cos) + (rotate_half(x) * sin)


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
    k_post: List[torch.Tensor]
    k_pre: List[torch.Tensor]
    v: List[torch.Tensor]
    h_in_norm: List[torch.Tensor]
    q_win: List[torch.Tensor]
    q_pre_win: List[torch.Tensor]
    attn_block: List[torch.Tensor]
    h_norm_win: List[torch.Tensor]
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
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, low_cpu_mem_usage=True).to(DEVICE).eval()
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
        wo_grams.append(torch.einsum("mhd,mhe->mde", blocks, blocks))
    wo_grams_gpu = torch.stack(wo_grams, dim=0)

    dummy = torch.zeros((1, 1, cfg.hidden_size), dtype=dtype, device=DEVICE)
    max_lag_pos = torch.arange(0, 4096, dtype=torch.long, device=DEVICE).unsqueeze(0)
    cos_lags, sin_lags = model.model.rotary_emb(dummy, max_lag_pos)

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
        "cos_lags": cos_lags[0].float(),
        "sin_lags": sin_lags[0].float(),
    }
    print(f"[load] Ready in {time.perf_counter()-t0:.1f}s | L={L}, H_q={H_q}, H_kv={H_kv}, d={d}, H_total={L*H_kv}", flush=True)
    return model, tok, info


def verify_compressed_block(cb: CompressedBlock, num_layers: int, num_kv_heads: int,
                            head_dim: int, budget: int) -> int:
    total = 0
    for l in range(num_layers):
        for h in range(num_kv_heads):
            k = cb.k_tilde[l][h]
            E = k.shape[0]
            assert E >= 1 and k.shape == (E, head_dim)
            total += E
    assert total == budget, f"Budget mismatch: {total} != {budget}"
    return total


class StreamingKVRunner:
    def __init__(self, model_info: Dict, s_sink: int = 8, block_size: int = 128, window_blocks: int = 2):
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

        cur_mask = torch.triu(torch.full((C, C), float("-inf"), dtype=torch.float32, device=DEVICE), diagonal=1)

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

            attn_out = torch.cat(out_heads, dim=1).transpose(1, 2).contiguous().view(B, C, self.H_q * self.d)
            h = h + attn_mod.o_proj(attn_out)
            h = h + layer.mlp(layer.post_attention_layernorm(h))

            if record_stats:
                attn_cur_list.append(torch.cat(a_cur_h, dim=1))
                if prev_block_slice is not None:
                    attn_prev_list.append(torch.cat(a_prev_h, dim=1))

        logits_out = None
        if compute_logits:
            h_final = self.model.model.norm(h)
            logits_out = self.model.lm_head(h_final)  # [B, C, vocab] in model dtype (fp16)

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
        store_ref_logits: bool = False,
        eval_against_ref: Optional[torch.Tensor] = None,  # [B, T - logits_start_pos, vocab] CPU fp16
        logits_start_pos: int = 512,
    ):
        """
        Zero-RAM-explosion streaming:
          - If store_ref_logits=True: preallocates a SINGLE [B, T - logits_start_pos, vocab] fp16 CPU tensor.
          - If eval_against_ref is provided: computes exact float32 KL & top-1 agreement ON THE FLY
            per chunk on GPU without storing any compressed logits in RAM!
        """
        t_start = time.perf_counter()
        B = len(batch_ids)
        T = len(batch_ids[0])
        vocab_sz = self.model.config.vocab_size
        ids_t = torch.tensor(batch_ids, dtype=torch.long, device=DEVICE)

        ref_buf = None
        if store_ref_logits:
            ref_buf = torch.empty((B, T - logits_start_pos, vocab_sz), dtype=torch.float16, device="cpu")

        kl_sums = np.zeros(B, dtype=np.float64)
        ag_sums = np.zeros(B, dtype=np.float64)
        max_abs_diff = 0.0
        n_eval_pos = 0

        k_empty = [[torch.empty((B, 0, self.d), dtype=self.dtype, device=DEVICE) for _ in range(self.H_kv)] for _ in range(self.L)]
        v_empty = [[torch.empty((B, 0, self.d), dtype=self.dtype, device=DEVICE) for _ in range(self.H_kv)] for _ in range(self.L)]
        b_empty = [[torch.empty((B, 0), dtype=torch.float32, device=DEVICE) for _ in range(self.H_kv)] for _ in range(self.L)]

        need_any_lg = store_ref_logits or (eval_against_ref is not None)
        need_sink_lg = need_any_lg and (self.s_sink > logits_start_pos)
        sink_logits, sink_data = self._run_chunk_batch(
            ids_t[:, : self.s_sink], 0, k_empty, v_empty, b_empty, record_stats=True, compute_logits=need_sink_lg
        )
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
            need_lg = need_any_lg and (c_end > logits_start_pos)
            chunk_logits, chunk_data = self._run_chunk_batch(
                ids_t[:, pos:c_end], pos, k_pref, v_pref, b_pref,
                prev_block_slice=prev_slice, record_stats=True, compute_logits=need_lg,
            )
            if need_lg:
                sl = max(0, logits_start_pos - pos)
                dst0 = max(0, pos - logits_start_pos)
                sub_c = chunk_logits[:, sl:, :]  # [B, L_sub, vocab] on GPU
                L_sub = sub_c.shape[1]
                if store_ref_logits:
                    ref_buf[:, dst0 : dst0 + L_sub, :].copy_(sub_c.to(torch.float16).cpu())
                if eval_against_ref is not None:
                    # Exact float32 KL & agree on the fly on GPU!
                    for bi in range(B):
                        lf = eval_against_ref[bi, dst0 : dst0 + L_sub, :].to(device=DEVICE, dtype=torch.float32)
                        lc = sub_c[bi].float()
                        md = float((lf - lc).abs().max())
                        if md > max_abs_diff:
                            max_abs_diff = md
                        log_pf = F.log_softmax(lf, dim=-1)
                        log_pc = F.log_softmax(lc, dim=-1)
                        kl_sums[bi] += float((torch.exp(log_pf) * (log_pf - log_pc)).sum())
                        ag_sums[bi] += float((lf.argmax(dim=-1) == lc.argmax(dim=-1)).float().sum())
                    n_eval_pos += L_sub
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
            "ref_logits": ref_buf,
            "kls_1e3": [(kl_sums[bi] / max(1, n_eval_pos)) * 1000.0 for bi in range(B)] if eval_against_ref is not None else None,
            "agrees_pct": [(ag_sums[bi] / max(1, n_eval_pos)) * 100.0 for bi in range(B)] if eval_against_ref is not None else None,
            "max_abs_diff": max_abs_diff,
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
        step_logits = [logits[0, -1].float()]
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
            step_logits.append(lg[0, -1].float())
            next_tok = int(lg[0, -1].argmax())
            gen_ids.append(next_tok)
        return gen_ids, step_logits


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


_Z_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}


def _get_z(n_half: int, d: int) -> torch.Tensor:
    key = (n_half, d)
    if key not in _Z_CACHE:
        g = torch.Generator().manual_seed(4242)
        _Z_CACHE[key] = torch.randn((n_half, d), generator=g, dtype=torch.float32).to(DEVICE)
    return _Z_CACHE[key]


def build_shared_context(ctx: BlockContext, need_q_all: bool = True, need_spectral: bool = False,
                         need_dpp: bool = False, n_real: int = 36, n_eb_half: int = 18) -> Dict[str, torch.Tensor]:
    L, H_kv, g, n, d = ctx.num_layers, ctx.num_kv_heads, ctx.num_q_heads // ctx.num_kv_heads, ctx.n, ctx.head_dim
    H = L * H_kv
    tau = ctx.model_info["scaling"]

    attn_la = torch.stack([a[:, n:, :] for a in ctx.attn_block], dim=0).view(H, g, n, n)
    alpha_blk_la = attn_la.sum(dim=-1)
    block_mass_la = alpha_blk_la.mean(dim=(1, 2))
    a_obs = attn_la.mean(dim=(1, 2))

    out = {"a_obs": a_obs, "block_mass_la": block_mass_la}
    if not (need_q_all or need_spectral or need_dpp):
        return out

    K_all = torch.cat(ctx.k_post, dim=0)
    K_pre = torch.cat(ctx.k_pre, dim=0)
    V_all = torch.cat(ctx.v, dim=0)

    Q_all = torch.stack(ctx.q_win, dim=0).view(H, g, 2 * n, d)
    Q_b1 = Q_all[:, :, :n, :].reshape(H, g * n, d)
    Q_b2 = Q_all[:, :, n:, :].reshape(H, g * n, d)
    Q_cat = torch.cat([Q_b1, Q_b2], dim=1)

    G_wo_all = ctx.model_info["wo_grams"].view(H, g, d, d)
    M_O = G_wo_all.mean(dim=1)
    h_blk_norm = torch.stack([ctx.h_in_norm[l].mean().clamp_min(1e-6) for l in range(L)], dim=0).repeat_interleave(H_kv, dim=0)
    M_O_rel = M_O / (h_blk_norm.view(H, 1, 1) ** 2)
    wv_rel = torch.sqrt(torch.einsum("hnd,hde,hne->hn", V_all, M_O_rel, V_all).clamp_min(1e-12))
    out["wv_rel"] = wv_rel

    h_q_la = torch.stack([ctx.h_norm_win[l][n:].clamp_min(1e-6) for l in range(L)], dim=0).repeat_interleave(H_kv, dim=0)
    wv_per_m = torch.sqrt(torch.einsum("hnd,hgde,hne->hgn", V_all, G_wo_all, V_all).clamp_min(1e-12))
    s_mqt = attn_la * (wv_per_m.unsqueeze(2) / h_q_la.view(H, 1, n, 1))
    s_max = s_mqt.amax(dim=(1, 2))
    out["s_max"] = s_max

    lw_shrink, eb_weight = 0.25, 0.35
    m1, m2 = Q_b1.mean(dim=1), Q_b2.mean(dim=1)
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
        Gk_cpu = torch.bmm(Kc, Kc.transpose(1, 2)).cpu()
        lam_k_cpu = (0.05 * (Kc.pow(2).sum(dim=(1, 2)) / n).clamp_min(1e-6)).cpu()
        eye_n_cpu = torch.eye(n, dtype=torch.float32).unsqueeze(0)
        lev = torch.linalg.solve(Gk_cpu + lam_k_cpu.view(H, 1, 1) * eye_n_cpu, Gk_cpu).diagonal(dim1=-2, dim2=-1).clamp(1e-6, 1.0).to(DEVICE)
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


def allocate_uniform(H: int, n: int, B: int) -> np.ndarray:
    base, extra = B // H, B - (B // H) * H
    return np.array([base + (1 if r < extra else 0) for r in range(H)], dtype=np.int64)


def _global_topk_alloc(mat: torch.Tensor, B: int, min_per_head: int = 1) -> np.ndarray:
    H, n = mat.shape
    m_sorted, _ = torch.sort(mat, dim=-1, descending=True)
    rem_B = B - H * min_per_head
    if rem_B <= 0:
        return np.full(H, min_per_head, dtype=np.int64)
    sub = m_sorted[:, min_per_head:].reshape(-1)
    top_idx = torch.topk(sub, rem_B, largest=True, sorted=False).indices.cpu().numpy() if rem_B < sub.numel() else np.arange(sub.numel(), dtype=np.int64)
    counts = np.bincount(top_idx // (n - min_per_head), minlength=H)
    return (min_per_head + counts).astype(np.int64)


def allocate_spectral_tail(bc: Dict[str, torch.Tensor], B: int, mass_floor: float = 0.04, mass_power: float = 0.5) -> np.ndarray:
    V, M_O, A, w_p = bc["V"], bc["M_O_rel"], bc["A"], bc["w_probe"]
    H, n, d = V.shape
    Y_out = torch.bmm(A, V)
    gamma2 = (w_p * torch.einsum("hmd,hde,hme->hm", Y_out, M_O, Y_out)).sum(dim=-1)
    V_gram = torch.bmm(torch.bmm(V, M_O), V.transpose(1, 2)) + gamma2.view(H, 1, 1)
    head_w = bc["block_mass_la"].clamp_min(mass_floor) ** mass_power
    Aw = torch.sqrt(w_p * head_w.unsqueeze(1)).unsqueeze(-1) * A
    K_resp = torch.bmm(Aw.transpose(1, 2), Aw)
    C_all = 0.5 * (K_resp * V_gram + (K_resp * V_gram).transpose(1, 2))
    eigs = torch.linalg.eigvalsh(C_all.cpu()).flip(dims=[-1]).clamp_min(0.0).numpy()
    rem_B = B - H
    sub = eigs[:, 1:n]
    flat = sub.reshape(-1)
    top_idx = np.argpartition(-flat, rem_B - 1)[:rem_B] if rem_B < flat.size else np.arange(flat.size)
    counts = np.bincount(top_idx // (n - 1), minlength=H)
    return (1 + counts).astype(np.int64)


def compute_expected_attention_rope_vnorm(ctx: BlockContext) -> Tuple[torch.Tensor, torch.Tensor]:
    L, H_kv, g, n, d = ctx.num_layers, ctx.num_kv_heads, ctx.num_q_heads // ctx.num_kv_heads, ctx.n, ctx.head_dim
    H = L * H_kv
    tau = ctx.model_info["scaling"]
    cos_lags, sin_lags = ctx.model_info["cos_lags"], ctx.model_info["sin_lags"]
    K_pre = torch.cat(ctx.k_pre, dim=0)
    V_all = torch.cat(ctx.v, dim=0)
    Q_pre = torch.stack(ctx.q_pre_win, dim=0).view(H, g, 2 * n, d).reshape(H, g * 2 * n, d)
    attn_la = torch.stack([a[:, n:, :] for a in ctx.attn_block], dim=0).view(H, g, n, n)
    block_mass_la = attn_la.sum(dim=-1).mean(dim=(1, 2))

    mu = Q_pre.mean(dim=1)
    Qc = Q_pre - mu.unsqueeze(1)
    Sigma = torch.bmm(Qc.transpose(1, 2), Qc) / max(1, Q_pre.shape[1] - 1)

    max_lag = min(cos_lags.shape[0] - 1, max(16 * n, 2048))
    lags = torch.linspace(n, max_lag, 12, device=DEVICE).long()
    cos_g, sin_g = cos_lags[lags], -sin_lags[lags]

    ea_prob_acc = torch.zeros((H, n), dtype=torch.float32, device=DEVICE)
    for li in range(len(lags)):
        k_rot = apply_rope_single(K_pre, cos_g[li].view(1, 1, d), sin_g[li].view(1, 1, d))
        mean_t = tau * torch.bmm(k_rot, mu.unsqueeze(2)).squeeze(-1)
        var_t = 0.5 * (tau ** 2) * torch.einsum("hnd,hde,hne->hn", k_rot, Sigma, k_rot)
        ea_prob_acc += F.softmax(mean_t + var_t, dim=-1)
    ea_prob = ea_prob_acc / len(lags)

    G_wo_all = ctx.model_info["wo_grams"].view(H, g, d, d)
    wv_norm = torch.sqrt(torch.einsum("hnd,hde,hne->hn", V_all, G_wo_all.mean(dim=1), V_all).clamp_min(1e-12))
    return ea_prob * wv_norm, ea_prob * block_mass_la.unsqueeze(-1)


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
            idx_t = torch.tensor(sorted(int(sel_mat[r, i]) for i in range(E_r)), dtype=torch.long, device=DEVICE)
            k_t[l][kh] = ctx.k_post[l][kh].index_select(0, idx_t).to(dtype)
            v_t[l][kh] = ctx.v[l][kh].index_select(0, idx_t).to(dtype)
            b_t[l][kh] = torch.zeros((E_r,), dtype=torch.float32, device=DEVICE)
    return CompressedBlock(k_t, v_t, b_t)


def make_eviction(alloc: str, selector: str, score_source: str = "q_all", dpp_lam: float = 0.05) -> Callable[[BlockContext], CompressedBlock]:
    need_spectral = (alloc == "spectral_tail")
    need_dpp = (selector == "dpp")
    need_q_all = (score_source == "q_all") or (alloc == "adakv_outnorm")

    def compress(ctx: BlockContext) -> CompressedBlock:
        H, n, B = ctx.num_layers * ctx.num_kv_heads, ctx.n, ctx.budget
        if alloc == "ea_adakv":
            within_sc, alloc_sc = compute_expected_attention_rope_vnorm(ctx)
            E_alloc = _global_topk_alloc(alloc_sc.clamp_min(0.0), B, min_per_head=1)
            scores_np = within_sc.cpu().numpy()
            sel_mat = np.full((H, int(E_alloc.max())), -1, dtype=np.int64)
            for r in range(H):
                sel_mat[r, : int(E_alloc[r])] = np.argsort(-scores_np[r])[: int(E_alloc[r])]
            return _pack_eviction(ctx, E_alloc, sel_mat)

        bc = build_shared_context(ctx, need_q_all=need_q_all, need_spectral=need_spectral, need_dpp=need_dpp)
        if alloc == "uniform":
            E_alloc = allocate_uniform(H, n, B)
        elif alloc == "adakv_fullctx":
            E_alloc = _global_topk_alloc(bc["a_obs"].clamp_min(0.0), B, min_per_head=1)
        elif alloc == "adakv_outnorm":
            # Strongest zero-eigendecomp Ada-KV control: full-context attention weighted by ||W_O v_t||/||h||!
            E_alloc = _global_topk_alloc((bc["a_obs"] * bc["wv_rel"]).clamp_min(0.0), B, min_per_head=1)
        elif alloc == "spectral_tail":
            E_alloc = allocate_spectral_tail(bc, B, mass_floor=0.04, mass_power=0.5)
        else:
            raise ValueError(alloc)

        sc_t = bc[score_source]
        if selector == "dpp":
            sel_mat = _fastgreedy_dpp_batch(sc_t.cpu().numpy().astype(np.float64), bc["S_all"].cpu().numpy().astype(np.float64), E_alloc, dpp_lam)
        else:
            sc_np = sc_t.cpu().numpy()
            sel_mat = np.full((H, int(E_alloc.max())), -1, dtype=np.int64)
            for r in range(H):
                sel_mat[r, : int(E_alloc[r])] = np.argsort(-sc_np[r])[: int(E_alloc[r])]
        return _pack_eviction(ctx, E_alloc, sel_mat)
    return compress


TEST_NAMES = [
    "Arthur", "Carol", "Daniel", "Ellen", "George", "Hannah", "Isaac", "Karen",
    "Lucas", "Martha", "Nathan", "Olivia", "Philip", "Rachel", "Samuel", "Thomas",
    "Walter", "Martin", "Robert", "Edward", "Clara", "Henry", "Julia", "Simon",
]


def build_ruler_passkey_suite_4k(tok, all_ids: List[int], n_haystacks: int = 32,
                                 needles_per_haystack: int = 2, seq_len: int = 4104,
                                 s_sink: int = 8, block_size: int = 128, window_blocks: int = 2):
    stride = seq_len + 64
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
            queries.append({
                "name": name, "code": code,
                "q_ids": tok.encode(q_str, add_special_tokens=False),
                "code_ids": tok.encode(code, add_special_tokens=False),
                "depth_frac": float(spans[qi][0] / seq_len),
            })
        items.append({"haystack_idx": h_idx, "hay_ids": hay_ids, "queries": queries})
    return items, all_depths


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
    boot_a, boot_b = a[idx].mean(axis=1), b[idx].mean(axis=1)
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
    idx = rng.randint(0, len(vals), size=(n_boot, len(vals)))
    lo, hi = np.percentile(vals[idx].mean(axis=1), [2.5, 97.5])
    return [float(lo), float(hi)]


def main():
    t_all = time.perf_counter()
    url = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/test-00000-of-00001.parquet"
    ds = load_dataset("parquet", data_files=url, split="train")
    wt_texts = [t for t in ds["text"] if len(t.strip()) > 40 and not t.strip().startswith("=")]

    model, tok, info = load_model_and_info("Qwen/Qwen2.5-1.5B-Instruct", DTYPE)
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
    ret_items, ret_depths = build_ruler_passkey_suite_4k(
        tok, hay_pool, n_haystacks=n_hay, needles_per_haystack=2, seq_len=SEQ_LEN,
        s_sink=S_SINK, block_size=BLK, window_blocks=WBLKS,
    )
    assert len(set(tuple(p[:32]) for p in lm_passages) & set(tuple(it["hay_ids"][:32]) for it in ret_items)) == 0
    print(f"[1B data] total test toks={len(all_test_ids)}, LM={n_lm}x{SEQ_LEN}, haystacks={n_hay} ({len(ret_depths)} passkeys)", flush=True)

    # 1. Identity sanity check FIRST (vs bare model on 4104 tokens, zero RAM bloat!)
    with torch.no_grad():
        bare_lgs_fp16 = model(torch.tensor([lm_passages[0]], dtype=torch.long, device=DEVICE)).logits[:, 512:, :].to(torch.float16).cpu()
    res_id = runner.stream_batch([lm_passages[0]], None, rate=1, verify_budget=True,
                                 eval_against_ref=bare_lgs_fp16, logits_start_pos=512)
    id_kl = res_id["kls_1e3"][0]
    id_ag = res_id["agrees_pct"][0]
    id_max_diff = res_id["max_abs_diff"]
    print(f"[1B sanity] R=1 Identity (4104 toks) vs bare model: max_abs_diff={id_max_diff:.2e}, "
          f"KL*1e3={id_kl:.6f}, agree={id_ag:.2f}%, time={res_id['total_time_s']:.2f}s", flush=True)
    assert id_kl < 0.2 and id_ag > 98.5, f"1B Identity FAILED: kl={id_kl}, agree={id_ag}"
    del bare_lgs_fp16, res_id
    gc.collect()
    torch.cuda.empty_cache()

    # 2. R=1 Full-cache passkey reference
    BS_LM, BS_HAY = 2, 4
    t0 = time.perf_counter()
    ret_ref_em_by_hay, ret_ref_prob_by_hay = [], []
    for i in range(0, len(ret_items), BS_HAY):
        batch_it = ret_items[i : i + BS_HAY]
        rh = runner.stream_batch([it["hay_ids"] for it in batch_it], None, rate=1, return_final_caches=True, verify_budget=False)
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

    # Warmup Numba
    _ = runner.stream_batch([lm_passages[0][:300]], make_eviction("spectral_tail", "dpp"), rate=8, verify_budget=True)

    arms = [
        ("Uniform + topk",       make_eviction("uniform",       "topk", "q_all")),
        ("AdaKV_PureAttn",       make_eviction("adakv_fullctx", "topk", "a_obs")),
        ("AdaKV_FullCtx + topk", make_eviction("adakv_fullctx", "topk", "q_all")),
        ("AdaKV_FullCtx + DPP",  make_eviction("adakv_fullctx", "dpp",  "q_all")),
        ("AdaKV_OutNorm + topk", make_eviction("adakv_outnorm", "topk", "q_all")),
        ("AdaKV_OutNorm + DPP",  make_eviction("adakv_outnorm", "dpp",  "q_all")),
        ("SpectralTail + topk",  make_eviction("spectral_tail", "topk", "q_all")),
        ("SpectralTail + DPP",   make_eviction("spectral_tail", "dpp",  "q_all")),
        ("ExpectedAttn_AdaKV",   make_eviction("ea_adakv",      "topk", "ea")),
    ]

    H_total = info["num_layers"] * info["num_kv_heads"]
    lm_store = {r: {nm: {"kls": [], "ags": [], "comp_t": 0.0, "n_blks": 0, "budget_ok": True} for nm, _ in arms} for r in (8, 16)}
    t_lm0 = time.perf_counter()
    for i in range(0, len(lm_passages), BS_LM):
        batch_p = lm_passages[i : i + BS_LM]
        ref_out = runner.stream_batch(batch_p, None, rate=1, verify_budget=False,
                                      store_ref_logits=True, logits_start_pos=512)
        ref_lgs = ref_out["ref_logits"]  # [BS_LM, 3592, 151936] fp16 CPU (~2.1GB)
        del ref_out
        for rate in (8, 16):
            expected_b = (BLK * H_total) // rate
            for nm, comp in arms:
                r = runner.stream_batch(batch_p, comp, rate=rate, verify_budget=True,
                                        eval_against_ref=ref_lgs, logits_start_pos=512)
                st = lm_store[rate][nm]
                st["comp_t"] += r["compress_time_s"]
                st["n_blks"] += r["num_compressed_blocks"]
                if any(b != expected_b for b in r["verified_budgets"]):
                    st["budget_ok"] = False
                st["kls"].extend(r["kls_1e3"])
                st["ags"].extend(r["agrees_pct"])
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
                                         return_final_caches=True, verify_budget=True)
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
            ("SpectralTail + DPP",   "AdaKV_FullCtx + DPP",  "Spectral vs TRUE AdaKV_FullCtx (both DPP)"),
            ("SpectralTail + topk",  "AdaKV_FullCtx + topk", "Spectral vs TRUE AdaKV_FullCtx (both topk)"),
            ("SpectralTail + DPP",   "AdaKV_OutNorm + DPP",  "Spectral vs AdaKV_OutNorm (both DPP)"),
            ("SpectralTail + topk",  "AdaKV_OutNorm + topk", "Spectral vs AdaKV_OutNorm (both topk)"),
            ("AdaKV_FullCtx + DPP",  "AdaKV_FullCtx + topk", "DPP vs topk (under TRUE AdaKV_FullCtx)"),
            ("AdaKV_OutNorm + DPP",  "AdaKV_OutNorm + topk", "DPP vs topk (under AdaKV_OutNorm)"),
            ("SpectralTail + DPP",   "SpectralTail + topk",  "DPP vs topk (under SpectralTail)"),
            ("AdaKV_OutNorm + topk", "AdaKV_FullCtx + topk", "AdaKV_OutNorm vs AdaKV_FullCtx (both topk)"),
            ("AdaKV_FullCtx + topk", "Uniform + topk",       "TRUE AdaKV_FullCtx vs Uniform (both topk)"),
            ("SpectralTail + DPP",   "AdaKV_PureAttn",       "Spectral+DPP vs Textbook AdaKV"),
            ("SpectralTail + DPP",   "ExpectedAttn_AdaKV",   "Spectral+DPP vs ExpectedAttn_AdaKV"),
        ]
        c_map = {}
        print(f"  [Paired Contrasts at R={rate}]", flush=True)
        for a_nm, b_nm, label in pairs:
            a, b = arm_res[a_nm], arm_res[b_nm]
            kl_c = paired_bootstrap_ci(np.array(a["per_passage_kl"]), np.array(b["per_passage_kl"]))
            em_c = paired_bootstrap_ci(np.array(a["per_haystack_em"]), np.array(b["per_haystack_em"]))
            prob_c = paired_bootstrap_ci(np.array(a["per_haystack_prob"]), np.array(b["per_haystack_prob"]))
            c_map[f"{a_nm}__vs__{b_nm}"] = {"label": label, "lm_kl": kl_c, "passkey_em": em_c, "passkey_prob": prob_c}
            print(f"    {label:44s} | KL: {kl_c['delta_mean']:+6.1f} [{kl_c['delta_ci95'][0]:+5.1f},{kl_c['delta_ci95'][1]:+5.1f}] ({kl_c['rel_pct']:+5.1f}%) "
                  f"| EM: {em_c['delta_mean']:+5.1f}pp [{em_c['delta_ci95'][0]:+5.1f},{em_c['delta_ci95'][1]:+5.1f}]", flush=True)
        contrasts_by_rate[str(rate)] = c_map

    payload = {
        "test": "killer_test_1b_qwen25_1p5b_4k",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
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
        "total_wall_s": float(time.perf_counter() - t_all),
    }
    print("\n===KT1B_JSON_BEGIN===")
    print(json.dumps(payload))
    print("===KT1B_JSON_END===", flush=True)


if __name__ == "__main__":
    main()
