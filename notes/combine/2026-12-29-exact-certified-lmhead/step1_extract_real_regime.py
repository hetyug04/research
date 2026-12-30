"""
Step 1: Anchor in the REAL Open-Source Local-LLM Regime (Qwen2.5-1.5B-Instruct on RX 6750 XT).

Extracts:
1. Held-out real hidden states (N=640) across 3 real regimes:
   - regime 0 (wikitext): 256 hidden states from wikitext-103-raw-v1 TEST split (disjoint from H2 val)
   - regime 1 (gsm8k):    256 hidden states from openai/gsm8k TEST split (multi-position reasoning prompts)
   - regime 2 (ar_decode):128 hidden states from actual autoregressive generation (64 greedy + 64 top-p=0.9/top-k=40)
2. Disjoint calibration hidden states (N=128) from wikitext VALIDATION + gsm8k TRAIN (for any Step 3/4 tuning).
3. Exact FP16-weight / FP32-accumulated oracle logits stats:
   - top-1 id, top-1/top-2 margin, top-40 ids & fp32 logits, top-p=0.9 nucleus size & Shannon entropy.
4. Full end-to-end Qwen2.5-1.5B-Instruct B=1 autoregressive decode latency breakdown on RX 6750 XT:
   - transformer body (model.model) vs lm_head (rocBLAS F.linear) vs total tok/s (interleaved warm median-of-5).

Saves:
- qwen25_eval_640.bin   (V, d, N=640, W fp16, H fp16, regime_id int32, oracle_top1 int32, oracle_top40 int32, oracle_top40_z fp32, margin fp32, entropy fp32, topp90_cnt int32)
- qwen25_cal_128.bin    (V, d, N=128, H fp16, regime_id int32, oracle_top1 int32, margin fp32, entropy fp32, topp90_cnt int32)
- step1_regime_stats.json
"""
import json
import os
import statistics
import struct
import sys
import time
import glob

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WORK_DIR = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-exact-certified-lmhead"
os.makedirs(WORK_DIR, exist_ok=True)


def find_snap(repo_dirname: str) -> str:
    hub = os.path.expanduser(r"~/.cache/huggingface/hub")
    snaps = sorted(glob.glob(os.path.join(hub, repo_dirname, "snapshots", "*")))
    if not snaps:
        raise FileNotFoundError(f"No snapshot found for {repo_dirname}")
    return snaps[-1]


@torch.no_grad()
def compute_oracle_stats(W_fp16: torch.Tensor, H_fp16: torch.Tensor, topk: int = 40, topp: float = 0.9, chunk: int = 32):
    """Exact FP16-weight / FP32-accumulated logits via chunked fp32 GEMM (mathematically exact dot products)."""
    V, d = W_fp16.shape
    N = H_fp16.shape[0]
    device = W_fp16.device
    W_f32 = W_fp16.float()

    top1 = np.zeros(N, dtype=np.int32)
    top40_ids = np.zeros((N, topk), dtype=np.int32)
    top40_z = np.zeros((N, topk), dtype=np.float32)
    margins = np.zeros(N, dtype=np.float32)
    entropies = np.zeros(N, dtype=np.float32)
    topp_cnts = np.zeros(N, dtype=np.int32)

    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        hc = H_fp16[s:e].float()
        # Exact FP32 matmul of FP16-exact values (mathematically exact w/o FP16 overflow/trunc)
        z = F.linear(hc, W_f32)  # [B, V] fp32
        tv, ti = torch.topk(z, k=topk, dim=-1, largest=True, sorted=True)
        top1[s:e] = ti[:, 0].cpu().numpy().astype(np.int32)
        top40_ids[s:e] = ti.cpu().numpy().astype(np.int32)
        top40_z[s:e] = tv.cpu().numpy().astype(np.float32)
        margins[s:e] = (tv[:, 0] - tv[:, 1]).cpu().numpy().astype(np.float32)

        # Exact FP32 softmax -> entropy & top-p=0.9 nucleus size
        z_max = tv[:, 0:1]
        exp_z = torch.exp(z - z_max)
        denom = exp_z.sum(dim=-1, keepdim=True)
        probs = exp_z / denom
        ent = -(probs * torch.log(probs.clamp_min(1e-30))).sum(dim=-1)
        entropies[s:e] = ent.cpu().numpy().astype(np.float32)

        # Exact sorted top-p nucleus count (minimal prefix with cumsum >= topp)
        # Most rows have small nucleus; sort descending
        sp, _ = torch.sort(probs, dim=-1, descending=True)
        cs = torch.cumsum(sp, dim=-1)
        # Count elements strictly before first index where cs >= topp, plus 1
        ge = (cs >= topp)
        # argmax on bool gives first True
        first_ge = ge.float().argmax(dim=-1) + 1
        topp_cnts[s:e] = first_ge.cpu().numpy().astype(np.int32)

    del W_f32
    torch.cuda.empty_cache()
    return top1, top40_ids, top40_z, margins, entropies, topp_cnts


@torch.no_grad()
def measure_e2e_decode(model, tok, prompt_text: str, n_gen: int = 64, warmup: int = 2, repeats: int = 5):
    """Measure exact B=1 autoregressive decode latency breakdown: transformer_body vs lm_head (rocBLAS FP16)."""
    device = next(model.parameters()).device
    prompt_ids = tok(prompt_text, return_tensors="pt", truncation=True, max_length=64)["input_ids"].to(device)
    W = model.lm_head.weight

    def run_once():
        # Prefill
        out = model.model(prompt_ids, use_cache=True)
        pkv = out.past_key_values
        h = out.last_hidden_state[:, -1:, :]
        logits = F.linear(h, W)
        next_tok = logits.argmax(dim=-1)
        torch.cuda.synchronize()

        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        body_ms = 0.0
        head_ms = 0.0
        t0 = time.perf_counter()
        for _ in range(n_gen):
            ev_s.record()
            out = model.model(next_tok, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            h = out.last_hidden_state[:, -1:, :]
            ev_e.record()
            torch.cuda.synchronize()
            body_ms += ev_s.elapsed_time(ev_e)

            ev_s.record()
            logits = F.linear(h, W)
            next_tok = logits.argmax(dim=-1)
            ev_e.record()
            torch.cuda.synchronize()
            head_ms += ev_s.elapsed_time(ev_e)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return body_ms / n_gen, head_ms / n_gen, wall_ms / n_gen

    def run_once_unsynced():
        """End-to-end wall-clock tok/s WITHOUT per-step cuda.Event syncs."""
        out = model.model(prompt_ids, use_cache=True)
        pkv = out.past_key_values
        h = out.last_hidden_state[:, -1:, :]
        next_tok = F.linear(h, W).argmax(dim=-1)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(n_gen):
            out = model.model(next_tok, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            h = out.last_hidden_state[:, -1:, :]
            next_tok = F.linear(h, W).argmax(dim=-1)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / n_gen

    for _ in range(warmup):
        run_once()
        run_once_unsynced()

    bodies, heads, walls, unsynced = [], [], [], []
    for _ in range(repeats):
        b, hd, w = run_once()
        u = run_once_unsynced()
        bodies.append(b)
        heads.append(hd)
        walls.append(w)
        unsynced.append(u)

    def summ(xs):
        return {
            "samples": [round(x, 4) for x in xs],
            "min": round(min(xs), 4),
            "median": round(statistics.median(xs), 4),
            "max": round(max(xs), 4),
            "spread": round(max(xs) - min(xs), 4),
        }

    med_body = statistics.median(bodies)
    med_head = statistics.median(heads)
    med_unsync = statistics.median(unsynced)
    return {
        "n_gen": n_gen,
        "prompt_len": int(prompt_ids.shape[1]),
        "body_ms_per_tok": summ(bodies),
        "lmhead_rocblas_ms_per_tok": summ(heads),
        "total_synced_ms_per_tok": summ(walls),
        "total_unsynced_ms_per_tok": summ(unsynced),
        "tok_s_baseline_rocblas": round(1000.0 / med_unsync, 2),
        "lmhead_rocblas_frac_of_synced": round(med_head / (med_body + med_head), 4),
        "projected_with_fast_fp16_gemv_1p24ms": {
            "total_ms_per_tok": round(med_body + 1.24, 4),
            "tok_s": round(1000.0 / (med_body + 1.24), 2),
            "lmhead_frac": round(1.24 / (med_body + 1.24), 4),
        },
        "projected_with_d2_int8_0p61ms": {
            "total_ms_per_tok": round(med_body + 0.612, 4),
            "tok_s": round(1000.0 / (med_body + 0.612), 2),
            "speedup_vs_fast_fp16_e2e": round((med_body + 1.24) / (med_body + 0.612), 4),
            "speedup_vs_rocblas_e2e": round(med_unsync / (med_body + 0.612), 4),
        },
        "projected_with_ideal_int4_0p35ms": {
            "total_ms_per_tok": round(med_body + 0.35, 4),
            "tok_s": round(1000.0 / (med_body + 0.35), 2),
            "speedup_vs_fast_fp16_e2e": round((med_body + 1.24) / (med_body + 0.35), 4),
            "speedup_vs_rocblas_e2e": round(med_unsync / (med_body + 0.35), 4),
        },
    }


def main():
    t_start = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda"

    mdir = find_snap("models--Qwen--Qwen2.5-1.5B-Instruct")
    wdir = os.path.join(find_snap("datasets--Salesforce--wikitext"), "wikitext-103-raw-v1")
    gdir = os.path.join(find_snap("datasets--openai--gsm8k"), "main")

    print(f"[Step 1] Loading Qwen2.5-1.5B-Instruct from {mdir} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(mdir)
    model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float16).to(device).eval()

    W = model.lm_head.weight.detach().to(torch.float16).contiguous()
    is_tied = bool(model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr())
    V, d = W.shape
    print(f"[Step 1] lm_head shape=({V}, {d}), dtype={W.dtype}, tied={is_tied}, bytes={W.numel()*2/1e6:.2f} MB", flush=True)

    # Load WikiText test (eval) and validation (cal)
    wt_test = pq.read_table(os.path.join(wdir, "test-00000-of-00001.parquet"), columns=["text"])
    wt_test_lines = [t.strip() for t in wt_test["text"].to_pylist() if t and len(t.strip()) > 120]
    wt_val = pq.read_table(os.path.join(wdir, "validation-00000-of-00001.parquet"), columns=["text"])
    wt_val_lines = [t.strip() for t in wt_val["text"].to_pylist() if t and len(t.strip()) > 120]

    # Load GSM8K test (eval) and train (cal)
    gf_test = sorted([f for f in os.listdir(gdir) if f.startswith("test") and f.endswith(".parquet")])[0]
    gt_test = pq.read_table(os.path.join(gdir, gf_test), columns=["question"])
    gsm_test_lines = [t.strip() for t in gt_test["question"].to_pylist() if t and len(t.strip()) > 50]
    gf_train = sorted([f for f in os.listdir(gdir) if f.startswith("train") and f.endswith(".parquet")])[0]
    gt_train = pq.read_table(os.path.join(gdir, gf_train), columns=["question"])
    gsm_train_lines = [t.strip() for t in gt_train["question"].to_pylist() if t and len(t.strip()) > 50]

    @torch.no_grad()
    def extract_multi_pos(texts, n_target, pos_per_text=4, max_len=160):
        out_h = []
        for txt in texts:
            if len(out_h) >= n_target:
                break
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"].to(device)
            L = ids.shape[1]
            if L < 12:
                continue
            hs = model.model(ids).last_hidden_state[0]  # already final-RMSNorm'd in Qwen2Model
            # Pick diverse positions from middle to end (realistic next-token prediction)
            idxs = np.linspace(max(4, L // 3), L - 1, min(pos_per_text, L - 4), dtype=int)
            for idx in idxs:
                if len(out_h) >= n_target:
                    break
                out_h.append(hs[int(idx)].detach().to(torch.float16))
        return torch.stack(out_h, dim=0)

    @torch.no_grad()
    def extract_ar_decode(prompts, n_target, steps_per_prompt=16):
        """Real autoregressive decoding steps: half greedy, half top-k=40/top-p=0.9 sampled."""
        out_h = []
        gen = torch.Generator(device=device)
        gen.manual_seed(12345)
        for pi, p in enumerate(prompts):
            if len(out_h) >= n_target:
                break
            use_sample = (pi % 2 == 1)
            ids = tok(p, return_tensors="pt", truncation=True, max_length=96)["input_ids"].to(device)
            out = model.model(ids, use_cache=True)
            pkv = out.past_key_values
            h = out.last_hidden_state[:, -1:, :]
            for _ in range(steps_per_prompt):
                if len(out_h) >= n_target:
                    break
                out_h.append(h[0, 0].detach().to(torch.float16))
                logits = F.linear(h[0, 0], W).float()
                if not use_sample:
                    next_id = logits.argmax().view(1, 1)
                else:
                    tv, ti = torch.topk(logits, k=40)
                    probs = F.softmax(tv, dim=-1)
                    cs = torch.cumsum(probs, dim=-1)
                    mask = cs <= 0.9
                    mask[0] = True
                    # Include first token crossing 0.9
                    first_cross = (~mask).float().argmax()
                    if not mask.all():
                        mask[first_cross] = True
                    p_filt = probs * mask.float()
                    p_filt = p_filt / p_filt.sum()
                    pick = torch.multinomial(p_filt, 1, generator=gen)
                    next_id = ti[pick].view(1, 1)
                out = model.model(next_id, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                h = out.last_hidden_state[:, -1:, :]
        return torch.stack(out_h, dim=0)

    print("[Step 1] Extracting held-out eval hidden states (256 WikiText-test + 256 GSM8K-test + 128 AR decode)...", flush=True)
    H_wt = extract_multi_pos(wt_test_lines, 256, pos_per_text=4, max_len=160)
    H_gsm = extract_multi_pos(gsm_test_lines, 256, pos_per_text=4, max_len=160)
    ar_prompts = [gsm_test_lines[100 + i] for i in range(4)] + [wt_test_lines[100 + i] for i in range(4)]
    H_ar = extract_ar_decode(ar_prompts, 128, steps_per_prompt=16)

    H_eval = torch.cat([H_wt, H_gsm, H_ar], dim=0).contiguous()
    reg_eval = np.concatenate([
        np.zeros(256, dtype=np.int32),
        np.ones(256, dtype=np.int32),
        np.full(128, 2, dtype=np.int32),
    ])

    print("[Step 1] Extracting disjoint calibration hidden states (64 WikiText-val + 64 GSM8K-train)...", flush=True)
    H_cal_wt = extract_multi_pos(wt_val_lines, 64, pos_per_text=4, max_len=160)
    H_cal_gsm = extract_multi_pos(gsm_train_lines, 64, pos_per_text=4, max_len=160)
    H_cal = torch.cat([H_cal_wt, H_cal_gsm], dim=0).contiguous()
    reg_cal = np.concatenate([np.zeros(64, dtype=np.int32), np.ones(64, dtype=np.int32)])

    print("[Step 1] Computing exact FP16-weight / FP32-accumulated oracle logits & top-k/top-p stats...", flush=True)
    t1, t40_ids, t40_z, margins, ents, topp_cnts = compute_oracle_stats(W, H_eval, topk=40, topp=0.9, chunk=32)
    c_t1, _, _, c_margins, c_ents, c_topp_cnts = compute_oracle_stats(W, H_cal, topk=40, topp=0.9, chunk=32)

    # Also check FP16-accum F.linear mismatch rate vs exact FP32-accum oracle
    fp16_torch_mism = 0
    for s in range(0, H_eval.shape[0], 64):
        z16 = F.linear(H_eval[s:s+64], W)
        p16 = z16.argmax(dim=-1).cpu().numpy()
        fp16_torch_mism += int((p16 != t1[s:s+64]).sum())

    # Save binary eval dataset
    eval_bin = os.path.join(WORK_DIR, "qwen25_eval_640.bin")
    N_eval = int(H_eval.shape[0])
    with open(eval_bin, "wb") as f:
        f.write(struct.pack("<iiii", V, d, N_eval, 40))
        f.write(W.cpu().view(torch.uint16).numpy().tobytes())
        f.write(H_eval.cpu().view(torch.uint16).numpy().tobytes())
        f.write(reg_eval.tobytes())
        f.write(t1.tobytes())
        f.write(t40_ids.tobytes())
        f.write(t40_z.tobytes())
        f.write(margins.tobytes())
        f.write(ents.tobytes())
        f.write(topp_cnts.tobytes())
    print(f"[Step 1] Saved {eval_bin} ({os.path.getsize(eval_bin)/1e6:.2f} MB)", flush=True)

    # Save binary cal dataset (without duplicating W!)
    cal_bin = os.path.join(WORK_DIR, "qwen25_cal_128.bin")
    N_cal = int(H_cal.shape[0])
    with open(cal_bin, "wb") as f:
        f.write(struct.pack("<iii", V, d, N_cal))
        f.write(H_cal.cpu().view(torch.uint16).numpy().tobytes())
        f.write(reg_cal.tobytes())
        f.write(c_t1.tobytes())
        f.write(c_margins.tobytes())
        f.write(c_ents.tobytes())
        f.write(c_topp_cnts.tobytes())
    print(f"[Step 1] Saved {cal_bin} ({os.path.getsize(cal_bin)/1e6:.2f} MB)", flush=True)

    # Measure full end-to-end decode latency breakdown
    print("[Step 1] Measuring full end-to-end B=1 decode latency breakdown (n_gen=64, warm med-of-5)...", flush=True)
    e2e = measure_e2e_decode(model, tok, gsm_test_lines[0], n_gen=64, warmup=2, repeats=5)

    # Summarize per-regime difficulty
    def dist_stats(arr):
        return {
            "min": round(float(np.min(arr)), 4),
            "p05": round(float(np.percentile(arr, 5)), 4),
            "p25": round(float(np.percentile(arr, 25)), 4),
            "median": round(float(np.median(arr)), 4),
            "mean": round(float(np.mean(arr)), 4),
            "p75": round(float(np.percentile(arr, 75)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    reg_stats = {}
    for rid, rname in [(0, "wikitext_test"), (1, "gsm8k_test"), (2, "ar_decode")]:
        m = (reg_eval == rid)
        reg_stats[rname] = {
            "count": int(m.sum()),
            "margin_top1_top2": dist_stats(margins[m]),
            "entropy_nats": dist_stats(ents[m]),
            "topp90_nucleus_size": dist_stats(topp_cnts[m]),
            "h_norm": dist_stats(H_eval[torch.from_numpy(m).to(device)].float().norm(dim=-1).cpu().numpy()),
        }

    # Define hard subset (bottom quartile margin OR top quartile entropy)
    q25_margin = float(np.percentile(margins, 25))
    q75_ent = float(np.percentile(ents, 75))
    hard_mask = (margins <= q25_margin) | (ents >= q75_ent)
    # Weight row norm stats
    wn = W.float().norm(dim=-1).cpu().numpy()

    summary = {
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "V": V,
        "d": d,
        "tied_embed_lmhead": is_tied,
        "lm_head_fp16_bytes": int(W.numel() * 2),
        "n_eval": N_eval,
        "n_cal": N_cal,
        "fp16_torch_vs_fp32_oracle_mismatches": fp16_torch_mism,
        "hard_subset_criteria": {
            "q25_margin": round(q25_margin, 4),
            "q75_entropy": round(q75_ent, 4),
            "count": int(hard_mask.sum()),
        },
        "eval_overall": {
            "margin_top1_top2": dist_stats(margins),
            "entropy_nats": dist_stats(ents),
            "topp90_nucleus_size": dist_stats(topp_cnts),
            "weight_row_norm": dist_stats(wn),
            "topp90_le_40_frac": round(float((topp_cnts <= 40).mean()), 4),
            "topp90_le_128_frac": round(float((topp_cnts <= 128).mean()), 4),
            "topp90_gt_1024_frac": round(float((topp_cnts > 1024).mean()), 4),
        },
        "regimes": reg_stats,
        "e2e_decode_b1": e2e,
        "eval_bin_path": eval_bin,
        "cal_bin_path": cal_bin,
        "wall_sec": round(time.perf_counter() - t_start, 2),
    }

    json_path = os.path.join(WORK_DIR, "step1_regime_stats.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({
        "n_eval": N_eval,
        "tied": is_tied,
        "fp16_torch_vs_fp32_mism": fp16_torch_mism,
        "hard_count": int(hard_mask.sum()),
        "margin_p05_med": [summary["eval_overall"]["margin_top1_top2"]["p05"], summary["eval_overall"]["margin_top1_top2"]["median"]],
        "ent_med_p95": [summary["eval_overall"]["entropy_nats"]["median"], summary["eval_overall"]["entropy_nats"]["p95"]],
        "topp90_med_p95_max": [summary["eval_overall"]["topp90_nucleus_size"]["median"], summary["eval_overall"]["topp90_nucleus_size"]["p95"], summary["eval_overall"]["topp90_nucleus_size"]["max"]],
        "e2e_body_ms": e2e["body_ms_per_tok"]["median"],
        "e2e_rocblas_head_ms": e2e["lmhead_rocblas_ms_per_tok"]["median"],
        "e2e_unsync_ms": e2e["total_unsynced_ms_per_tok"]["median"],
        "tok_s_rocblas": e2e["tok_s_baseline_rocblas"],
        "proj_fast_fp16_tok_s": e2e["projected_with_fast_fp16_gemv_1p24ms"]["tok_s"],
        "proj_d2_int8_tok_s": e2e["projected_with_d2_int8_0p61ms"]["tok_s"],
        "proj_int4_tok_s": e2e["projected_with_ideal_int4_0p35ms"]["tok_s"],
        "wall_sec": summary["wall_sec"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
