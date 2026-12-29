import json
import os
import re
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import binomtest
from transformers import AutoTokenizer
import rocm_opt

from exp_dev_screen import (
    extract_gsm8k_gold,
    load_a2d_qwen3,
    build_prompts,
    forward_bidir_slice,
    compute_lecam_overlap_gpu,
    select_tokens_step,
    ngram_repeat_rate,
)
from eval_heldout_gsm8k import evaluate_heldout_arm

OUT_DIR = r"C:\Users\Het\.gemini\antigravity\scratch\dllm-parallel-unmasking"
GSM_EXTRA_JSON = os.path.join(OUT_DIR, "heldout_gsm8k_96_ablation_fast.json")
MBPP_JSON = os.path.join(OUT_DIR, "heldout_mbpp_64.json")


def extract_python_code(text: str) -> str:
    # Extract first ```python ... ``` or ``` ... ``` block; otherwise raw text
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_mbpp_tests(code: str, test_list: list[str], test_imports: list[str], timeout_s: float = 2.0) -> tuple[bool, str]:
    header = "\n".join(test_imports) if test_imports else ""
    tests = "\n".join(test_list)
    full_src = f"{header}\n{code}\n\n{tests}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", full_src],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, "ok"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (err[-1][:120] if err else f"rc={proc.returncode}")
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)[:120]


def build_mbpp_prompts(tokenizer, items):
    encoded = []
    for it in items:
        prompt_text = it["prompt"]
        # Give first assertion as signature hint (standard MBPP sanitized protocol)
        first_test = it["test_list"][0] if it["test_list"] else ""
        user_msg = (
            f"Write a Python function to solve the following task. "
            f"Your code must pass this test:\n{first_test}\n\nTask: {prompt_text}\n"
            f"Return only the Python code in a ```python``` block."
        )
        msgs = [
            {"role": "system", "content": "You are an expert Python programmer. Write clean, concise, bug-free Python code."},
            {"role": "user", "content": user_msg},
        ]
        out = tokenizer.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False
        )
        encoded.append(out["input_ids"] if hasattr(out, "keys") else list(out))
    return encoded


@torch.no_grad()
def evaluate_mbpp_arm(model, encoded_prompts, items, tokenizer, method: str, cfg: dict, max_new_tokens=192, block_size=64, batch_chunk=16):
    # Reuse the exact same generation loop by passing dummy golds then running Python unit tests!
    dummy_golds = ["0"] * len(items)
    raw = evaluate_heldout_arm(
        model, encoded_prompts, dummy_golds, tokenizer, method, cfg,
        max_new_tokens=max_new_tokens, block_size=block_size, batch_chunk=batch_chunk,
    )
    passed = 0
    syntax_ok = 0
    for i, (r, it) in enumerate(zip(raw["per_sample"], items)):
        code = extract_python_code(r["text"])
        try:
            compile(code, "<mbpp>", "exec")
            syn = True
        except SyntaxError:
            syn = False
        syntax_ok += int(syn)
        ok, status = run_mbpp_tests(code, it["test_list"], it.get("test_imports", []))
        passed += int(ok)
        r["idx"] = i
        r["task_id"] = int(it["task_id"])
        r["correct"] = bool(ok)
        r["syntax_ok"] = bool(syn)
        r["exec_status"] = status
        r["code"] = code

    N = len(items)
    raw["correct"] = passed
    raw["acc"] = round(passed / N, 4)
    raw["syntax_rate"] = round(syntax_ok / N, 4)
    return raw


def paired_stats_arrays(ca, cb):
    diff = ca - cb
    n10 = int(((ca == 1) & (cb == 0)).sum())
    n01 = int(((ca == 0) & (cb == 1)).sum())
    pval = binomtest(n10, n10 + n01, 0.5).pvalue if (n10 + n01) > 0 else 1.0
    rng = np.random.default_rng(12345)
    boot = [diff[rng.integers(0, len(diff), size=len(diff))].mean() for _ in range(5000)]
    return round(float(diff.mean()), 4), n10, n01, round(float(pval), 5), [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]


def main():
    dtype = rocm_opt.preferred_dtype()
    repo = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
    tokenizer = AutoTokenizer.from_pretrained(repo)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_a2d_qwen3(repo, dtype)

    # ============================================================
    # PART 1: Matched ~35 NFE Ablation on Held-Out GSM8K (N=96)
    # ============================================================
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    test_items = [ds_gsm[i] for i in range(32, 128)]
    questions = [x["question"] for x in test_items]
    golds = [extract_gsm8k_gold(x["answer"]) for x in test_items]
    enc_gsm = build_prompts(tokenizer, questions)

    gsm_extra_arms = [
        ("space_fast",     "naive_spacing", {"tau": 0.20, "radius": 3, "c_hi": 0.85, "block_from_all": False}),
        ("dob_only_fast",  "dobrushin",     {"xi": 4.0, "eta": 1.10, "gamma_min": 0.07, "c_min": 0.16}),
        ("dob_lecam_fast", "dob_lecam",     {"xi": 4.0, "eta": 1.20, "beta_lc": 1.5, "gamma_min": 0.07, "c_min": 0.16}),
    ]

    print("=== PART 1: GSM8K-96 HELD-OUT MATCHED ~35 NFE ABLATION ===", flush=True)
    gsm_extra = {}
    for name, method, cfg in gsm_extra_arms:
        r = evaluate_heldout_arm(model, enc_gsm, golds, tokenizer, method, cfg)
        gsm_extra[name] = r
        print(
            f"{name:16s} | {r['correct']:2d}/96 ({100*r['acc']:5.1f}%) | nfe={r['avg_nfe']:5.1f} ({r['speedup']:4.2f}x) | "
            f"avg_k={r['avg_k']:4.2f} | rep4={r['rep4']:.3f} | {r['elapsed_s']:5.1f}s ({r['aux_ms_per_sample_step']:.2f}ms/st)",
            flush=True,
        )
        with open(GSM_EXTRA_JSON, "w", encoding="utf-8") as f:
            json.dump(gsm_extra, f, indent=2)

    # Compare against saved heldout_gsm8k_96.json
    prev_gsm = json.load(open(os.path.join(OUT_DIR, "heldout_gsm8k_96.json")))["arms"]
    for a_name in ["dob_lecam_fast", "dob_only_fast"]:
        ca = np.array([int(r["correct"]) for r in gsm_extra[a_name]["per_sample"]])
        for b_name, b_dict in [("conf_0.35", prev_gsm["conf_0.35"]), ("conf_0.40", prev_gsm["conf_0.40"]), ("space_fast", gsm_extra["space_fast"]), ("dob_only_fast", gsm_extra["dob_only_fast"])]:
            if a_name == b_name:
                continue
            cb = np.array([int(r["correct"]) for r in b_dict["per_sample"]])
            dm, w, l, p, ci = paired_stats_arrays(ca, cb)
            print(f"  {a_name:15s} vs {b_name:14s}: delta={100*dm:+5.1f}% | W/L={w:2d}/{l:2d} | p={p:.4f} | CI=[{100*ci[0]:+5.1f}%, {100*ci[1]:+5.1f}%]", flush=True)

    # ============================================================
    # PART 2: Zero-Retuning Transfer on MBPP Sanitized Test (N=64)
    # ============================================================
    ds_mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    mbpp_items = [ds_mbpp[i] for i in range(64)]
    enc_mbpp = build_mbpp_prompts(tokenizer, mbpp_items)

    mbpp_arms = [
        ("conf_0.60",      "conf_thresh",   {"tau": 0.60}),
        ("conf_0.40",      "conf_thresh",   {"tau": 0.40}),
        ("conf_0.35",      "conf_thresh",   {"tau": 0.35}),
        ("space_r4_t25",   "naive_spacing", {"tau": 0.25, "radius": 4, "c_hi": 0.85, "block_from_all": False}),
        ("dob_only",       "dobrushin",     {"xi": 4.0, "eta": 0.80, "gamma_min": 0.10, "c_min": 0.20}),
        ("dob_lecam",      "dob_lecam",     {"xi": 4.0, "eta": 1.00, "beta_lc": 1.5, "gamma_min": 0.08, "c_min": 0.18}),
        ("dob_lecam_fast", "dob_lecam",     {"xi": 4.0, "eta": 1.20, "beta_lc": 1.5, "gamma_min": 0.07, "c_min": 0.16}),
    ]

    print("\n=== PART 2: MBPP SANITIZED TEST (N=64, ZERO-RETUNING TRANSFER, EXACT PASS@1) ===", flush=True)
    print(f"{'Arm':16s} | {'Pass@1':>13s} | {'SynOK':>6s} | {'NFE':>6s} | {'Spd':>5s} | {'AvgK':>5s} | {'Rep4':>6s} | {'Time':>6s}", flush=True)
    print("-" * 82, flush=True)
    mbpp_res = {}
    for name, method, cfg in mbpp_arms:
        r = evaluate_mbpp_arm(model, enc_mbpp, mbpp_items, tokenizer, method, cfg)
        mbpp_res[name] = r
        print(
            f"{name:16s} | {r['correct']:2d}/64 ({100*r['acc']:5.1f}%) | {100*r['syntax_rate']:5.1f}% | "
            f"{r['avg_nfe']:6.1f} | {r['speedup']:4.2f}x | {r['avg_k']:5.2f} | {r['rep4']:6.3f} | {r['elapsed_s']:5.1f}s",
            flush=True,
        )
        with open(MBPP_JSON, "w", encoding="utf-8") as f:
            json.dump(mbpp_res, f, indent=2)

    print("\n=== MBPP-64 PAIRED SIGNIFICANCE ===", flush=True)
    for a_name in ["dob_lecam", "dob_lecam_fast", "dob_only"]:
        ca = np.array([int(r["correct"]) for r in mbpp_res[a_name]["per_sample"]])
        for b_name in ["conf_0.40", "conf_0.35", "space_r4_t25", "dob_only"]:
            if a_name == b_name:
                continue
            cb = np.array([int(r["correct"]) for r in mbpp_res[b_name]["per_sample"]])
            dm, w, l, p, ci = paired_stats_arrays(ca, cb)
            print(f"  {a_name:15s} vs {b_name:14s}: delta={100*dm:+5.1f}% | W/L={w:2d}/{l:2d} | p={p:.4f} | CI=[{100*ci[0]:+5.1f}%, {100*ci[1]:+5.1f}%]", flush=True)

    print("\nALL DONE!", flush=True)


if __name__ == "__main__":
    main()
