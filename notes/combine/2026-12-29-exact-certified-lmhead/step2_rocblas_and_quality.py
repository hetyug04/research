"""step2_rocblas_and_quality.py
Step 2 frozen scoreboard runner:
  1. Compiles & runs step2_baselines.hip against the active PyTorch ROCm SDK (_rocm_sdk_core).
  2. Benchmarks Baseline 4: PyTorch rocBLAS FP16 F.linear (and F.linear + argmax) for B=1,4,8
     with warm interleaved median-of-5 CUDA events (zero per-step host syncs).
  3. Evaluates EXACT full-vocabulary quality metrics against the exact FP16-weight / FP32-accumulated
     oracle for all baselines (plus reference INT8 W x exact FP16 h).
  4. Cross-checks reconstructed argmax against step2_pred_top1.bin from the actual HIP kernels.
  5. Writes frozen step2_scoreboard.json.
"""

import json
import os
import statistics
import struct
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

WORK_DIR = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-exact-certified-lmhead"
EVAL_BIN = os.path.join(WORK_DIR, "qwen25_eval_640.bin")
HIP_SRC = os.path.join(WORK_DIR, "step2_baselines.hip")
HIP_EXE = os.path.join(WORK_DIR, "step2_baselines.exe")
TIMING_JSON = os.path.join(WORK_DIR, "step2_timing.json")
PRED_TOP1_BIN = os.path.join(WORK_DIR, "step2_pred_top1.bin")
SCOREBOARD_JSON = os.path.join(WORK_DIR, "step2_scoreboard.json")

HARD_MARGIN_TH = 0.5694
HARD_ENT_TH = 2.8616

METHOD_NAMES = [
    "fp16_gemv_fp32acc",
    "lossy_int8_per_row_sdot4_htok",
    "lossy_int8_per_row_sdot4_hg128",
    "lossy_q4_g32_fp32",
    "lossy_q4_g32_sdot4",
    "lossy_q4_g128_fp32",
    "lossy_q4_g128_sdot4",
]


def detect_rocm_root() -> str:
    import _rocm_sdk_core
    return os.path.dirname(os.path.abspath(_rocm_sdk_core.__file__))


def compile_and_run_hip(skip_compile: bool = False):
    rocm_root = detect_rocm_root()
    bitcode = os.path.join(rocm_root, "lib", "llvm", "amdgcn", "bitcode")
    env = os.environ.copy()
    env["HIP_PATH"] = rocm_root
    env["ROCM_PATH"] = rocm_root
    env["PATH"] = os.path.join(rocm_root, "bin") + os.pathsep + env.get("PATH", "")

    if not skip_compile:
        cmd_c = [
            "hipcc", "-O3", "-std=c++17", "--offload-arch=gfx1031",
            f"--rocm-device-lib-path={bitcode}",
            HIP_SRC, "-o", HIP_EXE,
        ]
        print(f"[Step 2] Compiling HIP: {' '.join(cmd_c)}", flush=True)
        r = subprocess.run(cmd_c, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout, flush=True)
            print(r.stderr, file=sys.stderr, flush=True)
            raise RuntimeError(f"hipcc failed with rc={r.returncode}")
        print("[Step 2] hipcc compile OK", flush=True)

    print(f"[Step 2] Running {HIP_EXE} ...", flush=True)
    r = subprocess.run([HIP_EXE, EVAL_BIN, WORK_DIR], env=env, capture_output=True, text=True)
    print(r.stdout, flush=True)
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr, flush=True)
        raise RuntimeError(f"step2_baselines.exe failed with rc={r.returncode}")


def load_eval_bin(path: str):
    with open(path, "rb") as f:
        V, d, N, K = struct.unpack("<iiii", f.read(16))
        W_u16 = np.frombuffer(f.read(V * d * 2), dtype=np.uint16).reshape(V, d).copy()
        H_u16 = np.frombuffer(f.read(N * d * 2), dtype=np.uint16).reshape(N, d).copy()
        reg = np.frombuffer(f.read(N * 4), dtype=np.int32).copy()
        oracle_t1 = np.frombuffer(f.read(N * 4), dtype=np.int32).copy()
        oracle_t40 = np.frombuffer(f.read(N * K * 4), dtype=np.int32).reshape(N, K).copy()
        oracle_t40_z = np.frombuffer(f.read(N * K * 4), dtype=np.float32).reshape(N, K).copy()
        margins = np.frombuffer(f.read(N * 4), dtype=np.float32).copy()
        ents = np.frombuffer(f.read(N * 4), dtype=np.float32).copy()
        topp_cnt = np.frombuffer(f.read(N * 4), dtype=np.int32).copy()
    return V, d, N, K, W_u16, H_u16, reg, oracle_t1, oracle_t40, oracle_t40_z, margins, ents, topp_cnt


def load_pred_top1(path: str):
    with open(path, "rb") as f:
        nm, n = struct.unpack("<ii", f.read(8))
        arr = np.frombuffer(f.read(nm * n * 4), dtype=np.int32).reshape(nm, n).copy()
    return arr


def unpack_q4_soa_to_signed(q_u8: np.ndarray, V: int, d: int) -> np.ndarray:
    """Inverse of llama.cpp-style SoA packing inside each 32-weight (16-byte) sub-chunk."""
    # Shape: [V, d//32, 16] uint8
    qb = q_u8.reshape(V, d // 32, 16)
    lo = (qb & 0x0F).astype(np.int8) - np.int8(8)
    hi = ((qb >> 4) & 0x0F).astype(np.int8) - np.int8(8)
    return np.concatenate([lo, hi], axis=2).reshape(V, d)


def bench_rocblas(W_fp16: torch.Tensor, H_fp16: torch.Tensor, oracle_t1: np.ndarray, oracle_t40: np.ndarray, oracle_t40_z: np.ndarray):
    V, d = W_fp16.shape
    N = H_fp16.shape[0]
    w_bytes = V * d * 2
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    # 128 MB Infinity Cache READ-ONLY flush buffer (> 96 MB L3 on RX 6750 XT, zero dirty writeback!)
    flush_buf = torch.ones((128 * 1024 * 1024) // 2, dtype=torch.float16, device=W_fp16.device)
    flush_out = torch.empty((), dtype=torch.float32, device=W_fp16.device)

    results = {"cold_l3": {}, "hot_l3": {}}
    for B in (1, 4, 8):
        n_batches = N // B
        h_batches = [H_fp16[bi * B : (bi + 1) * B] for bi in range(n_batches)]
        c_s = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
        c_e = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]

        # Warmup >= 2 full passes
        for _ in range(2):
            for hb in h_batches:
                z = F.linear(hb, W_fp16)
                _ = z.argmax(dim=-1)
        torch.cuda.synchronize()

        hot_lin, hot_arg = [], []
        cold_lin, cold_arg = [], []
        for r in range(5):
            # Hot-L3 (back-to-back)
            ev_s.record()
            for hb in h_batches:
                _ = F.linear(hb, W_fp16)
            ev_e.record()
            torch.cuda.synchronize()
            hot_lin.append(ev_s.elapsed_time(ev_e) / N)

            ev_s.record()
            for hb in h_batches:
                z = F.linear(hb, W_fp16)
                _ = z.argmax(dim=-1)
            ev_e.record()
            torch.cuda.synchronize()
            hot_arg.append(ev_s.elapsed_time(ev_e) / N)

            # Cold-L3 (128 MB read-only Infinity Cache flush before every batch, zero per-batch host sync)
            for bi, hb in enumerate(h_batches):
                torch.sum(flush_buf, dim=0, dtype=torch.float32, out=flush_out)
                c_s[bi].record()
                _ = F.linear(hb, W_fp16)
                c_e[bi].record()
            torch.cuda.synchronize()
            cold_lin.append(sum(c_s[bi].elapsed_time(c_e[bi]) for bi in range(n_batches)) / N)

            for bi, hb in enumerate(h_batches):
                torch.sum(flush_buf, dim=0, dtype=torch.float32, out=flush_out)
                c_s[bi].record()
                z = F.linear(hb, W_fp16)
                _ = z.argmax(dim=-1)
                c_e[bi].record()
            torch.cuda.synchronize()
            cold_arg.append(sum(c_s[bi].elapsed_time(c_e[bi]) for bi in range(n_batches)) / N)

        def summ(ss, includes_argmax: bool):
            med = statistics.median(ss)
            med_b = med * B
            rw = w_bytes + B * d * 2 + B * V * 2  # F.linear outputs FP16 [B, V]
            return {
                "samples_ms_per_tok": [round(x, 5) for x in ss],
                "min_ms_per_tok": round(min(ss), 5),
                "median_ms_per_tok": round(med, 5),
                "max_ms_per_tok": round(max(ss), 5),
                "spread_ms_per_tok": round(max(ss) - min(ss), 5),
                "median_ms_per_batch": round(med_b, 5),
                "effective_weight_gbs": round(w_bytes / (med_b * 1e6), 2),
                "effective_rw_gbs": round(rw / (med_b * 1e6), 2),
                "includes_argmax": includes_argmax,
            }

        results["hot_l3"][f"B{B}"] = summ(hot_arg, True)
        results["hot_l3"][f"B{B}_linear_only"] = summ(hot_lin, False)
        results["cold_l3"][f"B{B}"] = summ(cold_arg, True)
        results["cold_l3"][f"B{B}_linear_only"] = summ(cold_lin, False)
        print(
            f"  rocBLAS FP16 F.linear+argmax B{B}: "
            f"COLD={results['cold_l3'][f'B{B}']['median_ms_per_tok']:.4f} ms/t ({results['cold_l3'][f'B{B}']['effective_weight_gbs']:.1f} GB/s)  "
            f"HOT={results['hot_l3'][f'B{B}']['median_ms_per_tok']:.4f} ms/t ({results['hot_l3'][f'B{B}']['effective_weight_gbs']:.1f} GB/s)  "
            f"[cold lin-only: {results['cold_l3'][f'B{B}_linear_only']['median_ms_per_tok']:.4f} ms/t]",
            flush=True,
        )

    del flush_buf

    # Check accuracy of rocBLAS FP16 F.linear vs exact FP32 oracle
    mism = 0
    max_err_t40 = 0.0
    mean_err_t40 = 0.0
    for s in range(0, N, 64):
        z = F.linear(H_fp16[s : s + 64], W_fp16).float()
        pred = z.argmax(dim=-1).cpu().numpy()
        mism += int((pred != oracle_t1[s : s + 64]).sum())
        idx = torch.from_numpy(oracle_t40[s : s + 64]).long().to(W_fp16.device)
        z_t40 = z.gather(1, idx).cpu().numpy()
        diff = np.abs(z_t40 - oracle_t40_z[s : s + 64])
        max_err_t40 = max(max_err_t40, float(diff.max()))
        mean_err_t40 += float(diff.sum())
    mean_err_t40 /= float(oracle_t40_z.size)
    results["verify_vs_fp32_oracle"] = {
        "top1_mismatches": mism,
        "top40_max_abs_err": round(max_err_t40, 6),
        "top40_mean_abs_err": round(mean_err_t40, 6),
    }
    return results


def top_p_prefix_len(sorted_probs: torch.Tensor, p: float = 0.9) -> torch.Tensor:
    cs = torch.cumsum(sorted_probs, dim=-1)
    # Minimal prefix length k such that sum(probs[:k]) >= p
    return (cs < p).sum(dim=-1) + 1


@torch.no_grad()
def evaluate_method_full_vocab(
    name: str,
    logits_fn,
    W_f32: torch.Tensor,
    H_f32: torch.Tensor,
    reg: np.ndarray,
    oracle_t1: np.ndarray,
    hard_mask: np.ndarray,
    hip_pred_t1: np.ndarray = None,
    chunk: int = 32,
):
    N = H_f32.shape[0]
    V = W_f32.shape[0]
    device = W_f32.device

    pred_t1 = np.empty(N, dtype=np.int32)
    t10_exact_mism = np.zeros(N, dtype=np.int32)
    t10_recall = np.zeros(N, dtype=np.float64)
    t40_exact_mism = np.zeros(N, dtype=np.int32)
    t40_recall = np.zeros(N, dtype=np.float64)
    topp_exact_mism = np.zeros(N, dtype=np.int32)
    topp_recall = np.zeros(N, dtype=np.float64)
    topp_jaccard = np.zeros(N, dtype=np.float64)
    kl_o_l = np.zeros(N, dtype=np.float64)
    kl_l_o = np.zeros(N, dtype=np.float64)
    max_abs_err = np.zeros(N, dtype=np.float64)
    mean_abs_err = np.zeros(N, dtype=np.float64)
    p95_abs_err_max = np.zeros(N, dtype=np.float64)

    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        B = e - s
        z_o = F.linear(H_f32[s:e], W_f32)  # exact FP16-weight / FP32-accumulated oracle
        z_l = logits_fn(s, e)              # exact reconstructed FP32 logits for this baseline

        # Logit error
        err = (z_l - z_o).abs()
        max_abs_err[s:e] = err.max(dim=-1).values.cpu().numpy()
        mean_abs_err[s:e] = err.mean(dim=-1).cpu().numpy()
        # Sampled/exact p95 across V per token
        p95_abs_err_max[s:e] = torch.kthvalue(err, int(0.95 * V), dim=-1).values.cpu().numpy()

        # Log-softmax & exact KL in both directions
        logp_o = F.log_softmax(z_o, dim=-1)
        logp_l = F.log_softmax(z_l, dim=-1)
        p_o = logp_o.exp()
        p_l = logp_l.exp()
        kl_ol = (p_o * (logp_o - logp_l)).sum(dim=-1).clamp_min(0.0)
        kl_lo = (p_l * (logp_l - logp_o)).sum(dim=-1).clamp_min(0.0)
        kl_o_l[s:e] = kl_ol.cpu().numpy()
        kl_l_o[s:e] = kl_lo.cpu().numpy()

        # Top-1, Top-10, Top-40
        ov40, oi40 = torch.topk(z_o, 40, dim=-1, largest=True, sorted=True)
        lv40, li40 = torch.topk(z_l, 40, dim=-1, largest=True, sorted=True)

        pred_t1[s:e] = li40[:, 0].cpu().numpy()
        oi40_np = oi40.cpu().numpy()
        li40_np = li40.cpu().numpy()

        for i in range(B):
            gi = s + i
            o10, l10 = oi40_np[i, :10], li40_np[i, :10]
            o40, l40 = oi40_np[i], li40_np[i]
            t10_exact_mism[gi] = 0 if np.array_equal(o10, l10) else 1
            t10_recall[gi] = len(set(o10.tolist()).intersection(l10.tolist())) / 10.0
            t40_exact_mism[gi] = 0 if np.array_equal(o40, l40) else 1
            t40_recall[gi] = len(set(o40.tolist()).intersection(l40.tolist())) / 40.0

        # Exact top-p=0.9 nucleus set comparison
        # Fast GPU path: sort only when needed (max nucleus <= 2725 on eval_640, so topk(4096) covers 100% of tokens!)
        # Assert fallback if any row fails to reach cumulative prob 0.9 inside top-4096.
        k_check = 4096
        op_v, op_i = torch.topk(p_o, k_check, dim=-1, largest=True, sorted=True)
        lp_v, lp_i = torch.topk(p_l, k_check, dim=-1, largest=True, sorted=True)
        o_ok = (op_v.sum(dim=-1) >= 0.9)
        l_ok = (lp_v.sum(dim=-1) >= 0.9)
        o_lens = top_p_prefix_len(op_v, 0.9).cpu().numpy()
        l_lens = top_p_prefix_len(lp_v, 0.9).cpu().numpy()
        op_i_np = op_i.cpu().numpy()
        lp_i_np = lp_i.cpu().numpy()

        for i in range(B):
            gi = s + i
            if bool(o_ok[i].item()) and bool(l_ok[i].item()):
                oset = set(op_i_np[i, : o_lens[i]].tolist())
                lset = set(lp_i_np[i, : l_lens[i]].tolist())
            else:
                # Exact full-vocab sort fallback
                osv, osi = torch.sort(p_o[i], descending=True)
                lsv, lsi = torch.sort(p_l[i], descending=True)
                ol = int(top_p_prefix_len(osv, 0.9).item())
                ll = int(top_p_prefix_len(lsv, 0.9).item())
                oset = set(osi[:ol].cpu().numpy().tolist())
                lset = set(lsi[:ll].cpu().numpy().tolist())
            inter = len(oset.intersection(lset))
            union = len(oset) + len(lset) - inter
            topp_exact_mism[gi] = 0 if oset == lset else 1
            topp_recall[gi] = inter / max(len(oset), 1)
            topp_jaccard[gi] = inter / max(union, 1)

    def reg_mism(mask):
        cnt = int((pred_t1[mask] != oracle_t1[mask]).sum())
        tot = int(mask.sum())
        return {"mismatches": cnt, "total": tot, "rate": round(cnt / tot, 6)}

    all_mask = np.ones(N, dtype=bool)
    hip_diff = None
    if hip_pred_t1 is not None:
        hip_diff = int((pred_t1 != hip_pred_t1).sum())

    # Sanity check oracle_t1 matches our recomputed z_o argmax
    res = {
        "hip_kernel_top1_vs_recon_diff": hip_diff,
        "top1_mismatch": {
            "overall": reg_mism(all_mask),
            "wikitext_test": reg_mism(reg == 0),
            "gsm8k_test": reg_mism(reg == 1),
            "ar_decode": reg_mism(reg == 2),
            "hard_subset": reg_mism(hard_mask),
        },
        "top10": {
            "exact_ordered_mismatch_rate": round(float(t10_exact_mism.mean()), 6),
            "exact_ordered_mismatches": int(t10_exact_mism.sum()),
            "mean_set_recall": round(float(t10_recall.mean()), 6),
        },
        "top40": {
            "exact_ordered_mismatch_rate": round(float(t40_exact_mism.mean()), 6),
            "exact_ordered_mismatches": int(t40_exact_mism.sum()),
            "mean_set_recall": round(float(t40_recall.mean()), 6),
        },
        "topp90_nucleus": {
            "exact_set_mismatch_rate": round(float(topp_exact_mism.mean()), 6),
            "exact_set_mismatches": int(topp_exact_mism.sum()),
            "mean_recall": round(float(topp_recall.mean()), 6),
            "mean_jaccard": round(float(topp_jaccard.mean()), 6),
        },
        "kl_oracle_to_lossy": {
            "mean": round(float(kl_o_l.mean()), 6),
            "p95": round(float(np.percentile(kl_o_l, 95)), 6),
            "max": round(float(kl_o_l.max()), 6),
        },
        "kl_lossy_to_oracle": {
            "mean": round(float(kl_l_o.mean()), 6),
            "p95": round(float(np.percentile(kl_l_o, 95)), 6),
            "max": round(float(kl_l_o.max()), 6),
        },
        "abs_logit_error": {
            "mean_all_entries": round(float(mean_abs_err.mean()), 6),
            "p95_per_token_median": round(float(np.median(p95_abs_err_max)), 6),
            "max_per_token_mean": round(float(max_abs_err.mean()), 6),
            "max_per_token_p95": round(float(np.percentile(max_abs_err, 95)), 6),
            "max_overall": round(float(max_abs_err.max()), 6),
        },
    }
    print(
        f"  [Q] {name:32s} top1={res['top1_mismatch']['overall']['mismatches']:3d}/640 "
        f"(hard={res['top1_mismatch']['hard_subset']['mismatches']:3d}/231 "
        f"wt={res['top1_mismatch']['wikitext_test']['mismatches']:3d} "
        f"gsm={res['top1_mismatch']['gsm8k_test']['mismatches']:3d} "
        f"ar={res['top1_mismatch']['ar_decode']['mismatches']:3d})  "
        f"t10_rec={res['top10']['mean_set_recall']:.4f}  "
        f"t40_rec={res['top40']['mean_set_recall']:.4f}  "
        f"topp_mism={res['topp90_nucleus']['exact_set_mismatches']:3d}  "
        f"KL(o||l)={res['kl_oracle_to_lossy']['mean']:.5f}  "
        f"max_err={res['abs_logit_error']['max_overall']:.4f}  "
        f"(hip_diff={hip_diff})",
        flush=True,
    )
    return res


def main():
    t0 = time.perf_counter()
    skip_hip = "--skip-hip" in sys.argv
    skip_compile = "--skip-compile" in sys.argv
    if not skip_hip:
        compile_and_run_hip(skip_compile=skip_compile)

    with open(TIMING_JSON, "r", encoding="utf-8") as f:
        hip_timing = json.load(f)

    device = torch.device("cuda:0")
    V, d, N, K, W_u16, H_u16, reg, oracle_t1, oracle_t40, oracle_t40_z, margins, ents, topp_cnt = load_eval_bin(EVAL_BIN)
    hard_mask = (margins <= HARD_MARGIN_TH) | (ents >= HARD_ENT_TH)
    print(f"[Step 2] Loaded {EVAL_BIN}: V={V} d={d} N={N} hard_subset={int(hard_mask.sum())}/640", flush=True)

    hip_top1 = load_pred_top1(PRED_TOP1_BIN)  # [NUM_METHODS, N]

    W_fp16 = torch.from_numpy(W_u16).view(torch.float16).to(device).contiguous()
    H_fp16 = torch.from_numpy(H_u16).view(torch.float16).to(device).contiguous()
    W_f32 = W_fp16.float()
    H_f32 = H_fp16.float()

    # Verify our oracle_t1 matches exact FP32 matmul
    check_mism = 0
    for s in range(0, N, 64):
        z = F.linear(H_f32[s : s + 64], W_f32)
        check_mism += int((z.argmax(dim=-1).cpu().numpy() != oracle_t1[s : s + 64]).sum())
    print(f"[Step 2] Oracle self-check (PyTorch FP32 matmul vs oracle_top1): {check_mism}/{N} mismatches", flush=True)

    # Benchmark Baseline 4: PyTorch rocBLAS FP16 F.linear
    print("[Step 2] Benchmarking Baseline 4: PyTorch rocBLAS FP16 F.linear (B=1,4,8)...", flush=True)
    rocblas_res = bench_rocblas(W_fp16, H_fp16, oracle_t1, oracle_t40, oracle_t40_z)

    # Quality evaluation across all methods
    print("[Step 2] Evaluating exact full-vocab quality metrics...", flush=True)
    quality = {}

    # 1. rocBLAS FP16 F.linear (exact FP16-accum path)
    quality["rocblas_fp16_flinear"] = evaluate_method_full_vocab(
        "rocblas_fp16_flinear",
        lambda s, e: F.linear(H_fp16[s:e], W_fp16).float(),
        W_f32, H_f32, reg, oracle_t1, hard_mask, hip_pred_t1=None, chunk=32,
    )

    # 2. INT8 per-row baselines (exact dump from HIP kernel!)
    dump_i8 = os.path.join(WORK_DIR, "step2_dump_i8.bin")
    with open(dump_i8, "rb") as f:
        Q_i8 = np.frombuffer(f.read(V * d), dtype=np.int8).reshape(V, d).copy()
        S_i8 = np.frombuffer(f.read(V * 4), dtype=np.float32).copy()
        H_qt = np.frombuffer(f.read(N * d), dtype=np.int8).reshape(N, d).copy()
        SH_t = np.frombuffer(f.read(N * 4), dtype=np.float32).copy()
        H_q128 = np.frombuffer(f.read(N * d), dtype=np.int8).reshape(N, d).copy()
        SH_128 = np.frombuffer(f.read(N * (d // 128) * 4), dtype=np.float32).reshape(N, d // 128).copy()

    # Dequantize Q_i8 on GPU once (fits in 0.93 GB FP32)
    W_i8_q_f32 = torch.from_numpy(Q_i8).to(device).float()
    S_i8_gpu = torch.from_numpy(S_i8).to(device).unsqueeze(0)  # [1, V]
    H_qt_f32 = torch.from_numpy(H_qt).to(device).float()
    SH_t_gpu = torch.from_numpy(SH_t).to(device).unsqueeze(1)  # [N, 1]
    H_q128_f32 = torch.from_numpy(H_q128).to(device).float().view(N, d // 128, 128)
    SH_128_gpu = torch.from_numpy(SH_128).to(device).unsqueeze(2)  # [N, 12, 1]
    H_q128_deq = (H_q128_f32 * SH_128_gpu).view(N, d)

    quality["lossy_int8_per_row_sdot4_htok"] = evaluate_method_full_vocab(
        "lossy_int8_per_row_sdot4_htok",
        lambda s, e: F.linear(H_qt_f32[s:e], W_i8_q_f32) * S_i8_gpu * SH_t_gpu[s:e],
        W_f32, H_f32, reg, oracle_t1, hard_mask,
        hip_pred_t1=hip_top1[METHOD_NAMES.index("lossy_int8_per_row_sdot4_htok")],
    )
    quality["lossy_int8_per_row_sdot4_hg128"] = evaluate_method_full_vocab(
        "lossy_int8_per_row_sdot4_hg128",
        lambda s, e: F.linear(H_q128_deq[s:e], W_i8_q_f32) * S_i8_gpu,
        W_f32, H_f32, reg, oracle_t1, hard_mask,
        hip_pred_t1=hip_top1[METHOD_NAMES.index("lossy_int8_per_row_sdot4_hg128")],
    )
    # Reference: INT8 W x exact FP16/FP32 H (no activation quantization loss)
    quality["lossy_int8_per_row_exact_h_ref"] = evaluate_method_full_vocab(
        "lossy_int8_per_row_exact_h_ref",
        lambda s, e: F.linear(H_f32[s:e], W_i8_q_f32) * S_i8_gpu,
        W_f32, H_f32, reg, oracle_t1, hard_mask, hip_pred_t1=None,
    )
    del W_i8_q_f32, Q_i8
    torch.cuda.empty_cache()

    # 3. Q4_0 G=32 baselines (exact dump from HIP kernel!)
    dump_q4_32 = os.path.join(WORK_DIR, "step2_dump_q4_g32.bin")
    with open(dump_q4_32, "rb") as f:
        Q4_32_raw = np.frombuffer(f.read(V * (d // 2)), dtype=np.uint8).copy()
        S4_32_u16 = np.frombuffer(f.read(V * (d // 32) * 2), dtype=np.uint16).reshape(V, d // 32).copy()
        H_q32 = np.frombuffer(f.read(N * d), dtype=np.int8).reshape(N, d).copy()
        SH_32 = np.frombuffer(f.read(N * (d // 32) * 4), dtype=np.float32).reshape(N, d // 32).copy()

    Q4_32_i8 = unpack_q4_soa_to_signed(Q4_32_raw, V, d)
    W_q4_32_f32 = torch.from_numpy(Q4_32_i8).to(device).view(V, d // 32, 32).float()
    S4_32_f32 = torch.from_numpy(S4_32_u16).view(torch.float16).to(device).float().unsqueeze(2)
    W_q4_32_f32 = (W_q4_32_f32 * S4_32_f32).view(V, d)
    H_q32_deq = (torch.from_numpy(H_q32).to(device).float().view(N, d // 32, 32) *
                 torch.from_numpy(SH_32).to(device).unsqueeze(2)).view(N, d)

    quality["lossy_q4_g32_fp32"] = evaluate_method_full_vocab(
        "lossy_q4_g32_fp32",
        lambda s, e: F.linear(H_f32[s:e], W_q4_32_f32),
        W_f32, H_f32, reg, oracle_t1, hard_mask,
        hip_pred_t1=hip_top1[METHOD_NAMES.index("lossy_q4_g32_fp32")],
    )
    quality["lossy_q4_g32_sdot4"] = evaluate_method_full_vocab(
        "lossy_q4_g32_sdot4",
        lambda s, e: F.linear(H_q32_deq[s:e], W_q4_32_f32),
        W_f32, H_f32, reg, oracle_t1, hard_mask,
        hip_pred_t1=hip_top1[METHOD_NAMES.index("lossy_q4_g32_sdot4")],
    )
    del W_q4_32_f32, Q4_32_raw, Q4_32_i8
    torch.cuda.empty_cache()

    # 4. Q4_0 G=128 baselines (exact dump from HIP kernel!)
    dump_q4_128 = os.path.join(WORK_DIR, "step2_dump_q4_g128.bin")
    with open(dump_q4_128, "rb") as f:
        Q4_128_raw = np.frombuffer(f.read(V * (d // 2)), dtype=np.uint8).copy()
        S4_128_u16 = np.frombuffer(f.read(V * (d // 128) * 2), dtype=np.uint16).reshape(V, d // 128).copy()
        H_q128_2 = np.frombuffer(f.read(N * d), dtype=np.int8).reshape(N, d).copy()
        SH_128_2 = np.frombuffer(f.read(N * (d // 128) * 4), dtype=np.float32).reshape(N, d // 128).copy()

    Q4_128_i8 = unpack_q4_soa_to_signed(Q4_128_raw, V, d)
    W_q4_128_f32 = torch.from_numpy(Q4_128_i8).to(device).view(V, d // 128, 128).float()
    S4_128_f32 = torch.from_numpy(S4_128_u16).view(torch.float16).to(device).float().unsqueeze(2)
    W_q4_128_f32 = (W_q4_128_f32 * S4_128_f32).view(V, d)
    H_q128_deq2 = (torch.from_numpy(H_q128_2).to(device).float().view(N, d // 128, 128) *
                   torch.from_numpy(SH_128_2).to(device).unsqueeze(2)).view(N, d)

    quality["lossy_q4_g128_fp32"] = evaluate_method_full_vocab(
        "lossy_q4_g128_fp32",
        lambda s, e: F.linear(H_f32[s:e], W_q4_128_f32),
        W_f32, H_f32, reg, oracle_t1, hard_mask,
        hip_pred_t1=hip_top1[METHOD_NAMES.index("lossy_q4_g128_fp32")],
    )
    quality["lossy_q4_g128_sdot4"] = evaluate_method_full_vocab(
        "lossy_q4_g128_sdot4",
        lambda s, e: F.linear(H_q128_deq2[s:e], W_q4_128_f32),
        W_f32, H_f32, reg, oracle_t1, hard_mask,
        hip_pred_t1=hip_top1[METHOD_NAMES.index("lossy_q4_g128_sdot4")],
    )
    del W_q4_128_f32, Q4_128_raw, Q4_128_i8

    # Clean up large intermediate weight dumps (keep step2_pred_top1.bin & JSONs)
    for p in (dump_i8, dump_q4_32, dump_q4_128):
        if os.path.exists(p):
            os.remove(p)

    # Assemble frozen scoreboard
    scoreboard = {
        "schema_version": "step2_frozen_v1",
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "device": hip_timing["device"],
        "arch": hip_timing["arch"],
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
        "rocm_sdk_root": detect_rocm_root(),
        "eval_dataset": EVAL_BIN,
        "V": V,
        "d": d,
        "N": N,
        "hard_subset_criteria": {
            "rule": "(margins <= 0.5694) | (entropies >= 2.8616)",
            "count": int(hard_mask.sum()),
        },
        "regimes": {
            "wikitext_test": int((reg == 0).sum()),
            "gsm8k_test": int((reg == 1).sum()),
            "ar_decode": int((reg == 2).sum()),
        },
        "oracle_self_check_mismatches": check_mism,
        "fp16_hip_verify": hip_timing["fp16_verify"],
        "fp16_b1_nologit_hot_ms_per_tok": hip_timing["fp16_b1_nologit_hot_ms_per_tok"],
        "fp16_b1_nologit_cold_ms_per_tok": hip_timing["fp16_b1_nologit_cold_ms_per_tok"],
        "setup_quant_ms": hip_timing["setup_quant_ms"],
        "vram_bytes": hip_timing["vram_bytes"],
        "quality_note": (
            "Single-step next-token full-vocabulary (V=151936) divergence evaluated on 640 real hidden states "
            "across wikitext_test (256), gsm8k_test (256), and ar_decode (128), plus hard_subset (231). "
            "All lossy metrics are reconstructed from the exact GPU-quantized buffers dumped by the timed HIP kernels "
            "and cross-checked against step2_pred_top1.bin."
        ),
        "baselines_hip": hip_timing["methods"],
        "baseline_rocblas_fp16": rocblas_res,
        "quality_vs_exact_fp32_oracle": quality,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }

    with open(SCOREBOARD_JSON, "w", encoding="utf-8") as f:
        json.dump(scoreboard, f, indent=2)
    print(f"[Step 2] Frozen scoreboard written to {SCOREBOARD_JSON} ({scoreboard['wall_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
