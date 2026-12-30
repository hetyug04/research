"""
step4_audit.py
Step 4 Cold Independent Benchmark-Patching & Adversarial Audit Orchestrator.

1. Verifies disjointness of cal_128 vs eval_640, computes cal_128 / WT-cal / GSM-cal outlier dim lists
   and measures exact outlier-extraction setup cost + energy shares across regimes + isotropic Gaussian OOD.
2. Compiles & runs step4_audit.hip -> step4_hip_raw.json.
3. Benchmarks rocBLAS FP16 GEMM (F.linear + argmax AND linear-only) for B=1,2,4,8,16,32 (cold_l3 & hot_l3)
   BOTH default AND with PYTORCH_TUNABLEOP_ENABLED=1 (fresh subprocess with TunableOp CSV).
4. Diagnoses the exact K=40 ord_mism=1 row in FP64 vs PyTorch FP32 vs GPU kernel!
5. Computes exact per-regime survivor breakdowns (WT, GSM, AR, hard_subset), tied/untied VRAM table,
   offline setup break-even token count, and exact kill-criterion verdicts.
6. Writes step4_audit_results.json.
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
CAL_BIN = os.path.join(WORK_DIR, "qwen25_cal_128.bin")
CAL32_TXT = os.path.join(WORK_DIR, "step3_cal_outliers32.txt")
WT_CAL32_TXT = os.path.join(WORK_DIR, "step4_wt_cal32.txt")
GSM_CAL32_TXT = os.path.join(WORK_DIR, "step4_gsm_cal32.txt")
HIP_SRC = os.path.join(WORK_DIR, "step4_audit.hip")
HIP_EXE = os.path.join(WORK_DIR, "step4_audit.exe")
HIP_RAW_JSON = os.path.join(WORK_DIR, "step4_hip_raw.json")
TUNABLE_CSV = os.path.join(WORK_DIR, "step4_tunableop.csv")
ROCBLAS_DEFAULT_JSON = os.path.join(WORK_DIR, "step4_rocblas_default.json")
ROCBLAS_TUNED_JSON = os.path.join(WORK_DIR, "step4_rocblas_tuned.json")
OUT_JSON = os.path.join(WORK_DIR, "step4_audit_results.json")

HARD_MARGIN_TH = 0.5694
HARD_ENT_TH = 2.8616


def detect_rocm_root() -> str:
    import _rocm_sdk_core
    return os.path.dirname(os.path.abspath(_rocm_sdk_core.__file__))


def load_cal_bin(path: str):
    with open(path, "rb") as f:
        V, d, N = struct.unpack("<iii", f.read(12))
        H = np.frombuffer(f.read(N * d * 2), dtype=np.float16).reshape(N, d).astype(np.float32)
        reg = np.frombuffer(f.read(N * 4), dtype=np.int32).copy()
    return V, d, N, H, reg


def load_eval_bin_meta(path: str):
    with open(path, "rb") as f:
        V, d, N, K = struct.unpack("<iiii", f.read(16))
        W_u16 = np.frombuffer(f.read(V * d * 2), dtype=np.uint16).reshape(V, d)
        H_u16 = np.frombuffer(f.read(N * d * 2), dtype=np.uint16).reshape(N, d)
        reg = np.frombuffer(f.read(N * 4), dtype=np.int32).copy()
        ora1 = np.frombuffer(f.read(N * 4), dtype=np.int32).copy()
        ora40 = np.frombuffer(f.read(N * K * 4), dtype=np.int32).reshape(N, K).copy()
        ora40z = np.frombuffer(f.read(N * K * 4), dtype=np.float32).reshape(N, K).copy()
        margins = np.frombuffer(f.read(N * 4), dtype=np.float32).copy()
        ents = np.frombuffer(f.read(N * 4), dtype=np.float32).copy()
        topp90 = np.frombuffer(f.read(N * 4), dtype=np.int32).copy()
        W_f16 = W_u16.view(np.float16).copy()
        H_f16 = H_u16.view(np.float16).copy()
    return V, d, N, K, W_f16, H_f16, reg, ora1, ora40, ora40z, margins, ents, topp90


def pct_stats(arr):
    a = np.sort(np.asarray(arr, dtype=np.float64))
    n = len(a)
    p = lambda q: float(a[min(n - 1, int(q * n))])
    return {
        "count": int(n),
        "mean": round(float(a.mean()), 2),
        "p50": round(p(0.50), 2),
        "p75": round(p(0.75), 2),
        "p90": round(p(0.90), 2),
        "p95": round(p(0.95), 2),
        "p99": round(p(0.99), 2),
        "max": int(a[-1]),
    }


def rocblas_worker(out_path: str, label: str):
    """Benchmark rocBLAS FP16 F.linear (+argmax and linear-only) for B=1,2,4,8,16,32."""
    V, d, N, K, W_f16, H_f16, *_ = load_eval_bin_meta(EVAL_BIN)
    device = torch.device("cuda")
    W = torch.from_numpy(W_f16).to(device)
    H = torch.from_numpy(H_f16).to(device)
    flush_buf = torch.ones((128 * 1024 * 1024) // 2, dtype=torch.float16, device=device)
    flush_out = torch.empty((), dtype=torch.float32, device=device)
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    res = {
        "label": label,
        "tunableop_enabled": os.environ.get("PYTORCH_TUNABLEOP_ENABLED", "0"),
        "cold_l3": {},
        "hot_l3": {},
    }
    for B in (1, 2, 4, 8, 16, 32):
        n_batches = N // B
        h_batches = [H[bi * B : (bi + 1) * B] for bi in range(n_batches)]
        c_s = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
        c_e = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]

        # Warmup (for TunableOp, 3 passes ensures tuning completes & caches!)
        n_warm = 3 if res["tunableop_enabled"] == "1" else 2
        for _ in range(n_warm):
            for hb in h_batches:
                z = F.linear(hb, W)
                _ = z.argmax(dim=-1)
        torch.cuda.synchronize()

        cold_arg, cold_lin, hot_arg, hot_lin = [], [], [], []
        for _ in range(5):
            # cold_l3 argmax
            for bi, hb in enumerate(h_batches):
                torch.sum(flush_buf, dim=0, dtype=torch.float32, out=flush_out)
                c_s[bi].record()
                z = F.linear(hb, W)
                _ = z.argmax(dim=-1)
                c_e[bi].record()
            torch.cuda.synchronize()
            cold_arg.append(sum(c_s[bi].elapsed_time(c_e[bi]) for bi in range(n_batches)) / N)

            # cold_l3 linear only
            for bi, hb in enumerate(h_batches):
                torch.sum(flush_buf, dim=0, dtype=torch.float32, out=flush_out)
                c_s[bi].record()
                _ = F.linear(hb, W)
                c_e[bi].record()
            torch.cuda.synchronize()
            cold_lin.append(sum(c_s[bi].elapsed_time(c_e[bi]) for bi in range(n_batches)) / N)

            # hot_l3 argmax
            ev_s.record()
            for hb in h_batches:
                z = F.linear(hb, W)
                _ = z.argmax(dim=-1)
            ev_e.record()
            torch.cuda.synchronize()
            hot_arg.append(ev_s.elapsed_time(ev_e) / N)

            # hot_l3 linear only
            ev_s.record()
            for hb in h_batches:
                _ = F.linear(hb, W)
            ev_e.record()
            torch.cuda.synchronize()
            hot_lin.append(ev_s.elapsed_time(ev_e) / N)

        def summ(ss):
            s = sorted(ss)
            return {
                "samples": [round(x, 5) for x in ss],
                "min": round(s[0], 5),
                "median": round(s[len(s) // 2], 5),
                "max": round(s[-1], 5),
                "spread": round(s[-1] - s[0], 5),
            }

        res["cold_l3"][f"B{B}_argmax"] = summ(cold_arg)
        res["cold_l3"][f"B{B}_lin_only"] = summ(cold_lin)
        res["hot_l3"][f"B{B}_argmax"] = summ(hot_arg)
        res["hot_l3"][f"B{B}_lin_only"] = summ(hot_lin)
        print(
            f"  [{label}] B={B:2d} COLD argmax=[{res['cold_l3'][f'B{B}_argmax']['min']:.4f}, "
            f"{res['cold_l3'][f'B{B}_argmax']['median']:.4f}, {res['cold_l3'][f'B{B}_argmax']['max']:.4f}] ms/t  "
            f"lin_only={res['cold_l3'][f'B{B}_lin_only']['median']:.4f}  HOT={res['hot_l3'][f'B{B}_argmax']['median']:.4f}",
            flush=True,
        )

    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--rocblas-worker":
        rocblas_worker(sys.argv[2], sys.argv[3])
        return

    t0 = time.perf_counter()
    # ------------------------------------------------------------------
    # 1. Outlier extraction + disjointness check + energy shares
    # ------------------------------------------------------------------
    V_c, d_c, N_c, H_cal, reg_cal = load_cal_bin(CAL_BIN)
    t_ext0 = time.perf_counter()
    e_all = (H_cal ** 2).mean(axis=0)
    cal32 = np.argsort(-e_all)[:32].tolist()
    outlier_extract_ms = (time.perf_counter() - t_ext0) * 1000.0

    with open(CAL32_TXT) as f:
        s3_cal32 = [int(x) for x in f.read().split()]
    cal32_matches_step3 = (cal32 == s3_cal32)

    e_wt_cal = (H_cal[reg_cal == 0] ** 2).mean(axis=0)
    e_gsm_cal = (H_cal[reg_cal == 1] ** 2).mean(axis=0)
    wt_cal32 = np.argsort(-e_wt_cal)[:32].tolist()
    gsm_cal32 = np.argsort(-e_gsm_cal)[:32].tolist()
    with open(WT_CAL32_TXT, "w") as f:
        f.write(" ".join(str(x) for x in wt_cal32) + "\n")
    with open(GSM_CAL32_TXT, "w") as f:
        f.write(" ".join(str(x) for x in gsm_cal32) + "\n")

    V, d, N, K, W_f16, H_f16, reg_eval, ora1, ora40, ora40z, margins, ents, topp90 = load_eval_bin_meta(EVAL_BIN)
    H_eval_f32 = H_f16.astype(np.float32)

    # Check ZERO exact row overlap between H_cal and H_eval!
    cal_set = set(H_cal.tobytes()[i * d * 4 : (i + 1) * d * 4] for i in range(N_c))
    eval_overlap = sum(1 for i in range(N) if H_eval_f32.tobytes()[i * d * 4 : (i + 1) * d * 4] in cal_set)

    def energy_share(H_mat, dims):
        en = (H_mat ** 2).mean(axis=0)
        return round(float(en[dims].sum() / en.sum()), 4)

    overlap_wt_gsm_dims = len(set(wt_cal32) & set(gsm_cal32))
    outlier_audit = {
        "cal32_matches_step3": cal32_matches_step3,
        "cal_eval_exact_vector_overlap": eval_overlap,
        "outlier_extract_cpu_ms": round(outlier_extract_ms, 3),
        "wt_cal32_gsm_cal32_dim_overlap": overlap_wt_gsm_dims,
        "energy_share_cal32": {
            "on_cal_128": energy_share(H_cal, cal32),
            "on_eval_640": energy_share(H_eval_f32, cal32),
            "on_wt_eval_256": energy_share(H_eval_f32[reg_eval == 0], cal32),
            "on_gsm_eval_256": energy_share(H_eval_f32[reg_eval == 1], cal32),
            "on_ar_eval_128": energy_share(H_eval_f32[reg_eval == 2], cal32),
            "isotropic_expected": round(32.0 / d, 4),
        },
        "energy_share_cross_regime": {
            "wt_cal32_on_gsm_eval": energy_share(H_eval_f32[reg_eval == 1], wt_cal32),
            "gsm_cal32_on_wt_eval": energy_share(H_eval_f32[reg_eval == 0], gsm_cal32),
        },
    }
    print(f"[Step 4] Outlier audit: {json.dumps(outlier_audit, indent=2)}", flush=True)

    # ------------------------------------------------------------------
    # 2. Diagnose exact K=40 ord_mism=1 in FP64 vs PyTorch FP32!
    # ------------------------------------------------------------------
    # Check closest consecutive margin in top-40 across all 640 rows
    gaps = np.diff(ora40z, axis=1) # negative
    abs_gaps = -gaps
    min_gap_flat = int(np.argmin(abs_gaps))
    min_r, min_k = divmod(min_gap_flat, K - 1)
    print(
        f"[Step 4] Tightest oracle K=40 gap: row={min_r} reg={reg_eval[min_r]} "
        f"rank={min_k}/{min_k+1} ids=({ora40[min_r,min_k]},{ora40[min_r,min_k+1]}) "
        f"z=({ora40z[min_r,min_k]:.8f},{ora40z[min_r,min_k+1]:.8f}) gap={abs_gaps[min_r,min_k]:.3e}",
        flush=True,
    )
    # Exact FP64 dot product for the tightest pairs (top 5 smallest gaps)
    top5_flat = np.argsort(abs_gaps.ravel())[:5]
    k40_fp64_diag = []
    for fl in top5_flat:
        r, k = divmod(int(fl), K - 1)
        id_a, id_b = int(ora40[r, k]), int(ora40[r, k + 1])
        h64 = H_f16[r].astype(np.float64)
        za64 = float(np.dot(W_f16[id_a].astype(np.float64), h64))
        zb64 = float(np.dot(W_f16[id_b].astype(np.float64), h64))
        k40_fp64_diag.append({
            "row": r, "reg": int(reg_eval[r]), "rank_pair": [k, k + 1],
            "id_a": id_a, "id_b": id_b,
            "ora_f32_a": float(ora40z[r, k]), "ora_f32_b": float(ora40z[r, k + 1]),
            "ora_gap": float(ora40z[r, k] - ora40z[r, k + 1]),
            "fp64_a": za64, "fp64_b": zb64, "fp64_diff": za64 - zb64,
            "fp64_agrees_with_ora_order": bool(za64 > zb64 or (za64 == zb64 and id_a < id_b)),
        })
    print(f"[Step 4] FP64 K=40 tightest-5 gaps: {json.dumps(k40_fp64_diag, indent=2)}", flush=True)

    # ------------------------------------------------------------------
    # 3. Compile & run step4_audit.hip
    # ------------------------------------------------------------------
    rocm_root = detect_rocm_root()
    bitcode = os.path.join(rocm_root, "lib", "llvm", "amdgcn", "bitcode")
    env = os.environ.copy()
    env["HIP_PATH"] = rocm_root
    env["ROCM_PATH"] = rocm_root
    env["PATH"] = os.path.join(rocm_root, "bin") + os.pathsep + env.get("PATH", "")

    cmd_c = ["hipcc", "-O3", "-std=c++17", "--offload-arch=gfx1031", f"--rocm-device-lib-path={bitcode}", HIP_SRC, "-o", HIP_EXE]
    print(f"[Step 4] Compiling: {' '.join(cmd_c)}", flush=True)
    r = subprocess.run(cmd_c, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, flush=True)
        print(r.stderr, file=sys.stderr, flush=True)
        raise RuntimeError(f"hipcc failed rc={r.returncode}")
    print("[Step 4] hipcc compile OK", flush=True)

    r = subprocess.run([HIP_EXE, EVAL_BIN, CAL32_TXT, WT_CAL32_TXT, GSM_CAL32_TXT, HIP_RAW_JSON], env=env)
    if r.returncode != 0:
        raise RuntimeError(f"step4_audit.exe failed rc={r.returncode}")

    with open(HIP_RAW_JSON) as f:
        hip_res = json.load(f)

    # ------------------------------------------------------------------
    # 4. Run rocBLAS FP16 GEMM B=1,2,4,8,16,32 (default & TunableOp!)
    # ------------------------------------------------------------------
    print("\n[Step 4] Benchmarking rocBLAS FP16 GEMM B=1,2,4,8,16,32 (default)...", flush=True)
    r = subprocess.run([sys.executable, __file__, "--rocblas-worker", ROCBLAS_DEFAULT_JSON, "rocblas_default"], env=env)
    if r.returncode != 0:
        raise RuntimeError("rocblas default worker failed")

    print("\n[Step 4] Benchmarking rocBLAS FP16 GEMM B=1,2,4,8,16,32 (PYTORCH_TUNABLEOP_ENABLED=1)...", flush=True)
    env_t = env.copy()
    env_t["PYTORCH_TUNABLEOP_ENABLED"] = "1"
    env_t["PYTORCH_TUNABLEOP_FILENAME"] = TUNABLE_CSV
    env_t["PYTORCH_TUNABLEOP_VERBOSE"] = "0"
    r = subprocess.run([sys.executable, __file__, "--rocblas-worker", ROCBLAS_TUNED_JSON, "rocblas_tunableop"], env=env_t)
    if r.returncode != 0:
        raise RuntimeError("rocblas tunableop worker failed")

    with open(ROCBLAS_DEFAULT_JSON) as f:
        rb_def = json.load(f)
    with open(ROCBLAS_TUNED_JSON) as f:
        rb_tun = json.load(f)

    # ------------------------------------------------------------------
    # 5. Per-regime survivor breakdowns + exact VRAM + break-even + verdicts
    # ------------------------------------------------------------------
    hard_mask = (margins <= HARD_MARGIN_TH) | (ents >= HARD_ENT_TH)
    per_regime_surv = {}
    for nm, info in hip_res["verify_top1"].items():
        if "surv_all" not in info:
            continue
        sa = np.asarray(info["surv_all"], dtype=np.int32)
        per_regime_surv[nm] = {
            "overall_640": pct_stats(sa),
            "wikitext_test_256": pct_stats(sa[reg_eval == 0]),
            "gsm8k_test_256": pct_stats(sa[reg_eval == 1]),
            "ar_decode_128": pct_stats(sa[reg_eval == 2]),
            "hard_subset_231": pct_stats(sa[hard_mask]),
        }

    # Strip huge raw surv_all arrays from final summary JSON to keep it clean & readable
    verify_top1_clean = {}
    for nm, info in hip_res["verify_top1"].items():
        verify_top1_clean[nm] = {k: v for k, v in info.items() if k != "surv_all"}

    # Strongest native exact FP16 B=1 baseline (cold_l3)
    fp16_cands = ["fp16_nologit_4_f32acc", "fp16_nologit_8_f32acc", "fp16_nologit_2row_f32acc"]
    best_fp16_name = min(fp16_cands, key=lambda k: hip_res["top1_B1_cold_l3"][k]["median"])
    best_fp16 = hip_res["top1_B1_cold_l3"][best_fp16_name]
    q4_i8 = hip_res["top1_B1_cold_l3"]["hero_q4g128_c32_i8out"]
    q4_i8_ceil = hip_res["top1_B1_cold_l3"]["hero_q4g128_c32_i8out_ceil"]
    i8_row = hip_res["top1_B1_cold_l3"]["hero_int8_row_2s"]
    q4_naive = hip_res["top1_B1_cold_l3"]["hero_q4g128_naive_2s"]

    # Check zero interval overlap
    def no_overlap_faster(fast, slow):
        return bool(fast["max"] < slow["min"])

    # Break-even token counts (setup_ms = outlier_extract_cpu_ms + quant_cold_ms)
    breakeven = {}
    for nm in ("hero_int8_row_2s", "hero_q4g128_c32_f16", "hero_q4g128_c32_i8out", "hero_q4g128_c32_i8out_ceil", "hero_q4g32_c32_f16"):
        uses_cal = (nm != "hero_int8_row_2s")
        setup_ms = hip_res["setup_quant_cold_ms"][nm] + (outlier_extract_ms if uses_cal else 0.0)
        saved_ms = best_fp16["median"] - hip_res["top1_B1_cold_l3"][nm]["median"]
        breakeven[nm] = {
            "setup_total_ms": round(setup_ms, 3),
            "quant_ms": round(hip_res["setup_quant_cold_ms"][nm], 3),
            "outlier_extract_ms": round(outlier_extract_ms if uses_cal else 0.0, 3),
            "ms_saved_per_tok_vs_best_fp16": round(saved_ms, 5),
            "breakeven_tokens": round(setup_ms / saved_ms, 1) if saved_ms > 0 else None,
        }

    # Exact VRAM table (tied vs untied)
    base_fp16 = hip_res["vram_overhead_bytes"]["fp16_base"]
    vram_table = {}
    for nm, ov in hip_res["vram_overhead_bytes"].items():
        if nm == "fp16_base":
            continue
        vram_table[nm] = {
            "extra_bytes": ov,
            "extra_MB": round(ov / 1e6, 2),
            "tied_total_MB": round((base_fp16 + ov) / 1e6, 2),
            "tied_overhead_pct": round(100.0 * ov / base_fp16, 2),
            "untied_total_MB": round((base_fp16 + ov) / 1e6, 2),
            "untied_note": "W_fp16 (466.75 MB) must STILL stay resident for exact FP16 row rescores!",
        }

    # Batch crossover summary (best hero vs best FP16 vs best rocBLAS at each B)
    batch_summary = {}
    for B in (1, 2, 4, 8, 16, 32):
        if B == 1:
            fp16_ms = best_fp16["median"]
            i8_ms = i8_row["median"]
            q4_ms = q4_i8["median"]
            q4_mode = "B1"
        else:
            bk = f"batch_B{B}_cold_l3"
            fp16_ms = hip_res[bk]["fp16_nologit_bchunk"]["median"]
            i8_ms = hip_res[bk]["hero_int8_row_bchunk"]["median"]
            q4_cands = {
                "bchunk": hip_res[bk]["hero_q4g128_i8out_bchunk"]["median"],
                "loop_b1": hip_res[bk]["hero_q4g128_i8out_loop_b1"]["median"],
                "loop_b2": hip_res[bk]["hero_q4g128_i8out_loop_b2"]["median"],
            }
            q4_mode = min(q4_cands, key=q4_cands.get)
            q4_ms = q4_cands[q4_mode]
        rb_d_ms = rb_def["cold_l3"][f"B{B}_argmax"]["median"]
        rb_t_ms = rb_tun["cold_l3"][f"B{B}_argmax"]["median"]
        best_exact_fp16 = min(fp16_ms, rb_d_ms, rb_t_ms)
        batch_summary[f"B{B}"] = {
            "fp16_gemv_nologit_ms_tok": round(fp16_ms, 5),
            "rocblas_default_argmax_ms_tok": round(rb_d_ms, 5),
            "rocblas_tunableop_argmax_ms_tok": round(rb_t_ms, 5),
            "hero_int8_row_ms_tok": round(i8_ms, 5),
            "hero_q4g128_i8out_best_ms_tok": round(q4_ms, 5),
            "hero_q4g128_i8out_best_mode": q4_mode,
            "q4_speedup_vs_best_fp16": round(best_exact_fp16 / q4_ms, 3),
            "i8_speedup_vs_best_fp16": round(best_exact_fp16 / i8_ms, 3),
            "winner": min(
                [("fp16_gemv", fp16_ms), ("rocblas_def", rb_d_ms), ("rocblas_tunable", rb_t_ms), ("hero_i8", i8_ms), ("hero_q4_i8out", q4_ms)],
                key=lambda x: x[1],
            )[0],
        }

    # Explicit Kill-Criterion Check
    kill_checks = {
        "KC1_q4_ge_2x_best_fp16_nologit": {
            "best_fp16_name": best_fp16_name,
            "best_fp16_ms": best_fp16,
            "q4_i8out_ms": q4_i8,
            "speedup": round(best_fp16["median"] / q4_i8["median"], 4),
            "zero_overlap": no_overlap_faster(q4_i8, best_fp16),
            "pass": bool((best_fp16["median"] / q4_i8["median"]) >= 2.0 and no_overlap_faster(q4_i8, best_fp16)),
        },
        "KC1_i8_ge_1p5x_best_fp16_nologit": {
            "i8_row_ms": i8_row,
            "speedup": round(best_fp16["median"] / i8_row["median"], 4),
            "zero_overlap": no_overlap_faster(i8_row, best_fp16),
            "pass": bool((best_fp16["median"] / i8_row["median"]) >= 1.5 and no_overlap_faster(i8_row, best_fp16)),
        },
        "KC3_outlier_deflation_q4_vs_naive": {
            "q4_naive_ms": q4_naive,
            "q4_c32_i8out_ms": q4_i8,
            "speedup_vs_naive": round(q4_naive["median"] / q4_i8["median"], 4),
        },
    }

    final = {
        "meta": hip_res["meta"],
        "outlier_and_disjointness_audit": outlier_audit,
        "k40_fp64_tie_diagnosis": k40_fp64_diag,
        "kill_criterion_summary": kill_checks,
        "vram_footprint_table": vram_table,
        "setup_and_breakeven": breakeven,
        "verify_top1": verify_top1_clean,
        "per_regime_survivors": per_regime_surv,
        "top1_B1_cold_l3": hip_res["top1_B1_cold_l3"],
        "top1_B1_hot_l3": hip_res["top1_B1_hot_l3"],
        "topk_audit": hip_res["topk_audit"],
        "batch_verify": hip_res["batch_verify"],
        "batch_crossover_summary": batch_summary,
        "batch_raw_hip": {f"batch_B{B}_cold_l3": hip_res[f"batch_B{B}_cold_l3"] for B in (2, 4, 8, 16, 32)},
        "rocblas_default": rb_def,
        "rocblas_tunableop": rb_tun,
        "tail_latency_cold_l3": hip_res["tail_latency_cold_l3"],
        "ood_stress": hip_res["ood_stress"],
        "stripped_fixed_M": hip_res["stripped_fixed_M"],
        "exact_topp90": hip_res["exact_topp90"],
        "bound_safety_audit": hip_res["bound_safety_audit"],
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2)

    print(f"\n=== STEP 4 COMPLETE in {final['wall_sec']:.1f}s -> {OUT_JSON} ===", flush=True)
    print(f"Best exact FP16 B=1: {best_fp16_name} = {best_fp16['median']:.4f} ms/t", flush=True)
    print(f"KC1 q4_i8out vs best FP16: {kill_checks['KC1_q4_ge_2x_best_fp16_nologit']['speedup']:.3f}x (PASS={kill_checks['KC1_q4_ge_2x_best_fp16_nologit']['pass']})", flush=True)
    print(f"KC1 i8_row   vs best FP16: {kill_checks['KC1_i8_ge_1p5x_best_fp16_nologit']['speedup']:.3f}x (PASS={kill_checks['KC1_i8_ge_1p5x_best_fp16_nologit']['pass']})", flush=True)
    print("\n=== BATCH CROSSOVER (cold_l3 ms/tok) ===", flush=True)
    for B, row in batch_summary.items():
        print(
            f"  {B:3s}: fp16_gemv={row['fp16_gemv_nologit_ms_tok']:.4f} | rb_def={row['rocblas_default_argmax_ms_tok']:.4f} | "
            f"rb_tun={row['rocblas_tunableop_argmax_ms_tok']:.4f} | i8={row['hero_int8_row_ms_tok']:.4f} | "
            f"q4={row['hero_q4g128_i8out_best_ms_tok']:.4f} ({row['hero_q4g128_i8out_best_mode']}) | "
            f"winner={row['winner']} ({row['q4_speedup_vs_best_fp16']:.3f}x)",
            flush=True,
        )


if __name__ == "__main__":
    main()
