"""
Step 3b Diagnostic (STRICTLY on disjoint qwen25_cal_128.bin — fit on even 64, val on odd 64!).
Tests:
1. Coordinate outlier channels (top-K dims by E[h_j^2] on cal-fit) vs SVD principal subspace U_r (r=8,16,32,48,64).
   (If coordinate outliers capture the energy, zero matmul needed! Just exact FP16 on those K channels!)
2. Subspace-deflated exact residual bounds on:
   - INT4_g128, INT4_g32 (both rowCS and grpCS!), INT5_g128, INT6_g128, INT8_row, INT8_g128
   - With BOTH exact h and 2-stage INT8 h (and RU in FP16 vs INT8!)
   - Check exact W_v projected onto U_r (WU = W @ U_r -> zero need to deflate R separately? No, R @ U_r is smaller magnitude -> quantizes cleaner!)
3. Exact top-p=0.9 certification with subspace deflation on INT8_row, INT6_g128, INT4_g128, INT4_g32!
4. Also check: what happens with UNCORRELATED/OOD hidden states (e.g., cross-regime fit WikiText -> val GSM8K, fit GSM8K -> val WikiText!)?
"""
import json
import os
import struct
import time
import numpy as np
import torch
import torch.nn.functional as F

WORK_DIR = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-exact-certified-lmhead"


def load_w_and_cal():
    eval_bin = os.path.join(WORK_DIR, "qwen25_eval_640.bin")
    with open(eval_bin, "rb") as f:
        V, d, N_eval, K = struct.unpack("<iiii", f.read(16))
        W_u16 = np.frombuffer(f.read(V * d * 2), dtype=np.uint16).copy()
    W = torch.from_numpy(W_u16).view(torch.float16).view(V, d).cuda()
    cal_bin = os.path.join(WORK_DIR, "qwen25_cal_128.bin")
    with open(cal_bin, "rb") as f:
        Vc, dc, N_cal = struct.unpack("<iii", f.read(12))
        H_u16 = np.frombuffer(f.read(N_cal * d * 2), dtype=np.uint16).copy()
        reg = np.frombuffer(f.read(N_cal * 4), dtype=np.int32).copy()
    H = torch.from_numpy(H_u16).view(torch.float16).view(N_cal, d).cuda()
    return W, H, reg


def quantize_sym_group(W_f32: torch.Tensor, qmax: int, group_size: int):
    V, d = W_f32.shape
    ng = d // group_size
    Wg = W_f32.view(V, ng, group_size)
    scale = (Wg.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-12)
    q = torch.round(Wg / scale).clamp(-qmax, qmax)
    W_hat = (q * scale).view(V, d)
    R = W_f32 - W_hat
    return W_hat, R, q


def h_2stage_quant(H_f32: torch.Tensor):
    s1 = (H_f32.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
    q1 = torch.round(H_f32 / s1).clamp(-127, 127)
    r1 = H_f32 - q1 * s1
    s2 = (r1.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
    q2 = torch.round(r1 / s2).clamp(-127, 127)
    H_hat = q1 * s1 + q2 * s2
    return H_hat, (H_f32 - H_hat).norm(dim=-1)


@torch.no_grad()
def eval_scheme(name, Z_exact, Z_hat, err_mat, total_bytes):
    N, V = Z_exact.shape
    viol = float(((Z_exact - Z_hat).abs() - err_mat).max().item())
    UB = Z_hat + err_mat
    out = {"name": name, "mb": round(total_bytes / 1e6, 2), "viol": viol}
    for k in (1, 10, 40):
        _, ai = torch.topk(Z_hat, k=k, dim=-1, largest=True, sorted=False)
        tau = torch.gather(Z_exact, 1, ai).min(dim=-1, keepdim=True).values
        surv = (UB >= tau).sum(dim=-1).float()
        avg_s = float(surv.mean().item())
        p95_s = float(torch.quantile(surv, 0.95).item())
        max_s = int(surv.max().item())
        eff_mb = (total_bytes + avg_s * 3072.0) / 1e6
        out[f"t{k}_avg"] = round(avg_s, 1)
        out[f"t{k}_p95"] = round(p95_s, 1)
        out[f"t{k}_max"] = max_s
        out[f"t{k}_idX"] = round(466.747 / eff_mb, 3)
    return out


@torch.no_grad()
def eval_topp_exact(name, Z_exact, Z_hat, err_mat, total_bytes, p=0.9):
    N, V = Z_exact.shape
    UB = Z_hat + err_mat
    LB = Z_hat - err_mat
    exact_rows = []
    # Also track fast Z-ratio / exact rows for realistic iterative loop
    for i in range(N):
        ze = Z_exact[i]
        ub = UB[i]
        lb = LB[i]
        order = torch.argsort(ub, descending=True)
        m_ub = ub[order[0]]
        exp_ub = torch.exp(ub[order] - m_ub)
        exp_lb = torch.exp(lb[order] - m_ub)
        exp_ex = torch.exp(ze[order] - m_ub)
        tot_ub = exp_ub.sum()
        tot_lb = exp_lb.sum()
        cum_ex = torch.cumsum(exp_ex, dim=0)
        cum_ub = torch.cumsum(exp_ub, dim=0)
        cum_lb = torch.cumsum(exp_lb, dim=0)
        found = V
        for s in (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, V):
            if s >= V:
                found = V
                break
            Z_hi = cum_ex[s - 1] + (tot_ub - cum_ub[s - 1])
            Z_lo = cum_ex[s - 1] + (tot_lb - cum_lb[s - 1])
            max_unv = ub[order[s]]
            ex_s, _ = torch.sort(ze[order[:s]], descending=True)
            cs_s = torch.cumsum(torch.exp(ex_s - m_ub), dim=0)
            ok_hi = cs_s >= p * Z_hi
            if ok_hi.any():
                j_hi = int(ok_hi.float().argmax().item())
                if ex_s[j_hi] > max_unv:
                    j_lo = int((cs_s >= p * Z_lo).float().argmax().item())
                    if j_lo == j_hi:
                        found = s
                        break
        exact_rows.append(found)
    arr = np.array(exact_rows, dtype=np.float64)
    eff_mb = (total_bytes + float(arr.mean()) * 3072.0) / 1e6
    return {
        "name": name,
        "mb": round(total_bytes / 1e6, 2),
        "avg_rows": round(float(arr.mean()), 1),
        "med_rows": round(float(np.median(arr)), 1),
        "p95_rows": round(float(np.percentile(arr, 95)), 1),
        "max_rows": int(arr.max()),
        "exact_full_cnt": int((arr == V).sum()),
        "idX": round(466.747 / eff_mb, 3),
    }


def main():
    t0 = time.perf_counter()
    W_fp16, H_fp16, reg = load_w_and_cal()
    V, d = W_fp16.shape
    W = W_fp16.float()
    H = H_fp16.float()

    # Check coordinate outlier energy vs SVD energy on cal-fit (even 64)!
    idx_fit = torch.arange(0, 128, 2, device="cuda")
    idx_val = torch.arange(1, 128, 2, device="cuda")
    H_fit, H_val = H[idx_fit], H[idx_val]
    Z_val = F.linear(H_val, W)

    # 1. Coordinate outlier dims
    dim_energy = (H_fit ** 2).mean(dim=0)
    de_sorted, de_idx = torch.sort(dim_energy, descending=True)
    de_cum = torch.cumsum(de_sorted, dim=0) / de_sorted.sum()
    print(f"[Coord Outlier] top-16={de_cum[15]:.4f}, top-32={de_cum[31]:.4f}, top-48={de_cum[47]:.4f}, top-64={de_cum[63]:.4f}", flush=True)
    print(f"[Top-8 coord dims] idx={de_idx[:8].tolist()}, share={((de_sorted[:8])/de_sorted.sum()).tolist()}", flush=True)

    # 2. SVD basis on H_fit (even 64)
    _, S_h, Vh_h = torch.linalg.svd(H_fit, full_matrices=False)
    evr_fit = torch.cumsum(S_h ** 2, dim=0) / (S_h ** 2).sum()
    # Measure energy captured on DISJOINT H_val (odd 64)!
    tot_val_e = (H_val ** 2).sum()
    val_evr = {}
    for r in (4, 8, 16, 32, 48, 64):
        U_r = Vh_h[:r, :].t()
        proj = (H_val @ U_r)
        val_evr[r] = float((proj ** 2).sum() / tot_val_e)
    print(f"[SVD Energy on DISJOINT cal-val] { {k: round(v, 4) for k, v in val_evr.items()} }", flush=True)

    # Measure CROSS-REGIME SVD energy (fit WikiText 64 -> test GSM8K 64, and vice versa!)
    H_wt, H_gsm = H[reg == 0], H[reg == 1]
    _, _, Vh_wt = torch.linalg.svd(H_wt, full_matrices=False)
    _, _, Vh_gsm = torch.linalg.svd(H_gsm, full_matrices=False)
    cross_wt2gsm = {r: round(float(((H_gsm @ Vh_wt[:r].t()) ** 2).sum() / (H_gsm ** 2).sum()), 4) for r in (8, 16, 32, 48)}
    cross_gsm2wt = {r: round(float(((H_wt @ Vh_gsm[:r].t()) ** 2).sum() / (H_wt ** 2).sum()), 4) for r in (8, 16, 32, 48)}
    print(f"[Cross-regime SVD] WT->GSM={cross_wt2gsm}, GSM->WT={cross_gsm2wt}", flush=True)

    # Also check coordinate outlier energy on DISJOINT cal-val!
    coord_val = {r: round(float((H_val[:, de_idx[:r]] ** 2).sum() / tot_val_e), 4) for r in (4, 8, 16, 32, 48, 64)}
    print(f"[Coord Outlier on DISJOINT cal-val] {coord_val}", flush=True)

    # Now evaluate deflated exact bounds on DISJOINT cal-val (64 tokens, 32 WT + 32 GSM)!
    H_2s, rh_2s = h_2stage_quant(H_val)
    rows = []
    topp_rows = []

    def test_deflated(label, qmax, gs, w_bytes, meta_bytes, r, use_coord=False, ru_dtype="fp16", use_2s=True):
        Wh, R, _ = quantize_sym_group(W, qmax, gs)
        e_full = R.norm(dim=-1)
        if use_coord:
            dims = de_idx[:r]
            RU = R[:, dims]  # [V, r]
            r_perp = (e_full ** 2 - (RU ** 2).sum(dim=-1)).clamp_min(0.0).sqrt()
            UH = H_val[:, dims]
            # ||h_perp||^2 = ||h||^2 - ||UH||^2
            h_perp = ((H_val ** 2).sum(dim=-1) - (UH ** 2).sum(dim=-1)).clamp_min(0.0).sqrt().unsqueeze(1)
            extra_bytes = V * r * (2 if ru_dtype == "fp16" else 1)
            if ru_dtype == "int8":
                rs = (RU.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
                RUq = torch.round(RU / rs).clamp(-127, 127)
                RU_hat = RUq * rs
                ru_err = (RU - RU_hat).norm(dim=-1)
                uh_n = UH.norm(dim=-1, keepdim=True)
                extra_err = uh_n * ru_err.unsqueeze(0)
                extra_bytes += V * 2  # fp16 scale
            else:
                RU_hat = RU.to(torch.float16).float()
                ru_err = (RU - RU_hat).norm(dim=-1)
                extra_err = UH.norm(dim=-1, keepdim=True) * ru_err.unsqueeze(0)
        else:
            U_r = Vh_h[:r, :].t().contiguous()
            RU = R @ U_r
            r_perp = (e_full ** 2 - (RU ** 2).sum(dim=-1)).clamp_min(0.0).sqrt()
            UH = H_val @ U_r
            h_perp = (H_val - UH @ U_r.t()).norm(dim=-1, keepdim=True)
            extra_bytes = V * r * (2 if ru_dtype == "fp16" else 1)
            if ru_dtype == "int8":
                rs = (RU.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
                RU_hat = torch.round(RU / rs).clamp(-127, 127) * rs
                ru_err = (RU - RU_hat).norm(dim=-1)
                extra_err = UH.norm(dim=-1, keepdim=True) * ru_err.unsqueeze(0)
                extra_bytes += V * 2
            else:
                RU_hat = RU.to(torch.float16).float()
                ru_err = (RU - RU_hat).norm(dim=-1)
                extra_err = UH.norm(dim=-1, keepdim=True) * ru_err.unsqueeze(0)

        if use_2s:
            Z_hat = F.linear(H_2s, Wh) + UH @ RU_hat.t()
            w_hat_norm = Wh.norm(dim=-1, keepdim=True).t()
            err = h_perp * r_perp.unsqueeze(0) + rh_2s.unsqueeze(1) * w_hat_norm + extra_err
        else:
            Z_hat = F.linear(H_val, Wh) + UH @ RU_hat.t()
            err = h_perp * r_perp.unsqueeze(0) + extra_err

        tot_b = w_bytes + meta_bytes + extra_bytes
        rows.append(eval_scheme(label, Z_val, Z_hat, err, tot_b))
        return Z_hat, err, tot_b

    # INT4 G=128 tests (q4=116.7 MB + fp16 scale 3.65 MB + fp16/fp32 r_perp/w_norm 1.2 MB = 121.5 MB)
    q4g128_b = V * (d // 2)
    q4g128_m = V * (d // 128) * 2 + V * 8
    for r in (8, 16, 32, 48):
        test_deflated(f"Q4g128_svd_r{r}_i8RU_2s", 7, 128, q4g128_b, q4g128_m, r, False, "int8", True)
        if r in (16, 32):
            test_deflated(f"Q4g128_coord_r{r}_fp16_2s", 7, 128, q4g128_b, q4g128_m, r, True, "fp16", True)
            zh, er, tb = test_deflated(f"Q4g128_svd_r{r}_fp16_2s", 7, 128, q4g128_b, q4g128_m, r, False, "fp16", True)
            topp_rows.append(eval_topp_exact(f"Q4g128_svd_r{r}_fp16_2s", Z_val, zh, er, tb))

    # INT4 G=128 WITH r=32, 48, 64 -> top-p check at r=48
    zh, er, tb = test_deflated("Q4g128_svd_r48_fp16_2s", 7, 128, q4g128_b, q4g128_m, 48, False, "fp16", True)
    topp_rows.append(eval_topp_exact("Q4g128_svd_r48_fp16_2s", Z_val, zh, er, tb))

    # INT4 G=32 tests (116.7 + 14.6 + 1.2 = 132.5 MB)
    q4g32_b = V * (d // 2)
    q4g32_m = V * (d // 32) * 2 + V * 8
    for r in (16, 32):
        zh, er, tb = test_deflated(f"Q4g32_svd_r{r}_i8RU_2s", 7, 32, q4g32_b, q4g32_m, r, False, "int8", True)
        if r == 32:
            topp_rows.append(eval_topp_exact(f"Q4g32_svd_r{r}_i8RU_2s", Z_val, zh, er, tb))

    # Also test Q4_g128 + SVD + 1-stage vs 2-stage h: note Q4_g128_svd_r32 with 1-stage FP16 h doesn't even need 2-stage!
    # Wait: test Q4_g128_svd_r32 with exact h too to see how much 2-stage h error costs!
    test_deflated("Q4g128_svd_r32_i8RU_exH", 7, 128, q4g128_b, q4g128_m, 32, False, "int8", False)
    test_deflated("Q4g128_svd_r48_i8RU_exH", 7, 128, q4g128_b, q4g128_m, 48, False, "int8", False)

    # Also test INT4 **per-channel / row-aligned** coord? Already tested!
    # Test INT5_g128 + SVD r=16, 32
    q5_b = int(V * d * 0.625)
    q5_m = V * (d // 128) * 2 + V * 8
    zh, er, tb = test_deflated("Q5g128_svd_r16_i8RU_2s", 15, 128, q5_b, q5_m, 16, False, "int8", True)
    topp_rows.append(eval_topp_exact("Q5g128_svd_r16_i8RU_2s", Z_val, zh, er, tb))

    # Test INT8_row + SVD r=16, 32, 48 -> HUGE win for top-p=0.9?!
    i8_b = V * d
    i8_m = V * 12
    for r in (16, 32, 48):
        zh, er, tb = test_deflated(f"INT8row_svd_r{r}_i8RU_2s", 127, d, i8_b, i8_m, r, False, "int8", True)
        topp_rows.append(eval_topp_exact(f"INT8row_svd_r{r}_i8RU_2s", Z_val, zh, er, tb))

    print("\n=== SUBSPACE-DEFLATED EXACT BOUNDS (DISJOINT CAL-VAL N=64) ===")
    print(f"{'Scheme':28s} | {'MB':>5s} | {'t1_s':>6s} {'t1X':>5s} | {'t10_s':>7s} {'t10X':>5s} | {'t40_s':>7s} {'t40X':>5s} | {'viol':>8s}")
    for r in rows:
        print(f"{r['name']:28s} | {r['mb']:5.1f} | "
              f"{r['t1_avg']:6.1f} {r['t1_idX']:5.2f} | "
              f"{r['t10_avg']:7.1f} {r['t10_idX']:5.2f} | "
              f"{r['t40_avg']:7.1f} {r['t40_idX']:5.2f} | "
              f"{r['viol']:8.2e}")

    print("\n=== EXACT TOP-P=0.9 CERTIFICATION (DISJOINT CAL-VAL N=64) ===")
    for t in topp_rows:
        print(t)

    # Also check: what is CROSS-REGIME survivor count for Q4g128_svd_r32_i8RU_2s (fit WT -> val GSM, fit GSM -> val WT)?
    Wh4, R4, _ = quantize_sym_group(W, 7, 128)
    e4 = R4.norm(dim=-1)
    for fname, Hf, vname, Hv in [("WT", H_wt, "GSM", H_gsm), ("GSM", H_gsm, "WT", H_wt)]:
        _, _, Vhf = torch.linalg.svd(Hf, full_matrices=False)
        U32 = Vhf[:32].t().contiguous()
        RU = R4 @ U32
        r_perp = (e4 ** 2 - (RU ** 2).sum(dim=-1)).clamp_min(0.0).sqrt()
        rs = (RU.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
        RU_hat = torch.round(RU / rs).clamp(-127, 127) * rs
        ru_err = (RU - RU_hat).norm(dim=-1)
        UH = Hv @ U32
        hp = (Hv - UH @ U32.t()).norm(dim=-1, keepdim=True)
        Zex = F.linear(Hv, W)
        Zh = F.linear(Hv, Wh4) + UH @ RU_hat.t()
        er = hp * r_perp.unsqueeze(0) + UH.norm(dim=-1, keepdim=True) * ru_err.unsqueeze(0)
        res = eval_scheme(f"CROSS_{fname}_to_{vname}_Q4g128_r32", Zex, Zh, er, q4g128_b + q4g128_m + V * 34)
        print(f"[Cross-regime] {res['name']}: t1={res['t1_avg']} ({res['t1_idX']}x), t10={res['t10_avg']} ({res['t10_idX']}x), t40={res['t40_avg']} ({res['t40_idX']}x), viol={res['viol']:.2e}")

    with open(os.path.join(WORK_DIR, "step3_cal_deflated.json"), "w", encoding="utf-8") as f:
        json.dump({"coord_val_evr": coord_val, "svd_val_evr": val_evr, "cross_wt2gsm": cross_wt2gsm, "cross_gsm2wt": cross_gsm2wt, "rows": rows, "topp": topp_rows, "wall_sec": round(time.perf_counter() - t0, 2)}, f, indent=2)


if __name__ == "__main__":
    main()
