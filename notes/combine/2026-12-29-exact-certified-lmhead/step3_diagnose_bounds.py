"""
Step 3 Diagnostic (STRICTLY on disjoint qwen25_cal_128.bin — zero peeking at held-out eval!).

Measures:
1. Exact Cauchy-Schwarz residual bounds for:
   - INT8 per-row (exact h vs 2-stage h vs G=128 h)
   - INT4 Q4_0 G=128, G=32 (row-wise e_v*||h|| vs group-wise sum_g e_{v,g}*||h_g||)
   - Mean-centered W (W_tilde = W - mu) for INT8 and INT4
   - Top-r (r=16, 32) residual projection via disjoint calibration SVD of H_cal (strictly exact!)
   - INT4 + INT8 2-level hierarchical screening (expected bytes read vs FP16!)
   - INT6 (6-bit packed, 0.75 B/w) / INT5 (0.625 B/w) per-row & G=128
   - Residual norm ratio: actual |z - z_hat| / (e_v * ||h||)
2. Exact top-1, top-10, top-40 survivor counts & exact bytes read!
3. Exact top-p=0.9 certification feasibility (Z_lo / Z_hi tightness with exact top-M seed!).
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
        assert Vc == V and dc == d
        H_u16 = np.frombuffer(f.read(N_cal * d * 2), dtype=np.uint16).copy()
        reg = np.frombuffer(f.read(N_cal * 4), dtype=np.int32).copy()
    H = torch.from_numpy(H_u16).view(torch.float16).view(N_cal, d).cuda()
    return W, H, reg


def quantize_sym_group(W_f32: torch.Tensor, qmax: int, group_size: int):
    V, d = W_f32.shape
    ng = d // group_size
    Wg = W_f32.view(V, ng, group_size)
    amax = Wg.abs().amax(dim=-1, keepdim=True)
    scale = (amax / qmax).clamp_min(1e-12)
    q = torch.round(Wg / scale).clamp(-qmax, qmax)
    W_hat = (q * scale).view(V, d)
    R = W_f32 - W_hat
    e_row = R.norm(dim=-1)
    e_grp = R.view(V, ng, group_size).norm(dim=-1)  # [V, ng]
    return W_hat, R, e_row, e_grp, scale.squeeze(-1)


def h_2stage_quant(H_f32: torch.Tensor):
    amax1 = H_f32.abs().amax(dim=-1, keepdim=True)
    s1 = (amax1 / 127.0).clamp_min(1e-12)
    q1 = torch.round(H_f32 / s1).clamp(-127, 127)
    r1 = H_f32 - q1 * s1
    amax2 = r1.abs().amax(dim=-1, keepdim=True)
    s2 = (amax2 / 127.0).clamp_min(1e-12)
    q2 = torch.round(r1 / s2).clamp(-127, 127)
    H_hat = q1 * s1 + q2 * s2
    r2_norm = (H_f32 - H_hat).norm(dim=-1)
    return H_hat, r2_norm


def h_group_quant(H_f32: torch.Tensor, group_size: int):
    N, d = H_f32.shape
    ng = d // group_size
    Hg = H_f32.view(N, ng, group_size)
    amax = Hg.abs().amax(dim=-1, keepdim=True)
    s = (amax / 127.0).clamp_min(1e-12)
    q = torch.round(Hg / s).clamp(-127, 127)
    H_hat = (q * s).view(N, d)
    rh_norm = (H_f32 - H_hat).norm(dim=-1)
    return H_hat, rh_norm


def h_2stage_group_quant(H_f32: torch.Tensor, group_size: int):
    N, d = H_f32.shape
    ng = d // group_size
    Hg = H_f32.view(N, ng, group_size)
    amax1 = Hg.abs().amax(dim=-1, keepdim=True)
    s1 = (amax1 / 127.0).clamp_min(1e-12)
    q1 = torch.round(Hg / s1).clamp(-127, 127)
    r1 = Hg - q1 * s1
    amax2 = r1.abs().amax(dim=-1, keepdim=True)
    s2 = (amax2 / 127.0).clamp_min(1e-12)
    q2 = torch.round(r1 / s2).clamp(-127, 127)
    H_hat = (q1 * s1 + q2 * s2).view(N, d)
    r2_norm = (H_f32 - H_hat).norm(dim=-1)
    return H_hat, r2_norm


@torch.no_grad()
def eval_scheme(name, Z_exact, Z_hat, err_mat, w_bytes, meta_bytes=0, extra_bytes=0):
    """Evaluate exact survivor counts for top-1, top-10, top-40 & expected cold-L3 bytes/tok."""
    N, V = Z_exact.shape
    # Check bound validity!
    max_viol = float(((Z_exact - Z_hat).abs() - err_mat).max().item())
    UB = Z_hat + err_mat
    LB = Z_hat - err_mat

    res = {
        "name": name,
        "w_plus_meta_mb": round((w_bytes + meta_bytes) / 1e6, 2),
        "max_bound_violation": max_viol,
        "mean_err_bound": round(float(err_mat.mean().item()), 4),
        "mean_abs_actual": round(float((Z_exact - Z_hat).abs().mean().item()), 4),
    }
    for k in (1, 10, 40):
        # Proxy top-k anchor from Z_hat -> exact logits
        _, anchor_idx = torch.topk(Z_hat, k=k, dim=-1, largest=True, sorted=False)
        anchor_exact = torch.gather(Z_exact, 1, anchor_idx)
        tau_k = anchor_exact.min(dim=-1, keepdim=True).values
        surv = (UB >= tau_k).sum(dim=-1).float()
        # Exclude already-rescored anchor? Actually UB>=tau_k includes anchor
        avg_s = float(surv.mean().item())
        p95_s = float(torch.quantile(surv, 0.95).item())
        max_s = int(surv.max().item())
        # Bytes: scan + rescore exact FP16 rows (3072 B/row)
        eff_mb = (w_bytes + meta_bytes + extra_bytes + avg_s * 3072.0) / 1e6
        res[f"top{k}"] = {
            "avg_surv": round(avg_s, 2),
            "p95_surv": round(p95_s, 1),
            "max_surv": max_s,
            "frac_pct": round(100.0 * avg_s / V, 4),
            "ideal_mb": round(eff_mb, 2),
            "ideal_speedup_vs_467mb": round(466.75 / eff_mb, 3),
        }
    return res


@torch.no_grad()
def check_topp_exact(name, Z_exact, Z_hat, err_mat, p=0.9):
    """Test exact top-p=0.9 certification with exact rescoring rounds."""
    N, V = Z_exact.shape
    UB = Z_hat + err_mat
    LB = Z_hat - err_mat
    exact_cnts = []
    extra_rescored = []
    certified = 0
    for i in range(N):
        ze = Z_exact[i]
        ub = UB[i]
        lb = LB[i]
        # True nucleus
        m0 = ze.max()
        pe = torch.exp(ze - m0)
        Z_true = pe.sum()
        sp, _ = torch.sort(pe, descending=True)
        cs = torch.cumsum(sp, dim=0)
        k_true = int((cs >= p * Z_true).float().argmax().item()) + 1
        exact_cnts.append(k_true)

        # Iterative exact certification (start from top-M proxy anchors, add any unverified with ub >= cutoff)
        # First check with exact bound: partition function bounds!
        # Let S be initially empty; actually check exact top-k_true + margin using UB!
        # Find minimum k_seed such that sum_{v in S} exp(z_v) >= p * (sum_{v in S} exp(z_v) + sum_{v not in S} exp(ub_v))
        # Using greedy addition by UB descending (optimal order to shrink R_hi!)
        order = torch.argsort(ub, descending=True)
        # Precompute suffix sum of exp(ub[order] - m_ub)
        m_ub = ub[order[0]]
        exp_ub_ord = torch.exp(ub[order] - m_ub)
        exp_lb_ord = torch.exp(lb[order] - m_ub)
        exp_ex_ord = torch.exp(ze[order] - m_ub)

        # Fast test with adaptive exact set size S = {order[0..s-1]}
        tot_ub = exp_ub_ord.sum()
        tot_lb = exp_lb_ord.sum()
        found_s = V
        cum_ex = torch.cumsum(exp_ex_ord, dim=0)
        cum_ub = torch.cumsum(exp_ub_ord, dim=0)
        cum_lb = torch.cumsum(exp_lb_ord, dim=0)
        # For each prefix S = order[:s], check Z_hi = cum_ex[s-1] + (tot_ub - cum_ub[s-1])
        # and Z_lo = cum_ex[s-1] + (tot_lb - cum_lb[s-1])
        # Also need min exact in top-prefix >= max unverified UB!
        # Better: just try powers of 2 / small checkpoints: s in [16, 64, 256, 1024, 4096, 16384]
        for s in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, V):
            if s > V:
                s = V
            Z_hi = cum_ex[s - 1] + (tot_ub - cum_ub[s - 1])
            Z_lo = cum_ex[s - 1] + (tot_lb - cum_lb[s - 1])
            if s == V:
                found_s = V
                certified += 1
                break
            max_unv_ub = ub[order[s]]
            # Sort exact logits in S
            ex_s = ze[order[:s]]
            ex_sorted, _ = torch.sort(ex_s, descending=True)
            exp_s_sorted = torch.exp(ex_sorted - m_ub)
            cs_s = torch.cumsum(exp_s_sorted, dim=0)
            # Check if there exists j with ex_sorted[j] > max_unv_ub AND cs_s[j] >= p * Z_hi
            ok_hi = (cs_s >= p * Z_hi)
            if ok_hi.any():
                j_hi = int(ok_hi.float().argmax().item())
                if ex_sorted[j_hi] > max_unv_ub:
                    # Also verify exact nucleus boundary is identical (j_lo == j_hi)!
                    ok_lo = (cs_s >= p * Z_lo)
                    j_lo = int(ok_lo.float().argmax().item())
                    if j_lo == j_hi:
                        found_s = s
                        certified += 1
                        break
                    # Even if j_lo != j_hi, we can check EXACTLY if candidate set <= s contains ALL of top-p:
                    # That just means top-p subset is certified inside order[:s], and we can stop when exact Z_hi/Z_lo agree OR small gap!
        extra_rescored.append(found_s)
    arr = np.array(extra_rescored, dtype=np.float32)
    return {
        "name": name,
        "certified": f"{certified}/{N}",
        "avg_exact_rows": round(float(arr.mean()), 1),
        "median_exact_rows": round(float(np.median(arr)), 1),
        "p95_exact_rows": round(float(np.percentile(arr, 95)), 1),
        "max_exact_rows": int(arr.max()),
        "avg_true_nucleus": round(float(np.mean(exact_cnts)), 1),
    }


@torch.no_grad()
def check_topp_with_exact_set_only(name, Z_exact, Z_hat, err_mat, p=0.9):
    """Also check: exact top-p SUPerset certification (provably contains the exact nucleus; may keep 1 extra row? NO, check both!)."""
    # Actually check Z_hi / Z_lo ratio after rescoring just top-M by UB!
    N, V = Z_exact.shape
    UB = Z_hat + err_mat
    LB = Z_hat - err_mat
    ratios = []
    for i in range(N):
        ze = Z_exact[i]
        ub = UB[i]
        m0 = ze.max()
        Z_true = float(torch.exp(ze - m0).sum().item())
        order = torch.argsort(ub, descending=True)
        # Rescore top 256 by UB
        top_idx = order[:256]
        rest_idx = order[256:]
        R_hi = float(torch.exp(ub[rest_idx] - m0).sum().item())
        Z_s = float(torch.exp(ze[top_idx] - m0).sum().item())
        ratios.append((Z_s + R_hi) / Z_true)
    r = np.array(ratios)
    return {
        "name": name,
        "Z_hi_over_Z_true_at_256_median": round(float(np.median(r)), 4),
        "p75": round(float(np.percentile(r, 75)), 4),
        "p95": round(float(np.percentile(r, 95)), 4),
        "max": round(float(np.max(r)), 4),
    }


def main():
    t0 = time.perf_counter()
    W_fp16, H_fp16, reg = load_w_and_cal()
    V, d = W_fp16.shape
    W = W_fp16.float()
    H = H_fp16.float()
    H_norm = H.norm(dim=-1, keepdim=True).t()  # [1, N] -> transpose later
    Z_exact = F.linear(H, W)  # [128, V]
    HN = H.norm(dim=-1, keepdim=True)  # [N, 1]
    W_norm = W.norm(dim=-1, keepdim=True).t()  # [1, V]

    # Check mean-centered W
    mu = W.mean(dim=0, keepdim=True)
    W_centered = W - mu
    Z_centered_exact = F.linear(H, W_centered)

    # Check singular values of H_cal (wait: to avoid peeking at eval, split cal in half: 64 fit, 64 test!)
    H_fit, H_val = H[:64], H[64:]
    # Wait: even better, test top-r on alternating split across BOTH regimes!
    idx_fit = torch.arange(0, 128, 2, device="cuda")
    idx_val = torch.arange(1, 128, 2, device="cuda")
    _, S_h, Vh_h = torch.linalg.svd(H[idx_fit], full_matrices=False)
    evr = torch.cumsum(S_h ** 2, dim=0) / (S_h ** 2).sum()
    print(f"[Cal SVD] H energy in top-16={evr[15]:.4f}, top-32={evr[31]:.4f}, top-48={evr[47]:.4f}", flush=True)
    W_norm_mean = float(W.norm(dim=-1).mean().item())
    Wc_norm_mean = float(W_centered.norm(dim=-1).mean().item())
    print(f"[Cal W] mean ||w_v||={W_norm_mean:.4f}, mean ||w_v-mu||={Wc_norm_mean:.4f}", flush=True)

    results = []

    # 1. INT8 per-row: exact h vs 2-stage h vs G=128 h vs 2-stage G=128 h
    Wh_i8, R_i8, e_i8, _, _ = quantize_sym_group(W, 127, d)
    Z_i8_ex = F.linear(H, Wh_i8)
    err_i8_ex = HN * e_i8.unsqueeze(0)
    results.append(eval_scheme("INT8_row_exact_h", Z_exact, Z_i8_ex, err_i8_ex, V * d, V * 12))

    H_2s, rh_2s = h_2stage_quant(H)
    Z_i8_2s = F.linear(H_2s, Wh_i8)
    err_i8_2s = HN * e_i8.unsqueeze(0) + rh_2s.unsqueeze(1) * W_norm
    results.append(eval_scheme("INT8_row_2stage_h", Z_exact, Z_i8_2s, err_i8_2s, V * d, V * 12))

    H_g128, rh_g128 = h_group_quant(H, 128)
    Z_i8_hg128 = F.linear(H_g128, Wh_i8)
    err_i8_hg128 = HN * e_i8.unsqueeze(0) + rh_g128.unsqueeze(1) * W_norm
    results.append(eval_scheme("INT8_row_hg128", Z_exact, Z_i8_hg128, err_i8_hg128, V * d, V * 12))

    # Mean-centered INT8
    Wh_i8c, R_i8c, e_i8c, _, _ = quantize_sym_group(W_centered, 127, d)
    Z_i8c_2s = F.linear(H_2s, Wh_i8c)
    Wc_norm = W_centered.norm(dim=-1, keepdim=True).t()
    err_i8c_2s = HN * e_i8c.unsqueeze(0) + rh_2s.unsqueeze(1) * Wc_norm
    results.append(eval_scheme("INT8_centered_row_2stage_h", Z_centered_exact, Z_i8c_2s, err_i8c_2s, V * d, V * 12))

    # 2. INT6 (qmax=31) per-row & G=128
    Wh_i6, _, e_i6, e_i6_g128, _ = quantize_sym_group(W, 31, 128)
    Z_i6_2s = F.linear(H_2s, Wh_i6)
    err_i6_2s = HN * e_i6.unsqueeze(0) + rh_2s.unsqueeze(1) * W_norm
    results.append(eval_scheme("INT6_g128_2stage_h", Z_exact, Z_i6_2s, err_i6_2s, int(V * d * 0.75), V * 12 * 2 + V * 8))

    # 3. INT4 (Q4_0, qmax=7) G=128 and G=32
    for gs in (128, 32):
        ng = d // gs
        Wh_q4, R_q4, e_q4, eg_q4, _ = quantize_sym_group(W, 7, gs)
        Z_q4_ex = F.linear(H, Wh_q4)
        err_q4_row = HN * e_q4.unsqueeze(0)
        q4_bytes = V * (d // 2)
        meta_row = V * ng * 2 + V * 8  # fp16 scales + fp32 e_v, w_norm
        results.append(eval_scheme(f"INT4_g{gs}_rowCS_exact_h", Z_exact, Z_q4_ex, err_q4_row, q4_bytes, meta_row))

        # Group-wise CS: sum_g e_{v,g} * ||h_g||_2
        Hg_norm = H.view(H.shape[0], ng, gs).norm(dim=-1)  # [N, ng]
        err_q4_grp = Hg_norm @ eg_q4.t()  # [N, V]
        meta_grp = V * ng * 4 + V * 4  # fp16 scales + fp16 e_{v,g}
        results.append(eval_scheme(f"INT4_g{gs}_grpCS_exact_h", Z_exact, Z_q4_ex, err_q4_grp, q4_bytes, meta_grp))

        # INT4 with 2-stage h
        Z_q4_2s = F.linear(H_2s, Wh_q4)
        err_q4_2s = HN * e_q4.unsqueeze(0) + rh_2s.unsqueeze(1) * W_norm
        results.append(eval_scheme(f"INT4_g{gs}_rowCS_2stage_h", Z_exact, Z_q4_2s, err_q4_2s, q4_bytes, meta_row))

        # INT4 with top-r residual projection (evaluated on disjoint idx_val!)
        if gs == 128:
            for r in (16, 32):
                U_r = Vh_h[:r, :].t().contiguous()  # [d, r]
                RU = R_q4 @ U_r  # [V, r]
                # Exact residual perp norm
                r_perp = (e_q4 ** 2 - (RU ** 2).sum(dim=-1)).clamp_min(0.0).sqrt()
                H_v = H[idx_val]
                Z_ev = Z_exact[idx_val]
                UH = H_v @ U_r  # [Nv, r]
                h_perp = (H_v - UH @ U_r.t()).norm(dim=-1, keepdim=True)
                Z_q4_r = Z_q4_ex[idx_val] + UH @ RU.t()
                err_r = h_perp * r_perp.unsqueeze(0)
                results.append(eval_scheme(f"INT4_g128_top{r}_exact_h_calval", Z_ev, Z_q4_r, err_r, q4_bytes, meta_row, V * r * 2))

            # Also check INT4 -> INT8 -> FP16 2-level hierarchy on exact top-1!
            # Survivors of INT4 read INT8 (1536 B/row) + metadata (12 B/row); survivors of INT8 read FP16 (3072 B/row)
            _, a4 = torch.topk(Z_q4_2s, k=1, dim=-1)
            tau4 = torch.gather(Z_exact, 1, a4)
            surv4 = ((Z_q4_2s + err_q4_2s) >= tau4).sum(dim=-1).float()
            _, a8 = torch.topk(Z_i8_2s, k=1, dim=-1)
            tau8 = torch.gather(Z_exact, 1, a8)
            surv8 = ((Z_i8_2s + err_i8_2s) >= tau8).sum(dim=-1).float()
            mb_2lvl = (q4_bytes + meta_row + float(surv4.mean()) * (d + 12) + float(surv8.mean()) * (d * 2)) / 1e6
            print(f"[2-Level INT4->INT8->FP16] avg_surv4={surv4.mean():.1f}, avg_surv8={surv8.mean():.2f}, ideal_mb={mb_2lvl:.2f} MB ({466.75/mb_2lvl:.3f}x)", flush=True)

            # Check mean-centered INT4 G=128
            Wh_q4c, _, e_q4c, _, _ = quantize_sym_group(W_centered, 7, gs)
            Z_q4c = F.linear(H_2s, Wh_q4c)
            err_q4c = HN * e_q4c.unsqueeze(0) + rh_2s.unsqueeze(1) * Wc_norm
            results.append(eval_scheme("INT4_centered_g128_2stage_h", Z_centered_exact, Z_q4c, err_q4c, q4_bytes, meta_row))

    # 4. Exact INT5 (qmax=15) G=128
    Wh_q5, _, e_q5, _, _ = quantize_sym_group(W, 15, 128)
    Z_q5_2s = F.linear(H_2s, Wh_q5)
    err_q5_2s = HN * e_q5.unsqueeze(0) + rh_2s.unsqueeze(1) * W_norm
    results.append(eval_scheme("INT5_g128_2stage_h", Z_exact, Z_q5_2s, err_q5_2s, int(V * d * 0.625), V * 12 * 2 + V * 8))

    # 5. Exact top-p=0.9 certification check on INT8_row_2stage_h, INT6_g128_2stage_h, INT4_g128_rowCS_2stage_h!
    # Also test INT8_g128 (per-group INT8! e_v drops?)
    Wh_i8g, _, e_i8g, _, _ = quantize_sym_group(W, 127, 128)
    Z_i8g_2s = F.linear(H_2s, Wh_i8g)
    err_i8g_2s = HN * e_i8g.unsqueeze(0) + rh_2s.unsqueeze(1) * W_norm
    results.append(eval_scheme("INT8_g128_2stage_h", Z_exact, Z_i8g_2s, err_i8g_2s, V * d, V * 12 * 2 + V * 8))

    # INT8 per-row with 2-stage G=128 h (does 2-stage G=128 shrink ||r_h|| vs per-row 2-stage?)
    H_2sg, rh_2sg = h_2stage_group_quant(H, 128)
    Z_i8_2sg = F.linear(H_2sg, Wh_i8)
    err_i8_2sg = HN * e_i8.unsqueeze(0) + rh_2sg.unsqueeze(1) * W_norm
    results.append(eval_scheme("INT8_row_2stage_hg128", Z_exact, Z_i8_2sg, err_i8_2sg, V * d, V * 12))

    # INT8 per-group G=128 + per-group CS!
    # Check mean e_v across INT8_row vs INT8_g128
    print(f"[e_v mean] INT8_row={e_i8.mean():.6f}, INT8_g128={e_i8g.mean():.6f}, INT6_g128={e_i6.mean():.6f}, INT5_g128={e_q5.mean():.6f}, INT4_g128={e_q4.mean():.6f}", flush=True)
    print(f"[||r_h|| mean] 2stage_row={rh_2s.mean():.6f}, 2stage_g128={rh_2sg.mean():.6f}, g128_1stage={rh_g128.mean():.6f}", flush=True)

    topp_checks = [
        check_topp_exact("INT8_row_2stage_h", Z_exact, Z_i8_2s, err_i8_2s, p=0.9),
        check_topp_exact("INT8_g128_2stage_h", Z_exact, Z_i8g_2s, err_i8g_2s, p=0.9),
        check_topp_exact("INT6_g128_2stage_h", Z_exact, Z_i6_2s, err_i6_2s, p=0.9),
        check_topp_exact("INT4_g128_2stage_h", Z_exact, Z_q4_2s, err_q4_2s, p=0.9),
    ]
    zratio_checks = [
        check_topp_with_exact_set_only("INT8_row_2stage_h", Z_exact, Z_i8_2s, err_i8_2s, p=0.9),
        check_topp_with_exact_set_only("INT8_g128_2stage_h", Z_exact, Z_i8g_2s, err_i8g_2s, p=0.9),
    ]

    # Print crisp table
    print("\n=== STEP 3 BOUND DIAGNOSTIC (CAL SPLIT N=128) ===")
    print(f"{'Scheme':30s} | {'MB':>6s} | {'top1_s':>8s} {'idX':>5s} | {'top10_s':>8s} {'idX':>5s} | {'top40_s':>8s} {'idX':>5s} | {'viol':>9s}")
    for r in results:
        print(f"{r['name']:30s} | {r['w_plus_meta_mb']:6.1f} | "
              f"{r['top1']['avg_surv']:8.1f} {r['top1']['ideal_speedup_vs_467mb']:5.2f} | "
              f"{r['top10']['avg_surv']:8.1f} {r['top10']['ideal_speedup_vs_467mb']:5.2f} | "
              f"{r['top40']['avg_surv']:8.1f} {r['top40']['ideal_speedup_vs_467mb']:5.2f} | "
              f"{r['max_bound_violation']:9.2e}")

    print("\n=== EXACT TOP-P=0.9 CERTIFICATION (CAL SPLIT N=128) ===")
    for t in topp_checks:
        print(t)
    print("\n=== Z_hi / Z_true AT TOP-256 ===")
    for z in zratio_checks:
        print(z)

    out = {"schemes": results, "topp_checks": topp_checks, "zratio_checks": zratio_checks, "wall_sec": round(time.perf_counter() - t0, 2)}
    with open(os.path.join(WORK_DIR, "step3_cal_diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
