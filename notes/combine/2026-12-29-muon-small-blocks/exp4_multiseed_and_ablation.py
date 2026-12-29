"""
Experiment 4:
  1. 3-seed paired training (200 steps x 3 seeds = 600 steps/arm) on QK-norm Conv-SiLU + 64-dim SwiGLU MoE LM.
  2. Ablation of DWH variants: dwh4_fp32gram, dwh5_fp32gram, dwh3_ns1 (3 DWH + 1 cubic NS),
     plus direct comparison against pe_bf16_s1, pe_bf16_s2, pe_fp16_safe.
  3. Real harvested momenta accuracy across all 3 seeds (Q/K heads & MoE expert outputs).
  4. Exact FLOP & HBM-traffic roofline table for production shapes.
"""
import os
import sys
import math
import time
import json
import torch

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
from methods import (
    PE_S1, PE_S2, PE_S5, DWH_5, DWH_4, dwh_schedule,
    pe_bf16, pe_fp16, pe_fp32_exact, dwh_bf16, _norm_init, gram_bf16_to_fp32, _mm, count_flagged,
)
from exp3_real_lm_training import (
    SmallKDAMoELM, PerBlockMuon, train_data, val_data, vocab_size, get_batch, eval_val
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DWH_3_L3 = dwh_schedule(1e-3, 3)

def dwh3_ns1_bf16(G):
    """Hybrid: 3 DWH steps (l0=1e-3 -> l3=0.873) + 1 zero-Cholesky cubic Newton-Schulz step (1.5*I - 0.5*G)*X."""
    X = _norm_init(G, safety=1.0, dtype=torch.bfloat16, norm_in_fp32=True)
    M = X.shape[-2]
    eye = torch.eye(M, device=X.device, dtype=torch.float32).unsqueeze(0)
    for a, b, c in DWH_3_L3:
        Gram = gram_bf16_to_fp32(X)
        L = torch.linalg.cholesky(eye + c * Gram)
        S_inv = torch.cholesky_inverse(L)
        P = ((b / c) * eye + (a - b / c) * S_inv).to(torch.bfloat16)
        X = _mm(P, X)
    # Final super-attracting cubic Newton-Schulz step (zero Cholesky, zero A@A!)
    Gram = gram_bf16_to_fp32(X)
    P = (1.5 * eye - 0.5 * Gram).to(torch.bfloat16)
    X = _mm(P, X)
    return X


ARMS = {
    "pe_bf16_s1": lambda G: pe_bf16(G, PE_S1, 8, 1.01, norm_in_fp32=False),
    "pe_bf16_s2": lambda G: pe_bf16(G, PE_S2, 8, 1.02, norm_in_fp32=False),
    "pe_fp16_safe": lambda G: pe_fp16(G, PE_S1, 8, 1.01, norm_in_fp32=True),
    "dwh3_ns1": lambda G: dwh3_ns1_bf16(G),
    "dwh4_fp32gram": lambda G: dwh_bf16(G, steps=4),
    "dwh5_fp32gram": lambda G: dwh_bf16(G, steps=5),
}

SEEDS = [101, 202, 303]
STEPS = 200 if device.type == "cpu" else 500
BATCH_SIZE = 16
SEQ_LEN = 64
LR = 4e-3

print(f"=== 3-Seed Paired Training ({STEPS} steps x {len(SEEDS)} seeds, device={device}) ===", flush=True)
results = {name: [] for name in ARMS}
harvested = []

for arm_name, orth_fn in ARMS.items():
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = SmallKDAMoELM(vocab_size, d_model=256, n_layers=2, n_heads=4, n_experts=4, d_expert=64, seq_len=SEQ_LEN).to(device)
        opt = PerBlockMuon(model, orth_fn, lr=LR, momentum=0.95, wd=0.1, n_heads=4)
        data_gen = torch.Generator().manual_seed(seed + 1000)

        t0 = time.perf_counter()
        div = None
        for step in range(STEPS):
            warmup = max(1, int(0.05 * STEPS))
            lr_mult = (step + 1) / warmup if step < warmup else 0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, STEPS - warmup)))
            x, y = get_batch(train_data, BATCH_SIZE, SEQ_LEN, data_gen)
            opt.zero_grad()
            _, loss = model(x, y)
            if not torch.isfinite(loss):
                div = step
                break
            loss.backward()
            h_list = harvested if (arm_name == "pe_bf16_s2" and step in {50, 120, STEPS - 1}) else None
            opt.step(step, lr_mult=lr_mult, harvest_list=h_list)
        wall = time.perf_counter() - t0
        vl = eval_val(model, n_batches=16) if div is None else float("nan")
        max_w = max(float(p.detach().abs().max()) for _, p in model.named_parameters() if torch.isfinite(p).all())
        results[arm_name].append({
            "seed": seed, "val_loss": vl, "diverged": div,
            "flagged": len(opt.flagged_events), "total_blocks": opt.total_blocks,
            "max_w": max_w, "orth_s": opt.orth_time_s, "wall_s": wall,
        })
    vls = [r["val_loss"] for r in results[arm_name]]
    mean_vl = sum(vls) / len(vls)
    sd_vl = math.sqrt(sum((v - mean_vl) ** 2 for v in vls) / max(1, len(vls) - 1))
    tot_flag = sum(r["flagged"] for r in results[arm_name])
    tot_blk = sum(r["total_blocks"] for r in results[arm_name])
    mean_orth = sum(r["orth_s"] for r in results[arm_name]) / len(vls)
    print(f"  {arm_name:<15} | val_loss = {mean_vl:.4f} ± {sd_vl:.4f} {[round(v,4) for v in vls]} | flagged={tot_flag}/{tot_blk} | orth={mean_orth:.2f}s", flush=True)

# Evaluate ALL arms + pe_fp32_exact on the 3-seed harvested real momenta!
head_b = torch.cat([blk for _, nm, blk in harvested if ".w_down" not in nm], dim=0).to(device)
exp_b = torch.cat([blk.mT.contiguous() for _, nm, blk in harvested if ".w_down" in nm], dim=0).to(device)
print(f"\n=== 3-Seed Harvested Real Momenta: heads={tuple(head_b.shape)}, experts={tuple(exp_b.shape)} ===", flush=True)

eval_dict = dict(ARMS)
eval_dict["pe_bf16_s5"] = lambda G: pe_bf16(G, PE_S5, 8, 1.05, norm_in_fp32=False)
eval_dict["pe_fp32_exact"] = lambda G: pe_fp32_exact(G, PE_S1, 8, 1.01)

real_summary = {}
for lbl, G_b in [("real_qk_heads_3seed", head_b), ("real_moe_out_3seed", exp_b)]:
    U, S, Vh = torch.linalg.svd(G_b.double(), full_matrices=False)
    pref = (U @ Vh).float()
    cond = S[:, 0] / S[:, -1].clamp_min(1e-12)
    coh = G_b.shape[-2] * (U[:, :, 0] ** 2).amax(dim=-1)
    print(f"\n--- {lbl} (B={G_b.shape[0]}): cond med={cond.median():.1f} p95={cond.quantile(0.95):.1f} max={cond.max():.1f}, coh max={coh.max():.1f} ---", flush=True)
    print(f"{'method':<16} {'flag':>6} {'med|s-1|':>9} {'p95|s-1|':>9} {'max|s-1|':>9} {'med_frob':>9}", flush=True)
    real_summary[lbl] = {}
    for name, fn in eval_dict.items():
        O = fn(G_b).float()
        bad = count_flagged(O)
        sv = torch.linalg.svdvals(torch.where(torch.isfinite(O), O, torch.zeros_like(O)))
        err = (sv - 1.0).abs().amax(dim=-1)
        frob = (O - pref).norm(dim=(-2, -1)) / math.sqrt(G_b.shape[-2])
        r = {
            "flagged": int(bad.sum()), "med_sv": float(err.median()),
            "p95_sv": float(err.quantile(0.95)), "max_sv": float(err.max()),
            "med_frob": float(frob.median()),
        }
        real_summary[lbl][name] = r
        print(f"{name:<16} {r['flagged']:>6} {r['med_sv']:>9.4f} {r['p95_sv']:>9.4f} {r['max_sv']:>9.4f} {r['med_frob']:>9.4f}", flush=True)

# Exact analytical FLOP comparison for production shapes
print("\n=== Analytical FLOP Breakdown (per block) for Production Small-Block Shapes ===")
for name, M, N in [("MoE_64x384", 64, 384), ("KDA_128x768", 128, 768), ("KDA_128x1024", 128, 1024)]:
    # PE-8: 8 * (4 M^2 N + 2 M^3) BF16 FLOPs
    pe8_bf16 = 8 * (4 * M * M * N + 2 * M ** 3)
    # DWH-4: 4 * (4 M^2 N) BF16 FLOPs + 4 * (4/3 M^3) FP32 Cholesky+inv FLOPs
    dwh4_bf16_f = 4 * (4 * M * M * N)
    dwh4_fp32_f = 4 * ((4.0 / 3.0) * M ** 3)
    # DWH-5: 5 * (4 M^2 N) BF16 FLOPs + 5 * (4/3 M^3) FP32 Cholesky+inv FLOPs
    dwh5_bf16_f = 5 * (4 * M * M * N)
    dwh5_fp32_f = 5 * ((4.0 / 3.0) * M ** 3)
    print(f"  {name:<14}: PE-8={pe8_bf16/1e6:6.2f}M BF16 | DWH-4={dwh4_bf16_f/1e6:6.2f}M BF16 ({dwh4_bf16_f/pe8_bf16:.2f}x) + {dwh4_fp32_f/1e6:5.3f}M FP32 ({100*dwh4_fp32_f/dwh4_bf16_f:.1f}%)"
          f" | DWH-5={dwh5_bf16_f/1e6:6.2f}M BF16 ({dwh5_bf16_f/pe8_bf16:.2f}x) + {dwh5_fp32_f/1e6:5.3f}M FP32")

with open(os.path.join(DIR, "exp4_results.json"), "w") as f:
    json.dump({"multiseed": results, "real_momenta": real_summary}, f, indent=2)
print("\nSaved exp4_results.json", flush=True)
