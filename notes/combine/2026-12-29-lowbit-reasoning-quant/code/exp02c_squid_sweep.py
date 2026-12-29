"""
exp02c_squid_sweep.py
30-second probe on L14 k_proj, q_proj, down_proj for BOTH INT3 (g=128) and MXFP4 (b=32):
Tests SQUID alpha_sq sweep (0.0 .. 1.0) paired with Ridge-GPTQ vs MIMO Spectral-Band Feedback,
plus checks average block scale reduction!
"""
import os
import time
import torch
from transformers import AutoModelForCausalLM

from exp01_baselines import gptq_quantize_matrix, load_H, pick_dtype
from exp02_ablate import eval_biweighted_obj, load_eig_G, load_eig_H, proj_int3_affine_g128, proj_mxfp4_b32, squid_stage1_peak_shave
from exp02b_layer_probe import mimo_spectral_band_feedback


def mean_block_peak(W, group_size):
    return float(W.reshape(-1, group_size).abs().amax(dim=-1).mean())


def main():
    cache_dir = "/tmp/quant_cache"
    stats_dir = os.path.join(cache_dir, "stats")
    eig_dir = os.path.join(cache_dir, "eigs")

    dtype = pick_dtype()
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Math-1.5B-Instruct", dtype=dtype, device_map="cuda")
    mods = dict(model.named_modules())

    for fmt in ("int3", "mxfp4"):
        gs = 128 if fmt == "int3" else 32
        proj_fn = proj_int3_affine_g128 if fmt == "int3" else proj_mxfp4_b32
        print(f"\n==================== {fmt.upper()} (group_size={gs}) ====================")

        for name in ("model.layers.14.self_attn.k_proj", "model.layers.14.self_attn.q_proj", "model.layers.14.mlp.down_proj"):
            W = mods[name].weight.data.detach().float().cuda()
            H_raw = load_H(stats_dir, name).cuda().float()
            eig_H = load_eig_H(eig_dir, name, use_fork=False, use_lw=False, device="cuda")
            eig_G = load_eig_G(eig_dir, name, g_mode="full", use_fork=False, device="cuda")
            w_norm2 = float(W.pow(2).sum())
            act_norm2 = float(((W @ H_raw) * W).sum())
            orig_peak = mean_block_peak(W, gs)

            print(f"\n--- {name} {tuple(W.shape)} (orig_blk_peak={orig_peak:.4f}) ---")
            def rep(tag, Q, X_pre=None):
                E = Q - W
                wmse = float(E.pow(2).sum()) / w_norm2
                amse = float(((E @ H_raw) * E).sum()) / act_norm2
                kron = eval_biweighted_obj(E, lam=0.0, eig_H=eig_H, eig_G=eig_G)
                obj = eval_biweighted_obj(E, lam=0.15, eig_H=eig_H, eig_G=eig_G)
                pk_ratio = mean_block_peak(X_pre if X_pre is not None else Q, gs) / orig_peak
                print(f"  {tag:30s} | wMSE={wmse:.5f} | actMSE={amse:.5f} | kron={kron:7.3f} | obj={obj:7.3f} | peak={pk_ratio:.3f}x")

            rep("mse_proj", proj_fn(W))
            rep("gptq_d0.01", gptq_quantize_matrix(W, H_raw, fmt=fmt, group_size=gs, damp=0.01))
            rep("gptq_d0.15", gptq_quantize_matrix(W, H_raw, fmt=fmt, group_size=gs, damp=0.15))
            rep("mimo_mu0.15", mimo_spectral_band_feedback(W, H_raw, eig_G, fmt=fmt, group_size=gs, mu_base=0.15))

            for a_sq in (0.08, 0.25, 0.60, 1.20):
                X_sq = squid_stage1_peak_shave(W, eig_H, eig_G, fmt=fmt, lam=0.15, alpha_sq=a_sq, n_iters=15)
                rep(f"squid({a_sq:.2f})+proj", proj_fn(X_sq), X_sq)
                rep(f"squid({a_sq:.2f})+gptq(0.15)", gptq_quantize_matrix(X_sq, H_raw, fmt=fmt, group_size=gs, damp=0.15), X_sq)
                rep(f"squid({a_sq:.2f})+mimo(0.15)", mimo_spectral_band_feedback(X_sq, H_raw, eig_G, fmt=fmt, group_size=gs, mu_base=0.15), X_sq)


if __name__ == "__main__":
    main()
