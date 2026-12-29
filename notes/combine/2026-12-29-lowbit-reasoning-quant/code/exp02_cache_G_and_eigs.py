"""
exp02_cache_G_and_eigs.py
Collects full output-gradient covariances G (exact for out_f <= 2048; top-64 Nystrom + bulk for out_f=8960),
fork-weighted input covariance H_fork, and caches eigendecompositions to /tmp/quant_cache/eigs
so all subsequent ADMM / SQUID / Shrinkage experiments run in seconds.
"""
import gc
import json
import math
import os
import time
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from exp01_baselines import (
    get_quantizable_linears,
    h_key_for_layer,
    load_H,
    pick_dtype,
    safe_fname,
)


def main():
    cache_dir = "/tmp/quant_cache"
    stats_dir = os.path.join(cache_dir, "stats")
    g_dir = os.path.join(cache_dir, "stats_G")
    eig_dir = os.path.join(cache_dir, "eigs")
    os.makedirs(g_dir, exist_ok=True)
    os.makedirs(eig_dir, exist_ok=True)

    ref_path = os.path.join(cache_dir, "ref_eval.pt")
    saved_ref = torch.load(ref_path, map_location="cpu", weights_only=False)
    cal_full_ids = saved_ref["cal_full_ids"]
    cal_plens = saved_ref["cal_plens"]
    cal_group_ids = saved_ref["cal_group_ids"]

    groups = defaultdict(list)
    for ids, plen, gid in zip(cal_full_ids, cal_plens, cal_group_ids):
        if len(ids) > plen + 2:
            groups[gid].append((ids, plen))
    all_trajs = [t for _, trajs in groups.items() if len(trajs) >= 2 for t in trajs[:2]]
    n_tok_total = sum(len(ids) - plen for ids, plen in all_trajs)
    print(f"[CacheG] Using {len(all_trajs)} calibration trajectories ({n_tok_total} tokens)", flush=True)

    dtype = pick_dtype()
    model_name = "Qwen/Qwen2.5-Math-1.5B-Instruct"
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map="cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    linears = get_quantizable_linears(model)
    layer_indices = sorted({int(name.split("layers.")[1].split(".")[0]) for name, _ in linears})

    # Step 1: Collect exact G for out_f <= 2048, and exact diag(G) + randomized sketch (r=64, p=16 -> k=80) for out_f > 2048
    # Also collect token-level loss-gradient weight w_t = ||dL/d_logits||_2 (or per-token entropy) to build H_fork!
    g_done = os.path.join(g_dir, "DONE.json")
    if not os.path.exists(g_done):
        t0 = time.time()
        print("[CacheG] Step 1: Collecting G (all 196 layers) and token fork weights...", flush=True)

        # First compute per-token entropy weight for every calibration trajectory (pure forward, ~5s!)
        tok_weights_list = []
        with torch.no_grad():
            for ids, plen in all_trajs:
                inp = torch.tensor([ids[:-1]], device=model.device, dtype=torch.long)
                logits = model(inp).logits[0, plen - 1 :, :].float()
                logp = F.log_softmax(logits, dim=-1)
                p = logp.exp()
                ent = -(p * logp).sum(dim=-1)  # [T_resp]
                # Fork weight: 0.1 + ent (heavily upweights high-entropy reasoning forks while keeping small floor)
                w_tok = (0.05 + ent).clamp_min(0.05)
                tok_weights_list.append(w_tok.cpu())

        # Collect G in 4 chunks of 7 layers (keeps GPU VRAM < 6 GB)
        # For gate/up (out_f=8960), use random Gaussian sketch Omega [8960, 80] shared per layer to capture top-64 eigenspace!
        torch.manual_seed(123)
        Omega_big = torch.randn((8960, 80), device=model.device, dtype=torch.float32) / math.sqrt(80.0)

        for c_start in range(0, len(layer_indices), 7):
            tc = time.time()
            chunk_l = set(layer_indices[c_start : c_start + 7])
            chunk_linears = [(n, m) for n, m in linears if int(n.split("layers.")[1].split(".")[0]) in chunk_l]

            G_full = {}
            G_diag = {}
            G_sketch = {}
            G_fork_full = {}
            hooks = []
            cur_state = {"plen": 0, "wt": None}

            for name, mod in chunk_linears:
                mod.weight.requires_grad_(True)
                out_f = mod.weight.shape[0]
                if out_f <= 2048:
                    G_full[name] = torch.zeros((out_f, out_f), dtype=torch.float32, device=model.device)
                    G_fork_full[name] = torch.zeros((out_f, out_f), dtype=torch.float32, device=model.device)
                else:
                    G_diag[name] = torch.zeros((out_f,), dtype=torch.float32, device=model.device)
                    G_sketch[name] = torch.zeros((out_f, 80), dtype=torch.float32, device=model.device)

                def make_bwd(nm, of):
                    def hook(m, grad_in, grad_out):
                        gy = grad_out[0].detach()
                        p = max(0, cur_state["plen"] - 1)
                        gyr = gy[0, p:, :].float()  # [T, out_f]
                        if gyr.shape[0] == 0 or not torch.isfinite(gyr).all():
                            return
                        if of <= 2048:
                            G_full[nm].add_(gyr.T @ gyr)
                            wt = cur_state["wt"]
                            if wt is not None and wt.shape[0] == gyr.shape[0]:
                                g_w = gyr * wt.sqrt().unsqueeze(-1)
                                G_fork_full[nm].add_(g_w.T @ g_w)
                        else:
                            G_diag[nm].add_(gyr.pow(2).sum(dim=0))
                            # Accumulate G @ Omega = sum_t gy_t (gy_t^T Omega)
                            proj = gyr @ Omega_big  # [T, 80]
                            G_sketch[nm].add_(gyr.T @ proj)
                    return hook

                hooks.append(mod.register_full_backward_hook(make_bwd(name, out_f)))

            for (ids, plen), wt_cpu in zip(all_trajs, tok_weights_list):
                cur_state["plen"] = plen
                cur_state["wt"] = wt_cpu.to(model.device)
                inp = torch.tensor([ids[:-1]], device=model.device, dtype=torch.long)
                tgt = torch.tensor([ids[1:]], device=model.device, dtype=torch.long)
                n_resp = len(ids) - plen
                model.zero_grad(set_to_none=True)
                logits = model(inp).logits
                resp_logits = logits[0, plen - 1 :, :].float()
                resp_tgt = tgt[0, plen - 1 :]
                loss = F.cross_entropy(resp_logits, resp_tgt, reduction="sum") / math.sqrt(max(1, n_resp))
                loss.backward()

            for h in hooks:
                h.remove()
            for name, mod in chunk_linears:
                mod.weight.requires_grad_(False)
                mod.weight.grad = None
                if name in G_full:
                    torch.save((G_full[name] / n_tok_total).cpu(), os.path.join(g_dir, f"G_{safe_fname(name)}.pt"))
                    torch.save((G_fork_full[name] / n_tok_total).cpu(), os.path.join(g_dir, f"Gfork_{safe_fname(name)}.pt"))
                else:
                    # Extract top-64 orthonormal basis U_r and approximate eigenvalues from randomized sketch Y = G Omega
                    # Since G is PSD, Y = G Omega; Q = orth(Y); B = Q^T G Q approx (Q^T Y) (Omega^T Q)^+
                    Y = G_sketch[name] / n_tok_total  # [8960, 80]
                    Q_orth, _ = torch.linalg.qr(Y)  # [8960, 80]
                    # Compute symmetric Rayleigh-Ritz proxy via SVD of Y (gives accurate top-64 left singular vectors of G!)
                    U_y, S_y, _ = torch.linalg.svd(Y, full_matrices=False)
                    U64 = U_y[:, :64].contiguous()
                    # Estimate eigenvalue along each u_p via rayleigh quotient from sketch: ||Y^T u_p|| / ||Omega^T u_p||
                    # Better: exact diagonal energy = G_diag / n_tok_total
                    g_d = (G_diag[name] / n_tok_total).clamp_min(0.0)
                    # Approximate top-64 eigenvalues from singular values of Y (since E[Omega Omega^T] = I -> Y Y^T approx G^2)
                    evals64 = S_y[:64].clamp_min(0.0)
                    torch.save(
                        {"U": U64.cpu(), "evals": evals64.cpu(), "diag": g_d.cpu()},
                        os.path.join(g_dir, f"G_{safe_fname(name)}.pt"),
                    )

            del G_full, G_fork_full, G_diag, G_sketch
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  [CacheG] chunk {c_start}..{c_start+6} done in {time.time()-tc:.1f}s", flush=True)

        # Also collect entropy-weighted H_fork for all unique H keys (4 chunks of 7 layers)
        print("[CacheG] Step 2: Collecting entropy-weighted H_fork...", flush=True)
        w_sum_total = sum(float(w.sum()) for w in tok_weights_list)
        for c_start in range(0, len(layer_indices), 7):
            tc = time.time()
            chunk_l = set(layer_indices[c_start : c_start + 7])
            chunk_linears = [(n, m) for n, m in linears if int(n.split("layers.")[1].split(".")[0]) in chunk_l]
            Hf_chunk = {}
            hooked_keys = set()
            hooks = []
            cur_state = {"plen": 0, "wt": None}

            for name, mod in chunk_linears:
                hk = h_key_for_layer(name)
                if hk in hooked_keys:
                    continue
                hooked_keys.add(hk)
                in_f = mod.weight.shape[1]
                Hf_chunk[hk] = torch.zeros((in_f, in_f), dtype=torch.float32, device=model.device)

                def make_hf(key):
                    def hook(m, inp, out):
                        x = inp[0].detach()
                        p = max(0, cur_state["plen"] - 1)
                        xr = x[0, p:, :].float()
                        wt = cur_state["wt"]
                        if xr.shape[0] > 0 and wt is not None and wt.shape[0] == xr.shape[0]:
                            xw = xr * wt.sqrt().unsqueeze(-1)
                            Hf_chunk[key].add_(xw.T @ xw)
                    return hook

                hooks.append(mod.register_forward_hook(make_hf(hk)))

            with torch.no_grad():
                for (ids, plen), wt_cpu in zip(all_trajs, tok_weights_list):
                    cur_state["plen"] = plen
                    cur_state["wt"] = wt_cpu.to(model.device)
                    inp = torch.tensor([ids[:-1]], device=model.device, dtype=torch.long)
                    model(inp)

            for h in hooks:
                h.remove()
            for hk, mat in Hf_chunk.items():
                torch.save((mat / max(1e-8, w_sum_total)).cpu(), os.path.join(g_dir, f"Hfork_{safe_fname(hk)}.pt"))
            del Hf_chunk
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  [CacheHfork] chunk {c_start}..{c_start+6} done in {time.time()-tc:.1f}s", flush=True)

        with open(g_done, "w") as f:
            json.dump({"n_tok": n_tok_total, "sec": time.time() - t0}, f)
        print(f"[CacheG] Finished G + H_fork in {time.time()-t0:.1f}s", flush=True)

    # Free model from GPU before computing eigendecompositions!
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Step 3: Precompute and cache eigendecompositions of H, H_fork, and G (store U in fp16, evals in fp32)
    eig_done = os.path.join(eig_dir, "DONE.json")
    if not os.path.exists(eig_done):
        t0 = time.time()
        print("[CacheEigs] Computing eigendecompositions on GPU...", flush=True)
        # All H and H_fork files
        for prefix, src_dir in [("H", stats_dir), ("Hfork", g_dir)]:
            files = sorted(f for f in os.listdir(src_dir) if f.startswith(f"{prefix}_") and f.endswith(".pt"))
            for idx, fn in enumerate(files):
                out_p = os.path.join(eig_dir, f"eig_{fn}")
                if os.path.exists(out_p):
                    continue
                mat = torch.load(os.path.join(src_dir, fn), map_location="cuda", weights_only=True).float()
                mat = 0.5 * (mat + mat.T)
                evals, evecs = torch.linalg.eigh(mat)
                evals = evals.clamp_min(0.0)
                torch.save({"evals": evals.cpu(), "U": evecs.half().cpu()}, out_p)
                del mat, evals, evecs
                if (idx + 1) % 20 == 0:
                    torch.cuda.empty_cache()
                    print(f"  [Eigs {prefix}] {idx+1}/{len(files)} ({time.time()-t0:.1f}s)", flush=True)

        # All G and Gfork files (full matrices <= 2048)
        for prefix in ["G", "Gfork"]:
            files = sorted(f for f in os.listdir(g_dir) if f.startswith(f"{prefix}_") and f.endswith(".pt"))
            for fn in files:
                out_p = os.path.join(eig_dir, f"eig_{fn}")
                if os.path.exists(out_p):
                    continue
                obj = torch.load(os.path.join(g_dir, fn), map_location="cpu", weights_only=True)
                if isinstance(obj, dict):
                    # Low-rank sketch for gate/up (8960)
                    torch.save(obj, out_p)
                else:
                    mat = obj.cuda().float()
                    mat = 0.5 * (mat + mat.T)
                    evals, evecs = torch.linalg.eigh(mat)
                    evals = evals.clamp_min(0.0)
                    torch.save({"evals": evals.cpu(), "U": evecs.half().cpu()}, out_p)
                    del mat, evals, evecs

        with open(eig_done, "w") as f:
            json.dump({"sec": time.time() - t0}, f)
        print(f"[CacheEigs] Done in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
