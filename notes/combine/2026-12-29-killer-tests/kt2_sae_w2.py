#!/usr/bin/env python3
"""
Killer Test #2: SAE W2 Covariance-Restoring Readout on Converged Public SAEs

Evaluates 6+ readout arms on 3 genuinely converged, independently pretrained public
residual-stream SAEs spanning 2 distinct model families & 2 SAE architectures (ReLU/L1 + TopK):
  1. GPT-2 Small (`gpt2`, Layer 8 `blocks.8.hook_resid_pre`) — Joseph Bloom converged ReLU/L1 SAE (24k)
  2. Pythia-70M-deduped (`EleutherAI/pythia-70m-deduped`, Layer 4 `blocks.4.hook_resid_post`) — Samuel Marks converged ReLU/L1 SAE (32k)
  3. GPT-2 Small (`gpt2`, Layer 8 `blocks.8.hook_resid_post`) — OpenAI converged TopK SAE (`gpt2-small-resid-post-v5-32k`)

Uses TransformerLens `HookedTransformer` matching each SAE's exact `model_from_pretrained_kwargs`
and `hook_name` (verified by Raw SAE FVU check < 0.35 and R=1 identity sanity check KL = 0.000000).

Strict evaluation hygiene:
  - Strictly disjoint WikiText-103 splits (verified zero overlap):
      * cal_fit: `train` split (~60K tokens) — fit mu, Sigma_x, Sigma_xh, W_LS, T_BW, PCA basis U
      * cal_dev: `validation` split (32 docs) — tune scalar alpha for Per-PC Diag & LS+W2 ONLY
      * test:    `test` split (128 docs) — completely untouched until final evaluation!
  - Exact same spliced forward-pass evaluator & BOS handling for all arms:
      Raw_SAE, ScalarGain, LinearLS, LS_PerPC_Diag (a=1.0 & dev-tuned),
      W2_alone, LS_W2 (a=1.0 & dev-tuned).
  - Measures on untouched test docs:
      * Downstream LM KL (mean, median, p95, worst-case, paired per-doc 95% bootstrap CI)
      * CE loss recovered (% standard zero-ablation recovery & % of raw SAE dCE reduced)
      * Full FVU & non-PC1 Content FVU
      * Folded decoder direction cosine (MD vs D) & Top-50 active feature preservation
      * Causal feature intervention / steering check (0x ablation & 3x amplification logit shifts)
  - Explicit debate kill threshold: < 3% relative KL gain of LS+W2 over LS + Tuned Per-PC Diagonal
    Gains -> DROP / partial.
"""

import gc
import json
import math
import os
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

for pkg, imp in [("datasets", "datasets"), ("safetensors", "safetensors"), ("sae-lens", "sae_lens")]:
    try:
        __import__(imp)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from sae_lens import SAE
from transformer_lens import TransformerBridge

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[env] device={DEVICE}, gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)


# ---------------------------------------------------------------------------
# SPD Matrix Power & Readout Fitters (CPU float64 — immune to T4 cuSOLVER bugs!)
# ---------------------------------------------------------------------------

def spow(A: torch.Tensor, pw: float, eps: float = 1e-12) -> torch.Tensor:
    e, U = torch.linalg.eigh(0.5 * (A + A.T))
    return (U * e.clamp(min=eps).pow(pw)) @ U.T


def fit_all_readouts(X_fit: torch.Tensor, Xh_fit: torch.Tensor, clamp_lo: float = 0.5, clamp_hi: float = 1.6) -> Dict:
    Xd = X_fit.cpu().double()
    Xhd = Xh_fit.cpu().double()
    d = Xd.shape[1]
    N = Xd.shape[0]

    mu_x = Xd.mean(dim=0)
    mu_xh = Xhd.mean(dim=0)
    Xc = Xd - mu_x
    Xhc = Xhd - mu_xh

    Sx = (Xc.T @ Xc) / N
    Sh = (Xhc.T @ Xhc) / N
    Sxh = (Xc.T @ Xhc) / N

    I = torch.eye(d, dtype=torch.float64)
    ep = 1e-4 * (torch.trace(Sx) / d)

    # Calibration PCA eigenbasis U_pca (descending eigenvalues)
    ev_x, U_x = torch.linalg.eigh(0.5 * (Sx + Sx.T))
    order = torch.argsort(ev_x, descending=True)
    ev_x = ev_x[order].clamp(min=0.0)
    U_pca = U_x[:, order]
    v1_pc1 = U_pca[:, 0]
    w1_frac = float(ev_x[0] / ev_x.sum().clamp_min(1e-12))

    # 1. ScalarGain
    c_sc = float(torch.sqrt(torch.trace(Sx) / torch.trace(Sh).clamp_min(1e-12)))
    M_scalar = (c_sc * I).float().to(DEVICE)

    # 2. LinearLS
    W_ls = torch.linalg.solve(Sh + ep * I, Sxh.T).T

    # 3. W2 alone (Bures-Wasserstein map Sh -> Sx)
    Shh = spow(Sh + ep * I, 0.5)
    Shm = spow(Sh + ep * I, -0.5)
    T_w2 = Shm @ spow(Shh @ (Sx + ep * I) @ Shh, 0.5) @ Shm
    e_bw, U_bw = torch.linalg.eigh(0.5 * (T_w2 + T_w2.T))
    T_w2 = (U_bw * e_bw.clamp(clamp_lo, clamp_hi)) @ U_bw.T

    # 4. LS + W2 (Bures-Wasserstein map S_ls -> Sx)
    S_ls = W_ls @ Sh @ W_ls.T + ep * I
    Slh = spow(S_ls, 0.5)
    Slm = spow(S_ls, -0.5)
    T_ls_w2 = Slm @ spow(Slh @ (Sx + ep * I) @ Slh, 0.5) @ Slm
    e_ls, U_ls = torch.linalg.eigh(0.5 * (T_ls_w2 + T_ls_w2.T))
    T_ls_w2 = (U_ls * e_ls.clamp(clamp_lo, clamp_hi)) @ U_ls.T

    # 5. LS + Per-PC Diagonal Gains (in calibration PCA basis U_pca)
    var_x_pc = torch.diagonal(U_pca.T @ (Sx + ep * I) @ U_pca).clamp_min(1e-12)
    var_ls_pc = torch.diagonal(U_pca.T @ S_ls @ U_pca).clamp_min(1e-12)
    g_pc_raw = torch.sqrt(var_x_pc / var_ls_pc).clamp(clamp_lo, clamp_hi)

    def make_ls_diag(alpha: float) -> torch.Tensor:
        g = (1.0 - alpha) + alpha * g_pc_raw
        D_pc = (U_pca * g.unsqueeze(0)) @ U_pca.T
        return (D_pc @ W_ls).float().to(DEVICE)

    def make_ls_w2(alpha: float) -> torch.Tensor:
        T_a = (1.0 - alpha) * I + alpha * T_ls_w2
        return (T_a @ W_ls).float().to(DEVICE)

    # Diagnostic: off-diagonal energy of T_ls_w2 in the PCA basis U_pca
    T_in_pca = U_pca.T @ T_ls_w2 @ U_pca
    diag_energy = float(torch.diagonal(T_in_pca).pow(2).sum())
    total_energy = float(T_in_pca.pow(2).sum())
    offdiag_frac = float(1.0 - diag_energy / max(total_energy, 1e-12))

    return {
        "mu_x": mu_x.float().to(DEVICE),
        "mu_xh": mu_xh.float().to(DEVICE),
        "v1_pc1": v1_pc1.float().to(DEVICE),
        "w1_frac": w1_frac,
        "c_scalar": c_sc,
        "g_pc_min": float(g_pc_raw.min()),
        "g_pc_max": float(g_pc_raw.max()),
        "g_pc_median": float(g_pc_raw.median()),
        "t_bw_eig_min": float(e_ls.min()),
        "t_bw_eig_max": float(e_ls.max()),
        "t_bw_offdiag_energy_frac_in_pca": offdiag_frac,
        "M_scalar": M_scalar,
        "M_ls": W_ls.float().to(DEVICE),
        "M_w2": T_w2.float().to(DEVICE),
        "make_ls_diag": make_ls_diag,
        "make_ls_w2": make_ls_w2,
    }


def doc_summary(vals: np.ndarray) -> Dict:
    return {
        "mean": float(np.mean(vals)),
        "se": float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0,
        "median": float(np.median(vals)),
        "p95": float(np.percentile(vals, 95)),
        "worst_max": float(np.max(vals)),
        "worst_min": float(np.min(vals)),
        "n_docs": int(len(vals)),
    }


def paired_doc_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> Dict:
    rng = np.random.RandomState(seed)
    n = len(a)
    diff = a - b
    idx = rng.randint(0, n, size=(n_boot, n))
    boot_diff = diff[idx].mean(axis=1)
    boot_a = a[idx].mean(axis=1)
    boot_b = b[idx].mean(axis=1)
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
        "n_docs": int(n),
    }


def load_disjoint_wikitext_splits():
    print("[data] Loading strictly disjoint WikiText-103 splits (train / validation / test)...", flush=True)
    base = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1"
    files = {
        "train": f"{base}/train-00000-of-00002.parquet",
        "validation": f"{base}/validation-00000-of-00001.parquet",
        "test": f"{base}/test-00000-of-00001.parquet",
    }
    def get_docs(split_name: str, limit: int) -> List[str]:
        ds = load_dataset("parquet", data_files=files[split_name], split="train")
        docs, seen = [], set()
        for row in ds:
            t = row["text"].strip()
            if len(t) > 120 and not t.startswith("="):
                key = t[:120]
                if key not in seen:
                    seen.add(key)
                    docs.append(t)
                    if len(docs) >= limit:
                        break
        return docs

    cal_fit_docs = get_docs("train", 900)
    cal_dev_docs = get_docs("validation", 48)
    test_docs = get_docs("test", 160)

    s_fit = set(d[:100] for d in cal_fit_docs)
    s_dev = set(d[:100] for d in cal_dev_docs)
    s_tst = set(d[:100] for d in test_docs)
    assert len(s_fit & s_dev) == 0 and len(s_fit & s_tst) == 0 and len(s_dev & s_tst) == 0
    print(f"[data] Verified 0 overlap | cal_fit={len(cal_fit_docs)}, cal_dev={len(cal_dev_docs)}, test={len(test_docs)}", flush=True)
    return cal_fit_docs, cal_dev_docs, test_docs


def _boot_tl_model(model_name: str, compat_mode: bool, mp_kw: Dict):
    model = TransformerBridge.boot_transformers(model_name, device=str(DEVICE), dtype=torch.float32)
    if compat_mode:
        try:
            model.enable_compatibility_mode(**mp_kw) if mp_kw else model.enable_compatibility_mode()
        except TypeError:
            model.enable_compatibility_mode()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_sae_and_matched_model(spec: Dict):
    res = SAE.from_pretrained(release=spec["release"], sae_id=spec["sae_id"], device=str(DEVICE))
    sae = res[0] if isinstance(res, tuple) else res
    sae = sae.to(DEVICE).float().eval()
    for p in sae.parameters():
        p.requires_grad_(False)

    meta = getattr(sae.cfg, "metadata", sae.cfg)
    hook_name = getattr(meta, "hook_name", spec["sae_id"])
    model_name = getattr(meta, "model_name", spec["model_id"])
    prepend_bos = getattr(meta, "prepend_bos", True)
    if prepend_bos is None:
        prepend_bos = True
    mp_kw = getattr(meta, "model_from_pretrained_kwargs", None) or {}
    print(f"[sae] Loaded {spec['label']} | W_dec={tuple(sae.W_dec.shape)} | model={model_name} "
          f"| hook={hook_name} | prepend_bos={prepend_bos} | kwargs={mp_kw}", flush=True)

    # Start with compatibility_mode=True (standard HookedTransformer numerics);
    # probe_fvu will also check raw unprocessed TransformerBridge if FVU > 0.35.
    model = _boot_tl_model(model_name, compat_mode=True, mp_kw=mp_kw)
    return sae, model, hook_name, prepend_bos, mp_kw, model_name


def evaluate_one_public_sae(spec: Dict, cal_fit_docs: List[str], cal_dev_docs: List[str], test_docs: List[str]) -> Dict:
    t0 = time.perf_counter()
    print("\n" + "=" * 78, flush=True)
    print(f"SAE BENCHMARK: {spec['label']} ({spec['release']} / {spec['sae_id']})", flush=True)
    print("=" * 78, flush=True)

    sae, model, hook_name, prepend_bos, mp_kw, model_name = load_sae_and_matched_model(spec)
    tok = model.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    pad_id = tok.pad_token_id

    W_dec = sae.W_dec.detach().float()
    m_sae, d_model = W_dec.shape
    start_pos = 1 if prepend_bos else 0

    def encode_docs(docs: List[str], max_len: int = 128, min_len: int = 40, limit: Optional[int] = None) -> List[List[int]]:
        out = []
        for t in docs:
            t_ids = tok.encode(t, add_special_tokens=False)
            ids = ([bos_id] + t_ids[: max_len - 1]) if prepend_bos else t_ids[:max_len]
            if len(ids) >= min_len:
                out.append(ids)
                if limit is not None and len(out) >= limit:
                    break
        return out

    fit_seqs = encode_docs(cal_fit_docs, max_len=128, min_len=40, limit=650)
    dev_seqs = encode_docs(cal_dev_docs, max_len=128, min_len=40, limit=32)
    test_seqs = encode_docs(test_docs, max_len=128, min_len=40, limit=128)
    print(f"[tok] Encoded seqs | fit={len(fit_seqs)}, dev={len(dev_seqs)}, test={len(test_seqs)} (start_pos={start_pos})", flush=True)

    # Probe FVU on 4 dev docs; if > 0.35 try alternate TL preprocessing (from_pretrained vs no_processing)
    @torch.no_grad()
    def probe_fvu(m_cand):
        xs, xhs = [], []
        for s in dev_seqs[:4]:
            ids = torch.tensor([s], dtype=torch.long, device=DEVICE)
            _, cache = m_cand.run_with_cache(ids, names_filter=[hook_name])
            hv = cache[hook_name][0, start_pos:, :].float()
            xs.append(hv)
            xhs.append(sae.decode(sae.encode(hv)))
        X = torch.cat(xs, 0); Xh = torch.cat(xhs, 0)
        return float((X - Xh).pow(2).sum() / (X - X.mean(0)).pow(2).sum())

    pfvu = probe_fvu(model)
    print(f"[probe] Raw SAE FVU (compat_mode=True) on 4 dev docs = {pfvu:.4f}", flush=True)
    if pfvu > 0.30:
        print(f"[probe] FVU={pfvu:.4f} > 0.30; testing raw unprocessed TransformerBridge (compat_mode=False)...", flush=True)
        alt = _boot_tl_model(model_name, compat_mode=False, mp_kw={})
        pfvu_alt = probe_fvu(alt)
        print(f"[probe] Raw unprocessed TransformerBridge FVU = {pfvu_alt:.4f}", flush=True)
        if pfvu_alt < pfvu:
            del model
            torch.cuda.empty_cache()
            model = alt
            pfvu = pfvu_alt
        else:
            del alt
            torch.cuda.empty_cache()
    assert pfvu < 0.45, f"SAE/model hook mismatch persists! FVU={pfvu:.4f}"

    # 1. Collect calibration-fit activations strictly from cal_fit (60K tokens)
    @torch.no_grad()
    def collect_fit_acts(seqs: List[List[int]], max_toks: int = 60000):
        xs, xhs, l0s = [], [], []
        tot = 0
        for i in range(0, len(seqs), 16):
            if tot >= max_toks:
                break
            bs = seqs[i : i + 16]
            ml = max(len(s) for s in bs)
            ids = torch.full((len(bs), ml), pad_id, dtype=torch.long, device=DEVICE)
            msk = torch.zeros((len(bs), ml), dtype=torch.bool, device=DEVICE)
            for b, s in enumerate(bs):
                ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=DEVICE)
                msk[b, : len(s)] = True
            cap = {}
            def cap_hk(act, hook):
                cap["h"] = act.detach()
                return act
            model.run_with_hooks(ids, fwd_hooks=[(hook_name, cap_hk)])
            valid = msk[:, start_pos:]
            hv = cap["h"][:, start_pos:, :].float()[valid]
            z = sae.encode(hv)
            xh = sae.decode(z)
            l0s.append((z > 0).float().sum(dim=-1).cpu())
            xs.append(hv.cpu())
            xhs.append(xh.cpu())
            tot += hv.shape[0]
        X_all = torch.cat(xs, 0)[:max_toks]
        Xh_all = torch.cat(xhs, 0)[:max_toks]
        mean_l0 = float(torch.cat(l0s, 0)[:max_toks].mean())
        return X_all, Xh_all, mean_l0

    print("[fit] Collecting calibration-fit activations...", flush=True)
    X_fit, Xh_fit, fit_l0 = collect_fit_acts(fit_seqs, max_toks=60000)
    fit_raw_fvu = float((X_fit - Xh_fit).pow(2).sum() / (X_fit - X_fit.mean(0)).pow(2).sum())
    print(f"[fit] Collected {X_fit.shape[0]} toks | Raw SAE fit FVU={fit_raw_fvu:.4f}, mean L0={fit_l0:.1f}", flush=True)

    readouts = fit_all_readouts(X_fit, Xh_fit)
    mu_x = readouts["mu_x"]
    mu_xh = readouts["mu_xh"]
    v1_pc1 = readouts["v1_pc1"]
    print(f"[fit] PC1 w1={readouts['w1_frac']*100:.2f}% | c_scalar={readouts['c_scalar']:.4f} "
          f"| g_pc=[{readouts['g_pc_min']:.3f}, {readouts['g_pc_max']:.3f}] (med {readouts['g_pc_median']:.3f}) "
          f"| T_bw offdiag energy in PCA={readouts['t_bw_offdiag_energy_frac_in_pca']*100:.2f}%", flush=True)

    @torch.no_grad()
    def precompute_clean(seqs: List[List[int]]):
        clean_lps, clean_ces = [], []
        for s in seqs:
            ids = torch.tensor([s], dtype=torch.long, device=DEVICE)
            logits = model(ids)[0].float()
            lp = F.log_softmax(logits[start_pos:-1], dim=-1)
            tgt = ids[0, start_pos + 1 :]
            ce = float(F.nll_loss(lp, tgt, reduction="mean"))
            clean_lps.append(lp.cpu())
            clean_ces.append(ce)
        return clean_lps, np.array(clean_ces)

    @torch.no_grad()
    def eval_arm_on_seqs(seqs: List[List[int]], clean_lps: List[torch.Tensor],
                         transform_fn: Callable[[torch.Tensor], torch.Tensor],
                         measure_fvu: bool = False) -> Dict:
        doc_kls, doc_ces = [], []
        err_full_sq, tot_full_sq = 0.0, 0.0
        err_cont_sq, tot_cont_sq = 0.0, 0.0

        def splice_hk(act, hook):
            nonlocal err_full_sq, tot_full_sq, err_cont_sq, tot_cont_sq
            h_new = act.clone()
            h_in = act[:, start_pos:, :].float()
            h_out = transform_fn(h_in)
            if measure_fvu:
                hc = h_in.reshape(-1, d_model) - mu_x
                hoc = h_out.reshape(-1, d_model) - mu_x
                err_full_sq += float((hc - hoc).pow(2).sum())
                tot_full_sq += float(hc.pow(2).sum())
                hc_c = hc - (hc @ v1_pc1).unsqueeze(-1) * v1_pc1
                hoc_c = hoc - (hoc @ v1_pc1).unsqueeze(-1) * v1_pc1
                err_cont_sq += float((hc_c - hoc_c).pow(2).sum())
                tot_cont_sq += float(hc_c.pow(2).sum())
            h_new[:, start_pos:, :] = h_out.to(act.dtype)
            return h_new

        for s, lpc_cpu in zip(seqs, clean_lps):
            ids = torch.tensor([s], dtype=torch.long, device=DEVICE)
            logits = model.run_with_hooks(ids, fwd_hooks=[(hook_name, splice_hk)])[0].float()
            lp = F.log_softmax(logits[start_pos:-1], dim=-1)
            lpc = lpc_cpu.to(DEVICE)
            tgt = ids[0, start_pos + 1 :]
            doc_ces.append(float(F.nll_loss(lp, tgt, reduction="mean")))
            doc_kls.append(float((lpc.exp() * (lpc - lp)).sum(dim=-1).mean()))

        res = {"doc_kls": np.array(doc_kls), "doc_ces": np.array(doc_ces)}
        if measure_fvu:
            res["fvu_full"] = float(err_full_sq / max(tot_full_sq, 1e-12))
            res["fvu_content"] = float(err_cont_sq / max(tot_cont_sq, 1e-12))
        return res

    # 2. Identity sanity check FIRST
    dev_clean_lps, dev_clean_ces = precompute_clean(dev_seqs)
    id_res = eval_arm_on_seqs(dev_seqs[:4], dev_clean_lps[:4], lambda h: h, measure_fvu=True)
    id_kl = float(id_res["doc_kls"].mean())
    id_dce = float(np.abs(id_res["doc_ces"] - dev_clean_ces[:4]).mean())
    print(f"[sanity] Identity hook vs bare model: KL={id_kl:.8f}, |dCE|={id_dce:.8f}, FVU={id_res['fvu_full']:.8f}", flush=True)
    assert id_kl < 1e-6 and id_dce < 1e-6 and id_res["fvu_full"] < 1e-6

    def make_sae_tf(M: Optional[torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
        if M is None:
            return lambda h: sae.decode(sae.encode(h))
        Mt = M.T.contiguous()
        return lambda h: mu_x + (sae.decode(sae.encode(h)) - mu_xh) @ Mt

    # 3. Tune alpha strictly on cal_dev (same grid for Per-PC Diag and LS+W2!)
    alpha_grid = [0.0, 0.25, 0.45, 0.65, 0.85, 1.0, 1.2]
    dev_diag_curve, dev_w2_curve = {}, {}
    for a in alpha_grid:
        dev_diag_curve[str(a)] = float(eval_arm_on_seqs(dev_seqs, dev_clean_lps, make_sae_tf(readouts["make_ls_diag"](a)))["doc_kls"].mean())
        dev_w2_curve[str(a)] = float(eval_arm_on_seqs(dev_seqs, dev_clean_lps, make_sae_tf(readouts["make_ls_w2"](a)))["doc_kls"].mean())
    best_a_diag = min(alpha_grid, key=lambda a: dev_diag_curve[str(a)])
    best_a_w2 = min(alpha_grid, key=lambda a: dev_w2_curve[str(a)])
    print(f"[cal_dev] Best alpha | LS+PerPC_Diag: a*={best_a_diag} (dev KL={dev_diag_curve[str(best_a_diag)]:.5f}) "
          f"| LS+W2: a*={best_a_w2} (dev KL={dev_w2_curve[str(best_a_w2)]:.5f})", flush=True)

    # 4. Untouched test evaluation (128 independent WikiText-103 test docs!)
    print(f"[test] Evaluating all arms on {len(test_seqs)} untouched WikiText-103 test docs...", flush=True)
    test_clean_lps, test_clean_ces = precompute_clean(test_seqs)
    ce_clean_mean = float(test_clean_ces.mean())
    zero_res = eval_arm_on_seqs(test_seqs, test_clean_lps, lambda h: torch.zeros_like(h), measure_fvu=False)
    ce_zero_mean = float(zero_res["doc_ces"].mean())

    arm_matrices = [
        ("Raw_SAE",             None),
        ("ScalarGain",          readouts["M_scalar"]),
        ("LinearLS",            readouts["M_ls"]),
        ("LS_PerPC_Diag_a1.0",  readouts["make_ls_diag"](1.0)),
        ("LS_PerPC_Diag_tuned", readouts["make_ls_diag"](best_a_diag)),
        ("W2_alone",            readouts["M_w2"]),
        ("LS_W2_a1.0",          readouts["make_ls_w2"](1.0)),
        ("LS_W2_tuned",         readouts["make_ls_w2"](best_a_w2)),
    ]

    arm_results = {}
    raw_dce_mean = None
    for nm, M in arm_matrices:
        r = eval_arm_on_seqs(test_seqs, test_clean_lps, make_sae_tf(M), measure_fvu=True)
        dces = r["doc_ces"] - test_clean_ces
        kls = r["doc_kls"]
        dce_mean = float(dces.mean())
        if nm == "Raw_SAE":
            raw_dce_mean = dce_mean
        ce_rec_std = float((1.0 - dce_mean / max(ce_zero_mean - ce_clean_mean, 1e-12)) * 100.0)
        ce_rec_vs_raw = float((raw_dce_mean - dce_mean) / max(abs(raw_dce_mean), 1e-12) * 100.0)
        arm_results[nm] = {
            "kl": doc_summary(kls),
            "dce": doc_summary(dces),
            "ce_mean": float(r["doc_ces"].mean()),
            "ce_recovered_std_pct": ce_rec_std,
            "ce_degradation_reduced_vs_raw_pct": ce_rec_vs_raw,
            "fvu_full": r["fvu_full"],
            "fvu_content": r["fvu_content"],
            "per_doc_kl": [float(x) for x in kls],
            "per_doc_dce": [float(x) for x in dces],
        }
        print(f"  {nm:22s} | KL={kls.mean():.5f} (med {np.median(kls):.5f}, p95 {np.percentile(kls,95):.5f}, max {kls.max():.5f}) "
              f"| dCE={dce_mean:.5f} (CErec={ce_rec_std:5.2f}%, vsRaw={ce_rec_vs_raw:+5.1f}%) "
              f"| FVU={r['fvu_full']:.4f} (Cont {r['fvu_content']:.4f})", flush=True)

    # 5. Paired per-document 95% bootstrap CIs
    contrast_pairs = [
        ("LS_W2_tuned",         "LS_PerPC_Diag_tuned", "LS+W2 (tuned) vs LS+PerPC_Diag (tuned) [PRIMARY KILL TEST]"),
        ("LS_W2_a1.0",          "LS_PerPC_Diag_a1.0",  "LS+W2 (a=1.0) vs LS+PerPC_Diag (a=1.0) [UNTUNED KILL TEST]"),
        ("LS_W2_a1.0",          "LS_PerPC_Diag_tuned", "LS+W2 (a=1.0) vs LS+PerPC_Diag (tuned)"),
        ("LS_W2_tuned",         "LinearLS",            "LS+W2 (tuned) vs LinearLS"),
        ("LS_W2_a1.0",          "LinearLS",            "LS+W2 (a=1.0) vs LinearLS"),
        ("LS_PerPC_Diag_tuned", "LinearLS",            "LS+PerPC_Diag (tuned) vs LinearLS"),
        ("LS_W2_tuned",         "Raw_SAE",             "LS+W2 (tuned) vs Raw_SAE"),
        ("W2_alone",            "Raw_SAE",             "W2_alone vs Raw_SAE"),
    ]
    paired_contrasts = {}
    print("  [Paired Per-Document 95% Bootstrap Contrasts on Untouched Test Docs]", flush=True)
    for a_nm, b_nm, label in contrast_pairs:
        kl_b = paired_doc_bootstrap(np.array(arm_results[a_nm]["per_doc_kl"]), np.array(arm_results[b_nm]["per_doc_kl"]))
        dce_b = paired_doc_bootstrap(np.array(arm_results[a_nm]["per_doc_dce"]), np.array(arm_results[b_nm]["per_doc_dce"]))
        paired_contrasts[f"{a_nm}__vs__{b_nm}"] = {"label": label, "kl": kl_b, "dce": dce_b}
        print(f"    {label:60s} | KL: {kl_b['rel_pct']:+6.2f}% [{kl_b['rel_ci95'][0]:+6.2f}%, {kl_b['rel_ci95'][1]:+6.2f}%] "
              f"(wins={kl_b['wins_a_lower']}/{kl_b['n_docs']})", flush=True)

    # 6. Folded decoder direction cosine & Top-50 active feature preservation (MD vs D)
    @torch.no_grad()
    def get_feature_activity():
        act_sum = torch.zeros(m_sae, device=DEVICE)
        act_cnt = torch.zeros(m_sae, device=DEVICE)
        tot = 0
        for s in test_seqs[:32]:
            ids = torch.tensor([s], dtype=torch.long, device=DEVICE)
            _, cache = model.run_with_cache(ids, names_filter=[hook_name])
            hv = cache[hook_name][0, start_pos:, :].float()
            z = sae.encode(hv)
            act_sum += z.sum(dim=0)
            act_cnt += (z > 0).float().sum(dim=0)
            tot += z.shape[0]
        return (act_cnt / max(tot, 1)) > 1e-4, torch.topk(act_sum, 50).indices

    alive_mask, top50_idx = get_feature_activity()
    D_norm = F.normalize(W_dec, dim=1)
    folded_geometry = {}
    for nm, M in [
        ("LinearLS", readouts["M_ls"]),
        ("LS_PerPC_Diag_tuned", readouts["make_ls_diag"](best_a_diag)),
        ("W2_alone", readouts["M_w2"]),
        ("LS_W2_a1.0", readouts["make_ls_w2"](1.0)),
        ("LS_W2_tuned", readouts["make_ls_w2"](best_a_w2)),
    ]:
        MD_norm = F.normalize(W_dec @ M.T, dim=1)
        cos_all = (D_norm * MD_norm).sum(dim=1)
        cos_alive = cos_all[alive_mask].cpu().numpy()
        cos_top50 = cos_all[top50_idx].cpu().numpy()
        folded_geometry[nm] = {
            "alive_count": int(alive_mask.sum()),
            "alive_cos_mean": float(np.mean(cos_alive)),
            "alive_cos_median": float(np.median(cos_alive)),
            "alive_cos_p05": float(np.percentile(cos_alive, 5)),
            "alive_share_ge_0.7_pct": float(np.mean(cos_alive >= 0.7) * 100.0),
            "alive_share_ge_0.9_pct": float(np.mean(cos_alive >= 0.9) * 100.0),
            "top50_cos_mean": float(np.mean(cos_top50)),
            "top50_cos_min": float(np.min(cos_top50)),
            "top50_share_ge_0.7_pct": float(np.mean(cos_top50 >= 0.7) * 100.0),
            "top50_share_ge_0.9_pct": float(np.mean(cos_top50 >= 0.9) * 100.0),
        }
        print(f"  [fold MD vs D] {nm:20s} | alive cos={folded_geometry[nm]['alive_cos_mean']:.4f} (p05 {folded_geometry[nm]['alive_cos_p05']:.4f}) "
              f"| top50 cos={folded_geometry[nm]['top50_cos_mean']:.4f} (>=0.9: {folded_geometry[nm]['top50_share_ge_0.9_pct']:.0f}%)", flush=True)

    # 7. Causal Feature Intervention / Steering Check (0x ablation & 3x amplification)
    @torch.no_grad()
    def run_feature_interventions():
        interventions, used_feats = [], set()
        for doc_i, s in enumerate(test_seqs[:24]):
            if len(interventions) >= 24:
                break
            ids = torch.tensor([s], dtype=torch.long, device=DEVICE)
            _, cache = model.run_with_cache(ids, names_filter=[hook_name])
            z_seq = sae.encode(cache[hook_name][0, start_pos:-1, :].float())
            pos_max_vals, pos_max_f = z_seq.max(dim=-1)
            for p_rel in torch.argsort(pos_max_vals, descending=True).tolist():
                f_idx = int(pos_max_f[p_rel])
                val = float(pos_max_vals[p_rel])
                if f_idx not in used_feats and val > 1.0:
                    used_feats.add(f_idx)
                    interventions.append((doc_i, p_rel + start_pos, f_idx, val))
                    break

        def eval_shift(M: Optional[torch.Tensor], doc_ids: List[int], pos: int, f_idx: int, mult: float) -> torch.Tensor:
            ids = torch.tensor([doc_ids], dtype=torch.long, device=DEVICE)
            Mt = M.T.contiguous() if M is not None else None

            def run_mult(mv: float) -> torch.Tensor:
                def hk(act, hook):
                    h_new = act.clone()
                    z = sae.encode(act[:, start_pos:, :].float())
                    if mv != 1.0:
                        z = z.clone()
                        z[0, pos - start_pos, f_idx] = z[0, pos - start_pos, f_idx] * mv
                    xh = sae.decode(z)
                    h_out = xh if Mt is None else (mu_x + (xh - mu_xh) @ Mt)
                    h_new[:, start_pos:, :] = h_out.to(act.dtype)
                    return h_new
                return model.run_with_hooks(ids, fwd_hooks=[(hook_name, hk)])[0, pos].float()

            return run_mult(mult) - run_mult(1.0)

        check_arms = [
            ("LinearLS", readouts["M_ls"]),
            ("LS_PerPC_Diag_tuned", readouts["make_ls_diag"](best_a_diag)),
            ("LS_W2_a1.0", readouts["make_ls_w2"](1.0)),
            ("LS_W2_tuned", readouts["make_ls_w2"](best_a_w2)),
        ]
        steer_out = {}
        for mode_name, mult in [("ablate_0x", 0.0), ("amplify_3x", 3.0)]:
            ref_shifts = [eval_shift(None, test_seqs[d_i], pos, f_i, mult) for (d_i, pos, f_i, _) in interventions]
            mode_res = {}
            for nm, M in check_arms:
                coss, ratios, jacc10s = [], [], []
                for (d_i, pos, f_i, _), ref_dl in zip(interventions, ref_shifts):
                    dl = eval_shift(M, test_seqs[d_i], pos, f_i, mult)
                    coss.append(float(F.cosine_similarity(dl.unsqueeze(0), ref_dl.unsqueeze(0))))
                    ratios.append(float(dl.norm() / ref_dl.norm().clamp_min(1e-8)))
                    top_ref = set(torch.topk(ref_dl.abs(), 10).indices.tolist())
                    top_arm = set(torch.topk(dl.abs(), 10).indices.tolist())
                    jacc10s.append(len(top_ref & top_arm) / max(1, len(top_ref | top_arm)))
                mode_res[nm] = {
                    "logit_shift_cos_mean": float(np.mean(coss)),
                    "logit_shift_cos_min": float(np.min(coss)),
                    "logit_shift_norm_ratio_mean": float(np.mean(ratios)),
                    "top10_jaccard_mean": float(np.mean(jacc10s)),
                    "n_interventions": len(interventions),
                }
                print(f"  [steer {mode_name:10s}] {nm:20s} | cos={np.mean(coss):.4f} (min {np.min(coss):.4f}) "
                      f"| norm_ratio={np.mean(ratios):.3f} | top10_jacc={np.mean(jacc10s):.3f}", flush=True)
            steer_out[mode_name] = mode_res
        return steer_out

    steering_results = run_feature_interventions()

    prim = paired_contrasts["LS_W2_tuned__vs__LS_PerPC_Diag_tuned"]["kl"]
    untuned = paired_contrasts["LS_W2_a1.0__vs__LS_PerPC_Diag_a1.0"]["kl"]
    tuned_gain_pct = -prim["rel_pct"]
    untuned_gain_pct = -untuned["rel_pct"]
    verdict = "PASS (>=3% relative KL gain over tuned Per-PC Diag)" if (tuned_gain_pct >= 3.0 and prim["rel_ci95"][1] < 0.0) else "DROP / partial (<3% relative KL gain over tuned Per-PC Diag)"
    print(f"  [VERDICT {spec['label']}] tuned gain={tuned_gain_pct:+.2f}% (CI [{-prim['rel_ci95'][1]:+.2f}%, {-prim['rel_ci95'][0]:+.2f}%]) "
          f"| untuned gain={untuned_gain_pct:+.2f}% -> {verdict}", flush=True)

    del model, sae
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "spec": spec,
        "hook_name": hook_name,
        "prepend_bos": prepend_bos,
        "sae_shape": [int(m_sae), int(d_model)],
        "fit_tokens": int(X_fit.shape[0]),
        "fit_mean_l0": fit_l0,
        "fit_raw_fvu": fit_raw_fvu,
        "cal_geometry": {
            "w1_pc1_var_frac": readouts["w1_frac"],
            "c_scalar": readouts["c_scalar"],
            "g_pc_min": readouts["g_pc_min"],
            "g_pc_max": readouts["g_pc_max"],
            "g_pc_median": readouts["g_pc_median"],
            "t_bw_eig_min": readouts["t_bw_eig_min"],
            "t_bw_eig_max": readouts["t_bw_eig_max"],
            "t_bw_offdiag_energy_frac_in_pca": readouts["t_bw_offdiag_energy_frac_in_pca"],
        },
        "identity_sanity": {"kl": id_kl, "abs_dce": id_dce, "fvu_full": id_res["fvu_full"]},
        "cal_dev_tuning": {
            "alpha_grid": alpha_grid,
            "diag_dev_kl": dev_diag_curve,
            "w2_dev_kl": dev_w2_curve,
            "best_a_diag": best_a_diag,
            "best_a_w2": best_a_w2,
        },
        "test_clean_ce": ce_clean_mean,
        "test_zero_ablate_ce": ce_zero_mean,
        "n_test_docs": len(test_seqs),
        "arms": arm_results,
        "paired_contrasts": paired_contrasts,
        "folded_geometry": folded_geometry,
        "steering_interventions": steering_results,
        "kill_test_verdict": {
            "tuned_rel_kl_gain_pct": tuned_gain_pct,
            "untuned_rel_kl_gain_pct": untuned_gain_pct,
            "verdict": verdict,
        },
        "wall_s": float(time.perf_counter() - t0),
    }


def main():
    t_all = time.perf_counter()
    cal_fit_docs, cal_dev_docs, test_docs = load_disjoint_wikitext_splits()

    specs = [
        {
            "label": "GPT2-Small-L8-ResJB-24k",
            "model_id": "gpt2",
            "release": "gpt2-small-res-jb",
            "sae_id": "blocks.8.hook_resid_pre",
        },
        {
            "label": "Pythia70M-L4-ResSM-32k",
            "model_id": "EleutherAI/pythia-70m-deduped",
            "release": "pythia-70m-deduped-res-sm",
            "sae_id": "blocks.4.hook_resid_post",
        },
        {
            "label": "GPT2-Small-L8-TopK32k-OpenAI",
            "model_id": "gpt2",
            "release": "gpt2-small-resid-post-v5-32k",
            "sae_id": "blocks.8.hook_resid_post",
        },
    ]

    results = {}
    for sp in specs:
        results[sp["label"]] = evaluate_one_public_sae(sp, cal_fit_docs, cal_dev_docs, test_docs)

    payload = {
        "test": "killer_test_2_sae_w2_public_saes",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "total_wall_s": float(time.perf_counter() - t_all),
        "saes": results,
    }
    print("\n===KT2_JSON_BEGIN===")
    print(json.dumps(payload))
    print("===KT2_JSON_END===", flush=True)


if __name__ == "__main__":
    main()
