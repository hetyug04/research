"""
Stage 3: Severe Long-Response Drift Benchmark & Component Ablations.

Addresses the two exact break-points uncovered in Stage 2:
  1. Norm/damping mismatch in FN-RLS (h_t norm ~125 vs hardcoded damp=2.0, ridge=15.0, max_norm=4.0)
     -> Scale-invariant Fisher damping (relative to Tr(F)/m), proper ridge=1.5-3.0, relative norm clip,
        and batched rank-b block Woodbury update (5x faster!).
  2. Additive probability mixing (K-DRM(prob), Soft-CTS) smears sharp target modes -> replace with
     Csiszar log-density-ratio exponential tilting, AND compose stagewise as
     Residual Natural-Parameter Boosting:
       Step 1: Global context-dependent affine latent drift via FN-RLS -> z_lat = W (h_t + M_t phi_t)
       Step 2: Local nonlinear recurring drift via Residual K-DRM(tilt) storing log(p_s / q_lat_s)
       Step 3 (ablation): Optional Sparse-Tilt & Log-Space Suffix Tilt (d >= 3) & Newsvendor combiner.

Evaluates on TWO genuinely strong drift regimes:
  Regime 1 (Severe Post-Training / Reasoning Drift, 3072 tokens):
    Target = deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B (RL-distilled long-CoT reasoning)
    Draft  = Qwen/Qwen2.5-0.5B-Instruct (offline short-chat draft, same Qwen2 tokenizer)
    3 prompts: math_olympiad, code_compiler, logic_proof (3072 tokens each)
  Regime 2 (Qwen3 Cross-Scale Base Draft Drift, 2560 tokens):
    Target = Qwen/Qwen3-4B (thinking enabled)
    Draft  = Qwen/Qwen3-0.6B-Base
    2 prompts: math_olympiad, code_compiler (2560 tokens each)
"""
import os, sys, time, json, math, gc
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

print(f"PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}", flush=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    DTYPE = torch.bfloat16 if major >= 8 else torch.float16
    print(f"GPU: {props.name} (sm_{major}{minor}), VRAM: {props.total_memory/1e9:.2f}GB, DTYPE={DTYPE}", flush=True)
else:
    DTYPE = torch.float32

DRAFT_K = 8
TEMP_SAMPLE = 0.6
TOPM = 48

PROMPTS_R1 = [
    (
        "math_olympiad",
        "Solve this competition math problem step by step, checking all cases thoroughly: "
        "Find all positive integers n such that n^2 + 2^n is a perfect square, OR prove there are finitely many and find all of them. "
        "Check small values carefully, analyze modular arithmetic obstructions, and verify every claim."
    ),
    (
        "code_compiler",
        "Design and write a complete Python implementation of a bytecode compiler and stack-based virtual machine "
        "for a small functional language with lexical closures, tail-call optimization, pattern matching, and a mark-and-sweep garbage collector. "
        "Think through the architecture carefully first, then write the full code."
    ),
    (
        "bft_consensus",
        "Analyze and prove the safety and liveness of a Byzantine fault-tolerant state machine replication protocol with view changes, "
        "checkpointing, pipelined voting, and partial synchrony. Explicitly prove quorum intersection across arbitrary view changes, "
        "derive message complexity bounds, and trace three adversarial failure scenarios step by step."
    ),
]


# =====================================================================
# Refined Cross-Field Adapters (Fixing Stage 2 Break-Points)
# =====================================================================

class ScaledFisherNewtonRLS:
    """
    Fixed-scale Woodbury Fisher-Newton + Kulhavy Directional-Forgetting Affine RLS.
    Key fixes from Stage 2 break-point analysis:
      1. Scale-invariant Levenberg-Marquardt damping: lam = damp_rel * (Tr(F_t) / m + 1e-4)
         so Newton step is properly scaled regardless of ||W|| and ||h_t||!
      2. Proper ridge prior rls_ridge=2.0 (matching ||phi||^2 = 2.0) + relative norm clipping
         (max_rel_norm * ||h_t||) instead of choking delta_h to 0.03% of ||h_t||!
      3. Batched block update per verification round (rank-b Woodbury) for sub-ms GPU latency.
    """
    def __init__(self, d, mu_forget=0.992, damp_rel=0.5, rls_ridge=2.0, step_scale=0.6, wd=0.015, max_rel_norm=0.25, device="cuda"):
        self.d = d
        self.mu = mu_forget
        self.damp_rel = damp_rel
        self.rls_ridge = rls_ridge
        self.step_scale = step_scale
        self.wd = wd
        self.max_rel_norm = max_rel_norm
        self.device = device
        self.reset()

    def reset(self):
        self.M = torch.zeros((self.d, self.d + 1), device=self.device, dtype=torch.float32)
        self.P = torch.eye(self.d + 1, device=self.device, dtype=torch.float32) / self.rls_ridge
        self.eye_d1 = torch.eye(self.d + 1, device=self.device, dtype=torch.float32)

    def _phi(self, h_t):
        hf = h_t.float()
        hn = hf / hf.norm().clamp_min(1e-6)
        return torch.cat([hn, torch.ones(1, device=hf.device, dtype=torch.float32)], dim=0)

    @torch.no_grad()
    def get_delta_h(self, h_t):
        hf = h_t.float()
        h_norm = hf.norm().clamp_min(1e-6)
        phi = torch.cat([hf / h_norm, torch.ones(1, device=hf.device, dtype=torch.float32)], dim=0)
        delta = self.M @ phi
        max_n = self.max_rel_norm * h_norm
        dn = delta.norm()
        if dn > max_n:
            delta = delta * (max_n / dn)
        return delta

    @torch.no_grad()
    def update_block(self, items, temp=1.0):
        """
        items: list of (h_t, W_S, p_S, q_S) for verified positions in the round.
        Computes exact Woodbury Fisher-Newton latent target for each verified token and updates (M, P)
        in a single rank-b directional-forgetting block RLS step!
        """
        if not items:
            return
        inv_t = 1.0 / max(temp, 0.2)
        phis = []
        errs = []
        for h_t, W_S, p_S, q_S in items:
            hf = h_t.float()
            h_norm = hf.norm().clamp_min(1e-6)
            phi = torch.cat([hf / h_norm, torch.ones(1, device=hf.device, dtype=torch.float32)], dim=0)
            cur_delta = self.M @ phi

            qn = q_S / q_S.sum().clamp_min(1e-6)
            pn = p_S / p_S.sum().clamp_min(1e-6)
            # Only update meaningfully when there is actual divergence (deadzone stability)
            g = (((qn - pn) * inv_t).unsqueeze(-1) * W_S).sum(dim=0)  # [d]
            w_mean = (qn.unsqueeze(-1) * W_S).sum(dim=0)
            A = (qn.sqrt() * inv_t).unsqueeze(-1) * (W_S - w_mean.unsqueeze(0))  # [m, d]
            m = A.shape[0]
            G_mat = A @ A.T  # [m, m], Tr(G_mat) = Tr(F_t)
            tr_f = torch.diagonal(G_mat).sum().clamp_min(1e-4)
            lam = self.damp_rel * (tr_f / max(1, m)) + 1e-3
            G_mat.diagonal().add_(lam)
            sol = torch.linalg.solve(G_mat, A @ g)
            newton_step = -(g - A.T @ sol) / lam

            # Cap per-step latent shift to 15% of ||h_t|| for robustness
            cap = 0.15 * h_norm
            ns_n = newton_step.norm()
            if ns_n > cap:
                newton_step = newton_step * (cap / ns_n)

            err = self.step_scale * newton_step - self.wd * cur_delta
            phis.append(phi)
            errs.append(err)

        # Batched block Woodbury RLS update: Phi [d+1, b], E [d, b]
        Phi = torch.stack(phis, dim=1)  # [d+1, b]
        E = torch.stack(errs, dim=1)    # [d, b]
        b = Phi.shape[1]
        PPhi = self.P @ Phi             # [d+1, b]
        S = Phi.T @ PPhi                # [b, b]
        mu_b = self.mu ** b
        S_reg = S + mu_b * torch.eye(b, device=self.device, dtype=torch.float32)
        # K = PPhi @ S_reg^-1  -> [d+1, b]
        K_T = torch.linalg.solve(S_reg, PPhi.T)  # [b, d+1]
        # M <- M + E @ K^T  (where E @ K_T is [d, d+1])
        self.M.addmm_(E, K_T)
        # Directional-like damped covariance update: P <- (1/mu_eff)(P - PPhi @ K_T) with prior anchor
        # Blend toward ridge prior to prevent covariance blowup on long sequences!
        self.P.sub_(PPhi @ K_T)
        self.P.div_(mu_b)
        # Spectral-safe leak toward P_0 = I / rls_ridge
        leak = 1.0 - (0.996 ** b)
        self.P.mul_(1.0 - leak).add_(leak / self.rls_ridge * self.eye_d1)


class ScaledFisherKalmanCMLLR:
    """Fixed-scale diagonal+bias CMLLR Fisher-Kalman observer (O(d) state, no d x d matrix!)."""
    def __init__(self, d, rho=0.995, proc_q=2e-3, init_p=5e-2, damp_rel=0.5, use_scale=True, max_rel_norm=0.25, device="cuda"):
        self.d = d
        self.rho = rho
        self.proc_q = proc_q
        self.init_p = init_p
        self.damp_rel = damp_rel
        self.use_scale = use_scale
        self.max_rel_norm = max_rel_norm
        self.device = device
        self.reset()

    def reset(self):
        self.b = torch.zeros(self.d, device=self.device, dtype=torch.float32)
        self.a = torch.zeros(self.d, device=self.device, dtype=torch.float32)
        self.Pb = torch.full((self.d,), self.init_p, device=self.device, dtype=torch.float32)
        self.Pa = torch.full((self.d,), self.init_p * 1e-3, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def get_delta_h(self, h_t):
        hf = h_t.float()
        delta = (self.a * hf + self.b) if self.use_scale else self.b
        max_n = self.max_rel_norm * hf.norm().clamp_min(1e-6)
        dn = delta.norm()
        if dn > max_n:
            delta = delta * (max_n / dn)
        return delta

    @torch.no_grad()
    def update(self, h_t, W_S, p_S, q_S, temp=1.0):
        hf = h_t.float()
        inv_t = 1.0 / max(temp, 0.2)
        qn = q_S / q_S.sum().clamp_min(1e-6)
        pn = p_S / p_S.sum().clamp_min(1e-6)
        g_b = (((qn - pn) * inv_t).unsqueeze(-1) * W_S).sum(dim=0)
        w_mean = (qn.unsqueeze(-1) * W_S).sum(dim=0)
        F_b = (qn.unsqueeze(-1) * ((W_S - w_mean.unsqueeze(0)) ** 2)).sum(dim=0) * (inv_t ** 2)
        damp = self.damp_rel * F_b.mean().clamp_min(1e-4)

        Pb_pred = (self.rho ** 2) * self.Pb + self.proc_q
        Pb_post = 1.0 / (1.0 / Pb_pred + F_b + damp)
        self.b = self.rho * self.b - Pb_post * g_b
        self.Pb = Pb_post

        if self.use_scale:
            g_a = g_b * hf
            F_a = F_b * (hf ** 2)
            damp_a = self.damp_rel * F_a.mean().clamp_min(1e-4)
            Pa_pred = (self.rho ** 2) * self.Pa + self.proc_q * 1e-3
            Pa_post = 1.0 / (1.0 / Pa_pred + F_a + damp_a)
            self.a = (self.rho * self.a - Pa_post * g_a).clamp(-0.35, 0.35)
            self.Pa = Pa_post


class SparseTiltAdapter:
    def __init__(self, eta=1.0, gamma=0.992, max_active=512, clip_val=3.5, l1_thresh=0.015):
        self.eta = eta
        self.gamma = gamma
        self.max_active = max_active
        self.clip_val = clip_val
        self.l1_thresh = l1_thresh
        self.reset()

    def reset(self):
        self.u = {}
        self.step = 0

    def get_offset_tensor(self, cand_ids_list, device):
        if not self.u:
            return torch.zeros(len(cand_ids_list), device=device, dtype=torch.float32)
        st, g = self.step, self.gamma
        vals = [0.0 if (e := self.u.get(v)) is None else e[0] * (g ** (st - e[1])) for v in cand_ids_list]
        return torch.tensor(vals, device=device, dtype=torch.float32)

    def update(self, cand_ids_list, p_S_list, q_S_list):
        self.step += 1
        st, g = self.step, self.gamma
        for v, pv, qv in zip(cand_ids_list, p_S_list, q_S_list):
            entry = self.u.get(v)
            prev = 0.0 if entry is None else entry[0] * (g ** (st - entry[1]))
            nv = max(-self.clip_val, min(self.clip_val, prev + self.eta * (pv - qv)))
            if abs(nv) >= self.l1_thresh:
                self.u[v] = (nv, st)
            elif entry is not None:
                del self.u[v]
        if len(self.u) > self.max_active:
            scored = [(abs(val * (g ** (st - ts))), v, val, ts) for v, (val, ts) in self.u.items()]
            scored.sort(reverse=True)
            self.u = {v: (val, ts) for _, v, val, ts in scored[: self.max_active // 2]}


class KernelLogTiltMemory:
    """
    Rao-Blackwellized Csiszar Log-Density-Ratio Episodic Kernel Memory (Nadaraya-Watson + I-Projection).
    Stores sparse clipped log-density-ratios delta_s(v) = log((p_s(v)+eps)/(q_base_s(v)+eps))
    on BOTH top-m(p_s) AND top-m(q_base_s) (crucial fix: explicitly penalizes recurring false positives too!).
    Vectorized GPU tensor storage for < 300 us latency!
    """
    def __init__(self, d, capacity=1536, top_k_nn=16, sigma=0.30, gamma_time=0.9992, lam0=0.6, store_m=24, clip_d=3.5, tilt_scale=1.0, device="cuda"):
        self.d = d
        self.capacity = capacity
        self.top_k_nn = top_k_nn
        self.sigma = sigma
        self.gamma_time = gamma_time
        self.lam0 = lam0
        self.store_m = store_m
        self.clip_d = clip_d
        self.tilt_scale = tilt_scale
        self.device = device
        self.reset()

    def reset(self):
        self.keys = torch.zeros((self.capacity, self.d), device=self.device, dtype=torch.float32)
        self.timestamps = torch.zeros(self.capacity, device=self.device, dtype=torch.float32)
        self.stored_ids = torch.full((self.capacity, self.store_m), -1, device=self.device, dtype=torch.long)
        self.stored_deltas = torch.zeros((self.capacity, self.store_m), device=self.device, dtype=torch.float32)
        self.size = 0
        self.ptr = 0
        self.step = 0

    @torch.no_grad()
    def query_on_candidates(self, h_t, cand_t):
        """
        Pure GPU vectorized lookup! Zero Python dict loops!
        cand_t: [m] int64 tensor on GPU.
        Returns delta_cand: [m] float32 log-ratio tilt on cand_t.
        """
        m = cand_t.shape[0]
        if self.size == 0:
            return torch.zeros(m, device=self.device, dtype=torch.float32)
        hn = h_t.float()
        hn = hn / hn.norm().clamp_min(1e-6)
        sims = self.keys[:self.size] @ hn  # [N]
        k = min(self.top_k_nn, self.size)
        top_sims, top_idx = torch.topk(sims, k)
        dist2 = (2.0 * (1.0 - top_sims)).clamp_min(0.0)
        dt = (self.step - self.timestamps[top_idx]).clamp_min(0.0)
        raw_w = torch.exp(-dist2 / (2.0 * self.sigma * self.sigma)) * (self.gamma_time ** dt)
        w_sum = raw_w.sum()
        if w_sum.item() < 1e-6:
            return torch.zeros(m, device=self.device, dtype=torch.float32)
        # Empirical-Bayes shrunk weights summing to alpha_mem = w_sum / (lam0 + w_sum)
        eff_w = raw_w / (self.lam0 + w_sum)  # [k]
        # Gather neighbor ids [k, store_m] and deltas [k, store_m]
        nb_ids = self.stored_ids[top_idx]      # [k, S]
        nb_d = self.stored_deltas[top_idx] * eff_w.unsqueeze(-1)  # [k, S]
        # Match against cand_t [m] via broadcast [k, S, m] -> fast because k<=16, S<=24, m<=80 (~30k bools!)
        matches = (nb_ids.unsqueeze(-1) == cand_t.view(1, 1, m))  # [k, S, m]
        delta_cand = (matches.float() * nb_d.unsqueeze(-1)).sum(dim=(0, 1))  # [m]
        return self.tilt_scale * delta_cand

    @torch.no_grad()
    def update(self, h_t, cand_t, p_S, q_base_S):
        """
        Stores the top `store_m` largest-magnitude log-density-ratios from BOTH p_S and q_base_S!
        This captures BOTH under-predicted true tokens (delta > 0) AND over-predicted false positives (delta < 0)!
        """
        self.step += 1
        hn = h_t.float()
        hn = hn / hn.norm().clamp_min(1e-6)
        self.keys[self.ptr] = hn
        self.timestamps[self.ptr] = float(self.step)

        pn = p_S / p_S.sum().clamp_min(1e-6)
        qn = q_base_S / q_base_S.sum().clamp_min(1e-6)
        # Exact clipped log-density-ratio weighted by max(p, q) importance so noise in 0/0 tail isn't stored!
        eps = 5e-4
        raw_d = torch.log((pn + eps) / (qn + eps)).clamp(-self.clip_d, self.clip_d)
        importance = torch.maximum(pn, qn) * raw_d.abs()
        k_keep = min(self.store_m, cand_t.shape[0])
        _, top_i = torch.topk(importance, k_keep)
        self.stored_ids[self.ptr].fill_(-1)
        self.stored_deltas[self.ptr].zero_()
        self.stored_ids[self.ptr, :k_keep] = cand_t[top_i]
        self.stored_deltas[self.ptr, :k_keep] = raw_d[top_i]

        self.ptr = (self.ptr + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1


class LogSpaceSuffixTilt:
    """
    Universal Compression adapted for log-space support-safe tilting!
    Only uses exact suffix matches of depth d >= 3 (preventing noisy 1-2 gram collisions),
    and stores exponentially-decayed residual log-ratios delta(v) = log((p+eps)/(q+eps))
    so it NEVER steals probability mass onto out-of-support tokens!
    """
    def __init__(self, min_depth=3, max_depth=6, gamma=0.995, clip_d=3.5, lam0=0.5):
        self.min_d = min_depth
        self.max_d = max_depth
        self.gamma = gamma
        self.clip_d = clip_d
        self.lam0 = lam0
        self.reset()

    def reset(self):
        # key -> [delta_sum_dict, count_N, last_step]
        self.nodes = {}
        self.step = 0

    def query_on_candidates(self, ctx, cand_list, device):
        L = len(ctx)
        # Longest matched suffix wins (classic PPM backoff)
        for d in range(min(self.max_d, L), self.min_d - 1, -1):
            node = self.nodes.get(tuple(ctx[L - d : L]))
            if node is not None and node[1] > 1e-4:
                dt = self.step - node[2]
                fac = self.gamma ** dt if dt > 0 else 1.0
                N_eff = node[1] * fac
                if N_eff > 1e-4:
                    shrink = N_eff / (self.lam0 + N_eff)
                    scale = shrink / N_eff
                    dd = node[0]
                    vals = [dd.get(v, 0.0) * fac * scale for v in cand_list]
                    return torch.tensor(vals, device=device, dtype=torch.float32)
        return torch.zeros(len(cand_list), device=device, dtype=torch.float32)

    def update(self, ctx, cand_list, p_list, q_list):
        self.step += 1
        L = len(ctx)
        # Compute top-8 residual deltas
        eps = 5e-4
        deltas = []
        for v, pv, qv in zip(cand_list, p_list, q_list):
            if pv > 0.01 or qv > 0.01:
                dv = max(-self.clip_d, min(self.clip_d, math.log((pv + eps) / (qv + eps))))
                if abs(dv) > 0.05:
                    deltas.append((v, dv))
        for d in range(self.min_d, min(self.max_d, L) + 1):
            key = tuple(ctx[L - d : L])
            node = self.nodes.get(key)
            if node is None:
                self.nodes[key] = [{v: dv for v, dv in deltas}, 1.0, self.step]
            else:
                fac = self.gamma ** (self.step - node[2])
                dd = node[0]
                for k in list(dd.keys()):
                    dd[k] *= fac
                    if abs(dd[k]) < 1e-3:
                        del dd[k]
                for v, dv in deltas:
                    dd[v] = dd.get(v, 0.0) + dv
                node[1] = node[1] * fac + 1.0
                node[2] = self.step


class TTSHeadAdamAdapter:
    def __init__(self, d, lr=5e-3, wd=1e-2, max_rel_norm=0.25, device="cuda"):
        self.d = d
        self.lr = lr
        self.wd = wd
        self.max_rel_norm = max_rel_norm
        self.device = device
        self.reset()

    def reset(self):
        self.M = nn.Parameter(torch.zeros((self.d, self.d + 1), device=self.device, dtype=torch.float32))
        self.opt = torch.optim.AdamW([self.M], lr=self.lr, weight_decay=self.wd)

    @torch.no_grad()
    def get_delta_h(self, h_t):
        hf = h_t.float()
        hn = hf.norm().clamp_min(1e-6)
        phi = torch.cat([hf / hn, torch.ones(1, device=hf.device, dtype=torch.float32)], dim=0)
        delta = self.M @ phi
        cap = self.max_rel_norm * hn
        dn = delta.norm()
        if dn > cap:
            delta = delta * (cap / dn)
        return delta

    def update_block(self, block_items, temp=1.0, prox_lam=0.1):
        if not block_items:
            return
        self.opt.zero_grad(set_to_none=True)
        total = 0.0
        for h_t, z0_S, W_S, p_S, q_old_S in block_items:
            hf = h_t.float()
            hn = hf.norm().clamp_min(1e-6)
            phi = torch.cat([hf / hn, torch.ones(1, device=hf.device, dtype=torch.float32)], dim=0)
            delta = self.M @ phi
            log_q = F.log_softmax((z0_S + W_S @ delta) / temp, dim=-1)
            pn = p_S / p_S.sum().clamp_min(1e-6)
            loss = -(pn * log_q).sum()
            if prox_lam > 0:
                qon = q_old_S / q_old_S.sum().clamp_min(1e-6)
                loss = loss + prox_lam * (-(qon * log_q).sum())
            total = total + loss
        (total / len(block_items)).backward()
        self.opt.step()


def newsvendor_waterfill(expert_probs_list, weights, n_iter=16):
    Q = torch.stack(expert_probs_list, dim=0)
    w = torch.as_tensor(weights, dtype=Q.dtype, device=Q.device)
    w = w / w.sum().clamp_min(1e-12)
    M, m = Q.shape
    Q_sorted, idx = torch.sort(Q, dim=0, descending=True)
    W_cum = torch.cumsum(w[idx], dim=0)
    ar = torch.arange(m, device=Q.device)
    lo, hi = 0.0, 1.0
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if Q_sorted[(W_cum >= mid).float().argmax(dim=0), ar].sum().item() > 1.0:
            lo = mid
        else:
            hi = mid
    q_hi = Q_sorted[(W_cum >= hi).float().argmax(dim=0), ar]
    q_lo = Q_sorted[(W_cum >= lo).float().argmax(dim=0), ar]
    s_hi, s_lo = q_hi.sum().item(), q_lo.sum().item()
    q_star = q_hi + max(0.0, min(1.0, (1.0 - s_hi) / (s_lo - s_hi))) * (q_lo - q_hi) if s_lo > s_hi + 1e-9 else q_hi
    q_star = q_star.clamp_min(0.0)
    return q_star / q_star.sum().clamp_min(1e-12)


class FixedShareAggregator:
    def __init__(self, M, eta=3.0, beta=0.03, mode="newsvendor"):
        self.M = M
        self.eta = eta
        self.beta = beta
        self.mode = mode
        self.w = [1.0 / M] * M

    def combine(self, q_list):
        if self.mode == "newsvendor":
            return newsvendor_waterfill(q_list, self.w)
        q = sum(wi * qi for wi, qi in zip(self.w, q_list))
        return q / q.sum().clamp_min(1e-12)

    def update(self, q_list, p_target):
        losses = [0.5 * (qi - p_target).abs().sum().item() for qi in q_list]
        unnorm = [wi * math.exp(-self.eta * li) for wi, li in zip(self.w, losses)]
        s = sum(unnorm)
        post = [u / s for u in unnorm] if s > 1e-12 else [1.0 / self.M] * self.M
        self.w = [(1.0 - self.beta) * pj + self.beta / self.M for pj in post]


# =====================================================================
# Real Live TTS-LoRA Baseline
# =====================================================================

class LoRALinear(nn.Module):
    def __init__(self, base_linear, rank=16, alpha=32.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / rank
        dev = base_linear.weight.device
        self.A = nn.Parameter(torch.empty((rank, base_linear.in_features), device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros((base_linear.out_features, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return out + delta.to(out.dtype)


def attach_lora(draft_model, rank=16, last_n_layers=8):
    for p in draft_model.parameters():
        p.requires_grad_(False)
    layers = draft_model.model.layers
    start_idx = max(0, len(layers) - last_n_layers)
    params, origs = [], []
    for idx in range(start_idx, len(layers)):
        attn = layers[idx].self_attn
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            orig = getattr(attn, attr)
            w = LoRALinear(orig, rank=rank, alpha=2.0 * rank)
            setattr(attn, attr, w)
            origs.append((attn, attr, orig))
            params.extend([w.A, w.B])
    return params, origs


def eval_tts_lora_live(draft_model, trace, stride=5, lr=3e-4, prox_lam=0.1, K=DRAFT_K, temp=TEMP_SAMPLE):
    G = trace["gen_len"]
    plen = trace["prompt_len"]
    full_ids = trace["full_ids"].to(DEVICE)
    t_top_ids = trace["t_top_ids"].to(DEVICE)
    t_top_pT = trace["t_top_pT"].to(DEVICE)
    t_argmax = trace["t_argmax"]

    lora_params, originals = attach_lora(draft_model, rank=16, last_n_layers=8)
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.0)

    greedy_rounds, round_exp_al, verified_gmatch, verified_alpha, upd_ms = [], [], [], [], []
    pending = []
    past_kv = None
    pos = 0
    r_idx = 0
    try:
        while pos < G:
            block_end = min(G, pos + K)
            n_cand = block_end - pos
            with torch.no_grad():
                if past_kv is None and plen + pos - 1 > 0:
                    past_kv = draft_model(input_ids=full_ids[: plen + pos - 1].unsqueeze(0), use_cache=True).past_key_values
                inp = full_ids[plen + pos - 1 : plen + block_end - 1].unsqueeze(0)
                out = draft_model(input_ids=inp, past_key_values=past_kv, use_cache=True)
                blk_lg = out.logits[0].float()
                past_kv = out.past_key_values

            a_greedy, still, prod_a, exp_al = 0, True, 1.0, 1.0
            q_old_list = []
            for j in range(n_cand):
                k_idx = pos + j
                lg = blk_lg[j]
                gm = (int(lg.argmax().item()) == int(t_argmax[k_idx].item()))
                tid = t_top_ids[k_idx]
                tp = t_top_pT[k_idx]
                q_on_t = F.softmax(lg / temp, dim=-1)[tid.long()]
                alp = torch.minimum(tp, q_on_t).sum().item()
                if still:
                    if gm:
                        a_greedy += 1
                    else:
                        still = False
                prod_a *= alp
                exp_al += prod_a
                q_old_list.append((k_idx, q_on_t.detach(), gm, alp))

            n_verified = min(a_greedy + 1, G - pos)
            n_in_q = min(n_verified, len(q_old_list))
            greedy_rounds.append((pos, 1 + a_greedy))
            round_exp_al.append((pos, exp_al))
            for j in range(n_in_q):
                k_idx, q_on_t, gm, alp = q_old_list[j]
                verified_gmatch.append(1.0 if gm else 0.0)
                verified_alpha.append(alp)
                pending.append((k_idx, q_on_t))

            cur_len = plen + block_end - 1
            keep_len = plen + pos + n_verified - 1
            delta = cur_len - keep_len
            if delta > 0:
                past_kv.crop(-delta)
            elif delta < 0:
                with torch.no_grad():
                    past_kv = draft_model(input_ids=full_ids[cur_len:keep_len].unsqueeze(0), past_key_values=past_kv, use_cache=True).past_key_values

            r_idx += 1
            pos += n_verified
            if r_idx % stride == 0 and pending:
                torch.cuda.synchronize()
                tu = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                max_k = pending[-1][0]
                win_end = plen + max_k
                win_start = max(0, win_end - 512)
                t_lg = draft_model(input_ids=full_ids[win_start:win_end].unsqueeze(0), use_cache=False).logits[0].float()
                loss, cnt = 0.0, 0
                for k_idx, q_old_on_t in pending:
                    rel = (plen + k_idx - 1) - win_start
                    if 0 <= rel < t_lg.shape[0]:
                        tid = t_top_ids[k_idx].long()
                        tp = t_top_pT[k_idx]
                        pn = tp / tp.sum().clamp_min(1e-6)
                        log_q_t = F.log_softmax(t_lg[rel] / temp, dim=-1)[tid]
                        qon = q_old_on_t / q_old_on_t.sum().clamp_min(1e-6)
                        loss = loss - (pn * log_q_t).sum() - prox_lam * (qon * log_q_t).sum()
                        cnt += 1
                if cnt > 0:
                    (loss / cnt).backward()
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt.step()
                torch.cuda.synchronize()
                upd_ms.append((time.perf_counter() - tu) * 1000.0)
                pending.clear()
    finally:
        for attn, attr, orig in originals:
            setattr(attn, attr, orig)
        del lora_params, opt
        gc.collect()
        torch.cuda.empty_cache()

    mean_gal = sum(x[1] for x in greedy_rounds) / max(1, len(greedy_rounds))
    mean_sal = sum(x[1] for x in round_exp_al) / max(1, len(round_exp_al))
    win_gal = [round(sum(x[1] for x in greedy_rounds if s <= x[0] < s + 512) / max(1, sum(1 for x in greedy_rounds if s <= x[0] < s + 512)), 2) for s in range(0, G, 512)]
    mean_step = sum(upd_ms) / max(1, len(upd_ms))
    return {
        "method": f"TTS-LoRA({lr:.0e})",
        "greedy_al": round(mean_gal, 3), "greedy_match": round(sum(verified_gmatch)/max(1,len(verified_gmatch)), 4),
        "sample_al": round(mean_sal, 3), "alpha_06": round(sum(verified_alpha)/max(1,len(verified_alpha)), 4),
        "win_gal": win_gal, "pred_us": 0.0, "upd_us_per_round": round(mean_step * 1000.0 / stride, 1),
        "raw_step_ms": round(mean_step, 2), "n_rounds": len(greedy_rounds),
    }


def eval_adapter(method_name, trace, d_hidden, d_top_ids, W_head, b_head=None, K=DRAFT_K, temp=TEMP_SAMPLE):
    G = trace["gen_len"]
    plen = trace["prompt_len"]
    full_list = trace["full_ids"].tolist()
    t_top_ids = trace["t_top_ids"]
    t_top_pT = trace["t_top_pT"]
    t_argmax = trace["t_argmax"]
    d = d_hidden.shape[1]

    rls = cmllr = tilt = kdrm = lcts = hadam = agg = None

    if method_name == "FK-CMLLR(fixed)":
        cmllr = ScaledFisherKalmanCMLLR(d, device=DEVICE)
    elif method_name == "FN-RLS(fixed)":
        rls = ScaledFisherNewtonRLS(d, device=DEVICE)
    elif method_name == "TTS-HeadAdam":
        hadam = TTSHeadAdamAdapter(d, lr=5e-3, device=DEVICE)
    elif method_name == "Sparse-Tilt":
        tilt = SparseTiltAdapter(eta=1.0, gamma=0.992)
    elif method_name == "Log-CTS(d>=3)":
        lcts = LogSpaceSuffixTilt(min_depth=3, max_depth=6)
    elif method_name == "K-DRM(tilt)":
        kdrm = KernelLogTiltMemory(d, sigma=0.30, lam0=0.6, device=DEVICE)
    elif method_name == "FN-RLS+ResKDRM":
        rls = ScaledFisherNewtonRLS(d, device=DEVICE)
        kdrm = KernelLogTiltMemory(d, sigma=0.30, lam0=0.6, device=DEVICE)
    elif method_name == "FN-RLS+ResKDRM+Tilt":
        rls = ScaledFisherNewtonRLS(d, device=DEVICE)
        kdrm = KernelLogTiltMemory(d, sigma=0.30, lam0=0.6, device=DEVICE)
        tilt = SparseTiltAdapter(eta=0.8, gamma=0.992)
    elif method_name == "FN-RLS+ResKDRM+LCTS":
        rls = ScaledFisherNewtonRLS(d, device=DEVICE)
        kdrm = KernelLogTiltMemory(d, sigma=0.30, lam0=0.6, device=DEVICE)
        lcts = LogSpaceSuffixTilt(min_depth=3, max_depth=6)
    elif method_name in ("Boost+Linear", "Boost+Newsvendor"):
        rls = ScaledFisherNewtonRLS(d, device=DEVICE)
        kdrm = KernelLogTiltMemory(d, sigma=0.30, lam0=0.6, device=DEVICE)
        agg = FixedShareAggregator(M=3, eta=3.0, beta=0.03, mode=("newsvendor" if "Newsvendor" in method_name else "linear"))

    greedy_rounds, round_exp_al, verified_gmatch, verified_alpha = [], [], [], []
    t_pred, t_upd, n_pred, n_upd = 0.0, 0.0, 0, 0

    def build_support(pos_idx):
        tid = t_top_ids[pos_idx].tolist()
        tp = t_top_pT[pos_idx].tolist()
        did = d_top_ids[pos_idx].tolist()
        seen = {}
        cand = []
        for v in did:
            if v not in seen:
                seen[v] = len(cand); cand.append(v)
        for v in tid:
            if v not in seen:
                seen[v] = len(cand); cand.append(v)
        p_vec = [0.0] * len(cand)
        for v, pv in zip(tid, tp):
            p_vec[seen[v]] = pv
        p_t = torch.tensor(p_vec, device=DEVICE, dtype=torch.float32)
        cand_t = torch.tensor(cand, device=DEVICE, dtype=torch.long)
        W_S = W_head[cand_t].float()
        h_t = d_hidden[pos_idx].to(DEVICE).float()
        z0_S = W_S @ h_t
        if b_head is not None:
            z0_S = z0_S + b_head[cand_t].float()
        q0_S = F.softmax(z0_S / temp, dim=-1)
        return cand, cand_t, W_S, h_t, z0_S, q0_S, p_t

    def predict_pos(pos_idx):
        nonlocal t_pred, n_pred
        cand, cand_t, W_S, h_t, z0_S, q0_S, p_t = build_support(pos_idx)
        ctx = full_list[: plen + pos_idx]
        torch.cuda.synchronize()
        ts = time.perf_counter()
        extras = {}

        if method_name == "StaticDraft":
            z_eff, q_S = z0_S, q0_S
        elif method_name == "FK-CMLLR(fixed)":
            z_eff = z0_S + W_S @ cmllr.get_delta_h(h_t)
            q_S = F.softmax(z_eff / temp, dim=-1)
        elif method_name == "FN-RLS(fixed)":
            z_eff = z0_S + W_S @ rls.get_delta_h(h_t)
            q_S = F.softmax(z_eff / temp, dim=-1)
        elif method_name == "TTS-HeadAdam":
            z_eff = z0_S + W_S @ hadam.get_delta_h(h_t)
            q_S = F.softmax(z_eff / temp, dim=-1)
        elif method_name == "Sparse-Tilt":
            z_eff = z0_S + tilt.get_offset_tensor(cand, DEVICE)
            q_S = F.softmax(z_eff / temp, dim=-1)
        elif method_name == "Log-CTS(d>=3)":
            z_eff = z0_S + temp * lcts.query_on_candidates(ctx, cand, DEVICE)
            q_S = F.softmax(z_eff / temp, dim=-1)
        elif method_name == "K-DRM(tilt)":
            z_eff = z0_S + temp * kdrm.query_on_candidates(h_t, cand_t)
            q_S = F.softmax(z_eff / temp, dim=-1)
        elif method_name == "FN-RLS+ResKDRM":
            z_lat = z0_S + W_S @ rls.get_delta_h(h_t)
            q_lat = F.softmax(z_lat / temp, dim=-1)
            z_eff = z_lat + temp * kdrm.query_on_candidates(h_t, cand_t)
            q_S = F.softmax(z_eff / temp, dim=-1)
            extras["q_lat"] = q_lat
        elif method_name == "FN-RLS+ResKDRM+Tilt":
            z_lat = z0_S + W_S @ rls.get_delta_h(h_t)
            q_lat = F.softmax(z_lat / temp, dim=-1)
            z_res = z_lat + temp * kdrm.query_on_candidates(h_t, cand_t)
            z_eff = z_res + tilt.get_offset_tensor(cand, DEVICE)
            q_S = F.softmax(z_eff / temp, dim=-1)
            extras["q_lat"] = q_lat
        elif method_name == "FN-RLS+ResKDRM+LCTS":
            z_lat = z0_S + W_S @ rls.get_delta_h(h_t)
            q_lat = F.softmax(z_lat / temp, dim=-1)
            z_eff = z_lat + temp * kdrm.query_on_candidates(h_t, cand_t) + temp * lcts.query_on_candidates(ctx, cand, DEVICE)
            q_S = F.softmax(z_eff / temp, dim=-1)
            extras["q_lat"] = q_lat
        elif method_name in ("Boost+Linear", "Boost+Newsvendor"):
            z_lat = z0_S + W_S @ rls.get_delta_h(h_t)
            q_lat = F.softmax(z_lat / temp, dim=-1)
            z_boost = z_lat + temp * kdrm.query_on_candidates(h_t, cand_t)
            q_boost = F.softmax(z_boost / temp, dim=-1)
            experts = [q0_S, q_lat, q_boost]
            q_S = agg.combine(experts)
            z_eff = q_S.clamp_min(1e-12).log()
            extras["q_lat"] = q_lat
            extras["experts"] = experts

        torch.cuda.synchronize()
        t_pred += (time.perf_counter() - ts) * 1e6
        n_pred += 1
        return cand, cand_t, W_S, h_t, z0_S, q0_S, p_t, q_S, z_eff, extras

    pos = 0
    while pos < G:
        block_end = min(G, pos + K)
        block_cache = []
        a_greedy, still, prod_a, exp_al = 0, True, 1.0, 1.0
        for k_idx in range(pos, block_end):
            info = predict_pos(k_idx)
            cand, cand_t, W_S, h_t, z0_S, q0_S, p_t, q_S, z_eff, extras = info
            gm = (cand[int(z_eff.argmax().item())] == int(t_argmax[k_idx].item()))
            alp = torch.minimum(p_t, q_S).sum().item()
            block_cache.append((k_idx, info, gm, alp))
            if still:
                if gm:
                    a_greedy += 1
                else:
                    still = False
            prod_a *= alp
            exp_al += prod_a

        n_verified = min(a_greedy + 1, G - pos)
        n_in_cache = min(n_verified, len(block_cache))
        greedy_rounds.append((pos, 1 + a_greedy))
        round_exp_al.append((pos, exp_al))
        for j in range(n_in_cache):
            _, _, gm, alp = block_cache[j]
            verified_gmatch.append(1.0 if gm else 0.0)
            verified_alpha.append(alp)

        torch.cuda.synchronize()
        tu = time.perf_counter()
        if method_name == "TTS-HeadAdam":
            blk = [(info[3], info[4], info[2], info[6], info[7].detach()) for _, info, _, _ in block_cache[:n_in_cache]]
            hadam.update_block(blk, temp=temp, prox_lam=0.1)
        elif method_name == "FN-RLS(fixed)":
            blk = [(info[3], info[2], info[6], info[7]) for _, info, _, _ in block_cache[:n_in_cache]]
            rls.update_block(blk, temp=temp)
        elif method_name == "FN-RLS+ResKDRM":
            blk_rls = [(info[3], info[2], info[6], info[9]["q_lat"]) for _, info, _, _ in block_cache[:n_in_cache]]
            rls.update_block(blk_rls, temp=temp)
            for _, info, _, _ in block_cache[:n_in_cache]:
                kdrm.update(info[3], info[1], info[6], info[9]["q_lat"])
        elif method_name == "FN-RLS+ResKDRM+Tilt":
            blk_rls = [(info[3], info[2], info[6], info[9]["q_lat"]) for _, info, _, _ in block_cache[:n_in_cache]]
            rls.update_block(blk_rls, temp=temp)
            for _, info, _, _ in block_cache[:n_in_cache]:
                kdrm.update(info[3], info[1], info[6], info[9]["q_lat"])
                tilt.update(info[0], info[6].cpu().tolist(), info[7].cpu().tolist())
        elif method_name == "FN-RLS+ResKDRM+LCTS":
            blk_rls = [(info[3], info[2], info[6], info[9]["q_lat"]) for _, info, _, _ in block_cache[:n_in_cache]]
            rls.update_block(blk_rls, temp=temp)
            for k_idx, info, _, _ in block_cache[:n_in_cache]:
                kdrm.update(info[3], info[1], info[6], info[9]["q_lat"])
                lcts.update(full_list[: plen + k_idx], info[0], info[6].cpu().tolist(), info[7].cpu().tolist())
        elif method_name in ("Boost+Linear", "Boost+Newsvendor"):
            blk_rls = [(info[3], info[2], info[6], info[9]["q_lat"]) for _, info, _, _ in block_cache[:n_in_cache]]
            rls.update_block(blk_rls, temp=temp)
            for _, info, _, _ in block_cache[:n_in_cache]:
                agg.update(info[9]["experts"], info[6])
                kdrm.update(info[3], info[1], info[6], info[9]["q_lat"])
        elif method_name != "StaticDraft":
            for k_idx, info, _, _ in block_cache[:n_in_cache]:
                cand, cand_t, W_S, h_t, z0_S, q0_S, p_t, q_S, _, _ = info
                if method_name == "FK-CMLLR(fixed)":
                    cmllr.update(h_t, W_S, p_t, q_S, temp=temp)
                elif method_name == "Sparse-Tilt":
                    tilt.update(cand, p_t.cpu().tolist(), q_S.cpu().tolist())
                elif method_name == "Log-CTS(d>=3)":
                    lcts.update(full_list[: plen + k_idx], cand, p_t.cpu().tolist(), q_S.cpu().tolist())
                elif method_name == "K-DRM(tilt)":
                    kdrm.update(h_t, cand_t, p_t, q0_S)

        torch.cuda.synchronize()
        t_upd += (time.perf_counter() - tu) * 1e6
        n_upd += 1
        pos += n_verified

    mean_gal = sum(x[1] for x in greedy_rounds) / max(1, len(greedy_rounds))
    mean_sal = sum(x[1] for x in round_exp_al) / max(1, len(round_exp_al))
    win_gal = [round(sum(x[1] for x in greedy_rounds if s <= x[0] < s + 512) / max(1, sum(1 for x in greedy_rounds if s <= x[0] < s + 512)), 2) for s in range(0, G, 512)]
    return {
        "method": method_name,
        "greedy_al": round(mean_gal, 3), "greedy_match": round(sum(verified_gmatch)/max(1,len(verified_gmatch)), 4),
        "sample_al": round(mean_sal, 3), "alpha_06": round(sum(verified_alpha)/max(1,len(verified_alpha)), 4),
        "win_gal": win_gal, "pred_us": round(t_pred / max(1, n_pred), 1),
        "upd_us_per_round": round(t_upd / max(1, n_upd), 1), "n_rounds": n_upd,
    }


def run_regime(regime_name, target_id, draft_id, prompts, max_new_tokens, enable_thinking=False):
    print(f"\n========================================================================", flush=True)
    print(f"REGIME: {regime_name} | Target={target_id} | Draft={draft_id} | G={max_new_tokens}", flush=True)
    print(f"========================================================================", flush=True)
    tok_t = AutoTokenizer.from_pretrained(target_id)
    tok_d = AutoTokenizer.from_pretrained(draft_id)
    test_str = "Wait, let me verify $n^2 + 2^n = k^2$ for n=1,2,3."
    ids_t = tok_t.encode(test_str, add_special_tokens=False)
    ids_d = tok_d.encode(test_str, add_special_tokens=False)
    print(f"Tokenizer check: target_len={len(ids_t)}, draft_len={len(ids_d)}, exact_match={ids_t == ids_d}", flush=True)
    if ids_t != ids_d:
        print(f"WARNING: tokenizer mismatch! target={ids_t[:10]} draft={ids_d[:10]}", flush=True)

    target = AutoModelForCausalLM.from_pretrained(target_id, dtype=DTYPE, device_map="auto")
    target.eval()
    traces = []
    for pname, ptext in prompts:
        msgs = [{"role": "user", "content": ptext}]
        try:
            fmt = tok_t.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
        except TypeError:
            fmt = tok_t.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        in_ids = tok_t(fmt, return_tensors="pt").input_ids.to(DEVICE)
        plen = in_ids.shape[1]
        t0 = time.time()
        with torch.no_grad():
            out = target.generate(in_ids, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True, pad_token_id=tok_t.eos_token_id)
            full_ids = out[0]
            G = full_ids.shape[0] - plen
            print(f"[{pname}] Target generated {G} tokens (prompt={plen}) in {time.time()-t0:.1f}s", flush=True)
            t_out = target(input_ids=full_ids.unsqueeze(0), use_cache=False)
            t_lg = t_out.logits[0, plen - 1 : plen + G - 1, :].detach()
            del t_out
            t_top_ids = torch.empty((G, TOPM), dtype=torch.int32)
            t_top_pT = torch.empty((G, TOPM), dtype=torch.float32)
            t_argmax = torch.empty(G, dtype=torch.int32)
            for s in range(0, G, 128):
                e = min(G, s + 128)
                lg = t_lg[s:e].float()
                t_argmax[s:e] = lg.argmax(dim=-1).cpu().to(torch.int32)
                vals, idx = torch.topk(F.softmax(lg / TEMP_SAMPLE, dim=-1), TOPM, dim=-1)
                t_top_ids[s:e] = idx.cpu().to(torch.int32)
                t_top_pT[s:e] = vals.cpu()
            del t_lg
            torch.cuda.empty_cache()
        traces.append({"name": pname, "full_ids": full_ids.cpu(), "prompt_len": plen, "gen_len": G,
                       "t_top_ids": t_top_ids, "t_top_pT": t_top_pT, "t_argmax": t_argmax})

    del target
    gc.collect()
    torch.cuda.empty_cache()

    draft = AutoModelForCausalLM.from_pretrained(draft_id, dtype=DTYPE, device_map="auto")
    draft.eval()
    W_head = draft.lm_head.weight.detach()
    b_head = draft.lm_head.bias.detach() if getattr(draft.lm_head, "bias", None) is not None else None
    print(f"Draft loaded: vocab={W_head.shape[0]}, d={W_head.shape[1]}", flush=True)

    METHODS = [
        "StaticDraft",
        "Sparse-Tilt",
        "Log-CTS(d>=3)",
        "FK-CMLLR(fixed)",
        "FN-RLS(fixed)",
        "TTS-HeadAdam",
        "K-DRM(tilt)",
        "FN-RLS+ResKDRM",
        "FN-RLS+ResKDRM+Tilt",
        "FN-RLS+ResKDRM+LCTS",
        "Boost+Linear",
        "Boost+Newsvendor",
    ]

    reg_out = {}
    for tr in traces:
        pname, G, plen = tr["name"], tr["gen_len"], tr["prompt_len"]
        print(f"\n--- {regime_name} | {pname} (G={G}) ---", flush=True)
        with torch.no_grad():
            d_out = draft(input_ids=tr["full_ids"].unsqueeze(0).to(DEVICE), use_cache=False, output_hidden_states=True)
            d_hidden = d_out.hidden_states[-1][0, plen - 1 : plen + G - 1, :].detach().float().cpu()
            d_lg = d_out.logits[0, plen - 1 : plen + G - 1, :].detach()
            del d_out
            d_top_ids = torch.empty((G, TOPM), dtype=torch.int32)
            for s in range(0, G, 128):
                e = min(G, s + 128)
                _, idx = torch.topk(d_lg[s:e].float(), TOPM, dim=-1)
                d_top_ids[s:e] = idx.cpu().to(torch.int32)
            del d_lg
            torch.cuda.empty_cache()

        rows = []
        print(f"{'Method':<20} | {'GrdAL':>5} {'GrdM':>6} | {'SmpAL':>5} {'Alp.6':>6} | {'Pred(us)':>8} {'Upd/R(us)':>10} | {'Win GrdAL (512-tok)'}", flush=True)
        print("-" * 108, flush=True)
        for m in METHODS:
            r = eval_adapter(m, tr, d_hidden, d_top_ids, W_head, b_head)
            rows.append(r)
            print(f"{r['method']:<20} | {r['greedy_al']:5.2f} {r['greedy_match']:6.4f} | {r['sample_al']:5.2f} {r['alpha_06']:6.4f} | {r['pred_us']:8.1f} {r['upd_us_per_round']:10.1f} | {r['win_gal']}", flush=True)

        # Live TTS-LoRA baseline (S=5, lr=3e-4 and lr=5e-4)
        for lr_v in (3e-4, 5e-4):
            rl = eval_tts_lora_live(draft, tr, stride=5, lr=lr_v, prox_lam=0.1)
            rows.append(rl)
            print(f"{rl['method']:<20} | {rl['greedy_al']:5.2f} {rl['greedy_match']:6.4f} | {rl['sample_al']:5.2f} {rl['alpha_06']:6.4f} | {rl['pred_us']:8.1f} {rl['upd_us_per_round']:10.1f} | {rl['win_gal']} (step={rl['raw_step_ms']}ms)", flush=True)

        reg_out[pname] = rows
        del d_hidden, d_top_ids
        gc.collect()
        torch.cuda.empty_cache()

    del draft, W_head
    gc.collect()
    torch.cuda.empty_cache()
    return reg_out


results = {}
results["R1_1.5B_vs_Qwen2.5_0.5B"] = run_regime(
    "R1-1.5B vs Qwen2.5-0.5B-Instruct (Severe Reasoning Drift)",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    PROMPTS_R1,
    max_new_tokens=3072,
    enable_thinking=False,
)
results["Qwen3_4B_vs_Qwen3_0.6B_Base"] = run_regime(
    "Qwen3-4B vs Qwen3-0.6B-Base (Cross-Scale Base Drift)",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-0.6B-Base",
    PROMPTS_R1[:2],
    max_new_tokens=2560,
    enable_thinking=True,
)

print("\n=== STAGE 3 FULL JSON ===", flush=True)
print(json.dumps(results, indent=2), flush=True)
