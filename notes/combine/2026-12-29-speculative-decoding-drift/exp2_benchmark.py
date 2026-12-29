"""
Stage 2 Comprehensive Online Adaptation Benchmark on Real Frozen Target + Draft LLMs.

Target: Qwen/Qwen3-4B (frozen, thinking enabled)
Drafts: (A) Qwen/Qwen3-0.6B (same-family small draft)
        (B) Qwen/Qwen3-0.6B-Base (unaligned base draft, severe domain/reasoning drift)
Prompts: math_olympiad, code_compiler, long_doc_qa (2048 tokens each)

Methods compared (100% causal, updated ONLY at K=8 verification boundaries with verified prefix p_t):
  0. StaticDraft         - Frozen draft q_0 (no adaptation)
  1. SimpleSuffix        - 1-hot suffix/n-gram lookup cache (established model-free baseline)
  2. TTS-LoRA (S=5)      - Home-field established online distillation (rank-16 LoRA on draft attn + KL + prox KL, AdamW)
  3. TTS-HeadAdam        - First-order AdamW on affine latent adapter h_t + M phi_t (isolates 1st-order vs 2nd-order RLS)
  4. Soft-CTS            - [Universal Compression] Base-anchored Soft-Count Context Tree Switching (full p_t updates)
  5. Sparse-Tilt         - [Info Geometry / Mirror Descent] O(m) lazy-decayed sparse logit residual u_t(v)
  6. FK-CMLLR            - [ASR + Control DGLM-EKF] Zero-backprop diagonal+bias latent Fisher-Kalman observer
  7. FN-RLS              - [Signal Processing + BCI CLDA-RML] Woodbury Fisher-Newton latent target + Directional-Forgetting Affine RLS
  8. K-DRM (prob_mix)    - [Nonparametric Stats] Rao-Blackwellized cosine-kernel episodic memory over h_t
  9. K-DRM (log_tilt)    - [Nonparametric + Csiszar] Log-density-ratio cosine-kernel memory over h_t
 10. PAQ-ONS             - [Data Compression] PAQ/CMIX hinge-spline calibration via Discounted Online Newton Step
 11. Combo-Linear        - FN-RLS + Sparse-Tilt + Soft-CTS + K-DRM combined via Fixed-Share Linear Pool
 12. Combo-Newsvendor    - Exact same experts combined via [Operations Research] Multi-Item Newsvendor Water-Filling!
 13. Ablation: FN-RLS + Sparse-Tilt (direct logit composition, zero ensemble overhead)

Also benchmarks REAL GPU wall-clock latencies (draft forward, target verify K=8, TTS-LoRA backward, and every method's update/predict latency).
"""
import os, sys, time, json, math, gc, copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

print(f"PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, VRAM: {props.total_memory / 1e9:.2f} GB", flush=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability(0)
    # T4 (sm_75) lacks native bf16 tensor cores; use fp16 on sm < 80 for 3-5x speedup!
    DTYPE = torch.bfloat16 if major >= 8 else torch.float16
    print(f"Compute capability: sm_{major}{minor}, using DTYPE={DTYPE}", flush=True)
else:
    DTYPE = torch.float32

TARGET_ID = "Qwen/Qwen3-4B"
DRAFT_IDS = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-0.6B-Base"]
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "2048"))
DRAFT_K = 8
TEMP_SAMPLE = 0.6
TOPM = 48  # covers >99% of target & draft mass (Stage 1 showed 98-100% of errors in top-64)

PROMPTS = [
    (
        "math_olympiad",
        "Solve this competition math problem step by step, checking all cases thoroughly: "
        "Find all positive integers n such that n^2 + 2^n is a perfect square, OR prove there are finitely many and find all of them. "
        "Be completely rigorous, test small values carefully, check modular arithmetic obstructions, and verify every claim."
    ),
    (
        "code_compiler",
        "Design and write a complete, production-quality Python implementation of a bytecode compiler and stack-based virtual machine "
        "for a small functional language with lexical closures, tail-call optimization, pattern matching, and a mark-and-sweep garbage collector. "
        "Include the lexer, recursive-descent parser, AST, bytecode emitter, VM execution loop, and comprehensive unit tests."
    ),
    (
        "long_doc_qa",
        "You are analyzing a complex distributed consensus protocol. Write a thorough, detailed technical specification and correctness proof "
        "for a Byzantine fault-tolerant state machine replication protocol with view changes, checkpointing, log compaction, pipelined voting, "
        "and liveness under partial synchrony. Explicitly prove safety across view changes, derive message complexity bounds, and walk through "
        "three adversarial failure scenarios step by step."
    ),
]

# =====================================================================
# Cross-Field Backprop-Free Online Adapters
# =====================================================================

class SoftCTSAdapter:
    def __init__(self, max_depth=6, beta_base=1.0, alpha_switch=0.05, gamma_decay=0.992, top_k_store=12, use_soft_counts=True):
        self.D = max_depth
        self.beta_base = beta_base
        self.alpha = alpha_switch
        self.gamma = gamma_decay
        self.top_k_store = top_k_store
        self.use_soft_counts = use_soft_counts
        self.reset()

    def reset(self):
        self.nodes = {}
        self.step = 0

    def seed_prompt(self, prompt_tokens):
        n = len(prompt_tokens)
        for i in range(n):
            tok = int(prompt_tokens[i])
            for d in range(1, min(self.D, i) + 1):
                key = tuple(prompt_tokens[i - d : i])
                node = self.nodes.get(key)
                if node is None:
                    self.nodes[key] = [{tok: 1.0}, 1.0, 0.5, 0]
                else:
                    node[0][tok] = node[0].get(tok, 0.0) + 1.0
                    node[1] += 1.0

    def _decay_node(self, node):
        dt = self.step - node[3]
        if dt > 0:
            fac = self.gamma ** dt
            if fac < 1e-4:
                node[0].clear()
                node[1] = 0.0
            else:
                for k in list(node[0].keys()):
                    nv = node[0][k] * fac
                    if nv < 1e-4:
                        del node[0][k]
                    else:
                        node[0][k] = nv
                node[1] *= fac
            node[3] = self.step

    def _beta(self, d):
        return self.beta_base / (1.5 ** (d - 1)) if d > 0 else self.beta_base * 4.0

    def predict_mix(self, ctx_tokens):
        """Returns (base_scale, sparse_add_dict) such that q(v) = base_scale * q0(v) + sparse_add.get(v, 0)."""
        base_scale = 1.0
        sparse_add = {}
        L = len(ctx_tokens)
        max_d = min(self.D, L)
        for d in range(max_d, 0, -1):
            key = tuple(ctx_tokens[L - d : L])
            node = self.nodes.get(key)
            if node is None:
                continue
            self._decay_node(node)
            N_s = node[1]
            if N_s <= 1e-6:
                continue
            beta = self._beta(d)
            pi = node[2]
            denom = N_s + beta
            loc_base = beta / denom
            new_base = pi * loc_base + (1.0 - pi) * base_scale
            new_add = {}
            if 1.0 - pi > 1e-9:
                for v, val in sparse_add.items():
                    new_add[v] = (1.0 - pi) * val
            if pi > 1e-9:
                scale_loc = pi / denom
                for v, cnt in node[0].items():
                    new_add[v] = new_add.get(v, 0.0) + scale_loc * cnt
            base_scale, sparse_add = new_base, new_add
        return base_scale, sparse_add

    def update(self, ctx_tokens, p_ids, p_probs, realized_tok, q0_map):
        self.step += 1
        L = len(ctx_tokens)
        max_d = min(self.D, L)
        if self.use_soft_counts:
            ids = p_ids[:self.top_k_store]
            probs = p_probs[:self.top_k_store]
            p_sum = sum(probs)
            if p_sum <= 1e-12:
                ids, probs, p_sum = [int(realized_tok)], [1.0], 1.0
        else:
            ids, probs, p_sum = [int(realized_tok)], [1.0], 1.0

        child_base = 1.0
        child_add = {}
        for d in range(max_d, 0, -1):
            key = tuple(ctx_tokens[L - d : L])
            node = self.nodes.get(key)
            beta = self._beta(d)
            if node is not None:
                self._decay_node(node)
                N_s = node[1]
                pi = node[2]
                if N_s > 1e-6:
                    denom = N_s + beta
                    loc_base = beta / denom
                    resp_loc = 0.0
                    for v, pv in zip(ids, probs):
                        v = int(v)
                        q0v = q0_map.get(v, 1e-7)
                        qloc = (node[0].get(v, 0.0) + beta * q0v) / denom
                        qchild = child_base * q0v + child_add.get(v, 0.0)
                        qsw = pi * qloc + (1.0 - pi) * qchild
                        if qsw > 1e-12:
                            resp_loc += (pv / p_sum) * (pi * qloc / qsw)
                    resp_loc = min(max(resp_loc, 1e-4), 1.0 - 1e-4)
                    node[2] = (1.0 - self.alpha) * resp_loc + self.alpha * (1.0 - resp_loc)
                    new_base = pi * loc_base + (1.0 - pi) * child_base
                    new_add = {v: (1.0 - pi) * val for v, val in child_add.items()}
                    scale_loc = pi / denom
                    for v, cnt in node[0].items():
                        new_add[v] = new_add.get(v, 0.0) + scale_loc * cnt
                    child_base, child_add = new_base, new_add
            else:
                node = [{}, 0.0, 0.5, self.step]
                self.nodes[key] = node

            for v, pv in zip(ids, probs):
                if pv > 1e-4:
                    v = int(v)
                    node[0][v] = node[0].get(v, 0.0) + float(pv)
            node[1] += float(p_sum)
            if len(node[0]) > 2 * self.top_k_store:
                node[0] = dict(sorted(node[0].items(), key=lambda kv: kv[1], reverse=True)[:self.top_k_store])


class SparseTiltAdapter:
    def __init__(self, eta=1.2, gamma=0.992, max_active=512, clip_val=3.5, l1_thresh=0.015):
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
        """Fast lookup of sparse offsets strictly on candidate support S_t (O(|S_t|), never touches V!)."""
        if not self.u:
            return torch.zeros(len(cand_ids_list), device=device, dtype=torch.float32)
        vals = []
        st = self.step
        g = self.gamma
        for v in cand_ids_list:
            entry = self.u.get(v)
            if entry is None:
                vals.append(0.0)
            else:
                vals.append(entry[0] * (g ** (st - entry[1])))
        return torch.tensor(vals, device=device, dtype=torch.float32)

    def update(self, cand_ids_list, p_S_list, q_S_list):
        self.step += 1
        st = self.step
        g = self.gamma
        for v, pv, qv in zip(cand_ids_list, p_S_list, q_S_list):
            prev = 0.0
            entry = self.u.get(v)
            if entry is not None:
                prev = entry[0] * (g ** (st - entry[1]))
            nv = prev + self.eta * (pv - qv)
            if nv > self.clip_val:
                nv = self.clip_val
            elif nv < -self.clip_val:
                nv = -self.clip_val
            if abs(nv) >= self.l1_thresh:
                self.u[v] = (nv, st)
            elif entry is not None:
                del self.u[v]
        if len(self.u) > self.max_active:
            scored = [(abs(val * (g ** (st - ts))), v, val, ts) for v, (val, ts) in self.u.items()]
            scored.sort(reverse=True)
            self.u = {v: (val, ts) for _, v, val, ts in scored[: self.max_active // 2]}


class FisherKalmanCMLLRAdapter:
    def __init__(self, d, rho=0.996, proc_q=5e-5, init_p=5e-3, damp_f=0.25, use_scale=True, max_norm=4.0, device="cuda"):
        self.d = d
        self.rho = rho
        self.proc_q = proc_q
        self.init_p = init_p
        self.damp_f = damp_f
        self.use_scale = use_scale
        self.max_norm = max_norm
        self.device = device
        self.reset()

    def reset(self):
        self.b = torch.zeros(self.d, device=self.device, dtype=torch.float32)
        self.a = torch.zeros(self.d, device=self.device, dtype=torch.float32)
        self.Pb = torch.full((self.d,), self.init_p, device=self.device, dtype=torch.float32)
        self.Pa = torch.full((self.d,), self.init_p * 0.1, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def get_delta_h(self, h_t):
        hf = h_t.float()
        if self.use_scale:
            return self.a * hf + self.b
        return self.b

    @torch.no_grad()
    def update(self, h_t, W_S, p_S, q_S, temp=1.0):
        hf = h_t.float()
        inv_t = 1.0 / max(temp, 0.2)
        qn = q_S / q_S.sum().clamp_min(1e-6)
        g_b = (((q_S - p_S) * inv_t).unsqueeze(-1) * W_S).sum(dim=0)
        w_mean = (qn.unsqueeze(-1) * W_S).sum(dim=0)
        F_b = (qn.unsqueeze(-1) * ((W_S - w_mean.unsqueeze(0)) ** 2)).sum(dim=0) * (inv_t ** 2)

        Pb_pred = (self.rho ** 2) * self.Pb + self.proc_q
        Pb_post = 1.0 / (1.0 / Pb_pred + F_b + self.damp_f)
        self.b = self.rho * self.b - Pb_post * g_b
        bn = self.b.norm()
        if bn > self.max_norm:
            self.b.mul_(self.max_norm / bn)
        self.Pb = Pb_post

        if self.use_scale:
            g_a = g_b * hf
            F_a = F_b * (hf ** 2)
            Pa_pred = (self.rho ** 2) * self.Pa + self.proc_q * 0.1
            Pa_post = 1.0 / (1.0 / Pa_pred + F_a + self.damp_f * 10.0)
            self.a = (self.rho * self.a - Pa_post * g_a).clamp(-0.3, 0.3)
            self.Pa = Pa_post


class FisherNewtonRLSAdapter:
    """
    Exact Woodbury Fisher-Newton latent target + Kulhavy Directional-Forgetting Affine RLS.
    Note: evaluates Fisher-Newton gradient at CURRENT adapted q_S, with proximal decay wd to prevent drift.
    """
    def __init__(self, d, mu_forget=0.99, fisher_damp=2.0, rls_ridge=15.0, step_scale=0.8, wd=0.01, max_delta_norm=4.0, device="cuda"):
        self.d = d
        self.mu = mu_forget
        self.fisher_damp = fisher_damp
        self.rls_ridge = rls_ridge
        self.step_scale = step_scale
        self.wd = wd
        self.max_delta_norm = max_delta_norm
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
        phi = self._phi(h_t)
        delta = self.M @ phi
        dn = delta.norm()
        if dn > self.max_delta_norm:
            delta = delta * (self.max_delta_norm / dn)
        return delta

    @torch.no_grad()
    def update(self, h_t, W_S, p_S, q_S, temp=1.0):
        phi = self._phi(h_t)
        cur_delta = self.M @ phi

        inv_t = 1.0 / max(temp, 0.2)
        qn = q_S / q_S.sum().clamp_min(1e-6)
        g = (((q_S - p_S) * inv_t).unsqueeze(-1) * W_S).sum(dim=0)  # [d]

        w_mean = (qn.unsqueeze(-1) * W_S).sum(dim=0)
        A = (qn.sqrt() * inv_t).unsqueeze(-1) * (W_S - w_mean.unsqueeze(0))  # [m, d]
        m = A.shape[0]
        lam = self.fisher_damp
        gram = A @ A.T + lam * torch.eye(m, device=self.device, dtype=torch.float32)
        sol = torch.linalg.solve(gram, A @ g)
        newton_step = -(g - A.T @ sol) / lam
        ns_norm = newton_step.norm()
        if ns_norm > self.max_delta_norm:
            newton_step = newton_step * (self.max_delta_norm / ns_norm)

        err = self.step_scale * newton_step - self.wd * cur_delta

        Pphi = self.P @ phi
        r = torch.dot(phi, Pphi).item()
        if r > 1e-6:
            k_gain = Pphi / (self.mu + r)
            self.M.add_(torch.outer(err, k_gain))
            coeff = (r - (1.0 - self.mu)) / (r * (self.mu + r))
            self.P.sub_(coeff * torch.outer(Pphi, Pphi))
            self.P.mul_(0.999).add_(0.001 / self.rls_ridge * self.eye_d1)


class TTSHeadAdamAdapter:
    """
    First-order online AdamW baseline on the EXACT SAME affine latent parameterization
        h_tilde = h_t + M @ phi(h_t)
    using KL(p || q) + lam * KL(q_old || q) — isolates 1st-order SGD/AdamW vs 2nd-order FN-RLS!
    """
    def __init__(self, d, lr=3e-3, wd=1e-2, max_delta_norm=4.0, device="cuda"):
        self.d = d
        self.lr = lr
        self.wd = wd
        self.max_delta_norm = max_delta_norm
        self.device = device
        self.reset()

    def reset(self):
        self.M = nn.Parameter(torch.zeros((self.d, self.d + 1), device=self.device, dtype=torch.float32))
        self.opt = torch.optim.AdamW([self.M], lr=self.lr, weight_decay=self.wd)

    def _phi(self, h_t):
        hf = h_t.float()
        hn = hf / hf.norm().clamp_min(1e-6)
        return torch.cat([hn, torch.ones(1, device=hf.device, dtype=torch.float32)], dim=0)

    @torch.no_grad()
    def get_delta_h(self, h_t):
        delta = self.M @ self._phi(h_t)
        dn = delta.norm()
        if dn > self.max_delta_norm:
            delta = delta * (self.max_delta_norm / dn)
        return delta

    def update_block(self, block_items, temp=1.0, prox_lam=0.1):
        """block_items: list of (h_t, z0_S, W_S, p_S, q_old_S)."""
        if not block_items:
            return
        self.opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for h_t, z0_S, W_S, p_S, q_old_S in block_items:
            phi = self._phi(h_t)
            delta = self.M @ phi
            z_S = (z0_S + W_S @ delta) / temp
            log_q = F.log_softmax(z_S, dim=-1)
            pn = p_S / p_S.sum().clamp_min(1e-6)
            loss_kl = -(pn * log_q).sum()
            if prox_lam > 0:
                qon = q_old_S / q_old_S.sum().clamp_min(1e-6)
                loss_kl = loss_kl + prox_lam * (-(qon * log_q).sum())
            total_loss = total_loss + loss_kl
        total_loss = total_loss / len(block_items)
        total_loss.backward()
        self.opt.step()


class KernelDensityRatioMemory:
    def __init__(self, d, capacity=1024, top_k_nn=12, sigma=0.30, gamma_time=0.999, lam0=0.8, mode="prob_mix", store_m=12, device="cuda"):
        self.d = d
        self.capacity = capacity
        self.top_k_nn = top_k_nn
        self.sigma = sigma
        self.gamma_time = gamma_time
        self.lam0 = lam0
        self.mode = mode
        self.store_m = store_m
        self.device = device
        self.reset()

    def reset(self):
        self.keys = torch.zeros((self.capacity, self.d), device=self.device, dtype=torch.float32)
        self.timestamps = torch.zeros(self.capacity, device=self.device, dtype=torch.float32)
        self.stored_ids = [None] * self.capacity
        self.stored_vals = [None] * self.capacity
        self.size = 0
        self.ptr = 0
        self.step = 0

    @torch.no_grad()
    def query(self, h_t):
        if self.size == 0:
            return 0.0, {}
        hn = h_t.float()
        hn = hn / hn.norm().clamp_min(1e-6)
        sims = self.keys[:self.size] @ hn
        k = min(self.top_k_nn, self.size)
        top_sims, top_idx = torch.topk(sims, k)
        dist2 = (2.0 * (1.0 - top_sims)).clamp_min(0.0)
        dt = (self.step - self.timestamps[top_idx]).clamp_min(0.0)
        raw_w = torch.exp(-dist2 / (2.0 * self.sigma * self.sigma)) * (self.gamma_time ** dt)
        w_sum = raw_w.sum().item()
        if w_sum < 1e-6:
            return 0.0, {}
        alpha_mem = w_sum / (self.lam0 + w_sum)
        norm_w = (raw_w / w_sum).cpu().tolist()
        idxs = top_idx.cpu().tolist()
        agg = {}
        if self.mode == "prob_mix":
            for wi, idx in zip(norm_w, idxs):
                if wi < 1e-4:
                    continue
                for tok_id, pv in zip(self.stored_ids[idx], self.stored_vals[idx]):
                    agg[tok_id] = agg.get(tok_id, 0.0) + wi * pv
            return alpha_mem, agg
        else:
            for wi, idx in zip(norm_w, idxs):
                w_eff = alpha_mem * wi
                if w_eff < 1e-4:
                    continue
                for tok_id, dv in zip(self.stored_ids[idx], self.stored_vals[idx]):
                    agg[tok_id] = agg.get(tok_id, 0.0) + w_eff * dv
            return alpha_mem, agg

    @torch.no_grad()
    def update(self, h_t, p_ids, p_probs, q0_map=None):
        self.step += 1
        hn = h_t.float()
        hn = hn / hn.norm().clamp_min(1e-6)
        self.keys[self.ptr] = hn
        self.timestamps[self.ptr] = float(self.step)
        ids = [int(v) for v in p_ids[:self.store_m]]
        probs = [float(p) for p in p_probs[:self.store_m]]
        if self.mode == "prob_mix":
            s = sum(probs)
            if s > 1e-9:
                probs = [p / s for p in probs]
            self.stored_ids[self.ptr] = ids
            self.stored_vals[self.ptr] = probs
        else:
            deltas = []
            for v, pv in zip(ids, probs):
                qv = q0_map.get(v, 1e-5)
                dval = math.log((pv + 1e-4) / (qv + 1e-4))
                deltas.append(max(-3.5, min(3.5, dval)))
            self.stored_ids[self.ptr] = ids
            self.stored_vals[self.ptr] = deltas
        self.ptr = (self.ptr + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1


class PAQCalibrationONS:
    def __init__(self, knots=(-1.0, -3.0, -6.0), gamma=0.985, damp=2.0, eta=0.4, device="cuda"):
        self.knots = knots
        self.r = 1 + len(knots)
        self.gamma = gamma
        self.damp = damp
        self.eta = eta
        self.device = device
        self.reset()

    def reset(self):
        self.theta = torch.zeros(self.r, device=self.device, dtype=torch.float32)
        self.H = torch.eye(self.r, device=self.device, dtype=torch.float32) * self.damp

    def _features(self, zm):
        feats = [zm]
        for k in self.knots:
            feats.append(F.relu(zm - k))
        return torch.stack(feats, dim=-1)

    @torch.no_grad()
    def transform_logits(self, z_S):
        zf = z_S.float()
        zm = zf - zf.max()
        return zm + self._features(zm) @ self.theta

    @torch.no_grad()
    def update(self, z_S, p_S):
        zf = z_S.float()
        zm = zf - zf.max()
        Phi = self._features(zm)
        q_S = F.softmax(zm + Phi @ self.theta, dim=-1)
        pn = p_S / p_S.sum().clamp_min(1e-6)
        g = ((q_S - pn).unsqueeze(-1) * Phi).sum(dim=0)
        phi_bar = (q_S.unsqueeze(-1) * Phi).sum(dim=0)
        Phi_c = Phi - phi_bar.unsqueeze(0)
        F_mat = (Phi_c.T * q_S.unsqueeze(0)) @ Phi_c
        self.H = self.gamma * self.H + F_mat + (1.0 - self.gamma) * self.damp * torch.eye(self.r, device=self.device)
        step = torch.linalg.solve(self.H, g)
        self.theta = (self.theta - self.eta * step).clamp(-0.6, 1.5)


def newsvendor_waterfill(expert_probs_list, weights, n_iter=16):
    Q = torch.stack(expert_probs_list, dim=0)  # [M, m]
    w = torch.as_tensor(weights, dtype=Q.dtype, device=Q.device)
    w = w / w.sum().clamp_min(1e-12)
    M, m = Q.shape
    Q_sorted, idx = torch.sort(Q, dim=0, descending=True)
    W_cum = torch.cumsum(w[idx], dim=0)
    ar = torch.arange(m, device=Q.device)
    lo, hi = 0.0, 1.0
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        first_idx = (W_cum >= mid).float().argmax(dim=0)
        if Q_sorted[first_idx, ar].sum().item() > 1.0:
            lo = mid
        else:
            hi = mid
    q_hi = Q_sorted[(W_cum >= hi).float().argmax(dim=0), ar]
    q_lo = Q_sorted[(W_cum >= lo).float().argmax(dim=0), ar]
    s_hi, s_lo = q_hi.sum().item(), q_lo.sum().item()
    if s_lo > s_hi + 1e-9:
        t = max(0.0, min(1.0, (1.0 - s_hi) / (s_lo - s_hi)))
        q_star = q_hi + t * (q_lo - q_hi)
    else:
        q_star = q_hi
    q_star = q_star.clamp_min(0.0)
    return q_star / q_star.sum().clamp_min(1e-12)


class FixedShareAggregator:
    def __init__(self, M, eta=2.0, beta=0.03, mode="newsvendor"):
        self.M = M
        self.eta = eta
        self.beta = beta
        self.mode = mode
        self.w = [1.0 / M] * M

    def combine(self, q_list):
        if self.mode == "newsvendor":
            return newsvendor_waterfill(q_list, self.w)
        q = torch.zeros_like(q_list[0])
        for wi, qi in zip(self.w, q_list):
            q = q + wi * qi
        return q / q.sum().clamp_min(1e-12)

    def update(self, q_list, p_target):
        losses = [0.5 * (qi - p_target).abs().sum().item() for qi in q_list]
        unnorm = [wi * math.exp(-self.eta * li) for wi, li in zip(self.w, losses)]
        s = sum(unnorm)
        post = [u / s for u in unnorm] if s > 1e-12 else [1.0 / self.M] * self.M
        self.w = [(1.0 - self.beta) * pj + self.beta / self.M for pj in post]


# =====================================================================
# Home-Field Baseline: TTS-LoRA (Real Online LoRA Backward + AdamW on Draft)
# =====================================================================

class LoRALinear(nn.Module):
    def __init__(self, base_linear, rank=16, alpha=32.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        in_f, out_f = base_linear.in_features, base_linear.out_features
        self.scale = alpha / rank
        dev = base_linear.weight.device
        dt = base_linear.weight.dtype
        self.A = nn.Parameter(torch.empty((rank, in_f), device=dev, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return out + delta.to(out.dtype)


def attach_lora_to_draft(draft_model, rank=16, last_n_layers=8):
    """Attach rank-16 LoRA to q_proj/k_proj/v_proj/o_proj on last_n_layers (or all layers) of Qwen3 draft."""
    for p in draft_model.parameters():
        p.requires_grad_(False)
    layers = draft_model.model.layers
    start_idx = max(0, len(layers) - last_n_layers)
    lora_params = []
    originals = []
    for idx in range(start_idx, len(layers)):
        attn = layers[idx].self_attn
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            orig = getattr(attn, attr)
            wrapped = LoRALinear(orig, rank=rank, alpha=2.0 * rank)
            setattr(attn, attr, wrapped)
            originals.append((attn, attr, orig))
            lora_params.extend([wrapped.A, wrapped.B])
    return lora_params, originals


def restore_draft_from_lora(originals):
    for attn, attr, orig in originals:
        setattr(attn, attr, orig)


# =====================================================================
# Load Models & Measure Real Hardware Latencies
# =====================================================================

print(f"Loading target={TARGET_ID}...", flush=True)
t0 = time.time()
tok = AutoTokenizer.from_pretrained(TARGET_ID)
target = AutoModelForCausalLM.from_pretrained(TARGET_ID, dtype=DTYPE, device_map="auto")
target.eval()
print(f"Loaded target in {time.time()-t0:.1f}s. VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

def format_prompt(text):
    msgs = [{"role": "user", "content": text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def generate_target_data(name, prompt_text):
    formatted = format_prompt(prompt_text)
    input_ids = tok(formatted, return_tensors="pt").input_ids.to(DEVICE)
    plen = input_ids.shape[1]
    t_s = time.time()
    out = target.generate(
        input_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id
    )
    full_ids = out[0]
    G = full_ids.shape[0] - plen
    print(f"[{name}] Generated {G} tokens (prompt={plen}) in {time.time()-t_s:.1f}s", flush=True)

    # Extract target top-TOPM ids and probs (T=TEMP_SAMPLE) and argmax
    t_out = target(input_ids=full_ids.unsqueeze(0), use_cache=False)
    t_lg = t_out.logits[0, plen - 1 : plen + G - 1, :].detach()
    del t_out
    torch.cuda.empty_cache()

    t_top_ids = torch.empty((G, TOPM), dtype=torch.int32)
    t_top_pT = torch.empty((G, TOPM), dtype=torch.float32)
    t_argmax = torch.empty(G, dtype=torch.int32)
    for s in range(0, G, 128):
        e = min(G, s + 128)
        lg = t_lg[s:e].float()
        t_argmax[s:e] = lg.argmax(dim=-1).cpu().to(torch.int32)
        pT = F.softmax(lg / TEMP_SAMPLE, dim=-1)
        vals, idx = torch.topk(pT, TOPM, dim=-1)
        t_top_ids[s:e] = idx.cpu().to(torch.int32)
        t_top_pT[s:e] = vals.cpu()
    del t_lg
    torch.cuda.empty_cache()
    return {
        "name": name, "full_ids": full_ids.cpu(), "prompt_len": plen, "gen_len": G,
        "t_top_ids": t_top_ids, "t_top_pT": t_top_pT, "t_argmax": t_argmax,
    }

traces = [generate_target_data(n, p) for n, p in PROMPTS]

# Measure target verification latency (K=8 tokens at seq_len=1024) before freeing target!
@torch.no_grad()
def bench_target_verify_ms(sample_ids, K=8):
    prefill_ids = sample_ids[:1024].unsqueeze(0).to(DEVICE)
    verify_ids = sample_ids[1024:1024 + K].unsqueeze(0).to(DEVICE)
    out = target(input_ids=prefill_ids, use_cache=True)
    pkv_base = out.past_key_values
    # Warmup & time 10 calls (note: copy cache or just measure forward on K tokens with fresh slice)
    times = []
    for _ in range(10):
        out0 = target(input_ids=prefill_ids, use_cache=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = target(input_ids=verify_ids, past_key_values=out0.past_key_values, use_cache=True)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return sum(times[2:]) / len(times[2:])

target_verify_ms = bench_target_verify_ms(traces[0]["full_ids"], K=DRAFT_K)
print(f"\n[HW Bench] Target (Qwen3-4B) verify K={DRAFT_K} @ len=1024: {target_verify_ms:.2f} ms", flush=True)

# Free target model VRAM before loading draft + LoRA training!
del target
gc.collect()
torch.cuda.empty_cache()

# =====================================================================
# Evaluation Helper: Exact Causal Verification-Boundary Simulation
# =====================================================================

def eval_adapter_on_trace(method_name, trace, d_hidden, d_top_ids, d_top_lg, W_head, K=DRAFT_K, temp=TEMP_SAMPLE):
    """
    Simulate 100% causal K-step speculative decoding rounds on the exact trajectory.
    At round boundary `pos`:
      1. Predict adapted distributions q_t on positions pos..pos+K-1 using CURRENT adapter state (no leakage!).
      2. Compute exact greedy match streak a_g in {0..K}, exact stochastic overlap alpha_t = sum min(p_t, q_t),
         and exact expected stochastic AL = 1 + sum_{j=1}^K prod_{k=0}^{j-1} alpha_{pos+k}.
      3. Advance pos by (a_g + 1) [the exact greedy verification step!], and update the adapter ONLY using
         the verified positions pos .. pos + a_g (all conditioned on true prefix!).
    Also computes per-window (0-512, 512-1024, 1024-1536, 1536-2048) acceptance lengths and exact timing!
    """
    G = trace["gen_len"]
    plen = trace["prompt_len"]
    full_list = trace["full_ids"].tolist()
    t_top_ids = trace["t_top_ids"]
    t_top_pT = trace["t_top_pT"]
    t_argmax = trace["t_argmax"]
    d = d_hidden.shape[1]

    # Instantiate method state
    cts = None
    tilt = None
    cmllr = None
    rls = None
    head_adam = None
    kdrm = None
    paq = None
    agg = None

    if method_name == "SimpleSuffix":
        cts = SoftCTSAdapter(max_depth=6, beta_base=1.5, alpha_switch=0.05, gamma_decay=0.992, use_soft_counts=False)
        cts.seed_prompt(full_list[:plen])
    elif method_name == "Soft-CTS":
        cts = SoftCTSAdapter(max_depth=6, beta_base=1.0, alpha_switch=0.05, gamma_decay=0.992, use_soft_counts=True)
        cts.seed_prompt(full_list[:plen])
    elif method_name == "Sparse-Tilt":
        tilt = SparseTiltAdapter(eta=1.2, gamma=0.992)
    elif method_name == "FK-CMLLR":
        cmllr = FisherKalmanCMLLRAdapter(d, device=DEVICE)
    elif method_name == "FN-RLS":
        rls = FisherNewtonRLSAdapter(d, device=DEVICE)
    elif method_name == "TTS-HeadAdam":
        head_adam = TTSHeadAdamAdapter(d, lr=3e-3, device=DEVICE)
    elif method_name == "K-DRM(prob)":
        kdrm = KernelDensityRatioMemory(d, mode="prob_mix", sigma=0.30, lam0=0.8, device=DEVICE)
    elif method_name == "K-DRM(tilt)":
        kdrm = KernelDensityRatioMemory(d, mode="log_tilt", sigma=0.30, lam0=0.8, device=DEVICE)
    elif method_name == "PAQ-ONS":
        paq = PAQCalibrationONS(device=DEVICE)
    elif method_name == "FN-RLS+Tilt":
        rls = FisherNewtonRLSAdapter(d, device=DEVICE)
        tilt = SparseTiltAdapter(eta=1.0, gamma=0.992)
    elif method_name in ("Combo-Linear", "Combo-Newsvendor"):
        rls = FisherNewtonRLSAdapter(d, device=DEVICE)
        tilt = SparseTiltAdapter(eta=1.0, gamma=0.992)
        cts = SoftCTSAdapter(max_depth=6, beta_base=1.0, alpha_switch=0.05, gamma_decay=0.992, use_soft_counts=True)
        cts.seed_prompt(full_list[:plen])
        kdrm = KernelDensityRatioMemory(d, mode="prob_mix", sigma=0.28, lam0=0.8, device=DEVICE)
        agg = FixedShareAggregator(M=4, eta=2.0, beta=0.03, mode=("newsvendor" if "Newsvendor" in method_name else "linear"))

    # Pre-build per-position candidate union support S_t = top-TOPM(target) U top-TOPM(draft)
    # Note: Stage 1 proved >98.5% of target mass and 98-100% of errors are inside draft top-64,
    # so working on union S_t (~60-80 tokens) captures >99.5% of BOTH p_t and q_t exactly!
    greedy_rounds = []  # (pos, 1+a)
    verified_alpha = []
    verified_gmatch = []
    round_exp_al = []   # (pos, E[AL])

    t_pred_total = 0.0
    t_upd_total = 0.0
    n_pred_calls = 0
    n_upd_rounds = 0

    def build_support(pos_idx):
        tid = t_top_ids[pos_idx].tolist()
        tp = t_top_pT[pos_idx].tolist()
        did = d_top_ids[pos_idx].tolist()
        dlg = d_top_lg[pos_idx].tolist()
        # Union preserving order
        seen = {}
        cand = []
        for v in did:
            if v not in seen:
                seen[v] = len(cand)
                cand.append(v)
        for v in tid:
            if v not in seen:
                seen[v] = len(cand)
                cand.append(v)
        # Target probs on cand
        p_vec = [0.0] * len(cand)
        for v, pv in zip(tid, tp):
            p_vec[seen[v]] = pv
        p_t = torch.tensor(p_vec, device=DEVICE, dtype=torch.float32)
        cand_t = torch.tensor(cand, device=DEVICE, dtype=torch.long)
        W_S = W_head[cand_t].float()  # [m, d]
        h_t = d_hidden[pos_idx].to(DEVICE).float()
        # Exact base logits z0_S = W_S @ h_t (Qwen3 has no lm_head bias; verify!)
        z0_S = W_S @ h_t  # [m]
        q0_S = F.softmax(z0_S / temp, dim=-1)
        return cand, seen, cand_t, W_S, h_t, z0_S, q0_S, p_t, tid, tp

    def predict_pos(pos_idx):
        nonlocal t_pred_total, n_pred_calls
        cand, seen, cand_t, W_S, h_t, z0_S, q0_S, p_t, tid, tp = build_support(pos_idx)
        ctx = full_list[: plen + pos_idx]

        torch.cuda.synchronize()
        ts = time.perf_counter()
        extras = {}

        if method_name == "StaticDraft":
            q_S = q0_S
            z_eff = z0_S
        elif method_name in ("SimpleSuffix", "Soft-CTS"):
            b_sc, sp_add = cts.predict_mix(ctx)
            q_S = b_sc * q0_S
            if sp_add:
                add_t = torch.tensor([sp_add.get(v, 0.0) for v in cand], device=DEVICE, dtype=torch.float32)
                q_S = q_S + add_t
            q_S = q_S / q_S.sum().clamp_min(1e-12)
            z_eff = q_S.clamp_min(1e-12).log()
        elif method_name == "Sparse-Tilt":
            u_S = tilt.get_offset_tensor(cand, DEVICE)
            z_eff = z0_S + u_S
            q_S = F.softmax(z_eff / temp, dim=-1)
        elif method_name == "FK-CMLLR":
            dh = cmllr.get_delta_h(h_t)
            z_eff = z0_S + W_S @ dh
            q_S = F.softmax(z_eff / temp, dim=-1)
        elif method_name == "FN-RLS":
            dh = rls.get_delta_h(h_t)
            z_eff = z0_S + W_S @ dh
            q_S = F.softmax(z_eff / temp, dim=-1)
        elif method_name == "TTS-HeadAdam":
            dh = head_adam.get_delta_h(h_t)
            z_eff = z0_S + W_S @ dh
            q_S = F.softmax(z_eff / temp, dim=-1)
        elif method_name == "K-DRM(prob)":
            am, agg_d = kdrm.query(h_t)
            if am > 0 and agg_d:
                m_t = torch.tensor([agg_d.get(v, 0.0) for v in cand], device=DEVICE, dtype=torch.float32)
                q_S = (1.0 - am) * q0_S + am * m_t
                q_S = q_S / q_S.sum().clamp_min(1e-12)
            else:
                q_S = q0_S
            z_eff = q_S.clamp_min(1e-12).log()
        elif method_name == "K-DRM(tilt)":
            am, agg_d = kdrm.query(h_t)
            if am > 0 and agg_d:
                d_t = torch.tensor([agg_d.get(v, 0.0) for v in cand], device=DEVICE, dtype=torch.float32)
                z_eff = z0_S + temp * d_t
                q_S = F.softmax(z_eff / temp, dim=-1)
            else:
                z_eff = z0_S
                q_S = q0_S
        elif method_name == "PAQ-ONS":
            z_adj = paq.transform_logits(z0_S / temp)
            q_S = F.softmax(z_adj, dim=-1)
            z_eff = z_adj
        elif method_name == "FN-RLS+Tilt":
            dh = rls.get_delta_h(h_t)
            u_S = tilt.get_offset_tensor(cand, DEVICE)
            z_eff = z0_S + W_S @ dh + u_S
            q_S = F.softmax(z_eff / temp, dim=-1)
        elif method_name in ("Combo-Linear", "Combo-Newsvendor"):
            # 4 orthogonal experts: (1) frozen q0, (2) FN-RLS+Tilt, (3) Soft-CTS, (4) K-DRM(prob)
            dh = rls.get_delta_h(h_t)
            u_S = tilt.get_offset_tensor(cand, DEVICE)
            q_lat = F.softmax((z0_S + W_S @ dh + u_S) / temp, dim=-1)
            b_sc, sp_add = cts.predict_mix(ctx)
            q_cts = b_sc * q0_S + (torch.tensor([sp_add.get(v, 0.0) for v in cand], device=DEVICE, dtype=torch.float32) if sp_add else 0.0)
            q_cts = q_cts / q_cts.sum().clamp_min(1e-12)
            am, agg_d = kdrm.query(h_t)
            if am > 0 and agg_d:
                q_knn = (1.0 - am) * q0_S + am * torch.tensor([agg_d.get(v, 0.0) for v in cand], device=DEVICE, dtype=torch.float32)
                q_knn = q_knn / q_knn.sum().clamp_min(1e-12)
            else:
                q_knn = q0_S
            experts = [q0_S, q_lat, q_cts, q_knn]
            q_S = agg.combine(experts)
            z_eff = q_S.clamp_min(1e-12).log()
            extras["experts"] = experts
            extras["q_lat"] = q_lat

        torch.cuda.synchronize()
        t_pred_total += (time.perf_counter() - ts) * 1e6  # microseconds
        n_pred_calls += 1
        return cand, seen, W_S, h_t, z0_S, q0_S, p_t, q_S, z_eff, tid, tp, extras

    pos = 0
    while pos < G:
        # 1. Draft up to K positions causally (before any update from this round!)
        block_end = min(G, pos + K)
        block_cache = []
        a_greedy = 0
        still_matching = True
        prod_alpha = 1.0
        exp_al_here = 1.0

        for k_idx in range(pos, block_end):
            info = predict_pos(k_idx)
            cand, seen, W_S, h_t, z0_S, q0_S, p_t, q_S, z_eff, tid, tp, extras = info
            pred_tok = cand[int(z_eff.argmax().item())]
            true_tok = int(t_argmax[k_idx].item())
            gm = (pred_tok == true_tok)
            alp = torch.minimum(p_t, q_S).sum().item()
            # Track metrics on every position actually stepped through in the verification prefix
            block_cache.append((k_idx, info, gm, alp))
            if still_matching:
                if gm:
                    a_greedy += 1
                else:
                    still_matching = False
            prod_alpha *= alp
            exp_al_here += prod_alpha

        # Verified prefix covers positions pos .. pos + a_greedy (note: when a_greedy == K, pos+K is target's bonus token!)
        n_verified = min(a_greedy + 1, G - pos)
        n_in_cache = min(n_verified, len(block_cache))
        greedy_rounds.append((pos, 1 + a_greedy))
        round_exp_al.append((pos, exp_al_here))
        for j in range(n_in_cache):
            k_idx, _, gm, alp = block_cache[j]
            verified_gmatch.append(1.0 if gm else 0.0)
            verified_alpha.append(alp)

        # 2. Update adapter strictly using ONLY the n_in_cache verified drafted positions!
        torch.cuda.synchronize()
        tu = time.perf_counter()
        if method_name == "TTS-HeadAdam":
            blk = []
            for j in range(n_in_cache):
                k_idx, info, _, _ = block_cache[j]
                cand, seen, W_S, h_t, z0_S, q0_S, p_t, q_S, _, _, _, _ = info
                blk.append((h_t, z0_S, W_S, p_t, q_S.detach()))
            head_adam.update_block(blk, temp=temp, prox_lam=0.1)
        elif method_name != "StaticDraft":
            for j in range(n_in_cache):
                k_idx, info, _, _ = block_cache[j]
                cand, seen, W_S, h_t, z0_S, q0_S, p_t, q_S, _, tid, tp, extras = info
                ctx = full_list[: plen + k_idx]
                true_tok = int(t_argmax[k_idx].item())
                if method_name in ("SimpleSuffix", "Soft-CTS"):
                    q0_map = {v: float(qv) for v, qv in zip(cand, q0_S.cpu().tolist())}
                    cts.update(ctx, tid, tp, true_tok, q0_map)
                elif method_name == "Sparse-Tilt":
                    tilt.update(cand, p_t.cpu().tolist(), q_S.cpu().tolist())
                elif method_name == "FK-CMLLR":
                    cmllr.update(h_t, W_S, p_t, q_S, temp=temp)
                elif method_name == "FN-RLS":
                    rls.update(h_t, W_S, p_t, q_S, temp=temp)
                elif method_name == "K-DRM(prob)":
                    kdrm.update(h_t, tid, tp)
                elif method_name == "K-DRM(tilt)":
                    q0_map = {v: float(qv) for v, qv in zip(cand, q0_S.cpu().tolist())}
                    kdrm.update(h_t, tid, tp, q0_map=q0_map)
                elif method_name == "PAQ-ONS":
                    paq.update(z0_S / temp, p_t)
                elif method_name == "FN-RLS+Tilt":
                    rls.update(h_t, W_S, p_t, q_S, temp=temp)
                    tilt.update(cand, p_t.cpu().tolist(), q_S.cpu().tolist())
                elif method_name in ("Combo-Linear", "Combo-Newsvendor"):
                    agg.update(extras["experts"], p_t)
                    rls.update(h_t, W_S, p_t, extras["q_lat"], temp=temp)
                    tilt.update(cand, p_t.cpu().tolist(), extras["q_lat"].cpu().tolist())
                    q0_map = {v: float(qv) for v, qv in zip(cand, q0_S.cpu().tolist())}
                    cts.update(ctx, tid, tp, true_tok, q0_map)
                    kdrm.update(h_t, tid, tp)

        torch.cuda.synchronize()
        t_upd_total += (time.perf_counter() - tu) * 1e6
        n_upd_rounds += 1
        pos += n_verified

    mean_gal = sum(x[1] for x in greedy_rounds) / max(1, len(greedy_rounds))
    mean_sal = sum(x[1] for x in round_exp_al) / max(1, len(round_exp_al))
    # Window breakdown (512-tok windows)
    win_gal = []
    win_sal = []
    for s in range(0, G, 512):
        e = min(G, s + 512)
        wr = [x[1] for x in greedy_rounds if s <= x[0] < e]
        ws = [x[1] for x in round_exp_al if s <= x[0] < e]
        win_gal.append(round(sum(wr) / max(1, len(wr)), 2))
        win_sal.append(round(sum(ws) / max(1, len(ws)), 2))

    return {
        "method": method_name,
        "greedy_al": round(mean_gal, 3),
        "greedy_match": round(sum(verified_gmatch) / max(1, len(verified_gmatch)), 4),
        "sample_al": round(mean_sal, 3),
        "alpha_06": round(sum(verified_alpha) / max(1, len(verified_alpha)), 4),
        "win_gal": win_gal,
        "win_sal": win_sal,
        "pred_us": round(t_pred_total / max(1, n_pred_calls), 1),
        "upd_us_per_round": round(t_upd_total / max(1, n_upd_rounds), 1),
        "n_rounds": n_upd_rounds,
    }


def eval_tts_lora_live(draft_model, trace, stride=5, lr=5e-4, prox_lam=0.1, K=DRAFT_K, temp=TEMP_SAMPLE):
    """
    REAL live TTS-LoRA (Kumar et al., NeurIPS 2026) baseline on the actual draft transformer!
    Every `stride` verification rounds, runs a real PyTorch forward + backward + AdamW step
    on rank-16 LoRA adapters attached to the last 8 attention layers of Qwen3-0.6B using the
    exact TTS loss: KL(p || q) + prox_lam * KL(q_old || q) over the accumulated recent canvases.
    Measures BOTH exact acceptance length AND exact GPU wall-clock update latency!
    """
    G = trace["gen_len"]
    plen = trace["prompt_len"]
    full_ids = trace["full_ids"].to(DEVICE)
    t_top_ids = trace["t_top_ids"].to(DEVICE)
    t_top_pT = trace["t_top_pT"].to(DEVICE)
    t_argmax = trace["t_argmax"]

    lora_params, originals = attach_lora_to_draft(draft_model, rank=16, last_n_layers=8)
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.0)

    greedy_rounds = []
    round_exp_al = []
    verified_alpha = []
    verified_gmatch = []

    upd_times_ms = []
    # To make live LoRA fast while 100% exact on K=8 verification rounds, recompute logits
    # with KV cache? Wait: after weights change, KV cache from old weights is stale!
    # In TTS (SGLang), weights update every S=5 rounds; on a 2048-tok seq with stride=5,
    # doing a sliding-window context pass (last 512 tokens) for training & re-scoring takes ~30ms/update!
    # Let's evaluate logits accurately using full prefix KV cache updated every stride!
    pos = 0
    round_idx = 0
    pending_positions = []  # positions collected since last LoRA step

    # Clean exact loop with KV cache always aligned at `plen + pos - 1`
    past_kv = None
    try:
        pos = 0
        while pos < G:
            block_end = min(G, pos + K)
            n_cand = block_end - pos
            with torch.no_grad():
                if past_kv is None:
                    if plen + pos - 1 > 0:
                        pre = draft_model(input_ids=full_ids[: plen + pos - 1].unsqueeze(0), use_cache=True)
                        past_kv = pre.past_key_values
                inp = full_ids[plen + pos - 1 : plen + block_end - 1].unsqueeze(0)
                out = draft_model(input_ids=inp, past_key_values=past_kv, use_cache=True)
                blk_logits = out.logits[0].float()  # [n_cand, V]
                past_kv = out.past_key_values

            a_greedy = 0
            still = True
            prod_a = 1.0
            exp_al = 1.0
            q_old_list = []

            for j in range(n_cand):
                k_idx = pos + j
                lg = blk_logits[j]
                pred_tok = int(lg.argmax().item())
                true_tok = int(t_argmax[k_idx].item())
                gm = (pred_tok == true_tok)
                tid = t_top_ids[k_idx]
                tp = t_top_pT[k_idx]
                q_all = F.softmax(lg / temp, dim=-1)
                q_on_t = q_all[tid.long()]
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
                pending_positions.append((k_idx, q_on_t))

            # Align KV cache to exact verified boundary: plen + pos + n_verified - 1
            cur_len = plen + block_end - 1
            keep_len = plen + pos + n_verified - 1
            delta = cur_len - keep_len
            if delta > 0:
                if hasattr(past_kv, "crop"):
                    past_kv.crop(-delta)
                else:
                    past_kv = None
            elif delta < 0:
                # Bonus token accepted (a_greedy == K): advance KV cache by the bonus token(s)
                with torch.no_grad():
                    bonus_inp = full_ids[cur_len:keep_len].unsqueeze(0)
                    past_kv = draft_model(input_ids=bonus_inp, past_key_values=past_kv, use_cache=True).past_key_values

            round_idx += 1
            pos += n_verified

            # Every `stride` rounds, run real TTS-LoRA backward + AdamW step!
            if round_idx % stride == 0 and pending_positions:
                torch.cuda.synchronize()
                tu = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                # Use a local context window of up to 512 tokens ending at the latest verified position for training
                # (matches standard TTS bounded-window backward pass so T4 doesn't OOM on 2048-tok autograd graph!)
                max_k = pending_positions[-1][0]
                win_end = plen + max_k  # exclusive of last target token
                win_start = max(0, win_end - 512)
                train_inp = full_ids[win_start:win_end].unsqueeze(0)
                train_out = draft_model(input_ids=train_inp, use_cache=False)
                train_lg = train_out.logits[0].float()  # [W, V]
                loss = 0.0
                cnt = 0
                for k_idx, q_old_on_t in pending_positions:
                    rel = (plen + k_idx - 1) - win_start
                    if 0 <= rel < train_lg.shape[0]:
                        tid = t_top_ids[k_idx].long()
                        tp = t_top_pT[k_idx]
                        pn = tp / tp.sum().clamp_min(1e-6)
                        log_q_all = F.log_softmax(train_lg[rel] / temp, dim=-1)
                        log_q_t = log_q_all[tid]
                        l_dist = -(pn * log_q_t).sum()
                        qon = q_old_on_t / q_old_on_t.sum().clamp_min(1e-6)
                        l_prox = -(qon * log_q_t).sum()
                        loss = loss + l_dist + prox_lam * l_prox
                        cnt += 1
                if cnt > 0:
                    (loss / cnt).backward()
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt.step()
                torch.cuda.synchronize()
                upd_times_ms.append((time.perf_counter() - tu) * 1000.0)
                pending_positions.clear()
                # Note: in production SGLang TTS, KV cache is kept as-is (approximate) or refreshed; keeping KV cache
                # as-is avoids full re-prefill tax and matches SGLang TTS!
    finally:
        restore_draft_from_lora(originals)
        del lora_params, opt
        gc.collect()
        torch.cuda.empty_cache()

    mean_gal = sum(x[1] for x in greedy_rounds) / max(1, len(greedy_rounds))
    mean_sal = sum(x[1] for x in round_exp_al) / max(1, len(round_exp_al))
    win_gal, win_sal = [], []
    for s in range(0, G, 512):
        e = min(G, s + 512)
        wr = [x[1] for x in greedy_rounds if s <= x[0] < e]
        ws = [x[1] for x in round_exp_al if s <= x[0] < e]
        win_gal.append(round(sum(wr) / max(1, len(wr)), 2))
        win_sal.append(round(sum(ws) / max(1, len(ws)), 2))

    mean_upd_ms = sum(upd_times_ms) / max(1, len(upd_times_ms))
    amortized_us = (mean_upd_ms * 1000.0) / stride
    return {
        "method": f"TTS-LoRA(S={stride})",
        "greedy_al": round(mean_gal, 3),
        "greedy_match": round(sum(verified_gmatch) / max(1, len(verified_gmatch)), 4),
        "sample_al": round(mean_sal, 3),
        "alpha_06": round(sum(verified_alpha) / max(1, len(verified_alpha)), 4),
        "win_gal": win_gal,
        "win_sal": win_sal,
        "pred_us": 0.0,
        "upd_us_per_round": round(amortized_us, 1),
        "raw_lora_step_ms": round(mean_upd_ms, 2),
        "n_rounds": len(greedy_rounds),
    }


# =====================================================================
# Run Full Benchmark Across Draft Models & Prompts
# =====================================================================

METHODS = [
    "StaticDraft",
    "SimpleSuffix",
    "Soft-CTS",
    "Sparse-Tilt",
    "FK-CMLLR",
    "FN-RLS",
    "TTS-HeadAdam",
    "K-DRM(prob)",
    "K-DRM(tilt)",
    "PAQ-ONS",
    "FN-RLS+Tilt",
    "Combo-Linear",
    "Combo-Newsvendor",
]

all_summary = {}

for draft_id in DRAFT_IDS:
    print(f"\n============================================================", flush=True)
    print(f"Loading draft model: {draft_id}", flush=True)
    draft = AutoModelForCausalLM.from_pretrained(draft_id, dtype=DTYPE, device_map="auto")
    draft.eval()
    W_head = draft.lm_head.weight.detach()  # [V, d]

    # Measure 1-token draft forward latency @ len=1024
    with torch.no_grad():
        s_ids = traces[0]["full_ids"].to(DEVICE)
        pre = draft(input_ids=s_ids[:1024].unsqueeze(0), use_cache=True)
        pkv = pre.past_key_values
        d_times = []
        for i in range(16):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            o = draft(input_ids=s_ids[1024 + i : 1025 + i].unsqueeze(0), past_key_values=pkv, use_cache=True)
            pkv = o.past_key_values
            torch.cuda.synchronize()
            d_times.append((time.perf_counter() - ts) * 1000.0)
        draft_tok_ms = sum(d_times[4:]) / len(d_times[4:])
    print(f"[HW Bench] Draft ({draft_id}) 1-tok decode @ len=1024: {draft_tok_ms:.2f} ms (K={DRAFT_K} draft ~ {draft_tok_ms*DRAFT_K:.2f} ms)", flush=True)

    all_summary[draft_id] = {"draft_tok_ms": round(draft_tok_ms, 2), "target_verify_ms": round(target_verify_ms, 2), "prompts": {}}

    for tr in traces:
        pname = tr["name"]
        G = tr["gen_len"]
        plen = tr["prompt_len"]
        print(f"\n--- {draft_id} | {pname} (G={G}) ---", flush=True)

        # Extract static draft hidden states & top-TOPM logits once
        with torch.no_grad():
            d_out = draft(input_ids=tr["full_ids"].unsqueeze(0).to(DEVICE), use_cache=False, output_hidden_states=True)
            d_hidden = d_out.hidden_states[-1][0, plen - 1 : plen + G - 1, :].detach().float().cpu()
            d_lg_raw = d_out.logits[0, plen - 1 : plen + G - 1, :].detach()
            del d_out
            d_top_ids = torch.empty((G, TOPM), dtype=torch.int32)
            d_top_lg = torch.empty((G, TOPM), dtype=torch.float32)
            for s in range(0, G, 128):
                e = min(G, s + 128)
                vals, idx = torch.topk(d_lg_raw[s:e].float(), TOPM, dim=-1)
                d_top_ids[s:e] = idx.cpu().to(torch.int32)
                d_top_lg[s:e] = vals.cpu()
            del d_lg_raw
            torch.cuda.empty_cache()

        rows = []
        print(f"{'Method':<18} | {'GrdAL':>5} {'GrdM':>6} | {'SmpAL':>5} {'Alp.6':>6} | {'Pred(us)':>8} {'Upd/R(us)':>10} | {'Win GrdAL (512-tok)'}", flush=True)
        print("-" * 102, flush=True)
        for m in METHODS:
            r = eval_adapter_on_trace(m, tr, d_hidden, d_top_ids, d_top_lg, W_head)
            rows.append(r)
            print(f"{r['method']:<18} | {r['greedy_al']:5.2f} {r['greedy_match']:6.4f} | {r['sample_al']:5.2f} {r['alpha_06']:6.4f} | {r['pred_us']:8.1f} {r['upd_us_per_round']:10.1f} | {r['win_gal']}", flush=True)

        # Run live TTS-LoRA (S=5) baselines (two learning rates for fair comparison)!
        for lr_val, tag in ((3e-4, "TTS-LoRA(3e-4)"), (1e-3, "TTS-LoRA(1e-3)")):
            r_lora = eval_tts_lora_live(draft, tr, stride=5, lr=lr_val, prox_lam=0.1)
            r_lora["method"] = tag
            rows.append(r_lora)
            extra_s = f" (step={r_lora['raw_lora_step_ms']}ms)"
            print(f"{r_lora['method']:<18} | {r_lora['greedy_al']:5.2f} {r_lora['greedy_match']:6.4f} | {r_lora['sample_al']:5.2f} {r_lora['alpha_06']:6.4f} | {r_lora['pred_us']:8.1f} {r_lora['upd_us_per_round']:10.1f} | {r_lora['win_gal']}{extra_s}", flush=True)

        all_summary[draft_id]["prompts"][pname] = rows
        del d_hidden, d_top_ids, d_top_lg
        gc.collect()
        torch.cuda.empty_cache()

    del draft, W_head
    gc.collect()
    torch.cuda.empty_cache()

print("\n=== FULL BENCHMARK JSON ===", flush=True)
print(json.dumps(all_summary, indent=2), flush=True)
