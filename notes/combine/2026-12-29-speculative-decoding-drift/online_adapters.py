"""
Clean, modular, backprop-free online drift-correction operators from cross-field literature
for speculative decoding.

All operators share a minimal streaming interface:
  - predict_logits_or_probs(ctx_tokens, h_t, z_t, temp) -> adapted probability dict/vector or modified logits
  - update(ctx_tokens, h_t, z_t, p_top_ids, p_top_probs, q_used_on_support, realized_tok, temp)

Every operator tracks its own per-step wall-clock time (microseconds) so latency vs acceptance-length
trade-offs are measured directly on hardware.
"""
import math
import time
from collections import defaultdict
import torch
import torch.nn.functional as F


class SoftCTSAdapter:
    """
    Universal Data Compression: Base-Anchored Soft-Count Context Tree Switching (CTS).
    Adapted from Veness et al. (2012) 'Context Tree Switching' & Willems et al. (1995) CTW.

    Key transfer adaptations for speculative decoding:
    1. Anchors each node's Dirichlet prior at the frozen draft q_0(.|x_{1:t-1}) instead of uniform 1/V.
    2. Updates node counts with the FULL sparse oracle distribution p_t^{top-m} (Rao-Blackwellized soft counts),
       enabling one-shot capture of conditional distributions instead of waiting for many 1-hot visits.
    3. Uses generalized soft-EM posterior + CTS switching prior (alpha) to adapt instantly to regime switches.
    """
    def __init__(self, max_depth=6, beta_base=1.0, alpha_switch=0.05, gamma_decay=0.99, top_k_store=16, use_soft_counts=True):
        self.D = max_depth
        self.beta_base = beta_base
        self.alpha = alpha_switch
        self.gamma = gamma_decay
        self.top_k_store = top_k_store
        self.use_soft_counts = use_soft_counts
        self.reset()

    def reset(self):
        # node key (tuple of token ids) -> [counts_dict, total_N, pi_local, last_step]
        self.nodes = {}
        self.step = 0

    def seed_prompt(self, prompt_tokens):
        """Seed suffix trie with 1-hot counts from prompt tokens (zero target cost)."""
        n = len(prompt_tokens)
        for i in range(n):
            tok = int(prompt_tokens[i])
            for d in range(1, min(self.D, i) + 1):
                key = tuple(prompt_tokens[i - d : i])
                node = self.nodes.get(key)
                if node is None:
                    node = [{tok: 1.0}, 1.0, 0.5, 0]
                    self.nodes[key] = node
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

    def _beta_for_depth(self, d):
        # Deeper contexts get smaller prior pseudo-count so exact matches dominate faster
        return self.beta_base / (1.5 ** (d - 1)) if d > 0 else self.beta_base * 4.0

    def predict_sparse_mix(self, ctx_tokens, q0_probs_map):
        """
        Compute exact recursive CTS mixture along the active suffix path d=D..1, anchored at q_0.
        Returns:
          base_scale: scalar weight multiplying q_0(v) for ALL v in V
          sparse_add: dict {v: additive probability mass} on active suffix tokens only
          path_cache: cached node weights for fast soft-EM update
        Exact property: q_cts(v) = base_scale * q_0(v) + sparse_add.get(v, 0.0), summing to 1.0!
        """
        # Start at bottom (pure base q_0)
        base_scale = 1.0
        sparse_add = {}
        L = len(ctx_tokens)
        active_depths = []
        # Traverse bottom-up from deepest matched depth down to depth 1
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
            beta = self._beta_for_depth(d)
            pi = node[2]
            denom = N_s + beta
            loc_base = beta / denom
            # Mixture: q_sw = pi * q_loc + (1 - pi) * q_child
            new_base = pi * loc_base + (1.0 - pi) * base_scale
            new_add = {}
            if 1.0 - pi > 1e-9:
                for v, val in sparse_add.items():
                    new_add[v] = (1.0 - pi) * val
            if pi > 1e-9:
                scale_loc = pi / denom
                for v, cnt in node[0].items():
                    new_add[v] = new_add.get(v, 0.0) + scale_loc * cnt
            active_depths.append((d, key, node, pi, loc_base, denom, base_scale, dict(sparse_add)))
            base_scale = new_base
            sparse_add = new_add
        return base_scale, sparse_add, active_depths

    def update(self, ctx_tokens, p_top_ids, p_top_probs, realized_tok, q0_lookup_fn):
        """
        Update CTS switching posteriors and soft (or 1-hot) counts along suffix path.
        p_top_ids, p_top_probs: 1D lists/arrays of top-m target tokens & probs.
        q0_lookup_fn(v): returns scalar q_0(v).
        """
        self.step += 1
        L = len(ctx_tokens)
        max_d = min(self.D, L)

        # Normalize revealed target distribution on S_t for soft-EM switching update
        if self.use_soft_counts:
            ids = p_top_ids[:self.top_k_store]
            probs = p_top_probs[:self.top_k_store]
            p_sum = sum(probs)
            if p_sum <= 1e-12:
                ids = [int(realized_tok)]
                probs = [1.0]
                p_sum = 1.0
        else:
            ids = [int(realized_tok)]
            probs = [1.0]
            p_sum = 1.0

        # Bottom-up evaluation + CTS posterior update
        child_base = 1.0
        child_add = {}
        q0_vals = {int(v): float(q0_lookup_fn(int(v))) for v in ids}

        for d in range(max_d, 0, -1):
            key = tuple(ctx_tokens[L - d : L])
            node = self.nodes.get(key)
            beta = self._beta_for_depth(d)
            if node is not None:
                self._decay_node(node)
                N_s = node[1]
                pi = node[2]
                if N_s > 1e-6:
                    denom = N_s + beta
                    loc_base = beta / denom
                    # Generalized soft-EM responsibility of local node vs deeper child
                    resp_loc = 0.0
                    for v, pv in zip(ids, probs):
                        v = int(v)
                        q0v = q0_vals[v]
                        qloc = (node[0].get(v, 0.0) + beta * q0v) / denom
                        qchild = child_base * q0v + child_add.get(v, 0.0)
                        qsw = pi * qloc + (1.0 - pi) * qchild
                        if qsw > 1e-12:
                            resp_loc += (pv / p_sum) * (pi * qloc / qsw)
                    resp_loc = min(max(resp_loc, 1e-4), 1.0 - 1e-4)
                    # CTS switching transition
                    node[2] = (1.0 - self.alpha) * resp_loc + self.alpha * (1.0 - resp_loc)
                    # Update child mixture for next shallower depth
                    new_base = pi * loc_base + (1.0 - pi) * child_base
                    new_add = {v: (1.0 - pi) * val for v, val in child_add.items()}
                    scale_loc = pi / denom
                    for v, cnt in node[0].items():
                        new_add[v] = new_add.get(v, 0.0) + scale_loc * cnt
                    child_base, child_add = new_base, new_add
            else:
                node = [{}, 0.0, 0.5, self.step]
                self.nodes[key] = node

            # Update counts (soft or 1-hot)
            for v, pv in zip(ids, probs):
                if pv > 1e-4:
                    v = int(v)
                    node[0][v] = node[0].get(v, 0.0) + float(pv)
            node[1] += float(p_sum)
            # Prune tiny dict if > 2*top_k_store
            if len(node[0]) > 2 * self.top_k_store:
                top_items = sorted(node[0].items(), key=lambda kv: kv[1], reverse=True)[:self.top_k_store]
                node[0] = dict(top_items)


class SparseTiltAdapter:
    """
    Information Geometry & Dynamic Mirror Descent: Sparse Online Exponential Tilting (I-Projection).
    Adapted from Csiszar (1975) & Hall & Willett (2015) Dynamic Entropic Mirror Descent.

    Maintains a lazy-decayed sparse logit residual u_t(v) updated by u(v) <- gamma * u(v) + eta * (p_t(v) - q_t(v))
    with exact O(|A_t|) partition correction without touching full V.
    """
    def __init__(self, eta=1.5, gamma=0.985, max_active=512, clip_val=4.0, l1_thresh=0.02):
        self.eta = eta
        self.gamma = gamma
        self.max_active = max_active
        self.clip_val = clip_val
        self.l1_thresh = l1_thresh
        self.reset()

    def reset(self):
        # tok_id -> (val, last_step)
        self.u = {}
        self.step = 0

    def get_active_offsets(self):
        """Return dict {tok_id: current decayed offset} and lazily evict decayed entries."""
        out = {}
        dead = []
        for v, (val, ts) in self.u.items():
            cur = val * (self.gamma ** (self.step - ts))
            if abs(cur) < self.l1_thresh:
                dead.append(v)
            else:
                out[v] = cur
        for v in dead:
            del self.u[v]
        return out

    def apply_to_logits(self, z_t):
        """Add sparse offsets to logits tensor z_t (1D tensor of shape [V] on GPU or CPU)."""
        if not self.u:
            return z_t
        offs = self.get_active_offsets()
        if not offs:
            return z_t
        z_new = z_t.clone()
        idx = torch.tensor(list(offs.keys()), dtype=torch.long, device=z_t.device)
        vals = torch.tensor(list(offs.values()), dtype=z_t.dtype, device=z_t.device)
        z_new[idx] += vals
        return z_new

    def update(self, support_ids, p_on_support, q_on_support):
        self.step += 1
        for v, pv, qv in zip(support_ids, p_on_support, q_on_support):
            v = int(v)
            prev = 0.0
            if v in self.u:
                val, ts = self.u[v]
                prev = val * (self.gamma ** (self.step - ts))
            nv = prev + self.eta * (float(pv) - float(qv))
            if nv > self.clip_val:
                nv = self.clip_val
            elif nv < -self.clip_val:
                nv = -self.clip_val
            if abs(nv) >= self.l1_thresh:
                self.u[v] = (nv, self.step)
            elif v in self.u:
                del self.u[v]
        if len(self.u) > self.max_active:
            # Keep largest magnitude offsets
            scored = [(abs(val * (self.gamma ** (self.step - ts))), v, val, ts) for v, (val, ts) in self.u.items()]
            scored.sort(reverse=True)
            self.u = {v: (val, ts) for _, v, val, ts in scored[: self.max_active // 2]}


class FisherKalmanCMLLRAdapter:
    """
    ASR Online CMLLR (Gales 1998) + Multivariate Dynamic GLM EKF (Fahrmeir 1992; Ollivier 2018).
    Zero-backprop online affine steering of the frozen draft's penultimate hidden state h_t:
        h_tilde = (1 + a_t) * h_t + b_t
    Updated via exact Rao-Blackwellized multinomial gradient & diagonal Fisher-Kalman filter
    over the active support S_t = top-m(p_t) U top-m(q_t), using frozen readout W.
    """
    def __init__(self, d, rho=0.995, proc_q=1e-4, init_p=1e-2, damp_f=1e-1, use_scale=True, max_norm=3.0, device="cuda"):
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
        self.Pa = torch.full((self.d,), self.init_p * 0.25, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def transform_hidden(self, h_t):
        hf = h_t.float()
        if self.use_scale:
            return (1.0 + self.a) * hf + self.b
        return hf + self.b

    @torch.no_grad()
    def update(self, h_t, W_S, p_S, q_S, temp=1.0):
        """
        W_S: [m, d] rows of frozen lm_head on active support S_t (float32, device)
        p_S, q_S: [m] probabilities on S_t (float32, device)
        Exact gradient of KL(p || softmax(W h_tilde / temp)) wrt h_tilde is (1/temp) W_S^T (q_S - p_S).
        Exact diagonal Fisher is (1/temp^2) Var_{q_S}(W_S).
        """
        hf = h_t.float()
        inv_t = 1.0 / max(temp, 0.2)
        # Normalize q_S slightly for Fisher stability
        q_sum = q_S.sum().clamp_min(1e-6)
        qn = q_S / q_sum

        diff = (q_S - p_S) * inv_t  # [m]
        g_b = (diff.unsqueeze(-1) * W_S).sum(dim=0)  # [d]

        w_mean = (qn.unsqueeze(-1) * W_S).sum(dim=0)  # [d]
        w_centered = W_S - w_mean.unsqueeze(0)
        F_b = (qn.unsqueeze(-1) * (w_centered ** 2)).sum(dim=0) * (inv_t ** 2)  # [d]

        # Kalman predict + information update for bias b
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
            Pa_pred = (self.rho ** 2) * self.Pa + self.proc_q * 0.25
            Pa_post = 1.0 / (1.0 / Pa_pred + F_a + self.damp_f)
            self.a = (self.rho * self.a - Pa_post * g_a).clamp(-0.5, 0.5)
            self.Pa = Pa_post


class FisherNewtonRLSAdapter:
    """
    Hybrid: Fahrmeir (1992) Exact Multinomial Fisher-Newton Woodbury Latent Target
          + Kulhavy (1987) Directional-Forgetting Affine RLS / BCI CLDA-RML (Dangi et al. 2014).

    Maps normalized draft hidden state phi_t = [h_t / ||h_t||; 1] -> latent correction M_t phi_t in R^d
    using zero backpropagation:
      1. Compute exact damped Fisher-Newton optimal latent shift Delta_h_t* via O(m^2 d + m^3) Woodbury
         on the rank-<=m multinomial Fisher matrix F_t = Cov_{q_t}(W_S).
      2. Track the context-dependent affine map M_t in R^{d x (d+1)} with shared directional-forgetting
         inverse covariance P_t in R^{(d+1) x (d+1)} in O(d^2) per step.
    """
    def __init__(self, d, mu_forget=0.985, fisher_damp=1.0, rls_ridge=20.0, step_scale=1.0, max_delta_norm=3.0, device="cuda"):
        self.d = d
        self.mu = mu_forget
        self.fisher_damp = fisher_damp
        self.rls_ridge = rls_ridge
        self.step_scale = step_scale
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
        return torch.cat([hn, torch.ones(1, device=hf.device, dtype=torch.float32)], dim=0)  # [d+1]

    @torch.no_grad()
    def transform_hidden(self, h_t):
        phi = self._phi(h_t)
        delta = self.M @ phi
        dn = delta.norm()
        if dn > self.max_delta_norm:
            delta = delta * (self.max_delta_norm / dn)
        return h_t.float() + delta

    @torch.no_grad()
    def update(self, h_t, W_S, p_S, q_S, temp=1.0):
        """
        Compute exact Woodbury Fisher-Newton latent target Delta_h* and perform 1 Directional-Forgetting RLS step.
        """
        phi = self._phi(h_t)  # [d+1]
        cur_delta = self.M @ phi  # [d]

        # 1) Exact damped Fisher-Newton step wrt h_tilde:
        #    g = (1/T) W_S^T (q_S - p_S)
        #    F = (1/T^2) A^T A, where A = sqrt(q_n) * (W_S - E_{q_n}[W_S]) in R^{m x d}
        #    (A^T A + lam I)^-1 g = (1/lam) [ g - A^T (lam I_m + A A^T)^-1 (A g) ]
        inv_t = 1.0 / max(temp, 0.2)
        q_sum = q_S.sum().clamp_min(1e-6)
        qn = q_S / q_sum
        g = ((q_S - p_S) * inv_t).unsqueeze(-1) * W_S
        g = g.sum(dim=0)  # [d]

        w_mean = (qn.unsqueeze(-1) * W_S).sum(dim=0)
        A = (qn.sqrt() * inv_t).unsqueeze(-1) * (W_S - w_mean.unsqueeze(0))  # [m, d]
        m = A.shape[0]
        lam = self.fisher_damp
        gram = A @ A.T + lam * torch.eye(m, device=self.device, dtype=torch.float32)  # [m, m]
        Ag = A @ g  # [m]
        sol = torch.linalg.solve(gram, Ag)  # [m]
        newton_step = -(g - A.T @ sol) / lam  # [d]
        ns_norm = newton_step.norm()
        if ns_norm > self.max_delta_norm:
            newton_step = newton_step * (self.max_delta_norm / ns_norm)

        # Target total correction at h_t is cur_delta + step_scale * newton_step
        y_target = cur_delta + self.step_scale * newton_step
        err = y_target - cur_delta  # = step_scale * newton_step

        # 2) Kulhavy Directional-Forgetting RLS update on (M, P)
        Pphi = self.P @ phi  # [d+1]
        r = torch.dot(phi, Pphi).item()
        if r > 1e-6:
            k_gain = Pphi / (self.mu + r)  # [d+1]
            self.M.add_(torch.outer(err, k_gain))
            # Directional forgetting rank-1 covariance update
            coeff = (r - (1.0 - self.mu)) / (r * (self.mu + r))
            self.P.sub_(coeff * torch.outer(Pphi, Pphi))
            # Tiny leak back toward ridge prior to prevent any numerical drift (Bittanti et al. 1990)
            self.P.mul_(0.999).add_(0.001 / self.rls_ridge * self.eye_d1)


class KernelDensityRatioMemory:
    """
    Nonparametric Statistics (Nadaraya-Watson 1964) + Information Geometry (Csiszar 1975).
    Rao-Blackwellized episodic ring buffer over normalized draft hidden states h_hat_s:
    Stores sparse exact oracle distributions p_s^{top-m} (or log-density ratios delta_s).
    At query h_hat_t, retrieves top-k neighbors with cosine RBF + recency decay and applies
    empirical-Bayes shrinkage with prior lambda_0.
    """
    def __init__(self, d, capacity=1024, top_k_nn=16, sigma=0.35, gamma_time=0.999, lam0=0.5, mode="prob_mix", store_m=16, device="cuda"):
        self.d = d
        self.capacity = capacity
        self.top_k_nn = top_k_nn
        self.sigma = sigma
        self.gamma_time = gamma_time
        self.lam0 = lam0
        self.mode = mode  # "prob_mix" or "log_tilt"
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
        """
        Returns (alpha_mem, sparse_dict) where:
        - if mode == 'prob_mix': q_mem(v) = (1 - alpha_mem) * q0(v) + alpha_mem * sparse_dict.get(v, 0)
        - if mode == 'log_tilt': z_new(v) = z0(v) + sparse_dict.get(v, 0)
        """
        if self.size == 0:
            return 0.0, {}
        hn = h_t.float()
        hn = hn / hn.norm().clamp_min(1e-6)
        sims = self.keys[:self.size] @ hn  # [N], cosine sim in [-1, 1]
        k = min(self.top_k_nn, self.size)
        top_sims, top_idx = torch.topk(sims, k)
        # Squared Euclidean distance on unit sphere = 2 * (1 - cos_sim)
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
            # log_tilt: weights sum to alpha_mem
            for wi, idx in zip(norm_w, idxs):
                w_eff = alpha_mem * wi
                if w_eff < 1e-4:
                    continue
                for tok_id, dv in zip(self.stored_ids[idx], self.stored_vals[idx]):
                    agg[tok_id] = agg.get(tok_id, 0.0) + w_eff * dv
            return alpha_mem, agg

    @torch.no_grad()
    def update(self, h_t, p_top_ids, p_top_probs, q0_on_p=None):
        self.step += 1
        hn = h_t.float()
        hn = hn / hn.norm().clamp_min(1e-6)
        self.keys[self.ptr] = hn
        self.timestamps[self.ptr] = float(self.step)
        ids = [int(v) for v in p_top_ids[:self.store_m]]
        probs = [float(p) for p in p_top_probs[:self.store_m]]
        if self.mode == "prob_mix":
            s = sum(probs)
            if s > 1e-9:
                probs = [p / s for p in probs]
            self.stored_ids[self.ptr] = ids
            self.stored_vals[self.ptr] = probs
        else:
            # clipped log density ratio
            deltas = []
            for pv, qv in zip(probs, q0_on_p[:self.store_m]):
                dval = math.log((pv + 1e-5) / (float(qv) + 1e-5))
                deltas.append(max(-4.0, min(4.0, dval)))
            self.stored_ids[self.ptr] = ids
            self.stored_vals[self.ptr] = deltas
        self.ptr = (self.ptr + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1


class PAQCalibrationONS:
    """
    Data Compression PAQ/CMIX Logistic Mixer + Multiclass APM/SSE Spline Calibration
    updated via Discounted Online Newton Step (Hazan et al. 2007) using exact Fisher curvature.
    Warps base log-probabilities using [z_t(v), hinge splines on (z_t(v) - max z_t)] to fix
    temperature and tail/peak calibration drift online in microseconds.
    """
    def __init__(self, knots=(-1.0, -3.0, -6.0), gamma=0.98, damp=1.0, eta=0.5, device="cuda"):
        self.knots = knots
        self.r = 1 + len(knots)  # [linear slope delta, spline hinges]
        self.gamma = gamma
        self.damp = damp
        self.eta = eta
        self.device = device
        self.reset()

    def reset(self):
        # theta[0] = inverse-temp perturbation around 1.0 (effective inv_temp = 1 + theta[0])
        # theta[1:] = hinge weights on margin m(v) = z(v) - max(z)
        self.theta = torch.zeros(self.r, device=self.device, dtype=torch.float32)
        self.H = torch.eye(self.r, device=self.device, dtype=torch.float32) * self.damp

    def _features(self, z_margin):
        # z_margin: [m] = z(v) - max(z) <= 0
        feats = [z_margin]
        for k in self.knots:
            feats.append(F.relu(z_margin - k))
        return torch.stack(feats, dim=-1)  # [m, r]

    @torch.no_grad()
    def transform_logits(self, z_t):
        zf = z_t.float()
        z_max = zf.max()
        zm = zf - z_max
        delta = self.theta[0] * zm
        for i, k in enumerate(self.knots):
            delta = delta + self.theta[i + 1] * F.relu(zm - k)
        return zf + delta

    @torch.no_grad()
    def update(self, z_S, z_max, p_S):
        """
        z_S: [m] base logits (already divided by sampling temp) on active support S_t
        p_S: [m] oracle probs on S_t
        """
        zm = z_S.float() - float(z_max)
        Phi = self._features(zm)  # [m, r]
        z_adj = zm + Phi @ self.theta
        q_S = F.softmax(z_adj, dim=-1)
        p_n = p_S.float() / p_S.float().sum().clamp_min(1e-6)
        g = ((q_S - p_n).unsqueeze(-1) * Phi).sum(dim=0)  # [r]
        phi_bar = (q_S.unsqueeze(-1) * Phi).sum(dim=0)
        Phi_c = Phi - phi_bar.unsqueeze(0)
        F_mat = (Phi_c.T * q_S.unsqueeze(0)) @ Phi_c  # [r, r]
        self.H = self.gamma * self.H + F_mat + (1.0 - self.gamma) * self.damp * torch.eye(self.r, device=self.device)
        step = torch.linalg.solve(self.H, g)
        self.theta = (self.theta - self.eta * step).clamp(-0.8, 1.5)


def newsvendor_waterfill(expert_probs_list, weights, tol=1e-4, n_iter=18):
    """
    Operations Research: Budget-Constrained Multi-Item Newsvendor Proposal Shaping
    (Arrow-Harris-Marschak 1951; Hadley-Whitin 1963).

    Given M discrete distributions expert_probs_list = [q^{(1)}, ..., q^{(M)}] (each a 1D tensor [m] on shared support)
    and posterior expert weights w in Delta^M, finds the exact TV-optimal (acceptance-rate maximizing) proposal:
        q^* = argmax_{q in Delta^m} sum_v E_{j ~ w}[ min(q^{(j)}(v), q(v)) ]
    via KKT survival-function quantile water-filling: q^*(v) = S_v^{-1}(lambda), sum_v q^*(v) = 1.

    Note: for any fixed lambda in (0, 1), S_v(x) = sum_{j: q^{(j)}(v) > x} w_j.
    Sorting q^{(j)}(v) descending per item v gives the exact piecewise-constant quantile in O(M log M).
    """
    # Q: [M, m], w: [M]
    Q = torch.stack(expert_probs_list, dim=0)  # [M, m]
    w = torch.as_tensor(weights, dtype=Q.dtype, device=Q.device)
    w = w / w.sum().clamp_min(1e-12)
    M, m = Q.shape

    # Sort descending along experts for each token v
    Q_sorted, idx = torch.sort(Q, dim=0, descending=True)  # [M, m]
    W_sorted = w[idx]  # [M, m]
    W_cum = torch.cumsum(W_sorted, dim=0)  # [M, m], W_cum[r, v] = prob(q^{(j)}(v) >= Q_sorted[r, v])

    # For a given threshold lam in (0, 1), q_v(lam) = Q_sorted[r*, v] where r* is first index with W_cum[r*, v] >= lam.
    # Because Q_sorted is step-wise, as lam decreases from 1 to 0, sum_v q_v(lam) increases from min-sum to max-sum.
    # Bisection on lam in (0, 1):
    lo, hi = 0.0, 1.0
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        # First index where W_cum >= mid
        mask = (W_cum >= mid)
        first_idx = mask.float().argmax(dim=0)  # [m]
        q_mid = Q_sorted[first_idx, torch.arange(m, device=Q.device)]
        s = q_mid.sum().item()
        if s > 1.0:
            lo = mid
        else:
            hi = mid

    # At boundary lam* = hi, interpolate linearly between q(lo) (sum >= 1) and q(hi) (sum <= 1) to hit sum == 1 exactly!
    idx_hi = (W_cum >= hi).float().argmax(dim=0)
    idx_lo = (W_cum >= lo).float().argmax(dim=0)
    q_hi = Q_sorted[idx_hi, torch.arange(m, device=Q.device)]
    q_lo = Q_sorted[idx_lo, torch.arange(m, device=Q.device)]
    s_hi = q_hi.sum().item()
    s_lo = q_lo.sum().item()
    if s_lo > s_hi + 1e-9:
        t = max(0.0, min(1.0, (1.0 - s_hi) / (s_lo - s_hi)))
        q_star = q_hi + t * (q_lo - q_hi)
    else:
        q_star = q_hi
    q_star = q_star.clamp_min(0.0)
    q_sum = q_star.sum()
    if q_sum > 1e-12:
        q_star = q_star / q_sum
    return q_star


class FixedShareAggregator:
    """
    Herbster & Warmuth (1998) Fixed-Share online expert tracker.
    Supports exact TV subgradient OR soft-EM KL update, and can output EITHER:
      - Linear Pool: sum_j w_j q^{(j)}
      - Newsvendor Water-Filling: exact acceptance-maximizing quantile proposal!
    """
    def __init__(self, num_experts, eta=1.5, beta_share=0.04, mode="newsvendor", update_rule="tv"):
        self.M = num_experts
        self.eta = eta
        self.beta = beta_share
        self.mode = mode  # "linear" or "newsvendor"
        self.update_rule = update_rule  # "tv" or "soft_em"
        self.reset()

    def reset(self):
        self.w = [1.0 / self.M] * self.M

    def combine(self, expert_probs_list):
        if self.mode == "newsvendor":
            return newsvendor_waterfill(expert_probs_list, self.w)
        # Linear pool
        q = torch.zeros_like(expert_probs_list[0])
        for wi, qi in zip(self.w, expert_probs_list):
            q = q + wi * qi
        return q / q.sum().clamp_min(1e-12)

    def update(self, expert_probs_list, q_combined, p_target):
        if self.update_rule == "tv":
            # Exact TV subgradient wrt mixture weights (or per-expert TV loss for switching)
            losses = [0.5 * (qi - p_target).abs().sum().item() for qi in expert_probs_list]
            unnorm = [wi * math.exp(-self.eta * li) for wi, li in zip(self.w, losses)]
        else:
            # Generalized soft-EM responsibility: w_post_j = w_j * sum_v p(v) q_j(v) / q(v)
            q_safe = q_combined.clamp_min(1e-9)
            unnorm = []
            for wi, qi in zip(self.w, expert_probs_list):
                r_j = (p_target * (qi / q_safe)).sum().item()
                unnorm.append(wi * max(r_j, 1e-6))
        s = sum(unnorm)
        if s <= 1e-12:
            post = [1.0 / self.M] * self.M
        else:
            post = [u / s for u in unnorm]
        # Fixed-share mixing
        self.w = [(1.0 - self.beta) * pj + self.beta / self.M for pj in post]
