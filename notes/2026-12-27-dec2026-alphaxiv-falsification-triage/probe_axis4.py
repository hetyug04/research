"""
Discovery Gate — Gate 3 Probe (`axis-4-low-snr-two-stage-regularization`)
=========================================================================
Frozen Spec (audited & revised via Claude Gate 2 audit) + Free Hygiene D1-D6:
  - Calibrated low-SNR exogenous latent-factor Merton/LQG portfolio MDP:
      z_{t+1} = rho * z_t + sqrt(1 - rho^2) * eps_t, rho=0.75, z_t in R^4 (zero mean)
      x_t = C z_t + sigma_x * eta_t, C in R^{64x4} orthonormal, stacked over W=12 -> R^768
      R_{t+1} = alpha * z_t + sigma_r * xi_{t+1}, a_t in [-1, 1]^4
      Portfolio return: r_t = a_t^T R_{t+1}; Merton/LQG RL reward: u_t = r_t - 0.5*kappa*||a_t||^2
      Analytic static allocation Sharpe S_static = 0.0 (zero unconditional drift)
  - Exact clipped Kalman-Bayes oracle S* computed under [-1, 1]^4 clip (D3), calibrated in [1.6, 2.0]
  - Leakage gate: assert corr(x_t, xi_{t+1}) ~ 0 and S_norm <= 1.05 across all runs (D4)
  - Common Random Numbers (D5): identical held-out 50-ep return paths & 25k train trajectories across arms per seed
  - Arm-demeaned & per-arm split-half reliability r >= 0.70 (D6)
  - Ridge linear-probe R^2 of held-out encoder features onto exact Kalman posterior mean (D2)
  - Val scores logged for all 3 Joint-Reg-E2E presets (D1)
  - Seed-batched fp32 training via BatchedLinear (zero cross-seed gradient mixing, unit-tested)
  - Exact paired sign-flip permutation (2^8=256) + 95% paired t-CI (df=7) primary; 10k bootstrap secondary
"""

from __future__ import annotations

import itertools
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# 0. FROZEN HYPERPARAMETERS & SPEC CONSTANTS
# =============================================================================
WALL_T0 = time.perf_counter()
HARD_CAP_MIN = 30.0
HARD_HALT_MIN = 36.0  # 1.5x of 24-min original / hard halt per Spec §13

# Env constants (frozen)
D_LATENT = 4
D_OBS = 64
WINDOW = 12
D_IN = D_OBS * WINDOW  # 768
RHO = 0.75
SIGMA_Z = math.sqrt(1.0 - RHO ** 2)
T_EP = 252
BURN_IN = 24

# Low-SNR & High-SNR calibration (frozen)
ALPHA_RET = 0.082
KAPPA_RISK = 2.0 * ALPHA_RET  # optimal clipped action a* = clip(0.5 * z_hat, -1, 1)
OPT_SCALE = ALPHA_RET / KAPPA_RISK  # 0.5

LOW_SNR = dict(sigma_x=1.50, sigma_r=1.00)
HIGH_SNR = dict(sigma_x=0.15, sigma_r=0.10)  # exact 10x lower obs & reward noise (§6)

# Training parity constants (frozen §2 & §10)
N_TRAIN_STEPS = 25_000
N_VEC_ENVS = 16
BATCH_SIZE = 256
UPDATES_STAGE1 = 2_500
UPDATES_STAGE2 = 10_000
UPDATES_JOINT = 12_500  # exact parity: 2500 + 10000 = 12500
WARMUP_STEPS = 1_024

# Encoder / SAC / JEPA constants
D_Z = 16
ENC_H1 = 256
ENC_H2 = 128
SAC_H = 128
GAMMA = 0.95
TAU_TARGET = 0.005
TAU_EMA = 0.99
LR_ENC = 3e-4
LR_SAC = 3e-4
LR_ALPHA = 3e-4
INIT_ALPHA = 0.05
TARGET_ENTROPY = -float(D_LATENT)  # -4.0
LAMBDA_SIGREG = 0.1
WD_2SWM = 1e-4

# Calibration & test seeds (disjoint!)
ENV_MATRIX_SEED = 20261227
COMP_SEEDS = [200, 201]          # n=2 high-SNR competence check
VAL_SEEDS = [100, 101]           # n=2 separate val seeds for Joint-Reg presets
TEST_SEEDS = list(range(10, 18)) # n=8 paired test seeds
N_EVAL_EPS = 50                  # 50 fixed held-out episodes = 12,600 return steps

JOINT_PRESETS = [
    (0.1, 1e-4),
    (1.0, 1e-4),
    (1.0, 1e-3),
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def elapsed_min() -> float:
    return (time.perf_counter() - WALL_T0) / 60.0


def check_budget_or_halt(stage: str) -> None:
    em = elapsed_min()
    if em > HARD_HALT_MIN:
        raise RuntimeError(f"KC3 BUDGET HARD HALT at {stage}: {em:.2f} min > {HARD_HALT_MIN} min")


# =============================================================================
# 1. EXACT W=12 KALMAN FILTER & ANALYTIC CLIPPED ORACLE S* (D3)
# =============================================================================
def build_orthonormal_C(seed: int = ENV_MATRIX_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((D_OBS, D_LATENT))
    Q, _ = np.linalg.qr(A)
    return Q.astype(np.float64)


def exact_window_kalman_weights(rho: float, sigma_x: float, window: int = WINDOW) -> Tuple[np.ndarray, float, float]:
    """
    Exact Bayes-optimal linear weights w[0..W-1] for scalar AR(1) z_t (unit stationary var)
    observed via y_t = z_t + sigma_x * eta_t over a causal window of length W.
    Starts from stationary prior P_{-1} = 1.0, z_hat_{-1} = 0.0.
    Returns:
        weights: shape (W,) where z_hat_t = sum_{j=0}^{W-1} weights[j] * y_{t-W+1+j}
        p_post: posterior variance Var(z_t | y_{t-W+1:t})
        v_zhat: posterior mean variance Var(z_hat_t) = 1.0 - p_post
    """
    q = 1.0 - rho ** 2
    r = sigma_x ** 2
    p = 1.0
    w = np.zeros(window, dtype=np.float64)
    for j in range(window):
        if j == 0:
            p_pred = 1.0
        else:
            p_pred = (rho ** 2) * p + q
        k_gain = p_pred / (p_pred + r)
        if j > 0:
            w[:j] *= rho * (1.0 - k_gain)
        w[j] = k_gain
        p = (1.0 - k_gain) * p_pred
    p_post = float(p)
    v_zhat = float(1.0 - p_post)
    return w, p_post, v_zhat


def analytic_clipped_oracle_sharpe(
    alpha: float,
    sigma_r: float,
    v_zhat: float,
    p_post: float,
    opt_scale: float = OPT_SCALE,
    extra_noise_std: float = 0.0,
) -> float:
    """
    Exact annualized Sharpe S* under the [-1, 1]^4 action clip via 64-pt Gauss-Hermite quadrature.
    For policy a_i = clip(opt_scale * (z_hat_i + extra_noise_std * eps_i), -1, 1),
    with z_hat_i ~ N(0, v_zhat), z_i = z_hat_i + e_i (Var(e_i)=p_post), R_i = alpha*z_i + sigma_r*xi_i.
    """
    # u = z_hat + eps_deg ~ N(0, v_zhat + extra_noise_std^2)
    # E[z | u] = (v_zhat / v_u) * u; Var(z | u) = 1 - v_zhat^2 / v_u
    v_u = v_zhat + extra_noise_std ** 2
    std_u = math.sqrt(v_u)
    beta_zu = v_zhat / v_u
    var_z_given_u = 1.0 - (v_zhat ** 2) / v_u

    nodes, weights = np.polynomial.hermite.hermgauss(64)
    # Normal expectation: E[f(std_u * Z)] = (1/sqrt(pi)) sum w_k f(sqrt(2)*std_u*nodes_k)
    u = math.sqrt(2.0) * std_u * nodes
    w_prob = weights / math.sqrt(math.pi)

    a = np.clip(opt_scale * u, -1.0, 1.0)
    # Conditional on u: R_i | u ~ N(alpha * beta_zu * u, alpha^2 * var_z_given_u + sigma_r^2)
    mu_R_given_u = alpha * beta_zu * u
    var_R_given_u = (alpha ** 2) * var_z_given_u + (sigma_r ** 2)

    mean_1 = float(np.sum(w_prob * a * mu_R_given_u))
    sec_1 = float(np.sum(w_prob * (a ** 2) * (mu_R_given_u ** 2 + var_R_given_u)))
    var_1 = sec_1 - mean_1 ** 2

    mean_4 = D_LATENT * mean_1
    var_4 = D_LATENT * var_1
    sharpe = math.sqrt(T_EP) * mean_4 / math.sqrt(var_4)
    return float(sharpe)


# =============================================================================
# 2. VECTORIZED EXOGENOUS DATA GENERATOR (COMMON RANDOM NUMBERS, D4/D5)
# =============================================================================
def generate_exogenous_episodes(
    seed: int,
    n_episodes: int,
    ep_len: int,
    C: np.ndarray,
    sigma_x: float,
    sigma_r: float,
    alpha: float = ALPHA_RET,
    k_weights: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """
    Generate n_episodes independent exogenous trajectories of length ep_len (plus BURN_IN).
    Strictly causal:
      obs[e, t] = stack(x[t-W+1 : t+1])  (depends ONLY on z up to t and eta up to t)
      R[e, t]   = alpha * z[e, t] + sigma_r * xi[e, t+1]
    Returns float32 arrays + raw xi for leakage assertion (D4).
    """
    rng = np.random.default_rng(seed)
    total_t = BURN_IN + ep_len + 1  # +1 for next_obs at last step

    z = np.zeros((n_episodes, total_t, D_LATENT), dtype=np.float64)
    z[:, 0, :] = rng.standard_normal((n_episodes, D_LATENT))
    eps = rng.standard_normal((n_episodes, total_t - 1, D_LATENT))
    for t in range(total_t - 1):
        z[:, t + 1, :] = RHO * z[:, t, :] + SIGMA_Z * eps[:, t, :]

    eta = rng.standard_normal((n_episodes, total_t, D_OBS))
    x = np.einsum("etd,od->eto", z, C) + sigma_x * eta  # (E, total_t, 64)

    # Future return noise xi_{t+1} independent of all eta and eps
    xi = rng.standard_normal((n_episodes, ep_len, D_LATENT))
    z_active = z[:, BURN_IN : BURN_IN + ep_len, :]
    R = alpha * z_active + sigma_r * xi  # (E, ep_len, 4)

    # Build sliding windows of length W=12
    # obs[e, t] covers x[e, BURN_IN+t-W+1 : BURN_IN+t+1]
    obs = np.empty((n_episodes, ep_len, D_IN), dtype=np.float32)
    next_obs = np.empty((n_episodes, ep_len, D_IN), dtype=np.float32)
    for t in range(ep_len):
        idx = BURN_IN + t
        obs[:, t, :] = x[:, idx - WINDOW + 1 : idx + 1, :].reshape(n_episodes, D_IN).astype(np.float32)
        next_obs[:, t, :] = x[:, idx - WINDOW + 2 : idx + 2, :].reshape(n_episodes, D_IN).astype(np.float32)

    # Exact W=12 Kalman posterior mean z_hat for each step
    z_hat = None
    if k_weights is not None:
        # Project x -> y = x @ C: (E, total_t, 4)
        y = np.einsum("eto,od->etd", x, C)
        z_hat = np.empty((n_episodes, ep_len, D_LATENT), dtype=np.float32)
        for t in range(ep_len):
            idx = BURN_IN + t
            win_y = y[:, idx - WINDOW + 1 : idx + 1, :]  # (E, W, 4)
            z_hat[:, t, :] = np.einsum("w,ewd->ed", k_weights, win_y).astype(np.float32)

    done = np.zeros((n_episodes, ep_len), dtype=np.float32)
    done[:, -1] = 1.0

    # D4 leakage sanity check: max abs correlation between x_t and future noise xi_{t+1}
    x_curr = x[:, BURN_IN : BURN_IN + ep_len, :].reshape(-1, D_OBS)
    xi_flat = xi.reshape(-1, D_LATENT)
    xc = x_curr - x_curr.mean(axis=0, keepdims=True)
    xic = xi_flat - xi_flat.mean(axis=0, keepdims=True)
    corr_mat = (xc.T @ xic) / (np.linalg.norm(xc, axis=0, keepdims=True).T * np.linalg.norm(xic, axis=0, keepdims=True) + 1e-12)
    max_leak_corr = float(np.max(np.abs(corr_mat)))

    return dict(
        obs=obs,
        next_obs=next_obs,
        R=R.astype(np.float32),
        done=done,
        z_hat=z_hat,
        max_leak_corr=max_leak_corr,
    )


def build_train_buffer_for_seeds(
    seeds: List[int],
    C: np.ndarray,
    sigma_x: float,
    sigma_r: float,
    k_weights: np.ndarray,
) -> Dict[str, torch.Tensor]:
    """
    Build identical 25,000-step exogenous transition buffer per seed (using 16 vec envs).
    16 envs x 7 episodes x 252 steps = 28,224 -> take first 1,563 steps/env -> slice to 25,000 exact steps.
    Actually simpler & exact: 100 episodes x 252 = 25,200 steps, take first 25,000 transitions!
    Each seed uses distinct deterministic seed_train = 10000 + seed.
    """
    n_eps = math.ceil(N_TRAIN_STEPS / T_EP)  # 100 episodes -> 25,200 transitions
    obs_list, nobs_list, R_list, done_list = [], [], [], []
    max_corrs = []
    for s in seeds:
        d = generate_exogenous_episodes(
            seed=10_000 + s,
            n_episodes=n_eps,
            ep_len=T_EP,
            C=C,
            sigma_x=sigma_x,
            sigma_r=sigma_r,
            k_weights=None,
        )
        max_corrs.append(d["max_leak_corr"])
        obs_list.append(d["obs"].reshape(-1, D_IN)[:N_TRAIN_STEPS])
        nobs_list.append(d["next_obs"].reshape(-1, D_IN)[:N_TRAIN_STEPS])
        R_list.append(d["R"].reshape(-1, D_LATENT)[:N_TRAIN_STEPS])
        done_list.append(d["done"].reshape(-1)[:N_TRAIN_STEPS])

    assert max(max_corrs) < 0.05, f"D4 leakage assertion failed on train buffer: max_corr={max(max_corrs)}"
    return dict(
        obs=torch.from_numpy(np.stack(obs_list, axis=0)).to(DEVICE, dtype=torch.float32),         # (S, 25000, 768)
        next_obs=torch.from_numpy(np.stack(nobs_list, axis=0)).to(DEVICE, dtype=torch.float32),   # (S, 25000, 768)
        R=torch.from_numpy(np.stack(R_list, axis=0)).to(DEVICE, dtype=torch.float32),             # (S, 25000, 4)
        done=torch.from_numpy(np.stack(done_list, axis=0)).to(DEVICE, dtype=torch.float32),       # (S, 25000)
        max_leak_corr=float(max(max_corrs)),
    )


def build_eval_set_for_seeds(
    seeds: List[int],
    C: np.ndarray,
    sigma_x: float,
    sigma_r: float,
    k_weights: np.ndarray,
) -> Dict[str, object]:
    """
    Build fixed 50-episode held-out eval dataset per seed (Common Random Numbers D5).
    Uses distinct deterministic seed_eval = 50000 + seed.
    """
    obs_list, R_list, zhat_list = [], [], []
    max_corrs = []
    for s in seeds:
        d = generate_exogenous_episodes(
            seed=50_000 + s,
            n_episodes=N_EVAL_EPS,
            ep_len=T_EP,
            C=C,
            sigma_x=sigma_x,
            sigma_r=sigma_r,
            k_weights=k_weights,
        )
        max_corrs.append(d["max_leak_corr"])
        obs_list.append(d["obs"])     # (50, 252, 768)
        R_list.append(d["R"])         # (50, 252, 4)
        zhat_list.append(d["z_hat"])  # (50, 252, 4)

    assert max(max_corrs) < 0.06, f"D4 leakage assertion failed on eval set: max_corr={max(max_corrs)}"
    return dict(
        obs=torch.from_numpy(np.stack(obs_list, axis=0)).to(DEVICE, dtype=torch.float32),    # (S, 50, 252, 768)
        R=torch.from_numpy(np.stack(R_list, axis=0)).to(DEVICE, dtype=torch.float32),        # (S, 50, 252, 4)
        z_hat=np.stack(zhat_list, axis=0),                                                   # (S, 50, 252, 4) np
        max_leak_corr=float(max(max_corrs)),
    )


# =============================================================================
# 3. SEED-BATCHED MODULES (ZERO CROSS-SEED INTERFERENCE, EXACT PARAM PARITY)
# =============================================================================
class BatchedLinear(nn.Module):
    def __init__(self, n_seeds: int, in_features: int, out_features: int):
        super().__init__()
        self.n_seeds = n_seeds
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(n_seeds, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(n_seeds, out_features))
        self.reset_parameters()

    def reset_parameters(self, rng_seeds: List[int] | None = None) -> None:
        bound = 1.0 / math.sqrt(self.in_features)
        with torch.no_grad():
            for s in range(self.n_seeds):
                if rng_seeds is not None:
                    g = torch.Generator(device="cpu").manual_seed(rng_seeds[s])
                    w = torch.empty(self.in_features, self.out_features).uniform_(-bound, bound, generator=g)
                    b = torch.empty(self.out_features).uniform_(-bound, bound, generator=g)
                    self.weight[s].copy_(w)
                    self.bias[s].copy_(b)
                else:
                    self.weight[s].uniform_(-bound, bound)
                    self.bias[s].uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (S, B, in_features) -> (S, B, out_features)
        return torch.bmm(x, self.weight) + self.bias.unsqueeze(1)


class BatchedLayerNorm(nn.Module):
    def __init__(self, n_seeds: int, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_seeds, dim))
        self.bias = nn.Parameter(torch.zeros(n_seeds, dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        xn = (x - mean) / torch.sqrt(var + self.eps)
        return xn * self.weight.unsqueeze(1) + self.bias.unsqueeze(1)


class BatchedEncoder(nn.Module):
    """Exact 3-layer MLP encoder (~232K params/seed, d_z=16, fp32)."""
    def __init__(self, n_seeds: int):
        super().__init__()
        self.fc1 = BatchedLinear(n_seeds, D_IN, ENC_H1)
        self.ln1 = BatchedLayerNorm(n_seeds, ENC_H1)
        self.fc2 = BatchedLinear(n_seeds, ENC_H1, ENC_H2)
        self.ln2 = BatchedLayerNorm(n_seeds, ENC_H2)
        self.fc3 = BatchedLinear(n_seeds, ENC_H2, D_Z)

    def init_with_seeds(self, seeds: List[int]) -> None:
        self.fc1.reset_parameters([s * 1009 + 1 for s in seeds])
        self.fc2.reset_parameters([s * 1009 + 2 for s in seeds])
        self.fc3.reset_parameters([s * 1009 + 3 for s in seeds])
        with torch.no_grad():
            self.ln1.weight.fill_(1.0); self.ln1.bias.zero_()
            self.ln2.weight.fill_(1.0); self.ln2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln1(self.fc1(x)))
        h = F.gelu(self.ln2(self.fc2(h)))
        return self.fc3(h)

    def params_per_seed(self) -> int:
        return sum(p.numel() for p in self.parameters()) // self.fc1.n_seeds


class BatchedPredictor(nn.Module):
    def __init__(self, n_seeds: int):
        super().__init__()
        self.fc1 = BatchedLinear(n_seeds, D_Z, 64)
        self.fc2 = BatchedLinear(n_seeds, 64, D_Z)

    def init_with_seeds(self, seeds: List[int]) -> None:
        self.fc1.reset_parameters([s * 1009 + 11 for s in seeds])
        self.fc2.reset_parameters([s * 1009 + 12 for s in seeds])

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(z)))


class BatchedActor(nn.Module):
    def __init__(self, n_seeds: int):
        super().__init__()
        self.fc1 = BatchedLinear(n_seeds, D_Z, SAC_H)
        self.fc2 = BatchedLinear(n_seeds, SAC_H, SAC_H)
        self.mean = BatchedLinear(n_seeds, SAC_H, D_LATENT)
        self.log_std = BatchedLinear(n_seeds, SAC_H, D_LATENT)

    def init_with_seeds(self, seeds: List[int]) -> None:
        self.fc1.reset_parameters([s * 1009 + 21 for s in seeds])
        self.fc2.reset_parameters([s * 1009 + 22 for s in seeds])
        self.mean.reset_parameters([s * 1009 + 23 for s in seeds])
        self.log_std.reset_parameters([s * 1009 + 24 for s in seeds])

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.gelu(self.fc1(z))
        h = F.gelu(self.fc2(h))
        mu = self.mean(h)
        log_std = torch.clamp(self.log_std(h), -5.0, 2.0)
        return mu, log_std

    def sample(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(z)
        std = torch.exp(log_std)
        eps = torch.randn_like(mu)
        pre_tanh = mu + std * eps
        act = torch.tanh(pre_tanh)
        # Exact Gaussian log-prob + tanh Jacobian
        log_prob = -0.5 * (((pre_tanh - mu) / (std + 1e-8)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        log_prob = log_prob - torch.log(1.0 - act.pow(2) + 1e-6)
        return act, log_prob.sum(dim=-1, keepdim=True)

    def act_deterministic(self, z: torch.Tensor) -> torch.Tensor:
        mu, _ = self.forward(z)
        return torch.tanh(mu)


class BatchedCritic(nn.Module):
    def __init__(self, n_seeds: int):
        super().__init__()
        self.fc1 = BatchedLinear(n_seeds, D_Z + D_LATENT, SAC_H)
        self.fc2 = BatchedLinear(n_seeds, SAC_H, SAC_H)
        self.out = BatchedLinear(n_seeds, SAC_H, 1)

    def init_with_seeds(self, seeds: List[int], offset: int) -> None:
        self.fc1.reset_parameters([s * 1009 + offset + 1 for s in seeds])
        self.fc2.reset_parameters([s * 1009 + offset + 2 for s in seeds])
        self.out.reset_parameters([s * 1009 + offset + 3 for s in seeds])

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, a], dim=-1)
        h = F.gelu(self.fc1(x))
        h = F.gelu(self.fc2(h))
        return self.out(h)


# =============================================================================
# 4. SIGREG (EPPS-PULLEY SKETCHED ISOTROPIC GAUSSIAN REGULARIZER)
# =============================================================================
_T_GRID = torch.linspace(0.0, 3.0, 17, device=DEVICE, dtype=torch.float32)
_T_WEIGHTS = torch.exp(-0.5 * _T_GRID ** 2)
_T_WEIGHTS[0] *= 0.5
_T_WEIGHTS[-1] *= 0.5
_T_WEIGHTS = _T_WEIGHTS * (3.0 / 16.0)
_PHI_GAUSS = torch.exp(-0.5 * _T_GRID ** 2)  # (K,)


def sigreg_loss_batched(z: torch.Tensor, n_proj: int = 64) -> torch.Tensor:
    """
    Batched SIGReg per seed (no cross-seed mixing!).
    z: (S, B, D_Z) -> returns scalar sum over seeds (since optimizer updates each seed slice independently).
    """
    S, B, D = z.shape
    proj = torch.randn(S, D, n_proj, device=z.device, dtype=z.dtype)
    proj = proj / (proj.norm(dim=1, keepdim=True) + 1e-8)
    # p: (S, B, M)
    p = torch.bmm(z, proj)
    # phases: (S, B, M, K)
    phases = p.unsqueeze(-1) * _T_GRID.view(1, 1, 1, -1)
    cf_real = torch.cos(phases).mean(dim=1)  # (S, M, K)
    cf_imag = torch.sin(phases).mean(dim=1)  # (S, M, K)
    err = (cf_real - _PHI_GAUSS.view(1, 1, -1)) ** 2 + cf_imag ** 2  # (S, M, K)
    # Integrate over t and average over projections M, sum over seeds S
    per_seed = (err * _T_WEIGHTS.view(1, 1, -1)).sum(dim=-1).mean(dim=-1)  # (S,)
    return per_seed.sum()


# =============================================================================
# 5. SEED-BATCHED TRAINING ARMS
# =============================================================================
@torch.no_grad()
def ema_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.mul_(1.0 - tau).add_(sp, alpha=tau)


@torch.no_grad()
def clip_grad_norm_per_seed_(params: List[torch.Tensor], n_seeds: int, max_norm: float = 5.0) -> None:
    """Clip gradient L2 norm independently for each seed s in [0, n_seeds) (zero cross-seed coupling)."""
    sq_norms = torch.zeros(n_seeds, device=DEVICE, dtype=torch.float32)
    for p in params:
        if p.grad is not None:
            g = p.grad.reshape(n_seeds, -1)
            sq_norms.add_((g * g).sum(dim=1))
    norms = torch.sqrt(sq_norms + 1e-12)
    scales = torch.clamp(max_norm / (norms + 1e-6), max=1.0)
    for p in params:
        if p.grad is not None:
            view_shape = [n_seeds] + [1] * (p.grad.ndim - 1)
            p.grad.mul_(scales.view(*view_shape))


def check_finite(*tensors: torch.Tensor, tag: str = "") -> None:
    for t in tensors:
        if not torch.isfinite(t).all():
            raise RuntimeError(f"Non-finite value detected at {tag}")


def train_arm_batched(
    arm_name: str,
    seeds: List[int],
    buf: Dict[str, torch.Tensor],
    stage1_updates: int,
    sac_updates: int,
    freeze_encoder: bool,
    joint_aux: bool,
    lambda_aux: float,
    lambda_wd: float,
    pilot_only_updates: int = 0,
) -> Dict[str, object]:
    """
    Unified seed-batched trainer for:
      - 2S-WM:          stage1_updates=2500, sac_updates=10000, freeze_encoder=True,  joint_aux=False
      - Joint-Reg-E2E:  stage1_updates=0,    sac_updates=12500, freeze_encoder=False, joint_aux=True
      - Random-Frozen:  stage1_updates=0,    sac_updates=10000, freeze_encoder=True,  joint_aux=False
      - Vanilla-E2E:    stage1_updates=0,    sac_updates=10000, freeze_encoder=False, joint_aux=False
    """
    t0 = time.perf_counter()
    S = len(seeds)
    torch.manual_seed(seeds[0] * 31 + 7)

    enc = BatchedEncoder(S).to(DEVICE)
    enc.init_with_seeds(seeds)
    enc_params_per_seed = enc.params_per_seed()

    ema_enc = BatchedEncoder(S).to(DEVICE)
    ema_enc.load_state_dict(enc.state_dict())
    for p in ema_enc.parameters():
        p.requires_grad_(False)

    pred = BatchedPredictor(S).to(DEVICE)
    pred.init_with_seeds(seeds)

    actor = BatchedActor(S).to(DEVICE)
    actor.init_with_seeds(seeds)
    q1 = BatchedCritic(S).to(DEVICE); q1.init_with_seeds(seeds, offset=30)
    q2 = BatchedCritic(S).to(DEVICE); q2.init_with_seeds(seeds, offset=40)
    q1_t = BatchedCritic(S).to(DEVICE); q1_t.load_state_dict(q1.state_dict())
    q2_t = BatchedCritic(S).to(DEVICE); q2_t.load_state_dict(q2.state_dict())
    for p in itertools.chain(q1_t.parameters(), q2_t.parameters()):
        p.requires_grad_(False)

    log_alpha = torch.full((S, 1, 1), math.log(INIT_ALPHA), device=DEVICE, dtype=torch.float32, requires_grad=True)

    obs_buf = buf["obs"]        # (S, N, 768)
    nobs_buf = buf["next_obs"]  # (S, N, 768)
    R_buf = buf["R"]            # (S, N, 4)
    done_buf = buf["done"]      # (S, N)
    N = obs_buf.shape[1]
    seed_arange = torch.arange(S, device=DEVICE).unsqueeze(1)  # (S, 1)

    # ---------- STAGE 1: JEPA + SIGReg (2S-WM only) ----------
    s1_count = 0
    if stage1_updates > 0:
        opt_s1 = torch.optim.AdamW(
            list(enc.parameters()) + list(pred.parameters()),
            lr=LR_ENC,
            weight_decay=lambda_wd,
        )
        run_s1 = pilot_only_updates if pilot_only_updates > 0 else stage1_updates
        for step in range(run_s1):
            idx = torch.randint(0, N, (S, BATCH_SIZE), device=DEVICE)
            s_b = obs_buf[seed_arange, idx]
            ns_b = nobs_buf[seed_arange, idx]
            z_b = enc(s_b)
            z_pred = pred(z_b)
            with torch.no_grad():
                z_tgt = ema_enc(ns_b)
            loss_jepa = ((z_pred - z_tgt) ** 2).mean(dim=(1, 2)).sum()
            loss_sig = sigreg_loss_batched(z_b)
            loss = loss_jepa + LAMBDA_SIGREG * loss_sig
            opt_s1.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_per_seed_(list(enc.parameters()) + list(pred.parameters()), S, 5.0)
            opt_s1.step()
            ema_update(ema_enc, enc, 1.0 - TAU_EMA)
            s1_count += 1
        check_finite(loss, tag=f"{arm_name}_stage1")

    if freeze_encoder:
        for p in enc.parameters():
            p.requires_grad_(False)
        enc.eval()

    # ---------- STAGE 2 / JOINT SAC ----------
    # Online replay buffer collecting actions on the EXACT 25,000 exogenous market steps (16 vec envs)
    # Replay buffer stores (idx_in_exog_buf, action, reward) — zero extra obs memory!
    act_replay = torch.empty((S, N, D_LATENT), device=DEVICE, dtype=torch.float32)
    rew_replay = torch.empty((S, N, 1), device=DEVICE, dtype=torch.float32)

    # Warmup: first WARMUP_STEPS exogenous transitions with uniform random actions in [-1, 1]^4
    buf_cursor = WARMUP_STEPS
    with torch.no_grad():
        a_init = torch.empty((S, WARMUP_STEPS, D_LATENT), device=DEVICE).uniform_(-1.0, 1.0)
        r_init = (a_init * R_buf[:, :WARMUP_STEPS, :]).sum(dim=-1, keepdim=True) - 0.5 * KAPPA_RISK * (a_init ** 2).sum(dim=-1, keepdim=True)
        act_replay[:, :WARMUP_STEPS, :] = a_init
        rew_replay[:, :WARMUP_STEPS, :] = r_init

    # Precompute frozen encodings once if freeze_encoder=True (exact mathematical identity, huge speedup!)
    z_all_frozen = None
    nz_all_frozen = None
    if freeze_encoder:
        with torch.no_grad():
            chunks_z, chunks_nz = [], []
            for start in range(0, N, 2048):
                end = min(N, start + 2048)
                chunks_z.append(enc(obs_buf[:, start:end, :]))
                chunks_nz.append(enc(nobs_buf[:, start:end, :]))
            z_all_frozen = torch.cat(chunks_z, dim=1)    # (S, N, 16)
            nz_all_frozen = torch.cat(chunks_nz, dim=1)  # (S, N, 16)

    critic_params = list(q1.parameters()) + list(q2.parameters())
    if not freeze_encoder:
        critic_params = critic_params + list(enc.parameters())
        if joint_aux:
            critic_params = critic_params + list(pred.parameters())

    opt_critic = torch.optim.AdamW(critic_params, lr=LR_SAC, weight_decay=lambda_wd if not freeze_encoder else 0.0)
    opt_actor = torch.optim.Adam(actor.parameters(), lr=LR_SAC)
    opt_alpha = torch.optim.Adam([log_alpha], lr=LR_ALPHA)

    # Schedule: ingest remaining (N - WARMUP_STEPS) transitions in chunks of N_VEC_ENVS=16 evenly across first 50% of SAC updates
    n_ingest_chunks = (N - WARMUP_STEPS + N_VEC_ENVS - 1) // N_VEC_ENVS  # ~1499 chunks
    ingest_interval = max(1, int((0.50 * sac_updates) // n_ingest_chunks))

    run_sac = pilot_only_updates if pilot_only_updates > 0 else sac_updates
    sac_count = 0
    for step in range(run_sac):
        # Collect 16 vectorized exogenous env steps from current policy
        if buf_cursor < N and (step % ingest_interval == 0):
            end_c = min(N, buf_cursor + N_VEC_ENVS)
            with torch.no_grad():
                if freeze_encoder:
                    z_step = z_all_frozen[:, buf_cursor:end_c, :]
                else:
                    z_step = enc(obs_buf[:, buf_cursor:end_c, :])
                a_step, _ = actor.sample(z_step)
                r_step = (a_step * R_buf[:, buf_cursor:end_c, :]).sum(dim=-1, keepdim=True) - 0.5 * KAPPA_RISK * (a_step ** 2).sum(dim=-1, keepdim=True)
                act_replay[:, buf_cursor:end_c, :] = a_step
                rew_replay[:, buf_cursor:end_c, :] = r_step
            buf_cursor = end_c

        # Sample minibatch from filled replay buffer [0, buf_cursor)
        idx = torch.randint(0, buf_cursor, (S, BATCH_SIZE), device=DEVICE)
        a_b = act_replay[seed_arange, idx]
        u_b = rew_replay[seed_arange, idx]
        d_b = done_buf[seed_arange, idx].unsqueeze(-1)

        if freeze_encoder:
            z_b = z_all_frozen[seed_arange, idx]
            nz_b = nz_all_frozen[seed_arange, idx]
        else:
            s_b = obs_buf[seed_arange, idx]
            ns_b = nobs_buf[seed_arange, idx]
            z_b = enc(s_b)
            with torch.no_grad():
                nz_b = enc(ns_b)

        alpha_val = log_alpha.exp().detach()
        with torch.no_grad():
            na_b, nlogp_b = actor.sample(nz_b)
            tq1 = q1_t(nz_b, na_b)
            tq2 = q2_t(nz_b, na_b)
            tq = torch.min(tq1, tq2) - alpha_val * nlogp_b
            y_target = u_b + GAMMA * (1.0 - d_b) * tq

        # Critic (+ optional encoder & Joint JEPA+SIGReg aux) update
        q1_val = q1(z_b, a_b)
        q2_val = q2(z_b, a_b)
        loss_q = (((q1_val - y_target) ** 2).mean(dim=(1, 2)) + ((q2_val - y_target) ** 2).mean(dim=(1, 2))).sum()

        loss_total_c = loss_q
        if joint_aux and not freeze_encoder:
            z_pred = pred(z_b)
            with torch.no_grad():
                z_tgt = ema_enc(ns_b)
            loss_jepa = ((z_pred - z_tgt) ** 2).mean(dim=(1, 2)).sum()
            loss_sig = sigreg_loss_batched(z_b)
            loss_total_c = loss_q + lambda_aux * (loss_jepa + LAMBDA_SIGREG * loss_sig)

        opt_critic.zero_grad(set_to_none=True)
        loss_total_c.backward()
        clip_grad_norm_per_seed_(critic_params, S, 5.0)
        opt_critic.step()

        if joint_aux and not freeze_encoder:
            ema_update(ema_enc, enc, 1.0 - TAU_EMA)

        # Actor update (standard SAC-AE / DrQ-v2: actor operates on detached latent z_b)
        z_det = z_b.detach()
        a_pi, logp_pi = actor.sample(z_det)
        q_pi = torch.min(q1(z_det, a_pi), q2(z_det, a_pi))
        loss_actor = (alpha_val * logp_pi - q_pi).mean(dim=(1, 2)).sum()
        opt_actor.zero_grad(set_to_none=True)
        loss_actor.backward()
        clip_grad_norm_per_seed_(list(actor.parameters()), S, 5.0)
        opt_actor.step()

        # Temperature alpha update
        loss_alpha = (-log_alpha * (logp_pi.detach() + TARGET_ENTROPY)).mean(dim=(1, 2)).sum()
        opt_alpha.zero_grad(set_to_none=True)
        loss_alpha.backward()
        opt_alpha.step()
        with torch.no_grad():
            log_alpha.clamp_(math.log(1e-4), math.log(1.0))

        # Polyak target critic updates
        ema_update(q1_t, q1, TAU_TARGET)
        ema_update(q2_t, q2, TAU_TARGET)
        sac_count += 1

    # Flush check: all 25k transitions must have been ingested in full runs
    if pilot_only_updates == 0:
        assert buf_cursor == N, f"{arm_name} did not ingest full 25k buffer: {buf_cursor}/{N}"
    check_finite(loss_total_c, loss_actor, log_alpha, tag=f"{arm_name}_end")
    for p in itertools.chain(enc.parameters(), actor.parameters(), q1.parameters(), q2.parameters()):
        check_finite(p, tag=f"{arm_name}_weights")

    return dict(
        enc=enc,
        actor=actor,
        enc_params_per_seed=enc_params_per_seed,
        stage1_updates=s1_count,
        sac_updates=sac_count,
        total_updates=s1_count + sac_count,
        wall_sec=time.perf_counter() - t0,
    )


# =============================================================================
# 6. EVALUATION, SPLIT-HALF RELIABILITY (D6), RIDGE PROBE R^2 (D2), STATS (§9)
# =============================================================================
def sharpe_from_returns(r: np.ndarray) -> float:
    # Spec §4: Out-of-sample annualized Sharpe S = sqrt(252)*mean(r)/(std(r)+1e-8)
    return float(math.sqrt(T_EP) * np.mean(r) / (np.std(r) + 1e-8))


@torch.no_grad()
def evaluate_arm_batched(
    enc: BatchedEncoder,
    actor: BatchedActor,
    eval_set: Dict[str, object],
    s_star: float,
) -> Dict[str, object]:
    """
    Evaluate all S seeds on their fixed 50 held-out episodes (12,600 steps each).
    Also computes 25/25 split-half Sharpes AND ridge linear-probe R^2 onto Kalman z_hat (D2).
    """
    enc.eval(); actor.eval()
    obs = eval_set["obs"]   # (S, 50, 252, 768)
    R = eval_set["R"]       # (S, 50, 252, 4)
    z_hat_np = eval_set["z_hat"]  # (S, 50, 252, 4)
    S, E, T, _ = obs.shape

    obs_flat = obs.reshape(S, E * T, D_IN)
    z_lat = enc(obs_flat)                 # (S, E*T, 16)
    acts = actor.act_deterministic(z_lat) # (S, E*T, 4)
    check_finite(z_lat, acts, tag="eval_forward")

    acts_ep = acts.reshape(S, E, T, D_LATENT)
    port_r = (acts_ep * R).sum(dim=-1).cpu().numpy()  # (S, 50, 252)
    z_lat_np = z_lat.reshape(S, E, T, D_Z).cpu().numpy()

    sharpes, s_norms, h1_list, h2_list, r2_list = [], [], [], [], []
    half = E // 2  # 25 episodes

    for s in range(S):
        r_all = port_r[s].reshape(-1)
        s_val = sharpe_from_returns(r_all)
        sharpes.append(s_val)
        s_norms.append(s_val / s_star)
        h1_list.append(sharpe_from_returns(port_r[s, :half].reshape(-1)))
        h2_list.append(sharpe_from_returns(port_r[s, half:].reshape(-1)))

        # D2: Ridge linear-probe R^2 of held-out encoder features onto exact Kalman posterior mean
        # Fit on first 25 eval eps, score on last 25 eval eps (ridge alpha=1.0)
        X_tr = z_lat_np[s, :half].reshape(-1, D_Z).astype(np.float64)
        Y_tr = z_hat_np[s, :half].reshape(-1, D_LATENT).astype(np.float64)
        X_te = z_lat_np[s, half:].reshape(-1, D_Z).astype(np.float64)
        Y_te = z_hat_np[s, half:].reshape(-1, D_LATENT).astype(np.float64)
        X_tr_mean = X_tr.mean(axis=0, keepdims=True)
        Y_tr_mean = Y_tr.mean(axis=0, keepdims=True)
        Xc_tr = X_tr - X_tr_mean
        Yc_tr = Y_tr - Y_tr_mean
        Xc_te = X_te - X_tr_mean
        Yc_te = Y_te - Y_tr_mean
        W_ridge = np.linalg.solve(Xc_tr.T @ Xc_tr + 1.0 * np.eye(D_Z), Xc_tr.T @ Yc_tr)
        Y_pred = Xc_te @ W_ridge
        ss_res = float(np.sum((Yc_te - Y_pred) ** 2))
        ss_tot = float(np.sum((Yc_te - Yc_te.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
        r2_list.append(1.0 - ss_res / ss_tot)

    return dict(
        S=sharpes,
        S_norm=s_norms,
        S_half1=h1_list,
        S_half2=h2_list,
        probe_R2=r2_list,
        mean_S=float(np.mean(sharpes)),
        mean_S_norm=float(np.mean(s_norms)),
        mean_probe_R2=float(np.mean(r2_list)),
    )


def paired_inference(diffs: np.ndarray, seed: int = 42) -> Dict[str, float]:
    """
    Spec §9:
      Primary: exact paired sign-flip permutation test (2^n flips, two-sided p) + 95% paired t-CI (df=n-1)
      Secondary: 10,000-resample paired percentile bootstrap 95% CI
    """
    diffs = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1))
    se_d = sd_d / math.sqrt(n)

    # Exact t critical value for 95% two-sided CI (df=7 -> 2.364624251)
    t_crit_table = {1: 12.7062047, 2: 4.3026527, 3: 3.1824463, 4: 2.7764451,
                    5: 2.5705818, 6: 2.4469119, 7: 2.3646243, 8: 2.3060041, 9: 2.2621572}
    t_crit = t_crit_table[n - 1]
    t_lb = mean_d - t_crit * se_d
    t_ub = mean_d + t_crit * se_d

    # Exact paired sign-flip permutation test (2^n flips)
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)  # (2^n, n)
    perm_means = (signs @ diffs) / n
    p_exact_two_sided = float(np.mean(np.abs(perm_means) >= abs(mean_d) - 1e-15))
    p_exact_one_sided = float(np.mean(perm_means >= mean_d - 1e-15))

    # Secondary: 10,000-resample paired percentile bootstrap
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(10_000, n))
    boot_means = diffs[idx].mean(axis=1)
    b_lb, b_ub = np.percentile(boot_means, [2.5, 97.5])

    return dict(
        mean=mean_d,
        sd=sd_d,
        se=se_d,
        t_ci_lb=float(t_lb),
        t_ci_ub=float(t_ub),
        perm_p_two_sided=p_exact_two_sided,
        perm_p_one_sided=p_exact_one_sided,
        boot_ci_lb=float(b_lb),
        boot_ci_ub=float(b_ub),
    )


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    return float((xc @ yc) / (denom + 1e-12))


# =============================================================================
# 7. MAIN GATE 3 EXECUTION (STAGE-BY-STAGE WITH KC TRIPWIRES)
# =============================================================================
def main() -> None:
    print(f"=== GATE 3 PROBE START | device={DEVICE} | fp32 ===")
    results: Dict[str, object] = {
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "spec_constants": {
            "D_LATENT": D_LATENT, "D_OBS": D_OBS, "WINDOW": WINDOW, "RHO": RHO,
            "ALPHA_RET": ALPHA_RET, "KAPPA_RISK": KAPPA_RISK,
            "LOW_SNR": LOW_SNR, "HIGH_SNR": HIGH_SNR,
            "N_TRAIN_STEPS": N_TRAIN_STEPS, "BATCH_SIZE": BATCH_SIZE,
            "UPDATES_STAGE1": UPDATES_STAGE1, "UPDATES_STAGE2": UPDATES_STAGE2, "UPDATES_JOINT": UPDATES_JOINT,
            "N_EVAL_EPS": N_EVAL_EPS, "TEST_SEEDS": TEST_SEEDS, "VAL_SEEDS": VAL_SEEDS, "COMP_SEEDS": COMP_SEEDS,
            "S_static_analytic": 0.0,
        },
        "deviations": [],
    }

    # --- 7a. Analytic Kalman Oracle & MC Verification (§1, §10, D3) ---
    # Quick zero-cross-seed gradient-isolation self-test for BatchedEncoder + clip_grad_norm_per_seed_
    _enc_t = BatchedEncoder(2).to(DEVICE)
    _x_t = torch.randn(2, 8, D_IN, device=DEVICE)
    _z_t = _enc_t(_x_t)
    _loss0 = (_z_t[0] ** 2).mean()
    _loss0.backward()
    _g1_norm = float(sum(p.grad[1].abs().max().item() for p in _enc_t.parameters()))
    assert _g1_norm == 0.0, f"Cross-seed gradient leak detected: {_g1_norm}"
    del _enc_t, _x_t, _z_t, _loss0

    C = build_orthonormal_C(ENV_MATRIX_SEED)
    assert np.allclose(C.T @ C, np.eye(D_LATENT), atol=1e-12), "C not orthonormal"

    kw_low, p_low, vz_low = exact_window_kalman_weights(RHO, LOW_SNR["sigma_x"], WINDOW)
    kw_high, p_high, vz_high = exact_window_kalman_weights(RHO, HIGH_SNR["sigma_x"], WINDOW)

    S_star_low = analytic_clipped_oracle_sharpe(ALPHA_RET, LOW_SNR["sigma_r"], vz_low, p_low, OPT_SCALE)
    S_star_high = analytic_clipped_oracle_sharpe(ALPHA_RET, HIGH_SNR["sigma_r"], vz_high, p_high, OPT_SCALE)
    assert 1.6 <= S_star_low <= 2.0, f"Low-SNR S*={S_star_low:.4f} outside frozen [1.6, 2.0]!"

    # Large MC verification (400 episodes = 100,800 steps) for |S*_MC - S*|/S* <= 0.05 (§10)
    mc_low = generate_exogenous_episodes(999_001, 400, T_EP, C, LOW_SNR["sigma_x"], LOW_SNR["sigma_r"], ALPHA_RET, kw_low)
    a_mc = np.clip(OPT_SCALE * mc_low["z_hat"], -1.0, 1.0)
    r_mc = (a_mc * mc_low["R"]).sum(axis=-1).reshape(-1)
    S_star_mc = sharpe_from_returns(r_mc)
    oracle_rel_err = abs(S_star_mc - S_star_low) / S_star_low

    # Calibrate degraded Kalman noise so true gap >= +0.20 Sharpe (say ~+0.35 Sharpe)
    deg_noise_std = 0.70
    S_deg_analytic = analytic_clipped_oracle_sharpe(ALPHA_RET, LOW_SNR["sigma_r"], vz_low, p_low, OPT_SCALE, extra_noise_std=deg_noise_std)
    true_pos_ctrl_gap = S_star_low - S_deg_analytic
    assert true_pos_ctrl_gap >= 0.20, f"Positive control true gap {true_pos_ctrl_gap:.3f} < 0.20"

    print(f"[Oracle] Low-SNR S*_analytic={S_star_low:.4f} (MC={S_star_mc:.4f}, rel_err={oracle_rel_err:.4f} <= 0.05) | High-SNR S*={S_star_high:.4f} | PosCtrl true gap={true_pos_ctrl_gap:.4f} | t={elapsed_min():.2f}m")
    results["oracle"] = dict(
        S_star_low=S_star_low, S_star_low_mc=S_star_mc, oracle_rel_err=oracle_rel_err,
        v_zhat_low=vz_low, p_post_low=p_low, S_star_high=S_star_high,
        pos_ctrl_deg_noise_std=deg_noise_std, pos_ctrl_true_gap=true_pos_ctrl_gap,
        mc_max_leak_corr=mc_low["max_leak_corr"],
    )

    # --- 7b. Build Common Random Number Datasets (D5) ---
    eval_test_low = build_eval_set_for_seeds(TEST_SEEDS, C, LOW_SNR["sigma_x"], LOW_SNR["sigma_r"], kw_low)
    train_test_low = build_train_buffer_for_seeds(TEST_SEEDS, C, LOW_SNR["sigma_x"], LOW_SNR["sigma_r"], kw_low)
    eval_val_low = build_eval_set_for_seeds(VAL_SEEDS, C, LOW_SNR["sigma_x"], LOW_SNR["sigma_r"], kw_low)
    train_val_low = build_train_buffer_for_seeds(VAL_SEEDS, C, LOW_SNR["sigma_x"], LOW_SNR["sigma_r"], kw_low)

    # --- 7c. Non-Circular Pipeline Positive Control (§5) ---
    # Evaluate analytic Kalman vs Degraded Kalman on exact same 8-seed x 50-ep eval_test_low
    pos_s_opt, pos_s_deg = [], []
    rng_deg = np.random.default_rng(777)
    R_test_np = eval_test_low["R"].cpu().numpy()  # (8, 50, 252, 4)
    zhat_test_np = eval_test_low["z_hat"]         # (8, 50, 252, 4)
    for idx_s in range(len(TEST_SEEDS)):
        a_opt = np.clip(OPT_SCALE * zhat_test_np[idx_s], -1.0, 1.0)
        z_deg = zhat_test_np[idx_s] + deg_noise_std * rng_deg.standard_normal(zhat_test_np[idx_s].shape)
        a_deg = np.clip(OPT_SCALE * z_deg, -1.0, 1.0)
        pos_s_opt.append(sharpe_from_returns((a_opt * R_test_np[idx_s]).sum(axis=-1).reshape(-1)))
        pos_s_deg.append(sharpe_from_returns((a_deg * R_test_np[idx_s]).sum(axis=-1).reshape(-1)))
    pos_ctrl_stats = paired_inference(np.array(pos_s_opt) - np.array(pos_s_deg), seed=101)
    pos_ctrl_pass = (pos_ctrl_stats["t_ci_lb"] > 0.0) and (pos_ctrl_stats["perm_p_two_sided"] < 0.05)
    print(f"[PosCtrl §5] Kalman={np.mean(pos_s_opt):.3f} vs Deg={np.mean(pos_s_deg):.3f} | diff={pos_ctrl_stats['mean']:.3f}, t_CI_LB={pos_ctrl_stats['t_ci_lb']:.3f}, perm_p={pos_ctrl_stats['perm_p_two_sided']:.4f} | PASS={pos_ctrl_pass} | t={elapsed_min():.2f}m")
    results["positive_control"] = dict(
        kalman_S=pos_s_opt, degraded_S=pos_s_deg, stats=pos_ctrl_stats, passed=pos_ctrl_pass
    )

    # --- 7d. High-SNR Competence Check (§6, n=50 eps, 2 seeds, Vanilla E2E SAC >= 0.80) ---
    eval_comp_high = build_eval_set_for_seeds(COMP_SEEDS, C, HIGH_SNR["sigma_x"], HIGH_SNR["sigma_r"], kw_high)
    train_comp_high = build_train_buffer_for_seeds(COMP_SEEDS, C, HIGH_SNR["sigma_x"], HIGH_SNR["sigma_r"], kw_high)
    comp_train = train_arm_batched(
        "HighSNR-Vanilla-E2E", COMP_SEEDS, train_comp_high,
        stage1_updates=0, sac_updates=UPDATES_STAGE2, freeze_encoder=False,
        joint_aux=False, lambda_aux=0.0, lambda_wd=0.0,
    )
    comp_eval = evaluate_arm_batched(comp_train["enc"], comp_train["actor"], eval_comp_high, S_star_high)
    comp_pass = (comp_eval["mean_S_norm"] >= 0.80) and all(x <= 1.05 for x in comp_eval["S_norm"])
    print(f"[Competence §6] High-SNR Vanilla E2E S_norm={comp_eval['S_norm']} (mean={comp_eval['mean_S_norm']:.4f} >= 0.80) | R2={comp_eval['mean_probe_R2']:.4f} | {comp_train['wall_sec']:.1f}s | PASS={comp_pass} | t={elapsed_min():.2f}m")
    results["competence_check"] = dict(
        eval=comp_eval, wall_sec=comp_train["wall_sec"], passed=comp_pass,
        train_max_leak_corr=train_comp_high["max_leak_corr"], eval_max_leak_corr=eval_comp_high["max_leak_corr"],
    )

    # Early KC1 Instrument gate before spending main compute!
    if (oracle_rel_err > 0.05) or (not pos_ctrl_pass) or (not comp_pass):
        results["verdict"] = "INSTRUMENT-FAIL"
        results["verdict_reason"] = f"Early KC1 fail: oracle_rel_err={oracle_rel_err:.4f}, pos_ctrl_pass={pos_ctrl_pass}, comp_pass={comp_pass}"
        results["total_wall_min"] = elapsed_min()
        Path("gate3_axis4_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("HALT -> KC1 INSTRUMENT-FAIL:", results["verdict_reason"])
        return

    check_budget_or_halt("after_competence")

    # --- 7e. Joint-Reg-E2E Calibration on 2 Separate Val Seeds (§8 & D1) ---
    val_records = []
    best_preset = None
    best_val_score = -1e9
    for l_aux, l_wd in JOINT_PRESETS:
        res_v = train_arm_batched(
            f"Val-Joint({l_aux},{l_wd})", VAL_SEEDS, train_val_low,
            stage1_updates=0, sac_updates=UPDATES_JOINT, freeze_encoder=False,
            joint_aux=True, lambda_aux=l_aux, lambda_wd=l_wd,
        )
        ev_v = evaluate_arm_batched(res_v["enc"], res_v["actor"], eval_val_low, S_star_low)
        rec = dict(
            lambda_aux=l_aux, lambda_wd=l_wd,
            val_S_norm=ev_v["S_norm"], mean_val_S_norm=ev_v["mean_S_norm"],
            se_val_S_norm=float(np.std(ev_v["S_norm"], ddof=1) / math.sqrt(len(VAL_SEEDS))),
            mean_val_R2=ev_v["mean_probe_R2"], wall_sec=res_v["wall_sec"],
        )
        val_records.append(rec)
        print(f"[Val D1] preset=({l_aux}, {l_wd}) -> S_norm={ev_v['S_norm']} (mean={ev_v['mean_S_norm']:.4f}, R2={ev_v['mean_probe_R2']:.4f}) | {res_v['wall_sec']:.1f}s | t={elapsed_min():.2f}m")
        if ev_v["mean_S_norm"] > best_val_score:
            best_val_score = ev_v["mean_S_norm"]
            best_preset = (l_aux, l_wd)

    sorted_vals = sorted(val_records, key=lambda d: d["mean_val_S_norm"], reverse=True)
    top2_within_1se = (sorted_vals[0]["mean_val_S_norm"] - sorted_vals[1]["mean_val_S_norm"]) <= max(sorted_vals[0]["se_val_S_norm"], 1e-8)
    print(f"[Val Best] selected Joint-Reg-E2E preset={best_preset} (top2_within_1se={top2_within_1se}) | t={elapsed_min():.2f}m")
    results["joint_calibration"] = dict(
        all_presets=val_records, selected_preset=list(best_preset), top2_within_1se=bool(top2_within_1se)
    )

    check_budget_or_halt("after_calibration")

    # --- 7f. Main 3-Arm x 8-Seed Seed-Batched Runs (§2, §3, §8, §10) ---
    arm_2swm = train_arm_batched(
        "2S-WM", TEST_SEEDS, train_test_low,
        stage1_updates=UPDATES_STAGE1, sac_updates=UPDATES_STAGE2,
        freeze_encoder=True, joint_aux=False, lambda_aux=1.0, lambda_wd=WD_2SWM,
    )
    ev_2swm = evaluate_arm_batched(arm_2swm["enc"], arm_2swm["actor"], eval_test_low, S_star_low)
    print(f"[Main 1/3: 2S-WM] mean_S={ev_2swm['mean_S']:.4f} | mean_S_norm={ev_2swm['mean_S_norm']:.4f} | R2={ev_2swm['mean_probe_R2']:.4f} | {arm_2swm['wall_sec']:.1f}s | t={elapsed_min():.2f}m")

    arm_joint = train_arm_batched(
        "Joint-Reg-E2E", TEST_SEEDS, train_test_low,
        stage1_updates=0, sac_updates=UPDATES_JOINT,
        freeze_encoder=False, joint_aux=True, lambda_aux=best_preset[0], lambda_wd=best_preset[1],
    )
    ev_joint = evaluate_arm_batched(arm_joint["enc"], arm_joint["actor"], eval_test_low, S_star_low)
    print(f"[Main 2/3: Joint-Reg-E2E] mean_S={ev_joint['mean_S']:.4f} | mean_S_norm={ev_joint['mean_S_norm']:.4f} | R2={ev_joint['mean_probe_R2']:.4f} | {arm_joint['wall_sec']:.1f}s | t={elapsed_min():.2f}m")

    arm_rf = train_arm_batched(
        "Random-Frozen", TEST_SEEDS, train_test_low,
        stage1_updates=0, sac_updates=UPDATES_STAGE2,
        freeze_encoder=True, joint_aux=False, lambda_aux=0.0, lambda_wd=0.0,
    )
    ev_rf = evaluate_arm_batched(arm_rf["enc"], arm_rf["actor"], eval_test_low, S_star_low)
    print(f"[Main 3/3: Random-Frozen] mean_S={ev_rf['mean_S']:.4f} | mean_S_norm={ev_rf['mean_S_norm']:.4f} | R2={ev_rf['mean_probe_R2']:.4f} | {arm_rf['wall_sec']:.1f}s | t={elapsed_min():.2f}m")

    # --- 7g. Frozen Parity, Leakage (D4), & Split-Half Reliability (D6) ---
    p_2s = arm_2swm["enc_params_per_seed"]
    p_jr = arm_joint["enc_params_per_seed"]
    p_rf = arm_rf["enc_params_per_seed"]
    param_parity_ok = (p_2s == p_jr == p_rf)
    update_parity_ok = (
        arm_2swm["total_updates"] == arm_joint["total_updates"] == UPDATES_JOINT
        and arm_2swm["sac_updates"] == arm_rf["sac_updates"] == UPDATES_STAGE2
    )
    all_snorms = ev_2swm["S_norm"] + ev_joint["S_norm"] + ev_rf["S_norm"]
    max_snorm_obs = float(max(all_snorms))
    leakage_snorm_ok = (max_snorm_obs <= 1.05)

    # Split-half r (D6: arm-demeaned & per-arm, plus pooled for transparency)
    h1_2s, h2_2s = np.array(ev_2swm["S_half1"]), np.array(ev_2swm["S_half2"])
    h1_jr, h2_jr = np.array(ev_joint["S_half1"]), np.array(ev_joint["S_half2"])
    h1_rf, h2_rf = np.array(ev_rf["S_half1"]), np.array(ev_rf["S_half2"])

    r_per_arm = {
        "2S-WM": pearson_r(h1_2s, h2_2s),
        "Joint-Reg-E2E": pearson_r(h1_jr, h2_jr),
        "Random-Frozen": pearson_r(h1_rf, h2_rf),
    }
    h1_dem = np.concatenate([h1_2s - h1_2s.mean(), h1_jr - h1_jr.mean(), h1_rf - h1_rf.mean()])
    h2_dem = np.concatenate([h2_2s - h2_2s.mean(), h2_jr - h2_jr.mean(), h2_rf - h2_rf.mean()])
    r_arm_demeaned = pearson_r(h1_dem, h2_dem)
    r_pooled = pearson_r(np.concatenate([h1_2s, h1_jr, h1_rf]), np.concatenate([h2_2s, h2_jr, h2_rf]))

    # --- 7h. Paired Inference (§4, §9, §12) ---
    sn_2s = np.array(ev_2swm["S_norm"])
    sn_jr = np.array(ev_joint["S_norm"])
    sn_rf = np.array(ev_rf["S_norm"])
    s_2s = np.array(ev_2swm["S"])

    stat_vs_joint = paired_inference(sn_2s - sn_jr, seed=201)
    stat_vs_rf = paired_inference(sn_2s - sn_rf, seed=202)
    stat_vs_static = paired_inference(s_2s - 0.0, seed=203)  # analytic S_static = 0.0
    stat_r2_vs_joint = paired_inference(np.array(ev_2swm["probe_R2"]) - np.array(ev_joint["probe_R2"]), seed=204)

    # --- 7i. KC Evaluation (Strict Order: KC3 -> KC1 -> KC2) ---
    total_min = elapsed_min()
    kc3_pass = total_min <= HARD_CAP_MIN
    kc1_checks = {
        "oracle_rel_err_le_0.05": oracle_rel_err <= 0.05,
        "param_parity_ok": param_parity_ok,
        "update_parity_ok": update_parity_ok,
        "leakage_snorm_le_1.05": leakage_snorm_ok,
        "pos_ctrl_pass": pos_ctrl_pass,
        "competence_pass": comp_pass,
        "split_half_arm_demeaned_ge_0.70": r_arm_demeaned >= 0.70,
    }
    kc1_pass = all(kc1_checks.values())

    kc2_checks = {
        "beat_joint_effect_ge_0.12": stat_vs_joint["mean"] >= 0.12,
        "beat_joint_t_ci_lb_gt_0": stat_vs_joint["t_ci_lb"] > 0.0,
        "beat_joint_perm_p_lt_0.05": stat_vs_joint["perm_p_two_sided"] < 0.05,
        "beat_rf_effect_ge_0.06": stat_vs_rf["mean"] >= 0.06,
        "beat_rf_t_ci_lb_gt_0": stat_vs_rf["t_ci_lb"] > 0.0,
        "beat_rf_perm_p_lt_0.05": stat_vs_rf["perm_p_two_sided"] < 0.05,
        "floor_2swm_ge_0.30": ev_2swm["mean_S_norm"] >= 0.30,
        "beat_static_t_ci_lb_gt_0": stat_vs_static["t_ci_lb"] > 0.0,
        "beat_static_perm_p_lt_0.05": stat_vs_static["perm_p_two_sided"] < 0.05,
    }
    kc2_pass = all(kc2_checks.values())

    if not kc3_pass:
        verdict = "STOP (cost)"
    elif not kc1_pass:
        verdict = "INSTRUMENT-FAIL"
    elif kc2_pass:
        verdict = "SIGNAL"
    else:
        # Classify specific KILL cause per Spec §12
        causes = []
        if not (kc2_checks["beat_joint_effect_ge_0.12"] and kc2_checks["beat_joint_t_ci_lb_gt_0"] and kc2_checks["beat_joint_perm_p_lt_0.05"]):
            causes.append("regularization/auxiliary-loss artifact")
        if not (kc2_checks["beat_rf_effect_ge_0.06"] and kc2_checks["beat_rf_t_ci_lb_gt_0"] and kc2_checks["beat_rf_perm_p_lt_0.05"]):
            causes.append("FREEZE-ONLY")
        if not (kc2_checks["floor_2swm_ge_0.30"] and kc2_checks["beat_static_t_ci_lb_gt_0"] and kc2_checks["beat_static_perm_p_lt_0.05"]):
            causes.append("floor/no-learning fail")
        verdict = f"KILL ({'; '.join(causes)})"

    results["main_arms"] = {
        "2S-WM": dict(eval=ev_2swm, enc_params=p_2s, stage1_updates=arm_2swm["stage1_updates"], sac_updates=arm_2swm["sac_updates"], wall_sec=arm_2swm["wall_sec"]),
        "Joint-Reg-E2E": dict(eval=ev_joint, enc_params=p_jr, stage1_updates=arm_joint["stage1_updates"], sac_updates=arm_joint["sac_updates"], wall_sec=arm_joint["wall_sec"]),
        "Random-Frozen": dict(eval=ev_rf, enc_params=p_rf, stage1_updates=arm_rf["stage1_updates"], sac_updates=arm_rf["sac_updates"], wall_sec=arm_rf["wall_sec"]),
    }
    results["hygiene"] = dict(
        train_max_leak_corr=train_test_low["max_leak_corr"],
        eval_max_leak_corr=eval_test_low["max_leak_corr"],
        max_snorm_obs=max_snorm_obs,
        split_half_r_arm_demeaned=r_arm_demeaned,
        split_half_r_per_arm=r_per_arm,
        split_half_r_pooled=r_pooled,
        probe_R2_2SWM_minus_Joint=stat_r2_vs_joint,
    )
    results["primary_inference"] = dict(
        Delta_S_norm_2SWM_vs_Joint=stat_vs_joint,
        Delta_S_norm_2SWM_vs_RF=stat_vs_rf,
        Delta_S_static_2SWM=stat_vs_static,
    )
    results["kc1"] = dict(passed=kc1_pass, checks=kc1_checks)
    results["kc2"] = dict(passed=kc2_pass, checks=kc2_checks)
    results["kc3"] = dict(passed=kc3_pass, total_wall_min=total_min, cap_min=HARD_CAP_MIN)
    results["verdict"] = verdict
    results["total_wall_min"] = total_min

    out_path = Path("gate3_axis4_results.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n================ GATE 3 PROBE SUMMARY ================")
    print(f"Elapsed: {total_min:.2f} min / {HARD_CAP_MIN:.0f} min cap | Verdict: {verdict}")
    print(f"KC1 (Instrument): {kc1_pass} | {kc1_checks}")
    print(f"Split-half r: arm_demeaned={r_arm_demeaned:.4f}, per_arm={r_per_arm}, pooled={r_pooled:.4f}")
    print(f"2S-WM         : S={ev_2swm['mean_S']:.4f}, S_norm={ev_2swm['mean_S_norm']:.4f}, probe_R2={ev_2swm['mean_probe_R2']:.4f}")
    print(f"Joint-Reg-E2E : S={ev_joint['mean_S']:.4f}, S_norm={ev_joint['mean_S_norm']:.4f}, probe_R2={ev_joint['mean_probe_R2']:.4f}")
    print(f"Random-Frozen : S={ev_rf['mean_S']:.4f}, S_norm={ev_rf['mean_S_norm']:.4f}, probe_R2={ev_rf['mean_probe_R2']:.4f}")
    print(f"Delta(2S-Joint): mean={stat_vs_joint['mean']:+.4f}, t95=[{stat_vs_joint['t_ci_lb']:+.4f}, {stat_vs_joint['t_ci_ub']:+.4f}], perm_p={stat_vs_joint['perm_p_two_sided']:.4f}, boot95=[{stat_vs_joint['boot_ci_lb']:+.4f}, {stat_vs_joint['boot_ci_ub']:+.4f}]")
    print(f"Delta(2S-RF)   : mean={stat_vs_rf['mean']:+.4f}, t95=[{stat_vs_rf['t_ci_lb']:+.4f}, {stat_vs_rf['t_ci_ub']:+.4f}], perm_p={stat_vs_rf['perm_p_two_sided']:.4f}, boot95=[{stat_vs_rf['boot_ci_lb']:+.4f}, {stat_vs_rf['boot_ci_ub']:+.4f}]")
    print(f"Delta(2S-Stat) : mean={stat_vs_static['mean']:+.4f}, t95=[{stat_vs_static['t_ci_lb']:+.4f}, {stat_vs_static['t_ci_ub']:+.4f}], perm_p={stat_vs_static['perm_p_two_sided']:.4f}")
    print(f"Probe R2 diff  : mean={stat_r2_vs_joint['mean']:+.4f}, t95=[{stat_r2_vs_joint['t_ci_lb']:+.4f}, {stat_r2_vs_joint['t_ci_ub']:+.4f}], perm_p={stat_r2_vs_joint['perm_p_two_sided']:.4f}")
    print(f"KC2 (Effect)   : {kc2_pass} | {kc2_checks}")
    print(f"Saved raw JSON : {out_path.resolve()}")
    print("\n<<<RAW_JSON_BEGIN>>>")
    print(json.dumps(results))
    print("<<<RAW_JSON_END>>>")


if __name__ == "__main__":
    main()
