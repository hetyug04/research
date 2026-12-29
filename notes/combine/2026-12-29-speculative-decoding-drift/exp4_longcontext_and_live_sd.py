"""
Stage 4: Long-Context & Severe-Drift Evaluation + Ablations + TRUE Live End-to-End Speculative Decoding.

Tests our refined zero-backprop Three-Scale Natural-Parameter Residual Booster (`Trio-LogTilt`):
  1. FK-CMLLR       [ASR Gales 1998 + Filtering Fahrmeir 1992]: diagonal+bias Fisher-Kalman latent steering (2d params)
  2. Res-KDRM(tilt) [Nonparametric NW 1964 + Csiszar 1975]: vectorized GPU cosine-kernel log-density-ratio memory
  3. Res-LogCTS     [Universal Coding Veness 2012 / PPM]: support-safe log-space residual suffix tilt (d>=3)
                    + support expansion for out-of-window entities evicted from draft KV cache!

Regimes evaluated:
  Regime 1 (Long-Context KV-Budgeted Draft — MagicDec / TriForce setting, severe long-context collapse!):
    Target = Qwen/Qwen3-4B (FULL KV cache over ~1,600-tok custom API spec + 1,024-tok code/proof generation)
    Draft  = Qwen/Qwen3-0.6B with Sliding-Window KV (sink=32 + window=256)
    -> Also runs TRUE LIVE END-TO-END SPECULATIVE DECODING (real KV caches, real rollback, exact wall-clock tok/s,
       and exact 100% greedy token-match verification!) for Autoregressive, StaticDraft, TTS-LoRA, and Trio-LogTilt!
  Regime 2 (Qwen3-4B vs Qwen3-0.6B-Base, full KV, 2048-tok math_olympiad — cross-scale base drift)
  Regime 3 (DeepSeek-R1-Distill-Qwen-1.5B vs Qwen2.5-0.5B-Instruct, 2560-tok math_olympiad & bft_consensus,
            BOTH full-KV AND sliding-window-256 KV!)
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

# Rich ~1,600-token custom technical specification with invented module/class/error identifiers
# so long-context KV eviction genuinely causes severe draft drift when generating code/analysis!
LONG_SPEC_PROMPT = """You are implementing a strict runtime engine against the following internal specification for the **AetherLedger v4.7 Deterministic State-Machine Protocol**. You MUST use the exact symbol names, struct fields, error codes, invariants, and wire constants defined below—do NOT rename any identifier.

=== SECTION 1: CORE DATA TYPES & WIRE CONSTANTS ===
- Protocol Magic: `AETHER_WIRE_MAGIC = 0xAE74_0407`
- Epoch Quorum Threshold: `QUORUM_NUMERATOR = 2`, `QUORUM_DENOMINATOR = 3`, `BYZANTINE_SLACK_DELTA = 1`
- State Root Digest: `MerkleEpochDigest` (32-byte Blake3 hash over `(epoch_id, view_counter, parent_seal_hash, state_trie_root, receipt_accumulator_hash)`)
- Primary Transaction Envelope: `SignedLedgerEnvelope`:
  - `envelope_nonce: u64` (strictly monotonic per `origin_shard_key`)
  - `origin_shard_key: ShardPubKey32`
  - `target_vault_tag: VaultTag16`
  - `gas_ceiling_micro: u64` (must satisfy `gas_ceiling_micro <= MAX_BLOCK_GAS_MICRO = 48_000_000`)
  - `payload_opcode: LedgerOpcode` in `{OP_MINT_ESCROW = 0x11, OP_SETTLE_CHANNEL = 0x22, OP_SLASH_EQUIVOCATOR = 0x33, OP_ROTATE_EPOCH_KEYS = 0x44, OP_CHECKPOINT_SEAL = 0x55}`
  - `ed25519_sig: Signature64`
- Consensus Vote Object: `PipelinedSealVote`:
  - `vote_epoch: u64`
  - `vote_view: u64`
  - `candidate_digest: MerkleEpochDigest`
  - `validator_slot_id: u16` (0 <= slot < `ACTIVE_VALIDATOR_CAP = 128`)
  - `bls_partial_sig: BlsG1Point48`
  - `locked_qc_view: u64` (invariant: `locked_qc_view <= vote_view - 1`)

=== SECTION 2: ERROR CODES & REJECTION SEMANTICS ===
All state transitions return `Result<TransitionReceipt, AetherFaultCode>` where `AetherFaultCode` has exact variants:
1. `ERR_NONCE_REWIND_0101`: `envelope_nonce <= vault_state.last_committed_nonce[origin_shard_key]`
2. `ERR_GAS_CEILING_BREACH_0102`: `gas_ceiling_micro > MAX_BLOCK_GAS_MICRO` or `cumulative_block_gas + gas_ceiling_micro > MAX_BLOCK_GAS_MICRO`
3. `ERR_SIG_VERIFICATION_FAIL_0103`: invalid `ed25519_sig` over canonical domain-separated tag `"AETHER_V47_ENV"`
4. `ERR_INSUFFICIENT_ESCROW_0104`: `vault_state.escrow_balance[target_vault_tag] < settlement_amount + fee_micro`
5. `ERR_VIEW_REGRESSION_0201`: `PipelinedSealVote.vote_view < local_replica.highest_voted_view`
6. `ERR_LOCKED_QC_VIOLATION_0202`: candidate block does not extend `local_replica.locked_quorum_cert.block_digest` and `candidate.justify_qc.view <= local_replica.locked_quorum_cert.view`
7. `ERR_EQUIVOCATION_DETECTED_0203`: same `validator_slot_id` signed two distinct `candidate_digest` values at the same `(vote_epoch, vote_view)` -> must emit `EquivocationSlashProof` and enqueue `OP_SLASH_EQUIVOCATOR`
8. `ERR_QUORUM_UNDERWEIGHT_0204`: aggregated `bls_partial_sig` stake weight `< floor(total_active_stake * 2 / 3) + 1`
9. `ERR_CHECKPOINT_MISMATCH_0301`: `state_trie_root` disagrees with `CheckpointManifest.expected_root` at `epoch_id % CHECKPOINT_STRIDE_64 == 0`
10. `ERR_SHARD_KEY_FROZEN_0302`: `origin_shard_key` appears in `local_replica.slashed_key_tombstones`

=== SECTION 3: PIPELINED 3-CHAIN COMMIT RULE & VIEW-CHANGE PROTOCOL ===
AetherLedger v4.7 uses a 3-chain HotStuff-derived commit rule over `QuorumCertificate` (`qc_view`, `qc_digest`, `agg_bls_sig`, `signer_bitmap_128`):
- **Rule R1 (Prepare-Lock)**: When a replica observes a valid `QuorumCertificate` `qc1` for block `B1` (`B1.parent == B0`), it updates `highest_qc = max_by_view(highest_qc, qc1)`.
- **Rule R2 (Pre-Commit Lock)**: When a replica observes `B2` carrying `qc1` for `B1`, and forms `qc2` for `B2`, it sets `locked_quorum_cert = qc1` provided `qc1.qc_view > locked_quorum_cert.qc_view`.
- **Rule R3 (Direct 3-Chain Finality)**: When three consecutive views `v, v+1, v+2` satisfy `B3.parent == B2`, `B2.parent == B1`, `B3.justify_qc == qc2`, `B2.justify_qc == qc1`, and `qc3` is formed for `B3`, then `B1` and all its uncommitted ancestors are irrevocably finalized via `commit_finalized_prefix(B1)`.
- **View-Change Timeout (`PacemakerTimer`)**: If no `QuorumCertificate` advances `current_view` within `BASE_TIMEOUT_MS * (2 ** consecutive_timeouts)` (capped at `MAX_TIMEOUT_MS = 16_000`), the replica broadcasts `NewViewSyncMsg(next_view, highest_qc, validator_slot_id, timeout_sig)`. The designated leader for `next_view` (`slot = next_view % active_validator_count`) collects a `TimeoutCertificate` (`tc_view`, `high_qc_max`, `tc_agg_sig`) from quorum stake, sets `proposed_block.justify_qc = tc.high_qc_max`, and proposes `B_next`.

=== SECTION 4: ESCROW & SLASHING STATE TRANSITION INVARIANTS ===
- `OP_MINT_ESCROW`: credits `vault_state.escrow_balance[target_vault_tag] += mint_amount` iff `origin_shard_key == TREASURY_GOVERNANCE_KEY`, increments `vault_state.total_minted_supply`, and logs `EscrowMintEvent`.
- `OP_SETTLE_CHANNEL`: debits `escrow_balance[src_tag]` by `settlement_amount + fee_micro`, credits `escrow_balance[dst_tag]` by `settlement_amount`, routes `fee_micro` to `epoch_fee_pool`, and updates `receipt_accumulator_hash = blake3(receipt_accumulator_hash || canonical_receipt_bytes)`.
- `OP_SLASH_EQUIVOCATOR`: validates `EquivocationSlashProof(vote_a, vote_b)` verifying `vote_a.validator_slot_id == vote_b.validator_slot_id`, `vote_a.vote_view == vote_b.vote_view`, `vote_a.candidate_digest != vote_b.candidate_digest`, and both BLS partial signatures valid. Slashes `SLASH_PENALTY_BPS = 3500` (35%) of validator stake, inserts validator key into `slashed_key_tombstones`, and distributes `WHISTLEBLOWER_REWARD_BPS = 500` (5%) to the submitter.
- `OP_ROTATE_EPOCH_KEYS`: valid only when `block_height % EPOCH_LENGTH_256 == 0`; installs `pending_validator_set`, resets `view_counter = 0`, seals `CheckpointManifest`, and updates `MerkleEpochDigest`.
- `OP_CHECKPOINT_SEAL`: compacts committed log entries older than `current_height - RETENTION_WINDOW_512` into a `CheckpointManifest` verifiable against `ERR_CHECKPOINT_MISMATCH_0301`.

=== SECTION 5: REQUIRED TASK ===
Using the EXACT identifiers, constants, struct names, error codes (`ERR_*`), opcodes (`OP_*`), and 3-chain rules (`R1`, `R2`, `R3`) from Sections 1–4 above:
1. Write a complete Python reference implementation of `AetherReplicaEngine` with classes `SignedLedgerEnvelope`, `PipelinedSealVote`, `QuorumCertificate`, `TimeoutCertificate`, `EquivocationSlashProof`, and `CheckpointManifest`, implementing `apply_envelope()`, `on_receive_vote()`, `on_view_timeout()`, `commit_finalized_prefix()`, and `verify_equivocation_proof()` with full error-code handling (`ERR_NONCE_REWIND_0101` through `ERR_SHARD_KEY_FROZEN_0302`).
2. Follow the code with a step-by-step safety proof showing why Rule R2 (`locked_quorum_cert`) and Rule R3 (3-chain finality) prevent conflicting commits even under Byzantine equivocation, explicitly referencing every `ERR_*` guard and `PacemakerTimer` view change.
"""

PROMPTS_DRIFT = [
    (
        "math_olympiad",
        "Solve this competition math problem step by step, checking all cases thoroughly: "
        "Find all positive integers n such that n^2 + 2^n is a perfect square, OR prove there are finitely many and find all of them. "
        "Check small values carefully, analyze modular arithmetic obstructions, and verify every claim."
    ),
    (
        "bft_consensus",
        "Analyze and prove the safety and liveness of a Byzantine fault-tolerant state machine replication protocol with view changes, "
        "checkpointing, pipelined voting, and partial synchrony. Explicitly prove quorum intersection across arbitrary view changes, "
        "derive message complexity bounds, and trace three adversarial failure scenarios step by step."
    ),
]


# =====================================================================
# Clean Backprop-Free Cross-Field Adapters (Trio-LogTilt + Ablations)
# =====================================================================

class ScaledFisherKalmanCMLLR:
    """ASR Online CMLLR (Gales 1998) + Dynamic GLM EKF (Fahrmeir 1992): O(d) diagonal+bias latent observer."""
    def __init__(self, d, rho=0.996, proc_q=1e-3, init_p=3e-2, damp_rel=0.6, use_scale=True, max_rel_norm=0.22, device="cuda"):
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


class KernelLogTiltMemory:
    """
    Nonparametric Statistics (Nadaraya-Watson 1964) + Information Geometry (Csiszar 1975 I-Projection).
    Vectorized GPU episodic memory storing bidirectional log-density-ratios delta_s(v) = log((p+eps)/(q+eps))
    indexed by normalized draft hidden state h_hat_s.
    Supports optional support-expansion: returns extra high-delta retrieved token IDs not in draft top-M!
    """
    def __init__(self, d, capacity=2048, top_k_nn=16, sigma=0.30, gamma_time=0.9995, lam0=0.5, store_m=24, clip_d=5.0, tilt_scale=1.0, device="cuda"):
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
        m = cand_t.shape[0]
        if self.size == 0:
            return torch.zeros(m, device=self.device, dtype=torch.float32)
        hn = h_t.float()
        hn = hn / hn.norm().clamp_min(1e-6)
        sims = self.keys[:self.size] @ hn
        k = min(self.top_k_nn, self.size)
        top_sims, top_idx = torch.topk(sims, k)
        dist2 = (2.0 * (1.0 - top_sims)).clamp_min(0.0)
        dt = (self.step - self.timestamps[top_idx]).clamp_min(0.0)
        raw_w = torch.exp(-dist2 / (2.0 * self.sigma * self.sigma)) * (self.gamma_time ** dt)
        w_sum = raw_w.sum()
        if w_sum.item() < 1e-6:
            return torch.zeros(m, device=self.device, dtype=torch.float32)
        eff_w = raw_w / (self.lam0 + w_sum)
        nb_ids = self.stored_ids[top_idx]                       # [k, S]
        nb_d = self.stored_deltas[top_idx] * eff_w.unsqueeze(-1)
        matches = (nb_ids.unsqueeze(-1) == cand_t.view(1, 1, m))
        return self.tilt_scale * (matches.float() * nb_d.unsqueeze(-1)).sum(dim=(0, 1))

    @torch.no_grad()
    def query_full_logits(self, h_t, z_full, temp=1.0):
        """For TRUE LIVE SPECULATIVE DECODING: sparse scatter-add directly onto full [V] logits in O(k*S)!"""
        if self.size == 0:
            return z_full
        hn = h_t.float()
        hn = hn / hn.norm().clamp_min(1e-6)
        sims = self.keys[:self.size] @ hn
        k = min(self.top_k_nn, self.size)
        top_sims, top_idx = torch.topk(sims, k)
        dist2 = (2.0 * (1.0 - top_sims)).clamp_min(0.0)
        dt = (self.step - self.timestamps[top_idx]).clamp_min(0.0)
        raw_w = torch.exp(-dist2 / (2.0 * self.sigma * self.sigma)) * (self.gamma_time ** dt)
        w_sum = raw_w.sum()
        if w_sum.item() < 1e-6:
            return z_full
        eff_w = raw_w / (self.lam0 + w_sum)
        nb_ids = self.stored_ids[top_idx].reshape(-1)
        nb_d = (self.stored_deltas[top_idx] * eff_w.unsqueeze(-1)).reshape(-1) * (self.tilt_scale * temp)
        valid = nb_ids >= 0
        if not valid.any():
            return z_full
        z_out = z_full.float().clone()
        z_out.index_add_(0, nb_ids[valid], nb_d[valid])
        return z_out

    @torch.no_grad()
    def update(self, h_t, cand_t, p_S, q_base_S):
        self.step += 1
        hn = h_t.float()
        hn = hn / hn.norm().clamp_min(1e-6)
        self.keys[self.ptr] = hn
        self.timestamps[self.ptr] = float(self.step)
        pn = p_S / p_S.sum().clamp_min(1e-6)
        qn = q_base_S / q_base_S.sum().clamp_min(1e-6)
        eps = 1e-4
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
    Universal Data Compression (PPM/CTS) adapted to Support-Safe Natural-Parameter Log-Ratio Tilting!
    Key design (from Stage 2 & 3 break-points):
      - Only activates on exact suffix matches of depth d >= min_depth (default 3) so short noisy 1-2 grams
        never smear sharp peaks.
      - Seeded from the long prompt with strong positive boost for exact multi-token entity/API recall
        (even after the prompt has been evicted from a sliding-window draft KV cache!).
      - Updated online with exact residual log-density-ratios log((p+eps)/(q+eps)) from full oracle p_t!
      - Supports BOTH candidate-set lookup AND full-vocab sparse logit addition (rescuing out-of-top-M tokens!).
    """
    def __init__(self, min_depth=3, max_depth=8, gamma=0.996, clip_d=6.0, lam0=0.4, prompt_boost=4.0):
        self.min_d = min_depth
        self.max_d = max_depth
        self.gamma = gamma
        self.clip_d = clip_d
        self.lam0 = lam0
        self.prompt_boost = prompt_boost
        self.reset()

    def reset(self):
        # key -> [delta_sum_dict, count_N, last_step, is_prompt_only]
        self.nodes = {}
        self.step = 0

    def seed_prompt(self, prompt_tokens):
        """Seed suffix trie from prompt tokens so evicted long-context identifiers/phrases are recalled in O(1)."""
        n = len(prompt_tokens)
        for i in range(self.min_d, n):
            tok = int(prompt_tokens[i])
            for d in range(self.min_d, min(self.max_d, i) + 1):
                key = tuple(prompt_tokens[i - d : i])
                node = self.nodes.get(key)
                # Stronger boost for longer exact suffix matches (d=3 -> 0.5x, d>=5 -> 1.0x)
                b_val = self.prompt_boost * min(1.0, (d - self.min_d + 1) / 3.0)
                if node is None:
                    self.nodes[key] = [{tok: b_val}, 1.0, 0, True]
                else:
                    node[0][tok] = node[0].get(tok, 0.0) + b_val
                    node[1] += 1.0

    def query_dict(self, ctx):
        """Returns sparse dict {tok_id: log_ratio_tilt} from longest matching suffix d in [min_d..max_d]."""
        L = len(ctx)
        for d in range(min(self.max_d, L), self.min_d - 1, -1):
            node = self.nodes.get(tuple(ctx[L - d : L]))
            if node is not None and node[1] > 1e-4:
                if node[3]:
                    # Prompt-seeded static anchor (no temporal decay so distant prompt entities never expire!)
                    N_eff = node[1]
                    shrink = N_eff / (self.lam0 + N_eff)
                    scale = shrink / N_eff
                    return {v: val * scale for v, val in node[0].items()}
                else:
                    dt = self.step - node[2]
                    fac = self.gamma ** dt if dt > 0 else 1.0
                    N_eff = node[1] * fac
                    if N_eff > 1e-4:
                        shrink = N_eff / (self.lam0 + N_eff)
                        scale = shrink / N_eff
                        return {v: val * fac * scale for v, val in node[0].items()}
        return {}

    def query_on_candidates(self, ctx, cand_list, device):
        dd = self.query_dict(ctx)
        if not dd:
            return torch.zeros(len(cand_list), device=device, dtype=torch.float32)
        return torch.tensor([dd.get(v, 0.0) for v in cand_list], device=device, dtype=torch.float32)

    def apply_to_full_logits(self, ctx, z_full, temp=1.0):
        dd = self.query_dict(ctx)
        if not dd:
            return z_full
        z_out = z_full.float().clone()
        idx = torch.tensor(list(dd.keys()), dtype=torch.long, device=z_out.device)
        vals = torch.tensor([v * temp for v in dd.values()], dtype=torch.float32, device=z_out.device)
        z_out.index_add_(0, idx, vals)
        return z_out

    def update(self, ctx, cand_list, p_list, q_list):
        self.step += 1
        L = len(ctx)
        eps = 1e-4
        deltas = []
        for v, pv, qv in zip(cand_list, p_list, q_list):
            if pv > 0.01 or qv > 0.01:
                dv = max(-self.clip_d, min(self.clip_d, math.log((pv + eps) / (qv + eps))))
                if abs(dv) > 0.05:
                    deltas.append((v, dv))
        for d in range(self.min_d, min(self.max_d, L) + 1):
            key = tuple(ctx[L - d : L])
            node = self.nodes.get(key)
            if node is None or node[3]:
                # Replace prompt-only estimate with exact observed oracle residual once seen online
                self.nodes[key] = [{v: dv for v, dv in deltas}, 1.0, self.step, False]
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


class SimpleSuffixBaseline:
    """Established model-free 1-hot suffix lookup baseline (Prompt Lookup / SuffixDecoding style) for direct comparison."""
    def __init__(self, min_depth=3, max_depth=8, mix_alpha=0.6):
        self.min_d = min_depth
        self.max_d = max_depth
        self.mix_alpha = mix_alpha
        self.nodes = {}

    def seed_prompt(self, tokens):
        for i in range(self.min_d, len(tokens)):
            tok = int(tokens[i])
            for d in range(self.min_d, min(self.max_d, i) + 1):
                self.nodes[tuple(tokens[i - d : i])] = tok

    def predict(self, ctx, cand_list, q0_S):
        L = len(ctx)
        for d in range(min(self.max_d, L), self.min_d - 1, -1):
            tok = self.nodes.get(tuple(ctx[L - d : L]))
            if tok is not None:
                q_out = (1.0 - self.mix_alpha) * q0_S
                for idx, v in enumerate(cand_list):
                    if v == tok:
                        q_out[idx] = q_out[idx] + self.mix_alpha
                        break
                return q_out / q_out.sum().clamp_min(1e-12)
        return q0_S

    def update(self, ctx, true_tok):
        L = len(ctx)
        for d in range(self.min_d, min(self.max_d, L) + 1):
            self.nodes[tuple(ctx[L - d : L])] = int(true_tok)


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


class FixedShareNewsvendor:
    def __init__(self, M, eta=3.0, beta=0.03):
        self.M = M; self.eta = eta; self.beta = beta
        self.w = [1.0 / M] * M

    def combine(self, q_list):
        return newsvendor_waterfill(q_list, self.w)

    def update(self, q_list, p_target):
        losses = [0.5 * (qi - p_target).abs().sum().item() for qi in q_list]
        unnorm = [wi * math.exp(-self.eta * li) for wi, li in zip(self.w, losses)]
        s = sum(unnorm)
        post = [u / s for u in unnorm] if s > 1e-12 else [1.0 / self.M] * self.M
        self.w = [(1.0 - self.beta) * pj + self.beta / self.M for pj in post]


# =====================================================================
# Sliding-Window KV Draft Extraction (Simulating MagicDec / TriForce!)
# =====================================================================

@torch.no_grad()
def extract_draft_features(draft_model, full_ids, plen, G, sw_window=None, sink=32):
    """
    Extract draft hidden states h_t and top-TOPM logits for positions [plen-1 : plen+G-1].
    If sw_window is None: exact full-KV forward pass.
    If sw_window is int (e.g. 256): exact StreamingLLM/MagicDec sliding-window attention
    where position i attends ONLY to [0..sink-1] U [max(0, i-sw_window+1)..i]!
    """
    ids = full_ids.unsqueeze(0).to(DEVICE)
    L = ids.shape[1]
    if sw_window is None:
        out = draft_model(input_ids=ids, use_cache=False, output_hidden_states=True)
        d_hidden = out.hidden_states[-1][0, plen - 1 : plen + G - 1, :].detach().float().cpu()
        d_lg = out.logits[0, plen - 1 : plen + G - 1, :].detach()
        del out
    else:
        # Build exact 4D additive causal sliding-window mask [1, 1, L, L]
        q_idx = torch.arange(L, device=DEVICE).unsqueeze(1)  # [L, 1]
        k_idx = torch.arange(L, device=DEVICE).unsqueeze(0)  # [1, L]
        allowed = (k_idx <= q_idx) & ((k_idx < sink) | ((q_idx - k_idx) < sw_window))
        min_val = torch.finfo(DTYPE).min
        mask_4d = torch.where(allowed, torch.tensor(0.0, device=DEVICE, dtype=DTYPE), torch.tensor(min_val, device=DEVICE, dtype=DTYPE))
        mask_4d = mask_4d.unsqueeze(0).unsqueeze(0)
        try:
            out = draft_model(input_ids=ids, attention_mask=mask_4d, use_cache=False, output_hidden_states=True)
            d_hidden = out.hidden_states[-1][0, plen - 1 : plen + G - 1, :].detach().float().cpu()
            d_lg = out.logits[0, plen - 1 : plen + G - 1, :].detach()
            del out, mask_4d
        except Exception as e:
            print(f"  4D mask fallback ({e}), using chunked sliding-window extraction...", flush=True)
            del mask_4d
            torch.cuda.empty_cache()
            # Chunked exact fallback: step by 64 tokens with context [0..sink] + [s-sw_window..e]
            d_dim = draft_model.config.hidden_size
            d_hidden = torch.empty((G, d_dim), dtype=torch.float32)
            d_top_ids = torch.empty((G, TOPM), dtype=torch.int32)
            for s in range(0, G, 64):
                e = min(G, s + 64)
                abs_s = plen - 1 + s
                abs_e = plen - 1 + e
                win_start = max(sink, abs_s - sw_window)
                ctx_ids = torch.cat([full_ids[:sink], full_ids[win_start:abs_e]]).unsqueeze(0).to(DEVICE)
                out = draft_model(input_ids=ctx_ids, use_cache=False, output_hidden_states=True)
                n_take = e - s
                d_hidden[s:e] = out.hidden_states[-1][0, -n_take:, :].detach().float().cpu()
                _, idx = torch.topk(out.logits[0, -n_take:, :].float(), TOPM, dim=-1)
                d_top_ids[s:e] = idx.cpu().to(torch.int32)
                del out
            torch.cuda.empty_cache()
            return d_hidden, d_top_ids

    d_top_ids = torch.empty((G, TOPM), dtype=torch.int32)
    for s in range(0, G, 128):
        e = min(G, s + 128)
        _, idx = torch.topk(d_lg[s:e].float(), TOPM, dim=-1)
        d_top_ids[s:e] = idx.cpu().to(torch.int32)
    del d_lg
    torch.cuda.empty_cache()
    return d_hidden, d_top_ids


# =====================================================================
# Live TTS-LoRA Baseline (supports both full KV and sliding-window KV!)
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


def eval_tts_lora(draft_model, trace, stride=5, lr=3e-4, prox_lam=0.1, sw_window=None, sink=32, K=DRAFT_K, temp=TEMP_SAMPLE):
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
                if sw_window is not None:
                    # Sliding-window draft forward: [sink] + [recent sw_window] + [n_cand]
                    abs_s = plen + pos - 1
                    abs_e = plen + block_end - 1
                    win_start = max(sink, abs_s - sw_window)
                    inp = torch.cat([full_ids[:sink], full_ids[win_start:abs_e]]).unsqueeze(0)
                    blk_lg = draft_model(input_ids=inp, use_cache=False).logits[0, -n_cand:, :].float()
                else:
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

            if sw_window is None:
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
                w_len = sw_window if sw_window is not None else 512
                win_start = max(0, win_end - w_len)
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

    cmllr = kdrm = lcts = ssuf = nv = None

    if method_name == "SimpleSuffix(d>=3)":
        ssuf = SimpleSuffixBaseline(min_depth=3, max_depth=8, mix_alpha=0.6)
        ssuf.seed_prompt(full_list[:plen])
    elif method_name == "FK-CMLLR":
        cmllr = ScaledFisherKalmanCMLLR(d, device=DEVICE)
    elif method_name == "K-DRM(tilt)":
        kdrm = KernelLogTiltMemory(d, sigma=0.30, lam0=0.5, clip_d=5.0, device=DEVICE)
    elif method_name == "Log-CTS(d>=3)":
        lcts = LogSpaceSuffixTilt(min_depth=3, max_depth=8, clip_d=6.0, prompt_boost=4.0)
        lcts.seed_prompt(full_list[:plen])
    elif method_name == "Trio-LogTilt":
        cmllr = ScaledFisherKalmanCMLLR(d, device=DEVICE)
        kdrm = KernelLogTiltMemory(d, sigma=0.30, lam0=0.5, clip_d=5.0, device=DEVICE)
        lcts = LogSpaceSuffixTilt(min_depth=3, max_depth=8, clip_d=6.0, prompt_boost=4.0)
        lcts.seed_prompt(full_list[:plen])
    elif method_name == "Abl:KDRM+LogCTS":
        kdrm = KernelLogTiltMemory(d, sigma=0.30, lam0=0.5, clip_d=5.0, device=DEVICE)
        lcts = LogSpaceSuffixTilt(min_depth=3, max_depth=8, clip_d=6.0, prompt_boost=4.0)
        lcts.seed_prompt(full_list[:plen])
    elif method_name == "Abl:CMLLR+KDRM":
        cmllr = ScaledFisherKalmanCMLLR(d, device=DEVICE)
        kdrm = KernelLogTiltMemory(d, sigma=0.30, lam0=0.5, clip_d=5.0, device=DEVICE)
    elif method_name == "Abl:CMLLR+LogCTS":
        cmllr = ScaledFisherKalmanCMLLR(d, device=DEVICE)
        lcts = LogSpaceSuffixTilt(min_depth=3, max_depth=8, clip_d=6.0, prompt_boost=4.0)
        lcts.seed_prompt(full_list[:plen])
    elif method_name == "Trio+Newsvendor":
        cmllr = ScaledFisherKalmanCMLLR(d, device=DEVICE)
        kdrm = KernelLogTiltMemory(d, sigma=0.30, lam0=0.5, clip_d=5.0, device=DEVICE)
        lcts = LogSpaceSuffixTilt(min_depth=3, max_depth=8, clip_d=6.0, prompt_boost=4.0)
        lcts.seed_prompt(full_list[:plen])
        nv = FixedShareNewsvendor(M=3, eta=3.0, beta=0.03)

    greedy_rounds, round_exp_al, verified_gmatch, verified_alpha = [], [], [], []
    t_pred, t_upd, n_pred, n_upd = 0.0, 0.0, 0, 0

    def build_support(pos_idx, extra_ids=None):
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
        if extra_ids:
            for v in extra_ids:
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
        ctx = full_list[: plen + pos_idx]
        # Support-expansion from Log-CTS so evicted prompt tokens outside draft top-48 can be rescued!
        lcts_dict = lcts.query_dict(ctx) if lcts is not None else None
        extra_ids = list(lcts_dict.keys()) if lcts_dict else None
        cand, cand_t, W_S, h_t, z0_S, q0_S, p_t = build_support(pos_idx, extra_ids=extra_ids)

        torch.cuda.synchronize()
        ts = time.perf_counter()
        extras = {}

        if method_name == "StaticDraft":
            z_eff, q_S = z0_S, q0_S
        elif method_name == "SimpleSuffix(d>=3)":
            q_S = ssuf.predict(ctx, cand, q0_S)
            z_eff = q_S.clamp_min(1e-12).log()
        elif method_name == "FK-CMLLR":
            z_eff = z0_S + W_S @ cmllr.get_delta_h(h_t)
            q_S = F.softmax(z_eff / temp, dim=-1)
        elif method_name == "K-DRM(tilt)":
            z_eff = z0_S + temp * kdrm.query_on_candidates(h_t, cand_t)
            q_S = F.softmax(z_eff / temp, dim=-1)
        elif method_name == "Log-CTS(d>=3)":
            lt = torch.tensor([lcts_dict.get(v, 0.0) for v in cand], device=DEVICE, dtype=torch.float32) if lcts_dict else 0.0
            z_eff = z0_S + temp * lt
            q_S = F.softmax(z_eff / temp, dim=-1)
        elif method_name == "Abl:KDRM+LogCTS":
            z_k = z0_S + temp * kdrm.query_on_candidates(h_t, cand_t)
            q_k = F.softmax(z_k / temp, dim=-1)
            lt = torch.tensor([lcts_dict.get(v, 0.0) for v in cand], device=DEVICE, dtype=torch.float32) if lcts_dict else 0.0
            z_eff = z_k + temp * lt
            q_S = F.softmax(z_eff / temp, dim=-1)
            extras["q_stage1"] = q_k
        elif method_name == "Abl:CMLLR+KDRM":
            z_c = z0_S + W_S @ cmllr.get_delta_h(h_t)
            q_c = F.softmax(z_c / temp, dim=-1)
            z_eff = z_c + temp * kdrm.query_on_candidates(h_t, cand_t)
            q_S = F.softmax(z_eff / temp, dim=-1)
            extras["q_cmllr"] = q_c
        elif method_name == "Abl:CMLLR+LogCTS":
            z_c = z0_S + W_S @ cmllr.get_delta_h(h_t)
            q_c = F.softmax(z_c / temp, dim=-1)
            lt = torch.tensor([lcts_dict.get(v, 0.0) for v in cand], device=DEVICE, dtype=torch.float32) if lcts_dict else 0.0
            z_eff = z_c + temp * lt
            q_S = F.softmax(z_eff / temp, dim=-1)
            extras["q_cmllr"] = q_c
        elif method_name == "Trio-LogTilt":
            z_c = z0_S + W_S @ cmllr.get_delta_h(h_t)
            q_c = F.softmax(z_c / temp, dim=-1)
            z_ck = z_c + temp * kdrm.query_on_candidates(h_t, cand_t)
            q_ck = F.softmax(z_ck / temp, dim=-1)
            lt = torch.tensor([lcts_dict.get(v, 0.0) for v in cand], device=DEVICE, dtype=torch.float32) if lcts_dict else 0.0
            z_eff = z_ck + temp * lt
            q_S = F.softmax(z_eff / temp, dim=-1)
            extras["q_cmllr"] = q_c
            extras["q_ck"] = q_ck
        elif method_name == "Trio+Newsvendor":
            z_c = z0_S + W_S @ cmllr.get_delta_h(h_t)
            q_c = F.softmax(z_c / temp, dim=-1)
            z_ck = z_c + temp * kdrm.query_on_candidates(h_t, cand_t)
            q_ck = F.softmax(z_ck / temp, dim=-1)
            lt = torch.tensor([lcts_dict.get(v, 0.0) for v in cand], device=DEVICE, dtype=torch.float32) if lcts_dict else 0.0
            q_trio = F.softmax((z_ck + temp * lt) / temp, dim=-1)
            experts = [q0_S, q_ck, q_trio]
            q_S = nv.combine(experts)
            z_eff = q_S.clamp_min(1e-12).log()
            extras["q_cmllr"] = q_c
            extras["q_ck"] = q_ck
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
        if method_name != "StaticDraft":
            for k_idx, info, _, _ in block_cache[:n_in_cache]:
                cand, cand_t, W_S, h_t, z0_S, q0_S, p_t, q_S, _, extras = info
                ctx = full_list[: plen + k_idx]
                if method_name == "SimpleSuffix(d>=3)":
                    ssuf.update(ctx, int(t_argmax[k_idx].item()))
                elif method_name == "FK-CMLLR":
                    cmllr.update(h_t, W_S, p_t, q_S, temp=temp)
                elif method_name == "K-DRM(tilt)":
                    kdrm.update(h_t, cand_t, p_t, q0_S)
                elif method_name == "Log-CTS(d>=3)":
                    lcts.update(ctx, cand, p_t.cpu().tolist(), q0_S.cpu().tolist())
                elif method_name == "Abl:KDRM+LogCTS":
                    kdrm.update(h_t, cand_t, p_t, q0_S)
                    lcts.update(ctx, cand, p_t.cpu().tolist(), extras["q_stage1"].cpu().tolist())
                elif method_name == "Abl:CMLLR+KDRM":
                    cmllr.update(h_t, W_S, p_t, extras["q_cmllr"], temp=temp)
                    kdrm.update(h_t, cand_t, p_t, extras["q_cmllr"])
                elif method_name == "Abl:CMLLR+LogCTS":
                    cmllr.update(h_t, W_S, p_t, extras["q_cmllr"], temp=temp)
                    lcts.update(ctx, cand, p_t.cpu().tolist(), extras["q_cmllr"].cpu().tolist())
                elif method_name == "Trio-LogTilt":
                    cmllr.update(h_t, W_S, p_t, extras["q_cmllr"], temp=temp)
                    kdrm.update(h_t, cand_t, p_t, extras["q_cmllr"])
                    lcts.update(ctx, cand, p_t.cpu().tolist(), extras["q_ck"].cpu().tolist())
                elif method_name == "Trio+Newsvendor":
                    nv.update(extras["experts"], p_t)
                    cmllr.update(h_t, W_S, p_t, extras["q_cmllr"], temp=temp)
                    kdrm.update(h_t, cand_t, p_t, extras["q_cmllr"])
                    lcts.update(ctx, cand, p_t.cpu().tolist(), extras["q_ck"].cpu().tolist())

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


# =====================================================================
# TRUE LIVE END-TO-END SPECULATIVE DECODING (Real Target + Real Draft!)
# =====================================================================

def run_live_speculative_decoding(target, draft, prompt_ids, max_new_tokens=512, K=DRAFT_K, sw_window=256, sink=32, mode="static", ref_tokens=None):
    """
    True live end-to-end greedy speculative decoding with REAL target KV cache, REAL sliding-window draft,
    REAL autoregressive K-token drafting, REAL target parallel verification, and wall-clock timing!
    Verifies 100% lossless exact token equality against `ref_tokens` (pure target AR output)!
    """
    W_head = draft.lm_head.weight.detach()
    d = draft.config.hidden_size
    seq = prompt_ids[0].tolist()
    plen = len(seq)

    cmllr = kdrm = lcts = None
    lora_params = originals = opt = None
    pending_lora = []

    if mode == "trio":
        cmllr = ScaledFisherKalmanCMLLR(d, device=DEVICE)
        kdrm = KernelLogTiltMemory(d, sigma=0.30, lam0=0.5, clip_d=5.0, device=DEVICE)
        lcts = LogSpaceSuffixTilt(min_depth=3, max_depth=8, clip_d=6.0, prompt_boost=4.0)
        lcts.seed_prompt(seq)
    elif mode == "tts_lora":
        lora_params, originals = attach_lora(draft, rank=16, last_n_layers=8)
        opt = torch.optim.AdamW(lora_params, lr=3e-4, weight_decay=0.0)

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    # Prefill target KV cache
    with torch.no_grad():
        t_out = target(input_ids=prompt_ids, use_cache=True)
        t_pkv = t_out.past_key_values
        next_t_lg = t_out.logits[0, -1, :].float()
        first_tok = int(next_t_lg.argmax().item())
    seq.append(first_tok)

    rounds = 0
    accepted_total = 0
    draft_time_s = 0.0
    verify_time_s = 0.0
    adapt_time_s = 0.0

    try:
        while len(seq) - plen < max_new_tokens:
            rem = max_new_tokens - (len(seq) - plen)
            k_cur = min(K, rem)
            if k_cur <= 0:
                break

            # 1) REAL AUTOREGRESSIVE DRAFTING (K steps using sliding-window context [sink] + [recent sw_window]!)
            torch.cuda.synchronize()
            td0 = time.perf_counter()
            draft_toks = []
            draft_hs = []
            draft_q_cmllr_info = []
            cur_seq = list(seq)

            with torch.no_grad():
                # Build initial sliding-window KV for draft at start of round
                if len(cur_seq) > sink + sw_window:
                    d_ctx = cur_seq[:sink] + cur_seq[-sw_window:]
                else:
                    d_ctx = cur_seq
                d_inp = torch.tensor([d_ctx], device=DEVICE, dtype=torch.long)
                d_out = draft(input_ids=d_inp, use_cache=True, output_hidden_states=(mode == "trio"))
                d_pkv = d_out.past_key_values

                for step_k in range(k_cur):
                    lg = d_out.logits[0, -1, :].float()
                    if mode == "trio":
                        h_t = d_out.hidden_states[-1][0, -1, :].float()
                        dh = cmllr.get_delta_h(h_t)
                        # Apply FK-CMLLR + K-DRM(tilt) + Log-CTS directly on full logits (O(d) + sparse O(k*S)!)
                        lg_c = F.linear(h_t + dh, W_head.float())
                        lg_ck = kdrm.query_full_logits(h_t, lg_c, temp=TEMP_SAMPLE)
                        lg_eff = lcts.apply_to_full_logits(cur_seq, lg_ck, temp=TEMP_SAMPLE)
                        tok_k = int(lg_eff.argmax().item())
                        draft_hs.append(h_t.detach())
                        draft_q_cmllr_info.append((lg_c.detach(), lg_ck.detach()))
                    else:
                        tok_k = int(lg.argmax().item())

                    draft_toks.append(tok_k)
                    cur_seq.append(tok_k)
                    if step_k + 1 < k_cur:
                        d_out = draft(
                            input_ids=torch.tensor([[tok_k]], device=DEVICE, dtype=torch.long),
                            past_key_values=d_pkv, use_cache=True, output_hidden_states=(mode == "trio"),
                        )
                        d_pkv = d_out.past_key_values
                del d_pkv
            torch.cuda.synchronize()
            draft_time_s += time.perf_counter() - td0

            # 2) REAL TARGET PARALLEL VERIFICATION (scores [last_verified_tok] + draft_toks in 1 pass!)
            torch.cuda.synchronize()
            tv0 = time.perf_counter()
            verify_inp = torch.tensor([[seq[-1]] + draft_toks], device=DEVICE, dtype=torch.long)
            with torch.no_grad():
                v_out = target(input_ids=verify_inp, past_key_values=t_pkv, use_cache=True)
                v_logits = v_out.logits[0].float()  # [k_cur + 1, V]
                t_pkv = v_out.past_key_values

            # Exact greedy verification!
            a = 0
            while a < k_cur:
                t_tok = int(v_logits[a].argmax().item())
                if t_tok == draft_toks[a]:
                    a += 1
                else:
                    break
            # Next accepted/corrected token from target at position `a`
            bonus_or_corr_tok = int(v_logits[a].argmax().item())
            new_tokens = draft_toks[:a] + [bonus_or_corr_tok]
            # Roll back target KV cache: we added `1 + k_cur` tokens, keep `1 + a` (the new tokens minus bonus which feeds next!)
            # Wait: verify_inp was [seq[-1], d_0, ..., d_{k-1}] (len = 1+k_cur).
            # Next round will feed [new_tokens[-1], ...], so KV cache should end right BEFORE new_tokens[-1]!
            # Before verify, KV cache ended right BEFORE seq[-1] (len = len(seq) - 1).
            # After verify, KV cache has len = (len(seq) - 1) + 1 + k_cur = len(seq) + k_cur.
            # We want KV cache len = len(seq) + len(new_tokens) - 1 = len(seq) + a.
            # So remove (k_cur - a) tail entries!
            if k_cur - a > 0:
                t_pkv.crop(-(k_cur - a))
            torch.cuda.synchronize()
            verify_time_s += time.perf_counter() - tv0

            # 3) ONLINE ADAPTATION using the verified target logits v_logits[0 .. min(a, k_cur-1)]!
            torch.cuda.synchronize()
            ta0 = time.perf_counter()
            n_upd_pos = min(a + 1, k_cur)
            if mode == "trio":
                for j in range(n_upd_pos):
                    p_full = F.softmax(v_logits[j] / TEMP_SAMPLE, dim=-1)
                    tp_vals, tp_ids = torch.topk(p_full, TOPM)
                    lg_c, lg_ck = draft_q_cmllr_info[j]
                    _, dq_ids = torch.topk(lg_c, TOPM)
                    cand_t = torch.unique(torch.cat([tp_ids, dq_ids]))
                    p_S = p_full[cand_t]
                    q_c_S = F.softmax(lg_c[cand_t] / TEMP_SAMPLE, dim=-1)
                    q_ck_S = F.softmax(lg_ck[cand_t] / TEMP_SAMPLE, dim=-1)
                    W_S = W_head[cand_t].float()
                    h_t = draft_hs[j]
                    ctx_j = seq + draft_toks[:j]
                    cmllr.update(h_t, W_S, p_S, q_c_S, temp=TEMP_SAMPLE)
                    kdrm.update(h_t, cand_t, p_S, q_c_S)
                    lcts.update(ctx_j, cand_t.cpu().tolist(), p_S.cpu().tolist(), q_ck_S.cpu().tolist())
            elif mode == "tts_lora":
                for j in range(n_upd_pos):
                    p_full = F.softmax(v_logits[j] / TEMP_SAMPLE, dim=-1)
                    tp_vals, tp_ids = torch.topk(p_full, TOPM)
                    pending_lora.append((len(seq) + j, tp_ids.detach(), tp_vals.detach()))
                if (rounds + 1) % 5 == 0 and pending_lora:
                    opt.zero_grad(set_to_none=True)
                    all_seq_t = torch.tensor(seq + new_tokens, device=DEVICE, dtype=torch.long)
                    win_end = len(seq) + n_upd_pos
                    win_start = max(0, win_end - sw_window)
                    t_lg = draft(input_ids=all_seq_t[win_start:win_end].unsqueeze(0), use_cache=False).logits[0].float()
                    loss, cnt = 0.0, 0
                    for abs_pos, tid, tp in pending_lora:
                        rel = (abs_pos - 1) - win_start
                        if 0 <= rel < t_lg.shape[0]:
                            pn = tp / tp.sum().clamp_min(1e-6)
                            log_q = F.log_softmax(t_lg[rel] / TEMP_SAMPLE, dim=-1)[tid]
                            loss = loss - (pn * log_q).sum()
                            cnt += 1
                    if cnt > 0:
                        (loss / cnt).backward()
                        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                        opt.step()
                    pending_lora.clear()
            torch.cuda.synchronize()
            adapt_time_s += time.perf_counter() - ta0

            seq.extend(new_tokens)
            accepted_total += (1 + a)
            rounds += 1
            if bonus_or_corr_tok == target.config.eos_token_id:
                break
    finally:
        if originals is not None:
            for attn, attr, orig in originals:
                setattr(attn, attr, orig)
            del lora_params, opt
        del t_pkv
        gc.collect()
        torch.cuda.empty_cache()

    torch.cuda.synchronize()
    total_s = time.perf_counter() - t_start
    gen_toks = seq[plen : plen + max_new_tokens]
    exact_match = (gen_toks == ref_tokens[:len(gen_toks)]) if ref_tokens is not None else True
    return {
        "mode": mode, "gen_len": len(gen_toks), "rounds": rounds,
        "mean_al": round(accepted_total / max(1, rounds), 3),
        "total_s": round(total_s, 2), "tok_per_s": round(len(gen_toks) / max(1e-6, total_s), 2),
        "draft_s": round(draft_time_s, 2), "verify_s": round(verify_time_s, 2), "adapt_s": round(adapt_time_s, 2),
        "lossless_exact_match": exact_match,
    }


# =====================================================================
# MAIN EXECUTION
# =====================================================================

all_out = {}

# --- PART 1: Qwen3-4B (Regime 1 Long-Context SW-256 + Live SD + Regime 2 Qwen3-0.6B-Base) ---
print("\n================ PART 1: Qwen3-4B Regimes ================", flush=True)
tok_q3 = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
target_q3 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype=DTYPE, device_map="auto")
target_q3.eval()

def gen_q3_trace(name, text, max_new, enable_thinking=False):
    msgs = [{"role": "user", "content": text}]
    fmt = tok_q3.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    in_ids = tok_q3(fmt, return_tensors="pt").input_ids.to(DEVICE)
    plen = in_ids.shape[1]
    t0 = time.time()
    with torch.no_grad():
        out = target_q3.generate(in_ids, max_new_tokens=max_new, do_sample=False, use_cache=True, pad_token_id=tok_q3.eos_token_id)
        full_ids = out[0]
        G = full_ids.shape[0] - plen
        dt = time.time() - t0
        print(f"[{name}] Qwen3-4B generated {G} tokens (prompt={plen}) in {dt:.1f}s ({G/dt:.2f} tok/s AR)", flush=True)
        t_out = target_q3(input_ids=full_ids.unsqueeze(0), use_cache=False)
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
    return {"name": name, "full_ids": full_ids.cpu(), "prompt_len": plen, "gen_len": G,
            "t_top_ids": t_top_ids, "t_top_pT": t_top_pT, "t_argmax": t_argmax, "ar_tok_s": round(G / dt, 2)}

tr_longspec = gen_q3_trace("aether_longspec", LONG_SPEC_PROMPT, max_new=1536, enable_thinking=False)
tr_q3_math = gen_q3_trace("math_olympiad", PROMPTS_DRIFT[0][1], max_new=2048, enable_thinking=True)

# Load Qwen3-0.6B alongside Qwen3-4B (9.2GB total, fits on T4 15.6GB!) for TRUE LIVE END-TO-END SD first!
draft_q3 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=DTYPE, device_map="auto")
draft_q3.eval()

print("\n>>> TRUE LIVE END-TO-END SPECULATIVE DECODING (Qwen3-4B target vs Qwen3-0.6B SW-256 draft, 512 tokens) <<<", flush=True)
p_ids_live = tr_longspec["full_ids"][: tr_longspec["prompt_len"]].unsqueeze(0).to(DEVICE)
ref_512 = tr_longspec["full_ids"][tr_longspec["prompt_len"] : tr_longspec["prompt_len"] + 512].tolist()
# Pure AR baseline timing for exact same 512 tokens:
torch.cuda.synchronize()
t_ar0 = time.perf_counter()
with torch.no_grad():
    ar_out = target_q3.generate(p_ids_live, max_new_tokens=512, do_sample=False, use_cache=True, pad_token_id=tok_q3.eos_token_id)
torch.cuda.synchronize()
t_ar_s = time.perf_counter() - t_ar0
print(f"Pure AR (Qwen3-4B): 512 toks in {t_ar_s:.2f}s ({512/t_ar_s:.2f} tok/s)", flush=True)

live_results = [{"mode": "pure_ar", "gen_len": 512, "total_s": round(t_ar_s, 2), "tok_per_s": round(512/t_ar_s, 2), "mean_al": 1.0}]
for mode in ("static", "tts_lora", "trio"):
    lr = run_live_speculative_decoding(target_q3, draft_q3, p_ids_live, max_new_tokens=512, K=DRAFT_K, sw_window=256, sink=32, mode=mode, ref_tokens=ref_512)
    live_results.append(lr)
    print(f"LIVE SD [{mode:<8}]: AL={lr['mean_al']:.3f} | {lr['tok_per_s']:5.2f} tok/s ({lr['total_s']}s: draft={lr['draft_s']}s, verify={lr['verify_s']}s, adapt={lr['adapt_s']}s) | exact_match={lr['lossless_exact_match']}", flush=True)
all_out["live_sd_longspec_sw256"] = live_results

# Free Qwen3-4B before full 1536/2048 ablation tables
del target_q3
gc.collect()
torch.cuda.empty_cache()

ABL_METHODS = [
    "StaticDraft",
    "SimpleSuffix(d>=3)",
    "FK-CMLLR",
    "K-DRM(tilt)",
    "Log-CTS(d>=3)",
    "Abl:CMLLR+KDRM",
    "Abl:CMLLR+LogCTS",
    "Abl:KDRM+LogCTS",
    "Trio-LogTilt",
    "Trio+Newsvendor",
]

def run_table(tag, draft_model, tr, sw_window=None):
    W_h = draft_model.lm_head.weight.detach()
    b_h = draft_model.lm_head.bias.detach() if getattr(draft_model.lm_head, "bias", None) is not None else None
    d_h, d_ids = extract_draft_features(draft_model, tr["full_ids"], tr["prompt_len"], tr["gen_len"], sw_window=sw_window)
    # Check how often target top-1 is outside draft top-48 (support-eviction diagnostic!)
    G = tr["gen_len"]
    in_top48 = (d_ids == tr["t_argmax"].unsqueeze(-1)).any(dim=-1).float().mean().item()
    print(f"\n--- {tag} (G={G}, SW={sw_window}, target_top1_in_draft_top48={in_top48:.4f}) ---", flush=True)
    print(f"{'Method':<20} | {'GrdAL':>5} {'GrdM':>6} | {'SmpAL':>5} {'Alp.6':>6} | {'Pred(us)':>8} {'Upd/R(us)':>10} | {'Win GrdAL (512-tok)'}", flush=True)
    print("-" * 106, flush=True)
    rows = []
    for m in ABL_METHODS:
        r = eval_adapter(m, tr, d_h, d_ids, W_h, b_h)
        rows.append(r)
        print(f"{r['method']:<20} | {r['greedy_al']:5.2f} {r['greedy_match']:6.4f} | {r['sample_al']:5.2f} {r['alpha_06']:6.4f} | {r['pred_us']:8.1f} {r['upd_us_per_round']:10.1f} | {r['win_gal']}", flush=True)
    rl = eval_tts_lora(draft_model, tr, stride=5, lr=3e-4, prox_lam=0.1, sw_window=sw_window)
    rows.append(rl)
    print(f"{rl['method']:<20} | {rl['greedy_al']:5.2f} {rl['greedy_match']:6.4f} | {rl['sample_al']:5.2f} {rl['alpha_06']:6.4f} | {rl['pred_us']:8.1f} {rl['upd_us_per_round']:10.1f} | {rl['win_gal']} (step={rl['raw_step_ms']}ms)", flush=True)
    del d_h, d_ids
    gc.collect()
    torch.cuda.empty_cache()
    return rows

all_out["longspec_q3_06b_sw256"] = run_table("AetherLongSpec | Qwen3-0.6B (SW-256)", draft_q3, tr_longspec, sw_window=256)
all_out["longspec_q3_06b_full"] = run_table("AetherLongSpec | Qwen3-0.6B (Full KV)", draft_q3, tr_longspec, sw_window=None)

del draft_q3
gc.collect()
torch.cuda.empty_cache()

# Regime 2: Qwen3-0.6B-Base on math_olympiad (full KV) and aether_longspec (SW-256)
draft_q3b = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=DTYPE, device_map="auto")
draft_q3b.eval()
all_out["math_q3_06b_base_full"] = run_table("MathOlympiad | Qwen3-0.6B-Base (Full KV)", draft_q3b, tr_q3_math, sw_window=None)
all_out["longspec_q3_06b_base_sw256"] = run_table("AetherLongSpec | Qwen3-0.6B-Base (SW-256)", draft_q3b, tr_longspec, sw_window=256)
del draft_q3b
gc.collect()
torch.cuda.empty_cache()

# --- PART 2: DeepSeek-R1-Distill-Qwen-1.5B vs Qwen2.5-0.5B-Instruct (SW-256 & Full KV) ---
print("\n================ PART 2: DeepSeek-R1-1.5B vs Qwen2.5-0.5B-Instruct ================", flush=True)
tok_r1 = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
target_r1 = AutoModelForCausalLM.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", dtype=DTYPE, device_map="auto")
target_r1.eval()

r1_traces = []
for pname, ptext in PROMPTS_DRIFT:
    msgs = [{"role": "user", "content": ptext}]
    fmt = tok_r1.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    in_ids = tok_r1(fmt, return_tensors="pt").input_ids.to(DEVICE)
    plen = in_ids.shape[1]
    t0 = time.time()
    with torch.no_grad():
        out = target_r1.generate(in_ids, max_new_tokens=2048, do_sample=False, use_cache=True, pad_token_id=tok_r1.eos_token_id)
        full_ids = out[0]
        G = full_ids.shape[0] - plen
        print(f"[R1-{pname}] Generated {G} tokens in {time.time()-t0:.1f}s", flush=True)
        t_out = target_r1(input_ids=full_ids.unsqueeze(0), use_cache=False)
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
    r1_traces.append({"name": pname, "full_ids": full_ids.cpu(), "prompt_len": plen, "gen_len": G,
                      "t_top_ids": t_top_ids, "t_top_pT": t_top_pT, "t_argmax": t_argmax})

del target_r1
gc.collect()
torch.cuda.empty_cache()

draft_q25 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=DTYPE, device_map="auto")
draft_q25.eval()
for tr in r1_traces:
    all_out[f"r1_{tr['name']}_sw256"] = run_table(f"R1-{tr['name']} | Qwen2.5-0.5B (SW-256)", draft_q25, tr, sw_window=256)
    all_out[f"r1_{tr['name']}_full"] = run_table(f"R1-{tr['name']} | Qwen2.5-0.5B (Full KV)", draft_q25, tr, sw_window=None)

print("\n=== STAGE 4 COMPLETE JSON ===", flush=True)
print(json.dumps(all_out, indent=2), flush=True)
