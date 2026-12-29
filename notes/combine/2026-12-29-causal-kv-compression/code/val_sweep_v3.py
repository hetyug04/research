"""Fast val exploration of QEB-DPP-Quad on 6 LM passages + 8 retrieval haystacks (32 queries)."""

import os
import time
import numpy as np
import torch

os.environ["TQDM_DISABLE"] = "1"

from kv_harness import load_model_and_info, StreamingKVRunner
from baselines import SplitEvaluator, make_eviction_compressor, make_expected_attention_compressor, print_result
from qeb_dpp_quad import make_qeb_dpp_quad

model, tok, info = load_model_and_info()
runner = StreamingKVRunner(info)
ev = SplitEvaluator(runner, tok, "val", n_lm_passages=6, n_ret_haystacks=8)

# Warm up Numba JIT on 1 tiny call so ms/blk timings are accurate!
_ = runner.stream_sequence(ev.lm_passages[0][:200], make_qeb_dpp_quad(), rate=8, verify_budget=True)

configs = [
    # Baselines on exact same val subset
    ("BASE:h2o_unif", make_eviction_compressor("h2o", False)),
    ("BASE:expected_attn_unif", make_expected_attention_compressor(False)),
    # 1. Core QEB-DPP-Quad: pre-RoPE baseband vs post-RoPE leverage/kernel
    ("qeb_postK_rquad", make_qeb_dpp_quad(use_pre_rope_lev=False, use_pre_rope_kernel=False, alpha_cov=0.5)),
    ("qeb_preLev_rquad", make_qeb_dpp_quad(use_pre_rope_lev=True, use_pre_rope_kernel=False, alpha_cov=0.5)),
    ("qeb_preBoth_rquad", make_qeb_dpp_quad(use_pre_rope_lev=True, use_pre_rope_kernel=True, alpha_cov=0.5)),
    # 2. Synthesizer head-to-head on exact same Spectral-DPP landmarks (preLev)
    ("qeb_preLev_evict", make_qeb_dpp_quad(use_pre_rope_lev=True, synthesizer="evict", alpha_cov=0.5)),
    ("qeb_preLev_imp_qbg", make_qeb_dpp_quad(use_pre_rope_lev=True, synthesizer="imp_qbg", alpha_cov=0.5)),
    ("qeb_preLev_imp_tome", make_qeb_dpp_quad(use_pre_rope_lev=True, synthesizer="imp_tome", alpha_cov=0.5)),
    # 3. Needle-allocation boost & alpha_cov trade-off
    ("qeb_preLev_a0.35_rq", make_qeb_dpp_quad(use_pre_rope_lev=True, alpha_cov=0.35)),
    ("qeb_preLev_a0.65_rq", make_qeb_dpp_quad(use_pre_rope_lev=True, alpha_cov=0.65)),
    ("qeb_preLev_nmix0.5_rq", make_qeb_dpp_quad(use_pre_rope_lev=True, alpha_cov=0.5, needle_eig_mix=0.5)),
    ("qeb_preLev_nmix1.5_rq", make_qeb_dpp_quad(use_pre_rope_lev=True, alpha_cov=0.5, needle_eig_mix=1.5)),
    ("qeb_preLev_mp0.5_rq", make_qeb_dpp_quad(use_pre_rope_lev=True, alpha_cov=0.5, mass_power=0.5)),
    # 4. Key component ablations (DPP vs topk, spectral vs uniform, EB prior vs real-only, w_min=1 vs 0.5)
    ("ABL:topk_instead_dpp", make_qeb_dpp_quad(use_pre_rope_lev=True, selector="topk", alpha_cov=0.5)),
    ("ABL:uniform_alloc", make_qeb_dpp_quad(use_pre_rope_lev=True, alloc="uniform", alpha_cov=0.5)),
    ("ABL:no_eb_prior", make_qeb_dpp_quad(use_pre_rope_lev=True, use_eb_prior=False, alpha_cov=0.5)),
    ("ABL:wmin0.5_no_iso", make_qeb_dpp_quad(use_pre_rope_lev=True, w_min=0.5, iso_factor=0.0, alpha_cov=0.5)),
]

print("\n=== VAL SWEEP V3 AT R=8 ===", flush=True)
for name, comp in configs:
    r = ev.evaluate(name, comp, rate=8)
    print_result(r)
