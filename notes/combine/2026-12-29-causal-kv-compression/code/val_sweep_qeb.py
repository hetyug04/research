"""Fast val subset sweep (4 LM passages + 4 retrieval haystacks = 16 queries)
for QEB-CQ variants, checking speed (ms/blk), LM KL, Agree, and Retrieval."""

import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

os.environ["TQDM_DISABLE"] = "1"
torch.set_num_threads(6)

from kv_harness import (
    load_model_and_info,
    StreamingKVRunner,
)
from baselines import (
    SplitEvaluator,
    make_eviction_compressor,
    make_expected_attention_compressor,
    print_result,
)
from qeb_cq import make_qeb_cq_compressor

model, tok, info = load_model_and_info()
runner = StreamingKVRunner(info)
ev = SplitEvaluator(runner, tok, "val", n_lm_passages=4, n_ret_haystacks=4)

configs = [
    # Key baselines on exact same 4+4 val subset for apples-to-apples comparison
    ("BASE:h2o_unif", make_eviction_compressor("h2o", False)),
    ("BASE:expected_attn_unif", make_expected_attention_compressor(False)),
    # 1. Sweep eta_needle in Two-Component G_r (spectral_tail + pivoted_chol + ridge_quad)
    ("qeb_spec_eta0.00_rq", make_qeb_cq_compressor(eta_needle=0.00, alloc="spectral_tail", selector="pivoted_chol", synthesizer="ridge_quad", lam_w=0.3, lam_v=0.3)),
    ("qeb_spec_eta0.15_rq", make_qeb_cq_compressor(eta_needle=0.15, alloc="spectral_tail", selector="pivoted_chol", synthesizer="ridge_quad", lam_w=0.3, lam_v=0.3)),
    ("qeb_spec_eta0.30_rq", make_qeb_cq_compressor(eta_needle=0.30, alloc="spectral_tail", selector="pivoted_chol", synthesizer="ridge_quad", lam_w=0.3, lam_v=0.3)),
    ("qeb_spec_eta0.50_rq", make_qeb_cq_compressor(eta_needle=0.50, alloc="spectral_tail", selector="pivoted_chol", synthesizer="ridge_quad", lam_w=0.3, lam_v=0.3)),
    # 2. Compare mass_power=0.5 (stronger protection for low-local-mass retrieval heads!)
    ("qeb_spec_eta0.30_mp0.5", make_qeb_cq_compressor(eta_needle=0.30, mass_power=0.5, alloc="spectral_tail", selector="pivoted_chol", synthesizer="ridge_quad", lam_w=0.3, lam_v=0.3)),
    ("qeb_spec_eta0.30_mp0.0", make_qeb_cq_compressor(eta_needle=0.30, mass_power=0.0, alloc="spectral_tail", selector="pivoted_chol", synthesizer="ridge_quad", lam_w=0.3, lam_v=0.3)),
    # 3. Compare Allocators & Selectors at eta=0.30, mp=0.5
    ("qeb_cholglob_eta0.30_mp0.5", make_qeb_cq_compressor(eta_needle=0.30, mass_power=0.5, alloc="chol_global", selector="pivoted_chol", synthesizer="ridge_quad", lam_w=0.3, lam_v=0.3)),
    ("qeb_dppG_eta0.30_mp0.5", make_qeb_cq_compressor(eta_needle=0.30, mass_power=0.5, alloc="spectral_tail", selector="dpp_on_G", synthesizer="ridge_quad", lam_w=0.3, lam_v=0.3)),
    ("qeb_unif_eta0.30_mp0.5", make_qeb_cq_compressor(eta_needle=0.30, mass_power=0.5, alloc="uniform", selector="pivoted_chol", synthesizer="ridge_quad", lam_w=0.3, lam_v=0.3)),
    # 4. Compare Synthesizers on same G_r landmarks (eta=0.30, mp=0.5)
    ("qeb_spec_evict", make_qeb_cq_compressor(eta_needle=0.30, mass_power=0.5, alloc="spectral_tail", selector="pivoted_chol", synthesizer="evict")),
    ("qeb_spec_rq_lam1.0", make_qeb_cq_compressor(eta_needle=0.30, mass_power=0.5, alloc="spectral_tail", selector="pivoted_chol", synthesizer="ridge_quad", lam_w=1.0, lam_v=1.0)),
    ("qeb_spec_imp_qbg", make_qeb_cq_compressor(eta_needle=0.30, mass_power=0.5, alloc="spectral_tail", selector="pivoted_chol", synthesizer="impulse_qbg")),
    ("qeb_spec_imp_tome", make_qeb_cq_compressor(eta_needle=0.30, mass_power=0.5, alloc="spectral_tail", selector="pivoted_chol", synthesizer="impulse_tome")),
]

for rate in (8, 16):
    print(f"\n=== VAL SUBSET SWEEP AT R={rate} ===", flush=True)
    for name, comp in configs:
        r = ev.evaluate(name, comp, rate=rate)
        print_result(r)
