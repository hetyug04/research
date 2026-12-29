"""Fast val sweep v4: testing max_per_head (24 vs 48 vs 64), preBoth vs preLev,
and R=8 + R=16 performance on 6 LM passages + 8 retrieval haystacks (32 queries)."""

import os
import torch

os.environ["TQDM_DISABLE"] = "1"

from kv_harness import load_model_and_info, StreamingKVRunner
from baselines import SplitEvaluator, print_result
from qeb_dpp_quad import make_qeb_dpp_quad

model, tok, info = load_model_and_info()
runner = StreamingKVRunner(info)
ev = SplitEvaluator(runner, tok, "val", n_lm_passages=6, n_ret_haystacks=8)

# Warmup Numba JIT
_ = runner.stream_sequence(ev.lm_passages[0][:200], make_qeb_dpp_quad(), rate=8, verify_budget=True)

configs = [
    ("preBoth_cap24_mp1.0", make_qeb_dpp_quad(use_pre_rope_lev=True, use_pre_rope_kernel=True, max_per_head=24, mass_power=1.0)),
    ("preBoth_cap48_mp1.0", make_qeb_dpp_quad(use_pre_rope_lev=True, use_pre_rope_kernel=True, max_per_head=48, mass_power=1.0)),
    ("preBoth_cap64_mp1.0", make_qeb_dpp_quad(use_pre_rope_lev=True, use_pre_rope_kernel=True, max_per_head=64, mass_power=1.0)),
    ("preBoth_cap64_mp0.75", make_qeb_dpp_quad(use_pre_rope_lev=True, use_pre_rope_kernel=True, max_per_head=64, mass_power=0.75)),
    ("preBoth_cap64_mp0.5", make_qeb_dpp_quad(use_pre_rope_lev=True, use_pre_rope_kernel=True, max_per_head=64, mass_power=0.5)),
    ("preLev_cap64_mp1.0", make_qeb_dpp_quad(use_pre_rope_lev=True, use_pre_rope_kernel=False, max_per_head=64, mass_power=1.0)),
    ("preBoth_cap64_lam0.5", make_qeb_dpp_quad(use_pre_rope_lev=True, use_pre_rope_kernel=True, max_per_head=64, mass_power=1.0, lam_w=0.5, lam_v=0.5)),
    ("preBoth_cap64_evict", make_qeb_dpp_quad(use_pre_rope_lev=True, use_pre_rope_kernel=True, max_per_head=64, mass_power=1.0, synthesizer="evict")),
    ("preBoth_cap64_impqbg", make_qeb_dpp_quad(use_pre_rope_lev=True, use_pre_rope_kernel=True, max_per_head=64, mass_power=1.0, synthesizer="imp_qbg")),
]

for rate in (8, 16):
    print(f"\n=== VAL SWEEP V4 AT R={rate} ===", flush=True)
    for name, comp in configs:
        r = ev.evaluate(name, comp, rate=rate)
        print_result(r)
