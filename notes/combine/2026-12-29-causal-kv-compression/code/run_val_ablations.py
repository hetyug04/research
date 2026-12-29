"""
Full validation verification & component ablation study on ALL 10 val LM passages
and ALL 8 val retrieval haystacks (32 queries) at both R=8 and R=16.
Matches the exact val split of val_baselines.json for strict apples-to-apples comparison.
"""

import json
import os
import torch

os.environ["TQDM_DISABLE"] = "1"

from kv_harness import load_model_and_info, StreamingKVRunner
from baselines import SplitEvaluator, print_result
from qeb_dpp_quad import make_qeb_dpp_quad

model, tok, info = load_model_and_info()
runner = StreamingKVRunner(info)
ev = SplitEvaluator(runner, tok, "val", n_lm_passages=10, n_ret_haystacks=8)

# Warm up Numba JIT
_ = runner.stream_sequence(ev.lm_passages[0][:200], make_qeb_dpp_quad(), rate=8, verify_budget=True)

BASE_KW = dict(
    alloc="spectral_tail",
    selector="dpp",
    synthesizer="ridge_quad",
    alpha_cov=0.5,
    use_pre_rope_lev=True,
    use_pre_rope_kernel=True,
    use_ea_obs=True,
    use_eb_prior=True,
    use_ema_prior=True,
    use_global_probe_weights=True,
    mass_floor=0.04,
    mass_power=0.5,
    dpp_lam=0.05,
    lam_w=0.4,
    lam_v=0.4,
    w_min=1.0,
    w_max=20.0,
    iso_factor=0.15,
    fit_values=True,
    safeguard=True,
    max_per_head=64,
)

configs = [
    ("QEB-DPP-Quad (mp=0.5)", make_qeb_dpp_quad(**BASE_KW)),
    ("QEB-DPP-Quad (mp=0.75)", make_qeb_dpp_quad(**{**BASE_KW, "mass_power": 0.75})),
    # Leave-one-out component ablations from QEB-DPP-Quad (mp=0.5)
    ("ABL: -SpectralTail (unif)", make_qeb_dpp_quad(**{**BASE_KW, "alloc": "uniform"})),
    ("ABL: -DPP (topk)", make_qeb_dpp_quad(**{**BASE_KW, "selector": "topk"})),
    ("ABL: -EB_Prior (realQ)", make_qeb_dpp_quad(**{**BASE_KW, "use_eb_prior": False, "use_ema_prior": False})),
    ("ABL: -Baseband (postRoPE)", make_qeb_dpp_quad(**{**BASE_KW, "use_pre_rope_lev": False, "use_pre_rope_kernel": False})),
    ("ABL: -Quadrature (evict)", make_qeb_dpp_quad(**{**BASE_KW, "synthesizer": "evict"})),
    ("ABL: -ValueFit (beta_only)", make_qeb_dpp_quad(**{**BASE_KW, "fit_values": False})),
    ("ALT: Imp+QuenchedBG", make_qeb_dpp_quad(**{**BASE_KW, "synthesizer": "imp_qbg"})),
]

all_res = []
for rate in (8, 16):
    print(f"\n=== FULL VAL ABLATIONS AT R={rate} ===", flush=True)
    for name, comp in configs:
        r = ev.evaluate(name, comp, rate=rate)
        print_result(r)
        all_res.append(r)

out_path = os.path.join(os.path.dirname(__file__), "val_ablations.json")
with open(out_path, "w") as f:
    json.dump(all_res, f, indent=2)
print("Saved:", out_path)
