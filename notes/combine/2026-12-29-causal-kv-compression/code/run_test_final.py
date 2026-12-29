"""
FINAL HELD-OUT TEST EVALUATION (touched ONCE after freezing configurations on val!).
Strictly disjoint test split:
  - 20 WikiText-103 test passages (seq_len=1028 -> 15,440 next-token predictions/rate)
  - 16 WikiText-103 test haystacks x 4 hidden facts = 64 retrieval queries (disjoint entities)
Reports per-passage / per-query uncertainty (mean +/- SE), paired deltas with
95% bootstrap CIs (10,000 resamples), paired win rates, and compression wall-clock overhead.
"""

import json
import math
import os
import time
import numpy as np
import torch

os.environ["TQDM_DISABLE"] = "1"

from kv_harness import load_model_and_info, StreamingKVRunner, identity_compressor, kl_and_agree
from baselines import (
    SplitEvaluator,
    make_eviction_compressor,
    make_expected_attention_compressor,
    make_compactor_leverage_compressor,
    make_key_merge_compressor,
    make_paper_proxy_compressor,
    print_result,
)
from qeb_dpp_quad import make_qeb_dpp_quad


def bootstrap_paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 12345):
    """Paired delta (a - b), relative % change (a - b)/mean(b), 95% bootstrap CI, and win rate."""
    rng = np.random.RandomState(seed)
    diff = a - b
    n = len(diff)
    idx = rng.randint(0, n, size=(n_boot, n))
    boot_diff = diff[idx].mean(axis=1)
    boot_rel = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) / np.maximum(np.abs(b[idx].mean(axis=1)), 1e-12) * 100.0
    lo_d, hi_d = np.percentile(boot_diff, [2.5, 97.5])
    lo_r, hi_r = np.percentile(boot_rel, [2.5, 97.5])
    return {
        "delta_mean": float(diff.mean()),
        "delta_ci95": [float(lo_d), float(hi_d)],
        "rel_pct": float((a.mean() - b.mean()) / max(abs(b.mean()), 1e-12) * 100.0),
        "rel_ci95": [float(lo_r), float(hi_r)],
        "wins_lower": int(np.sum(a < b)),
        "wins_higher": int(np.sum(a > b)),
        "ties": int(np.sum(a == b)),
        "n": int(n),
    }


def main():
    model, tok, info = load_model_and_info()
    runner = StreamingKVRunner(info)

    # First verify R=1 identity check on test passage 0
    ev = SplitEvaluator(runner, tok, "test", n_lm_passages=20, n_ret_haystacks=16)

    # Measure bare model streaming forward speed (without compression) for overhead comparison
    t0 = time.perf_counter()
    res_id = runner.stream_sequence(ev.lm_passages[0], identity_compressor, rate=1, verify_budget=True)
    fwd_s = time.perf_counter() - t0
    kl_id, ag_id = kl_and_agree(ev.lm_ref_logits[0], res_id["logits"], start_pos=256)
    print(f"[test] R=1 identity sanity: KL*1e3={kl_id:.6f}, Agree={ag_id:.2f}%, "
          f"1028-tok streaming forward={fwd_s*1000:.1f} ms ({fwd_s*1000/16:.1f} ms/blk)", flush=True)

    # Exact FROZEN configuration verified on val (ZERO test-time tuning!)
    FROZEN_KW = dict(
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

    # Warm up Numba JIT before timed evaluation
    _ = runner.stream_sequence(ev.lm_passages[0][:200], make_qeb_dpp_quad(**FROZEN_KW), rate=8, verify_budget=True)
    _ = runner.stream_sequence(ev.lm_passages[0][:200], make_paper_proxy_compressor("paper_s_max", 0.6, "read"), rate=8, verify_budget=True)

    methods = [
        ("h2o_evict_uniform", make_eviction_compressor("h2o", global_budget=False)),
        ("paper_s_evict_global", make_eviction_compressor("paper_s_max", global_budget=True)),
        ("paper_proxy_conflict", make_paper_proxy_compressor("paper_s_max", exact_frac=0.6, weight_mode="read")),
        ("expected_attn_uniform", make_expected_attention_compressor(global_budget=False)),
        ("compactor_lev_uniform", make_compactor_leverage_compressor(global_budget=False)),
        ("tome_key_merge_uniform", make_key_merge_compressor(global_budget=False, exact_frac=0.0)),
        ("QEB-DPP-Evict (frozen)", make_qeb_dpp_quad(**{**FROZEN_KW, "synthesizer": "evict"})),
        ("QEB-DPP-Quad (frozen)", make_qeb_dpp_quad(**FROZEN_KW)),
    ]

    results_by_rate = {}
    paired_stats = {}

    for rate in (8, 16):
        print(f"\n==================== HELD-OUT TEST RESULTS AT R={rate} ====================", flush=True)
        res_map = {}
        for name, comp in methods:
            r = ev.evaluate(name, comp, rate=rate)
            print_result(r)
            res_map[name] = r
        results_by_rate[str(rate)] = res_map

        # Compute paired bootstrap CIs & win rates for QEB-DPP-Quad vs key baselines
        ours = res_map["QEB-DPP-Quad (frozen)"]
        p_map = {}
        print(f"\n--- Paired Bootstrap Comparisons at R={rate} (QEB-DPP-Quad vs Baselines) ---", flush=True)
        for base_name in ["h2o_evict_uniform", "paper_proxy_conflict", "expected_attn_uniform", "compactor_lev_uniform", "QEB-DPP-Evict (frozen)"]:
            b = res_map[base_name]
            kl_stat = bootstrap_paired_ci(np.array(ours["per_passage_kl"]), np.array(b["per_passage_kl"]))
            ag_stat = bootstrap_paired_ci(np.array(ours["per_passage_agree"]), np.array(b["per_passage_agree"]))
            rec_stat = bootstrap_paired_ci(np.array(ours["per_query_hit"]) * 100.0, np.array(b["per_query_hit"]) * 100.0)
            prob_stat = bootstrap_paired_ci(np.array(ours["per_query_prob"]), np.array(b["per_query_prob"]))
            p_map[base_name] = {
                "lm_kl": kl_stat,
                "lm_agree": ag_stat,
                "ret_recall": rec_stat,
                "ret_prob": prob_stat,
            }
            print(
                f"vs {base_name:24s} | LM KL: {kl_stat['delta_mean']:+6.1f} [{kl_stat['delta_ci95'][0]:+6.1f},{kl_stat['delta_ci95'][1]:+6.1f}] "
                f"({kl_stat['rel_pct']:+5.1f}%, wins={kl_stat['wins_lower']}/{kl_stat['n']}) "
                f"| RetRec: {rec_stat['delta_mean']:+5.1f}pp [{rec_stat['delta_ci95'][0]:+5.1f},{rec_stat['delta_ci95'][1]:+5.1f}] "
                f"| RetP: {prob_stat['delta_mean']:+.3f} [{prob_stat['delta_ci95'][0]:+.3f},{prob_stat['delta_ci95'][1]:+.3f}]",
                flush=True,
            )
        paired_stats[str(rate)] = p_map

    # Full-cache retrieval reference summary on test
    flat_hits = [h for sub in ev.ret_ref_hits for h in sub]
    flat_probs = [p for sub in ev.ret_ref_probs for p in sub]
    out_payload = {
        "meta": {
            "split": "test",
            "n_lm_passages": len(ev.lm_passages),
            "n_ret_haystacks": len(ev.ret_items),
            "n_ret_queries": len(flat_hits),
            "full_cache_ret_recall": float(100.0 * np.mean(flat_hits)),
            "full_cache_ret_prob": float(np.mean(flat_probs)),
            "streaming_fwd_ms_per_block": float(fwd_s * 1000.0 / 16.0),
            "frozen_config": FROZEN_KW,
        },
        "results": results_by_rate,
        "paired_bootstrap": paired_stats,
    }
    out_path = os.path.join(os.path.dirname(__file__), "test_results_final.json")
    with open(out_path, "w") as f:
        json.dump(out_payload, f, indent=2)
    print("\nSaved final held-out test results to:", out_path, flush=True)


if __name__ == "__main__":
    main()
