# Reproducing Results in `hetyug04/research`

All primary studies include runnable scripts and raw JSON/CSV/log outputs in their respective folders under `notes/combine/`. Large regenerable datasets (`data.npz` > 100 MB, `20news-bydate_py3.pkz`, `tinyshakespeare.txt`) and compiled binaries are excluded via `.gitignore`.

---

## 1. WrapFloat Exact Wide-Integer GEMM (`notes/combine/2026-12-29-wrapfloat-gemm/`)

**Requirements:** `g++` (GCC 12+ or MinGW-w64) with OpenMP + AVX2/FMA3 and OpenBLAS (`libopenblas`), plus ROCm/PyTorch (optional, for the AMD GPU reversal benchmark).

```bash
cd notes/combine/2026-12-29-wrapfloat-gemm

# CPU raw kernels + bit-width / cancellation sweeps -> cpu_results.json
g++ -O3 -mavx2 -mfma -fopenmp wrapfloat_bench.cpp -lopenblas -o wrapfloat_bench
./wrapfloat_bench

# CPU pre-allocated end-to-end benchmarks (int32, int60, int48) + WrapFloat-64 sweep -> cpu_results_v2.json
g++ -O3 -mavx2 -mfma -fopenmp wrapfloat_bench_v2.cpp -lopenblas -o wrapfloat_bench_v2
./wrapfloat_bench_v2

# Exact O(K^2) coherent-rounding adversary + K_blk=2048 chunking -> adversary_results.json
g++ -O3 -mavx2 -mfma -fopenmp adversary_test.cpp -lopenblas -o adversary_test
./adversary_test

# Consumer GPU reversal (AMD ROCm / HIPRTC + rocBLAS) -> gpu_results.json
python gpu_wrapfloat_bench.py
```

---

## 2. Adversarial Killer Tests: KV 4K & SAE W2 (`notes/combine/2026-12-29-killer-tests/`)

**Requirements:** Python 3.10+, PyTorch (CUDA/ROCm GPU recommended — tested on Tesla T4), `transformers`, `datasets`, `scipy`, `numpy`. For KT #2 (`kt2_sae_w2.py`), also install `transformer-lens>=4.0` and `sae-lens`.

```bash
cd notes/combine/2026-12-29-killer-tests

# KT #1A: SmolLM2-135M attribution factorial (1K context) -> kt1a_smollm2_135m.json
python kt1_kv_eviction.py

# KT #1B: Qwen2.5-1.5B-Instruct scale reversal test (4K context, 6:1 GQA) -> kt1b_qwen_4k.json
python kt1b_qwen_4k.py

# KT #2: 3 converged public SAEs on untouched WikiText-103 test docs -> kt2_sae_w2.json
python kt2_sae_w2.py
```

---

## 3. dLLM Parallel Unmasking (`notes/combine/2026-12-29-dllm-parallel-unmasking/`)

**Requirements:** Python 3.10+, PyTorch (GPU; tested on AMD RX 6750 XT FP16 via Windows ROCm 10.1.0), `transformers`, `datasets`, `numpy`, `scipy`. Model: `dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1`.

```bash
cd notes/combine/2026-12-29-dllm-parallel-unmasking

python diag_baseline.py          # -> diag_baseline.json
python diag_aggressive.py        # -> diag_aggressive.json
python probe_signals.py          # -> probe_signals.json
python exp_dev_screen.py         # -> exp_dev_screen.json
python eval_heldout_gsm8k.py     # -> heldout_gsm8k_96.json
python verify_final.py           # -> heldout_gsm8k_96_ablation_fast.json, heldout_mbpp_64.json
```

See `audit_astra63.md` and `audit_opus55.md` in the same folder for independent code-level adversarial audits and the required matched-NFE killer test before scaling.

---

## 4. Bregman e-means Centroid Regularization (`notes/combine/2026-12-28-bregman-v2/`)

**Requirements:** Python 3.10+, `numpy`, `scipy`, `scikit-learn`.

```bash
cd notes/combine/2026-12-28-bregman-v2
python prepare.py                # downloads 20 Newsgroups and regenerates data.npz
python run_v2.py                 # reproduces results-note.md (10 paired seeds, ~1.2s/run)
```

---

## 5. Methodology (`skills/combine/SKILL.md`)

The cross-field synthesis protocol used for these studies (simplified to ~295 words after our 4-way model debate) is included verbatim at [skills/combine/SKILL.md](skills/combine/SKILL.md).
