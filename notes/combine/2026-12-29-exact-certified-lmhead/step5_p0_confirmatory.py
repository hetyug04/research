"""
step5_p0_confirmatory.py
Orchestrates P0/P1 patch verification + untouched-split confirmatory run + 2nd model check:
  1. Verifies frozen K=32 outlier list matches old qwen25_cal_128.bin.
  2. Extracts BRAND-NEW untouched confirmatory split qwen25_fresh_512.bin:
     - 160 unseen WikiText-103 test (wt[150:], 80 docs x 2 pos)
     - 160 unseen GSM8K test (gsm[150:], 80 questions x 2 pos)
     - 128 unseen MBPP sanitized test (64 problems x 2 pos)
     - 64 unseen AR decode (wt[400:404] + gsm[400:404], 8 steps each, FIXED nucleus sampling)
     Asserts ZERO prompt overlap and ZERO exact FP16 vector overlap with cal_128 & eval_640!
  3. Extracts 2nd cached local model smollm2_eval_256.bin (HuggingFaceTB/SmolLM2-135M,
     V=49,152, d=576 zero-padded to d_pad=640 for G=128 alignment; disjoint cal_128 -> eval_256).
  4. Compiles step5_p0_confirmatory.hip for D_FIXED=1536 and D_FIXED=640.
  5. Runs full confirmatory verification on qwen25_fresh_512.bin + Astra counterexample replays
     + quick cross-model verification on smollm2_eval_256.bin + row-160 FP64 verification.
  6. Enforces strict programmatic kill checks (mism==0, bound_violations==0, nonfinite==0,
     comparator_id_mism==0, counterexamples PASS, non-overlapping warm median-of-5 intervals).
  7. Writes step5_p0_results.json.
"""
import glob
import json
import os
import struct
import subprocess
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WORK_DIR = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-exact-certified-lmhead"
CAL128_BIN = os.path.join(WORK_DIR, "qwen25_cal_128.bin")
OLD_EVAL640_BIN = os.path.join(WORK_DIR, "qwen25_eval_640.bin")
CAL32_TXT = os.path.join(WORK_DIR, "step3_cal_outliers32.txt")

FRESH_BIN = os.path.join(WORK_DIR, "qwen25_fresh_512.bin")
SMOL_BIN = os.path.join(WORK_DIR, "smollm2_eval_256.bin")
SMOL_CAL32_TXT = os.path.join(WORK_DIR, "smollm2_cal32.txt")

HIP_SRC = os.path.join(WORK_DIR, "step5_p0_confirmatory.hip")
HIP_EXE_1536 = os.path.join(WORK_DIR, "step5_p0_d1536.exe")
HIP_EXE_640 = os.path.join(WORK_DIR, "step5_p0_d640.exe")
QWEN_RAW_JSON = os.path.join(WORK_DIR, "step5_qwen_raw.json")
SMOL_RAW_JSON = os.path.join(WORK_DIR, "step5_smollm2_raw.json")
OUT_JSON = os.path.join(WORK_DIR, "step5_p0_results.json")


def find_snap(repo_dirname: str) -> str:
    hub = os.path.expanduser(r"~/.cache/huggingface/hub")
    snaps = sorted(glob.glob(os.path.join(hub, repo_dirname, "snapshots", "*")))
    if not snaps:
        raise FileNotFoundError(f"No snapshot found for {repo_dirname}")
    return snaps[-1]


def detect_rocm_root() -> str:
    import _rocm_sdk_core
    return os.path.dirname(os.path.abspath(_rocm_sdk_core.__file__))


def load_vec_hashes_cal(path: str):
    with open(path, "rb") as f:
        V, d, N = struct.unpack("<iii", f.read(12))
        raw = f.read(N * d * 2)
    return V, d, N, set(raw[i * d * 2 : (i + 1) * d * 2] for i in range(N))


def load_vec_hashes_eval(path: str):
    with open(path, "rb") as f:
        V, d, N, K = struct.unpack("<iiii", f.read(16))
        f.seek(V * d * 2, os.SEEK_CUR)
        raw = f.read(N * d * 2)
    return V, d, N, set(raw[i * d * 2 : (i + 1) * d * 2] for i in range(N))


def load_cal_matrix(path: str):
    with open(path, "rb") as f:
        V, d, N = struct.unpack("<iii", f.read(12))
        H = np.frombuffer(f.read(N * d * 2), dtype=np.float16).reshape(N, d).astype(np.float32)
    return V, d, N, H


@torch.no_grad()
def compute_oracle_stats(W_fp16: torch.Tensor, H_fp16: torch.Tensor, topk: int = 40, topp: float = 0.9, chunk: int = 32):
    """Computes FP32 oracle stats for binary payload (note: HIP step5 recomputes true FP64 oracle on GPU!)."""
    V, d = W_fp16.shape
    N = H_fp16.shape[0]
    W_f32 = W_fp16.float()

    top1 = np.zeros(N, dtype=np.int32)
    top40_ids = np.zeros((N, topk), dtype=np.int32)
    top40_z = np.zeros((N, topk), dtype=np.float32)
    margins = np.zeros(N, dtype=np.float32)
    entropies = np.zeros(N, dtype=np.float32)
    topp_cnts = np.zeros(N, dtype=np.int32)

    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        hc = H_fp16[s:e].float()
        z = F.linear(hc, W_f32)
        tv, ti = torch.topk(z, k=topk, dim=-1, largest=True, sorted=True)
        top1[s:e] = ti[:, 0].cpu().numpy().astype(np.int32)
        top40_ids[s:e] = ti.cpu().numpy().astype(np.int32)
        top40_z[s:e] = tv.cpu().numpy().astype(np.float32)
        margins[s:e] = (tv[:, 0] - tv[:, 1]).cpu().numpy().astype(np.float32)
        z_max = tv[:, 0:1]
        exp_z = torch.exp(z - z_max)
        probs = exp_z / exp_z.sum(dim=-1, keepdim=True)
        ent = -(probs * torch.log(probs.clamp_min(1e-30))).sum(dim=-1)
        entropies[s:e] = ent.cpu().numpy().astype(np.float32)
        sp, _ = torch.sort(probs, dim=-1, descending=True)
        cs = torch.cumsum(sp, dim=-1)
        # Strict prefix before first index reaching topp, plus 1
        ge = cs >= topp
        first_ge = ge.float().argmax(dim=-1) + 1
        topp_cnts[s:e] = first_ge.cpu().numpy().astype(np.int32)

    del W_f32
    torch.cuda.empty_cache()
    return top1, top40_ids, top40_z, margins, entropies, topp_cnts


@torch.no_grad()
def extract_multi_pos(model, tok, texts, n_target, pos_per_text=2, max_len=160, device="cuda"):
    out_h = []
    used_texts = []
    for txt in texts:
        if len(out_h) >= n_target:
            break
        ids = tok(txt, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"].to(device)
        L = ids.shape[1]
        if L < 12:
            continue
        hs = model.model(ids).last_hidden_state[0]
        idxs = np.linspace(max(4, L // 3), L - 1, min(pos_per_text, L - 4), dtype=int)
        used_texts.append(txt)
        for idx in idxs:
            if len(out_h) >= n_target:
                break
            out_h.append(hs[int(idx)].detach().to(torch.float16))
    return torch.stack(out_h, dim=0), used_texts


@torch.no_grad()
def extract_ar_decode_fixed_nucleus(model, tok, W, prompts, n_target, steps_per_prompt=8, device="cuda"):
    """Fixed proper nucleus sampling (includes first crossing token, never leaks 2nd token when p[0]>=0.9)."""
    out_h = []
    gen = torch.Generator(device=device)
    gen.manual_seed(20261230)
    for pi, p in enumerate(prompts):
        if len(out_h) >= n_target:
            break
        use_sample = (pi % 2 == 1)
        ids = tok(p, return_tensors="pt", truncation=True, max_length=96)["input_ids"].to(device)
        out = model.model(ids, use_cache=True)
        pkv = out.past_key_values
        h = out.last_hidden_state[:, -1:, :]
        for _ in range(steps_per_prompt):
            if len(out_h) >= n_target:
                break
            out_h.append(h[0, 0].detach().to(torch.float16))
            logits = F.linear(h[0, 0], W).float()
            if not use_sample:
                next_id = logits.argmax().view(1, 1)
            else:
                tv, ti = torch.topk(logits, k=40)
                probs = F.softmax(tv, dim=-1)
                cs = torch.cumsum(probs, dim=-1)
                # Proper nucleus: shift rejection strictly right by 1 so token 0 is kept and first >=0.9 is kept, NOT 2nd!
                cs_prev = torch.cat([torch.zeros(1, device=device), cs[:-1]])
                mask = cs_prev < 0.9
                mask[0] = True
                p_filt = probs * mask.float()
                p_filt = p_filt / p_filt.sum()
                pick = torch.multinomial(p_filt, 1, generator=gen)
                next_id = ti[pick].view(1, 1)
            out = model.model(next_id, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            h = out.last_hidden_state[:, -1:, :]
    return torch.stack(out_h, dim=0)


def save_eval_bin(path, W_f16, H_f16, reg, t1, t40_ids, t40_z, margins, ents, topp_cnts):
    V, d = W_f16.shape
    N = H_f16.shape[0]
    with open(path, "wb") as f:
        f.write(struct.pack("<iiii", V, d, N, 40))
        f.write(W_f16.cpu().view(torch.uint16).numpy().tobytes())
        f.write(H_f16.cpu().view(torch.uint16).numpy().tobytes())
        f.write(reg.tobytes())
        f.write(t1.tobytes())
        f.write(t40_ids.tobytes())
        f.write(t40_z.tobytes())
        f.write(margins.tobytes())
        f.write(ents.tobytes())
        f.write(topp_cnts.tobytes())


def load_corpora():
    wdir = os.path.join(find_snap("datasets--Salesforce--wikitext"), "wikitext-103-raw-v1")
    gdir = os.path.join(find_snap("datasets--openai--gsm8k"), "main")
    mdir = os.path.join(find_snap("datasets--google-research-datasets--mbpp"), "sanitized")

    wt_test = [t.strip() for t in pq.read_table(os.path.join(wdir, "test-00000-of-00001.parquet"), columns=["text"])["text"].to_pylist() if t and len(t.strip()) > 120]
    wt_val = [t.strip() for t in pq.read_table(os.path.join(wdir, "validation-00000-of-00001.parquet"), columns=["text"])["text"].to_pylist() if t and len(t.strip()) > 120]
    gf_test = sorted([f for f in os.listdir(gdir) if f.startswith("test") and f.endswith(".parquet")])[0]
    gsm_test = [t.strip() for t in pq.read_table(os.path.join(gdir, gf_test), columns=["question"])["question"].to_pylist() if t and len(t.strip()) > 50]
    gf_train = sorted([f for f in os.listdir(gdir) if f.startswith("train") and f.endswith(".parquet")])[0]
    gsm_train = [t.strip() for t in pq.read_table(os.path.join(gdir, gf_train), columns=["question"])["question"].to_pylist() if t and len(t.strip()) > 50]
    mb_tbl = pq.read_table(os.path.join(mdir, "test-00000-of-00001.parquet"), columns=["prompt", "code"])
    mbpp_test = [(p.strip() + "\n" + c.strip()) for p, c in zip(mb_tbl["prompt"].to_pylist(), mb_tbl["code"].to_pylist()) if p and c and len(p.strip()) > 20]
    return wt_test, wt_val, gsm_test, gsm_train, mbpp_test


def compile_hip(d_fixed: int, exe_path: str, env: dict):
    rocm_root = detect_rocm_root()
    bitcode = os.path.join(rocm_root, "lib", "llvm", "amdgcn", "bitcode")
    cmd = [
        "hipcc", "-O3", "-std=c++17", "--offload-arch=gfx1031",
        f"--rocm-device-lib-path={bitcode}",
        f"-DD_FIXED={d_fixed}",
        HIP_SRC, "-o", exe_path,
    ]
    print(f"[Step 5] Compiling D_FIXED={d_fixed}: {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, flush=True)
        print(r.stderr, file=sys.stderr, flush=True)
        raise RuntimeError(f"hipcc failed for D_FIXED={d_fixed} rc={r.returncode}")
    print(f"[Step 5] Compiled OK -> {exe_path}", flush=True)


def main():
    t_start = time.perf_counter()
    torch.manual_seed(20261230)
    np.random.seed(20261230)
    device = "cuda"

    # 1. Verify frozen outlier list matches old cal_128 strictly BEFORE extracting fresh data!
    Vc, dc, Nc, H_cal_old = load_cal_matrix(CAL128_BIN)
    frozen_cal32 = np.argsort(-(H_cal_old ** 2).mean(axis=0))[:32].tolist()
    with open(CAL32_TXT) as f:
        saved_cal32 = [int(x) for x in f.read().split()]
    assert frozen_cal32 == saved_cal32, f"Frozen cal32 mismatch: {frozen_cal32} != {saved_cal32}"
    print(f"[Step 5] Verified frozen K=32 outlier list from old cal_128 (0 touch of fresh data): OK", flush=True)

    wt_test, wt_val, gsm_test, gsm_train, mbpp_test = load_corpora()

    # Old Step 1 prompt sets (to prove 0 prompt overlap!)
    old_prompts = set(wt_test[:110]) | set(gsm_test[:110]) | set(wt_val[:40]) | set(gsm_train[:40])

    # 2. Extract BRAND-NEW untouched Qwen2.5-1.5B-Instruct confirmatory split (N=512)
    _, _, _, old_cal_hashes = load_vec_hashes_cal(CAL128_BIN)
    _, _, _, old_eval_hashes = load_vec_hashes_eval(OLD_EVAL640_BIN)

    print("[Step 5] Extracting BRAND-NEW untouched Qwen2.5-1.5B-Instruct split (N=512)...", flush=True)
    qdir = find_snap("models--Qwen--Qwen2.5-1.5B-Instruct")
    qtok = AutoTokenizer.from_pretrained(qdir)
    qmodel = AutoModelForCausalLM.from_pretrained(qdir, dtype=torch.float16).to(device).eval()
    Wq = qmodel.lm_head.weight.detach().to(torch.float16).contiguous()

    H_wt, used_wt = extract_multi_pos(qmodel, qtok, wt_test[150:], 160, pos_per_text=2, max_len=160, device=device)
    H_gsm, used_gsm = extract_multi_pos(qmodel, qtok, gsm_test[150:], 160, pos_per_text=2, max_len=160, device=device)
    H_mbpp, used_mbpp = extract_multi_pos(qmodel, qtok, mbpp_test, 128, pos_per_text=2, max_len=192, device=device)
    ar_prompts = wt_test[400:404] + gsm_test[400:404]
    H_ar = extract_ar_decode_fixed_nucleus(qmodel, qtok, Wq, ar_prompts, 64, steps_per_prompt=8, device=device)

    prompt_overlap = len((set(used_wt) | set(used_gsm) | set(used_mbpp) | set(ar_prompts)) & old_prompts)
    assert prompt_overlap == 0, f"Prompt overlap detected: {prompt_overlap}"

    H_fresh = torch.cat([H_wt, H_gsm, H_mbpp, H_ar], dim=0).contiguous()
    reg_fresh = np.concatenate([
        np.zeros(160, dtype=np.int32),
        np.ones(160, dtype=np.int32),
        np.full(128, 2, dtype=np.int32),
        np.full(64, 3, dtype=np.int32),
    ])
    fresh_raw = H_fresh.cpu().view(torch.uint16).numpy().tobytes()
    d_q = int(Wq.shape[1])
    ov_cal = sum(1 for i in range(H_fresh.shape[0]) if fresh_raw[i * d_q * 2 : (i + 1) * d_q * 2] in old_cal_hashes)
    ov_eval = sum(1 for i in range(H_fresh.shape[0]) if fresh_raw[i * d_q * 2 : (i + 1) * d_q * 2] in old_eval_hashes)
    assert ov_cal == 0 and ov_eval == 0, f"Vector overlap: cal={ov_cal} eval={ov_eval}"

    # Compute held-out energy share of frozen cal32 on fresh split!
    Hf_f32 = H_fresh.float().cpu().numpy()
    en_f = (Hf_f32 ** 2).mean(axis=0)
    fresh_energy_share = {
        "overall": round(float(en_f[frozen_cal32].sum() / en_f.sum()), 4),
        "wt_160": round(float((Hf_f32[reg_fresh == 0] ** 2).mean(axis=0)[frozen_cal32].sum() / (Hf_f32[reg_fresh == 0] ** 2).mean(axis=0).sum()), 4),
        "gsm_160": round(float((Hf_f32[reg_fresh == 1] ** 2).mean(axis=0)[frozen_cal32].sum() / (Hf_f32[reg_fresh == 1] ** 2).mean(axis=0).sum()), 4),
        "mbpp_128": round(float((Hf_f32[reg_fresh == 2] ** 2).mean(axis=0)[frozen_cal32].sum() / (Hf_f32[reg_fresh == 2] ** 2).mean(axis=0).sum()), 4),
        "ar_64": round(float((Hf_f32[reg_fresh == 3] ** 2).mean(axis=0)[frozen_cal32].sum() / (Hf_f32[reg_fresh == 3] ** 2).mean(axis=0).sum()), 4),
    }

    t1, t40_ids, t40_z, margins, ents, topp_cnts = compute_oracle_stats(Wq, H_fresh)
    save_eval_bin(FRESH_BIN, Wq, H_fresh, reg_fresh, t1, t40_ids, t40_z, margins, ents, topp_cnts)
    print(f"[Step 5] Saved {FRESH_BIN} ({os.path.getsize(FRESH_BIN)/1e6:.2f} MB), overlap=(prompt:{prompt_overlap}, cal:{ov_cal}, old_eval:{ov_eval}), energy={fresh_energy_share}", flush=True)

    # Free Qwen model before loading SmolLM2
    del qmodel, Wq, H_fresh, H_wt, H_gsm, H_mbpp, H_ar
    torch.cuda.empty_cache()

    # Verify legacy row 160 exact FP64 ordering directly from old qwen25_eval_640.bin
    with open(OLD_EVAL640_BIN, "rb") as f:
        Vo, do, No, Ko = struct.unpack("<iiii", f.read(16))
        W_old = np.frombuffer(f.read(Vo * do * 2), dtype=np.float16).reshape(Vo, do)
        H_old = np.frombuffer(f.read(No * do * 2), dtype=np.float16).reshape(No, do)
    h160 = H_old[160].astype(np.float64)
    z_11758 = float(np.dot(W_old[11758].astype(np.float64), h160))
    z_78873 = float(np.dot(W_old[78873].astype(np.float64), h160))
    row160_check = {
        "z64_11758": z_11758,
        "z64_78873": z_78873,
        "diff_78873_minus_11758": z_78873 - z_11758,
        "true_winner_78873": bool(z_78873 > z_11758),
    }
    assert row160_check["true_winner_78873"], "Row 160 FP64 check failed!"
    del W_old, H_old

    # 3. Extract 2nd cached local model: SmolLM2-135M (V=49,152, d=576 -> zero-padded to d_pad=640 for G=128!)
    print("[Step 5] Extracting 2nd model SmolLM2-135M (V=49,152, d=576 padded->640, cal_128 -> eval_256)...", flush=True)
    sdir = find_snap("models--HuggingFaceTB--SmolLM2-135M")
    stok = AutoTokenizer.from_pretrained(sdir)
    smodel = AutoModelForCausalLM.from_pretrained(sdir, dtype=torch.float16).to(device).eval()
    Ws = smodel.lm_head.weight.detach().to(torch.float16).contiguous()
    Vs, ds = Ws.shape
    ds_pad = 640
    assert ds == 576 and Vs == 49152

    H_sc_wt, _ = extract_multi_pos(smodel, stok, wt_val, 64, pos_per_text=2, max_len=160, device=device)
    H_sc_gsm, _ = extract_multi_pos(smodel, stok, gsm_train, 64, pos_per_text=2, max_len=160, device=device)
    H_scal = torch.cat([H_sc_wt, H_sc_gsm], dim=0).float().cpu().numpy()
    smol_cal32 = np.argsort(-(H_scal ** 2).mean(axis=0))[:32].tolist()
    assert all(0 <= x < ds for x in smol_cal32)
    with open(SMOL_CAL32_TXT, "w") as f:
        f.write(" ".join(str(x) for x in smol_cal32) + "\n")

    H_se_wt, _ = extract_multi_pos(smodel, stok, wt_test[150:], 96, pos_per_text=2, max_len=160, device=device)
    H_se_gsm, _ = extract_multi_pos(smodel, stok, gsm_test[150:], 96, pos_per_text=2, max_len=160, device=device)
    H_se_mb, _ = extract_multi_pos(smodel, stok, mbpp_test, 64, pos_per_text=2, max_len=192, device=device)
    H_se = torch.cat([H_se_wt, H_se_gsm, H_se_mb], dim=0).contiguous()
    reg_se = np.concatenate([
        np.zeros(96, dtype=np.int32),
        np.ones(96, dtype=np.int32),
        np.full(64, 2, dtype=np.int32),
    ])
    # Zero-pad d=576 -> 640 for G=128 alignment (zero effect on dot products, norms, or outlier energy!)
    Ws_pad = F.pad(Ws, (0, ds_pad - ds))
    H_se_pad = F.pad(H_se, (0, ds_pad - ds))
    smol_energy = (H_se.float().cpu().numpy() ** 2).mean(axis=0)
    smol_energy_share = round(float(smol_energy[smol_cal32].sum() / smol_energy.sum()), 4)
    st1, st40_ids, st40_z, smargins, sents, stopp = compute_oracle_stats(Ws_pad, H_se_pad)
    save_eval_bin(SMOL_BIN, Ws_pad, H_se_pad, reg_se, st1, st40_ids, st40_z, smargins, sents, stopp)
    print(f"[Step 5] Saved {SMOL_BIN} ({os.path.getsize(SMOL_BIN)/1e6:.2f} MB), unpadded FP16={Vs*ds*2/1e6:.2f} MB, energy_cal32={smol_energy_share}", flush=True)

    del smodel, Ws, Ws_pad, H_se, H_se_pad
    torch.cuda.empty_cache()

    # 4. Compile HIP binaries for D=1536 and D=640
    rocm_root = detect_rocm_root()
    env = os.environ.copy()
    env["HIP_PATH"] = rocm_root
    env["ROCM_PATH"] = rocm_root
    env["PATH"] = os.path.join(rocm_root, "bin") + os.pathsep + env.get("PATH", "")

    compile_hip(1536, HIP_EXE_1536, env)
    compile_hip(640, HIP_EXE_640, env)

    # 5. Run Qwen2.5-1.5B-Instruct fresh 512 confirmatory + SmolLM2-135M quick confirmatory
    print("\n[Step 5] Running Qwen2.5-1.5B-Instruct UNTOUCHED 512 confirmatory...", flush=True)
    r = subprocess.run([HIP_EXE_1536, FRESH_BIN, CAL32_TXT, QWEN_RAW_JSON, "full"], env=env)
    if r.returncode != 0:
        raise RuntimeError(f"step5_p0_d1536.exe failed rc={r.returncode}")

    print("\n[Step 5] Running SmolLM2-135M 2nd-model confirmatory (N=256)...", flush=True)
    r = subprocess.run([HIP_EXE_640, SMOL_BIN, SMOL_CAL32_TXT, SMOL_RAW_JSON, "quick"], env=env)
    if r.returncode != 0:
        raise RuntimeError(f"step5_p0_d640.exe failed rc={r.returncode}")

    with open(QWEN_RAW_JSON) as f:
        qres = json.load(f)
    with open(SMOL_RAW_JSON) as f:
        sres = json.load(f)

    # 6. Derive honest key comparisons & enforce STRICT programmatic kill checks!
    b1 = qres["top1_B1_cold_l3_128MB"]
    fp16_b1 = b1["fp16_nologit_8_f32acc"]
    hero_2s = b1["hero_q4g128_c32_i8out_ceil_2s"]
    hero_1s = b1["hero_q4g128_c32_i8out_ceil_1s"]
    m1 = b1["stripped_global_M1"]
    m4 = b1["stripped_global_M4"]
    m16 = b1["stripped_global_M16"]
    naive = b1["hero_q4g128_naive_2s_ceil"]
    i8_b1 = b1["hero_int8_row_2s_ceil"]
    q32_b1 = b1["hero_q4g32_c32_f16_ceil_2s"]

    f256 = qres["flush_check_cold_l3_256MB"]
    flush_deltas = {
        k: round(100.0 * (f256[k]["median"] - b1[k]["median"]) / b1[k]["median"], 3)
        for k in ("fp16_nologit_8_f32acc", "hero_int8_row_2s_ceil", "hero_q4g128_c32_i8out_ceil_2s")
    }

    # Exact programmatic kill checks (ALL must pass!)
    top1_mism_total = sum(v["mism"] for v in qres["verify_top1"].values())
    topk_set_mism_total = sum(x["set_mism_fp64"] for x in qres["topk_confirmatory"])
    topk_ord_mism_total = sum(x["ord_mism_fp64"] for x in qres["topk_confirmatory"])
    bound_viol_total = sum(v["violations"] for v in qres["bound_safety_f64"].values())
    bound_nf_total = sum(v["nonfinite"] for v in qres["bound_safety_f64"].values())
    comp_id_mism_total = sum(v["comparator_id_mism"] for v in qres["global_topm_verify"].values())
    batch_mism_total = sum(
        v["fp16_mism"] + v["i8_bchunk_mism"] + v["q4_ceil_bchunk_mism"]
        for v in qres["batch_verify"].values()
    )
    ax = qres["astra_counterexamples"]
    astra_all_pass = bool(
        ax["top1_4nz"]["pass"]
        and ax["k10_2nz"]["exact_match"] and ax["k10_2nz"]["escalated"] == 1
        and ax["k40_2nz"]["exact_match"] and ax["k40_2nz"]["escalated"] == 1
        and ax["syn_q4_130048"]["pass"]
        and ax["syn_i8_16790289"]["pass"]
    )
    non_overlap_b1 = bool(hero_2s["max"] < fp16_b1["min"])
    smol_top1_mism = sum(v["mism"] for v in sres["verify_top1"].values())
    smol_bviol = sum(v["violations"] + v["nonfinite"] for v in sres["bound_safety_f64"].values())
    smol_comp_id_mism = sum(v["comparator_id_mism"] for v in sres["global_topm_verify"].values())

    kill_checks = {
        "qwen_fresh_top1_mism_eq_0": top1_mism_total == 0,
        "qwen_fresh_topk_fp64_mism_eq_0": (topk_set_mism_total == 0 and topk_ord_mism_total == 0),
        "qwen_fresh_bound_viol_and_nf_eq_0": (bound_viol_total == 0 and bound_nf_total == 0),
        "qwen_fresh_comparator_id_mism_eq_0": comp_id_mism_total == 0,
        "qwen_fresh_batch_mism_eq_0": batch_mism_total == 0,
        "astra_counterexamples_all_pass": astra_all_pass,
        "row160_fp64_78873_wins": row160_check["true_winner_78873"],
        "non_overlapping_b1_warm_med5": non_overlap_b1,
        "smollm2_top1_mism_eq_0": smol_top1_mism == 0,
        "smollm2_bound_viol_eq_0": smol_bviol == 0,
        "smollm2_comparator_id_mism_eq_0": smol_comp_id_mism == 0,
        "flush_128_vs_256_lt_2pct": all(abs(v) < 2.0 for v in flush_deltas.values()),
    }
    all_pass = all(kill_checks.values())

    summary = {
        "fresh_split_audit": {
            "n_total": 512,
            "regimes": {"wikitext_test_unseen": 160, "gsm8k_test_unseen": 160, "mbpp_test_unseen": 128, "ar_decode_unseen_fixed_nucleus": 64},
            "prompt_overlap_with_step1": prompt_overlap,
            "exact_vec_overlap_with_cal128": ov_cal,
            "exact_vec_overlap_with_old_eval640": ov_eval,
            "frozen_cal32_energy_share": fresh_energy_share,
            "row160_fp64_check": row160_check,
        },
        "headline_qwen_fresh_512": {
            "fp16_nologit_8_med_ms": fp16_b1["median"],
            "hero_2s_med_ms": hero_2s["median"],
            "hero_2s_speedup_vs_fp16": round(fp16_b1["median"] / hero_2s["median"], 4),
            "hero_1s_med_ms": hero_1s["median"],
            "hero_1s_speedup_vs_fp16": round(fp16_b1["median"] / hero_1s["median"], 4),
            "stage2_speedup_over_1stage": round(hero_1s["median"] / hero_2s["median"], 4),
            "stage2_survivor_reduction": round(
                qres["verify_top1"]["hero_q4g128_c32_i8out_ceil_1s"]["surv"]["mean"]
                / qres["verify_top1"]["hero_q4g128_c32_i8out_ceil_2s"]["surv"]["mean"], 3
            ),
            "matched_g128_deflation_factor": round(
                qres["verify_top1"]["hero_q4g128_naive_2s_ceil"]["surv"]["mean"]
                / qres["verify_top1"]["hero_q4g128_c32_i8out_ceil_2s"]["surv"]["mean"], 2
            ),
            "certification_tax_vs_global_M1_pct": round(100.0 * (hero_2s["median"] - m1["median"]) / m1["median"], 2),
            "certification_tax_vs_global_M4_pct": round(100.0 * (hero_2s["median"] - m4["median"]) / m4["median"], 2),
            "certification_tax_vs_global_M16_pct": round(100.0 * (hero_2s["median"] - m16["median"]) / m16["median"], 2),
            "global_M1_error_rate": f"{qres['global_topm_verify']['M1']['pred_vs_fp64_mism']}/512",
            "global_M4_error_rate": f"{qres['global_topm_verify']['M4']['pred_vs_fp64_mism']}/512",
            "global_M16_error_rate": f"{qres['global_topm_verify']['M16']['pred_vs_fp64_mism']}/512",
            "flush_128_vs_256_delta_pct": flush_deltas,
        },
        "smollm2_summary": {
            "V": 49152, "d_unpadded": 576, "d_padded": 640,
            "unpadded_fp16_mb": round(49152 * 576 * 2 / 1e6, 2),
            "note": "FP16 head (56.6 MB) fits inside 96 MB Infinity Cache; validates cross-model deflation & exactness (not DRAM-bound crossover).",
            "cal32_energy_share": smol_energy_share,
            "naive_mean_surv": sres["verify_top1"]["hero_q4g128_naive_2s_ceil"]["surv"]["mean"],
            "hero_2s_mean_surv": sres["verify_top1"]["hero_q4g128_c32_i8out_ceil_2s"]["surv"]["mean"],
            "matched_g128_deflation_factor": round(
                sres["verify_top1"]["hero_q4g128_naive_2s_ceil"]["surv"]["mean"]
                / sres["verify_top1"]["hero_q4g128_c32_i8out_ceil_2s"]["surv"]["mean"], 2
            ),
        },
        "kill_checks": kill_checks,
        "ALL_KILL_CHECKS_PASS": all_pass,
        "qwen_fresh_raw": qres,
        "smollm2_raw": sres,
        "wall_sec": round(time.perf_counter() - t_start, 2),
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== STEP 5 CONFIRMATORY SUMMARY ===", flush=True)
    print(json.dumps({
        "headline": summary["headline_qwen_fresh_512"],
        "smollm2": summary["smollm2_summary"],
        "kill_checks": kill_checks,
        "ALL_KILL_CHECKS_PASS": all_pass,
        "wall_sec": summary["wall_sec"],
    }, indent=2), flush=True)
    if not all_pass:
        raise RuntimeError(f"One or more kill checks FAILED: {kill_checks}")


if __name__ == "__main__":
    main()
