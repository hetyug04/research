"""
Step 3 Orchestrator:
1. Computes top-32 coordinate outlier channel indices strictly from disjoint qwen25_cal_128.bin.
2. Compiles step3_hero_kernels.hip with active venv ROCm hipcc (--offload-arch=gfx1031).
3. Runs step3_hero_kernels.exe on held-out qwen25_eval_640.bin (cold_l3 + hot_l3, B=1,4,8, top-1/10/40).
4. Prints a crisp scoreboard table comparing directly against frozen step2_scoreboard.json!
"""
import json
import os
import struct
import subprocess
import sys
import time
import glob
import numpy as np

WORK_DIR = r"C:\Users\Het\.gemini\antigravity\scratch\research-vault\notes\combine\2026-12-29-exact-certified-lmhead"


def detect_rocm_root() -> str:
    import _rocm_sdk_core
    return os.path.dirname(os.path.abspath(_rocm_sdk_core.__file__))


def main():
    t0 = time.perf_counter()
    # 1. Extract top-32 coordinate outlier dims strictly from qwen25_cal_128.bin!
    cal_bin = os.path.join(WORK_DIR, "qwen25_cal_128.bin")
    with open(cal_bin, "rb") as f:
        V, d, N_cal = struct.unpack("<iii", f.read(12))
        H_cal = np.frombuffer(f.read(N_cal * d * 2), dtype=np.float16).reshape(N_cal, d).astype(np.float32)
    energy = (H_cal ** 2).mean(axis=0)
    top32 = np.argsort(-energy)[:32].tolist()
    out_txt = os.path.join(WORK_DIR, "step3_cal_outliers32.txt")
    with open(out_txt, "w") as f:
        f.write(" ".join(str(x) for x in top32) + "\n")
    print(f"[Step 3] Top-32 cal outlier dims (share={energy[top32].sum()/energy.sum():.4f}): {top32[:8]} ...", flush=True)

    # 2. Compile step3_hero_kernels.hip using active PyTorch ROCm SDK (_rocm_sdk_core)
    rocm_root = detect_rocm_root()
    bitcode = os.path.join(rocm_root, "lib", "llvm", "amdgcn", "bitcode")
    env = os.environ.copy()
    env["HIP_PATH"] = rocm_root
    env["ROCM_PATH"] = rocm_root
    env["PATH"] = os.path.join(rocm_root, "bin") + os.pathsep + env.get("PATH", "")

    hip_src = os.path.join(WORK_DIR, "step3_hero_kernels.hip")
    hip_exe = os.path.join(WORK_DIR, "step3_hero_kernels.exe")
    cmd = ["hipcc", "-O3", "-std=c++17", "--offload-arch=gfx1031", f"--rocm-device-lib-path={bitcode}", hip_src, "-o", hip_exe]
    print(f"[Step 3] Compiling: {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, flush=True)
        print(r.stderr, file=sys.stderr, flush=True)
        raise RuntimeError(f"hipcc failed rc={r.returncode}")
    print("[Step 3] hipcc compile OK", flush=True)

    # 3. Run (stream live output!)
    eval_bin = os.path.join(WORK_DIR, "qwen25_eval_640.bin")
    out_json = os.path.join(WORK_DIR, "step3_hero_results.json")
    r = subprocess.run([hip_exe, eval_bin, out_txt, out_json], env=env)
    if r.returncode != 0:
        raise RuntimeError(f"step3_hero_kernels.exe failed rc={r.returncode}")

    # 4. Print clean summary vs frozen step2_scoreboard.json
    with open(out_json) as f:
        res = json.load(f)
    with open(os.path.join(WORK_DIR, "step2_scoreboard.json")) as f:
        s2 = json.load(f)

    print("\n=== STEP 3 EXACT TOP-1 VERIFICATION (HELD-OUT N=640, V=151,936) ===")
    print(f"{'Method':22s} | {'mism':>5s} {'hard':>4s} | {'avg_s':>8s} {'p95_s':>8s} {'max_s':>7s} {'hard_s':>8s} | {'setup':>6s} {'VRAM_MB':>7s}")
    for nm, v in res["verify_top1"].items():
        print(f"{nm:22s} | {v['mism']:5d} {v['hard_mism']:4d} | {v['avg_surv']:8.1f} {v['p95_surv']:8.1f} {v['max_surv']:7d} {v['hard_avg_surv']:8.1f} | {v['setup_ms']:6.2f} {v['vram_bytes']/1e6:7.1f}")

    for mode in ("cold_l3", "hot_l3"):
        print(f"\n=== TOP-1 {mode.upper()} (interleaved warm med-of-5, ms/tok) ===")
        for B in ("B1", "B4", "B8"):
            print(f"  -- {B} --")
            for nm, st in res[mode][B].items():
                print(f"    {nm:22s}: [{st['min']:.4f}, {st['median']:.4f}, {st['max']:.4f}]  {st['gbs']:5.1f} GB/s  {st['speedup_vs_fp16']:.3f}x vs fp16_ref")

    print("\n=== EXACT TOP-K (K=10, 40) COLD-L3 B=1 ===")
    for tk in res["topk_cold_l3_B1"]:
        hc = tk["hero_cold"]
        print(f"  {tk['name']:20s} K={tk['K']:2d} | set_mism={tk['set_mism']} ord_mism={tk['ord_mism']} | "
              f"avg_s={tk['avg_surv']:7.1f} p95={tk['p95_surv']:7d} max={tk['max_surv']:7d} | "
              f"[{hc['min_ms_per_tok']:.4f}, {hc['median_ms_per_tok']:.4f}, {hc['max_ms_per_tok']:.4f}] ms | {tk['speedup_vs_fp16']:.3f}x")

    print(f"\n[Step 3] Total wall_sec: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
