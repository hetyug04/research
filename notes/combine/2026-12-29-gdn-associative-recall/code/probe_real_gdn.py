import time
import json
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)

candidates = [
    "m-a-p/1.3B-100B-GatedDeltaNet-pure",
    "linear-moe-hub/Gated-Deltanet-1.3B",
    "linear-moe-hub/Gated-Deltanet-340M",
    "puigde/gated-deltanet-360M-15B-slimpajama",
    "fla-hub/delta_net-1.3B-100B",
]

available = []
for repo in candidates:
    try:
        p = hf_hub_download(repo, "config.json")
        with open(p) as f:
            cfg = json.load(f)
        print(f"[FOUND] {repo}: model_type={cfg.get('model_type')} hidden={cfg.get('hidden_size')} "
              f"layers={cfg.get('num_hidden_layers')} heads={cfg.get('num_heads')} head_dim={cfg.get('head_dim')} "
              f"expand_k={cfg.get('expand_k')} expand_v={cfg.get('expand_v')} use_gate={cfg.get('use_gate')}", flush=True)
        available.append((repo, cfg))
    except Exception as e:
        print(f"[MISS]  {repo}: {type(e).__name__}: {str(e)[:120]}", flush=True)

# Also check if Qwen3-Next or Qwen2.5/fla is installed or quick to inspect
import importlib
for pkg in ["transformers", "fla", "safetensors", "triton"]:
    try:
        m = importlib.import_module(pkg)
        print(f"[PKG] {pkg}: {getattr(m, '__version__', 'installed')}", flush=True)
    except Exception as e:
        print(f"[PKG] {pkg}: NOT installed ({e})", flush=True)

if available:
    # Inspect the weight tensor names of the first available GatedDeltaNet checkpoint
    repo, cfg = available[0]
    try:
        idx_p = hf_hub_download(repo, "model.safetensors.index.json")
        with open(idx_p) as f:
            idx = json.load(f)
        keys = sorted(idx["weight_map"].keys())
        print(f"\n[{repo}] Total weight keys: {len(keys)} (sharded)", flush=True)
        for k in keys[:35]:
            print("  ", k, flush=True)
    except Exception:
        try:
            from safetensors import safe_open
            sf_p = hf_hub_download(repo, "model.safetensors")
            with safe_open(sf_p, framework="pt", device="cpu") as f:
                keys = sorted(f.keys())
                print(f"\n[{repo}] Total weight keys: {len(keys)} (single safetensors)", flush=True)
                for k in keys[:35]:
                    print("  ", k, f.get_slice(k).get_shape(), flush=True)
        except Exception as e:
            print(f"Could not inspect weights of {repo}: {e}", flush=True)
