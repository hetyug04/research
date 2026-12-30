import urllib.request
import re

urls = [
    "https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/layers/gated_deltanet.py",
    "https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/models/gated_deltanet/modeling_gated_deltanet.py",
]

for url in urls:
    print(f"\n================ {url.split('/')[-1]} ================", flush=True)
    text = urllib.request.urlopen(url, timeout=20).read().decode("utf-8")
    lines = text.splitlines()
    # Print class defs and forward method lines
    in_fwd = False
    for idx, line in enumerate(lines, 1):
        if line.strip().startswith("class ") or "def forward(" in line or "def __init__(" in line:
            in_fwd = ("def forward(" in line or "class GatedDeltaNet" in line)
            print(f"L{idx:03d}: {line}")
        elif in_fwd:
            print(f"L{idx:03d}: {line}")
            if line.strip().startswith("return ") and not line.strip().startswith("return ("):
                in_fwd = False
