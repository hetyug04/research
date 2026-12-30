# H1 Draw #3 (`Transplant`) — Long-Context KV-Cache Compression (4×–8×, No Passkey Collapse)

## Card 1 — Two-Stage $E_8$ Root-Shell Pursuit (Coding Theory)
- **Problem:** At 2 bits/dim (8×), hypercube/sign rounding creates $S^7$ dead zones losing 87.5% spike energy, collapsing 4K passkey EM.
- **Core Identity:** The 240 $E_8$ roots $\mathcal{R}_{E_8}$ (112 $(\pm1,\pm1,0^6)/\sqrt{2}$ + 128 even-parity $(\pm1/\sqrt{8})^8$, 8 bits/block) lift worst-case $S^7$ cosine from $0.3536$ (sign cube) to $0.7071$ (+6.02 dB). **Two-stage $E_8$ pursuit** matches twice in $O(8)$ (2 bits/dim + scale, zero LUT).
- **Textbook & Delta:** Hadamard/PolarQuant round in $\mathbb{Z}^d$; QuIP# uses weight LUTs. Delta: zero-LUT on-the-fly KV pursuit over $\mathcal{R}_{E_8}$.
- **Kill Test:** `Qwen2.5-1.5B` 4K KV (FP16 oracle), ~2.25 bits/dim vs KIVI-INT2, Hadamard/Polar-INT2 (median-of-5, RX 6750 XT). Pass: $\ge 95\%$ passkey EM, $\ge 15\%$ lower KL, $\le 1.15\times$ latency.

## Card 2 — Esscher Cumulant-Bias Softmax (Statistical Physics)
- **Problem:** Zero-mean 2-bit key quantizers ($\mathbb{E}[\hat{k}_j]=k_j$) inflate high-error distractors' softmax mass via Jensen's inequality, drowning 4K passkey needles.
- **Core Identity:** For zero-mean $\delta_j=\hat{k}_j-k_j$ and $\beta=1/\sqrt{d}$, the Gaussian cumulant gives $\mathbb{E}[e^{\beta q^\top\hat{k}_j}]=e^{\beta q^\top k_j + \|\delta_j\|_2^2\|q\|_2^2/(2d^2)}$. Subtracting the **Esscher cumulant bias** $-c_j\|q\|_2^2$, $c_j=\|\delta_j\|_2^2/(2d^2)$ (1 FP16/token, 0.125 bits/dim), restores $\mathbb{E}[e^{\tilde{s}_j}]=e^{s_j}$ with zero calibration and fusible matmul bias.
- **Textbook & Delta:** KIVI, PolarQuant, TurboQuant match $\mathbb{E}[\hat{k}_j]$, not $\mathbb{E}[e^{\beta q^\top\hat{k}_j}]$. Delta: exact per-token residual-variance counter-term inside softmax.
- **Kill Test:** `Qwen2.5-1.5B` 4K KV (FP16 oracle), add $-c_j\|q\|_2^2$ atop KIVI-INT2 and Hadamard-INT2 vs unmodified (median-of-5, RX 6750 XT). Pass: $\ge 10\%$ lower KL, $\ge$ baseline EM (target $\ge 95\%$), $\le 1.05\times$ latency.

## Card 3 — Leaky Sequence-Axis $\Sigma\Delta$ Value Diffusion (Signal Processing)
- **Problem:** Independent per-token $V$ quantization wastes rate on smooth attention windows where neighboring tokens share mass.
- **Core Identity:** Leaky feedback $u_j=\lambda u_{j-1}+v_j-\hat{v}_j$ ($\hat{v}_j=Q(v_j+\lambda u_{j-1})$, $u_0=0$) along token axis $j$ yields $\sum_j\alpha_j(v_j-\hat{v}_j)=\alpha_N u_N+\sum_{j<N}(\alpha_j-\lambda\alpha_{j+1})u_j$, bounding variance ratio by $1+\lambda^2-2\lambda\rho_1(\alpha)$ vs PCM ($\rho_1$: lag-1 attention autocorrelation). **Leaky $\Sigma\Delta$ KV-Value coding** uses 0 extra bits and 0 extra decode ops.
- **Textbook & Delta:** KIVI and Hadamard/PolarQuant quantize each $v_j$ independently ($\lambda=0$). Delta: exact noise-shaping along $N$ during prefill/append.
- **Kill Test:** `Qwen2.5-1.5B` 4K KV (FP16 oracle), $V$ with $\lambda\in\{0.5,0.8\}$ vs $\lambda=0$ KIVI/Hadamard INT2/INT4 (median-of-5, RX 6750 XT). Pass: $\ge 15\%$ lower KL, $\ge 95\%$ passkey EM, identical bytes/token and latency.
