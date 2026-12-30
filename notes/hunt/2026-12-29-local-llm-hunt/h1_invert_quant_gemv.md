# Local-LLM Wide-Hunt H1 — Draw #1 (`Invert`)

**Arena:** `2–4 bit` LLM weight quantization & fast `B=1` decode GEMV (RX 6750 XT `gfx1031` / i7-12700K AVX2)  
**Operator:** `Invert` — turn clipping, residual, or activation offset into signal; swap roles.

---

## Card 1: Post-Quantization Schur-Product Activation Rescaling
**Problem:** At 2–3 bpw, $R=W-\hat{W}$ shrinks and skews correlated input channels in `B=1` GEMV.
**Core Identity:** With $W,\hat{W}\in\mathbb{R}^{M\times K}$, calibration $X\in\mathbb{R}^{K\times N}$, solve $\min_\beta\|WX-\hat{W}\operatorname{diag}(\beta)X\|_F^2+\lambda\|\beta-\mathbf{1}\|_2^2$: $((\hat{W}^T\hat{W})\odot C_X+\lambda I)\beta=\operatorname{diag}(\hat{W}^TW C_X)+\lambda\mathbf{1}$, $C_X=\frac{1}{N}XX^T$. Fold $\beta$ into RMSNorm/input scale (`0.00` extra weight bits).
**Nearest Textbook Move & Delta:** `AWQ` enforces pre-quant $(s_j,s_j^{-1})$; diagonal Bussgang ignores covariance. Delta: post-quant Schur-product solve couples correlated channels via $C_X$ after any quantizer.
**30-s Kill Test:** Cached `SmolLM2-135M`/`Pythia-160M` + WikiText-2 (split cal/eval), i7-12700K/RX 6750 XT. Oracle: FP32 matmul (MSE/cos, PPL/KL, warm median-of-5 `ms`/`GB/s`, setup included). Baselines: `Q2`/`Q3`+`QuaRot`/`AWQ`, diagonal $\beta$. Pass: $\ge$5% MSE drop or $\ge$0.3 PPL, tie/faster decode.

---

## Card 2: Zero-Point to Adaptive Tail-Excess Inversion
**Problem:** Asymmetric `Q2`/`Q3` wastes group zero-point $z_g\approx0$ on zero-mean/rotated weights while clipping tails or inflating $s_g$.
**Core Identity:** Keep 2 FP16 scalars/group ($G=32$, 0 extra bits vs asymmetric `Q2`/`Q3`); invert $z_g$ into adaptive tail $t_g$. `Q2`: `{0..3}`$\to$`{-t_g,-s_g,+s_g,+t_g}` (`0` loop multiplies: `s_g·acc_s+t_g·acc_t`). `Q3`: `{0..7}`$\to$`±{0.5,1.5,2.5}s_g,±t_g`. Fit `(s_g,t_g)` via 3-step conditional means.
**Nearest Textbook Move & Delta:** `NF4`/Lloyd-Max fixes global ratios; `SpQR` stores sparse indices. Delta: per-group adaptive `t_g/s_g` in `z_g` at identical bytes/weight.
**30-s Kill Test:** Cached `SmolLM2-135M`/`Pythia-160M` + WikiText-2, i7-12700K AVX2/RX 6750 XT. Oracle: FP32 matmul (MSE, PPL/KL, warm median-of-5 `ms`/`GB/s`, packing included). Baselines: byte-matched asymmetric `Q2`/`Q3`+`QuaRot`/`AWQ`, symmetric $G=16$. Pass: $\ge$10% MSE drop or $\ge$0.5 PPL, no slowdown.

---

## Card 3: Mean-Stripped AC Quantization (DC Bias Inversion)
**Problem:** Constant offsets $\mu=\mathbb{E}[x]$ (post-SiLU/GELU `down_proj`, `qkv`) waste `Q2`/`Q3` and `Q8_0` bits on static DC energy.
**Core Identity:** With $\tilde{x}=x-\mu$, write $Wx=\hat{W}\tilde{x}+W\mu+R\tilde{x}$. Fold $b_{\text{dc}}=W\mu$ into bias (`0` extra params in Pythia/Qwen `qkv`; `~0.01` bpw bias-free), subtract $\mu$ before `Q8_0`, and score `AWQ`/`QuaRot` using $\sigma_j=\operatorname{std}(x_j)$ instead of $\operatorname{RMS}(x_j)$.
**Nearest Textbook Move & Delta:** Nagel 2019 DFQ folds $(W-\hat{W})\mu$ post-hoc, leaving $\mu$ in scaling/activations. Delta: AC-only `AWQ`/`QuaRot` + centered `Q8_0` drops $\|R\mu\|^2$ and tightens dynamic range.
**30-s Kill Test:** Cached `SmolLM2-135M`/`Pythia-160M` + WikiText-2 (split cal/eval), i7-12700K/RX 6750 XT. Oracle: FP32 matmul (MSE, PPL/KL, warm median-of-5 `ms`/`GB/s`, setup included). Baselines: `Q2`/`Q3`+`AWQ`+`QuaRot`, +Nagel bias. Pass: $\ge$8% `down_proj` MSE or $\ge$0.2 PPL, $\le$1% overhead.
