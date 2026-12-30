# Exact Top-k MIPS Proposals ($N=200\text{k}, D=768$, fp32, AVX2)

On i7-12700K (25 MB L3, ~50 GB/s DRAM), B1 (`sgemv`, 614 MB) is DRAM-bound; B2 (fp32 PCA+CS) reads 4 B/dim across all $N$ vectors; B3 (full `int8`, 154 MB) exceeds L3 by 6x and loses precision under anisotropic variance. All bounds add conservative FP32/query-quant slack $\varepsilon$ and upward-rounded norms for guaranteed 100.0% recall.

## 1. Two-Level Centroid-Residual Exact Pruning
- **Exact Bound:** Partition $X$ into $C=2048$ clusters with centroids $\mu_c$, residuals $r_i=x_i-\mu_c$, and max radii $R_{c,P}=\max_{i\in c}\|r_{i,P}\|_2$, $R_{c,\perp}=\max_{i\in c}\|r_{i,\perp}\|_2$ on PCA prefix $P$ and tail $\perp$.
  - Cluster skip: $q^\top x_i \le q^\top \mu_c + \|q_P\|_2 R_{c,P} + \|q_\perp\|_2 R_{c,\perp} + \varepsilon < \tau$.
  - Member prune: $q^\top x_i \le q^\top \mu_c + q_P^\top r_{i,P} + \|q_\perp\|_2 \|r_{i,\perp}\|_2 + \varepsilon < \tau$.
- **Why it beats B1/B2/B3:** Centroids occupy 6 MB (L3-resident); scoring $QM^\top$ via `sgemv`/`sgemm` and visiting top clusters first raises $\tau$ immediately. Skipped clusters cost 0 DRAM bytes/vector (beating B2/B3 full scans), and $\|r_{i,\perp}\|_2$ tightens B2's $\|x_{i,\perp}\|_2$.
- **Kill & Stress:** Kill if cluster skip <40% or slower than B2/B3 at $\alpha=1.0$. Stress: $\alpha=0$ ($R_c\approx\|x\|_2$ kills skipping) and near-tied top-$k$.

## 2. Variance-Matched Mixed-Bitwidth Rotated Prefix + Exact Residual
- **Exact Bound:** Rotate $X$ by orthogonal PCA $U$. Pack top $r_1=32$ dims in `int8`, next $r_2=64$ in `int4` (scales $\propto\sqrt{\lambda_j}$), omitting 672 tail dims $\perp$. Store upward-rounded `fp16` exact norms $e_{i,g}=\|x_{i,g}-\hat{x}_{i,g}\|_2$ ($g\in\{1,2\}$) and $e_{i,\perp}=\|x_{i,\perp}\|_2$:
  - $q^\top x_i \le q_1^\top \hat{x}_{i,1} + q_2^\top \hat{x}_{i,2} + \|q_1\|_2 e_{i,1} + \|q_2\|_2 e_{i,2} + \|q_\perp\|_2 e_{i,\perp} + \varepsilon < \tau$.
- **Why it beats B1/B2/B3:** Filter size is 70 B/vector = 14 MB, fitting inside 25 MB L3 (vs 154 MB DRAM for B3, 50–80 MB for B2). AVX2 computes 32 `int8` / 64 `int4` dims per load (`vpmaddubsw`/`vpmaddwd`), while block scaling avoids B3's anisotropic quantization collapse.
- **Kill & Stress:** Kill if fp32 survivors >3% at $\alpha=1.0$ or unpack cost loses to B2/B3. Stress: $\alpha=0$ (large $e_{i,\perp}$) and tail-aligned queries.

## 3. Tiled SoA Query-Adaptive Coordinate Pruning
- **Exact Bound:** Store rotated $X$ in column-major tiles ($T=4096$ vectors $\times$ 1 dim). Per query, sort dims by descending $|q_j|\sigma_j$. After $s$ columns $S$, update $p_i=\sum_{j\in S} q_j x_{i,j}$ and exact remaining norm via Pythagorean subtraction (slack $\gamma_s$ guards cancellation):
  - $q^\top x_i \le p_i + \|q_{\bar{S}}\|_2 \sqrt{\max(0, \|x_i\|_2^2 - \sum_{j\in S} x_{i,j}^2) + \gamma_s \|x_i\|_2^2} + \varepsilon < \tau$.
- **Why it beats B1/B2/B3:** Tile state (`p_i`, `rem_sq`) is 32 KB (<48 KB L1D) with unit-stride AVX2 FMAs. Dynamic $|q_j|\sigma_j$ order shrinks $\|q_{\bar{S}}\|_2$ faster than B2's static prefix—even at $\alpha=0$ via query order statistics—skipping unvisited DRAM columns (beating B1/B3); switch to sparse exact finish below 15% survival.
- **Kill & Stress:** Kill if >128 columns are needed for 85% pruning or gather latency offsets DRAM savings. Stress: $\alpha=0$ with flat query $|q_j|=\text{const}$ and near-tied top-$k$.
