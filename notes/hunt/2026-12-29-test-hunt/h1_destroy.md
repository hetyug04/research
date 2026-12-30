## Card 1: FP32 Filter Destroys CRT Moduli for Exact Sign

1. **Problem**: Exact $\operatorname{sgn}((AB)_{ij})$ on `int60` $N=4096$ matrices via `Ozaki-II-17` costs `102.2 ms` (`17` INT8 GEMMs+CRT) for 1 bit.
2. **Core Identity**: Set $\tilde{A}=\operatorname{rn}(2^{-59}A)$, $\tilde{B}=\operatorname{rn}(2^{-59}B)$, $\hat{C}=\operatorname{fl}(\tilde{A}\tilde{B})$ in FP32 ($u=2^{-24}$, $\gamma_K=\frac{Ku}{1-Ku}$). $|2^{-118}(AB)_{ij}-\hat{C}_{ij}|\le E_{ij}:=(\gamma_K+\frac{2u+u^2}{(1-u)^2})\|\tilde{A}_{i,:}\|_2\|\tilde{B}_{:,j}\|_2$. If $|\hat{C}_{ij}|>E_{ij}$, $\operatorname{sgn}((AB)_{ij})=\operatorname{sgn}(\hat{C}_{ij})$ is exact; only $S=\{(i,j):|\hat{C}_{ij}|\le E_{ij}\}$ ($\approx 1.2\%$ uniform) runs exact `int130`.
3. **Nearest Textbook Move & Delta**: Scalar FP filters (Shewchuk) guard small determinants; one `11.5 TF` FP32 GEMM (`12.0 ms`) plus $O(NK)$ norms destroys all `17` `Ozaki-II` moduli on $\sim 98.8\%$ of entries deterministically.
4. **30s Executable Kill Test**: ROCm HIP ($N=4096$ `int60` uniform plus planted exact-zero rows). Oracle: `Ozaki-II-17` (`0` errors). Baseline: `Ozaki-II-17` (`102.2 ms`). Pass: `0` errors, $\le 25\text{ ms}$.

## Card 2: Byte-Sliced `v_dot4` Destroys CRT in Exact $p$-adic Solves

1. **Problem**: Exact `int32` $AX=B$ ($N=4096$) via `Ozaki-II` CRT costs `61.3 ms`/GEMM plus Garner decoding.
2. **Core Identity**: For prime $p=251$, write $A_{ik}=-2^{31}+\sum_{b=0}^3 2^{8b}u_{ik}^{(b)}$ ($u_{ik}^{(b)}\in[0,255]$). With $Y_t=((A^{-1}\bmod p)(R_t\bmod p))\bmod p\in[0,250]$, $K=4096$ gives $K\cdot 255\cdot 250<2^{32}$, so $(AY_t)_{ij}=\sum_{b=0}^3 2^{8b}(\sum_k u_{ik}^{(b)}Y_{t,kj})-2^{31}\sum_k Y_{t,kj}$ and $R_{t+1}=(R_t-AY_t)/p$ are bit-exact in `5` `uint8` `v_dot4` GEMMs (`u32` accumulate).
3. **Nearest Textbook Move & Delta**: Dixon lifting normally evaluates $AY_t$ via `Ozaki-II` CRT; unsigned byte-slicing destroys all CRT moduli and Garner decoding (`21.8 ms` vs `61.3 ms`).
4. **30s Executable Kill Test**: ROCm HIP $AX=B$ step ($N=M=4096$, `int32` $A$). Oracle: exact `int64` (`0` errors). Baseline: `Ozaki-II-10` (`61.3 ms`). Pass: `0` errors, $\le 28\text{ ms}$/step.
