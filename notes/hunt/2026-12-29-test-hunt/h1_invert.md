# Hunt H1-1 (`Invert`) — Exact Top-10 MIPS (`N=200K, D=768`)

## Card 1: Clip-4 + Inverted Excess

1. **Problem:** `B3_Int8_Asym` reads `150.30 MiB` (`4.67 ms` @ B=1, `0.77 ms` @ B=8) because coordinate tails stretch vector ranges, requiring 8 bits/dim (`α=1.0/0.0`).
2. **Core Identity:** Set $\tau_i = 2.4\|x_i\|_2/\sqrt{D}$ and $x_i = \hat{c}_i^{(4)} + e_i + r_i$ (4-bit $\hat{c}_i^{(4)}$ on $[-\tau_i,\tau_i]$, excess $e_{i,j}=x_{i,j}-\text{clip}(x_{i,j},-\tau_i,\tau_i)$, exact FP16 $\|r_i\|_2\approx 0.092\|x_i\|_2$):
   $$\langle q,x_i\rangle \le \langle q,\hat{c}_i^{(4)}\rangle + \langle q,e_i\rangle + \|q\|_2\|r_i\|_2$$
3. **Nearest Textbook Move & Delta:** AWQ/SpQR omit exact bounds; `M2_Mixed_8_4` fixes PCA dims (`100%` rerank at `α=0.0`). Inverting overflow into CSC lists + $\|r_i\|_2$ reads `~83 MiB` (`~95%` pruned).
4. **30s Executable Kill Test:** C/AVX2 on `N=50K, D=768, k=10` (`α=1.0/0.0`, 64 queries) vs `B3_Int8_Asym` + FP32 oracle. Pass: `100%` recall, bytes `<= 0.60x`, B=1 `< 0.72x` ms.

## Card 2: Centered-Tail Bit-Split Int8

1. **Problem:** `B3_Int8_Asym` reads `150.30 MiB` (`4.67 ms` @ B=1) before pruning; `M3_Tiled_SoA` truncates dimensions (`553.7` cols at `α=0.0`).
2. **Core Identity:** Keep top-$m$ bits $u_i^{(m)}$ of `uint8` $u_i$, center LSBs at $\mu_m=\frac{2^{8-m}-1}{2}$, store FP16 $\|r_i^{(m)}\|_2$ (`0.132` at $m=4$, `0.063` at $m=5$):
   $$\langle q,x_i\rangle \le (x_{\min,i}+s_i\mu_m)\textstyle\sum_j q_j + s_i\langle q,u_i^{(m)}\rangle + \|q\|_2\|r_i^{(m)}\|_2$$
3. **Nearest Textbook Move & Delta:** Classic bit-truncation uses $\ell_1$ bound $\|q\|_1 s_i(2^{8-m}-1)$ (`0.375` at $m=4$, `0%` pruned). Inverting LSBs into midpoint bias + $\|r_i^{(m)}\|_2$ scans `4-bit` + `31%` `1-bit` (`78.9 MiB`, `99.3%` pruned).
4. **30s Executable Kill Test:** C/AVX2 on `N=50K, D=768, k=10` (`α=1.0/0.0`, 64 queries) vs `B3_Int8_Asym` + FP32 oracle. Pass: `100%` recall, bytes `<= 0.58x`, B=1 `< 0.70x` ms.
