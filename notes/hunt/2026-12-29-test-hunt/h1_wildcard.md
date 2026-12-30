## Card 1: Exact Top-p via IEEE-754 Convexity Sandwich

1. **Problem**: Exact `top-p` nucleus set and probabilities over FP32 logits (`B=64, V=152,064`), `0` mismatches vs full `exp`+sort.
2. **Core Identity**: For `y=z-m<=0`, `L(y)=bitcast_f32(floor((2^23/ln2)*y+127*2^23))` obeys `(e*ln2/2)*L(y)<=e^y<=L(y)` (`0.94208*L(y)<=e^y<=L(y)`) by `2^f` convexity on `[0,1]`; `(bitcast_i32(L(y))>>20)` indexes log-buckets in 1 shift.
3. **Nearest Textbook Move & Delta**: Textbook `top-p` (PyTorch/FlashInfer) computes `expf` across all `V` or sorts fully; turning Schraudolph's bit-hack into a strict `5.79%` envelope prunes `>98%` of `V` before `expf`/sort.
4. **30s Executable Kill Test**: `B=64, V=152,064` Zipf+flat-tail FP32 logits on i7-12700K (12T); `0` token mismatches vs `std::sort+FP64 exp`; `>=2.5x` faster than 12T AVX2 `vexpf`+radix-sort.

---

## Card 2: Centered-Residue CRT-INT8 for Exact INT64 GEMM

1. **Problem**: Bit-exact `INT32` (`INT128`/`mod Q`) `N=4096` GEMM on RX 6750 XT (`31.5 TOPS` INT8, no INT64 mul).
2. **Core Identity**: Let `k=10` coprime odd moduli `m_r<=255` (`{255,253,251,247,241,239,233,229,227,223}`, `M=prod m_r>2^79`). Balanced residues `A^(r)=A mod_s m_r in [-127,127]` fit `INT8`; since `N*127^2<2^31`, `C_ij=sum_r (A^(r)B^(r) mod m_r)(M/m_r)inv_r mod_s M` is exact without K-loop reductions.
3. **Nearest Textbook Move & Delta**: GPU `INT64`/`FP64` GEMM uses emulated 64-bit MUL (`~0.7 TOPS`) or 1:16 FP64 (`0.72 TF`); centered `m_r<=255` doubles modulus range over `127`-capped RNS onto `31.5 TOPS` `v_dot4_i32_i8`.
4. **30s Executable Kill Test**: `4096x4096` random `INT32` GEMM on RX 6750 XT; `0`-bit error vs CPU `INT128`; `>=3.5x` vs tiled HIP `uint64` (`>=4x` vs `rocBLAS dgemm` at `k=8`).
