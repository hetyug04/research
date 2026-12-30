// cpu_dixon_ref.cpp
// Multi-threaded AVX2/OpenMP CPU baseline for exact Dixon p-adic lifting steps:
//   1. Exact int32 A (N x N) x uint8 Y (N x M) -> int64 P (N x M)
//   2. Exact uint8 C (N x N) x uint8 R (N x M) mod 251 -> uint8 Y (N x M)
//   3. Modular inverse A^{-1} mod 251 (N x N)
// Compiled as a shared DLL callable from Python ctypes.

#include <cstdint>
#include <cstring>
#include <vector>
#include <immintrin.h>
#include <omp.h>

extern "C" {

// Exact int32 A (N x K) x uint8 B (K x M) -> int64 C (N x M)
// Uses AVX2 _mm256_mullo_epi32 / _mm256_mul_epi32 on transposed/blocked B for speed.
__declspec(dllexport) void cpu_gemm_i32_u8_i64(
    const int32_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    int64_t* __restrict__ C,
    int N, int M, int K)
{
    if (M == 1) {
        // Fast bandwidth-bound GEMV: AVX2 4x int32 * uint8 -> int64
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            const int32_t* arow = A + (size_t)i * K;
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            int k = 0;
            for (; k + 7 < K; k += 8) {
                __m256i va = _mm256_loadu_si256((const __m256i*)(arow + k));
                // Load 8 uint8s -> 8 int32s
                __m128i vb8 = _mm_loadl_epi64((const __m128i*)(B + k));
                __m256i vb = _mm256_cvtepu8_epi32(vb8);
                // Split into even/odd lanes for exact 32x32->64 multiply (_mm256_mul_epi32 uses lanes 0,2,4,6)
                __m256i p_even = _mm256_mul_epi32(va, vb);
                __m256i va_odd = _mm256_srli_epi64(va, 32);
                __m256i vb_odd = _mm256_srli_epi64(vb, 32);
                __m256i p_odd  = _mm256_mul_epi32(va_odd, vb_odd);
                acc0 = _mm256_add_epi64(acc0, p_even);
                acc1 = _mm256_add_epi64(acc1, p_odd);
            }
            __m256i acc = _mm256_add_epi64(acc0, acc1);
            alignas(32) int64_t tmp[4];
            _mm256_store_si256((__m256i*)tmp, acc);
            int64_t sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
            for (; k < K; ++k) sum += (int64_t)arow[k] * (int64_t)B[k];
            C[i] = sum;
        }
        return;
    }

    // For M > 1: outer-product / register-blocked over j (blocks of 4 cols in AVX2 int64!)
    // Since each __m256i holds 4 int64s, process 4 columns at a time (or 8 cols = 2 ymm regs).
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        const int32_t* arow = A + (size_t)i * K;
        int64_t* crow = C + (size_t)i * M;
        int j = 0;
        for (; j + 7 < M; j += 8) {
            __m256i c0 = _mm256_setzero_si256();
            __m256i c1 = _mm256_setzero_si256();
            for (int k = 0; k < K; ++k) {
                __m256i va = _mm256_set1_epi64x((int64_t)arow[k]);
                const uint8_t* brow = B + (size_t)k * M + j;
                __m128i b0_8 = _mm_cvtsi32_si128(*(const int32_t*)(brow));
                __m128i b1_8 = _mm_cvtsi32_si128(*(const int32_t*)(brow + 4));
                __m256i vb0 = _mm256_cvtepu8_epi64(b0_8);
                __m256i vb1 = _mm256_cvtepu8_epi64(b1_8);
                // _mm256_mul_epi32 multiplies low 32 bits of each 64-bit lane signed!
                // Wait: arow[k] is int32 (sign-extended to int64, low 32 bits == int32 value)
                // and vb0 is uint8 in [0,255] (low 32 bits positive int32)!
                // So _mm256_mul_epi32(va, vb0) computes EXACT signed int32 * uint8 -> int64 for 4 cols at once!
                c0 = _mm256_add_epi64(c0, _mm256_mul_epi32(va, vb0));
                c1 = _mm256_add_epi64(c1, _mm256_mul_epi32(va, vb1));
            }
            _mm256_storeu_si256((__m256i*)(crow + j), c0);
            _mm256_storeu_si256((__m256i*)(crow + j + 4), c1);
        }
        for (; j < M; ++j) {
            int64_t sum = 0;
            for (int k = 0; k < K; ++k) {
                sum += (int64_t)arow[k] * (int64_t)B[(size_t)k * M + j];
            }
            crow[j] = sum;
        }
    }
}

// Fast exact uint8 C (N x K) x uint8 R (K x M) mod 251 -> uint8 Y (N x M)
// Uses AVX2 _mm256_maddubs_epi16? Wait: u8 x u8 max 250*250 = 62500 > 32767 (int16 overflow!).
// Use 32-bit accumulation: 8 cols at a time with _mm256_mullo_epi32!
__declspec(dllexport) void cpu_gemm_u8_mod251(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    uint8_t* __restrict__ Out,
    int N, int M, int K)
{
    if (M == 1) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            const uint8_t* arow = A + (size_t)i * K;
            __m256i acc = _mm256_setzero_si256();
            int k = 0;
            for (; k + 7 < K; k += 8) {
                __m256i va = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(arow + k)));
                __m256i vb = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(B + k)));
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(va, vb));
            }
            alignas(32) uint32_t tmp[8];
            _mm256_store_si256((__m256i*)tmp, acc);
            uint32_t s = 0;
            for (int t = 0; t < 8; ++t) s += tmp[t];
            for (; k < K; ++k) s += (uint32_t)arow[k] * (uint32_t)B[k];
            Out[i] = (uint8_t)(s % 251u);
        }
        return;
    }

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        const uint8_t* arow = A + (size_t)i * K;
        uint8_t* orow = Out + (size_t)i * M;
        int j = 0;
        for (; j + 15 < M; j += 16) {
            __m256i c0 = _mm256_setzero_si256();
            __m256i c1 = _mm256_setzero_si256();
            for (int k = 0; k < K; ++k) {
                __m256i va = _mm256_set1_epi32((int32_t)arow[k]);
                const uint8_t* brow = B + (size_t)k * M + j;
                __m256i vb0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)brow));
                __m256i vb1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(brow + 8)));
                c0 = _mm256_add_epi32(c0, _mm256_mullo_epi32(va, vb0));
                c1 = _mm256_add_epi32(c1, _mm256_mullo_epi32(va, vb1));
            }
            alignas(32) uint32_t t0[8], t1[8];
            _mm256_store_si256((__m256i*)t0, c0);
            _mm256_store_si256((__m256i*)t1, c1);
            for (int t = 0; t < 8; ++t) {
                orow[j + t] = (uint8_t)(t0[t] % 251u);
                orow[j + 8 + t] = (uint8_t)(t1[t] % 251u);
            }
        }
        for (; j < M; ++j) {
            uint32_t s = 0;
            for (int k = 0; k < K; ++k) s += (uint32_t)arow[k] * (uint32_t)B[(size_t)k * M + j];
            orow[j] = (uint8_t)(s % 251u);
        }
    }
}

// Fast CPU modular inverse mod 251 via Gauss-Jordan (returns 0 on success, -1 if singular)
__declspec(dllexport) int cpu_inv_mod251(const uint8_t* A_in, uint8_t* Inv_out, int N) {
    uint8_t inv_tbl[251];
    inv_tbl[0] = 0;
    for (int a = 1; a < 251; ++a) {
        int r = 1, b = a, e = 249;
        while (e > 0) {
            if (e & 1) r = (r * b) % 251;
            b = (b * b) % 251;
            e >>= 1;
        }
        inv_tbl[a] = (uint8_t)r;
    }

    std::vector<uint8_t> W((size_t)N * N);
    std::memcpy(W.data(), A_in, (size_t)N * N);
    std::memset(Inv_out, 0, (size_t)N * N);
    for (int i = 0; i < N; ++i) Inv_out[(size_t)i * N + i] = 1;

    for (int col = 0; col < N; ++col) {
        int piv = -1;
        for (int r = col; r < N; ++r) {
            if (W[(size_t)r * N + col] != 0) { piv = r; break; }
        }
        if (piv < 0) return -1;
        if (piv != col) {
            uint8_t* w1 = W.data() + (size_t)col * N;
            uint8_t* w2 = W.data() + (size_t)piv * N;
            uint8_t* i1 = Inv_out + (size_t)col * N;
            uint8_t* i2 = Inv_out + (size_t)piv * N;
            for (int j = col; j < N; ++j) std::swap(w1[j], w2[j]);
            for (int j = 0; j < N; ++j) std::swap(i1[j], i2[j]);
        }
        uint8_t inv_p = inv_tbl[W[(size_t)col * N + col]];
        uint8_t* w_piv = W.data() + (size_t)col * N;
        uint8_t* i_piv = Inv_out + (size_t)col * N;
        if (inv_p != 1) {
            for (int j = col; j < N; ++j) w_piv[j] = (uint8_t)(((uint32_t)w_piv[j] * inv_p) % 251u);
            for (int j = 0; j < N; ++j)   i_piv[j] = (uint8_t)(((uint32_t)i_piv[j] * inv_p) % 251u);
        }
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < N; ++r) {
            if (r == col) continue;
            uint8_t f = W[(size_t)r * N + col];
            if (f == 0) continue;
            uint8_t* wr = W.data() + (size_t)r * N;
            uint8_t* ir = Inv_out + (size_t)r * N;
            wr[col] = 0;
            uint32_t neg_f = 251u - (uint32_t)f;
            for (int j = col + 1; j < N; ++j) {
                wr[j] = (uint8_t)(((uint32_t)wr[j] + neg_f * (uint32_t)w_piv[j]) % 251u);
            }
            for (int j = 0; j < N; ++j) {
                ir[j] = (uint8_t)(((uint32_t)ir[j] + neg_f * (uint32_t)i_piv[j]) % 251u);
            }
        }
    }
    return 0;
}

// Fast panel Gauss-Jordan factorization mod 251 for blocked GPU inversion:
// Input: P (N x B uint8, row-major), k0 (starting pivot row).
// Performs B-step Gauss-Jordan with partial pivoting on rows [k0, N), replacing P in-place with T (N x B)
// where T[k0:k0+B, :] = P11^{-1} and T[other, :] = -P21 * P11^{-1} mod 251.
// Writes piv[0..B-1] (global pivot rows). Returns 0 on success, -1 if singular.
__declspec(dllexport) int cpu_panel_gj_mod251(uint8_t* P, int32_t* piv, int N, int B, int k0) {
    static uint8_t inv_tbl[251];
    static bool init = false;
    if (!init) {
        inv_tbl[0] = 0;
        for (int a = 1; a < 251; ++a) {
            int r = 1, b = a, e = 249;
            while (e > 0) {
                if (e & 1) r = (r * b) % 251;
                b = (b * b) % 251;
                e >>= 1;
            }
            inv_tbl[a] = (uint8_t)r;
        }
        init = true;
    }

    // In-place Gauss-Jordan on N x B panel P!
    // At step j (pivot row r0 = k0 + j, col j):
    //   1. Find pivot row pr >= r0 with P[pr, j] != 0
    //   2. Swap rows r0 and pr in P
    //   3. inv_p = inv_tbl[P[r0, j]]; P[r0, j] = 1; scale entire row r0 by inv_p
    //   4. For all r != r0: f = P[r, j]; if f != 0: P[r, j] = 0; P[r, :] = (P[r, :] - f * P[r0, :]) mod 251
    // Note: replacing column j with e_{r0} before eliminating means column j becomes the inverse column directly!
    for (int j = 0; j < B; ++j) {
        int r0 = k0 + j;
        int pr = -1;
        for (int r = r0; r < N; ++r) {
            if (P[(size_t)r * B + j] != 0) { pr = r; break; }
        }
        if (pr < 0) return -1;
        piv[j] = pr;
        if (pr != r0) {
            uint8_t* p1 = P + (size_t)r0 * B;
            uint8_t* p2 = P + (size_t)pr * B;
            for (int c = 0; c < B; ++c) std::swap(p1[c], p2[c]);
        }
        uint8_t* prow = P + (size_t)r0 * B;
        uint8_t inv_p = inv_tbl[prow[j]];
        prow[j] = 1;
        if (inv_p != 1) {
            for (int c = 0; c < B; ++c) {
                prow[c] = (uint8_t)(((uint32_t)prow[c] * inv_p) % 251u);
            }
        }
        // Eliminate all other rows r != r0
        #pragma omp parallel for schedule(static) if (N >= 1024)
        for (int r = 0; r < N; ++r) {
            if (r == r0) continue;
            uint8_t* row = P + (size_t)r * B;
            uint8_t f = row[j];
            if (f == 0) continue;
            row[j] = 0;
            uint32_t neg_f = 251u - (uint32_t)f;
            for (int c = 0; c < B; ++c) {
                row[c] = (uint8_t)(((uint32_t)row[c] + neg_f * (uint32_t)prow[c]) % 251u);
            }
        }
    }
    return 0;
}

} // extern "C"
