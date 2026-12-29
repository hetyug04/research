// wrapfloat_bench.cpp
// Comprehensive exact-integer GEMM benchmark & adversarial break-point test suite:
//   - OpenBLAS FP64 dgemm (unsplit broken baseline + Karatsuba + Pure CRT)
//   - Hand-tuned AVX2+OpenMP uint32 wraparound GEMM (6x16 register microkernel)
//   - Hand-tuned AVX2+OpenMP uint64 wraparound GEMM (3x8 register microkernel)
//   - Hand-tuned AVX2+OpenMP native exact int32->int128 GEMM (carry-free unsigned-offset 4x8)
//   - Hand-tuned AVX2+OpenMP native exact int60->int192 GEMM (2x30-bit split / exact)
//   - WrapFloat-32 (1 dgemm + 1 AVX2 uint32 + centered snap)
//   - WrapFloat-64 (1 dgemm + 1 AVX2 uint64 + centered snap, for int48->int106)
//   - WrapFloat-Karatsuba-60 (3 dgemm + 3 AVX2 uint32, for int60->int130)
//   - Hybrid-CRT controls (1 u32 + 2 dgemm for int32; 1 u64 + 3 dgemm for int60)

#include <immintrin.h>
#include <omp.h>
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// ============================================================================
// OpenBLAS dynamic loader (uses SciPy's exact OpenBLAS 0.3.28 AVX2 library)
// ============================================================================
using cblas_dgemm_fn = void (*)(int Order, int TransA, int TransB,
                                int M, int N, int K,
                                double alpha, const double* A, int lda,
                                const double* B, int ldb,
                                double beta, double* C, int ldc);
using set_threads_fn = void (*)(int);
using get_threads_fn = int (*)();

static cblas_dgemm_fn g_dgemm = nullptr;
static set_threads_fn g_set_blas_threads = nullptr;
static get_threads_fn g_get_blas_threads = nullptr;

static bool load_openblas(const std::string& dll_path) {
    HMODULE h = LoadLibraryA(dll_path.c_str());
    if (!h) {
        std::cerr << "Failed to load OpenBLAS DLL: " << dll_path << " err=" << GetLastError() << "\n";
        return false;
    }
    g_dgemm = (cblas_dgemm_fn)GetProcAddress(h, "scipy_cblas_dgemm");
    g_set_blas_threads = (set_threads_fn)GetProcAddress(h, "scipy_openblas_set_num_threads");
    g_get_blas_threads = (get_threads_fn)GetProcAddress(h, "scipy_openblas_get_num_threads");
    if (!g_dgemm || !g_set_blas_threads) {
        std::cerr << "Failed to resolve OpenBLAS symbols\n";
        return false;
    }
    return true;
}

static inline void call_dgemm(int M, int N, int K, const double* A, const double* B, double* C) {
    // CblasRowMajor = 101, CblasNoTrans = 111
    g_dgemm(101, 111, 111, M, N, K, 1.0, A, K, B, N, 0.0, C, N);
}

// ============================================================================
// Aligned memory helper
// ============================================================================
template <typename T>
struct AlignedVec {
    T* ptr = nullptr;
    size_t n = 0;
    AlignedVec() = default;
    explicit AlignedVec(size_t count) { resize(count); }
    ~AlignedVec() { if (ptr) _aligned_free(ptr); }
    AlignedVec(const AlignedVec&) = delete;
    AlignedVec& operator=(const AlignedVec&) = delete;
    AlignedVec(AlignedVec&& o) noexcept : ptr(o.ptr), n(o.n) { o.ptr = nullptr; o.n = 0; }
    void resize(size_t count) {
        if (ptr) _aligned_free(ptr);
        n = count;
        size_t bytes = ((count * sizeof(T) + 63) / 64) * 64;
        if (bytes == 0) bytes = 64;
        ptr = (T*)_aligned_malloc(bytes, 64);
        std::memset(ptr, 0, bytes);
    }
    T* data() { return ptr; }
    const T* data() const { return ptr; }
    T& operator[](size_t i) { return ptr[i]; }
    const T& operator[](size_t i) const { return ptr[i]; }
    size_t size() const { return n; }
};

// ============================================================================
// Exact 192-bit signed integer for int60 x int60 -> int130 (and exact oracle)
// Stored in two's complement: lo (u64), mid (u64), hi (i64)
// ============================================================================
struct Int192 {
    uint64_t lo = 0;
    uint64_t mid = 0;
    int64_t hi = 0;

    static Int192 from_i128(__int128 v) {
        Int192 r;
        r.lo = (uint64_t)v;
        r.mid = (uint64_t)((__uint128_t)v >> 64);
        r.hi = (v < 0) ? -1LL : 0LL;
        return r;
    }
    static Int192 from_u128(__uint128_t v) {
        Int192 r;
        r.lo = (uint64_t)v;
        r.mid = (uint64_t)(v >> 64);
        r.hi = 0;
        return r;
    }
    static Int192 shl_i128(__int128 v, int shift) {
        // shift in [0, 64]
        Int192 r = from_i128(v);
        if (shift == 0) return r;
        uint64_t new_lo = r.lo << shift;
        uint64_t new_mid = (r.mid << shift) | (r.lo >> (64 - shift));
        int64_t new_hi = (int64_t)(((uint64_t)r.hi << shift) | (r.mid >> (64 - shift)));
        return {new_lo, new_mid, new_hi};
    }
    bool operator==(const Int192& o) const {
        return lo == o.lo && mid == o.mid && hi == o.hi;
    }
    bool operator!=(const Int192& o) const { return !(*this == o); }
};

static inline Int192 add192(const Int192& a, const Int192& b) {
    Int192 r;
    unsigned __int128 s0 = (unsigned __int128)a.lo + b.lo;
    r.lo = (uint64_t)s0;
    unsigned __int128 s1 = (unsigned __int128)a.mid + b.mid + (uint64_t)(s0 >> 64);
    r.mid = (uint64_t)s1;
    r.hi = a.hi + b.hi + (int64_t)(s1 >> 64);
    return r;
}

static inline Int192 sub192(const Int192& a, const Int192& b) {
    Int192 r;
    uint64_t borrow0 = (a.lo < b.lo) ? 1 : 0;
    r.lo = a.lo - b.lo;
    uint64_t t = a.mid - b.mid;
    uint64_t borrow1 = (a.mid < b.mid) ? 1 : 0;
    if (t < borrow0) borrow1 = 1;
    r.mid = t - borrow0;
    r.hi = a.hi - b.hi - (int64_t)borrow1;
    return r;
}

// Multiply Int192 (non-negative) by uint64_t small scalar
static inline Int192 mul192_u64(const Int192& a, uint64_t b) {
    unsigned __int128 p0 = (unsigned __int128)a.lo * b;
    unsigned __int128 p1 = (unsigned __int128)a.mid * b + (p0 >> 64);
    uint64_t p2 = (uint64_t)a.hi * b + (uint64_t)(p1 >> 64);
    return {(uint64_t)p0, (uint64_t)p1, (int64_t)p2};
}

static inline bool ge192_unsigned(const Int192& a, const Int192& b) {
    if ((uint64_t)a.hi != (uint64_t)b.hi) return (uint64_t)a.hi > (uint64_t)b.hi;
    if (a.mid != b.mid) return a.mid > b.mid;
    return a.lo >= b.lo;
}

// ============================================================================
// Exact IEEE-754 double -> __int128 rounding (zero subtraction error!)
// ============================================================================
static inline __int128 double_to_int128_round(double x) {
    x = std::rint(x);
    if (x == 0.0) return 0;
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    bool neg = (bits >> 63) != 0;
    int exp = (int)((bits >> 52) & 0x7FF) - 1023;
    uint64_t mant = (bits & ((1ULL << 52) - 1)) | (1ULL << 52);
    __uint128_t mag;
    if (exp < 52) {
        mag = mant >> (52 - exp);
    } else {
        mag = (__uint128_t)mant << (exp - 52);
    }
    return neg ? -(__int128)mag : (__int128)mag;
}

// ============================================================================
// 1. Hand-tuned AVX2+OpenMP uint32 wraparound GEMM (mod 2^32)
//    6x16 register microkernel (12 acc + 2 B + 2 A = 16 YMMs, zero spills)
// ============================================================================
static void pack_A_u32(int M, int K, const uint32_t* A, int lda, uint32_t* Ap) {
    constexpr int MR = 6;
    int i = 0;
    for (; i + MR <= M; i += MR) {
        uint32_t* dst = Ap + (size_t)i * K;
        for (int k = 0; k < K; ++k) {
            dst[0] = A[(size_t)(i + 0) * lda + k];
            dst[1] = A[(size_t)(i + 1) * lda + k];
            dst[2] = A[(size_t)(i + 2) * lda + k];
            dst[3] = A[(size_t)(i + 3) * lda + k];
            dst[4] = A[(size_t)(i + 4) * lda + k];
            dst[5] = A[(size_t)(i + 5) * lda + k];
            dst += MR;
        }
    }
    if (i < M) {
        int rem = M - i;
        uint32_t* dst = Ap + (size_t)i * K;
        for (int k = 0; k < K; ++k) {
            for (int r = 0; r < rem; ++r) dst[r] = A[(size_t)(i + r) * lda + k];
            for (int r = rem; r < MR; ++r) dst[r] = 0;
            dst += MR;
        }
    }
}

static void pack_B_u32(int K, int N, const uint32_t* B, int ldb, uint32_t* Bp) {
    constexpr int NR = 16;
    int j = 0;
    for (; j + NR <= N; j += NR) {
        uint32_t* dst = Bp + (size_t)j * K;
        for (int k = 0; k < K; ++k) {
            const uint32_t* src = B + (size_t)k * ldb + j;
            _mm256_storeu_si256((__m256i*)(dst + 0), _mm256_loadu_si256((const __m256i*)(src + 0)));
            _mm256_storeu_si256((__m256i*)(dst + 8), _mm256_loadu_si256((const __m256i*)(src + 8)));
            dst += NR;
        }
    }
    if (j < N) {
        int rem = N - j;
        uint32_t* dst = Bp + (size_t)j * K;
        for (int k = 0; k < K; ++k) {
            const uint32_t* src = B + (size_t)k * ldb + j;
            for (int c = 0; c < rem; ++c) dst[c] = src[c];
            for (int c = rem; c < NR; ++c) dst[c] = 0;
            dst += NR;
        }
    }
}

static inline void ukernel_6x16_u32(int K, const uint32_t* __restrict Ap,
                                    const uint32_t* __restrict Bp,
                                    uint32_t* __restrict C, int ldc,
                                    int mr_eff, int nr_eff, bool first_k) {
    __m256i c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (first_k) {
        c00 = _mm256_setzero_si256(); c01 = _mm256_setzero_si256();
        c10 = _mm256_setzero_si256(); c11 = _mm256_setzero_si256();
        c20 = _mm256_setzero_si256(); c21 = _mm256_setzero_si256();
        c30 = _mm256_setzero_si256(); c31 = _mm256_setzero_si256();
        c40 = _mm256_setzero_si256(); c41 = _mm256_setzero_si256();
        c50 = _mm256_setzero_si256(); c51 = _mm256_setzero_si256();
    } else if (mr_eff == 6 && nr_eff == 16) {
        c00 = _mm256_loadu_si256((const __m256i*)(C + 0 * ldc));     c01 = _mm256_loadu_si256((const __m256i*)(C + 0 * ldc + 8));
        c10 = _mm256_loadu_si256((const __m256i*)(C + 1 * ldc));     c11 = _mm256_loadu_si256((const __m256i*)(C + 1 * ldc + 8));
        c20 = _mm256_loadu_si256((const __m256i*)(C + 2 * ldc));     c21 = _mm256_loadu_si256((const __m256i*)(C + 2 * ldc + 8));
        c30 = _mm256_loadu_si256((const __m256i*)(C + 3 * ldc));     c31 = _mm256_loadu_si256((const __m256i*)(C + 3 * ldc + 8));
        c40 = _mm256_loadu_si256((const __m256i*)(C + 4 * ldc));     c41 = _mm256_loadu_si256((const __m256i*)(C + 4 * ldc + 8));
        c50 = _mm256_loadu_si256((const __m256i*)(C + 5 * ldc));     c51 = _mm256_loadu_si256((const __m256i*)(C + 5 * ldc + 8));
    } else {
        alignas(32) uint32_t tmp[6][16] = {};
        for (int r = 0; r < mr_eff; ++r)
            for (int c = 0; c < nr_eff; ++c) tmp[r][c] = C[r * ldc + c];
        c00 = _mm256_load_si256((const __m256i*)tmp[0]); c01 = _mm256_load_si256((const __m256i*)(tmp[0] + 8));
        c10 = _mm256_load_si256((const __m256i*)tmp[1]); c11 = _mm256_load_si256((const __m256i*)(tmp[1] + 8));
        c20 = _mm256_load_si256((const __m256i*)tmp[2]); c21 = _mm256_load_si256((const __m256i*)(tmp[2] + 8));
        c30 = _mm256_load_si256((const __m256i*)tmp[3]); c31 = _mm256_load_si256((const __m256i*)(tmp[3] + 8));
        c40 = _mm256_load_si256((const __m256i*)tmp[4]); c41 = _mm256_load_si256((const __m256i*)(tmp[4] + 8));
        c50 = _mm256_load_si256((const __m256i*)tmp[5]); c51 = _mm256_load_si256((const __m256i*)(tmp[5] + 8));
    }

    int k = 0;
    for (; k + 4 <= K; k += 4) {
        for (int u = 0; u < 4; ++u) {
            __m256i b0 = _mm256_load_si256((const __m256i*)(Bp + 0));
            __m256i b1 = _mm256_load_si256((const __m256i*)(Bp + 8));
            __m256i a = _mm256_set1_epi32((int)Ap[0]);
            c00 = _mm256_add_epi32(c00, _mm256_mullo_epi32(a, b0));
            c01 = _mm256_add_epi32(c01, _mm256_mullo_epi32(a, b1));
            a = _mm256_set1_epi32((int)Ap[1]);
            c10 = _mm256_add_epi32(c10, _mm256_mullo_epi32(a, b0));
            c11 = _mm256_add_epi32(c11, _mm256_mullo_epi32(a, b1));
            a = _mm256_set1_epi32((int)Ap[2]);
            c20 = _mm256_add_epi32(c20, _mm256_mullo_epi32(a, b0));
            c21 = _mm256_add_epi32(c21, _mm256_mullo_epi32(a, b1));
            a = _mm256_set1_epi32((int)Ap[3]);
            c30 = _mm256_add_epi32(c30, _mm256_mullo_epi32(a, b0));
            c31 = _mm256_add_epi32(c31, _mm256_mullo_epi32(a, b1));
            a = _mm256_set1_epi32((int)Ap[4]);
            c40 = _mm256_add_epi32(c40, _mm256_mullo_epi32(a, b0));
            c41 = _mm256_add_epi32(c41, _mm256_mullo_epi32(a, b1));
            a = _mm256_set1_epi32((int)Ap[5]);
            c50 = _mm256_add_epi32(c50, _mm256_mullo_epi32(a, b0));
            c51 = _mm256_add_epi32(c51, _mm256_mullo_epi32(a, b1));
            Ap += 6;
            Bp += 16;
        }
    }
    for (; k < K; ++k) {
        __m256i b0 = _mm256_load_si256((const __m256i*)(Bp + 0));
        __m256i b1 = _mm256_load_si256((const __m256i*)(Bp + 8));
        __m256i a = _mm256_set1_epi32((int)Ap[0]);
        c00 = _mm256_add_epi32(c00, _mm256_mullo_epi32(a, b0));
        c01 = _mm256_add_epi32(c01, _mm256_mullo_epi32(a, b1));
        a = _mm256_set1_epi32((int)Ap[1]);
        c10 = _mm256_add_epi32(c10, _mm256_mullo_epi32(a, b0));
        c11 = _mm256_add_epi32(c11, _mm256_mullo_epi32(a, b1));
        a = _mm256_set1_epi32((int)Ap[2]);
        c20 = _mm256_add_epi32(c20, _mm256_mullo_epi32(a, b0));
        c21 = _mm256_add_epi32(c21, _mm256_mullo_epi32(a, b1));
        a = _mm256_set1_epi32((int)Ap[3]);
        c30 = _mm256_add_epi32(c30, _mm256_mullo_epi32(a, b0));
        c31 = _mm256_add_epi32(c31, _mm256_mullo_epi32(a, b1));
        a = _mm256_set1_epi32((int)Ap[4]);
        c40 = _mm256_add_epi32(c40, _mm256_mullo_epi32(a, b0));
        c41 = _mm256_add_epi32(c41, _mm256_mullo_epi32(a, b1));
        a = _mm256_set1_epi32((int)Ap[5]);
        c50 = _mm256_add_epi32(c50, _mm256_mullo_epi32(a, b0));
        c51 = _mm256_add_epi32(c51, _mm256_mullo_epi32(a, b1));
        Ap += 6;
        Bp += 16;
    }

    if (mr_eff == 6 && nr_eff == 16) {
        _mm256_storeu_si256((__m256i*)(C + 0 * ldc), c00); _mm256_storeu_si256((__m256i*)(C + 0 * ldc + 8), c01);
        _mm256_storeu_si256((__m256i*)(C + 1 * ldc), c10); _mm256_storeu_si256((__m256i*)(C + 1 * ldc + 8), c11);
        _mm256_storeu_si256((__m256i*)(C + 2 * ldc), c20); _mm256_storeu_si256((__m256i*)(C + 2 * ldc + 8), c21);
        _mm256_storeu_si256((__m256i*)(C + 3 * ldc), c30); _mm256_storeu_si256((__m256i*)(C + 3 * ldc + 8), c31);
        _mm256_storeu_si256((__m256i*)(C + 4 * ldc), c40); _mm256_storeu_si256((__m256i*)(C + 4 * ldc + 8), c41);
        _mm256_storeu_si256((__m256i*)(C + 5 * ldc), c50); _mm256_storeu_si256((__m256i*)(C + 5 * ldc + 8), c51);
    } else {
        alignas(32) uint32_t tmp[6][16];
        _mm256_store_si256((__m256i*)tmp[0], c00); _mm256_store_si256((__m256i*)(tmp[0] + 8), c01);
        _mm256_store_si256((__m256i*)tmp[1], c10); _mm256_store_si256((__m256i*)(tmp[1] + 8), c11);
        _mm256_store_si256((__m256i*)tmp[2], c20); _mm256_store_si256((__m256i*)(tmp[2] + 8), c21);
        _mm256_store_si256((__m256i*)tmp[3], c30); _mm256_store_si256((__m256i*)(tmp[3] + 8), c31);
        _mm256_store_si256((__m256i*)tmp[4], c40); _mm256_store_si256((__m256i*)(tmp[4] + 8), c41);
        _mm256_store_si256((__m256i*)tmp[5], c50); _mm256_store_si256((__m256i*)(tmp[5] + 8), c51);
        for (int r = 0; r < mr_eff; ++r)
            for (int c = 0; c < nr_eff; ++c) C[r * ldc + c] = tmp[r][c];
    }
}

static void gemm_u32_avx2(int M, int N, int K,
                          const uint32_t* A, const uint32_t* B, uint32_t* C,
                          int nthreads) {
    constexpr int MC = 144; // multiple of 6
    constexpr int KC = 256;
    constexpr int NC = 512; // multiple of 16
    constexpr int MR = 6;
    constexpr int NR = 16;

    // Pre-allocate packed B buffer per jc/kc block; parallelize across ic panels
    AlignedVec<uint32_t> Bp((size_t)((NC + NR - 1) / NR * NR) * KC);
    int num_ic = (M + MC - 1) / MC;
    std::vector<AlignedVec<uint32_t>> Ap_pool(nthreads);
    for (int t = 0; t < nthreads; ++t)
        Ap_pool[t].resize((size_t)((MC + MR - 1) / MR * MR) * KC);

    for (int jc = 0; jc < N; jc += NC) {
        int nb = std::min(NC, N - jc);
        int nb_pad = ((nb + NR - 1) / NR) * NR;
        for (int pc = 0; pc < K; pc += KC) {
            int kb = std::min(KC, K - pc);
            bool first_k = (pc == 0);
            // Parallel pack B across NR panels
            #pragma omp parallel for num_threads(nthreads) schedule(static)
            for (int j = 0; j < nb; j += NR) {
                int nr_eff = std::min(NR, nb - j);
                uint32_t* dst = Bp.data() + (size_t)j * kb;
                for (int k = 0; k < kb; ++k) {
                    const uint32_t* src = B + (size_t)(pc + k) * N + (jc + j);
                    if (nr_eff == NR) {
                        _mm256_storeu_si256((__m256i*)(dst + 0), _mm256_loadu_si256((const __m256i*)(src + 0)));
                        _mm256_storeu_si256((__m256i*)(dst + 8), _mm256_loadu_si256((const __m256i*)(src + 8)));
                    } else {
                        for (int c = 0; c < nr_eff; ++c) dst[c] = src[c];
                        for (int c = nr_eff; c < NR; ++c) dst[c] = 0;
                    }
                    dst += NR;
                }
            }

            // Parallel over M blocks (or M panels if small M)
            int total_mr = (M + MR - 1) / MR;
            if (num_ic >= nthreads) {
                #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
                for (int bi = 0; bi < num_ic; ++bi) {
                    int tid = omp_get_thread_num();
                    int ic = bi * MC;
                    int mb = std::min(MC, M - ic);
                    uint32_t* Ap = Ap_pool[tid].data();
                    pack_A_u32(mb, kb, A + (size_t)ic * K + pc, K, Ap);
                    for (int jr = 0; jr < nb; jr += NR) {
                        int nr_eff = std::min(NR, nb - jr);
                        const uint32_t* b_ptr = Bp.data() + (size_t)jr * kb;
                        for (int ir = 0; ir < mb; ir += MR) {
                            int mr_eff = std::min(MR, mb - ir);
                            ukernel_6x16_u32(kb, Ap + (size_t)ir * kb, b_ptr,
                                             C + (size_t)(ic + ir) * N + (jc + jr), N,
                                             mr_eff, nr_eff, first_k);
                        }
                    }
                }
            } else {
                // Finer-grain parallelism over 6-row strips when M is small (e.g. 256, 512)
                #pragma omp parallel num_threads(nthreads)
                {
                    int tid = omp_get_thread_num();
                    uint32_t* Ap = Ap_pool[tid].data(); // only needs MR * kb
                    #pragma omp for schedule(dynamic, 2)
                    for (int strip = 0; strip < total_mr; ++strip) {
                        int ic = strip * MR;
                        int mr_eff = std::min(MR, M - ic);
                        pack_A_u32(mr_eff, kb, A + (size_t)ic * K + pc, K, Ap);
                        for (int jr = 0; jr < nb; jr += NR) {
                            int nr_eff = std::min(NR, nb - jr);
                            ukernel_6x16_u32(kb, Ap, Bp.data() + (size_t)jr * kb,
                                             C + (size_t)ic * N + (jc + jr), N,
                                             mr_eff, nr_eff, first_k);
                        }
                    }
                }
            }
            (void)nb_pad;
        }
    }
}

// ============================================================================
// 2. Hand-tuned AVX2+OpenMP uint64 wraparound GEMM (mod 2^64)
//    Uses 3x8 microkernel with split lo32/hi32 in 64-bit lanes:
//      acc_ll += a_lo * b_lo  (vpmuludq, 4 lanes/op, 2/cycle!)
//      acc_lh += a_lo * b_hi + a_hi * b_lo  (only low 32 bits needed!)
//      final: acc_ll + (acc_lh << 32)
// ============================================================================
static inline void ukernel_3x8_u64(int K, const uint64_t* __restrict Ap,
                                   const uint64_t* __restrict Bp_lo,
                                   const uint64_t* __restrict Bp_hi,
                                   uint64_t* __restrict C, int ldc,
                                   int mr_eff, int nr_eff, bool first_k) {
    __m256i ll00 = _mm256_setzero_si256(), ll01 = _mm256_setzero_si256();
    __m256i ll10 = _mm256_setzero_si256(), ll11 = _mm256_setzero_si256();
    __m256i ll20 = _mm256_setzero_si256(), ll21 = _mm256_setzero_si256();
    __m256i hi00 = _mm256_setzero_si256(), hi01 = _mm256_setzero_si256();
    __m256i hi10 = _mm256_setzero_si256(), hi11 = _mm256_setzero_si256();
    __m256i hi20 = _mm256_setzero_si256(), hi21 = _mm256_setzero_si256();

    for (int k = 0; k < K; ++k) {
        __m256i bl0 = _mm256_load_si256((const __m256i*)(Bp_lo + 0));
        __m256i bl1 = _mm256_load_si256((const __m256i*)(Bp_lo + 4));
        __m256i bh0 = _mm256_load_si256((const __m256i*)(Bp_hi + 0));
        __m256i bh1 = _mm256_load_si256((const __m256i*)(Bp_hi + 4));

        uint64_t a0 = Ap[0];
        __m256i al = _mm256_set1_epi64x((int64_t)(uint32_t)a0);
        __m256i ah = _mm256_set1_epi64x((int64_t)(uint32_t)(a0 >> 32));
        ll00 = _mm256_add_epi64(ll00, _mm256_mul_epu32(al, bl0));
        ll01 = _mm256_add_epi64(ll01, _mm256_mul_epu32(al, bl1));
        hi00 = _mm256_add_epi64(hi00, _mm256_add_epi64(_mm256_mul_epu32(al, bh0), _mm256_mul_epu32(ah, bl0)));
        hi01 = _mm256_add_epi64(hi01, _mm256_add_epi64(_mm256_mul_epu32(al, bh1), _mm256_mul_epu32(ah, bl1)));

        uint64_t a1 = Ap[1];
        al = _mm256_set1_epi64x((int64_t)(uint32_t)a1);
        ah = _mm256_set1_epi64x((int64_t)(uint32_t)(a1 >> 32));
        ll10 = _mm256_add_epi64(ll10, _mm256_mul_epu32(al, bl0));
        ll11 = _mm256_add_epi64(ll11, _mm256_mul_epu32(al, bl1));
        hi10 = _mm256_add_epi64(hi10, _mm256_add_epi64(_mm256_mul_epu32(al, bh0), _mm256_mul_epu32(ah, bl0)));
        hi11 = _mm256_add_epi64(hi11, _mm256_add_epi64(_mm256_mul_epu32(al, bh1), _mm256_mul_epu32(ah, bl1)));

        uint64_t a2 = Ap[2];
        al = _mm256_set1_epi64x((int64_t)(uint32_t)a2);
        ah = _mm256_set1_epi64x((int64_t)(uint32_t)(a2 >> 32));
        ll20 = _mm256_add_epi64(ll20, _mm256_mul_epu32(al, bl0));
        ll21 = _mm256_add_epi64(ll21, _mm256_mul_epu32(al, bl1));
        hi20 = _mm256_add_epi64(hi20, _mm256_add_epi64(_mm256_mul_epu32(al, bh0), _mm256_mul_epu32(ah, bl0)));
        hi21 = _mm256_add_epi64(hi21, _mm256_add_epi64(_mm256_mul_epu32(al, bh1), _mm256_mul_epu32(ah, bl1)));

        Ap += 3;
        Bp_lo += 8;
        Bp_hi += 8;
    }

    ll00 = _mm256_add_epi64(ll00, _mm256_slli_epi64(hi00, 32));
    ll01 = _mm256_add_epi64(ll01, _mm256_slli_epi64(hi01, 32));
    ll10 = _mm256_add_epi64(ll10, _mm256_slli_epi64(hi10, 32));
    ll11 = _mm256_add_epi64(ll11, _mm256_slli_epi64(hi11, 32));
    ll20 = _mm256_add_epi64(ll20, _mm256_slli_epi64(hi20, 32));
    ll21 = _mm256_add_epi64(ll21, _mm256_slli_epi64(hi21, 32));

    if (mr_eff == 3 && nr_eff == 8) {
        if (!first_k) {
            ll00 = _mm256_add_epi64(ll00, _mm256_loadu_si256((const __m256i*)(C + 0 * ldc)));
            ll01 = _mm256_add_epi64(ll01, _mm256_loadu_si256((const __m256i*)(C + 0 * ldc + 4)));
            ll10 = _mm256_add_epi64(ll10, _mm256_loadu_si256((const __m256i*)(C + 1 * ldc)));
            ll11 = _mm256_add_epi64(ll11, _mm256_loadu_si256((const __m256i*)(C + 1 * ldc + 4)));
            ll20 = _mm256_add_epi64(ll20, _mm256_loadu_si256((const __m256i*)(C + 2 * ldc)));
            ll21 = _mm256_add_epi64(ll21, _mm256_loadu_si256((const __m256i*)(C + 2 * ldc + 4)));
        }
        _mm256_storeu_si256((__m256i*)(C + 0 * ldc), ll00); _mm256_storeu_si256((__m256i*)(C + 0 * ldc + 4), ll01);
        _mm256_storeu_si256((__m256i*)(C + 1 * ldc), ll10); _mm256_storeu_si256((__m256i*)(C + 1 * ldc + 4), ll11);
        _mm256_storeu_si256((__m256i*)(C + 2 * ldc), ll20); _mm256_storeu_si256((__m256i*)(C + 2 * ldc + 4), ll21);
    } else {
        alignas(32) uint64_t tmp[3][8];
        _mm256_store_si256((__m256i*)tmp[0], ll00); _mm256_store_si256((__m256i*)(tmp[0] + 4), ll01);
        _mm256_store_si256((__m256i*)tmp[1], ll10); _mm256_store_si256((__m256i*)(tmp[1] + 4), ll11);
        _mm256_store_si256((__m256i*)tmp[2], ll20); _mm256_store_si256((__m256i*)(tmp[2] + 4), ll21);
        for (int r = 0; r < mr_eff; ++r)
            for (int c = 0; c < nr_eff; ++c)
                C[r * ldc + c] = first_k ? tmp[r][c] : (C[r * ldc + c] + tmp[r][c]);
    }
}

static void gemm_u64_avx2(int M, int N, int K,
                          const uint64_t* A, const uint64_t* B, uint64_t* C,
                          int nthreads) {
    constexpr int KC = 256;
    constexpr int NC = 256;
    constexpr int MR = 3;
    constexpr int NR = 8;

    AlignedVec<uint64_t> Bp_lo((size_t)((NC + NR - 1) / NR * NR) * KC);
    AlignedVec<uint64_t> Bp_hi((size_t)((NC + NR - 1) / NR * NR) * KC);
    std::vector<AlignedVec<uint64_t>> Ap_pool(nthreads);
    for (int t = 0; t < nthreads; ++t) Ap_pool[t].resize((size_t)MR * KC);
    int total_mr = (M + MR - 1) / MR;

    for (int jc = 0; jc < N; jc += NC) {
        int nb = std::min(NC, N - jc);
        for (int pc = 0; pc < K; pc += KC) {
            int kb = std::min(KC, K - pc);
            bool first_k = (pc == 0);
            #pragma omp parallel for num_threads(nthreads) schedule(static)
            for (int j = 0; j < nb; j += NR) {
                int nr_eff = std::min(NR, nb - j);
                uint64_t* dlo = Bp_lo.data() + (size_t)j * kb;
                uint64_t* dhi = Bp_hi.data() + (size_t)j * kb;
                for (int k = 0; k < kb; ++k) {
                    const uint64_t* src = B + (size_t)(pc + k) * N + (jc + j);
                    for (int c = 0; c < nr_eff; ++c) {
                        dlo[c] = (uint32_t)src[c];
                        dhi[c] = (uint32_t)(src[c] >> 32);
                    }
                    for (int c = nr_eff; c < NR; ++c) { dlo[c] = 0; dhi[c] = 0; }
                    dlo += NR; dhi += NR;
                }
            }
            #pragma omp parallel num_threads(nthreads)
            {
                int tid = omp_get_thread_num();
                uint64_t* Ap = Ap_pool[tid].data();
                #pragma omp for schedule(dynamic, 2)
                for (int strip = 0; strip < total_mr; ++strip) {
                    int ic = strip * MR;
                    int mr_eff = std::min(MR, M - ic);
                    for (int k = 0; k < kb; ++k) {
                        for (int r = 0; r < mr_eff; ++r) Ap[k * MR + r] = A[(size_t)(ic + r) * K + (pc + k)];
                        for (int r = mr_eff; r < MR; ++r) Ap[k * MR + r] = 0;
                    }
                    for (int jr = 0; jr < nb; jr += NR) {
                        int nr_eff = std::min(NR, nb - jr);
                        ukernel_3x8_u64(kb, Ap, Bp_lo.data() + (size_t)jr * kb, Bp_hi.data() + (size_t)jr * kb,
                                        C + (size_t)ic * N + (jc + jr), N, mr_eff, nr_eff, first_k);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3. Hand-tuned AVX2+OpenMP Native Exact int32 x int32 -> int128 GEMM
//    Strongest native integer in-field baseline!
//    Trick: shift a' = a + 2^31 (uint32), b' = b + 2^31 (uint32),
//    use vpmuludq (2/cycle!) -> split each 64-bit unsigned prod into lo32 & hi32,
//    accumulate in uint64 (exact up to K = 2^32!), un-bias in O(MN) at end!
//    3x8 microkernel: 6 acc_lo + 6 acc_hi + 2 B + 1 A + 1 mask = 16 YMMs!
// ============================================================================
static inline void ukernel_3x8_exact_u32(int K, const uint64_t* __restrict Ap,
                                         const uint64_t* __restrict Bp,
                                         uint64_t* __restrict Clo,
                                         uint64_t* __restrict Chi,
                                         int ldc, int mr_eff, int nr_eff, bool first_k) {
    const __m256i mask32 = _mm256_set1_epi64x(0xFFFFFFFFLL);
    __m256i lo00 = _mm256_setzero_si256(), lo01 = _mm256_setzero_si256();
    __m256i lo10 = _mm256_setzero_si256(), lo11 = _mm256_setzero_si256();
    __m256i lo20 = _mm256_setzero_si256(), lo21 = _mm256_setzero_si256();
    __m256i hi00 = _mm256_setzero_si256(), hi01 = _mm256_setzero_si256();
    __m256i hi10 = _mm256_setzero_si256(), hi11 = _mm256_setzero_si256();
    __m256i hi20 = _mm256_setzero_si256(), hi21 = _mm256_setzero_si256();

    for (int k = 0; k < K; ++k) {
        __m256i b0 = _mm256_load_si256((const __m256i*)(Bp + 0));
        __m256i b1 = _mm256_load_si256((const __m256i*)(Bp + 4));

        __m256i a = _mm256_set1_epi64x((int64_t)Ap[0]);
        __m256i p0 = _mm256_mul_epu32(a, b0);
        __m256i p1 = _mm256_mul_epu32(a, b1);
        lo00 = _mm256_add_epi64(lo00, _mm256_and_si256(p0, mask32));
        hi00 = _mm256_add_epi64(hi00, _mm256_srli_epi64(p0, 32));
        lo01 = _mm256_add_epi64(lo01, _mm256_and_si256(p1, mask32));
        hi01 = _mm256_add_epi64(hi01, _mm256_srli_epi64(p1, 32));

        a = _mm256_set1_epi64x((int64_t)Ap[1]);
        p0 = _mm256_mul_epu32(a, b0);
        p1 = _mm256_mul_epu32(a, b1);
        lo10 = _mm256_add_epi64(lo10, _mm256_and_si256(p0, mask32));
        hi10 = _mm256_add_epi64(hi10, _mm256_srli_epi64(p0, 32));
        lo11 = _mm256_add_epi64(lo11, _mm256_and_si256(p1, mask32));
        hi11 = _mm256_add_epi64(hi11, _mm256_srli_epi64(p1, 32));

        a = _mm256_set1_epi64x((int64_t)Ap[2]);
        p0 = _mm256_mul_epu32(a, b0);
        p1 = _mm256_mul_epu32(a, b1);
        lo20 = _mm256_add_epi64(lo20, _mm256_and_si256(p0, mask32));
        hi20 = _mm256_add_epi64(hi20, _mm256_srli_epi64(p0, 32));
        lo21 = _mm256_add_epi64(lo21, _mm256_and_si256(p1, mask32));
        hi21 = _mm256_add_epi64(hi21, _mm256_srli_epi64(p1, 32));

        Ap += 3;
        Bp += 8;
    }

    if (mr_eff == 3 && nr_eff == 8) {
        if (!first_k) {
            lo00 = _mm256_add_epi64(lo00, _mm256_loadu_si256((const __m256i*)(Clo + 0 * ldc)));
            lo01 = _mm256_add_epi64(lo01, _mm256_loadu_si256((const __m256i*)(Clo + 0 * ldc + 4)));
            lo10 = _mm256_add_epi64(lo10, _mm256_loadu_si256((const __m256i*)(Clo + 1 * ldc)));
            lo11 = _mm256_add_epi64(lo11, _mm256_loadu_si256((const __m256i*)(Clo + 1 * ldc + 4)));
            lo20 = _mm256_add_epi64(lo20, _mm256_loadu_si256((const __m256i*)(Clo + 2 * ldc)));
            lo21 = _mm256_add_epi64(lo21, _mm256_loadu_si256((const __m256i*)(Clo + 2 * ldc + 4)));
            hi00 = _mm256_add_epi64(hi00, _mm256_loadu_si256((const __m256i*)(Chi + 0 * ldc)));
            hi01 = _mm256_add_epi64(hi01, _mm256_loadu_si256((const __m256i*)(Chi + 0 * ldc + 4)));
            hi10 = _mm256_add_epi64(hi10, _mm256_loadu_si256((const __m256i*)(Chi + 1 * ldc)));
            hi11 = _mm256_add_epi64(hi11, _mm256_loadu_si256((const __m256i*)(Chi + 1 * ldc + 4)));
            hi20 = _mm256_add_epi64(hi20, _mm256_loadu_si256((const __m256i*)(Chi + 2 * ldc)));
            hi21 = _mm256_add_epi64(hi21, _mm256_loadu_si256((const __m256i*)(Chi + 2 * ldc + 4)));
        }
        _mm256_storeu_si256((__m256i*)(Clo + 0 * ldc), lo00); _mm256_storeu_si256((__m256i*)(Clo + 0 * ldc + 4), lo01);
        _mm256_storeu_si256((__m256i*)(Clo + 1 * ldc), lo10); _mm256_storeu_si256((__m256i*)(Clo + 1 * ldc + 4), lo11);
        _mm256_storeu_si256((__m256i*)(Clo + 2 * ldc), lo20); _mm256_storeu_si256((__m256i*)(Clo + 2 * ldc + 4), lo21);
        _mm256_storeu_si256((__m256i*)(Chi + 0 * ldc), hi00); _mm256_storeu_si256((__m256i*)(Chi + 0 * ldc + 4), hi01);
        _mm256_storeu_si256((__m256i*)(Chi + 1 * ldc), hi10); _mm256_storeu_si256((__m256i*)(Chi + 1 * ldc + 4), hi11);
        _mm256_storeu_si256((__m256i*)(Chi + 2 * ldc), hi20); _mm256_storeu_si256((__m256i*)(Chi + 2 * ldc + 4), hi21);
    } else {
        alignas(32) uint64_t tlo[3][8], thi[3][8];
        _mm256_store_si256((__m256i*)tlo[0], lo00); _mm256_store_si256((__m256i*)(tlo[0] + 4), lo01);
        _mm256_store_si256((__m256i*)tlo[1], lo10); _mm256_store_si256((__m256i*)(tlo[1] + 4), lo11);
        _mm256_store_si256((__m256i*)tlo[2], lo20); _mm256_store_si256((__m256i*)(tlo[2] + 4), lo21);
        _mm256_store_si256((__m256i*)thi[0], hi00); _mm256_store_si256((__m256i*)(thi[0] + 4), hi01);
        _mm256_store_si256((__m256i*)thi[1], hi10); _mm256_store_si256((__m256i*)(thi[1] + 4), hi11);
        _mm256_store_si256((__m256i*)thi[2], hi20); _mm256_store_si256((__m256i*)(thi[2] + 4), hi21);
        for (int r = 0; r < mr_eff; ++r)
            for (int c = 0; c < nr_eff; ++c) {
                Clo[r * ldc + c] = first_k ? tlo[r][c] : (Clo[r * ldc + c] + tlo[r][c]);
                Chi[r * ldc + c] = first_k ? thi[r][c] : (Chi[r * ldc + c] + thi[r][c]);
            }
    }
}

static void gemm_exact_i32_to_i128_avx2(int M, int N, int K,
                                        const int32_t* A, const int32_t* B,
                                        __int128* C, int nthreads) {
    // Shift signed int32 to unsigned uint32 via XOR 0x80000000 (+2^31)
    // a*b = (a' - 2^31)(b' - 2^31) = a'b' - 2^31(a' + b') + 2^62
    std::vector<uint64_t> row_sum(M, 0), col_sum(N, 0);
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M; ++i) {
        uint64_t s = 0;
        const int32_t* row = A + (size_t)i * K;
        for (int k = 0; k < K; ++k) s += (uint32_t)row[k] ^ 0x80000000U;
        row_sum[i] = s;
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int j = 0; j < N; ++j) {
        uint64_t s = 0;
        for (int k = 0; k < K; ++k) s += (uint32_t)B[(size_t)k * N + j] ^ 0x80000000U;
        col_sum[j] = s;
    }

    AlignedVec<uint64_t> Clo((size_t)M * N), Chi((size_t)M * N);
    constexpr int KC = 256;
    constexpr int NC = 256;
    constexpr int MR = 3;
    constexpr int NR = 8;
    AlignedVec<uint64_t> Bp((size_t)((NC + NR - 1) / NR * NR) * KC);
    std::vector<AlignedVec<uint64_t>> Ap_pool(nthreads);
    for (int t = 0; t < nthreads; ++t) Ap_pool[t].resize((size_t)MR * KC);
    int total_mr = (M + MR - 1) / MR;

    for (int jc = 0; jc < N; jc += NC) {
        int nb = std::min(NC, N - jc);
        for (int pc = 0; pc < K; pc += KC) {
            int kb = std::min(KC, K - pc);
            bool first_k = (pc == 0);
            #pragma omp parallel for num_threads(nthreads) schedule(static)
            for (int j = 0; j < nb; j += NR) {
                int nr_eff = std::min(NR, nb - j);
                uint64_t* dst = Bp.data() + (size_t)j * kb;
                for (int k = 0; k < kb; ++k) {
                    const int32_t* src = B + (size_t)(pc + k) * N + (jc + j);
                    for (int c = 0; c < nr_eff; ++c) dst[c] = (uint32_t)src[c] ^ 0x80000000U;
                    for (int c = nr_eff; c < NR; ++c) dst[c] = 0;
                    dst += NR;
                }
            }
            #pragma omp parallel num_threads(nthreads)
            {
                int tid = omp_get_thread_num();
                uint64_t* Ap = Ap_pool[tid].data();
                #pragma omp for schedule(dynamic, 2)
                for (int strip = 0; strip < total_mr; ++strip) {
                    int ic = strip * MR;
                    int mr_eff = std::min(MR, M - ic);
                    for (int k = 0; k < kb; ++k) {
                        for (int r = 0; r < mr_eff; ++r)
                            Ap[k * MR + r] = (uint32_t)A[(size_t)(ic + r) * K + (pc + k)] ^ 0x80000000U;
                        for (int r = mr_eff; r < MR; ++r) Ap[k * MR + r] = 0;
                    }
                    for (int jr = 0; jr < nb; jr += NR) {
                        int nr_eff = std::min(NR, nb - jr);
                        ukernel_3x8_exact_u32(kb, Ap, Bp.data() + (size_t)jr * kb,
                                              Clo.data() + (size_t)ic * N + (jc + jr),
                                              Chi.data() + (size_t)ic * N + (jc + jr),
                                              N, mr_eff, nr_eff, first_k);
                    }
                }
            }
        }
    }

    const __int128 bias_k = ((__int128)K) << 62;
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M; ++i) {
        __int128 rs = (__int128)row_sum[i];
        for (int j = 0; j < N; ++j) {
            size_t idx = (size_t)i * N + j;
            __uint128_t uprod = ((__uint128_t)Chi[idx] << 32) + Clo[idx];
            C[idx] = (__int128)uprod - ((rs + (__int128)col_sum[j]) << 31) + bias_k;
        }
    }
}

// ============================================================================
// 4. WrapFloat-32: 1 OpenBLAS dgemm + 1 AVX2 uint32 GEMM + centered snap
// ============================================================================
static void gemm_wrapfloat32(int M, int N, int K,
                             const int32_t* A, const int32_t* B,
                             __int128* C, int nthreads,
                             double* t_cast = nullptr, double* t_fp64 = nullptr,
                             double* t_u32 = nullptr, double* t_snap = nullptr,
                             double* out_fp64 = nullptr) {
    auto now = []() { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    AlignedVec<double> Ad((size_t)M * K), Bd((size_t)K * N), Cd((size_t)M * N);
    AlignedVec<uint32_t> Cu((size_t)M * N);

    auto t0 = now();
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M * K; ++i) Ad[i] = (double)A[i];
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < K * N; ++i) Bd[i] = (double)B[i];
    auto t1 = now();

    g_set_blas_threads(nthreads);
    call_dgemm(M, N, K, Ad.data(), Bd.data(), Cd.data());
    auto t2 = now();

    gemm_u32_avx2(M, N, K, (const uint32_t*)A, (const uint32_t*)B, Cu.data(), nthreads);
    auto t3 = now();

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        __int128 c_tilde = double_to_int128_round(Cd[idx]);
        int32_t delta = (int32_t)(Cu[idx] - (uint32_t)c_tilde);
        C[idx] = c_tilde + (__int128)delta;
    }
    auto t4 = now();

    if (out_fp64) std::memcpy(out_fp64, Cd.data(), (size_t)M * N * sizeof(double));
    if (t_cast) *t_cast = ms(t0, t1);
    if (t_fp64) *t_fp64 = ms(t1, t2);
    if (t_u32)  *t_u32  = ms(t2, t3);
    if (t_snap) *t_snap = ms(t3, t4);
}

// ============================================================================
// 5. Pure FP64 2-Limb Karatsuba (3 OpenBLAS dgemm calls) for int32 -> int128
//    Split int32 into balanced signed 16-bit limbs:
//      a0 = (int16_t)a in [-32768, 32767], a1 = (a - a0) >> 16 in [-32768, 32768]
//    Exact up to K <= 2^20!
// ============================================================================
static void gemm_fp64_karatsuba_i32(int M, int N, int K,
                                    const int32_t* A, const int32_t* B,
                                    __int128* C, int nthreads) {
    AlignedVec<double> A0((size_t)M * K), A1((size_t)M * K), As((size_t)M * K);
    AlignedVec<double> B0((size_t)K * N), B1((size_t)K * N), Bs((size_t)K * N);
    AlignedVec<double> P0((size_t)M * N), P2((size_t)M * N), Q((size_t)M * N);

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M * K; ++i) {
        int32_t v = A[i];
        int32_t lo = (int16_t)v;
        int32_t hi = (v - lo) >> 16;
        A0[i] = (double)lo;
        A1[i] = (double)hi;
        As[i] = (double)(lo + hi);
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < K * N; ++i) {
        int32_t v = B[i];
        int32_t lo = (int16_t)v;
        int32_t hi = (v - lo) >> 16;
        B0[i] = (double)lo;
        B1[i] = (double)hi;
        Bs[i] = (double)(lo + hi);
    }

    g_set_blas_threads(nthreads);
    call_dgemm(M, N, K, A0.data(), B0.data(), P0.data());
    call_dgemm(M, N, K, A1.data(), B1.data(), P2.data());
    call_dgemm(M, N, K, As.data(), Bs.data(), Q.data());

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        __int128 p0 = (int64_t)std::llround(P0[idx]);
        __int128 p2 = (int64_t)std::llround(P2[idx]);
        __int128 q  = (int64_t)std::llround(Q[idx]);
        __int128 p1 = q - p0 - p2;
        C[idx] = p0 + (p1 << 16) + (p2 << 32);
    }
}

// ============================================================================
// Modular arithmetic helpers for CRT baselines
// ============================================================================
static uint64_t modinv_u64(uint64_t a, uint64_t m) {
    int64_t t = 0, newt = 1;
    int64_t r = (int64_t)m, newr = (int64_t)(a % m);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp = t - q * newt; t = newt; newt = tmp;
        tmp = r - q * newr; r = newr; newr = tmp;
    }
    if (t < 0) t += (int64_t)m;
    return (uint64_t)t;
}

static inline int64_t balanced_mod(int64_t x, int64_t p) {
    int64_t r = x % p;
    if (r < 0) r += p;
    if (r > p / 2) r -= p;
    return r;
}

static inline uint64_t pos_mod_i64(int64_t x, uint64_t p) {
    int64_t r = x % (int64_t)p;
    return (uint64_t)(r < 0 ? r + (int64_t)p : r);
}

// ============================================================================
// 6. Pure FP64 CRT for int32 -> int128 (4 primes ~21-22 bits -> >84 bits)
// ============================================================================
static void gemm_fp64_crt_i32(int M, int N, int K,
                              const int32_t* A, const int32_t* B,
                              __int128* C, int nthreads) {
    // Use <2^21.5 primes if K > 2048 so K*(p/2)^2 < 2^53 always!
    uint64_t P[4];
    if (K <= 2048) {
        P[0] = 4194287ULL; P[1] = 4194277ULL; P[2] = 4194271ULL; P[3] = 4194247ULL;
    } else {
        P[0] = 2965817ULL; P[1] = 2965799ULL; P[2] = 2965787ULL; P[3] = 2965753ULL;
    }
    // Precompute Garner inverses
    uint64_t inv01 = modinv_u64(P[0], P[1]);
    uint64_t inv01_2 = modinv_u64((P[0] * P[1]) % P[2], P[2]);
    uint64_t inv012_3 = modinv_u64((((__uint128_t)P[0] * P[1] * P[2]) % P[3]), P[3]);
    __uint128_t M_tot = (__uint128_t)P[0] * P[1] * P[2] * P[3];
    __uint128_t M_half = M_tot >> 1;

    AlignedVec<double> Ad((size_t)M * K), Bd((size_t)K * N);
    std::vector<AlignedVec<double>> Cd(4);
    for (int t = 0; t < 4; ++t) Cd[t].resize((size_t)M * N);

    g_set_blas_threads(nthreads);
    for (int t = 0; t < 4; ++t) {
        int64_t p = (int64_t)P[t];
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < M * K; ++i) Ad[i] = (double)balanced_mod(A[i], p);
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < K * N; ++i) Bd[i] = (double)balanced_mod(B[i], p);
        call_dgemm(M, N, K, Ad.data(), Bd.data(), Cd[t].data());
    }

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        uint64_t r0 = pos_mod_i64((int64_t)std::llround(Cd[0][idx]), P[0]);
        uint64_t r1 = pos_mod_i64((int64_t)std::llround(Cd[1][idx]), P[1]);
        uint64_t r2 = pos_mod_i64((int64_t)std::llround(Cd[2][idx]), P[2]);
        uint64_t r3 = pos_mod_i64((int64_t)std::llround(Cd[3][idx]), P[3]);

        uint64_t v0 = r0;
        uint64_t v1 = (((r1 + P[1] - (v0 % P[1])) % P[1]) * inv01) % P[1];
        uint64_t x01_mod2 = (v0 + (v1 * (P[0] % P[2])) % P[2]) % P[2];
        uint64_t v2 = (((r2 + P[2] - x01_mod2) % P[2]) * inv01_2) % P[2];
        __uint128_t x012 = (__uint128_t)v0 + (__uint128_t)v1 * P[0] + (__uint128_t)v2 * P[0] * P[1];
        uint64_t x012_mod3 = (uint64_t)(x012 % P[3]);
        uint64_t v3 = (((r3 + P[3] - x012_mod3) % P[3]) * inv012_3) % P[3];

        __uint128_t X = x012 + (__uint128_t)v3 * P[0] * P[1] * P[2];
        C[idx] = (X >= M_half) ? (__int128)(X - M_tot) : (__int128)X;
    }
}

// ============================================================================
// 7. Hybrid CRT Control for int32: 1 AVX2 uint32 GEMM + 2 FP64 prime GEMMs
//    Exact modulus 2^32 * p1 * p2 (~2^75.5 > 2^74), ZERO rounding failure!
// ============================================================================
static void gemm_hybrid_crt_i32(int M, int N, int K,
                                const int32_t* A, const int32_t* B,
                                __int128* C, int nthreads) {
    uint64_t P1 = (K <= 2048) ? 4194287ULL : 2965817ULL;
    uint64_t P2 = (K <= 2048) ? 4194277ULL : 2965799ULL;
    const uint64_t M0_mod1 = ((__uint128_t)1 << 32) % P1;
    const uint64_t M0_mod2 = ((__uint128_t)1 << 32) % P2;
    const uint64_t inv0_1 = modinv_u64(M0_mod1, P1);
    const uint64_t inv01_2 = modinv_u64((M0_mod2 * (P1 % P2)) % P2, P2);
    const __uint128_t M_tot = ((__uint128_t)P1 * P2) << 32;
    const __uint128_t M_half = M_tot >> 1;

    AlignedVec<uint32_t> Cu((size_t)M * N);
    gemm_u32_avx2(M, N, K, (const uint32_t*)A, (const uint32_t*)B, Cu.data(), nthreads);

    AlignedVec<double> Ad((size_t)M * K), Bd((size_t)K * N), Cd1((size_t)M * N), Cd2((size_t)M * N);
    g_set_blas_threads(nthreads);

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M * K; ++i) Ad[i] = (double)balanced_mod(A[i], (int64_t)P1);
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < K * N; ++i) Bd[i] = (double)balanced_mod(B[i], (int64_t)P1);
    call_dgemm(M, N, K, Ad.data(), Bd.data(), Cd1.data());

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M * K; ++i) Ad[i] = (double)balanced_mod(A[i], (int64_t)P2);
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < K * N; ++i) Bd[i] = (double)balanced_mod(B[i], (int64_t)P2);
    call_dgemm(M, N, K, Ad.data(), Bd.data(), Cd2.data());

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        uint64_t v0 = Cu[idx];
        uint64_t r1 = pos_mod_i64((int64_t)std::llround(Cd1[idx]), P1);
        uint64_t r2 = pos_mod_i64((int64_t)std::llround(Cd2[idx]), P2);
        uint64_t v1 = (((r1 + P1 - (v0 % P1)) % P1) * inv0_1) % P1;
        uint64_t x01_mod2 = ((v0 % P2) + (v1 * M0_mod2) % P2) % P2;
        uint64_t v2 = (((r2 + P2 - x01_mod2) % P2) * inv01_2) % P2;
        __uint128_t X = (__uint128_t)v0 + (((__uint128_t)v1 + (__uint128_t)v2 * P1) << 32);
        C[idx] = (X >= M_half) ? (__int128)(X - M_tot) : (__int128)X;
    }
}

// ============================================================================
// 8. Regime B: int60 x int60 -> int130 (stored in Int192)
//    (a) WrapFloat-Karatsuba-60: 2x30-bit limbs -> 3 WrapFloat-32 (3 dgemm + 3 u32)
//    (b) Pure FP64 CRT-60: 6 primes ~22-bit -> 6 dgemm (7 primes if K>2048)
//    (c) Hybrid CRT-60: 1 AVX2 uint64 GEMM + 3 FP64 prime GEMMs (4 GEMMs total!)
//    (d) Native AVX2 Exact int60->int192: 2x30-bit Karatsuba on native exact_i32_to_i128 (3 calls)
// ============================================================================
static inline void split_i60_30(int64_t v, int32_t& lo, int32_t& hi) {
    // Balanced 30-bit split: lo in [-2^29, 2^29-1], hi in [-2^29, 2^29]
    int32_t r = (int32_t)(v & 0x3FFFFFFFLL);
    if (r >= (1 << 29)) r -= (1 << 30);
    lo = r;
    hi = (int32_t)((v - r) >> 30);
}

static void gemm_wrapfloat_karatsuba_i60(int M, int N, int K,
                                         const int64_t* A, const int64_t* B,
                                         Int192* C, int nthreads) {
    AlignedVec<int32_t> A0((size_t)M * K), A1((size_t)M * K), As((size_t)M * K);
    AlignedVec<int32_t> B0((size_t)K * N), B1((size_t)K * N), Bs((size_t)K * N);
    AlignedVec<__int128> P0((size_t)M * N), P2((size_t)M * N), Q((size_t)M * N);

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M * K; ++i) {
        int32_t lo, hi;
        split_i60_30(A[i], lo, hi);
        A0[i] = lo; A1[i] = hi; As[i] = lo + hi; // in [-2^30, 2^30], fits int32!
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < K * N; ++i) {
        int32_t lo, hi;
        split_i60_30(B[i], lo, hi);
        B0[i] = lo; B1[i] = hi; Bs[i] = lo + hi;
    }

    gemm_wrapfloat32(M, N, K, A0.data(), B0.data(), P0.data(), nthreads);
    gemm_wrapfloat32(M, N, K, A1.data(), B1.data(), P2.data(), nthreads);
    gemm_wrapfloat32(M, N, K, As.data(), Bs.data(), Q.data(), nthreads);

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        __int128 p0 = P0[idx];
        __int128 p2 = P2[idx];
        __int128 p1 = Q[idx] - p0 - p2;
        Int192 res = Int192::from_i128(p0);
        res = add192(res, Int192::shl_i128(p1, 30));
        res = add192(res, Int192::shl_i128(p2, 60));
        C[idx] = res;
    }
}

static void gemm_native_karatsuba_i60(int M, int N, int K,
                                      const int64_t* A, const int64_t* B,
                                      Int192* C, int nthreads) {
    AlignedVec<int32_t> A0((size_t)M * K), A1((size_t)M * K), As((size_t)M * K);
    AlignedVec<int32_t> B0((size_t)K * N), B1((size_t)K * N), Bs((size_t)K * N);
    AlignedVec<__int128> P0((size_t)M * N), P2((size_t)M * N), Q((size_t)M * N);

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M * K; ++i) {
        int32_t lo, hi;
        split_i60_30(A[i], lo, hi);
        A0[i] = lo; A1[i] = hi; As[i] = lo + hi;
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < K * N; ++i) {
        int32_t lo, hi;
        split_i60_30(B[i], lo, hi);
        B0[i] = lo; B1[i] = hi; Bs[i] = lo + hi;
    }

    gemm_exact_i32_to_i128_avx2(M, N, K, A0.data(), B0.data(), P0.data(), nthreads);
    gemm_exact_i32_to_i128_avx2(M, N, K, A1.data(), B1.data(), P2.data(), nthreads);
    gemm_exact_i32_to_i128_avx2(M, N, K, As.data(), Bs.data(), Q.data(), nthreads);

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        __int128 p0 = P0[idx];
        __int128 p2 = P2[idx];
        __int128 p1 = Q[idx] - p0 - p2;
        Int192 res = Int192::from_i128(p0);
        res = add192(res, Int192::shl_i128(p1, 30));
        res = add192(res, Int192::shl_i128(p2, 60));
        C[idx] = res;
    }
}

static void gemm_fp64_crt_i60(int M, int N, int K,
                              const int64_t* A, const int64_t* B,
                              Int192* C, int nthreads) {
    // 6 primes ~22-bit for K <= 2048 (product ~2^132 > 2^130)
    // 7 primes ~21.5-bit for K > 2048 (product ~2^150 > 2^132)
    std::vector<uint64_t> P;
    if (K <= 2048) {
        P = {4194287ULL, 4194277ULL, 4194271ULL, 4194247ULL, 4194229ULL, 4194217ULL};
    } else {
        P = {2965817ULL, 2965799ULL, 2965787ULL, 2965753ULL, 2965747ULL, 2965721ULL, 2965709ULL};
    }
    int np = (int)P.size();

    // Precompute Garner inverses inv[i][j] = P[i]^-1 mod P[j] for i < j
    uint64_t inv[8][8] = {};
    for (int i = 0; i < np; ++i)
        for (int j = i + 1; j < np; ++j)
            inv[i][j] = modinv_u64(P[i], P[j]);

    // Precompute prefix products in Int192 and total modulus M_tot
    Int192 pref[8];
    pref[0] = {1, 0, 0};
    for (int i = 0; i < np; ++i) pref[i + 1] = mul192_u64(pref[i], P[i]);
    Int192 M_tot = pref[np];
    // M_half = M_tot >> 1
    Int192 M_half;
    M_half.lo = (M_tot.lo >> 1) | (M_tot.mid << 63);
    M_half.mid = (M_tot.mid >> 1) | ((uint64_t)M_tot.hi << 63);
    M_half.hi = (int64_t)((uint64_t)M_tot.hi >> 1);

    AlignedVec<double> Ad((size_t)M * K), Bd((size_t)K * N);
    std::vector<AlignedVec<double>> Cd(np);
    for (int t = 0; t < np; ++t) Cd[t].resize((size_t)M * N);

    g_set_blas_threads(nthreads);
    for (int t = 0; t < np; ++t) {
        int64_t p = (int64_t)P[t];
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < M * K; ++i) Ad[i] = (double)balanced_mod(A[i], p);
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < K * N; ++i) Bd[i] = (double)balanced_mod(B[i], p);
        call_dgemm(M, N, K, Ad.data(), Bd.data(), Cd[t].data());
    }

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        uint64_t v[8];
        for (int i = 0; i < np; ++i) {
            uint64_t r = pos_mod_i64((int64_t)std::llround(Cd[i][idx]), P[i]);
            uint64_t x = r;
            for (int j = 0; j < i; ++j) {
                uint64_t vj = v[j] % P[i];
                uint64_t diff = (x >= vj) ? (x - vj) : (x + P[i] - vj);
                x = (diff * inv[j][i]) % P[i];
            }
            v[i] = x;
        }
        Int192 X = {0, 0, 0};
        for (int i = 0; i < np; ++i) X = add192(X, mul192_u64(pref[i], v[i]));
        if (ge192_unsigned(X, M_half)) X = sub192(X, M_tot);
        C[idx] = X;
    }
}

static void gemm_hybrid_crt_u64_i60(int M, int N, int K,
                                    const int64_t* A, const int64_t* B,
                                    Int192* C, int nthreads) {
    // 1 AVX2 uint64 GEMM (mod 2^64) + 3 FP64 prime GEMMs (mod p1, p2, p3 ~22-bit)
    // Product = 2^64 * p1 * p2 * p3 ~ 2^130! (use 4 primes if K > 2048 -> 2^150)
    std::vector<uint64_t> P;
    if (K <= 2048) {
        P = {4194287ULL, 4194277ULL, 4194271ULL};
    } else {
        P = {2965817ULL, 2965799ULL, 2965787ULL, 2965753ULL};
    }
    int np = (int)P.size();

    AlignedVec<uint64_t> Cu((size_t)M * N);
    gemm_u64_avx2(M, N, K, (const uint64_t*)A, (const uint64_t*)B, Cu.data(), nthreads);

    AlignedVec<double> Ad((size_t)M * K), Bd((size_t)K * N);
    std::vector<AlignedVec<double>> Cd(np);
    for (int t = 0; t < np; ++t) Cd[t].resize((size_t)M * N);

    g_set_blas_threads(nthreads);
    for (int t = 0; t < np; ++t) {
        int64_t p = (int64_t)P[t];
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < M * K; ++i) Ad[i] = (double)balanced_mod(A[i], p);
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < K * N; ++i) Bd[i] = (double)balanced_mod(B[i], p);
        call_dgemm(M, N, K, Ad.data(), Bd.data(), Cd[t].data());
    }

    // Garner with m0 = 2^64, then P[0..np-1]
    uint64_t inv0[4] = {};
    uint64_t inv_p[4][4] = {};
    for (int i = 0; i < np; ++i) {
        uint64_t m0_mod = (uint64_t)((((__uint128_t)1 << 64)) % P[i]);
        inv0[i] = modinv_u64(m0_mod, P[i]);
        for (int j = i + 1; j < np; ++j) inv_p[i][j] = modinv_u64(P[i], P[j]);
    }
    __uint128_t pref_p[5];
    pref_p[0] = 1;
    for (int i = 0; i < np; ++i) pref_p[i + 1] = pref_p[i] * P[i];
    __uint128_t P_prod = pref_p[np]; // fits in uint128 (up to 86 bits)
    // M_tot = P_prod << 64
    Int192 M_tot = {0, (uint64_t)P_prod, (int64_t)(uint64_t)(P_prod >> 64)};
    __uint128_t P_half = P_prod >> 1;
    Int192 M_half = {0, (uint64_t)P_half, (int64_t)(uint64_t)(P_half >> 64)};
    if (P_prod & 1) M_half.lo = 1ULL << 63;

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        uint64_t v0 = Cu[idx];
        uint64_t v[4];
        for (int i = 0; i < np; ++i) {
            uint64_t r = pos_mod_i64((int64_t)std::llround(Cd[i][idx]), P[i]);
            uint64_t v0m = v0 % P[i];
            uint64_t diff = (r >= v0m) ? (r - v0m) : (r + P[i] - v0m);
            uint64_t x = (diff * inv0[i]) % P[i];
            for (int j = 0; j < i; ++j) {
                uint64_t vj = v[j] % P[i];
                uint64_t d2 = (x >= vj) ? (x - vj) : (x + P[i] - vj);
                x = (d2 * inv_p[j][i]) % P[i];
            }
            v[i] = x;
        }
        __uint128_t H = 0;
        for (int i = 0; i < np; ++i) H += pref_p[i] * v[i];
        Int192 X = {v0, (uint64_t)H, (int64_t)(uint64_t)(H >> 64)};
        if (ge192_unsigned(X, M_half)) X = sub192(X, M_tot);
        C[idx] = X;
    }
}

// ============================================================================
// 9. Bonus Regime C: WrapFloat-64 (1 dgemm + 1 AVX2 uint64) for int48 -> int106
// ============================================================================
static void gemm_wrapfloat64(int M, int N, int K,
                             const int64_t* A, const int64_t* B,
                             __int128* C, int nthreads) {
    AlignedVec<double> Ad((size_t)M * K), Bd((size_t)K * N), Cd((size_t)M * N);
    AlignedVec<uint64_t> Cu((size_t)M * N);

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M * K; ++i) Ad[i] = (double)A[i];
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < K * N; ++i) Bd[i] = (double)B[i];

    g_set_blas_threads(nthreads);
    call_dgemm(M, N, K, Ad.data(), Bd.data(), Cd.data());
    gemm_u64_avx2(M, N, K, (const uint64_t*)A, (const uint64_t*)B, Cu.data(), nthreads);

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        __int128 c_tilde = double_to_int128_round(Cd[idx]);
        int64_t delta = (int64_t)(Cu[idx] - (uint64_t)c_tilde);
        C[idx] = c_tilde + (__int128)delta;
    }
}

static void gemm_fp64_crt_i48(int M, int N, int K,
                              const int64_t* A, const int64_t* B,
                              __int128* C, int nthreads) {
    // 5 primes ~22-bit -> 110 bits > 106 bits (for K<=2048)
    uint64_t P[5] = {4194287ULL, 4194277ULL, 4194271ULL, 4194247ULL, 4194229ULL};
    uint64_t inv[5][5] = {};
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j)
            inv[i][j] = modinv_u64(P[i], P[j]);
    __uint128_t pref[6];
    pref[0] = 1;
    for (int i = 0; i < 5; ++i) pref[i + 1] = pref[i] * P[i];
    __uint128_t M_tot = pref[5];
    __uint128_t M_half = M_tot >> 1;

    AlignedVec<double> Ad((size_t)M * K), Bd((size_t)K * N);
    std::vector<AlignedVec<double>> Cd(5);
    for (int t = 0; t < 5; ++t) Cd[t].resize((size_t)M * N);
    g_set_blas_threads(nthreads);
    for (int t = 0; t < 5; ++t) {
        int64_t p = (int64_t)P[t];
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < M * K; ++i) Ad[i] = (double)balanced_mod(A[i], p);
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < K * N; ++i) Bd[i] = (double)balanced_mod(B[i], p);
        call_dgemm(M, N, K, Ad.data(), Bd.data(), Cd[t].data());
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        uint64_t v[5];
        for (int i = 0; i < 5; ++i) {
            uint64_t r = pos_mod_i64((int64_t)std::llround(Cd[i][idx]), P[i]);
            uint64_t x = r;
            for (int j = 0; j < i; ++j) {
                uint64_t vj = v[j] % P[i];
                uint64_t diff = (x >= vj) ? (x - vj) : (x + P[i] - vj);
                x = (diff * inv[j][i]) % P[i];
            }
            v[i] = x;
        }
        __uint128_t X = 0;
        for (int i = 0; i < 5; ++i) X += pref[i] * v[i];
        C[idx] = (X >= M_half) ? (__int128)(X - M_tot) : (__int128)X;
    }
}

// ============================================================================
// Exact scalar reference oracle (samples or full small matrices)
// ============================================================================
static __int128 exact_dot_i64_128(int K, const int64_t* a_row, const int64_t* B, int N, int j) {
    __int128 s = 0;
    for (int k = 0; k < K; ++k) s += (__int128)a_row[k] * (__int128)B[(size_t)k * N + j];
    return s;
}

static Int192 exact_dot_i60_192(int K, const int64_t* a_row, const int64_t* B, int N, int j) {
    Int192 s = {0, 0, 0};
    for (int k = 0; k < K; ++k) {
        __int128 p = (__int128)a_row[k] * (__int128)B[(size_t)k * N + j];
        s = add192(s, Int192::from_i128(p));
    }
    return s;
}

// ============================================================================
// Benchmark helper: median of runs after warmup
// ============================================================================
template <typename Fn>
static double bench_ms(Fn&& fn, int warmup = 2, int reps = 5) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> ts;
    for (int i = 0; i < reps; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

int main(int argc, char** argv) {
    std::string dll_path =
        "C:\\Users\\Het\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\scipy.libs\\libscipy_openblas-48c358d105077551cc9cc3ba79387ed5.dll";
    std::string out_json =
        "C:\\Users\\Het\\.gemini\\antigravity\\scratch\\research-vault\\notes\\combine\\2026-12-29-wrapfloat-gemm\\cpu_results.json";
    if (argc >= 2) out_json = argv[1];
    if (!load_openblas(dll_path)) return 1;

    std::cout << std::fixed << std::setprecision(3);
    std::ostringstream js;
    js << "{\n";
    js << "  \"hardware\": \"Intel Core i7-12700K (12C/20T, AVX2+FMA3)\",\n";
    js << "  \"blas\": \"OpenBLAS 0.3.28 (Haswell AVX2)\",\n";

    // ========================================================================
    // PHASE 0: Raw kernel throughput microbenchmark (dgemm vs u32 vs u64 vs native exact)
    // ========================================================================
    std::cout << "=== PHASE 0: Raw Kernel Throughput (N=1024) ===\n";
    js << "  \"raw_kernels\": [\n";
    int kernel_threads[] = {1, 8, 12};
    bool first_rk = true;
    for (int nt : kernel_threads) {
        int N = 1024;
        AlignedVec<double> Ad(N * N), Bd(N * N), Cd(N * N);
        AlignedVec<uint32_t> Au(N * N), Bu(N * N), Cu(N * N);
        AlignedVec<uint64_t> Au64(N * N), Bu64(N * N), Cu64(N * N);
        AlignedVec<int32_t> Ai(N * N), Bi(N * N);
        AlignedVec<__int128> C128(N * N);
        std::mt19937_64 rng(42);
        for (int i = 0; i < N * N; ++i) {
            int32_t a = (int32_t)rng(), b = (int32_t)rng();
            Ai[i] = a; Bi[i] = b;
            Ad[i] = (double)a; Bd[i] = (double)b;
            Au[i] = (uint32_t)a; Bu[i] = (uint32_t)b;
            Au64[i] = rng(); Bu64[i] = rng();
        }
        g_set_blas_threads(nt);
        double t_fp64 = bench_ms([&]() { call_dgemm(N, N, N, Ad.data(), Bd.data(), Cd.data()); });
        double t_u32  = bench_ms([&]() { gemm_u32_avx2(N, N, N, Au.data(), Bu.data(), Cu.data(), nt); });
        double t_u64  = bench_ms([&]() { gemm_u64_avx2(N, N, N, Au64.data(), Bu64.data(), Cu64.data(), nt); });
        double t_ex32 = bench_ms([&]() { gemm_exact_i32_to_i128_avx2(N, N, N, Ai.data(), Bi.data(), C128.data(), nt); });
        double ops = 2.0 * (double)N * N * N / 1e6; // MOPS -> /ms = GOPS
        std::cout << "threads=" << nt
                  << " | dgemm=" << t_fp64 << "ms (" << ops / t_fp64 << " GF/s)"
                  << " | u32_avx2=" << t_u32 << "ms (" << ops / t_u32 << " GOPS)"
                  << " | u64_avx2=" << t_u64 << "ms (" << ops / t_u64 << " GOPS)"
                  << " | exact_i32_avx2=" << t_ex32 << "ms (" << ops / t_ex32 << " GOPS)\n";
        if (!first_rk) js << ",\n";
        first_rk = false;
        js << "    {\"threads\": " << nt << ", \"N\": " << N
           << ", \"dgemm_ms\": " << t_fp64 << ", \"dgemm_gflops\": " << ops / t_fp64
           << ", \"u32_ms\": " << t_u32 << ", \"u32_gops\": " << ops / t_u32
           << ", \"u64_ms\": " << t_u64 << ", \"u64_gops\": " << ops / t_u64
           << ", \"exact_i32_ms\": " << t_ex32 << ", \"exact_i32_gops\": " << ops / t_ex32 << "}";
    }
    js << "\n  ],\n";

    // ========================================================================
    // PHASE 1: Regime A (int32 x int32 -> int74) End-to-End Correctness & Speed
    // ========================================================================
    std::cout << "\n=== PHASE 1: Regime A (Exact int32 x int32 -> int74) ===\n";
    js << "  \"regime_a_int32\": [\n";
    bool first_ra = true;
    int sizes_a[] = {256, 512, 1024, 2048};
    int threads_a[] = {1, 8, 12};
    for (int nt : threads_a) {
        for (int N : sizes_a) {
            if (nt == 1 && N == 2048) continue; // keep single-thread run fast
            AlignedVec<int32_t> A((size_t)N * N), B((size_t)N * N);
            std::mt19937_64 rng(12345 + N);
            for (size_t i = 0; i < (size_t)N * N; ++i) {
                A[i] = (int32_t)rng();
                B[i] = (int32_t)rng();
            }
            AlignedVec<__int128> C_wf((size_t)N * N), C_kar((size_t)N * N),
                C_crt((size_t)N * N), C_hcrt((size_t)N * N), C_nat((size_t)N * N);
            AlignedVec<double> C_fp64((size_t)N * N);

            // Verify exactness on ALL entries vs Karatsuba (and 256 random entries vs scalar oracle)
            double tc = 0, tf = 0, tu = 0, ts = 0;
            gemm_wrapfloat32(N, N, N, A.data(), B.data(), C_wf.data(), nt, &tc, &tf, &tu, &ts, C_fp64.data());
            gemm_fp64_karatsuba_i32(N, N, N, A.data(), B.data(), C_kar.data(), nt);
            gemm_fp64_crt_i32(N, N, N, A.data(), B.data(), C_crt.data(), nt);
            gemm_hybrid_crt_i32(N, N, N, A.data(), B.data(), C_hcrt.data(), nt);
            gemm_exact_i32_to_i128_avx2(N, N, N, A.data(), B.data(), C_nat.data(), nt);

            // Check against scalar oracle on 256 sampled entries + full matrix agreement
            size_t err_wf = 0, err_crt = 0, err_hcrt = 0, err_nat = 0, err_fp64_exact = 0;
            double max_fp64_abs_err = 0.0;
            for (size_t idx = 0; idx < (size_t)N * N; ++idx) {
                __int128 ref = C_kar[idx];
                if (C_wf[idx] != ref) err_wf++;
                if (C_crt[idx] != ref) err_crt++;
                if (C_hcrt[idx] != ref) err_hcrt++;
                if (C_nat[idx] != ref) err_nat++;
                __int128 fp_int = double_to_int128_round(C_fp64[idx]);
                if (fp_int != ref) {
                    err_fp64_exact++;
                    double ae = std::fabs((double)(fp_int - ref));
                    if (ae > max_fp64_abs_err) max_fp64_abs_err = ae;
                }
            }
            // Also verify C_kar against independent scalar __int128 oracle on 128 entries
            size_t err_oracle = 0;
            for (int s = 0; s < 128; ++s) {
                int i = (s * 73) % N, j = (s * 137) % N;
                __int128 exact = 0;
                for (int k = 0; k < N; ++k) exact += (__int128)A[(size_t)i * N + k] * (__int128)B[(size_t)k * N + j];
                if (C_kar[(size_t)i * N + j] != exact) err_oracle++;
            }

            int reps = (N >= 2048) ? 3 : 5;
            double t_wf   = bench_ms([&]() { gemm_wrapfloat32(N, N, N, A.data(), B.data(), C_wf.data(), nt, &tc, &tf, &tu, &ts); }, 1, reps);
            double t_kar  = bench_ms([&]() { gemm_fp64_karatsuba_i32(N, N, N, A.data(), B.data(), C_kar.data(), nt); }, 1, reps);
            double t_crt  = bench_ms([&]() { gemm_fp64_crt_i32(N, N, N, A.data(), B.data(), C_crt.data(), nt); }, 1, reps);
            double t_hcrt = bench_ms([&]() { gemm_hybrid_crt_i32(N, N, N, A.data(), B.data(), C_hcrt.data(), nt); }, 1, reps);
            double t_nat  = bench_ms([&]() { gemm_exact_i32_to_i128_avx2(N, N, N, A.data(), B.data(), C_nat.data(), nt); }, 1, reps);

            std::cout << "T=" << nt << " N=" << N
                      << " | WF32=" << t_wf << "ms (cast=" << tc << ",fp64=" << tf << ",u32=" << tu << ",snap=" << ts << ")"
                      << " | Kar3=" << t_kar << "ms"
                      << " | CRT4=" << t_crt << "ms"
                      << " | HCRT3=" << t_hcrt << "ms"
                      << " | NatAVX2=" << t_nat << "ms"
                      << " | errs(ora/wf/crt/hcrt/nat)=" << err_oracle << "/" << err_wf << "/" << err_crt << "/" << err_hcrt << "/" << err_nat
                      << " | fp64_wrong=" << err_fp64_exact << "/" << (size_t)N*N
                      << " max_fp64_err=" << max_fp64_abs_err << "\n";

            if (!first_ra) js << ",\n";
            first_ra = false;
            js << "    {\"threads\": " << nt << ", \"N\": " << N
               << ", \"wf32_ms\": " << t_wf
               << ", \"wf32_cast_ms\": " << tc << ", \"wf32_fp64_ms\": " << tf
               << ", \"wf32_u32_ms\": " << tu << ", \"wf32_snap_ms\": " << ts
               << ", \"karatsuba_3dgemm_ms\": " << t_kar
               << ", \"crt_4dgemm_ms\": " << t_crt
               << ", \"hybrid_crt_u32_2dgemm_ms\": " << t_hcrt
               << ", \"native_avx2_i128_ms\": " << t_nat
               << ", \"speedup_vs_karatsuba\": " << t_kar / t_wf
               << ", \"speedup_vs_crt\": " << t_crt / t_wf
               << ", \"speedup_vs_native\": " << t_nat / t_wf
               << ", \"err_oracle\": " << err_oracle
               << ", \"err_wf32\": " << err_wf
               << ", \"err_crt\": " << err_crt
               << ", \"err_hcrt\": " << err_hcrt
               << ", \"err_nat\": " << err_nat
               << ", \"fp64_inexact_entries\": " << err_fp64_exact
               << ", \"fp64_max_abs_err\": " << max_fp64_abs_err << "}";
        }
    }
    js << "\n  ],\n";

    // ========================================================================
    // PHASE 2: Regime B (int60 x int60 -> int130) End-to-End Correctness & Speed
    // ========================================================================
    std::cout << "\n=== PHASE 2: Regime B (Exact int60 x int60 -> int130) ===\n";
    js << "  \"regime_b_int60\": [\n";
    bool first_rb = true;
    int sizes_b[] = {256, 512, 1024};
    int threads_b[] = {1, 8, 12};
    for (int nt : threads_b) {
        for (int N : sizes_b) {
            if (nt == 1 && N == 1024) continue;
            AlignedVec<int64_t> A((size_t)N * N), B((size_t)N * N);
            std::mt19937_64 rng(99999 + N);
            // Signed 60-bit integers in [-2^59, 2^59 - 1]
            auto gen60 = [&]() -> int64_t {
                int64_t v = (int64_t)(rng() & ((1ULL << 60) - 1));
                if (v >= (1LL << 59)) v -= (1LL << 60);
                return v;
            };
            for (size_t i = 0; i < (size_t)N * N; ++i) { A[i] = gen60(); B[i] = gen60(); }

            AlignedVec<Int192> C_wfk((size_t)N * N), C_crt((size_t)N * N),
                C_hcrt((size_t)N * N), C_nat((size_t)N * N);

            gemm_wrapfloat_karatsuba_i60(N, N, N, A.data(), B.data(), C_wfk.data(), nt);
            gemm_fp64_crt_i60(N, N, N, A.data(), B.data(), C_crt.data(), nt);
            gemm_hybrid_crt_u64_i60(N, N, N, A.data(), B.data(), C_hcrt.data(), nt);
            gemm_native_karatsuba_i60(N, N, N, A.data(), B.data(), C_nat.data(), nt);

            size_t err_wfk = 0, err_hcrt = 0, err_nat = 0, err_ora = 0;
            for (size_t idx = 0; idx < (size_t)N * N; ++idx) {
                if (C_wfk[idx] != C_crt[idx]) err_wfk++;
                if (C_hcrt[idx] != C_crt[idx]) err_hcrt++;
                if (C_nat[idx] != C_crt[idx]) err_nat++;
            }
            for (int s = 0; s < 64; ++s) {
                int i = (s * 41) % N, j = (s * 83) % N;
                Int192 ref = exact_dot_i60_192(N, A.data() + (size_t)i * N, B.data(), N, j);
                if (C_crt[(size_t)i * N + j] != ref) err_ora++;
            }

            int reps = (N >= 1024) ? 3 : 5;
            double t_wfk  = bench_ms([&]() { gemm_wrapfloat_karatsuba_i60(N, N, N, A.data(), B.data(), C_wfk.data(), nt); }, 1, reps);
            double t_crt  = bench_ms([&]() { gemm_fp64_crt_i60(N, N, N, A.data(), B.data(), C_crt.data(), nt); }, 1, reps);
            double t_hcrt = bench_ms([&]() { gemm_hybrid_crt_u64_i60(N, N, N, A.data(), B.data(), C_hcrt.data(), nt); }, 1, reps);
            double t_nat  = bench_ms([&]() { gemm_native_karatsuba_i60(N, N, N, A.data(), B.data(), C_nat.data(), nt); }, 1, reps);

            std::cout << "T=" << nt << " N=" << N
                      << " | WF_Kar60(3+3)=" << t_wfk << "ms"
                      << " | CRT6=" << t_crt << "ms"
                      << " | HybridCRT(1u64+3d)=" << t_hcrt << "ms"
                      << " | NatKar3=" << t_nat << "ms"
                      << " | errs(ora/wfk/hcrt/nat)=" << err_ora << "/" << err_wfk << "/" << err_hcrt << "/" << err_nat << "\n";

            if (!first_rb) js << ",\n";
            first_rb = false;
            js << "    {\"threads\": " << nt << ", \"N\": " << N
               << ", \"wf_karatsuba_60_ms\": " << t_wfk
               << ", \"crt_6dgemm_ms\": " << t_crt
               << ", \"hybrid_crt_u64_3dgemm_ms\": " << t_hcrt
               << ", \"native_karatsuba_avx2_ms\": " << t_nat
               << ", \"speedup_wfk_vs_crt6\": " << t_crt / t_wfk
               << ", \"speedup_hcrt_vs_crt6\": " << t_crt / t_hcrt
               << ", \"speedup_wfk_vs_hcrt\": " << t_hcrt / t_wfk
               << ", \"err_oracle\": " << err_ora
               << ", \"err_wfk\": " << err_wfk
               << ", \"err_hcrt\": " << err_hcrt
               << ", \"err_nat\": " << err_nat << "}";
        }
    }
    js << "\n  ],\n";

    // ========================================================================
    // PHASE 3: Bonus Regime C (int48 x int48 -> int106): WrapFloat-64 vs CRT-5
    // ========================================================================
    std::cout << "\n=== PHASE 3: Bonus Regime C (Exact int48 x int48 -> int106) ===\n";
    js << "  \"regime_c_int48\": [\n";
    bool first_rc = true;
    for (int nt : {8, 12}) {
        for (int N : {512, 1024}) {
            AlignedVec<int64_t> A((size_t)N * N), B((size_t)N * N);
            std::mt19937_64 rng(7777 + N);
            auto gen48 = [&]() -> int64_t {
                int64_t v = (int64_t)(rng() & ((1ULL << 48) - 1));
                if (v >= (1LL << 47)) v -= (1LL << 48);
                return v;
            };
            for (size_t i = 0; i < (size_t)N * N; ++i) { A[i] = gen48(); B[i] = gen48(); }
            AlignedVec<__int128> C_wf64((size_t)N * N), C_crt5((size_t)N * N);
            gemm_wrapfloat64(N, N, N, A.data(), B.data(), C_wf64.data(), nt);
            gemm_fp64_crt_i48(N, N, N, A.data(), B.data(), C_crt5.data(), nt);
            size_t err_wf64 = 0, err_ora = 0;
            for (size_t idx = 0; idx < (size_t)N * N; ++idx)
                if (C_wf64[idx] != C_crt5[idx]) err_wf64++;
            for (int s = 0; s < 64; ++s) {
                int i = (s * 29) % N, j = (s * 61) % N;
                if (C_crt5[(size_t)i * N + j] != exact_dot_i64_128(N, A.data() + (size_t)i * N, B.data(), N, j)) err_ora++;
            }
            double t_wf64 = bench_ms([&]() { gemm_wrapfloat64(N, N, N, A.data(), B.data(), C_wf64.data(), nt); }, 1, 5);
            double t_crt5 = bench_ms([&]() { gemm_fp64_crt_i48(N, N, N, A.data(), B.data(), C_crt5.data(), nt); }, 1, 5);
            std::cout << "T=" << nt << " N=" << N
                      << " | WF64(1d+1u64)=" << t_wf64 << "ms"
                      << " | CRT5(5d)=" << t_crt5 << "ms"
                      << " | speedup=" << t_crt5 / t_wf64 << "x"
                      << " | errs(ora/wf64)=" << err_ora << "/" << err_wf64 << "\n";
            if (!first_rc) js << ",\n";
            first_rc = false;
            js << "    {\"threads\": " << nt << ", \"N\": " << N
               << ", \"wf64_ms\": " << t_wf64 << ", \"crt5_ms\": " << t_crt5
               << ", \"speedup\": " << t_crt5 / t_wf64
               << ", \"err_oracle\": " << err_ora << ", \"err_wf64\": " << err_wf64 << "}";
        }
    }
    js << "\n  ],\n";

    // ========================================================================
    // PHASE 4: Adversarial Break-Point Sweep for WrapFloat-32 (Step 4!)
    //   Tests 4 regimes across bit-widths b in [26..40] and K in [256..8192]:
    //     1. random_signed: uniform [-2^(b-1), 2^(b-1)-1]
    //     2. all_positive:  uniform [2^(b-1)-2^(b-3), 2^(b-1)-1] (worst-case L1 growth)
    //     3. catastrophic_cancel: first K/2 terms all positive near max, second K/2 exact negation -> true C == 0!
    //     4. adversarial_coherent_round: crafted to bias FMA rounding upward at every step!
    // ========================================================================
    std::cout << "\n=== PHASE 4: Adversarial Break-Point Sweep for WrapFloat-32 ===\n";
    js << "  \"breakpoint_sweep\": [\n";
    bool first_bp = true;
    int M_bp = 32, N_bp = 32;
    g_set_blas_threads(1); // deterministic OpenBLAS order

    auto run_bp_case = [&](const std::string& dist, int b, int K) {
        AlignedVec<int64_t> A((size_t)M_bp * K), B((size_t)K * N_bp);
        AlignedVec<double> Ad((size_t)M_bp * K), Bd((size_t)K * N_bp), Cd((size_t)M_bp * N_bp);
        AlignedVec<uint32_t> Au((size_t)M_bp * K), Bu((size_t)K * N_bp), Cu((size_t)M_bp * N_bp);
        std::mt19937_64 rng(2026 + b * 10000 + K);
        int64_t half_range = (1LL << (b - 1));

        if (dist == "random_signed") {
            for (int i = 0; i < M_bp * K; ++i) A[i] = (int64_t)(rng() % (2ULL * half_range)) - half_range;
            for (int i = 0; i < K * N_bp; ++i) B[i] = (int64_t)(rng() % (2ULL * half_range)) - half_range;
        } else if (dist == "all_positive") {
            for (int i = 0; i < M_bp * K; ++i) A[i] = half_range - 1 - (int64_t)(rng() % std::max<int64_t>(1, half_range / 8));
            for (int i = 0; i < K * N_bp; ++i) B[i] = half_range - 1 - (int64_t)(rng() % std::max<int64_t>(1, half_range / 8));
        } else if (dist == "catastrophic_cancel") {
            // First K/2 terms are large positive; second K/2 terms are exact negatives so true C == 0!
            int K2 = K / 2;
            for (int i = 0; i < M_bp; ++i) {
                for (int k = 0; k < K2; ++k) {
                    int64_t v = half_range - 1 - (int64_t)(rng() % std::max<int64_t>(1, half_range / 8));
                    A[(size_t)i * K + k] = v;
                    A[(size_t)i * K + K2 + k] = -v;
                }
            }
            for (int j = 0; j < N_bp; ++j) {
                for (int k = 0; k < K2; ++k) {
                    int64_t v = half_range - 1 - (int64_t)(rng() % std::max<int64_t>(1, half_range / 8));
                    B[(size_t)k * N_bp + j] = v;
                    B[(size_t)(K2 + k) * N_bp + j] = v;
                }
            }
        } else if (dist == "coherent_round") {
            // Pick a = half_range - 1 (odd), b = half_range - 1 - 2*t so product is just above half-ULP -> systematic rounding drift
            for (int i = 0; i < M_bp; ++i)
                for (int k = 0; k < K; ++k)
                    A[(size_t)i * K + k] = half_range - 1;
            for (int j = 0; j < N_bp; ++j)
                for (int k = 0; k < K; ++k) {
                    // Vary slightly across columns so each column explores a different rounding phase
                    int64_t offset = (j * 17 + 1);
                    B[(size_t)k * N_bp + j] = half_range - offset;
                }
        }

        for (int i = 0; i < M_bp * K; ++i) { Ad[i] = (double)A[i]; Au[i] = (uint32_t)(uint64_t)A[i]; }
        for (int i = 0; i < K * N_bp; ++i) { Bd[i] = (double)B[i]; Bu[i] = (uint32_t)(uint64_t)B[i]; }

        call_dgemm(M_bp, N_bp, K, Ad.data(), Bd.data(), Cd.data());
        gemm_u32_avx2(M_bp, N_bp, K, Au.data(), Bu.data(), Cu.data(), 1);

        int wf_fails = 0;
        int fp64_fails = 0;
        double max_fp64_err = 0.0;
        double max_rel_err_ratio = 0.0; // max |e| / 2^31
        for (int i = 0; i < M_bp; ++i) {
            for (int j = 0; j < N_bp; ++j) {
                size_t idx = (size_t)i * N_bp + j;
                __int128 exact = exact_dot_i64_128(K, A.data() + (size_t)i * K, B.data(), N_bp, j);
                __int128 c_tilde = double_to_int128_round(Cd[idx]);
                int32_t delta = (int32_t)(Cu[idx] - (uint32_t)c_tilde);
                __int128 c_wf = c_tilde + (__int128)delta;
                __int128 e = c_tilde - exact;
                double ae = std::fabs((double)e);
                if (ae > max_fp64_err) max_fp64_err = ae;
                if (ae / 2147483648.0 > max_rel_err_ratio) max_rel_err_ratio = ae / 2147483648.0;
                if (c_tilde != exact) fp64_fails++;
                if (c_wf != exact) wf_fails++;
            }
        }
        std::cout << "dist=" << std::setw(20) << dist << " b=" << std::setw(2) << b << " K=" << std::setw(4) << K
                  << " | max|e|=" << std::scientific << std::setprecision(2) << max_fp64_err
                  << " | |e|/2^31=" << std::fixed << std::setprecision(4) << max_rel_err_ratio
                  << " | fp64_fail=" << fp64_fails << "/" << (M_bp*N_bp)
                  << " | WF32_fail=" << wf_fails << "/" << (M_bp*N_bp) << "\n";
        if (!first_bp) js << ",\n";
        first_bp = false;
        js << "    {\"dist\": \"" << dist << "\", \"bits\": " << b << ", \"K\": " << K
           << ", \"total\": " << (M_bp * N_bp)
           << ", \"fp64_fails\": " << fp64_fails
           << ", \"wf32_fails\": " << wf_fails
           << ", \"max_fp64_err\": " << max_fp64_err
           << ", \"max_err_over_2p31\": " << max_rel_err_ratio << "}";
    };

    // Sweep bit-widths at K = 1024
    for (const std::string& dist : {"random_signed", "all_positive", "catastrophic_cancel", "coherent_round"}) {
        for (int b : {26, 28, 30, 32, 34, 36, 38, 40}) {
            run_bp_case(dist, b, 1024);
        }
    }
    // Sweep K at b = 32 (full int32!)
    for (const std::string& dist : {"random_signed", "all_positive", "catastrophic_cancel", "coherent_round"}) {
        for (int K : {256, 512, 1024, 2048, 4096, 8192}) {
            run_bp_case(dist, 32, K);
        }
    }
    js << "\n  ]\n}\n";

    std::ofstream ofs(out_json);
    ofs << js.str();
    ofs.close();
    std::cout << "\nSaved JSON to: " << out_json << "\n";
    return 0;
}
