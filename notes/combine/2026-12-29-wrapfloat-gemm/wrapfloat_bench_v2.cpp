// wrapfloat_bench_v2.cpp
// Pre-allocated workspace benchmark + batched native AVX2 int30/int31->int128 baseline
// + concurrent parallel WrapFloat + true coherent-rounding adversary + K-chunking
// + Cauchy-Schwarz deterministic certificate + WrapFloat-64 break-point sweep.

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
#include <thread>
#include <vector>

// ============================================================================
// OpenBLAS dynamic loader
// ============================================================================
using cblas_dgemm_fn = void (*)(int Order, int TransA, int TransB,
                                int M, int N, int K,
                                double alpha, const double* A, int lda,
                                const double* B, int ldb,
                                double beta, double* C, int ldc);
using set_threads_fn = void (*)(int);

static cblas_dgemm_fn g_dgemm = nullptr;
static set_threads_fn g_set_blas_threads = nullptr;

static bool load_openblas(const std::string& dll_path) {
    HMODULE h = LoadLibraryA(dll_path.c_str());
    if (!h) { std::cerr << "LoadLibrary failed\n"; return false; }
    g_dgemm = reinterpret_cast<cblas_dgemm_fn>(reinterpret_cast<void*>(GetProcAddress(h, "scipy_cblas_dgemm")));
    g_set_blas_threads = reinterpret_cast<set_threads_fn>(reinterpret_cast<void*>(GetProcAddress(h, "scipy_openblas_set_num_threads")));
    return g_dgemm && g_set_blas_threads;
}

static inline void call_dgemm(int M, int N, int K, const double* A, const double* B, double* C) {
    g_dgemm(101, 111, 111, M, N, K, 1.0, A, K, B, N, 0.0, C, N);
}

// ============================================================================
// Aligned memory helper (NO memset in hot paths; touch once at creation)
// ============================================================================
template <typename T>
struct AlignedBuf {
    T* ptr = nullptr;
    size_t cap = 0;
    AlignedBuf() = default;
    explicit AlignedBuf(size_t count) { ensure(count); }
    ~AlignedBuf() { if (ptr) _aligned_free(ptr); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), cap(o.cap) { o.ptr = nullptr; o.cap = 0; }
    void ensure(size_t count) {
        if (count <= cap && ptr != nullptr) return;
        if (ptr) _aligned_free(ptr);
        cap = count;
        size_t bytes = ((count * sizeof(T) + 63) / 64) * 64;
        if (bytes == 0) bytes = 64;
        ptr = static_cast<T*>(_aligned_malloc(bytes, 64));
        // Fault pages in once during allocation (outside timed loops)
        std::memset(static_cast<void*>(ptr), 0, bytes);
    }
    T* data() { return ptr; }
    const T* data() const { return ptr; }
    T& operator[](size_t i) { return ptr[i]; }
    const T& operator[](size_t i) const { return ptr[i]; }
};

// ============================================================================
// Exact 192-bit signed integer
// ============================================================================
struct Int192 {
    uint64_t lo;
    uint64_t mid;
    int64_t hi;

    static inline Int192 from_i128(__int128 v) {
        return {(uint64_t)v, (uint64_t)((__uint128_t)v >> 64), (v < 0) ? -1LL : 0LL};
    }
    static inline Int192 shl_i128(__int128 v, int shift) {
        Int192 r = from_i128(v);
        if (shift == 0) return r;
        uint64_t nlo = r.lo << shift;
        uint64_t nmid = (r.mid << shift) | (r.lo >> (64 - shift));
        int64_t nhi = (int64_t)(((uint64_t)r.hi << shift) | (r.mid >> (64 - shift)));
        return {nlo, nmid, nhi};
    }
    bool operator==(const Int192& o) const { return lo == o.lo && mid == o.mid && hi == o.hi; }
    bool operator!=(const Int192& o) const { return !(*this == o); }
};

static inline Int192 add192(const Int192& a, const Int192& b) {
    unsigned __int128 s0 = (unsigned __int128)a.lo + b.lo;
    unsigned __int128 s1 = (unsigned __int128)a.mid + b.mid + (uint64_t)(s0 >> 64);
    return {(uint64_t)s0, (uint64_t)s1, a.hi + b.hi + (int64_t)(s1 >> 64)};
}

static inline Int192 sub192(const Int192& a, const Int192& b) {
    uint64_t b0 = (a.lo < b.lo) ? 1 : 0;
    uint64_t lo = a.lo - b.lo;
    uint64_t t = a.mid - b.mid;
    uint64_t b1 = (a.mid < b.mid || t < b0) ? 1 : 0;
    return {lo, t - b0, a.hi - b.hi - (int64_t)b1};
}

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

static inline __int128 double_to_int128_round(double x) {
    x = std::rint(x);
    if (x == 0.0) return 0;
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    bool neg = (bits >> 63) != 0;
    int exp = (int)((bits >> 52) & 0x7FF) - 1023;
    uint64_t mant = (bits & ((1ULL << 52) - 1)) | (1ULL << 52);
    __uint128_t mag = (exp < 52) ? (mant >> (52 - exp)) : ((__uint128_t)mant << (exp - 52));
    return neg ? -(__int128)mag : (__int128)mag;
}

// ============================================================================
// Reusable thread-safe scratch workspace (zero malloc/memset inside timed calls!)
// ============================================================================
struct Workspace {
    // General FP64 buffers
    AlignedBuf<double> Ad, Bd, Cd;
    AlignedBuf<double> A0d, A1d, Asd, B0d, B1d, Bsd, P0d, P2d, Qd;
    std::vector<AlignedBuf<double>> C_crt;
    // Integer buffers
    AlignedBuf<uint32_t> Cu32;
    AlignedBuf<uint64_t> Cu64;
    AlignedBuf<int32_t> A0i, A1i, Asi, B0i, B1i, Bsi;
    AlignedBuf<__int128> P0_128, P2_128, Q_128;
    // Packing buffers for AVX2 kernels
    AlignedBuf<uint32_t> Bp32;
    std::vector<AlignedBuf<uint32_t>> Ap32;
    AlignedBuf<uint64_t> Bp64_lo, Bp64_hi, Bp64_ex;
    std::vector<AlignedBuf<uint64_t>> Ap64;
    AlignedBuf<uint64_t> Clo64, Chi64;
    std::vector<uint64_t> row_sum, col_sum;

    void prepare(int maxN, int maxT) {
        size_t nn = (size_t)maxN * maxN;
        Ad.ensure(nn); Bd.ensure(nn); Cd.ensure(nn);
        A0d.ensure(nn); A1d.ensure(nn); Asd.ensure(nn);
        B0d.ensure(nn); B1d.ensure(nn); Bsd.ensure(nn);
        P0d.ensure(nn); P2d.ensure(nn); Qd.ensure(nn);
        C_crt.resize(7);
        for (int i = 0; i < 7; ++i) C_crt[i].ensure(nn);
        Cu32.ensure(nn); Cu64.ensure(nn);
        A0i.ensure(nn); A1i.ensure(nn); Asi.ensure(nn);
        B0i.ensure(nn); B1i.ensure(nn); Bsi.ensure(nn);
        P0_128.ensure(nn); P2_128.ensure(nn); Q_128.ensure(nn);
        Bp32.ensure(528ULL * 256ULL);
        Ap32.resize(maxT);
        for (int t = 0; t < maxT; ++t) Ap32[t].ensure(150ULL * 256ULL);
        Bp64_lo.ensure(264ULL * 256ULL);
        Bp64_hi.ensure(264ULL * 256ULL);
        Bp64_ex.ensure(264ULL * 256ULL);
        Ap64.resize(maxT);
        for (int t = 0; t < maxT; ++t) Ap64[t].ensure(12ULL * 256ULL);
        Clo64.ensure(nn); Chi64.ensure(nn);
        row_sum.resize(maxN); col_sum.resize(maxN);
    }
};

// ============================================================================
// 1. Hand-tuned AVX2 uint32 wraparound GEMM (6x16 microkernel)
// ============================================================================
static inline void pack_A_u32(int M, int K, const uint32_t* A, int lda, uint32_t* Ap) {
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
        c00 = _mm256_loadu_si256((const __m256i*)(C + 0 * ldc)); c01 = _mm256_loadu_si256((const __m256i*)(C + 0 * ldc + 8));
        c10 = _mm256_loadu_si256((const __m256i*)(C + 1 * ldc)); c11 = _mm256_loadu_si256((const __m256i*)(C + 1 * ldc + 8));
        c20 = _mm256_loadu_si256((const __m256i*)(C + 2 * ldc)); c21 = _mm256_loadu_si256((const __m256i*)(C + 2 * ldc + 8));
        c30 = _mm256_loadu_si256((const __m256i*)(C + 3 * ldc)); c31 = _mm256_loadu_si256((const __m256i*)(C + 3 * ldc + 8));
        c40 = _mm256_loadu_si256((const __m256i*)(C + 4 * ldc)); c41 = _mm256_loadu_si256((const __m256i*)(C + 4 * ldc + 8));
        c50 = _mm256_loadu_si256((const __m256i*)(C + 5 * ldc)); c51 = _mm256_loadu_si256((const __m256i*)(C + 5 * ldc + 8));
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
            c00 = _mm256_add_epi32(c00, _mm256_mullo_epi32(a, b0)); c01 = _mm256_add_epi32(c01, _mm256_mullo_epi32(a, b1));
            a = _mm256_set1_epi32((int)Ap[1]);
            c10 = _mm256_add_epi32(c10, _mm256_mullo_epi32(a, b0)); c11 = _mm256_add_epi32(c11, _mm256_mullo_epi32(a, b1));
            a = _mm256_set1_epi32((int)Ap[2]);
            c20 = _mm256_add_epi32(c20, _mm256_mullo_epi32(a, b0)); c21 = _mm256_add_epi32(c21, _mm256_mullo_epi32(a, b1));
            a = _mm256_set1_epi32((int)Ap[3]);
            c30 = _mm256_add_epi32(c30, _mm256_mullo_epi32(a, b0)); c31 = _mm256_add_epi32(c31, _mm256_mullo_epi32(a, b1));
            a = _mm256_set1_epi32((int)Ap[4]);
            c40 = _mm256_add_epi32(c40, _mm256_mullo_epi32(a, b0)); c41 = _mm256_add_epi32(c41, _mm256_mullo_epi32(a, b1));
            a = _mm256_set1_epi32((int)Ap[5]);
            c50 = _mm256_add_epi32(c50, _mm256_mullo_epi32(a, b0)); c51 = _mm256_add_epi32(c51, _mm256_mullo_epi32(a, b1));
            Ap += 6; Bp += 16;
        }
    }
    for (; k < K; ++k) {
        __m256i b0 = _mm256_load_si256((const __m256i*)(Bp + 0));
        __m256i b1 = _mm256_load_si256((const __m256i*)(Bp + 8));
        __m256i a = _mm256_set1_epi32((int)Ap[0]);
        c00 = _mm256_add_epi32(c00, _mm256_mullo_epi32(a, b0)); c01 = _mm256_add_epi32(c01, _mm256_mullo_epi32(a, b1));
        a = _mm256_set1_epi32((int)Ap[1]);
        c10 = _mm256_add_epi32(c10, _mm256_mullo_epi32(a, b0)); c11 = _mm256_add_epi32(c11, _mm256_mullo_epi32(a, b1));
        a = _mm256_set1_epi32((int)Ap[2]);
        c20 = _mm256_add_epi32(c20, _mm256_mullo_epi32(a, b0)); c21 = _mm256_add_epi32(c21, _mm256_mullo_epi32(a, b1));
        a = _mm256_set1_epi32((int)Ap[3]);
        c30 = _mm256_add_epi32(c30, _mm256_mullo_epi32(a, b0)); c31 = _mm256_add_epi32(c31, _mm256_mullo_epi32(a, b1));
        a = _mm256_set1_epi32((int)Ap[4]);
        c40 = _mm256_add_epi32(c40, _mm256_mullo_epi32(a, b0)); c41 = _mm256_add_epi32(c41, _mm256_mullo_epi32(a, b1));
        a = _mm256_set1_epi32((int)Ap[5]);
        c50 = _mm256_add_epi32(c50, _mm256_mullo_epi32(a, b0)); c51 = _mm256_add_epi32(c51, _mm256_mullo_epi32(a, b1));
        Ap += 6; Bp += 16;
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
                          int nthreads, Workspace& ws) {
    constexpr int MC = 144, KC = 256, NC = 512, MR = 6, NR = 16;
    int num_ic = (M + MC - 1) / MC;
    int total_mr = (M + MR - 1) / MR;

    for (int jc = 0; jc < N; jc += NC) {
        int nb = std::min(NC, N - jc);
        for (int pc = 0; pc < K; pc += KC) {
            int kb = std::min(KC, K - pc);
            bool first_k = (pc == 0);
            #pragma omp parallel for num_threads(nthreads) schedule(static)
            for (int j = 0; j < nb; j += NR) {
                int nr_eff = std::min(NR, nb - j);
                uint32_t* dst = ws.Bp32.data() + (size_t)j * kb;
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
            if (num_ic >= nthreads) {
                #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
                for (int bi = 0; bi < num_ic; ++bi) {
                    int tid = omp_get_thread_num();
                    int ic = bi * MC;
                    int mb = std::min(MC, M - ic);
                    uint32_t* Ap = ws.Ap32[tid].data();
                    pack_A_u32(mb, kb, A + (size_t)ic * K + pc, K, Ap);
                    for (int jr = 0; jr < nb; jr += NR) {
                        int nr_eff = std::min(NR, nb - jr);
                        const uint32_t* b_ptr = ws.Bp32.data() + (size_t)jr * kb;
                        for (int ir = 0; ir < mb; ir += MR) {
                            int mr_eff = std::min(MR, mb - ir);
                            ukernel_6x16_u32(kb, Ap + (size_t)ir * kb, b_ptr,
                                             C + (size_t)(ic + ir) * N + (jc + jr), N,
                                             mr_eff, nr_eff, first_k);
                        }
                    }
                }
            } else {
                #pragma omp parallel num_threads(nthreads)
                {
                    int tid = omp_get_thread_num();
                    uint32_t* Ap = ws.Ap32[tid].data();
                    #pragma omp for schedule(dynamic, 2)
                    for (int strip = 0; strip < total_mr; ++strip) {
                        int ic = strip * MR;
                        int mr_eff = std::min(MR, M - ic);
                        pack_A_u32(mr_eff, kb, A + (size_t)ic * K + pc, K, Ap);
                        for (int jr = 0; jr < nb; jr += NR) {
                            int nr_eff = std::min(NR, nb - jr);
                            ukernel_6x16_u32(kb, Ap, ws.Bp32.data() + (size_t)jr * kb,
                                             C + (size_t)ic * N + (jc + jr), N,
                                             mr_eff, nr_eff, first_k);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. Hand-tuned AVX2 uint64 wraparound GEMM (3x8 microkernel)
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

        Ap += 3; Bp_lo += 8; Bp_hi += 8;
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
                          int nthreads, Workspace& ws) {
    constexpr int KC = 256, NC = 256, MR = 3, NR = 8;
    int total_mr = (M + MR - 1) / MR;
    for (int jc = 0; jc < N; jc += NC) {
        int nb = std::min(NC, N - jc);
        for (int pc = 0; pc < K; pc += KC) {
            int kb = std::min(KC, K - pc);
            bool first_k = (pc == 0);
            #pragma omp parallel for num_threads(nthreads) schedule(static)
            for (int j = 0; j < nb; j += NR) {
                int nr_eff = std::min(NR, nb - j);
                uint64_t* dlo = ws.Bp64_lo.data() + (size_t)j * kb;
                uint64_t* dhi = ws.Bp64_hi.data() + (size_t)j * kb;
                for (int k = 0; k < kb; ++k) {
                    const uint64_t* src = B + (size_t)(pc + k) * N + (jc + j);
                    for (int c = 0; c < nr_eff; ++c) { dlo[c] = (uint32_t)src[c]; dhi[c] = (uint32_t)(src[c] >> 32); }
                    for (int c = nr_eff; c < NR; ++c) { dlo[c] = 0; dhi[c] = 0; }
                    dlo += NR; dhi += NR;
                }
            }
            #pragma omp parallel num_threads(nthreads)
            {
                int tid = omp_get_thread_num();
                uint64_t* Ap = ws.Ap64[tid].data();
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
                        ukernel_3x8_u64(kb, Ap, ws.Bp64_lo.data() + (size_t)jr * kb, ws.Bp64_hi.data() + (size_t)jr * kb,
                                        C + (size_t)ic * N + (jc + jr), N, mr_eff, nr_eff, first_k);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3A. Hand-tuned AVX2 Native Exact int32->int128 (general, zero range assumptions)
// ============================================================================
static inline void ukernel_3x8_exact_u32(int K, const uint64_t* __restrict Ap,
                                         const uint64_t* __restrict Bp,
                                         uint64_t* __restrict Clo, uint64_t* __restrict Chi,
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
        __m256i p0 = _mm256_mul_epu32(a, b0), p1 = _mm256_mul_epu32(a, b1);
        lo00 = _mm256_add_epi64(lo00, _mm256_and_si256(p0, mask32));
        hi00 = _mm256_add_epi64(hi00, _mm256_srli_epi64(p0, 32));
        lo01 = _mm256_add_epi64(lo01, _mm256_and_si256(p1, mask32));
        hi01 = _mm256_add_epi64(hi01, _mm256_srli_epi64(p1, 32));

        a = _mm256_set1_epi64x((int64_t)Ap[1]);
        p0 = _mm256_mul_epu32(a, b0); p1 = _mm256_mul_epu32(a, b1);
        lo10 = _mm256_add_epi64(lo10, _mm256_and_si256(p0, mask32));
        hi10 = _mm256_add_epi64(hi10, _mm256_srli_epi64(p0, 32));
        lo11 = _mm256_add_epi64(lo11, _mm256_and_si256(p1, mask32));
        hi11 = _mm256_add_epi64(hi11, _mm256_srli_epi64(p1, 32));

        a = _mm256_set1_epi64x((int64_t)Ap[2]);
        p0 = _mm256_mul_epu32(a, b0); p1 = _mm256_mul_epu32(a, b1);
        lo20 = _mm256_add_epi64(lo20, _mm256_and_si256(p0, mask32));
        hi20 = _mm256_add_epi64(hi20, _mm256_srli_epi64(p0, 32));
        lo21 = _mm256_add_epi64(lo21, _mm256_and_si256(p1, mask32));
        hi21 = _mm256_add_epi64(hi21, _mm256_srli_epi64(p1, 32));

        Ap += 3; Bp += 8;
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
                                        __int128* C, int nthreads, Workspace& ws) {
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M; ++i) {
        uint64_t s = 0;
        const int32_t* row = A + (size_t)i * K;
        for (int k = 0; k < K; ++k) s += (uint32_t)row[k] ^ 0x80000000U;
        ws.row_sum[i] = s;
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int j = 0; j < N; ++j) {
        uint64_t s = 0;
        for (int k = 0; k < K; ++k) s += (uint32_t)B[(size_t)k * N + j] ^ 0x80000000U;
        ws.col_sum[j] = s;
    }

    constexpr int KC = 256, NC = 256, MR = 3, NR = 8;
    int total_mr = (M + MR - 1) / MR;
    for (int jc = 0; jc < N; jc += NC) {
        int nb = std::min(NC, N - jc);
        for (int pc = 0; pc < K; pc += KC) {
            int kb = std::min(KC, K - pc);
            bool first_k = (pc == 0);
            #pragma omp parallel for num_threads(nthreads) schedule(static)
            for (int j = 0; j < nb; j += NR) {
                int nr_eff = std::min(NR, nb - j);
                uint64_t* dst = ws.Bp64_ex.data() + (size_t)j * kb;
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
                uint64_t* Ap = ws.Ap64[tid].data();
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
                        ukernel_3x8_exact_u32(kb, Ap, ws.Bp64_ex.data() + (size_t)jr * kb,
                                              ws.Clo64.data() + (size_t)ic * N + (jc + jr),
                                              ws.Chi64.data() + (size_t)ic * N + (jc + jr),
                                              N, mr_eff, nr_eff, first_k);
                    }
                }
            }
        }
    }

    const __int128 bias_k = ((__int128)K) << 62;
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M; ++i) {
        __int128 rs = (__int128)ws.row_sum[i];
        for (int j = 0; j < N; ++j) {
            size_t idx = (size_t)i * N + j;
            __uint128_t uprod = ((__uint128_t)ws.Chi64[idx] << 32) + ws.Clo64[idx];
            C[idx] = (__int128)uprod - ((rs + (__int128)ws.col_sum[j]) << 31) + bias_k;
        }
    }
}

// ============================================================================
// 3B. Ultra-fast Batched Native AVX2 int31 -> int128 (for 30/31-bit Karatsuba limbs!)
//     Accumulates 7 signed 31x31->61 products directly into int64 (vpmuldq+vpaddq)
//     before flushing to int128! 6x8 microkernel (12 int64 accs + 2 B + 2 A = 16 YMMs)!
// ============================================================================
static inline void ukernel_6x8_batched_i31(int K, const int64_t* __restrict Ap,
                                           const int64_t* __restrict Bp,
                                           __int128* __restrict C, int ldc,
                                           int mr_eff, int nr_eff, bool first_k) {
    alignas(32) __int128 acc[6][8];
    if (first_k) {
        for (int r = 0; r < 6; ++r) for (int c = 0; c < 8; ++c) acc[r][c] = 0;
    } else {
        for (int r = 0; r < mr_eff; ++r) for (int c = 0; c < nr_eff; ++c) acc[r][c] = C[r * ldc + c];
    }

    // Batch 7 k-steps: max |a|,|b| <= 2^30 -> |ab| <= 2^60 -> 7 * 2^60 < 2^63 (ZERO overflow!)
    for (int k0 = 0; k0 < K; k0 += 7) {
        int kend = std::min(K, k0 + 7);
        __m256i s00 = _mm256_setzero_si256(), s01 = _mm256_setzero_si256();
        __m256i s10 = _mm256_setzero_si256(), s11 = _mm256_setzero_si256();
        __m256i s20 = _mm256_setzero_si256(), s21 = _mm256_setzero_si256();
        __m256i s30 = _mm256_setzero_si256(), s31 = _mm256_setzero_si256();
        __m256i s40 = _mm256_setzero_si256(), s41 = _mm256_setzero_si256();
        __m256i s50 = _mm256_setzero_si256(), s51 = _mm256_setzero_si256();
        for (int k = k0; k < kend; ++k) {
            __m256i b0 = _mm256_load_si256((const __m256i*)(Bp + 0));
            __m256i b1 = _mm256_load_si256((const __m256i*)(Bp + 4));
            __m256i a = _mm256_set1_epi64x(Ap[0]);
            s00 = _mm256_add_epi64(s00, _mm256_mul_epi32(a, b0)); s01 = _mm256_add_epi64(s01, _mm256_mul_epi32(a, b1));
            a = _mm256_set1_epi64x(Ap[1]);
            s10 = _mm256_add_epi64(s10, _mm256_mul_epi32(a, b0)); s11 = _mm256_add_epi64(s11, _mm256_mul_epi32(a, b1));
            a = _mm256_set1_epi64x(Ap[2]);
            s20 = _mm256_add_epi64(s20, _mm256_mul_epi32(a, b0)); s21 = _mm256_add_epi64(s21, _mm256_mul_epi32(a, b1));
            a = _mm256_set1_epi64x(Ap[3]);
            s30 = _mm256_add_epi64(s30, _mm256_mul_epi32(a, b0)); s31 = _mm256_add_epi64(s31, _mm256_mul_epi32(a, b1));
            a = _mm256_set1_epi64x(Ap[4]);
            s40 = _mm256_add_epi64(s40, _mm256_mul_epi32(a, b0)); s41 = _mm256_add_epi64(s41, _mm256_mul_epi32(a, b1));
            a = _mm256_set1_epi64x(Ap[5]);
            s50 = _mm256_add_epi64(s50, _mm256_mul_epi32(a, b0)); s51 = _mm256_add_epi64(s51, _mm256_mul_epi32(a, b1));
            Ap += 6; Bp += 8;
        }
        alignas(32) int64_t tmp[6][8];
        _mm256_store_si256((__m256i*)tmp[0], s00); _mm256_store_si256((__m256i*)(tmp[0] + 4), s01);
        _mm256_store_si256((__m256i*)tmp[1], s10); _mm256_store_si256((__m256i*)(tmp[1] + 4), s11);
        _mm256_store_si256((__m256i*)tmp[2], s20); _mm256_store_si256((__m256i*)(tmp[2] + 4), s21);
        _mm256_store_si256((__m256i*)tmp[3], s30); _mm256_store_si256((__m256i*)(tmp[3] + 4), s31);
        _mm256_store_si256((__m256i*)tmp[4], s40); _mm256_store_si256((__m256i*)(tmp[4] + 4), s41);
        _mm256_store_si256((__m256i*)tmp[5], s50); _mm256_store_si256((__m256i*)(tmp[5] + 4), s51);
        for (int r = 0; r < mr_eff; ++r)
            for (int c = 0; c < nr_eff; ++c) acc[r][c] += (__int128)tmp[r][c];
    }
    for (int r = 0; r < mr_eff; ++r)
        for (int c = 0; c < nr_eff; ++c) C[r * ldc + c] = acc[r][c];
}

static void gemm_exact_i31_batched_avx2(int M, int N, int K,
                                        const int32_t* A, const int32_t* B,
                                        __int128* C, int nthreads, Workspace& ws) {
    constexpr int KC = 252, NC = 256, MR = 6, NR = 8; // KC multiple of 7
    int total_mr = (M + MR - 1) / MR;
    for (int jc = 0; jc < N; jc += NC) {
        int nb = std::min(NC, N - jc);
        for (int pc = 0; pc < K; pc += KC) {
            int kb = std::min(KC, K - pc);
            bool first_k = (pc == 0);
            #pragma omp parallel for num_threads(nthreads) schedule(static)
            for (int j = 0; j < nb; j += NR) {
                int nr_eff = std::min(NR, nb - j);
                int64_t* dst = (int64_t*)ws.Bp64_ex.data() + (size_t)j * kb;
                for (int k = 0; k < kb; ++k) {
                    const int32_t* src = B + (size_t)(pc + k) * N + (jc + j);
                    for (int c = 0; c < nr_eff; ++c) dst[c] = (int64_t)src[c];
                    for (int c = nr_eff; c < NR; ++c) dst[c] = 0;
                    dst += NR;
                }
            }
            #pragma omp parallel num_threads(nthreads)
            {
                int tid = omp_get_thread_num();
                int64_t* Ap = (int64_t*)ws.Ap64[tid].data();
                #pragma omp for schedule(dynamic, 2)
                for (int strip = 0; strip < total_mr; ++strip) {
                    int ic = strip * MR;
                    int mr_eff = std::min(MR, M - ic);
                    for (int k = 0; k < kb; ++k) {
                        for (int r = 0; r < mr_eff; ++r) Ap[k * MR + r] = (int64_t)A[(size_t)(ic + r) * K + (pc + k)];
                        for (int r = mr_eff; r < MR; ++r) Ap[k * MR + r] = 0;
                    }
                    for (int jr = 0; jr < nb; jr += NR) {
                        int nr_eff = std::min(NR, nb - jr);
                        ukernel_6x8_batched_i31(kb, Ap, (const int64_t*)ws.Bp64_ex.data() + (size_t)jr * kb,
                                                C + (size_t)ic * N + (jc + jr), N, mr_eff, nr_eff, first_k);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. WrapFloat-32 (Sequential & Concurrent Parallel) + Cauchy-Schwarz Certificate
// ============================================================================
static double cauchy_schwarz_error_bound(int M, int N, int K, const int32_t* A, const int32_t* B, int nthreads) {
    // Jeannerod-Rump 2013 deterministic FMA bound: |e_ij| <= (K-1) * 2^-53 * ||A_i||_2 * ||B_j||_2
    double max_ra = 0.0, max_cb = 0.0;
    #pragma omp parallel for num_threads(nthreads) reduction(max:max_ra) schedule(static)
    for (int i = 0; i < M; ++i) {
        double s = 0.0;
        const int32_t* row = A + (size_t)i * K;
        for (int k = 0; k < K; ++k) { double v = (double)row[k]; s += v * v; }
        if (s > max_ra) max_ra = s;
    }
    #pragma omp parallel for num_threads(nthreads) reduction(max:max_cb) schedule(static)
    for (int j = 0; j < N; ++j) {
        double s = 0.0;
        for (int k = 0; k < K; ++k) { double v = (double)B[(size_t)k * N + j]; s += v * v; }
        if (s > max_cb) max_cb = s;
    }
    // Slight safety factor (1.001) for float rounding in norm itself
    return 1.001 * (double)K * std::ldexp(1.0, -53) * std::sqrt(max_ra * max_cb);
}

static void gemm_wrapfloat32_seq(int M, int N, int K,
                                 const int32_t* A, const int32_t* B,
                                 __int128* C, int nthreads, Workspace& ws,
                                 double* t_cast = nullptr, double* t_fp64 = nullptr,
                                 double* t_u32 = nullptr, double* t_snap = nullptr) {
    auto now = []() { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    auto t0 = now();
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M * K; ++i) ws.Ad[i] = (double)A[i];
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < K * N; ++i) ws.Bd[i] = (double)B[i];
    auto t1 = now();

    g_set_blas_threads(nthreads);
    call_dgemm(M, N, K, ws.Ad.data(), ws.Bd.data(), ws.Cd.data());
    auto t2 = now();

    gemm_u32_avx2(M, N, K, (const uint32_t*)A, (const uint32_t*)B, ws.Cu32.data(), nthreads, ws);
    auto t3 = now();

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        __int128 c_tilde = double_to_int128_round(ws.Cd[idx]);
        int32_t delta = (int32_t)(ws.Cu32[idx] - (uint32_t)c_tilde);
        C[idx] = c_tilde + (__int128)delta;
    }
    auto t4 = now();

    if (t_cast) *t_cast = ms(t0, t1);
    if (t_fp64) *t_fp64 = ms(t1, t2);
    if (t_u32)  *t_u32  = ms(t2, t3);
    if (t_snap) *t_snap = ms(t3, t4);
}

static void gemm_wrapfloat32_par(int M, int N, int K,
                                 const int32_t* A, const int32_t* B,
                                 __int128* C, int nthreads, Workspace& ws) {
    int t_fp = std::max(1, nthreads / 2);
    int t_u  = std::max(1, nthreads - t_fp);

    // Launch u32 GEMM immediately while casting + running FP64 concurrently!
    std::thread th_u32([&]() {
        gemm_u32_avx2(M, N, K, (const uint32_t*)A, (const uint32_t*)B, ws.Cu32.data(), t_u, ws);
    });
    #pragma omp parallel for num_threads(t_fp) schedule(static)
    for (int i = 0; i < M * K; ++i) ws.Ad[i] = (double)A[i];
    #pragma omp parallel for num_threads(t_fp) schedule(static)
    for (int i = 0; i < K * N; ++i) ws.Bd[i] = (double)B[i];
    g_set_blas_threads(t_fp);
    call_dgemm(M, N, K, ws.Ad.data(), ws.Bd.data(), ws.Cd.data());
    th_u32.join();

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        __int128 c_tilde = double_to_int128_round(ws.Cd[idx]);
        int32_t delta = (int32_t)(ws.Cu32[idx] - (uint32_t)c_tilde);
        C[idx] = c_tilde + (__int128)delta;
    }
}

// ============================================================================
// 5. Pure FP64 2-Limb Karatsuba (FIXED int64 shift!)
// ============================================================================
static void gemm_fp64_karatsuba_i32(int M, int N, int K,
                                    const int32_t* A, const int32_t* B,
                                    __int128* C, int nthreads, Workspace& ws) {
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M * K; ++i) {
        int64_t v = A[i];
        int64_t lo = (int16_t)v;
        int64_t hi = (v - lo) >> 16;
        ws.A0d[i] = (double)lo;
        ws.A1d[i] = (double)hi;
        ws.Asd[i] = (double)(lo + hi);
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < K * N; ++i) {
        int64_t v = B[i];
        int64_t lo = (int16_t)v;
        int64_t hi = (v - lo) >> 16;
        ws.B0d[i] = (double)lo;
        ws.B1d[i] = (double)hi;
        ws.Bsd[i] = (double)(lo + hi);
    }
    g_set_blas_threads(nthreads);
    call_dgemm(M, N, K, ws.A0d.data(), ws.B0d.data(), ws.P0d.data());
    call_dgemm(M, N, K, ws.A1d.data(), ws.B1d.data(), ws.P2d.data());
    call_dgemm(M, N, K, ws.Asd.data(), ws.Bsd.data(), ws.Qd.data());

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        __int128 p0 = (int64_t)std::llround(ws.P0d[idx]);
        __int128 p2 = (int64_t)std::llround(ws.P2d[idx]);
        __int128 q  = (int64_t)std::llround(ws.Qd[idx]);
        __int128 p1 = q - p0 - p2;
        C[idx] = p0 + (p1 << 16) + (p2 << 32);
    }
}

// ============================================================================
// Modular CRT helpers & baselines
// ============================================================================
static uint64_t modinv_u64(uint64_t a, uint64_t m) {
    int64_t t = 0, newt = 1, r = (int64_t)m, newr = (int64_t)(a % m);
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

static void gemm_fp64_crt_i32(int M, int N, int K, const int32_t* A, const int32_t* B,
                              __int128* C, int nthreads, Workspace& ws) {
    uint64_t P[4];
    if (K <= 2048) { P[0] = 4194287ULL; P[1] = 4194277ULL; P[2] = 4194271ULL; P[3] = 4194247ULL; }
    else           { P[0] = 2965817ULL; P[1] = 2965799ULL; P[2] = 2965787ULL; P[3] = 2965753ULL; }
    uint64_t inv01 = modinv_u64(P[0], P[1]);
    uint64_t inv01_2 = modinv_u64((P[0] * P[1]) % P[2], P[2]);
    uint64_t inv012_3 = modinv_u64(((__uint128_t)P[0] * P[1] * P[2]) % P[3], P[3]);
    __uint128_t M_tot = (__uint128_t)P[0] * P[1] * P[2] * P[3];
    __uint128_t M_half = M_tot >> 1;

    g_set_blas_threads(nthreads);
    for (int t = 0; t < 4; ++t) {
        int64_t p = (int64_t)P[t];
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < M * K; ++i) ws.Ad[i] = (double)balanced_mod(A[i], p);
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < K * N; ++i) ws.Bd[i] = (double)balanced_mod(B[i], p);
        call_dgemm(M, N, K, ws.Ad.data(), ws.Bd.data(), ws.C_crt[t].data());
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        uint64_t r0 = pos_mod_i64((int64_t)std::llround(ws.C_crt[0][idx]), P[0]);
        uint64_t r1 = pos_mod_i64((int64_t)std::llround(ws.C_crt[1][idx]), P[1]);
        uint64_t r2 = pos_mod_i64((int64_t)std::llround(ws.C_crt[2][idx]), P[2]);
        uint64_t r3 = pos_mod_i64((int64_t)std::llround(ws.C_crt[3][idx]), P[3]);
        uint64_t v0 = r0;
        uint64_t v1 = (((r1 + P[1] - (v0 % P[1])) % P[1]) * inv01) % P[1];
        uint64_t x01_mod2 = (v0 + (v1 * (P[0] % P[2])) % P[2]) % P[2];
        uint64_t v2 = (((r2 + P[2] - x01_mod2) % P[2]) * inv01_2) % P[2];
        __uint128_t x012 = (__uint128_t)v0 + (__uint128_t)v1 * P[0] + (__uint128_t)v2 * P[0] * P[1];
        uint64_t v3 = (((r3 + P[3] - (uint64_t)(x012 % P[3])) % P[3]) * inv012_3) % P[3];
        __uint128_t X = x012 + (__uint128_t)v3 * P[0] * P[1] * P[2];
        C[idx] = (X >= M_half) ? (__int128)(X - M_tot) : (__int128)X;
    }
}

static void gemm_hybrid_crt_i32(int M, int N, int K, const int32_t* A, const int32_t* B,
                                __int128* C, int nthreads, Workspace& ws) {
    uint64_t P1 = (K <= 2048) ? 4194287ULL : 2965817ULL;
    uint64_t P2 = (K <= 2048) ? 4194277ULL : 2965799ULL;
    uint64_t M0_mod1 = ((__uint128_t)1 << 32) % P1;
    uint64_t M0_mod2 = ((__uint128_t)1 << 32) % P2;
    uint64_t inv0_1 = modinv_u64(M0_mod1, P1);
    uint64_t inv01_2 = modinv_u64((M0_mod2 * (P1 % P2)) % P2, P2);
    __uint128_t M_tot = ((__uint128_t)P1 * P2) << 32;
    __uint128_t M_half = M_tot >> 1;

    gemm_u32_avx2(M, N, K, (const uint32_t*)A, (const uint32_t*)B, ws.Cu32.data(), nthreads, ws);
    g_set_blas_threads(nthreads);
    uint64_t Ps[2] = {P1, P2};
    for (int t = 0; t < 2; ++t) {
        int64_t p = (int64_t)Ps[t];
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < M * K; ++i) ws.Ad[i] = (double)balanced_mod(A[i], p);
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < K * N; ++i) ws.Bd[i] = (double)balanced_mod(B[i], p);
        call_dgemm(M, N, K, ws.Ad.data(), ws.Bd.data(), ws.C_crt[t].data());
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        uint64_t v0 = ws.Cu32[idx];
        uint64_t r1 = pos_mod_i64((int64_t)std::llround(ws.C_crt[0][idx]), P1);
        uint64_t r2 = pos_mod_i64((int64_t)std::llround(ws.C_crt[1][idx]), P2);
        uint64_t v1 = (((r1 + P1 - (v0 % P1)) % P1) * inv0_1) % P1;
        uint64_t x01_mod2 = ((v0 % P2) + (v1 * M0_mod2) % P2) % P2;
        uint64_t v2 = (((r2 + P2 - x01_mod2) % P2) * inv01_2) % P2;
        __uint128_t X = (__uint128_t)v0 + (((__uint128_t)v1 + (__uint128_t)v2 * P1) << 32);
        C[idx] = (X >= M_half) ? (__int128)(X - M_tot) : (__int128)X;
    }
}

// ============================================================================
// 6. Regime B: int60 x int60 -> int130 (pre-allocated workspaces!)
// ============================================================================
static inline void split_i60_30(int64_t v, int32_t& lo, int32_t& hi) {
    int32_t r = (int32_t)(v & 0x3FFFFFFFLL);
    if (r >= (1 << 29)) r -= (1 << 30);
    lo = r;
    hi = (int32_t)((v - r) >> 30);
}

static void gemm_wrapfloat_karatsuba_i60(int M, int N, int K,
                                         const int64_t* A, const int64_t* B,
                                         Int192* C, int nthreads, Workspace& ws) {
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M * K; ++i) {
        int32_t lo, hi; split_i60_30(A[i], lo, hi);
        ws.A0i[i] = lo; ws.A1i[i] = hi; ws.Asi[i] = lo + hi;
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < K * N; ++i) {
        int32_t lo, hi; split_i60_30(B[i], lo, hi);
        ws.B0i[i] = lo; ws.B1i[i] = hi; ws.Bsi[i] = lo + hi;
    }
    gemm_wrapfloat32_seq(M, N, K, ws.A0i.data(), ws.B0i.data(), ws.P0_128.data(), nthreads, ws);
    gemm_wrapfloat32_seq(M, N, K, ws.A1i.data(), ws.B1i.data(), ws.P2_128.data(), nthreads, ws);
    gemm_wrapfloat32_seq(M, N, K, ws.Asi.data(), ws.Bsi.data(), ws.Q_128.data(),  nthreads, ws);

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        __int128 p0 = ws.P0_128[idx], p2 = ws.P2_128[idx], p1 = ws.Q_128[idx] - p0 - p2;
        Int192 res = Int192::from_i128(p0);
        res = add192(res, Int192::shl_i128(p1, 30));
        res = add192(res, Int192::shl_i128(p2, 60));
        C[idx] = res;
    }
}

static void gemm_native_batched_karatsuba_i60(int M, int N, int K,
                                              const int64_t* A, const int64_t* B,
                                              Int192* C, int nthreads, Workspace& ws) {
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M * K; ++i) {
        int32_t lo, hi; split_i60_30(A[i], lo, hi);
        ws.A0i[i] = lo; ws.A1i[i] = hi; ws.Asi[i] = lo + hi;
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < K * N; ++i) {
        int32_t lo, hi; split_i60_30(B[i], lo, hi);
        ws.B0i[i] = lo; ws.B1i[i] = hi; ws.Bsi[i] = lo + hi;
    }
    gemm_exact_i31_batched_avx2(M, N, K, ws.A0i.data(), ws.B0i.data(), ws.P0_128.data(), nthreads, ws);
    gemm_exact_i31_batched_avx2(M, N, K, ws.A1i.data(), ws.B1i.data(), ws.P2_128.data(), nthreads, ws);
    gemm_exact_i31_batched_avx2(M, N, K, ws.Asi.data(), ws.Bsi.data(), ws.Q_128.data(),  nthreads, ws);

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        __int128 p0 = ws.P0_128[idx], p2 = ws.P2_128[idx], p1 = ws.Q_128[idx] - p0 - p2;
        Int192 res = Int192::from_i128(p0);
        res = add192(res, Int192::shl_i128(p1, 30));
        res = add192(res, Int192::shl_i128(p2, 60));
        C[idx] = res;
    }
}

static void gemm_fp64_crt_i60(int M, int N, int K,
                              const int64_t* A, const int64_t* B,
                              Int192* C, int nthreads, Workspace& ws) {
    std::vector<uint64_t> P = {4194287ULL, 4194277ULL, 4194271ULL, 4194247ULL, 4194229ULL, 4194217ULL};
    int np = 6;
    uint64_t inv[8][8] = {};
    for (int i = 0; i < np; ++i)
        for (int j = i + 1; j < np; ++j) inv[i][j] = modinv_u64(P[i], P[j]);
    Int192 pref[8]; pref[0] = {1, 0, 0};
    for (int i = 0; i < np; ++i) pref[i + 1] = mul192_u64(pref[i], P[i]);
    Int192 M_tot = pref[np];
    Int192 M_half = {(M_tot.lo >> 1) | (M_tot.mid << 63),
                     (M_tot.mid >> 1) | ((uint64_t)M_tot.hi << 63),
                     (int64_t)((uint64_t)M_tot.hi >> 1)};

    g_set_blas_threads(nthreads);
    for (int t = 0; t < np; ++t) {
        int64_t p = (int64_t)P[t];
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < M * K; ++i) ws.Ad[i] = (double)balanced_mod(A[i], p);
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < K * N; ++i) ws.Bd[i] = (double)balanced_mod(B[i], p);
        call_dgemm(M, N, K, ws.Ad.data(), ws.Bd.data(), ws.C_crt[t].data());
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        uint64_t v[8];
        for (int i = 0; i < np; ++i) {
            uint64_t x = pos_mod_i64((int64_t)std::llround(ws.C_crt[i][idx]), P[i]);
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
                                    Int192* C, int nthreads, Workspace& ws) {
    uint64_t P[3] = {4194287ULL, 4194277ULL, 4194271ULL};
    gemm_u64_avx2(M, N, K, (const uint64_t*)A, (const uint64_t*)B, ws.Cu64.data(), nthreads, ws);
    g_set_blas_threads(nthreads);
    for (int t = 0; t < 3; ++t) {
        int64_t p = (int64_t)P[t];
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < M * K; ++i) ws.Ad[i] = (double)balanced_mod(A[i], p);
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < K * N; ++i) ws.Bd[i] = (double)balanced_mod(B[i], p);
        call_dgemm(M, N, K, ws.Ad.data(), ws.Bd.data(), ws.C_crt[t].data());
    }
    uint64_t inv0[3], inv_p[3][3] = {};
    for (int i = 0; i < 3; ++i) {
        uint64_t m0_mod = (uint64_t)((((__uint128_t)1 << 64)) % P[i]);
        inv0[i] = modinv_u64(m0_mod, P[i]);
        for (int j = i + 1; j < 3; ++j) inv_p[i][j] = modinv_u64(P[i], P[j]);
    }
    __uint128_t pref_p[4] = {1, P[0], (__uint128_t)P[0] * P[1], (__uint128_t)P[0] * P[1] * P[2]};
    __uint128_t P_prod = pref_p[3], P_half = P_prod >> 1;
    Int192 M_tot = {0, (uint64_t)P_prod, (int64_t)(uint64_t)(P_prod >> 64)};
    Int192 M_half = {(P_prod & 1) ? (1ULL << 63) : 0ULL, (uint64_t)P_half, (int64_t)(uint64_t)(P_half >> 64)};

    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        uint64_t v0 = ws.Cu64[idx];
        uint64_t v[3];
        for (int i = 0; i < 3; ++i) {
            uint64_t r = pos_mod_i64((int64_t)std::llround(ws.C_crt[i][idx]), P[i]);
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
        __uint128_t H = v[0] + pref_p[1] * v[1] + pref_p[2] * v[2];
        Int192 X = {v0, (uint64_t)H, (int64_t)(uint64_t)(H >> 64)};
        if (ge192_unsigned(X, M_half)) X = sub192(X, M_tot);
        C[idx] = X;
    }
}

// ============================================================================
// 7. WrapFloat-64 vs CRT-5 for int48 -> int106 (pre-allocated!)
// ============================================================================
static void gemm_wrapfloat64(int M, int N, int K, const int64_t* A, const int64_t* B,
                             __int128* C, int nthreads, Workspace& ws) {
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < M * K; ++i) ws.Ad[i] = (double)A[i];
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int i = 0; i < K * N; ++i) ws.Bd[i] = (double)B[i];
    g_set_blas_threads(nthreads);
    call_dgemm(M, N, K, ws.Ad.data(), ws.Bd.data(), ws.Cd.data());
    gemm_u64_avx2(M, N, K, (const uint64_t*)A, (const uint64_t*)B, ws.Cu64.data(), nthreads, ws);
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        __int128 c_tilde = double_to_int128_round(ws.Cd[idx]);
        int64_t delta = (int64_t)(ws.Cu64[idx] - (uint64_t)c_tilde);
        C[idx] = c_tilde + (__int128)delta;
    }
}

static void gemm_fp64_crt_i48(int M, int N, int K, const int64_t* A, const int64_t* B,
                              __int128* C, int nthreads, Workspace& ws) {
    uint64_t P[5] = {4194287ULL, 4194277ULL, 4194271ULL, 4194247ULL, 4194229ULL};
    uint64_t inv[5][5] = {};
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j) inv[i][j] = modinv_u64(P[i], P[j]);
    __uint128_t pref[6]; pref[0] = 1;
    for (int i = 0; i < 5; ++i) pref[i + 1] = pref[i] * P[i];
    __uint128_t M_tot = pref[5], M_half = M_tot >> 1;

    g_set_blas_threads(nthreads);
    for (int t = 0; t < 5; ++t) {
        int64_t p = (int64_t)P[t];
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < M * K; ++i) ws.Ad[i] = (double)balanced_mod(A[i], p);
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < K * N; ++i) ws.Bd[i] = (double)balanced_mod(B[i], p);
        call_dgemm(M, N, K, ws.Ad.data(), ws.Bd.data(), ws.C_crt[t].data());
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t idx = 0; idx < (size_t)M * N; ++idx) {
        uint64_t v[5];
        for (int i = 0; i < 5; ++i) {
            uint64_t x = pos_mod_i64((int64_t)std::llround(ws.C_crt[i][idx]), P[i]);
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
// Exact scalar oracles & timing helper
// ============================================================================
static __int128 exact_dot_i64_128(int K, const int64_t* a_row, const int64_t* B, int N, int j) {
    __int128 s = 0;
    for (int k = 0; k < K; ++k) s += (__int128)a_row[k] * (__int128)B[(size_t)k * N + j];
    return s;
}
static Int192 exact_dot_i60_192(int K, const int64_t* a_row, const int64_t* B, int N, int j) {
    Int192 s = {0, 0, 0};
    for (int k = 0; k < K; ++k) s = add192(s, Int192::from_i128((__int128)a_row[k] * (__int128)B[(size_t)k * N + j]));
    return s;
}

template <typename Fn>
static double bench_ms(Fn&& fn, int warmup = 2, int reps = 7) {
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
        "C:\\Users\\Het\\.gemini\\antigravity\\scratch\\research-vault\\notes\\combine\\2026-12-29-wrapfloat-gemm\\cpu_results_v2.json";
    if (argc >= 2) out_json = argv[1];
    if (!load_openblas(dll_path)) return 1;

    Workspace ws;
    ws.prepare(2048, 16);

    std::cout << std::fixed << std::setprecision(3);
    std::ostringstream js;
    js << "{\n";
    js << "  \"hardware\": \"Intel Core i7-12700K (12C/20T: 8 P-cores + 4 E-cores, AVX2+FMA3)\",\n";
    js << "  \"blas\": \"OpenBLAS 0.3.28 (Haswell AVX2)\",\n";
    js << "  \"workspace_mode\": \"pre-allocated (zero alloc/page-fault noise)\",\n";

    // ========================================================================
    // PHASE 1: Regime A (Exact int32 x int32 -> int74) — Pre-allocated!
    // ========================================================================
    std::cout << "=== PHASE 1: Regime A (Exact int32 x int32 -> int74, pre-allocated) ===\n";
    js << "  \"regime_a_int32\": [\n";
    bool first_ra = true;
    int sizes_a[] = {256, 512, 1024, 2048};
    int threads_a[] = {1, 8, 12};
    for (int nt : threads_a) {
        for (int N : sizes_a) {
            if (nt == 1 && N == 2048) continue;
            AlignedBuf<int32_t> A((size_t)N * N), B((size_t)N * N);
            std::mt19937_64 rng(12345 + N);
            for (size_t i = 0; i < (size_t)N * N; ++i) { A[i] = (int32_t)rng(); B[i] = (int32_t)rng(); }

            AlignedBuf<__int128> C_wf((size_t)N * N), C_wfp((size_t)N * N), C_kar((size_t)N * N),
                C_crt((size_t)N * N), C_hcrt((size_t)N * N), C_nat((size_t)N * N);

            double tc = 0, tf = 0, tu = 0, ts = 0;
            gemm_wrapfloat32_seq(N, N, N, A.data(), B.data(), C_wf.data(), nt, ws, &tc, &tf, &tu, &ts);
            gemm_wrapfloat32_par(N, N, N, A.data(), B.data(), C_wfp.data(), nt, ws);
            gemm_fp64_karatsuba_i32(N, N, N, A.data(), B.data(), C_kar.data(), nt, ws);
            gemm_fp64_crt_i32(N, N, N, A.data(), B.data(), C_crt.data(), nt, ws);
            gemm_hybrid_crt_i32(N, N, N, A.data(), B.data(), C_hcrt.data(), nt, ws);
            gemm_exact_i32_to_i128_avx2(N, N, N, A.data(), B.data(), C_nat.data(), nt, ws);

            size_t err_wf = 0, err_wfp = 0, err_crt = 0, err_hcrt = 0, err_nat = 0, err_ora = 0;
            for (size_t idx = 0; idx < (size_t)N * N; ++idx) {
                __int128 ref = C_kar[idx];
                if (C_wf[idx] != ref) err_wf++;
                if (C_wfp[idx] != ref) err_wfp++;
                if (C_crt[idx] != ref) err_crt++;
                if (C_hcrt[idx] != ref) err_hcrt++;
                if (C_nat[idx] != ref) err_nat++;
            }
            for (int s = 0; s < 128; ++s) {
                int i = (s * 73) % N, j = (s * 137) % N;
                __int128 exact = 0;
                for (int k = 0; k < N; ++k) exact += (__int128)A[(size_t)i * N + k] * (__int128)B[(size_t)k * N + j];
                if (C_kar[(size_t)i * N + j] != exact) err_ora++;
            }

            // Also benchmark Cauchy-Schwarz certificate time & value
            double cert_bound = 0.0;
            double t_cert = bench_ms([&]() { cert_bound = cauchy_schwarz_error_bound(N, N, N, A.data(), B.data(), nt); }, 1, 5);

            int reps = (N >= 2048) ? 3 : 7;
            double t_wf   = bench_ms([&]() { gemm_wrapfloat32_seq(N, N, N, A.data(), B.data(), C_wf.data(), nt, ws, &tc, &tf, &tu, &ts); }, 2, reps);
            double t_wfp  = (nt >= 2) ? bench_ms([&]() { gemm_wrapfloat32_par(N, N, N, A.data(), B.data(), C_wfp.data(), nt, ws); }, 2, reps) : t_wf;
            double t_kar  = bench_ms([&]() { gemm_fp64_karatsuba_i32(N, N, N, A.data(), B.data(), C_kar.data(), nt, ws); }, 2, reps);
            double t_crt  = bench_ms([&]() { gemm_fp64_crt_i32(N, N, N, A.data(), B.data(), C_crt.data(), nt, ws); }, 2, reps);
            double t_hcrt = bench_ms([&]() { gemm_hybrid_crt_i32(N, N, N, A.data(), B.data(), C_hcrt.data(), nt, ws); }, 2, reps);
            double t_nat  = bench_ms([&]() { gemm_exact_i32_to_i128_avx2(N, N, N, A.data(), B.data(), C_nat.data(), nt, ws); }, 2, reps);

            std::cout << "T=" << std::setw(2) << nt << " N=" << std::setw(4) << N
                      << " | WF32_seq=" << t_wf << "ms (c=" << tc << ",f=" << tf << ",u=" << tu << ",s=" << ts << ")"
                      << " | WF32_par=" << t_wfp << "ms"
                      << " | Kar3=" << t_kar << "ms"
                      << " | CRT4=" << t_crt << "ms"
                      << " | HCRT3=" << t_hcrt << "ms"
                      << " | NatAVX2=" << t_nat << "ms"
                      << " | cert=" << t_cert << "ms (bnd/2^31=" << cert_bound / 2147483648.0 << ")"
                      << " | errs=" << err_ora << "/" << err_wf << "/" << err_wfp << "/" << err_crt << "/" << err_hcrt << "/" << err_nat << "\n";

            if (!first_ra) js << ",\n";
            first_ra = false;
            js << "    {\"threads\": " << nt << ", \"N\": " << N
               << ", \"wf32_seq_ms\": " << t_wf
               << ", \"wf32_cast_ms\": " << tc << ", \"wf32_fp64_ms\": " << tf
               << ", \"wf32_u32_ms\": " << tu << ", \"wf32_snap_ms\": " << ts
               << ", \"wf32_par_ms\": " << t_wfp
               << ", \"karatsuba_3dgemm_ms\": " << t_kar
               << ", \"crt_4dgemm_ms\": " << t_crt
               << ", \"hybrid_crt_u32_2dgemm_ms\": " << t_hcrt
               << ", \"native_avx2_i128_ms\": " << t_nat
               << ", \"cert_ms\": " << t_cert << ", \"cert_bound_over_2p31\": " << cert_bound / 2147483648.0
               << ", \"speedup_vs_karatsuba\": " << t_kar / t_wf
               << ", \"speedup_vs_crt\": " << t_crt / t_wf
               << ", \"speedup_vs_hcrt\": " << t_hcrt / t_wf
               << ", \"speedup_vs_native\": " << t_nat / t_wf
               << ", \"total_errors\": " << (err_ora + err_wf + err_wfp + err_crt + err_hcrt + err_nat) << "}";
        }
    }
    js << "\n  ],\n";

    // ========================================================================
    // PHASE 2: Regime B (Exact int60 x int60 -> int130) — Pre-allocated + Batched Native!
    // ========================================================================
    std::cout << "\n=== PHASE 2: Regime B (Exact int60 x int60 -> int130, pre-allocated) ===\n";
    js << "  \"regime_b_int60\": [\n";
    bool first_rb = true;
    int sizes_b[] = {256, 512, 1024};
    int threads_b[] = {1, 8, 12};
    for (int nt : threads_b) {
        for (int N : sizes_b) {
            if (nt == 1 && N == 1024) continue;
            AlignedBuf<int64_t> A((size_t)N * N), B((size_t)N * N);
            std::mt19937_64 rng(99999 + N);
            auto gen60 = [&]() -> int64_t {
                int64_t v = (int64_t)(rng() & ((1ULL << 60) - 1));
                if (v >= (1LL << 59)) v -= (1LL << 60);
                return v;
            };
            for (size_t i = 0; i < (size_t)N * N; ++i) { A[i] = gen60(); B[i] = gen60(); }

            AlignedBuf<Int192> C_wfk((size_t)N * N), C_crt((size_t)N * N),
                C_hcrt((size_t)N * N), C_nat((size_t)N * N);

            gemm_wrapfloat_karatsuba_i60(N, N, N, A.data(), B.data(), C_wfk.data(), nt, ws);
            gemm_fp64_crt_i60(N, N, N, A.data(), B.data(), C_crt.data(), nt, ws);
            gemm_hybrid_crt_u64_i60(N, N, N, A.data(), B.data(), C_hcrt.data(), nt, ws);
            gemm_native_batched_karatsuba_i60(N, N, N, A.data(), B.data(), C_nat.data(), nt, ws);

            size_t err_wfk = 0, err_hcrt = 0, err_nat = 0, err_ora = 0;
            for (size_t idx = 0; idx < (size_t)N * N; ++idx) {
                if (C_wfk[idx] != C_crt[idx]) err_wfk++;
                if (C_hcrt[idx] != C_crt[idx]) err_hcrt++;
                if (C_nat[idx] != C_crt[idx]) err_nat++;
            }
            for (int s = 0; s < 64; ++s) {
                int i = (s * 41) % N, j = (s * 83) % N;
                if (C_crt[(size_t)i * N + j] != exact_dot_i60_192(N, A.data() + (size_t)i * N, B.data(), N, j)) err_ora++;
            }

            int reps = (N >= 1024) ? 5 : 7;
            double t_wfk  = bench_ms([&]() { gemm_wrapfloat_karatsuba_i60(N, N, N, A.data(), B.data(), C_wfk.data(), nt, ws); }, 2, reps);
            double t_crt  = bench_ms([&]() { gemm_fp64_crt_i60(N, N, N, A.data(), B.data(), C_crt.data(), nt, ws); }, 2, reps);
            double t_hcrt = bench_ms([&]() { gemm_hybrid_crt_u64_i60(N, N, N, A.data(), B.data(), C_hcrt.data(), nt, ws); }, 2, reps);
            double t_nat  = bench_ms([&]() { gemm_native_batched_karatsuba_i60(N, N, N, A.data(), B.data(), C_nat.data(), nt, ws); }, 2, reps);

            std::cout << "T=" << std::setw(2) << nt << " N=" << std::setw(4) << N
                      << " | WF_Kar60(3d+3u)=" << t_wfk << "ms"
                      << " | CRT6(6d)=" << t_crt << "ms"
                      << " | HybridCRT(1u64+3d)=" << t_hcrt << "ms"
                      << " | NatBatchKar(3x)=" << t_nat << "ms"
                      << " | errs=" << err_ora << "/" << err_wfk << "/" << err_hcrt << "/" << err_nat << "\n";

            if (!first_rb) js << ",\n";
            first_rb = false;
            js << "    {\"threads\": " << nt << ", \"N\": " << N
               << ", \"wf_karatsuba_60_ms\": " << t_wfk
               << ", \"crt_6dgemm_ms\": " << t_crt
               << ", \"hybrid_crt_u64_3dgemm_ms\": " << t_hcrt
               << ", \"native_batched_karatsuba_ms\": " << t_nat
               << ", \"speedup_wfk_vs_crt6\": " << t_crt / t_wfk
               << ", \"speedup_wfk_vs_hcrt\": " << t_hcrt / t_wfk
               << ", \"speedup_wfk_vs_natbatch\": " << t_nat / t_wfk
               << ", \"total_errors\": " << (err_ora + err_wfk + err_hcrt + err_nat) << "}";
        }
    }
    js << "\n  ],\n";

    // ========================================================================
    // PHASE 3: Regime C (Exact int48 x int48 -> int106): WrapFloat-64 vs CRT-5
    // ========================================================================
    std::cout << "\n=== PHASE 3: Regime C (Exact int48 x int48 -> int106, pre-allocated) ===\n";
    js << "  \"regime_c_int48\": [\n";
    bool first_rc = true;
    for (int nt : {1, 8, 12}) {
        for (int N : {512, 1024}) {
            if (nt == 1 && N == 1024) continue;
            AlignedBuf<int64_t> A((size_t)N * N), B((size_t)N * N);
            std::mt19937_64 rng(7777 + N);
            auto gen48 = [&]() -> int64_t {
                int64_t v = (int64_t)(rng() & ((1ULL << 48) - 1));
                if (v >= (1LL << 47)) v -= (1LL << 48);
                return v;
            };
            for (size_t i = 0; i < (size_t)N * N; ++i) { A[i] = gen48(); B[i] = gen48(); }
            AlignedBuf<__int128> C_wf64((size_t)N * N), C_crt5((size_t)N * N);
            gemm_wrapfloat64(N, N, N, A.data(), B.data(), C_wf64.data(), nt, ws);
            gemm_fp64_crt_i48(N, N, N, A.data(), B.data(), C_crt5.data(), nt, ws);
            size_t err_wf64 = 0, err_ora = 0;
            for (size_t idx = 0; idx < (size_t)N * N; ++idx) if (C_wf64[idx] != C_crt5[idx]) err_wf64++;
            for (int s = 0; s < 64; ++s) {
                int i = (s * 29) % N, j = (s * 61) % N;
                if (C_crt5[(size_t)i * N + j] != exact_dot_i64_128(N, A.data() + (size_t)i * N, B.data(), N, j)) err_ora++;
            }
            double t_wf64 = bench_ms([&]() { gemm_wrapfloat64(N, N, N, A.data(), B.data(), C_wf64.data(), nt, ws); }, 2, 7);
            double t_crt5 = bench_ms([&]() { gemm_fp64_crt_i48(N, N, N, A.data(), B.data(), C_crt5.data(), nt, ws); }, 2, 7);
            std::cout << "T=" << std::setw(2) << nt << " N=" << std::setw(4) << N
                      << " | WF64(1d+1u64)=" << t_wf64 << "ms"
                      << " | CRT5(5d)=" << t_crt5 << "ms"
                      << " | speedup=" << t_crt5 / t_wf64 << "x"
                      << " | errs=" << err_ora << "/" << err_wf64 << "\n";
            if (!first_rc) js << ",\n";
            first_rc = false;
            js << "    {\"threads\": " << nt << ", \"N\": " << N
               << ", \"wf64_ms\": " << t_wf64 << ", \"crt5_ms\": " << t_crt5
               << ", \"speedup\": " << t_crt5 / t_wf64
               << ", \"total_errors\": " << (err_ora + err_wf64) << "}";
        }
    }
    js << "\n  ],\n";

    // ========================================================================
    // PHASE 4: TRUE Coherent-Rounding Adversary + Extended K Break-Point + K-Chunking
    //   Craft A[0,k], B[k,0] so that EVERY sequential FMA rounds strictly UP by ~0.5 ULP!
    //   Also test WrapFloat-32 on OpenBLAS dgemm vs sequential FMA up to K=32768!
    // ========================================================================
    std::cout << "\n=== PHASE 4: True Coherent-Rounding Adversary & K-Sweep (b=32) ===\n";
    js << "  \"adversary_and_k_sweep\": [\n";
    bool first_adv = true;
    g_set_blas_threads(1);

    for (int K : {512, 1024, 2048, 4096, 8192, 16384, 32768}) {
        // Construct true coherent-rounding vector pair (a_k, b_k) in [0, 2^31 - 1]
        // At step k, track running FP64 sum `s`; pick a_k = 2^31 - 1, and choose b_k near 2^31
        // such that (a_k * b_k) mod ulp(s) is just strictly above 0.5 * ulp(s) -> rounds UP!
        AlignedBuf<int64_t> A(K), B(K);
        AlignedBuf<double> Ad(K), Bd(K);
        AlignedBuf<uint32_t> Au(K), Bu(K);

        double s_track = 0.0;
        const int64_t a_val = (1LL << 31) - 1; // 2^31 - 1 (odd!)
        const int64_t b_base = (1LL << 31) - 1;
        __int128 exact_adv = 0;
        uint32_t u32_adv = 0;

        for (int k = 0; k < K; ++k) {
            // Find b_k in [b_base - 256, b_base] that maximizes positive rounding error fma(a,b,s) - (a*b + s)
            int64_t best_b = b_base;
            double best_err = -1e30;
            // Sample 128 candidates near b_base (guaranteed to cover >1 full ULP period since ULP <= 2^25 < 128*2^31)
            for (int d = 0; d < 128; ++d) {
                int64_t cand = b_base - d;
                double prod_hi = std::fma((double)a_val, (double)cand, s_track);
                // Exact residual of this single step: prod_hi - s_track - (a_val * cand)
                __int128 step_exact = double_to_int128_round(s_track) + (__int128)a_val * cand;
                __int128 step_fp = double_to_int128_round(prod_hi);
                double err = (double)(step_fp - step_exact);
                if (err > best_err) { best_err = err; best_b = cand; }
            }
            A[k] = a_val; B[k] = best_b;
            Ad[k] = (double)a_val; Bd[k] = (double)best_b;
            Au[k] = (uint32_t)a_val; Bu[k] = (uint32_t)best_b;
            s_track = std::fma((double)a_val, (double)best_b, s_track);
            exact_adv += (__int128)a_val * best_b;
            u32_adv += Au[k] * Bu[k];
        }

        // Run OpenBLAS dgemm on this 1xK * Kx1 (actually embed in 16xK * Kx16 so OpenBLAS uses full AVX2 microkernel!)
        int M16 = 16, N16 = 16;
        AlignedBuf<double> A16((size_t)M16 * K), B16((size_t)K * N16), C16((size_t)M16 * N16);
        for (int i = 0; i < M16; ++i)
            for (int k = 0; k < K; ++k) A16[(size_t)i * K + k] = Ad[k];
        for (int k = 0; k < K; ++k)
            for (int j = 0; j < N16; ++j) B16[(size_t)k * N16 + j] = Bd[k];
        call_dgemm(M16, N16, K, A16.data(), B16.data(), C16.data());

        // Sequential FMA error vs OpenBLAS dgemm error
        __int128 c_seq = double_to_int128_round(s_track);
        double err_seq = std::fabs((double)(c_seq - exact_adv));
        bool fail_seq = (c_seq + (int32_t)(u32_adv - (uint32_t)c_seq) != exact_adv);

        __int128 c_blas = double_to_int128_round(C16[0]);
        double err_blas = std::fabs((double)(c_blas - exact_adv));
        bool fail_blas = (c_blas + (int32_t)(u32_adv - (uint32_t)c_blas) != exact_adv);

        // K-chunked WrapFloat-32 (chunk size 2048) on the SAME adversarial input!
        __int128 c_chunked = 0;
        for (int k0 = 0; k0 < K; k0 += 2048) {
            int kb = std::min(2048, K - k0);
            double s_blk = 0.0;
            uint32_t u_blk = 0;
            for (int k = k0; k < k0 + kb; ++k) {
                s_blk = std::fma(Ad[k], Bd[k], s_blk);
                u_blk += Au[k] * Bu[k];
            }
            __int128 ct = double_to_int128_round(s_blk);
            c_chunked += ct + (int32_t)(u_blk - (uint32_t)ct);
        }
        bool fail_chunked = (c_chunked != exact_adv);

        // Theoretical Jeannerod-Rump worst-case bound
        double theo_bound = (double)(K - 1) * std::ldexp(1.0, -53) * (double)K * (double)a_val * (double)a_val;

        std::cout << "K=" << std::setw(5) << K
                  << " | seq_fma |e|/2^31=" << std::setw(8) << err_seq / 2147483648.0 << (fail_seq ? " [FAIL]" : " [ok]  ")
                  << " | openblas |e|/2^31=" << std::setw(8) << err_blas / 2147483648.0 << (fail_blas ? " [FAIL]" : " [ok]  ")
                  << " | K-chunk(2048)=" << (fail_chunked ? "[FAIL]" : "[EXACT]")
                  << " | JR_bound/2^31=" << theo_bound / 2147483648.0 << "\n";

        if (!first_adv) js << ",\n";
        first_adv = false;
        js << "    {\"K\": " << K
           << ", \"seq_fma_err_over_2p31\": " << err_seq / 2147483648.0
           << ", \"seq_fma_fail\": " << (fail_seq ? "true" : "false")
           << ", \"openblas_err_over_2p31\": " << err_blas / 2147483648.0
           << ", \"openblas_fail\": " << (fail_blas ? "true" : "false")
           << ", \"k_chunk_2048_fail\": " << (fail_chunked ? "true" : "false")
           << ", \"jr_bound_over_2p31\": " << theo_bound / 2147483648.0 << "}";
    }
    js << "\n  ],\n";

    // ========================================================================
    // PHASE 5: WrapFloat-64 Break-Point Sweep (b in 46..55 at K=1024)
    // ========================================================================
    std::cout << "\n=== PHASE 5: WrapFloat-64 Break-Point Sweep (K=1024) ===\n";
    js << "  \"wf64_breakpoint\": [\n";
    bool first_wf64 = true;
    int M_bp = 32, N_bp = 32, K_bp = 1024;
    for (const char* dist_c : {"random_signed", "all_positive"}) {
        std::string dist(dist_c);
        for (int b : {46, 48, 50, 52, 53, 54, 55}) {
            AlignedBuf<int64_t> A((size_t)M_bp * K_bp), B((size_t)K_bp * N_bp);
            AlignedBuf<double> Ad((size_t)M_bp * K_bp), Bd((size_t)K_bp * N_bp), Cd((size_t)M_bp * N_bp);
            AlignedBuf<uint64_t> Cu((size_t)M_bp * N_bp);
            std::mt19937_64 rng(55555 + b * 100);
            int64_t half_range = (1LL << (b - 1));
            for (int i = 0; i < M_bp * K_bp; ++i) {
                if (dist == "random_signed") A[i] = (int64_t)(rng() % (2ULL * half_range)) - half_range;
                else A[i] = half_range - 1 - (int64_t)(rng() % std::max<int64_t>(1, half_range / 8));
                Ad[i] = (double)A[i];
            }
            for (int i = 0; i < K_bp * N_bp; ++i) {
                if (dist == "random_signed") B[i] = (int64_t)(rng() % (2ULL * half_range)) - half_range;
                else B[i] = half_range - 1 - (int64_t)(rng() % std::max<int64_t>(1, half_range / 8));
                Bd[i] = (double)B[i];
            }
            call_dgemm(M_bp, N_bp, K_bp, Ad.data(), Bd.data(), Cd.data());
            gemm_u64_avx2(M_bp, N_bp, K_bp, (const uint64_t*)A.data(), (const uint64_t*)B.data(), Cu.data(), 1, ws);

            int fails = 0;
            double max_ratio = 0.0;
            const double thresh63 = std::ldexp(1.0, 63);
            for (int i = 0; i < M_bp; ++i) {
                for (int j = 0; j < N_bp; ++j) {
                    size_t idx = (size_t)i * N_bp + j;
                    __int128 exact = exact_dot_i64_128(K_bp, A.data() + (size_t)i * K_bp, B.data(), N_bp, j);
                    __int128 ct = double_to_int128_round(Cd[idx]);
                    int64_t delta = (int64_t)(Cu[idx] - (uint64_t)ct);
                    __int128 wf = ct + (__int128)delta;
                    if (wf != exact) fails++;
                    double r = std::fabs((double)(ct - exact)) / thresh63;
                    if (r > max_ratio) max_ratio = r;
                }
            }
            std::cout << "WF64 dist=" << std::setw(14) << dist << " b=" << b << " K=1024"
                      << " | max|e|/2^63=" << std::setprecision(4) << max_ratio
                      << " | fails=" << fails << "/1024\n" << std::setprecision(3);
            if (!first_wf64) js << ",\n";
            first_wf64 = false;
            js << "    {\"dist\": \"" << dist << "\", \"bits\": " << b << ", \"K\": 1024"
               << ", \"max_err_over_2p63\": " << max_ratio << ", \"wf64_fails\": " << fails << "}";
        }
    }
    js << "\n  ]\n}\n";

    std::ofstream ofs(out_json);
    ofs << js.str();
    ofs.close();
    std::cout << "\nSaved JSON to: " << out_json << "\n";
    return 0;
}
