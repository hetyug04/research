// bench_exact_mips.cpp
// Exact Top-k MIPS Benchmark (N=200,000, D=768, fp32, k=10, B in {1, 8}, 12 threads)
// Baselines: B1 (OpenBLAS sgemv/sgemm), B2 (PCA r in {32,64} + Cauchy-Schwarz), B3 (Int8 asymmetric)
// Proposals: M1 (Two-level Centroid-Residual), M2 (Mixed int8/int4 + fp16 norms), M3 (Tiled SoA Adaptive)
// Hard Oracle: 100.0% exact recall within 1e-4 score tie tolerance against exact fp32 ground truth.

#include <immintrin.h>
#include <omp.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// ============================================================================
// OpenBLAS / LAPACKE dynamic loader (scipy_openblas32)
// ============================================================================
static const int CblasRowMajor = 101;
static const int CblasNoTrans = 111;
static const int CblasTrans = 112;
static const int LAPACK_ROW_MAJOR = 101;

using cblas_sgemm_fn = void (*)(int Order, int TransA, int TransB,
                                int M, int N, int K,
                                float alpha, const float* A, int lda,
                                const float* B, int ldb,
                                float beta, float* C, int ldc);
using cblas_sgemv_fn = void (*)(int Order, int TransA,
                                int M, int N,
                                float alpha, const float* A, int lda,
                                const float* X, int incX,
                                float beta, float* Y, int incY);
using set_threads_fn = void (*)(int);
using lapacke_ssyevd_fn = int (*)(int matrix_layout, char jobz, char uplo,
                                  int n, float* a, int lda, float* w);

static cblas_sgemm_fn g_sgemm = nullptr;
static cblas_sgemv_fn g_sgemv = nullptr;
static set_threads_fn g_set_blas_threads = nullptr;
static lapacke_ssyevd_fn g_ssyevd = nullptr;

static bool load_openblas() {
    const char* candidates[] = {
        "C:\\Users\\Het\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\scipy.libs\\libscipy_openblas-48c358d105077551cc9cc3ba79387ed5.dll",
        "libopenblas.dll"
    };
    HMODULE h = nullptr;
    for (const char* p : candidates) {
        h = LoadLibraryA(p);
        if (h) break;
    }
    if (!h) {
        std::cerr << "Failed to load OpenBLAS DLL\n";
        return false;
    }
    g_sgemm = reinterpret_cast<cblas_sgemm_fn>(reinterpret_cast<void*>(GetProcAddress(h, "scipy_cblas_sgemm")));
    g_sgemv = reinterpret_cast<cblas_sgemv_fn>(reinterpret_cast<void*>(GetProcAddress(h, "scipy_cblas_sgemv")));
    g_set_blas_threads = reinterpret_cast<set_threads_fn>(reinterpret_cast<void*>(GetProcAddress(h, "scipy_openblas_set_num_threads")));
    g_ssyevd = reinterpret_cast<lapacke_ssyevd_fn>(reinterpret_cast<void*>(GetProcAddress(h, "scipy_LAPACKE_ssyevd")));
    if (!g_sgemm) g_sgemm = reinterpret_cast<cblas_sgemm_fn>(reinterpret_cast<void*>(GetProcAddress(h, "cblas_sgemm")));
    if (!g_sgemv) g_sgemv = reinterpret_cast<cblas_sgemv_fn>(reinterpret_cast<void*>(GetProcAddress(h, "cblas_sgemv")));
    if (!g_set_blas_threads) g_set_blas_threads = reinterpret_cast<set_threads_fn>(reinterpret_cast<void*>(GetProcAddress(h, "openblas_set_num_threads")));
    if (!g_ssyevd) g_ssyevd = reinterpret_cast<lapacke_ssyevd_fn>(reinterpret_cast<void*>(GetProcAddress(h, "LAPACKE_ssyevd")));
    return g_sgemm && g_sgemv && g_set_blas_threads && g_ssyevd;
}

// ============================================================================
// Constants & Aligned Buffer
// ============================================================================
static constexpr int N_VEC = 200000;
static constexpr int D_DIM = 768;
static constexpr int TOP_K = 10;
static constexpr int NUM_THREADS = 12;
static constexpr int N_WARMUP = 8;
static constexpr int N_QUERIES = 64;   // 64 queries for B=1, 8 batches of 8 for B=8
static constexpr int BATCH_8 = 8;
static constexpr float TIE_TOL = 1e-4f;

template <typename T>
struct AlignedBuf {
    T* ptr = nullptr;
    size_t cap = 0;
    AlignedBuf() = default;
    explicit AlignedBuf(size_t count) { resize(count); }
    ~AlignedBuf() { if (ptr) _aligned_free(ptr); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), cap(o.cap) { o.ptr = nullptr; o.cap = 0; }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            if (ptr) _aligned_free(ptr);
            ptr = o.ptr; cap = o.cap; o.ptr = nullptr; o.cap = 0;
        }
        return *this;
    }
    void resize(size_t count) {
        if (count > cap || ptr == nullptr) {
            if (ptr) _aligned_free(ptr);
            cap = count;
            size_t bytes = ((count * sizeof(T) + 63) / 64) * 64;
            if (bytes == 0) bytes = 64;
            ptr = static_cast<T*>(_aligned_malloc(bytes, 64));
            std::memset(ptr, 0, bytes);
        }
    }
    T* data() { return ptr; }
    const T* data() const { return ptr; }
    T& operator[](size_t i) { return ptr[i]; }
    const T& operator[](size_t i) const { return ptr[i]; }
    size_t bytes() const { return cap * sizeof(T); }
};

// ============================================================================
// Timing, Stats, and Atomic Float Max
// ============================================================================
static inline double now_ms() {
    static LARGE_INTEGER freq = []() {
        LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f;
    }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
}

static inline void atomic_max_float(std::atomic<uint32_t>& target_bits, float val) {
    uint32_t new_bits;
    std::memcpy(&new_bits, &val, sizeof(float));
    uint32_t cur_bits = target_bits.load(std::memory_order_relaxed);
    while (true) {
        float cur_val;
        std::memcpy(&cur_val, &cur_bits, sizeof(float));
        if (cur_val >= val) break;
        if (target_bits.compare_exchange_weak(cur_bits, new_bits,
                                              std::memory_order_relaxed,
                                              std::memory_order_relaxed)) {
            break;
        }
    }
}

static inline float atomic_load_float(const std::atomic<uint32_t>& bits) {
    uint32_t b = bits.load(std::memory_order_relaxed);
    float v;
    std::memcpy(&v, &b, sizeof(float));
    return v;
}

static inline void atomic_store_float(std::atomic<uint32_t>& bits, float val) {
    uint32_t b;
    std::memcpy(&b, &val, sizeof(float));
    bits.store(b, std::memory_order_relaxed);
}

// ============================================================================
// Top-K Fixed Min-Heap (K=10)
// ============================================================================
struct Candidate {
    float score;
    int32_t id;
};

struct TopKHeap {
    Candidate items[TOP_K];
    int count = 0;
    float min_score = -1e30f;

    inline void clear() {
        count = 0;
        min_score = -1e30f;
    }

    inline void push(int32_t id, float score) {
        if (count < TOP_K) {
            items[count++] = {score, id};
            if (count == TOP_K) {
                std::make_heap(items, items + TOP_K, [](const Candidate& a, const Candidate& b) {
                    return a.score > b.score; // min-heap by score
                });
                min_score = items[0].score;
            }
        } else if (score > items[0].score) {
            items[0] = {score, id};
            // sift down in 10-element min-heap
            int idx = 0;
            while (true) {
                int left = 2 * idx + 1;
                int right = left + 1;
                if (left >= TOP_K) break;
                int smallest = left;
                if (right < TOP_K && items[right].score < items[left].score) {
                    smallest = right;
                }
                if (items[idx].score <= items[smallest].score) break;
                std::swap(items[idx], items[smallest]);
                idx = smallest;
            }
            min_score = items[0].score;
        }
    }

    inline void merge_from(const TopKHeap& other) {
        for (int i = 0; i < other.count; ++i) {
            push(other.items[i].id, other.items[i].score);
        }
    }

    inline std::vector<Candidate> sorted_desc() const {
        std::vector<Candidate> out(items, items + count);
        std::sort(out.begin(), out.end(), [](const Candidate& a, const Candidate& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.id < b.id;
        });
        return out;
    }
};

// ============================================================================
// AVX2 Dot Product Helpers
// ============================================================================
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    __m128 sums = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(sums, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline float dot_fp32_avx2(const float* a, const float* b, int dim) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int j = 0;
    for (; j + 31 < dim; j += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j),      _mm256_loadu_ps(b + j),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8),  _mm256_loadu_ps(b + j + 8),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 16), _mm256_loadu_ps(b + j + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 24), _mm256_loadu_ps(b + j + 24), acc3);
    }
    for (; j + 7 < dim; j += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), acc0);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    float res = hsum256_ps(acc0);
    for (; j < dim; ++j) res += a[j] * b[j];
    return res;
}

static inline float dot_fp32_768(const float* a, const float* b) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (int j = 0; j < D_DIM; j += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j),      _mm256_loadu_ps(b + j),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8),  _mm256_loadu_ps(b + j + 8),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 16), _mm256_loadu_ps(b + j + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 24), _mm256_loadu_ps(b + j + 24), acc3);
    }
    return hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
}

static inline float dot_fp32_32(const float* a, const float* b) {
    __m256 acc0 = _mm256_mul_ps(_mm256_loadu_ps(a),      _mm256_loadu_ps(b));
    __m256 acc1 = _mm256_mul_ps(_mm256_loadu_ps(a + 8),  _mm256_loadu_ps(b + 8));
    __m256 acc2 = _mm256_mul_ps(_mm256_loadu_ps(a + 16), _mm256_loadu_ps(b + 16));
    __m256 acc3 = _mm256_mul_ps(_mm256_loadu_ps(a + 24), _mm256_loadu_ps(b + 24));
    return hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
}

static inline float dot_fp32_64(const float* a, const float* b) {
    __m256 acc0 = _mm256_mul_ps(_mm256_loadu_ps(a),      _mm256_loadu_ps(b));
    __m256 acc1 = _mm256_mul_ps(_mm256_loadu_ps(a + 8),  _mm256_loadu_ps(b + 8));
    __m256 acc2 = _mm256_mul_ps(_mm256_loadu_ps(a + 16), _mm256_loadu_ps(b + 16));
    __m256 acc3 = _mm256_mul_ps(_mm256_loadu_ps(a + 24), _mm256_loadu_ps(b + 24));
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 32), _mm256_loadu_ps(b + 32), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 40), _mm256_loadu_ps(b + 40), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 48), _mm256_loadu_ps(b + 48), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 56), _mm256_loadu_ps(b + 56), acc3);
    return hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
}

static inline uint16_t float_to_fp16_up(float v) {
    if (v <= 0.0f) return 0;
    uint16_t h = _cvtss_sh(v, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
    float back = _cvtsh_ss(h);
    if (back < v && h < 0x7bff) {
        h += 1;
    }
    return h;
}

// ============================================================================
// Synthetic Dataset + Exact PCA + Ground Truth
// ============================================================================
struct Dataset {
    double alpha = 0.0;
    AlignedBuf<float> X;           // N x D row-major
    AlignedBuf<float> Q_warmup;    // N_WARMUP x D
    AlignedBuf<float> Q_test;      // N_QUERIES x D
    AlignedBuf<float> U_T;         // D x D (row j is j-th principal eigenvector, descending lambda)
    AlignedBuf<float> X_rot;       // N x D rotated X' = X * U
    AlignedBuf<float> pca_sigmas;  // D sqrt(lambda_j)
    std::vector<std::vector<Candidate>> gt_test; // ground truth top-10 for Q_test
    std::vector<float> gt_tau;                   // 10th exact score for Q_test
};

static Dataset generate_dataset(double alpha, uint64_t seed) {
    Dataset ds;
    ds.alpha = alpha;
    ds.X.resize((size_t)N_VEC * D_DIM);
    ds.Q_warmup.resize((size_t)N_WARMUP * D_DIM);
    ds.Q_test.resize((size_t)N_QUERIES * D_DIM);
    ds.U_T.resize((size_t)D_DIM * D_DIM);
    ds.X_rot.resize((size_t)N_VEC * D_DIM);
    ds.pca_sigmas.resize(D_DIM);

    // 1. Random orthogonal matrix R0 (D x D) via modified Gram-Schmidt in double
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> R0_d((size_t)D_DIM * D_DIM);
    for (size_t i = 0; i < R0_d.size(); ++i) R0_d[i] = nd(rng);
    for (int i = 0; i < D_DIM; ++i) {
        double* row_i = &R0_d[(size_t)i * D_DIM];
        for (int k = 0; k < i; ++k) {
            const double* row_k = &R0_d[(size_t)k * D_DIM];
            double dot = 0.0;
            for (int j = 0; j < D_DIM; ++j) dot += row_i[j] * row_k[j];
            for (int j = 0; j < D_DIM; ++j) row_i[j] -= dot * row_k[j];
        }
        double norm = 0.0;
        for (int j = 0; j < D_DIM; ++j) norm += row_i[j] * row_i[j];
        double inv = 1.0 / std::sqrt(norm);
        for (int j = 0; j < D_DIM; ++j) row_i[j] *= inv;
    }
    AlignedBuf<float> R0((size_t)D_DIM * D_DIM);
    for (size_t i = 0; i < R0_d.size(); ++i) R0[i] = (float)R0_d[i];

    // 2. Spectrum sigmas: lambda_j = (j+1)^(-alpha), sigma_j = (j+1)^(-alpha/2)
    std::vector<float> sig(D_DIM);
    for (int j = 0; j < D_DIM; ++j) {
        sig[j] = (float)std::pow((double)(j + 1), -0.5 * alpha);
    }

    // 3. Generate Z and rotate by R0
    AlignedBuf<float> Z((size_t)N_VEC * D_DIM);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        std::mt19937_64 trng(seed + 1000ULL + (uint64_t)tid * 1315423911ULL);
        std::normal_distribution<float> fnd(0.0f, 1.0f);
        #pragma omp for schedule(static)
        for (int i = 0; i < N_VEC; ++i) {
            float* row = Z.data() + (size_t)i * D_DIM;
            for (int j = 0; j < D_DIM; ++j) {
                row[j] = fnd(trng) * sig[j];
            }
        }
    }
    g_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
            N_VEC, D_DIM, D_DIM, 1.0f, Z.data(), D_DIM, R0.data(), D_DIM, 0.0f, ds.X.data(), D_DIM);

    // Queries
    auto fill_queries = [&](AlignedBuf<float>& Q_out, int nq, uint64_t qseed) {
        AlignedBuf<float> Zq((size_t)nq * D_DIM);
        std::mt19937_64 qrng(qseed);
        std::normal_distribution<float> fnd(0.0f, 1.0f);
        for (int i = 0; i < nq; ++i) {
            for (int j = 0; j < D_DIM; ++j) {
                Zq[(size_t)i * D_DIM + j] = fnd(qrng) * sig[j];
            }
        }
        g_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                nq, D_DIM, D_DIM, 1.0f, Zq.data(), D_DIM, R0.data(), D_DIM, 0.0f, Q_out.data(), D_DIM);
    };
    fill_queries(ds.Q_warmup, N_WARMUP, seed + 55555ULL);
    fill_queries(ds.Q_test, N_QUERIES, seed + 99999ULL);

    // 4. Exact PCA on X: C = (1/N) X^T X, eigendecompose via LAPACKE_ssyevd
    AlignedBuf<float> Cov((size_t)D_DIM * D_DIM);
    g_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
            D_DIM, D_DIM, N_VEC, 1.0f / (float)N_VEC, ds.X.data(), D_DIM, ds.X.data(), D_DIM,
            0.0f, Cov.data(), D_DIM);
    std::vector<float> evals(D_DIM, 0.0f);
    int info = g_ssyevd(LAPACK_ROW_MAJOR, 'V', 'U', D_DIM, Cov.data(), D_DIM, evals.data());
    if (info != 0) {
        std::cerr << "LAPACKE_ssyevd failed with info=" << info << "\n";
        std::exit(1);
    }
    // Cov currently has eigenvectors as columns (ascending evals).
    // Store U_T where row j is eigenvector (D_DIM - 1 - j) (descending evals).
    for (int j = 0; j < D_DIM; ++j) {
        int src_col = D_DIM - 1 - j;
        float ev = std::max(0.0f, evals[src_col]);
        ds.pca_sigmas[j] = std::sqrt(ev);
        for (int d = 0; d < D_DIM; ++d) {
            ds.U_T[(size_t)j * D_DIM + d] = Cov[(size_t)d * D_DIM + src_col];
        }
    }

    // X_rot = X * U_T^T
    g_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
            N_VEC, D_DIM, D_DIM, 1.0f, ds.X.data(), D_DIM, ds.U_T.data(), D_DIM,
            0.0f, ds.X_rot.data(), D_DIM);

    // 5. Compute exact fp32 ground truth top-10 on Q_test using dot_fp32_768
    ds.gt_test.resize(N_QUERIES);
    ds.gt_tau.resize(N_QUERIES);
    for (int q_idx = 0; q_idx < N_QUERIES; ++q_idx) {
        const float* q = ds.Q_test.data() + (size_t)q_idx * D_DIM;
        TopKHeap thr_heaps[NUM_THREADS];
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            TopKHeap& h = thr_heaps[tid];
            #pragma omp for schedule(static)
            for (int i = 0; i < N_VEC; ++i) {
                float s = dot_fp32_768(q, ds.X.data() + (size_t)i * D_DIM);
                h.push(i, s);
            }
        }
        TopKHeap merged;
        for (int t = 0; t < NUM_THREADS; ++t) merged.merge_from(thr_heaps[t]);
        ds.gt_test[q_idx] = merged.sorted_desc();
        ds.gt_tau[q_idx] = ds.gt_test[q_idx].back().score;
    }

    return ds;
}

// ============================================================================
// Verification & Stats Helpers
// ============================================================================
struct RunResult {
    std::string method;
    int batch_size = 1;
    double median_ms = 0.0;
    double p95_ms = 0.0;
    double rerank_pct = 100.0;
    double prune_pct = 0.0;
    double extra_metric = 0.0; // cluster_skip_pct for M1, avg_cols for M3
    std::string extra_name;
    double index_mem_mb = 0.0;
    double total_mem_mb = 0.0;
    int non_empty_clusters = 0;
    double build_ms = 0.0;
    double recall_pct = 0.0;
    float max_score_err = 0.0f;
    bool valid = true;
};

static void verify_results(const Dataset& ds,
                           const std::vector<std::vector<Candidate>>& preds,
                           double& out_recall_pct,
                           float& out_max_score_err,
                           bool& out_valid) {
    int total_hits = 0;
    int total_expected = N_QUERIES * TOP_K;
    float max_err = 0.0f;
    bool ok = true;

    for (int q_idx = 0; q_idx < N_QUERIES; ++q_idx) {
        const float* q = ds.Q_test.data() + (size_t)q_idx * D_DIM;
        const auto& gt = ds.gt_test[q_idx];
        const auto& pr = preds[q_idx];
        if ((int)pr.size() != TOP_K) {
            ok = false;
            continue;
        }
        // Check distinctness and valid bounds
        std::vector<int32_t> ids(TOP_K);
        std::vector<float> exact_scores(TOP_K);
        for (int r = 0; r < TOP_K; ++r) {
            ids[r] = pr[r].id;
            if (ids[r] < 0 || ids[r] >= N_VEC) {
                ok = false;
                exact_scores[r] = -1e30f;
            } else {
                exact_scores[r] = dot_fp32_768(q, ds.X.data() + (size_t)ids[r] * D_DIM);
            }
        }
        std::sort(ids.begin(), ids.end());
        for (int r = 1; r < TOP_K; ++r) {
            if (ids[r] == ids[r - 1]) ok = false;
        }
        std::sort(exact_scores.begin(), exact_scores.end(), std::greater<float>());

        float tau = ds.gt_tau[q_idx];
        for (int r = 0; r < TOP_K; ++r) {
            float diff = std::abs(exact_scores[r] - gt[r].score);
            if (diff > max_err) max_err = diff;
            if (exact_scores[r] >= tau - TIE_TOL && diff <= TIE_TOL) {
                total_hits++;
            } else {
                ok = false;
            }
        }
    }
    out_recall_pct = 100.0 * (double)total_hits / (double)total_expected;
    out_max_score_err = max_err;
    out_valid = ok && (total_hits == total_expected);
}

static void compute_latency_stats(std::vector<double> times_ms, double& med, double& p95) {
    std::sort(times_ms.begin(), times_ms.end());
    size_t n = times_ms.size();
    med = (n % 2 == 1) ? times_ms[n / 2] : 0.5 * (times_ms[n / 2 - 1] + times_ms[n / 2]);
    size_t p95_idx = (size_t)std::ceil(0.95 * (double)n) - 1;
    if (p95_idx >= n) p95_idx = n - 1;
    p95 = times_ms[p95_idx];
}

// ============================================================================
// B1: Multi-threaded OpenBLAS sgemv / sgemm + exact top-10
// ============================================================================
struct B1Engine {
    const float* X = nullptr;
    AlignedBuf<float> scores;

    void init(const Dataset& ds) {
        X = ds.X.data();
        scores.resize((size_t)BATCH_8 * N_VEC);
    }

    std::vector<Candidate> query_one(const float* q) {
        g_sgemv(CblasRowMajor, CblasNoTrans, N_VEC, D_DIM,
                1.0f, X, D_DIM, q, 1, 0.0f, scores.data(), 1);
        TopKHeap thr_heaps[NUM_THREADS];
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            TopKHeap& h = thr_heaps[tid];
            #pragma omp for schedule(static)
            for (int i = 0; i < N_VEC; ++i) {
                h.push(i, scores[i]);
            }
        }
        TopKHeap merged;
        for (int t = 0; t < NUM_THREADS; ++t) merged.merge_from(thr_heaps[t]);
        return merged.sorted_desc();
    }

    std::vector<std::vector<Candidate>> query_batch8(const float* Q) {
        g_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                BATCH_8, N_VEC, D_DIM, 1.0f, Q, D_DIM, X, D_DIM, 0.0f, scores.data(), N_VEC);
        std::vector<std::vector<Candidate>> out(BATCH_8);
        #pragma omp parallel for schedule(static)
        for (int b = 0; b < BATCH_8; ++b) {
            const float* row = scores.data() + (size_t)b * N_VEC;
            TopKHeap h;
            for (int i = 0; i < N_VEC; ++i) {
                h.push(i, row[i]);
            }
            out[b] = h.sorted_desc();
        }
        return out;
    }
};

// ============================================================================
// B2: Rotated-PCA prefix (r in {32, 64}) + Cauchy-Schwarz exact early exit
// ============================================================================
struct B2Engine {
    int r = 64;
    const float* X = nullptr;
    const float* U_T = nullptr;
    AlignedBuf<float> X_P;       // N x r
    AlignedBuf<float> tail_norm; // N
    AlignedBuf<float> x_norm;    // N
    int non_empty_clusters = 0;
    double build_ms = 0.0;

    void init(const Dataset& ds, int prefix_r) {
        double t0 = now_ms();
        r = prefix_r;
        X = ds.X.data();
        U_T = ds.U_T.data();
        X_P.resize((size_t)N_VEC * r);
        tail_norm.resize(N_VEC);
        x_norm.resize(N_VEC);

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N_VEC; ++i) {
            const float* xr = ds.X_rot.data() + (size_t)i * D_DIM;
            float* xp = X_P.data() + (size_t)i * r;
            std::memcpy(xp, xr, (size_t)r * sizeof(float));
            double p_sq = 0.0, tail_sq = 0.0;
            for (int j = 0; j < r; ++j) p_sq += (double)xr[j] * (double)xr[j];
            for (int j = r; j < D_DIM; ++j) tail_sq += (double)xr[j] * (double)xr[j];
            double tot_sq = p_sq + tail_sq;
            tail_norm[i] = (float)(std::sqrt(tail_sq) * (1.0 + 1e-5) + 1e-6);
            x_norm[i] = (float)(std::sqrt(tot_sq) * (1.0 + 1e-5) + 1e-6);
        }
        build_ms = now_ms() - t0;
    }

    double index_mem_mb() const {
        return (double)(X_P.bytes() + tail_norm.bytes() + x_norm.bytes()) / (1024.0 * 1024.0);
    }

    std::vector<Candidate> query_one(const float* q, uint64_t& reranks) {
        alignas(64) float q_P[64];
        g_sgemv(CblasRowMajor, CblasNoTrans, r, D_DIM, 1.0f, U_T, D_DIM, q, 1, 0.0f, q_P, 1);

        double q_sq = 0.0, qp_sq = 0.0;
        for (int j = 0; j < D_DIM; ++j) q_sq += (double)q[j] * (double)q[j];
        for (int j = 0; j < r; ++j) qp_sq += (double)q_P[j] * (double)q_P[j];
        float q_norm = (float)std::sqrt(q_sq);
        float q_perp_norm = (float)std::sqrt(std::max(0.0, q_sq - qp_sq) + 1e-5 * q_sq);
        float eps_q = 2e-4f * q_norm;

        // Seed global_tau quickly using 64 strided vectors
        TopKHeap seed_heap;
        int stride = N_VEC / 64;
        for (int s = 0; s < 64; ++s) {
            int idx = s * stride;
            seed_heap.push(idx, dot_fp32_768(q, X + (size_t)idx * D_DIM));
        }
        reranks = 64;
        std::atomic<uint32_t> global_tau_bits;
        atomic_store_float(global_tau_bits, seed_heap.min_score);

        TopKHeap thr_heaps[NUM_THREADS];
        std::atomic<uint64_t> total_reranks{0};

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            TopKHeap& h = thr_heaps[tid];
            uint64_t loc_reranks = 0;
            float loc_tau = atomic_load_float(global_tau_bits);

            #pragma omp for schedule(dynamic, 1024) nowait
            for (int i = 0; i < N_VEC; ++i) {
                if ((i & 63) == 0) {
                    float g = atomic_load_float(global_tau_bits);
                    if (g > loc_tau) loc_tau = g;
                }
                const float* xp = X_P.data() + (size_t)i * r;
                float dp = (r == 32) ? dot_fp32_32(q_P, xp) : dot_fp32_64(q_P, xp);
                float ub = dp + q_perp_norm * tail_norm[i] + eps_q * x_norm[i] + 1e-5f;
                if (ub >= loc_tau) {
                    float exact = dot_fp32_768(q, X + (size_t)i * D_DIM);
                    loc_reranks++;
                    if (exact > loc_tau || h.count < TOP_K) {
                        h.push(i, exact);
                        if (h.min_score > loc_tau) {
                            loc_tau = h.min_score;
                            atomic_max_float(global_tau_bits, loc_tau);
                        }
                    }
                }
            }
            total_reranks.fetch_add(loc_reranks, std::memory_order_relaxed);
        }
        reranks += total_reranks.load();
        TopKHeap merged = seed_heap;
        // Note: seed_heap IDs may also be found by threads; dedup on merge!
        // Simple clean dedup merge:
        std::vector<Candidate> all;
        all.reserve(TOP_K * (NUM_THREADS + 1));
        for (int i = 0; i < seed_heap.count; ++i) all.push_back(seed_heap.items[i]);
        for (int t = 0; t < NUM_THREADS; ++t) {
            for (int i = 0; i < thr_heaps[t].count; ++i) all.push_back(thr_heaps[t].items[i]);
        }
        std::sort(all.begin(), all.end(), [](const Candidate& a, const Candidate& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.id < b.id;
        });
        std::vector<Candidate> res;
        res.reserve(TOP_K);
        for (const auto& c : all) {
            bool dup = false;
            for (const auto& e : res) if (e.id == c.id) { dup = true; break; }
            if (!dup) {
                res.push_back(c);
                if ((int)res.size() == TOP_K) break;
            }
        }
        return res;
    }

    std::vector<std::vector<Candidate>> query_batch8(const float* Q, uint64_t& reranks) {
        alignas(64) float Q_P[BATCH_8 * 64];
        g_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                BATCH_8, r, D_DIM, 1.0f, Q, D_DIM, U_T, D_DIM, 0.0f, Q_P, r);

        float q_norm[BATCH_8], q_perp_norm[BATCH_8], eps_q[BATCH_8];
        std::atomic<uint32_t> global_tau_bits[BATCH_8];
        TopKHeap seed_heaps[BATCH_8];

        int stride = N_VEC / 64;
        for (int b = 0; b < BATCH_8; ++b) {
            const float* q = Q + (size_t)b * D_DIM;
            const float* qp = Q_P + (size_t)b * r;
            double q_sq = 0.0, qp_sq = 0.0;
            for (int j = 0; j < D_DIM; ++j) q_sq += (double)q[j] * (double)q[j];
            for (int j = 0; j < r; ++j) qp_sq += (double)qp[j] * (double)qp[j];
            q_norm[b] = (float)std::sqrt(q_sq);
            q_perp_norm[b] = (float)std::sqrt(std::max(0.0, q_sq - qp_sq) + 1e-5 * q_sq);
            eps_q[b] = 2e-4f * q_norm[b];
            for (int s = 0; s < 64; ++s) {
                int idx = s * stride;
                seed_heaps[b].push(idx, dot_fp32_768(q, X + (size_t)idx * D_DIM));
            }
            atomic_store_float(global_tau_bits[b], seed_heaps[b].min_score);
        }
        reranks = BATCH_8 * 64;

        TopKHeap thr_heaps[NUM_THREADS][BATCH_8];
        std::atomic<uint64_t> total_reranks{0};

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            uint64_t loc_reranks = 0;
            float loc_tau[BATCH_8];
            for (int b = 0; b < BATCH_8; ++b) loc_tau[b] = atomic_load_float(global_tau_bits[b]);

            #pragma omp for schedule(dynamic, 1024) nowait
            for (int i = 0; i < N_VEC; ++i) {
                if ((i & 63) == 0) {
                    for (int b = 0; b < BATCH_8; ++b) {
                        float g = atomic_load_float(global_tau_bits[b]);
                        if (g > loc_tau[b]) loc_tau[b] = g;
                    }
                }
                const float* xp = X_P.data() + (size_t)i * r;
                // Compute 8 prefix dots while xp is in L1
                __m256 acc[BATCH_8];
                for (int b = 0; b < BATCH_8; ++b) acc[b] = _mm256_setzero_ps();
                for (int j = 0; j < r; j += 8) {
                    __m256 xv = _mm256_loadu_ps(xp + j);
                    for (int b = 0; b < BATCH_8; ++b) {
                        acc[b] = _mm256_fmadd_ps(_mm256_loadu_ps(Q_P + b * r + j), xv, acc[b]);
                    }
                }
                float tn = tail_norm[i];
                float xn = x_norm[i];
                for (int b = 0; b < BATCH_8; ++b) {
                    float dp = hsum256_ps(acc[b]);
                    float ub = dp + q_perp_norm[b] * tn + eps_q[b] * xn + 1e-5f;
                    if (ub >= loc_tau[b]) {
                        float exact = dot_fp32_768(Q + (size_t)b * D_DIM, X + (size_t)i * D_DIM);
                        loc_reranks++;
                        if (exact > loc_tau[b] || thr_heaps[tid][b].count < TOP_K) {
                            thr_heaps[tid][b].push(i, exact);
                            if (thr_heaps[tid][b].min_score > loc_tau[b]) {
                                loc_tau[b] = thr_heaps[tid][b].min_score;
                                atomic_max_float(global_tau_bits[b], loc_tau[b]);
                            }
                        }
                    }
                }
            }
            total_reranks.fetch_add(loc_reranks, std::memory_order_relaxed);
        }
        reranks += total_reranks.load();
        std::vector<std::vector<Candidate>> out(BATCH_8);
        for (int b = 0; b < BATCH_8; ++b) {
            std::vector<Candidate> all;
            for (int i = 0; i < seed_heaps[b].count; ++i) all.push_back(seed_heaps[b].items[i]);
            for (int t = 0; t < NUM_THREADS; ++t) {
                for (int i = 0; i < thr_heaps[t][b].count; ++i) all.push_back(thr_heaps[t][b].items[i]);
            }
            std::sort(all.begin(), all.end(), [](const Candidate& a, const Candidate& c) {
                if (a.score != c.score) return a.score > c.score;
                return a.id < c.id;
            });
            for (const auto& c : all) {
                bool dup = false;
                for (const auto& e : out[b]) if (e.id == c.id) { dup = true; break; }
                if (!dup) {
                    out[b].push_back(c);
                    if ((int)out[b].size() == TOP_K) break;
                }
            }
        }
        return out;
    }
};

// ============================================================================
// B3: Int8 asymmetric quantized upper-bound exact filter + exact fp32 rerank
// ============================================================================
struct B3Meta {
    float x_min;
    float scale;
    float err_norm;
    float c_norm;
    float x_norm;
};

struct B3Engine {
    const float* X = nullptr;
    AlignedBuf<uint8_t> codes; // N * D_DIM
    AlignedBuf<B3Meta> meta;   // N
    int non_empty_clusters = 0;
    double build_ms = 0.0;

    void init(const Dataset& ds) {
        double t0 = now_ms();
        X = ds.X.data();
        codes.resize((size_t)N_VEC * D_DIM);
        meta.resize(N_VEC);

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N_VEC; ++i) {
            const float* x = X + (size_t)i * D_DIM;
            uint8_t* c = codes.data() + (size_t)i * D_DIM;
            float mn = x[0], mx = x[0];
            for (int j = 1; j < D_DIM; ++j) {
                if (x[j] < mn) mn = x[j];
                if (x[j] > mx) mx = x[j];
            }
            float sc = (mx - mn) / 255.0f;
            float inv_sc = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
            double err_sq = 0.0, c_sq = 0.0, x_sq = 0.0;
            for (int j = 0; j < D_DIM; ++j) {
                int qv = (inv_sc > 0.0f) ? (int)std::lrint((x[j] - mn) * inv_sc) : 0;
                if (qv < 0) qv = 0;
                if (qv > 255) qv = 255;
                c[j] = (uint8_t)qv;
                double recon = (double)mn + (double)sc * (double)qv;
                double d = (double)x[j] - recon;
                err_sq += d * d;
                c_sq += (double)qv * (double)qv;
                x_sq += (double)x[j] * (double)x[j];
            }
            meta[i].x_min = mn;
            meta[i].scale = sc;
            meta[i].err_norm = (float)(std::sqrt(err_sq) * (1.0 + 1e-5) + 1e-6);
            meta[i].c_norm = (float)(std::sqrt(c_sq) * (1.0 + 1e-5) + 1e-6);
            meta[i].x_norm = (float)(std::sqrt(x_sq) * (1.0 + 1e-5) + 1e-6);
        }
        build_ms = now_ms() - t0;
    }

    double index_mem_mb() const {
        return (double)(codes.bytes() + meta.bytes()) / (1024.0 * 1024.0);
    }

    static inline int32_t dot_u8_i8_768(const uint8_t* u, const int8_t* s) {
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        for (int j = 0; j < D_DIM; j += 32) {
            __m128i u0 = _mm_loadu_si128((const __m128i*)(u + j));
            __m128i s0 = _mm_loadu_si128((const __m128i*)(s + j));
            __m128i u1 = _mm_loadu_si128((const __m128i*)(u + j + 16));
            __m128i s1 = _mm_loadu_si128((const __m128i*)(s + j + 16));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_cvtepu8_epi16(u0), _mm256_cvtepi8_epi16(s0)));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_cvtepu8_epi16(u1), _mm256_cvtepi8_epi16(s1)));
        }
        acc0 = _mm256_add_epi32(acc0, acc1);
        __m128i lo = _mm256_castsi256_si128(acc0);
        __m128i hi = _mm256_extracti128_si256(acc0, 1);
        __m128i sum = _mm_add_epi32(lo, hi);
        sum = _mm_hadd_epi32(sum, sum);
        sum = _mm_hadd_epi32(sum, sum);
        return _mm_cvtsi128_si32(sum);
    }

    static inline void quantize_query(const float* q, int8_t* qt,
                                      float& s_q, float& sum_q, float& dq_norm, float& q_norm) {
        float max_abs = 0.0f;
        double sq = 0.0, qsum = 0.0;
        for (int j = 0; j < D_DIM; ++j) {
            float a = std::abs(q[j]);
            if (a > max_abs) max_abs = a;
            sq += (double)q[j] * (double)q[j];
            qsum += (double)q[j];
        }
        s_q = max_abs / 127.0f;
        float inv_sq = (s_q > 1e-12f) ? (1.0f / s_q) : 0.0f;
        double dq_sq = 0.0;
        for (int j = 0; j < D_DIM; ++j) {
            int v = (inv_sq > 0.0f) ? (int)std::lrint(q[j] * inv_sq) : 0;
            if (v < -127) v = -127;
            if (v > 127) v = 127;
            qt[j] = (int8_t)v;
            double d = (double)q[j] - (double)s_q * (double)v;
            dq_sq += d * d;
        }
        sum_q = (float)qsum;
        dq_norm = (float)(std::sqrt(dq_sq) * (1.0 + 1e-5) + 1e-6);
        q_norm = (float)std::sqrt(sq);
    }

    std::vector<Candidate> query_one(const float* q, uint64_t& reranks) {
        alignas(64) int8_t qt[D_DIM];
        float s_q, sum_q, dq_norm, q_norm;
        quantize_query(q, qt, s_q, sum_q, dq_norm, q_norm);
        float eps_q = 2e-4f * q_norm;

        TopKHeap seed_heap;
        int stride = N_VEC / 64;
        for (int s = 0; s < 64; ++s) {
            int idx = s * stride;
            seed_heap.push(idx, dot_fp32_768(q, X + (size_t)idx * D_DIM));
        }
        reranks = 64;
        std::atomic<uint32_t> global_tau_bits;
        atomic_store_float(global_tau_bits, seed_heap.min_score);

        TopKHeap thr_heaps[NUM_THREADS];
        std::atomic<uint64_t> total_reranks{0};

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            TopKHeap& h = thr_heaps[tid];
            uint64_t loc_reranks = 0;
            float loc_tau = atomic_load_float(global_tau_bits);

            #pragma omp for schedule(dynamic, 1024) nowait
            for (int i = 0; i < N_VEC; ++i) {
                if ((i & 63) == 0) {
                    float g = atomic_load_float(global_tau_bits);
                    if (g > loc_tau) loc_tau = g;
                }
                int32_t di = dot_u8_i8_768(codes.data() + (size_t)i * D_DIM, qt);
                const B3Meta& m = meta[i];
                float ub = m.x_min * sum_q + (m.scale * s_q) * (float)di
                         + m.scale * dq_norm * m.c_norm
                         + q_norm * m.err_norm + eps_q * m.x_norm + 1e-5f;
                if (ub >= loc_tau) {
                    float exact = dot_fp32_768(q, X + (size_t)i * D_DIM);
                    loc_reranks++;
                    if (exact > loc_tau || h.count < TOP_K) {
                        h.push(i, exact);
                        if (h.min_score > loc_tau) {
                            loc_tau = h.min_score;
                            atomic_max_float(global_tau_bits, loc_tau);
                        }
                    }
                }
            }
            total_reranks.fetch_add(loc_reranks, std::memory_order_relaxed);
        }
        reranks += total_reranks.load();
        std::vector<Candidate> all;
        for (int i = 0; i < seed_heap.count; ++i) all.push_back(seed_heap.items[i]);
        for (int t = 0; t < NUM_THREADS; ++t) {
            for (int i = 0; i < thr_heaps[t].count; ++i) all.push_back(thr_heaps[t].items[i]);
        }
        std::sort(all.begin(), all.end(), [](const Candidate& a, const Candidate& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.id < b.id;
        });
        std::vector<Candidate> res;
        for (const auto& c : all) {
            bool dup = false;
            for (const auto& e : res) if (e.id == c.id) { dup = true; break; }
            if (!dup) {
                res.push_back(c);
                if ((int)res.size() == TOP_K) break;
            }
        }
        return res;
    }

    std::vector<std::vector<Candidate>> query_batch8(const float* Q, uint64_t& reranks) {
        alignas(64) int8_t qt[BATCH_8][D_DIM];
        float s_q[BATCH_8], sum_q[BATCH_8], dq_norm[BATCH_8], q_norm[BATCH_8], eps_q[BATCH_8];
        std::atomic<uint32_t> global_tau_bits[BATCH_8];
        TopKHeap seed_heaps[BATCH_8];
        int stride = N_VEC / 64;

        for (int b = 0; b < BATCH_8; ++b) {
            const float* q = Q + (size_t)b * D_DIM;
            quantize_query(q, qt[b], s_q[b], sum_q[b], dq_norm[b], q_norm[b]);
            eps_q[b] = 2e-4f * q_norm[b];
            for (int s = 0; s < 64; ++s) {
                int idx = s * stride;
                seed_heaps[b].push(idx, dot_fp32_768(q, X + (size_t)idx * D_DIM));
            }
            atomic_store_float(global_tau_bits[b], seed_heaps[b].min_score);
        }
        reranks = BATCH_8 * 64;

        TopKHeap thr_heaps[NUM_THREADS][BATCH_8];
        std::atomic<uint64_t> total_reranks{0};

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            uint64_t loc_reranks = 0;
            float loc_tau[BATCH_8];
            for (int b = 0; b < BATCH_8; ++b) loc_tau[b] = atomic_load_float(global_tau_bits[b]);

            #pragma omp for schedule(dynamic, 1024) nowait
            for (int i = 0; i < N_VEC; ++i) {
                if ((i & 63) == 0) {
                    for (int b = 0; b < BATCH_8; ++b) {
                        float g = atomic_load_float(global_tau_bits[b]);
                        if (g > loc_tau[b]) loc_tau[b] = g;
                    }
                }
                const uint8_t* u = codes.data() + (size_t)i * D_DIM;
                __m256i acc[BATCH_8];
                for (int b = 0; b < BATCH_8; ++b) acc[b] = _mm256_setzero_si256();
                for (int j = 0; j < D_DIM; j += 16) {
                    __m256i uv = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(u + j)));
                    for (int b = 0; b < BATCH_8; ++b) {
                        __m256i sv = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(qt[b] + j)));
                        acc[b] = _mm256_add_epi32(acc[b], _mm256_madd_epi16(uv, sv));
                    }
                }
                const B3Meta& m = meta[i];
                for (int b = 0; b < BATCH_8; ++b) {
                    __m128i lo = _mm256_castsi256_si128(acc[b]);
                    __m128i hi = _mm256_extracti128_si256(acc[b], 1);
                    __m128i sum = _mm_add_epi32(lo, hi);
                    sum = _mm_hadd_epi32(sum, sum);
                    sum = _mm_hadd_epi32(sum, sum);
                    int32_t di = _mm_cvtsi128_si32(sum);

                    float ub = m.x_min * sum_q[b] + (m.scale * s_q[b]) * (float)di
                             + m.scale * dq_norm[b] * m.c_norm
                             + q_norm[b] * m.err_norm + eps_q[b] * m.x_norm + 1e-5f;
                    if (ub >= loc_tau[b]) {
                        float exact = dot_fp32_768(Q + (size_t)b * D_DIM, X + (size_t)i * D_DIM);
                        loc_reranks++;
                        if (exact > loc_tau[b] || thr_heaps[tid][b].count < TOP_K) {
                            thr_heaps[tid][b].push(i, exact);
                            if (thr_heaps[tid][b].min_score > loc_tau[b]) {
                                loc_tau[b] = thr_heaps[tid][b].min_score;
                                atomic_max_float(global_tau_bits[b], loc_tau[b]);
                            }
                        }
                    }
                }
            }
            total_reranks.fetch_add(loc_reranks, std::memory_order_relaxed);
        }
        reranks += total_reranks.load();
        std::vector<std::vector<Candidate>> out(BATCH_8);
        for (int b = 0; b < BATCH_8; ++b) {
            std::vector<Candidate> all;
            for (int i = 0; i < seed_heaps[b].count; ++i) all.push_back(seed_heaps[b].items[i]);
            for (int t = 0; t < NUM_THREADS; ++t) {
                for (int i = 0; i < thr_heaps[t][b].count; ++i) all.push_back(thr_heaps[t][b].items[i]);
            }
            std::sort(all.begin(), all.end(), [](const Candidate& a, const Candidate& c) {
                if (a.score != c.score) return a.score > c.score;
                return a.id < c.id;
            });
            for (const auto& c : all) {
                bool dup = false;
                for (const auto& e : out[b]) if (e.id == c.id) { dup = true; break; }
                if (!dup) {
                    out[b].push_back(c);
                    if ((int)out[b].size() == TOP_K) break;
                }
            }
        }
        return out;
    }
};

// ============================================================================
// M1: Two-Level Centroid-Residual Exact Pruning (C=2048, P=64)
// ============================================================================
struct M1Engine {
    static constexpr int C = 2048;
    static constexpr int P = 64;
    const float* X = nullptr;
    const float* U_T = nullptr;

    AlignedBuf<float> centroids;     // C * D_DIM (original space)
    AlignedBuf<float> r_P;           // N * P (clustered order)
    AlignedBuf<float> r_perp_norm;   // N (clustered order)
    AlignedBuf<float> x_norm_ord;    // N (clustered order)
    AlignedBuf<int32_t> orig_id;     // N (clustered order)

    std::vector<int> c_start;        // C
    std::vector<int> c_count;        // C
    std::vector<float> R_P;          // C
    std::vector<float> R_perp;       // C
    std::vector<float> max_x_norm;   // C
    int non_empty_clusters = 0;
    double build_ms = 0.0;

    void init(const Dataset& ds) {
        double t0 = now_ms();
        X = ds.X.data();
        U_T = ds.U_T.data();
        centroids.resize((size_t)C * D_DIM);

        // Precompute ||x_i||^2
        std::vector<float> x_sq(N_VEC);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N_VEC; ++i) {
            const float* xr = X + (size_t)i * D_DIM;
            double s = 0.0;
            for (int j = 0; j < D_DIM; ++j) s += (double)xr[j] * (double)xr[j];
            x_sq[i] = (float)s;
        }

        // Init centroids from evenly strided random sample
        std::mt19937 rng(42);
        std::vector<int> perm(N_VEC);
        std::iota(perm.begin(), perm.end(), 0);
        for (int c = 0; c < C; ++c) {
            int swap_idx = c + (int)(rng() % (N_VEC - c));
            std::swap(perm[c], perm[swap_idx]);
            std::memcpy(centroids.data() + (size_t)c * D_DIM,
                        X + (size_t)perm[c] * D_DIM, D_DIM * sizeof(float));
        }

        // Mini-batch k-means (8 steps of 16384) + 2 full Lloyd passes
        const int MB = 16384;
        AlignedBuf<float> mb_X((size_t)MB * D_DIM);
        AlignedBuf<float> mb_dots((size_t)MB * C);
        std::vector<float> c_sq(C);
        std::vector<int> mb_assign(MB);

        for (int iter = 0; iter < 8; ++iter) {
            for (int i = 0; i < MB; ++i) {
                int idx = (int)(rng() % N_VEC);
                std::memcpy(mb_X.data() + (size_t)i * D_DIM, X + (size_t)idx * D_DIM, D_DIM * sizeof(float));
            }
            for (int c = 0; c < C; ++c) {
                const float* mc = centroids.data() + (size_t)c * D_DIM;
                c_sq[c] = dot_fp32_768(mc, mc);
            }
            g_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    MB, C, D_DIM, -2.0f, mb_X.data(), D_DIM, centroids.data(), D_DIM,
                    0.0f, mb_dots.data(), C);
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < MB; ++i) {
                const float* row = mb_dots.data() + (size_t)i * C;
                float best_d = 1e30f;
                int best_c = 0;
                for (int c = 0; c < C; ++c) {
                    float d = c_sq[c] + row[c];
                    if (d < best_d) { best_d = d; best_c = c; }
                }
                mb_assign[i] = best_c;
            }
            // Update centroids with learning rate / counts
            std::vector<int> cnt(C, 0);
            AlignedBuf<float> sum_c((size_t)C * D_DIM);
            for (int i = 0; i < MB; ++i) {
                int c = mb_assign[i];
                cnt[c]++;
                const float* vx = mb_X.data() + (size_t)i * D_DIM;
                float* sc = sum_c.data() + (size_t)c * D_DIM;
                for (int j = 0; j < D_DIM; ++j) sc[j] += vx[j];
            }
            for (int c = 0; c < C; ++c) {
                if (cnt[c] > 0) {
                    float alpha = 0.5f;
                    float inv = alpha / (float)cnt[c];
                    float* mc = centroids.data() + (size_t)c * D_DIM;
                    const float* sc = sum_c.data() + (size_t)c * D_DIM;
                    for (int j = 0; j < D_DIM; ++j) mc[j] = (1.0f - alpha) * mc[j] + inv * sc[j];
                }
            }
        }

        // 2 full Lloyd passes in chunks of 25000
        const int CHUNK = 25000;
        AlignedBuf<float> chunk_dots((size_t)CHUNK * C);
        std::vector<int> assign(N_VEC, 0);
        for (int pass = 0; pass < 2; ++pass) {
            for (int c = 0; c < C; ++c) {
                const float* mc = centroids.data() + (size_t)c * D_DIM;
                c_sq[c] = dot_fp32_768(mc, mc);
            }
            for (int base = 0; base < N_VEC; base += CHUNK) {
                int cur = std::min(CHUNK, N_VEC - base);
                g_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        cur, C, D_DIM, -2.0f, X + (size_t)base * D_DIM, D_DIM,
                        centroids.data(), D_DIM, 0.0f, chunk_dots.data(), C);
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < cur; ++i) {
                    const float* row = chunk_dots.data() + (size_t)i * C;
                    float best_d = 1e30f;
                    int best_c = 0;
                    for (int c = 0; c < C; ++c) {
                        float d = c_sq[c] + row[c];
                        if (d < best_d) { best_d = d; best_c = c; }
                    }
                    assign[base + i] = best_c;
                }
            }
            if (pass == 0) {
                std::vector<int> cnt(C, 0);
                std::memset(centroids.data(), 0, centroids.bytes());
                for (int i = 0; i < N_VEC; ++i) {
                    int c = assign[i];
                    cnt[c]++;
                    const float* vx = X + (size_t)i * D_DIM;
                    float* mc = centroids.data() + (size_t)c * D_DIM;
                    for (int j = 0; j < D_DIM; ++j) mc[j] += vx[j];
                }
                for (int c = 0; c < C; ++c) {
                    if (cnt[c] > 0) {
                        float inv = 1.0f / (float)cnt[c];
                        float* mc = centroids.data() + (size_t)c * D_DIM;
                        for (int j = 0; j < D_DIM; ++j) mc[j] *= inv;
                    } else {
                        int ridx = (int)(rng() % N_VEC);
                        std::memcpy(centroids.data() + (size_t)c * D_DIM,
                                    X + (size_t)ridx * D_DIM, D_DIM * sizeof(float));
                    }
                }
            }
        }

        // Group vectors by cluster
        c_count.assign(C, 0);
        for (int i = 0; i < N_VEC; ++i) c_count[assign[i]]++;
        non_empty_clusters = 0;
        for (int c = 0; c < C; ++c) if (c_count[c] > 0) non_empty_clusters++;
        c_start.assign(C, 0);
        int running = 0;
        for (int c = 0; c < C; ++c) {
            c_start[c] = running;
            running += c_count[c];
        }
        std::vector<int> cursor = c_start;
        orig_id.resize(N_VEC);
        for (int i = 0; i < N_VEC; ++i) {
            int pos = cursor[assign[i]]++;
            orig_id[pos] = i;
        }

        // Compute residuals r_{i,P} and norms
        r_P.resize((size_t)N_VEC * P);
        r_perp_norm.resize(N_VEC);
        x_norm_ord.resize(N_VEC);
        R_P.assign(C, 0.0f);
        R_perp.assign(C, 0.0f);
        max_x_norm.assign(C, 0.0f);

        // Project centroids to PCA prefix P: C_P = centroids * U_P^T
        AlignedBuf<float> cent_P((size_t)C * P);
        g_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                C, P, D_DIM, 1.0f, centroids.data(), D_DIM, U_T, D_DIM, 0.0f, cent_P.data(), P);

        #pragma omp parallel for schedule(dynamic, 16)
        for (int c = 0; c < C; ++c) {
            int st = c_start[c];
            int cnt = c_count[c];
            const float* mu = centroids.data() + (size_t)c * D_DIM;
            const float* mu_p = cent_P.data() + (size_t)c * P;
            float max_rp = 0.0f, max_rperp = 0.0f, max_xn = 0.0f;

            for (int k = 0; k < cnt; ++k) {
                int pos = st + k;
                int oid = orig_id[pos];
                const float* x = X + (size_t)oid * D_DIM;
                const float* xr = ds.X_rot.data() + (size_t)oid * D_DIM;
                float* rp_out = r_P.data() + (size_t)pos * P;

                double rp_sq = 0.0;
                for (int j = 0; j < P; ++j) {
                    float d = xr[j] - mu_p[j];
                    rp_out[j] = d;
                    rp_sq += (double)d * (double)d;
                }
                double full_r_sq = 0.0;
                double xn_sq = 0.0;
                for (int j = 0; j < D_DIM; ++j) {
                    double d = (double)x[j] - (double)mu[j];
                    full_r_sq += d * d;
                    xn_sq += (double)x[j] * (double)x[j];
                }
                double perp_sq = std::max(0.0, full_r_sq - rp_sq);
                float rp_n = (float)(std::sqrt(rp_sq) * (1.0 + 1e-5) + 1e-6);
                float rperp_n = (float)(std::sqrt(perp_sq) * (1.0 + 1e-5) + 1e-6);
                float xn = (float)(std::sqrt(xn_sq) * (1.0 + 1e-5) + 1e-6);

                r_perp_norm[pos] = rperp_n;
                x_norm_ord[pos] = xn;
                if (rp_n > max_rp) max_rp = rp_n;
                if (rperp_n > max_rperp) max_rperp = rperp_n;
                if (xn > max_xn) max_xn = xn;
            }
            R_P[c] = max_rp;
            R_perp[c] = max_rperp;
            max_x_norm[c] = max_xn;
        }
        build_ms = now_ms() - t0;
    }

    double index_mem_mb() const {
        size_t bytes = centroids.bytes() + r_P.bytes() + r_perp_norm.bytes() + x_norm_ord.bytes()
                     + orig_id.bytes() + C * (2 * sizeof(int) + 3 * sizeof(float));
        return (double)bytes / (1024.0 * 1024.0);
    }

    std::vector<Candidate> query_one(const float* q, uint64_t& reranks, uint64_t& c_skips) {
        alignas(64) float q_P[P];
        alignas(64) float cent_scores[C];
        g_sgemv(CblasRowMajor, CblasNoTrans, P, D_DIM, 1.0f, U_T, D_DIM, q, 1, 0.0f, q_P, 1);
        g_sgemv(CblasRowMajor, CblasNoTrans, C, D_DIM, 1.0f, centroids.data(), D_DIM, q, 1, 0.0f, cent_scores, 1);

        double q_sq = 0.0, qp_sq = 0.0;
        for (int j = 0; j < D_DIM; ++j) q_sq += (double)q[j] * (double)q[j];
        for (int j = 0; j < P; ++j) qp_sq += (double)q_P[j] * (double)q_P[j];
        float q_norm = (float)std::sqrt(q_sq);
        float q_P_norm = (float)std::sqrt(qp_sq);
        float q_perp_norm = (float)std::sqrt(std::max(0.0, q_sq - qp_sq) + 1e-5 * q_sq);
        float eps_q = 2e-4f * q_norm;

        // Sort clusters descending by centroid score
        int order[C];
        for (int c = 0; c < C; ++c) order[c] = c;
        std::sort(order, order + C, [&](int a, int b) {
            return cent_scores[a] > cent_scores[b];
        });

        // Seed tau using top-4 clusters serially (fast, raises tau immediately)
        TopKHeap seed_heap;
        uint64_t seed_reranks = 0;
        for (int idx = 0; idx < 4; ++idx) {
            int c = order[idx];
            int st = c_start[c], cnt = c_count[c];
            float sc = cent_scores[c];
            float cub = sc + q_P_norm * R_P[c] + q_perp_norm * R_perp[c] + eps_q * max_x_norm[c] + 2e-5f;
            if (seed_heap.count == TOP_K && cub < seed_heap.min_score) continue;
            for (int k = 0; k < cnt; ++k) {
                int pos = st + k;
                float dp = dot_fp32_64(q_P, r_P.data() + (size_t)pos * P);
                float mub = sc + dp + q_perp_norm * r_perp_norm[pos] + eps_q * x_norm_ord[pos] + 2e-5f;
                if (mub >= seed_heap.min_score) {
                    int oid = orig_id[pos];
                    seed_heap.push(oid, dot_fp32_768(q, X + (size_t)oid * D_DIM));
                    seed_reranks++;
                }
            }
        }

        std::atomic<uint32_t> global_tau_bits;
        atomic_store_float(global_tau_bits, seed_heap.min_score);
        TopKHeap thr_heaps[NUM_THREADS];
        std::atomic<uint64_t> total_reranks{seed_reranks};
        std::atomic<uint64_t> skipped_clusters{0};

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            TopKHeap& h = thr_heaps[tid];
            uint64_t loc_reranks = 0;
            uint64_t loc_skips = 0;
            float loc_tau = atomic_load_float(global_tau_bits);

            #pragma omp for schedule(dynamic, 4) nowait
            for (int idx = 4; idx < C; ++idx) {
                float g = atomic_load_float(global_tau_bits);
                if (g > loc_tau) loc_tau = g;
                int c = order[idx];
                int cnt = c_count[c];
                if (cnt == 0) continue;
                float sc = cent_scores[c];
                float cub = sc + q_P_norm * R_P[c] + q_perp_norm * R_perp[c] + eps_q * max_x_norm[c] + 2e-5f;
                if (cub < loc_tau) {
                    loc_skips++;
                    continue;
                }
                int st = c_start[c];
                for (int k = 0; k < cnt; ++k) {
                    int pos = st + k;
                    float dp = dot_fp32_64(q_P, r_P.data() + (size_t)pos * P);
                    float mub = sc + dp + q_perp_norm * r_perp_norm[pos] + eps_q * x_norm_ord[pos] + 2e-5f;
                    if (mub >= loc_tau) {
                        int oid = orig_id[pos];
                        float exact = dot_fp32_768(q, X + (size_t)oid * D_DIM);
                        loc_reranks++;
                        if (exact > loc_tau || h.count < TOP_K) {
                            h.push(oid, exact);
                            if (h.min_score > loc_tau) {
                                loc_tau = h.min_score;
                                atomic_max_float(global_tau_bits, loc_tau);
                            }
                        }
                    }
                }
            }
            total_reranks.fetch_add(loc_reranks, std::memory_order_relaxed);
            skipped_clusters.fetch_add(loc_skips, std::memory_order_relaxed);
        }

        reranks = total_reranks.load();
        c_skips = skipped_clusters.load();
        TopKHeap merged = seed_heap;
        for (int t = 0; t < NUM_THREADS; ++t) merged.merge_from(thr_heaps[t]);
        return merged.sorted_desc();
    }

    std::vector<std::vector<Candidate>> query_batch8(const float* Q, uint64_t& reranks, uint64_t& c_skips) {
        alignas(64) float Q_P[BATCH_8 * P];
        alignas(64) float cent_scores[BATCH_8 * C];
        g_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                BATCH_8, P, D_DIM, 1.0f, Q, D_DIM, U_T, D_DIM, 0.0f, Q_P, P);
        g_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                BATCH_8, C, D_DIM, 1.0f, Q, D_DIM, centroids.data(), D_DIM, 0.0f, cent_scores, C);

        float q_norm[BATCH_8], q_P_norm[BATCH_8], q_perp_norm[BATCH_8], eps_q[BATCH_8];
        for (int b = 0; b < BATCH_8; ++b) {
            const float* q = Q + (size_t)b * D_DIM;
            const float* qp = Q_P + (size_t)b * P;
            double q_sq = 0.0, qp_sq = 0.0;
            for (int j = 0; j < D_DIM; ++j) q_sq += (double)q[j] * (double)q[j];
            for (int j = 0; j < P; ++j) qp_sq += (double)qp[j] * (double)qp[j];
            q_norm[b] = (float)std::sqrt(q_sq);
            q_P_norm[b] = (float)std::sqrt(qp_sq);
            q_perp_norm[b] = (float)std::sqrt(std::max(0.0, q_sq - qp_sq) + 1e-5 * q_sq);
            eps_q[b] = 2e-4f * q_norm[b];
        }

        int orders[BATCH_8][C];
        TopKHeap seed_heaps[BATCH_8];
        std::atomic<uint32_t> global_tau_bits[BATCH_8];
        std::atomic<uint64_t> total_reranks{0};
        std::atomic<uint64_t> skipped_clusters{0};

        #pragma omp parallel for schedule(static)
        for (int b = 0; b < BATCH_8; ++b) {
            const float* cs = cent_scores + (size_t)b * C;
            for (int c = 0; c < C; ++c) orders[b][c] = c;
            std::sort(orders[b], orders[b] + C, [&](int x, int y) { return cs[x] > cs[y]; });
            const float* q = Q + (size_t)b * D_DIM;
            const float* qp = Q_P + (size_t)b * P;
            uint64_t loc_r = 0;
            for (int idx = 0; idx < 4; ++idx) {
                int c = orders[b][idx];
                int st = c_start[c], cnt = c_count[c];
                float sc = cs[c];
                for (int k = 0; k < cnt; ++k) {
                    int pos = st + k;
                    float dp = dot_fp32_64(qp, r_P.data() + (size_t)pos * P);
                    float mub = sc + dp + q_perp_norm[b] * r_perp_norm[pos] + eps_q[b] * x_norm_ord[pos] + 2e-5f;
                    if (mub >= seed_heaps[b].min_score) {
                        int oid = orig_id[pos];
                        seed_heaps[b].push(oid, dot_fp32_768(q, X + (size_t)oid * D_DIM));
                        loc_r++;
                    }
                }
            }
            total_reranks.fetch_add(loc_r, std::memory_order_relaxed);
            atomic_store_float(global_tau_bits[b], seed_heaps[b].min_score);
        }

        // Flatten remaining (b, idx) tasks across 12 threads
        const int rem_per_q = C - 4;
        const int total_tasks = BATCH_8 * rem_per_q;
        TopKHeap thr_heaps[NUM_THREADS][BATCH_8];

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            uint64_t loc_r = 0, loc_s = 0;
            #pragma omp for schedule(dynamic, 16) nowait
            for (int task = 0; task < total_tasks; ++task) {
                int idx = 4 + (task / BATCH_8);
                int b = task % BATCH_8;
                int c = orders[b][idx];
                int cnt = c_count[c];
                if (cnt == 0) continue;
                float tau = atomic_load_float(global_tau_bits[b]);
                float sc = cent_scores[b * C + c];
                float cub = sc + q_P_norm[b] * R_P[c] + q_perp_norm[b] * R_perp[c] + eps_q[b] * max_x_norm[c] + 2e-5f;
                if (cub < tau) { loc_s++; continue; }
                int st = c_start[c];
                const float* q = Q + (size_t)b * D_DIM;
                const float* qp = Q_P + (size_t)b * P;
                for (int k = 0; k < cnt; ++k) {
                    int pos = st + k;
                    float dp = dot_fp32_64(qp, r_P.data() + (size_t)pos * P);
                    float mub = sc + dp + q_perp_norm[b] * r_perp_norm[pos] + eps_q[b] * x_norm_ord[pos] + 2e-5f;
                    if (mub >= tau) {
                        int oid = orig_id[pos];
                        float exact = dot_fp32_768(q, X + (size_t)oid * D_DIM);
                        loc_r++;
                        if (exact > tau || thr_heaps[tid][b].count < TOP_K) {
                            thr_heaps[tid][b].push(oid, exact);
                            if (thr_heaps[tid][b].min_score > tau) {
                                tau = thr_heaps[tid][b].min_score;
                                atomic_max_float(global_tau_bits[b], tau);
                            }
                        }
                    }
                }
            }
            total_reranks.fetch_add(loc_r, std::memory_order_relaxed);
            skipped_clusters.fetch_add(loc_s, std::memory_order_relaxed);
        }

        reranks = total_reranks.load();
        c_skips = skipped_clusters.load();
        std::vector<std::vector<Candidate>> out(BATCH_8);
        for (int b = 0; b < BATCH_8; ++b) {
            TopKHeap merged = seed_heaps[b];
            for (int t = 0; t < NUM_THREADS; ++t) merged.merge_from(thr_heaps[t][b]);
            out[b] = merged.sorted_desc();
        }
        return out;
    }
};

// ============================================================================
// M2: Variance-Matched Mixed-Bitwidth Rotated Prefix (32 int8 + 64 int4 + fp16 norms)
// ============================================================================
struct M2Vec {
    int8_t q8[32];        // dims 0..31
    uint8_t q4[32];       // low nibble = 32..63 (+8 biased), high nibble = 64..95 (+8 biased)
    uint16_t norms_h[4];  // [e1, e2, e_perp, x_norm]
};
static_assert(sizeof(M2Vec) == 72, "M2Vec must be 72 bytes");

struct M2Engine {
    static constexpr int R1 = 32;
    static constexpr int R2 = 64;
    static constexpr int R_TOT = R1 + R2; // 96

    const float* X = nullptr;
    const float* U_T = nullptr;
    AlignedBuf<M2Vec> vecs;
    float scales[R_TOT];
    int non_empty_clusters = 0;
    double build_ms = 0.0;

    void init(const Dataset& ds) {
        double t0 = now_ms();
        X = ds.X.data();
        U_T = ds.U_T.data();
        vecs.resize(N_VEC);

        // Compute per-dimension max abs across dataset for R_TOT dims
        float max_abs[R_TOT];
        std::memset(max_abs, 0, sizeof(max_abs));
        #pragma omp parallel
        {
            float loc_max[R_TOT];
            std::memset(loc_max, 0, sizeof(loc_max));
            #pragma omp for schedule(static)
            for (int i = 0; i < N_VEC; ++i) {
                const float* xr = ds.X_rot.data() + (size_t)i * D_DIM;
                for (int j = 0; j < R_TOT; ++j) {
                    float a = std::abs(xr[j]);
                    if (a > loc_max[j]) loc_max[j] = a;
                }
            }
            #pragma omp critical
            {
                for (int j = 0; j < R_TOT; ++j) {
                    if (loc_max[j] > max_abs[j]) max_abs[j] = loc_max[j];
                }
            }
        }
        for (int j = 0; j < R1; ++j) {
            scales[j] = (max_abs[j] > 1e-12f) ? (max_abs[j] / 127.0f) : 1e-12f;
        }
        for (int j = R1; j < R_TOT; ++j) {
            // Int4 signed in [-8, 7], scale to fit max_abs in [-7, 7]
            scales[j] = (max_abs[j] > 1e-12f) ? (max_abs[j] / 7.0f) : 1e-12f;
        }

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N_VEC; ++i) {
            const float* xr = ds.X_rot.data() + (size_t)i * D_DIM;
            M2Vec& v = vecs[i];
            double e1_sq = 0.0, e2_sq = 0.0, ep_sq = 0.0, tot_sq = 0.0;

            for (int j = 0; j < R1; ++j) {
                int qv = (int)std::lrint(xr[j] / scales[j]);
                if (qv < -127) qv = -127;
                if (qv > 127) qv = 127;
                v.q8[j] = (int8_t)qv;
                double d = (double)xr[j] - (double)qv * (double)scales[j];
                e1_sq += d * d;
                tot_sq += (double)xr[j] * (double)xr[j];
            }
            for (int k = 0; k < 32; ++k) {
                int j_lo = R1 + k;
                int j_hi = R1 + 32 + k;
                int q_lo = (int)std::lrint(xr[j_lo] / scales[j_lo]);
                int q_hi = (int)std::lrint(xr[j_hi] / scales[j_hi]);
                if (q_lo < -8) q_lo = -8; if (q_lo > 7) q_lo = 7;
                if (q_hi < -8) q_hi = -8; if (q_hi > 7) q_hi = 7;
                v.q4[k] = (uint8_t)((q_lo + 8) | ((q_hi + 8) << 4));
                double d_lo = (double)xr[j_lo] - (double)q_lo * (double)scales[j_lo];
                double d_hi = (double)xr[j_hi] - (double)q_hi * (double)scales[j_hi];
                e2_sq += d_lo * d_lo + d_hi * d_hi;
                tot_sq += (double)xr[j_lo] * (double)xr[j_lo] + (double)xr[j_hi] * (double)xr[j_hi];
            }
            for (int j = R_TOT; j < D_DIM; ++j) {
                double val = (double)xr[j];
                ep_sq += val * val;
                tot_sq += val * val;
            }
            v.norms_h[0] = float_to_fp16_up((float)(std::sqrt(e1_sq) * (1.0 + 1e-5) + 1e-6));
            v.norms_h[1] = float_to_fp16_up((float)(std::sqrt(e2_sq) * (1.0 + 1e-5) + 1e-6));
            v.norms_h[2] = float_to_fp16_up((float)(std::sqrt(ep_sq) * (1.0 + 1e-5) + 1e-6));
            v.norms_h[3] = float_to_fp16_up((float)(std::sqrt(tot_sq) * (1.0 + 1e-5) + 1e-6));
        }
        build_ms = now_ms() - t0;
    }

    double index_mem_mb() const {
        return (double)(vecs.bytes() + sizeof(scales)) / (1024.0 * 1024.0);
    }

    static inline float eval_m2_dot(const M2Vec& v, const float* qt, float bias_corr) {
        // 32 int8 dims -> 4 AVX2 fp32 FMAs
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        __m128i b0 = _mm_loadu_si128((const __m128i*)(v.q8));
        __m128i b1 = _mm_loadu_si128((const __m128i*)(v.q8 + 16));
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0)),
                               _mm256_loadu_ps(qt), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0, 8))),
                               _mm256_loadu_ps(qt + 8), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1)),
                               _mm256_loadu_ps(qt + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b1, 8))),
                               _mm256_loadu_ps(qt + 24), acc3);

        // 64 int4 dims (packed into 32 bytes)
        __m256i packed = _mm256_loadu_si256((const __m256i*)v.q4);
        __m256i mask0F = _mm256_set1_epi8(0x0F);
        __m256i lo = _mm256_and_si256(packed, mask0F);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F);

        __m128i lo0 = _mm256_castsi256_si128(lo);
        __m128i lo1 = _mm256_extracti128_si256(lo, 1);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)),
                               _mm256_loadu_ps(qt + 32), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))),
                               _mm256_loadu_ps(qt + 40), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)),
                               _mm256_loadu_ps(qt + 48), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))),
                               _mm256_loadu_ps(qt + 56), acc3);

        __m128i hi0 = _mm256_castsi256_si128(hi);
        __m128i hi1 = _mm256_extracti128_si256(hi, 1);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)),
                               _mm256_loadu_ps(qt + 64), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))),
                               _mm256_loadu_ps(qt + 72), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)),
                               _mm256_loadu_ps(qt + 80), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))),
                               _mm256_loadu_ps(qt + 88), acc3);

        return hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3))) - bias_corr;
    }

    std::vector<Candidate> query_one(const float* q, uint64_t& reranks) {
        alignas(64) float q_P[R_TOT];
        alignas(64) float q_tilde[R_TOT];
        g_sgemv(CblasRowMajor, CblasNoTrans, R_TOT, D_DIM, 1.0f, U_T, D_DIM, q, 1, 0.0f, q_P, 1);

        double q_sq = 0.0, q1_sq = 0.0, q2_sq = 0.0, q2_sum = 0.0;
        for (int j = 0; j < D_DIM; ++j) q_sq += (double)q[j] * (double)q[j];
        for (int j = 0; j < R1; ++j) {
            q1_sq += (double)q_P[j] * (double)q_P[j];
            q_tilde[j] = q_P[j] * scales[j];
        }
        for (int j = R1; j < R_TOT; ++j) {
            q2_sq += (double)q_P[j] * (double)q_P[j];
            q_tilde[j] = q_P[j] * scales[j];
            q2_sum += (double)q_tilde[j];
        }
        float bias_corr = (float)(8.0 * q2_sum);
        float q_norm = (float)std::sqrt(q_sq);
        float q_perp_norm = (float)std::sqrt(std::max(0.0, q_sq - q1_sq - q2_sq) + 1e-5 * q_sq);
        __m128 q_norms_vec = _mm_set_ps(2e-4f * q_norm, q_perp_norm, (float)std::sqrt(q2_sq), (float)std::sqrt(q1_sq));

        TopKHeap seed_heap;
        int stride = N_VEC / 64;
        for (int s = 0; s < 64; ++s) {
            int idx = s * stride;
            seed_heap.push(idx, dot_fp32_768(q, X + (size_t)idx * D_DIM));
        }
        reranks = 64;
        std::atomic<uint32_t> global_tau_bits;
        atomic_store_float(global_tau_bits, seed_heap.min_score);

        TopKHeap thr_heaps[NUM_THREADS];
        std::atomic<uint64_t> total_reranks{0};

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            TopKHeap& h = thr_heaps[tid];
            uint64_t loc_reranks = 0;
            float loc_tau = atomic_load_float(global_tau_bits);

            #pragma omp for schedule(dynamic, 1024) nowait
            for (int i = 0; i < N_VEC; ++i) {
                if ((i & 63) == 0) {
                    float g = atomic_load_float(global_tau_bits);
                    if (g > loc_tau) loc_tau = g;
                }
                const M2Vec& mv = vecs[i];
                float dp = eval_m2_dot(mv, q_tilde, bias_corr);
                __m128i h4 = _mm_loadl_epi64((const __m128i*)mv.norms_h);
                __m128 f4 = _mm_cvtph_ps(h4);
                __m128 err_4 = _mm_dp_ps(q_norms_vec, f4, 0xF1);
                float ub = dp + _mm_cvtss_f32(err_4) + 1e-5f;
                if (ub >= loc_tau) {
                    float exact = dot_fp32_768(q, X + (size_t)i * D_DIM);
                    loc_reranks++;
                    if (exact > loc_tau || h.count < TOP_K) {
                        h.push(i, exact);
                        if (h.min_score > loc_tau) {
                            loc_tau = h.min_score;
                            atomic_max_float(global_tau_bits, loc_tau);
                        }
                    }
                }
            }
            total_reranks.fetch_add(loc_reranks, std::memory_order_relaxed);
        }
        reranks += total_reranks.load();
        std::vector<Candidate> all;
        for (int i = 0; i < seed_heap.count; ++i) all.push_back(seed_heap.items[i]);
        for (int t = 0; t < NUM_THREADS; ++t) {
            for (int i = 0; i < thr_heaps[t].count; ++i) all.push_back(thr_heaps[t].items[i]);
        }
        std::sort(all.begin(), all.end(), [](const Candidate& a, const Candidate& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.id < b.id;
        });
        std::vector<Candidate> res;
        for (const auto& c : all) {
            bool dup = false;
            for (const auto& e : res) if (e.id == c.id) { dup = true; break; }
            if (!dup) {
                res.push_back(c);
                if ((int)res.size() == TOP_K) break;
            }
        }
        return res;
    }

    std::vector<std::vector<Candidate>> query_batch8(const float* Q, uint64_t& reranks) {
        alignas(64) float Q_P[BATCH_8 * R_TOT];
        alignas(64) float q_tilde[BATCH_8][R_TOT];
        g_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                BATCH_8, R_TOT, D_DIM, 1.0f, Q, D_DIM, U_T, D_DIM, 0.0f, Q_P, R_TOT);

        float bias_corr[BATCH_8];
        __m128 q_norms_vec[BATCH_8];
        std::atomic<uint32_t> global_tau_bits[BATCH_8];
        TopKHeap seed_heaps[BATCH_8];
        int stride = N_VEC / 64;

        for (int b = 0; b < BATCH_8; ++b) {
            const float* q = Q + (size_t)b * D_DIM;
            const float* qp = Q_P + (size_t)b * R_TOT;
            double q_sq = 0.0, q1_sq = 0.0, q2_sq = 0.0, q2_sum = 0.0;
            for (int j = 0; j < D_DIM; ++j) q_sq += (double)q[j] * (double)q[j];
            for (int j = 0; j < R1; ++j) {
                q1_sq += (double)qp[j] * (double)qp[j];
                q_tilde[b][j] = qp[j] * scales[j];
            }
            for (int j = R1; j < R_TOT; ++j) {
                q2_sq += (double)qp[j] * (double)qp[j];
                q_tilde[b][j] = qp[j] * scales[j];
                q2_sum += (double)q_tilde[b][j];
            }
            bias_corr[b] = (float)(8.0 * q2_sum);
            float q_norm = (float)std::sqrt(q_sq);
            float q_perp_norm = (float)std::sqrt(std::max(0.0, q_sq - q1_sq - q2_sq) + 1e-5 * q_sq);
            q_norms_vec[b] = _mm_set_ps(2e-4f * q_norm, q_perp_norm, (float)std::sqrt(q2_sq), (float)std::sqrt(q1_sq));

            for (int s = 0; s < 64; ++s) {
                int idx = s * stride;
                seed_heaps[b].push(idx, dot_fp32_768(q, X + (size_t)idx * D_DIM));
            }
            atomic_store_float(global_tau_bits[b], seed_heaps[b].min_score);
        }
        reranks = BATCH_8 * 64;

        TopKHeap thr_heaps[NUM_THREADS][BATCH_8];
        std::atomic<uint64_t> total_reranks{0};

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            uint64_t loc_reranks = 0;
            float loc_tau[BATCH_8];
            for (int b = 0; b < BATCH_8; ++b) loc_tau[b] = atomic_load_float(global_tau_bits[b]);

            #pragma omp for schedule(dynamic, 1024) nowait
            for (int i = 0; i < N_VEC; ++i) {
                if ((i & 63) == 0) {
                    for (int b = 0; b < BATCH_8; ++b) {
                        float g = atomic_load_float(global_tau_bits[b]);
                        if (g > loc_tau[b]) loc_tau[b] = g;
                    }
                }
                const M2Vec& mv = vecs[i];
                // Unpack M2Vec ONCE into 12 __m256 registers and score 8 queries!
                __m128i b0 = _mm_loadu_si128((const __m128i*)(mv.q8));
                __m128i b1 = _mm_loadu_si128((const __m128i*)(mv.q8 + 16));
                __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0));
                __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0, 8)));
                __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1));
                __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b1, 8)));

                __m256 acc[BATCH_8];
                for (int b = 0; b < BATCH_8; ++b) {
                    __m256 a = _mm256_mul_ps(f0, _mm256_loadu_ps(q_tilde[b]));
                    a = _mm256_fmadd_ps(f1, _mm256_loadu_ps(q_tilde[b] + 8), a);
                    a = _mm256_fmadd_ps(f2, _mm256_loadu_ps(q_tilde[b] + 16), a);
                    a = _mm256_fmadd_ps(f3, _mm256_loadu_ps(q_tilde[b] + 24), a);
                    acc[b] = a;
                }

                __m256i packed = _mm256_loadu_si256((const __m256i*)mv.q4);
                __m256i mask0F = _mm256_set1_epi8(0x0F);
                __m256i lo = _mm256_and_si256(packed, mask0F);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F);

                __m128i lo0 = _mm256_castsi256_si128(lo);
                __m128i lo1 = _mm256_extracti128_si256(lo, 1);
                f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0));
                f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8)));
                f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1));
                f3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8)));
                for (int b = 0; b < BATCH_8; ++b) {
                    __m256 a = acc[b];
                    a = _mm256_fmadd_ps(f0, _mm256_loadu_ps(q_tilde[b] + 32), a);
                    a = _mm256_fmadd_ps(f1, _mm256_loadu_ps(q_tilde[b] + 40), a);
                    a = _mm256_fmadd_ps(f2, _mm256_loadu_ps(q_tilde[b] + 48), a);
                    a = _mm256_fmadd_ps(f3, _mm256_loadu_ps(q_tilde[b] + 56), a);
                    acc[b] = a;
                }

                __m128i hi0 = _mm256_castsi256_si128(hi);
                __m128i hi1 = _mm256_extracti128_si256(hi, 1);
                f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0));
                f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8)));
                f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1));
                f3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8)));
                __m128i h4 = _mm_loadl_epi64((const __m128i*)mv.norms_h);
                __m128 f4 = _mm_cvtph_ps(h4);

                for (int b = 0; b < BATCH_8; ++b) {
                    __m256 a = acc[b];
                    a = _mm256_fmadd_ps(f0, _mm256_loadu_ps(q_tilde[b] + 64), a);
                    a = _mm256_fmadd_ps(f1, _mm256_loadu_ps(q_tilde[b] + 72), a);
                    a = _mm256_fmadd_ps(f2, _mm256_loadu_ps(q_tilde[b] + 80), a);
                    a = _mm256_fmadd_ps(f3, _mm256_loadu_ps(q_tilde[b] + 88), a);
                    float dp = hsum256_ps(a) - bias_corr[b];
                    __m128 err_4 = _mm_dp_ps(q_norms_vec[b], f4, 0xF1);
                    float ub = dp + _mm_cvtss_f32(err_4) + 1e-5f;
                    if (ub >= loc_tau[b]) {
                        float exact = dot_fp32_768(Q + (size_t)b * D_DIM, X + (size_t)i * D_DIM);
                        loc_reranks++;
                        if (exact > loc_tau[b] || thr_heaps[tid][b].count < TOP_K) {
                            thr_heaps[tid][b].push(i, exact);
                            if (thr_heaps[tid][b].min_score > loc_tau[b]) {
                                loc_tau[b] = thr_heaps[tid][b].min_score;
                                atomic_max_float(global_tau_bits[b], loc_tau[b]);
                            }
                        }
                    }
                }
            }
            total_reranks.fetch_add(loc_reranks, std::memory_order_relaxed);
        }
        reranks += total_reranks.load();
        std::vector<std::vector<Candidate>> out(BATCH_8);
        for (int b = 0; b < BATCH_8; ++b) {
            std::vector<Candidate> all;
            for (int i = 0; i < seed_heaps[b].count; ++i) all.push_back(seed_heaps[b].items[i]);
            for (int t = 0; t < NUM_THREADS; ++t) {
                for (int i = 0; i < thr_heaps[t][b].count; ++i) all.push_back(thr_heaps[t][b].items[i]);
            }
            std::sort(all.begin(), all.end(), [](const Candidate& a, const Candidate& c) {
                if (a.score != c.score) return a.score > c.score;
                return a.id < c.id;
            });
            for (const auto& c : all) {
                bool dup = false;
                for (const auto& e : out[b]) if (e.id == c.id) { dup = true; break; }
                if (!dup) {
                    out[b].push_back(c);
                    if ((int)out[b].size() == TOP_K) break;
                }
            }
        }
        return out;
    }
};

// ============================================================================
// M3: Tiled SoA Query-Adaptive Coordinate Pruning (T=4096)
// ============================================================================
struct M3Engine {
    static constexpr int TILE_T = 4096;
    static constexpr int N_TILES = (N_VEC + TILE_T - 1) / TILE_T; // 49

    const float* X = nullptr;
    const float* U_T = nullptr;
    const float* sigmas = nullptr;
    AlignedBuf<float> tiles;      // N_TILES * D_DIM * TILE_T
    AlignedBuf<float> x_norm_sq;  // N_TILES * TILE_T
    AlignedBuf<float> x_norm;     // N_TILES * TILE_T
    int non_empty_clusters = 0;
    double build_ms = 0.0;

    void init(const Dataset& ds) {
        double t0 = now_ms();
        X = ds.X.data();
        U_T = ds.U_T.data();
        sigmas = ds.pca_sigmas.data();
        tiles.resize((size_t)N_TILES * D_DIM * TILE_T);
        x_norm_sq.resize((size_t)N_TILES * TILE_T);
        x_norm.resize((size_t)N_TILES * TILE_T);

        #pragma omp parallel for schedule(static)
        for (int t = 0; t < N_TILES; ++t) {
            int base = t * TILE_T;
            int cnt = std::min(TILE_T, N_VEC - base);
            float* tile = tiles.data() + (size_t)t * D_DIM * TILE_T;
            float* xnsq = x_norm_sq.data() + (size_t)t * TILE_T;
            float* xn = x_norm.data() + (size_t)t * TILE_T;
            for (int l = 0; l < cnt; ++l) {
                const float* xr = ds.X_rot.data() + (size_t)(base + l) * D_DIM;
                double sq = 0.0;
                for (int j = 0; j < D_DIM; ++j) {
                    float val = xr[j];
                    tile[(size_t)j * TILE_T + l] = val;
                    sq += (double)val * (double)val;
                }
                xnsq[l] = (float)(sq * (1.0 + 1e-5) + 1e-7);
                xn[l] = (float)(std::sqrt(sq) * (1.0 + 1e-5) + 1e-6);
            }
        }
        build_ms = now_ms() - t0;
    }

    double index_mem_mb() const {
        return (double)(tiles.bytes() + x_norm_sq.bytes() + x_norm.bytes()) / (1024.0 * 1024.0);
    }

    inline void process_tile_range(int t, int l_start, int l_end,
                                   const float* q_rot, const int* perm, const float* q_rem_norm,
                                   float eps_q, std::atomic<uint32_t>& global_tau_bits,
                                   TopKHeap& out_heap, uint64_t& elem_touches, uint64_t& exact_finishes) const {
        const int n_t = l_end - l_start;
        const float* tile = tiles.data() + (size_t)t * D_DIM * TILE_T + l_start;
        const float* xnsq = x_norm_sq.data() + (size_t)t * TILE_T + l_start;
        const float* xn = x_norm.data() + (size_t)t * TILE_T + l_start;

        alignas(64) float p[TILE_T];
        alignas(64) float rem_sq[TILE_T];
        uint16_t active[TILE_T];

        std::memset(p, 0, (size_t)n_t * sizeof(float));
        std::memcpy(rem_sq, xnsq, (size_t)n_t * sizeof(float));
        int n_active = n_t;
        for (int i = 0; i < n_t; ++i) active[i] = (uint16_t)i;

        int s = 0;
        float loc_tau = atomic_load_float(global_tau_bits);

        // Dense SIMD phase while survival > 15% (and s < D_DIM)
        while (s < D_DIM && n_active * 20 > 3 * n_t) {
            int step = (s < 64) ? 8 : 16;
            int s_end = std::min(D_DIM, s + step);
            for (; s < s_end; ++s) {
                int col = perm[s];
                float qc = q_rot[col];
                const float* col_ptr = tile + (size_t)col * TILE_T;
                __m256 qv = _mm256_set1_ps(qc);
                for (int i = 0; i < n_t; i += 8) {
                    __m256 xv = _mm256_loadu_ps(col_ptr + i);
                    __m256 pv = _mm256_load_ps(p + i);
                    __m256 rv = _mm256_load_ps(rem_sq + i);
                    pv = _mm256_fmadd_ps(qv, xv, pv);
                    rv = _mm256_fnmadd_ps(xv, xv, rv);
                    _mm256_store_ps(p + i, pv);
                    _mm256_store_ps(rem_sq + i, rv);
                }
                elem_touches += (uint64_t)n_t;
            }
            float g = atomic_load_float(global_tau_bits);
            if (g > loc_tau) loc_tau = g;

            if (s < D_DIM) {
                float qrem = q_rem_norm[s];
                float gamma_s = (float)(D_DIM + 2 * s + 16) * 1.2e-7f;
                int new_active = 0;
                for (int k = 0; k < n_active; ++k) {
                    uint16_t idx = active[k];
                    float r2 = rem_sq[idx];
                    float r_safe = (r2 > 0.0f) ? r2 : 0.0f;
                    float tail = std::sqrt(r_safe + gamma_s * xnsq[idx]);
                    float ub = p[idx] + qrem * tail + eps_q * xn[idx] + 1e-5f;
                    if (ub >= loc_tau) {
                        active[new_active++] = idx;
                    }
                }
                n_active = new_active;
                if (n_active == 0) {
                    return;
                }
            }
        }

        // Sparse adaptive phase for remaining columns when <= 15% survive
        while (s < D_DIM && n_active > 0) {
            int s_end = std::min(D_DIM, s + 16);
            for (; s < s_end; ++s) {
                int col = perm[s];
                float qc = q_rot[col];
                const float* col_ptr = tile + (size_t)col * TILE_T;
                for (int k = 0; k < n_active; ++k) {
                    uint16_t idx = active[k];
                    float xv = col_ptr[idx];
                    p[idx] += qc * xv;
                    rem_sq[idx] -= xv * xv;
                }
                elem_touches += (uint64_t)n_active;
            }
            float g = atomic_load_float(global_tau_bits);
            if (g > loc_tau) loc_tau = g;
            if (s < D_DIM) {
                float qrem = q_rem_norm[s];
                float gamma_s = (float)(D_DIM + 2 * s + 16) * 1.2e-7f;
                int new_active = 0;
                for (int k = 0; k < n_active; ++k) {
                    uint16_t idx = active[k];
                    float r2 = rem_sq[idx];
                    float r_safe = (r2 > 0.0f) ? r2 : 0.0f;
                    float tail = std::sqrt(r_safe + gamma_s * xnsq[idx]);
                    float ub = p[idx] + qrem * tail + eps_q * xn[idx] + 1e-5f;
                    if (ub >= loc_tau) {
                        active[new_active++] = idx;
                    }
                }
                n_active = new_active;
            }
        }

        exact_finishes += n_active;
        int base_id = t * TILE_T + l_start;
        for (int k = 0; k < n_active; ++k) {
            uint16_t idx = active[k];
            float score = p[idx];
            if (score > loc_tau || out_heap.count < TOP_K) {
                out_heap.push(base_id + (int)idx, score);
                if (out_heap.min_score > loc_tau) {
                    loc_tau = out_heap.min_score;
                    atomic_max_float(global_tau_bits, loc_tau);
                }
            }
        }
    }

    inline void prepare_query(const float* q, float* q_rot, int* perm, float* q_rem_norm, float& eps_q) const {
        g_sgemv(CblasRowMajor, CblasNoTrans, D_DIM, D_DIM, 1.0f, U_T, D_DIM, q, 1, 0.0f, q_rot, 1);
        float prio[D_DIM];
        double q_sq = 0.0;
        for (int j = 0; j < D_DIM; ++j) {
            perm[j] = j;
            prio[j] = std::abs(q_rot[j]) * sigmas[j];
            q_sq += (double)q[j] * (double)q[j];
        }
        std::sort(perm, perm + D_DIM, [&](int a, int b) { return prio[a] > prio[b]; });
        double suf = 0.0;
        for (int s = D_DIM - 1; s >= 0; --s) {
            double v = (double)q_rot[perm[s]];
            suf += v * v;
            q_rem_norm[s] = (float)std::sqrt(suf * (1.0 + 1e-5));
        }
        eps_q = 2e-4f * (float)std::sqrt(q_sq);
    }

    std::vector<Candidate> query_one(const float* q, uint64_t& exact_finishes, double& avg_cols) {
        alignas(64) float q_rot[D_DIM];
        alignas(64) int perm[D_DIM];
        alignas(64) float q_rem_norm[D_DIM];
        float eps_q = 0.0f;
        prepare_query(q, q_rot, perm, q_rem_norm, eps_q);

        TopKHeap seed_heap;
        int stride = N_VEC / 64;
        for (int s = 0; s < 64; ++s) {
            int idx = s * stride;
            seed_heap.push(idx, dot_fp32_768(q, X + (size_t)idx * D_DIM));
        }
        std::atomic<uint32_t> global_tau_bits;
        atomic_store_float(global_tau_bits, seed_heap.min_score);

        TopKHeap thr_heaps[NUM_THREADS];
        std::atomic<uint64_t> tot_touches{0}, tot_fin{64};

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            TopKHeap& h = thr_heaps[tid];
            uint64_t lt = 0, lf = 0;
            #pragma omp for schedule(dynamic, 1) nowait
            for (int t = 0; t < N_TILES; ++t) {
                int cnt = std::min(TILE_T, N_VEC - t * TILE_T);
                process_tile_range(t, 0, cnt, q_rot, perm, q_rem_norm, eps_q, global_tau_bits, h, lt, lf);
            }
            tot_touches.fetch_add(lt, std::memory_order_relaxed);
            tot_fin.fetch_add(lf, std::memory_order_relaxed);
        }

        exact_finishes = tot_fin.load();
        avg_cols = (double)tot_touches.load() / (double)N_VEC;
        std::vector<Candidate> all;
        for (int i = 0; i < seed_heap.count; ++i) all.push_back(seed_heap.items[i]);
        for (int t = 0; t < NUM_THREADS; ++t) {
            for (int i = 0; i < thr_heaps[t].count; ++i) all.push_back(thr_heaps[t].items[i]);
        }
        std::sort(all.begin(), all.end(), [](const Candidate& a, const Candidate& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.id < b.id;
        });
        std::vector<Candidate> res;
        for (const auto& c : all) {
            bool dup = false;
            for (const auto& e : res) if (e.id == c.id) { dup = true; break; }
            if (!dup) {
                res.push_back(c);
                if ((int)res.size() == TOP_K) break;
            }
        }
        return res;
    }

    std::vector<std::vector<Candidate>> query_batch8(const float* Q, uint64_t& exact_finishes, double& avg_cols) {
        alignas(64) float q_rot[BATCH_8][D_DIM];
        alignas(64) int perm[BATCH_8][D_DIM];
        alignas(64) float q_rem_norm[BATCH_8][D_DIM];
        float eps_q[BATCH_8];

        // Batch rotate Q_rot = Q * U_T^T
        g_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                BATCH_8, D_DIM, D_DIM, 1.0f, Q, D_DIM, U_T, D_DIM, 0.0f, &q_rot[0][0], D_DIM);

        TopKHeap seed_heaps[BATCH_8];
        std::atomic<uint32_t> global_tau_bits[BATCH_8];
        int stride = N_VEC / 64;

        for (int b = 0; b < BATCH_8; ++b) {
            const float* q = Q + (size_t)b * D_DIM;
            float prio[D_DIM];
            double q_sq = 0.0;
            for (int j = 0; j < D_DIM; ++j) {
                perm[b][j] = j;
                prio[j] = std::abs(q_rot[b][j]) * sigmas[j];
                q_sq += (double)q[j] * (double)q[j];
            }
            std::sort(perm[b], perm[b] + D_DIM, [&](int x, int y) { return prio[x] > prio[y]; });
            double suf = 0.0;
            for (int s = D_DIM - 1; s >= 0; --s) {
                double v = (double)q_rot[b][perm[b][s]];
                suf += v * v;
                q_rem_norm[b][s] = (float)std::sqrt(suf * (1.0 + 1e-5));
            }
            eps_q[b] = 2e-4f * (float)std::sqrt(q_sq);
            for (int s = 0; s < 64; ++s) {
                int idx = s * stride;
                seed_heaps[b].push(idx, dot_fp32_768(q, X + (size_t)idx * D_DIM));
            }
            atomic_store_float(global_tau_bits[b], seed_heaps[b].min_score);
        }

        TopKHeap thr_heaps[NUM_THREADS][BATCH_8];
        std::atomic<uint64_t> tot_touches{0}, tot_fin{BATCH_8 * 64};

        // Process all tiles 0..48: keep tile t in L3 while 8 queries x 2 halves = 16 tasks run on 12 threads
        for (int t = 0; t < N_TILES; ++t) {
            int cnt = std::min(TILE_T, N_VEC - t * TILE_T);
            int half = (cnt + 1) / 2;
            half = (half + 7) & ~7;
            if (half > cnt) half = cnt;
            #pragma omp parallel
            {
                int tid = omp_get_thread_num();
                uint64_t lt = 0, lf = 0;
                #pragma omp for schedule(dynamic, 1) nowait
                for (int task = 0; task < BATCH_8 * 2; ++task) {
                    int b = task >> 1;
                    int h_idx = task & 1;
                    int l0 = (h_idx == 0) ? 0 : half;
                    int l1 = (h_idx == 0) ? half : cnt;
                    if (l0 < l1) {
                        process_tile_range(t, l0, l1, q_rot[b], perm[b], q_rem_norm[b], eps_q[b],
                                           global_tau_bits[b], thr_heaps[tid][b], lt, lf);
                    }
                }
                tot_touches.fetch_add(lt, std::memory_order_relaxed);
                tot_fin.fetch_add(lf, std::memory_order_relaxed);
            }
        }

        exact_finishes = tot_fin.load();
        avg_cols = (double)tot_touches.load() / (double)(BATCH_8 * N_VEC);
        std::vector<std::vector<Candidate>> out(BATCH_8);
        for (int b = 0; b < BATCH_8; ++b) {
            std::vector<Candidate> all;
            for (int i = 0; i < seed_heaps[b].count; ++i) all.push_back(seed_heaps[b].items[i]);
            for (int t = 0; t < NUM_THREADS; ++t) {
                for (int i = 0; i < thr_heaps[t][b].count; ++i) all.push_back(thr_heaps[t][b].items[i]);
            }
            std::sort(all.begin(), all.end(), [](const Candidate& a, const Candidate& c) {
                if (a.score != c.score) return a.score > c.score;
                return a.id < c.id;
            });
            for (const auto& c : all) {
                bool dup = false;
                for (const auto& e : out[b]) if (e.id == c.id) { dup = true; break; }
                if (!dup) {
                    out[b].push_back(c);
                    if ((int)out[b].size() == TOP_K) break;
                }
            }
        }
        return out;
    }
};

// ============================================================================
// Benchmark Driver for One Spectrum
// ============================================================================
struct SpectrumReport {
    double alpha;
    std::vector<RunResult> results;
};

static SpectrumReport run_spectrum(double alpha, uint64_t seed) {
    std::cout << "\n============================================================\n";
    std::cout << "Generating Dataset alpha=" << alpha << " (N=" << N_VEC << ", D=" << D_DIM << ")\n";
    std::cout << "============================================================\n";
    double t_gen0 = now_ms();
    Dataset ds = generate_dataset(alpha, seed);
    std::cout << "Dataset + PCA + GT ready in " << std::fixed << std::setprecision(1) << (now_ms() - t_gen0) << " ms\n";

    double raw_x_mb = (double)ds.X.bytes() / (1024.0 * 1024.0);
    SpectrumReport rep;
    rep.alpha = alpha;

    // --- B1 ---
    {
        B1Engine b1;
        b1.init(ds);
        // Warmup
        for (int w = 0; w < N_WARMUP; ++w) b1.query_one(ds.Q_warmup.data() + (size_t)w * D_DIM);
        std::vector<double> times1(N_QUERIES);
        std::vector<std::vector<Candidate>> preds1(N_QUERIES);
        for (int q = 0; q < N_QUERIES; ++q) {
            double t0 = now_ms();
            preds1[q] = b1.query_one(ds.Q_test.data() + (size_t)q * D_DIM);
            times1[q] = now_ms() - t0;
        }
        RunResult r1;
        r1.method = "B1_OpenBLAS";
        r1.batch_size = 1;
        compute_latency_stats(times1, r1.median_ms, r1.p95_ms);
        r1.index_mem_mb = 0.0;
        r1.total_mem_mb = raw_x_mb;
        verify_results(ds, preds1, r1.recall_pct, r1.max_score_err, r1.valid);
        rep.results.push_back(r1);

        // B=8
        b1.query_batch8(ds.Q_warmup.data());
        std::vector<double> times8(N_QUERIES / BATCH_8);
        std::vector<std::vector<Candidate>> preds8(N_QUERIES);
        for (int b = 0; b < N_QUERIES / BATCH_8; ++b) {
            double t0 = now_ms();
            auto res = b1.query_batch8(ds.Q_test.data() + (size_t)b * BATCH_8 * D_DIM);
            times8[b] = (now_ms() - t0) / (double)BATCH_8;
            for (int k = 0; k < BATCH_8; ++k) preds8[b * BATCH_8 + k] = std::move(res[k]);
        }
        RunResult r8 = r1;
        r8.batch_size = 8;
        compute_latency_stats(times8, r8.median_ms, r8.p95_ms);
        verify_results(ds, preds8, r8.recall_pct, r8.max_score_err, r8.valid);
        rep.results.push_back(r8);
    }

    // --- B2 (r=32 and r=64) ---
    for (int r : {32, 64}) {
        B2Engine b2;
        b2.init(ds, r);
        uint64_t dummy_rr = 0;
        for (int w = 0; w < N_WARMUP; ++w) b2.query_one(ds.Q_warmup.data() + (size_t)w * D_DIM, dummy_rr);

        std::vector<double> times1(N_QUERIES);
        std::vector<std::vector<Candidate>> preds1(N_QUERIES);
        uint64_t sum_rr1 = 0;
        for (int q = 0; q < N_QUERIES; ++q) {
            uint64_t rr = 0;
            double t0 = now_ms();
            preds1[q] = b2.query_one(ds.Q_test.data() + (size_t)q * D_DIM, rr);
            times1[q] = now_ms() - t0;
            sum_rr1 += rr;
        }
        RunResult r1;
        r1.method = "B2_PCA_r" + std::to_string(r);
        r1.batch_size = 1;
        compute_latency_stats(times1, r1.median_ms, r1.p95_ms);
        r1.rerank_pct = 100.0 * (double)sum_rr1 / (double)((uint64_t)N_QUERIES * N_VEC);
        r1.prune_pct = 100.0 - r1.rerank_pct;
        r1.index_mem_mb = b2.index_mem_mb();
        r1.total_mem_mb = r1.index_mem_mb + raw_x_mb;
        r1.build_ms = b2.build_ms;
        verify_results(ds, preds1, r1.recall_pct, r1.max_score_err, r1.valid);
        rep.results.push_back(r1);

        b2.query_batch8(ds.Q_warmup.data(), dummy_rr);
        std::vector<double> times8(N_QUERIES / BATCH_8);
        std::vector<std::vector<Candidate>> preds8(N_QUERIES);
        uint64_t sum_rr8 = 0;
        for (int b = 0; b < N_QUERIES / BATCH_8; ++b) {
            uint64_t rr = 0;
            double t0 = now_ms();
            auto res = b2.query_batch8(ds.Q_test.data() + (size_t)b * BATCH_8 * D_DIM, rr);
            times8[b] = (now_ms() - t0) / (double)BATCH_8;
            sum_rr8 += rr;
            for (int k = 0; k < BATCH_8; ++k) preds8[b * BATCH_8 + k] = std::move(res[k]);
        }
        RunResult r8 = r1;
        r8.batch_size = 8;
        compute_latency_stats(times8, r8.median_ms, r8.p95_ms);
        r8.rerank_pct = 100.0 * (double)sum_rr8 / (double)((uint64_t)N_QUERIES * N_VEC);
        r8.prune_pct = 100.0 - r8.rerank_pct;
        verify_results(ds, preds8, r8.recall_pct, r8.max_score_err, r8.valid);
        rep.results.push_back(r8);
    }

    // --- B3 (Int8 asymmetric) ---
    {
        B3Engine b3;
        b3.init(ds);
        uint64_t dummy_rr = 0;
        for (int w = 0; w < N_WARMUP; ++w) b3.query_one(ds.Q_warmup.data() + (size_t)w * D_DIM, dummy_rr);

        std::vector<double> times1(N_QUERIES);
        std::vector<std::vector<Candidate>> preds1(N_QUERIES);
        uint64_t sum_rr1 = 0;
        for (int q = 0; q < N_QUERIES; ++q) {
            uint64_t rr = 0;
            double t0 = now_ms();
            preds1[q] = b3.query_one(ds.Q_test.data() + (size_t)q * D_DIM, rr);
            times1[q] = now_ms() - t0;
            sum_rr1 += rr;
        }
        RunResult r1;
        r1.method = "B3_Int8_Asym";
        r1.batch_size = 1;
        compute_latency_stats(times1, r1.median_ms, r1.p95_ms);
        r1.rerank_pct = 100.0 * (double)sum_rr1 / (double)((uint64_t)N_QUERIES * N_VEC);
        r1.prune_pct = 100.0 - r1.rerank_pct;
        r1.index_mem_mb = b3.index_mem_mb();
        r1.total_mem_mb = r1.index_mem_mb + raw_x_mb;
        r1.build_ms = b3.build_ms;
        verify_results(ds, preds1, r1.recall_pct, r1.max_score_err, r1.valid);
        rep.results.push_back(r1);

        b3.query_batch8(ds.Q_warmup.data(), dummy_rr);
        std::vector<double> times8(N_QUERIES / BATCH_8);
        std::vector<std::vector<Candidate>> preds8(N_QUERIES);
        uint64_t sum_rr8 = 0;
        for (int b = 0; b < N_QUERIES / BATCH_8; ++b) {
            uint64_t rr = 0;
            double t0 = now_ms();
            auto res = b3.query_batch8(ds.Q_test.data() + (size_t)b * BATCH_8 * D_DIM, rr);
            times8[b] = (now_ms() - t0) / (double)BATCH_8;
            sum_rr8 += rr;
            for (int k = 0; k < BATCH_8; ++k) preds8[b * BATCH_8 + k] = std::move(res[k]);
        }
        RunResult r8 = r1;
        r8.batch_size = 8;
        compute_latency_stats(times8, r8.median_ms, r8.p95_ms);
        r8.rerank_pct = 100.0 * (double)sum_rr8 / (double)((uint64_t)N_QUERIES * N_VEC);
        r8.prune_pct = 100.0 - r8.rerank_pct;
        verify_results(ds, preds8, r8.recall_pct, r8.max_score_err, r8.valid);
        rep.results.push_back(r8);
    }

    // --- M1 (Two-Level Centroid-Residual) ---
    {
        M1Engine m1;
        m1.init(ds);
        uint64_t dummy_rr = 0, dummy_sk = 0;
        for (int w = 0; w < N_WARMUP; ++w) m1.query_one(ds.Q_warmup.data() + (size_t)w * D_DIM, dummy_rr, dummy_sk);

        std::vector<double> times1(N_QUERIES);
        std::vector<std::vector<Candidate>> preds1(N_QUERIES);
        uint64_t sum_rr1 = 0, sum_sk1 = 0;
        for (int q = 0; q < N_QUERIES; ++q) {
            uint64_t rr = 0, sk = 0;
            double t0 = now_ms();
            preds1[q] = m1.query_one(ds.Q_test.data() + (size_t)q * D_DIM, rr, sk);
            times1[q] = now_ms() - t0;
            sum_rr1 += rr;
            sum_sk1 += sk;
        }
        RunResult r1;
        r1.method = "M1_Centroid_Resid";
        r1.batch_size = 1;
        compute_latency_stats(times1, r1.median_ms, r1.p95_ms);
        r1.rerank_pct = 100.0 * (double)sum_rr1 / (double)((uint64_t)N_QUERIES * N_VEC);
        r1.prune_pct = 100.0 - r1.rerank_pct;
        r1.extra_name = "cluster_skip_pct";
        r1.extra_metric = 100.0 * (double)sum_sk1 / (double)((uint64_t)N_QUERIES * m1.non_empty_clusters);
        r1.index_mem_mb = m1.index_mem_mb();
        r1.total_mem_mb = r1.index_mem_mb + raw_x_mb;
        r1.build_ms = m1.build_ms;
        verify_results(ds, preds1, r1.recall_pct, r1.max_score_err, r1.valid);
        rep.results.push_back(r1);

        m1.query_batch8(ds.Q_warmup.data(), dummy_rr, dummy_sk);
        std::vector<double> times8(N_QUERIES / BATCH_8);
        std::vector<std::vector<Candidate>> preds8(N_QUERIES);
        uint64_t sum_rr8 = 0, sum_sk8 = 0;
        for (int b = 0; b < N_QUERIES / BATCH_8; ++b) {
            uint64_t rr = 0, sk = 0;
            double t0 = now_ms();
            auto res = m1.query_batch8(ds.Q_test.data() + (size_t)b * BATCH_8 * D_DIM, rr, sk);
            times8[b] = (now_ms() - t0) / (double)BATCH_8;
            sum_rr8 += rr;
            sum_sk8 += sk;
            for (int k = 0; k < BATCH_8; ++k) preds8[b * BATCH_8 + k] = std::move(res[k]);
        }
        RunResult r8 = r1;
        r8.batch_size = 8;
        compute_latency_stats(times8, r8.median_ms, r8.p95_ms);
        r8.rerank_pct = 100.0 * (double)sum_rr8 / (double)((uint64_t)N_QUERIES * N_VEC);
        r8.prune_pct = 100.0 - r8.rerank_pct;
        r8.extra_metric = 100.0 * (double)sum_sk8 / (double)((uint64_t)N_QUERIES * m1.non_empty_clusters);
        verify_results(ds, preds8, r8.recall_pct, r8.max_score_err, r8.valid);
        rep.results.push_back(r8);
    }

    // --- M2 (Variance-Matched Mixed-Bitwidth) ---
    {
        M2Engine m2;
        m2.init(ds);
        uint64_t dummy_rr = 0;
        for (int w = 0; w < N_WARMUP; ++w) m2.query_one(ds.Q_warmup.data() + (size_t)w * D_DIM, dummy_rr);

        std::vector<double> times1(N_QUERIES);
        std::vector<std::vector<Candidate>> preds1(N_QUERIES);
        uint64_t sum_rr1 = 0;
        for (int q = 0; q < N_QUERIES; ++q) {
            uint64_t rr = 0;
            double t0 = now_ms();
            preds1[q] = m2.query_one(ds.Q_test.data() + (size_t)q * D_DIM, rr);
            times1[q] = now_ms() - t0;
            sum_rr1 += rr;
        }
        RunResult r1;
        r1.method = "M2_Mixed_8_4";
        r1.batch_size = 1;
        compute_latency_stats(times1, r1.median_ms, r1.p95_ms);
        r1.rerank_pct = 100.0 * (double)sum_rr1 / (double)((uint64_t)N_QUERIES * N_VEC);
        r1.prune_pct = 100.0 - r1.rerank_pct;
        r1.index_mem_mb = m2.index_mem_mb();
        r1.total_mem_mb = r1.index_mem_mb + raw_x_mb;
        r1.build_ms = m2.build_ms;
        verify_results(ds, preds1, r1.recall_pct, r1.max_score_err, r1.valid);
        rep.results.push_back(r1);

        m2.query_batch8(ds.Q_warmup.data(), dummy_rr);
        std::vector<double> times8(N_QUERIES / BATCH_8);
        std::vector<std::vector<Candidate>> preds8(N_QUERIES);
        uint64_t sum_rr8 = 0;
        for (int b = 0; b < N_QUERIES / BATCH_8; ++b) {
            uint64_t rr = 0;
            double t0 = now_ms();
            auto res = m2.query_batch8(ds.Q_test.data() + (size_t)b * BATCH_8 * D_DIM, rr);
            times8[b] = (now_ms() - t0) / (double)BATCH_8;
            sum_rr8 += rr;
            for (int k = 0; k < BATCH_8; ++k) preds8[b * BATCH_8 + k] = std::move(res[k]);
        }
        RunResult r8 = r1;
        r8.batch_size = 8;
        compute_latency_stats(times8, r8.median_ms, r8.p95_ms);
        r8.rerank_pct = 100.0 * (double)sum_rr8 / (double)((uint64_t)N_QUERIES * N_VEC);
        r8.prune_pct = 100.0 - r8.rerank_pct;
        verify_results(ds, preds8, r8.recall_pct, r8.max_score_err, r8.valid);
        rep.results.push_back(r8);
    }

    // --- M3 (Tiled SoA Query-Adaptive Coordinate Pruning) ---
    {
        M3Engine m3;
        m3.init(ds);
        uint64_t dummy_fin = 0;
        double dummy_cols = 0.0;
        for (int w = 0; w < N_WARMUP; ++w) m3.query_one(ds.Q_warmup.data() + (size_t)w * D_DIM, dummy_fin, dummy_cols);

        std::vector<double> times1(N_QUERIES);
        std::vector<std::vector<Candidate>> preds1(N_QUERIES);
        uint64_t sum_fin1 = 0;
        double sum_cols1 = 0.0;
        for (int q = 0; q < N_QUERIES; ++q) {
            uint64_t fin = 0;
            double cols = 0.0;
            double t0 = now_ms();
            preds1[q] = m3.query_one(ds.Q_test.data() + (size_t)q * D_DIM, fin, cols);
            times1[q] = now_ms() - t0;
            sum_fin1 += fin;
            sum_cols1 += cols;
        }
        RunResult r1;
        r1.method = "M3_Tiled_SoA";
        r1.batch_size = 1;
        compute_latency_stats(times1, r1.median_ms, r1.p95_ms);
        r1.rerank_pct = 100.0 * (double)sum_fin1 / (double)((uint64_t)N_QUERIES * N_VEC);
        r1.prune_pct = 100.0 - r1.rerank_pct;
        r1.extra_name = "avg_cols";
        r1.extra_metric = sum_cols1 / (double)N_QUERIES;
        r1.index_mem_mb = m3.index_mem_mb(); // replaces raw X
        r1.total_mem_mb = m3.index_mem_mb();
        r1.build_ms = m3.build_ms;
        verify_results(ds, preds1, r1.recall_pct, r1.max_score_err, r1.valid);
        rep.results.push_back(r1);

        m3.query_batch8(ds.Q_warmup.data(), dummy_fin, dummy_cols);
        std::vector<double> times8(N_QUERIES / BATCH_8);
        std::vector<std::vector<Candidate>> preds8(N_QUERIES);
        uint64_t sum_fin8 = 0;
        double sum_cols8 = 0.0;
        for (int b = 0; b < N_QUERIES / BATCH_8; ++b) {
            uint64_t fin = 0;
            double cols = 0.0;
            double t0 = now_ms();
            auto res = m3.query_batch8(ds.Q_test.data() + (size_t)b * BATCH_8 * D_DIM, fin, cols);
            times8[b] = (now_ms() - t0) / (double)BATCH_8;
            sum_fin8 += fin;
            sum_cols8 += cols;
            for (int k = 0; k < BATCH_8; ++k) preds8[b * BATCH_8 + k] = std::move(res[k]);
        }
        RunResult r8 = r1;
        r8.batch_size = 8;
        compute_latency_stats(times8, r8.median_ms, r8.p95_ms);
        r8.rerank_pct = 100.0 * (double)sum_fin8 / (double)((uint64_t)N_QUERIES * N_VEC);
        r8.prune_pct = 100.0 - r8.rerank_pct;
        r8.extra_metric = sum_cols8 / (double)(N_QUERIES / BATCH_8);
        verify_results(ds, preds8, r8.recall_pct, r8.max_score_err, r8.valid);
        rep.results.push_back(r8);
    }

    // Print summary table for this spectrum
    std::cout << std::left << std::setw(20) << "Method"
              << std::right << std::setw(4) << "B"
              << std::setw(10) << "Med(ms)"
              << std::setw(10) << "P95(ms)"
              << std::setw(10) << "Rerank%"
              << std::setw(10) << "IdxMB"
              << std::setw(10) << "BuildMs"
              << std::setw(10) << "Recall%"
              << std::setw(11) << "MaxErr"
              << "  Status / Extra\n";
    for (const auto& r : rep.results) {
        std::cout << std::left << std::setw(20) << r.method
                  << std::right << std::setw(4) << r.batch_size
                  << std::setw(10) << std::fixed << std::setprecision(3) << r.median_ms
                  << std::setw(10) << std::fixed << std::setprecision(3) << r.p95_ms
                  << std::setw(10) << std::fixed << std::setprecision(2) << r.rerank_pct
                  << std::setw(10) << std::fixed << std::setprecision(1) << r.index_mem_mb
                  << std::setw(10) << std::fixed << std::setprecision(1) << r.build_ms
                  << std::setw(10) << std::fixed << std::setprecision(2) << r.recall_pct
                  << std::setw(11) << std::scientific << std::setprecision(2) << r.max_score_err
                  << "  " << (r.valid ? "VALID" : "INVALID");
        if (!r.extra_name.empty()) {
            std::cout << " (" << r.extra_name << "=" << std::fixed << std::setprecision(1) << r.extra_metric << ")";
        }
        std::cout << "\n";
    }

    return rep;
}

int main() {
    if (!load_openblas()) return 1;
    omp_set_num_threads(NUM_THREADS);
    g_set_blas_threads(NUM_THREADS);

    std::vector<SpectrumReport> reports;
    reports.push_back(run_spectrum(1.5, 1001ULL));
    reports.push_back(run_spectrum(1.0, 2002ULL));
    reports.push_back(run_spectrum(0.0, 3003ULL));

    // Write results.json
    const std::string json_path =
        "C:\\Users\\Het\\.gemini\\antigravity\\scratch\\research-vault\\notes\\ultra-loop\\2026-12-29-exact-mips\\results.json";
    std::ofstream jf(json_path);
    jf << "{\n"
       << "  \"config\": {\n"
       << "    \"N\": " << N_VEC << ",\n"
       << "    \"D\": " << D_DIM << ",\n"
       << "    \"k\": " << TOP_K << ",\n"
       << "    \"threads\": " << NUM_THREADS << ",\n"
       << "    \"n_queries\": " << N_QUERIES << ",\n"
       << "    \"tie_tol\": " << TIE_TOL << "\n"
       << "  },\n"
       << "  \"spectra\": [\n";
    for (size_t s = 0; s < reports.size(); ++s) {
        const auto& rep = reports[s];
        jf << "    {\n"
           << "      \"alpha\": " << std::fixed << std::setprecision(1) << rep.alpha << ",\n"
           << "      \"runs\": [\n";
        for (size_t i = 0; i < rep.results.size(); ++i) {
            const auto& r = rep.results[i];
            jf << "        {\n"
               << "          \"method\": \"" << r.method << "\",\n"
               << "          \"batch_size\": " << r.batch_size << ",\n"
               << "          \"median_ms\": " << std::fixed << std::setprecision(4) << r.median_ms << ",\n"
               << "          \"p95_ms\": " << std::fixed << std::setprecision(4) << r.p95_ms << ",\n"
               << "          \"rerank_pct\": " << std::fixed << std::setprecision(4) << r.rerank_pct << ",\n"
               << "          \"prune_pct\": " << std::fixed << std::setprecision(4) << r.prune_pct << ",\n";
            if (!r.extra_name.empty()) {
                jf << "          \"" << r.extra_name << "\": " << std::fixed << std::setprecision(4) << r.extra_metric << ",\n";
            }
            jf << "          \"index_mem_mb\": " << std::fixed << std::setprecision(2) << r.index_mem_mb << ",\n"
               << "          \"total_mem_mb\": " << std::fixed << std::setprecision(2) << r.total_mem_mb << ",\n"
               << "          \"build_ms\": " << std::fixed << std::setprecision(2) << r.build_ms << ",\n"
               << "          \"recall_pct\": " << std::fixed << std::setprecision(2) << r.recall_pct << ",\n"
               << "          \"max_score_err\": " << std::scientific << std::setprecision(3) << r.max_score_err << ",\n"
               << "          \"valid\": " << (r.valid ? "true" : "false") << "\n"
               << "        }" << (i + 1 < rep.results.size() ? "," : "") << "\n";
        }
        jf << "      ]\n"
           << "    }" << (s + 1 < reports.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();
    std::cout << "\nSaved results to " << json_path << "\n";
    return 0;
}
