// test_invert_mips.cpp
// H2 Execution Falsifier for Hunt Cards I1 (Clip-4 + Inverted Excess) and I2 (Centered-Tail Bit-Split Int8)
// Reuses exact dataset generation, OpenBLAS loader, B3_Int8_Asym baseline, and verification from bench_exact_mips.cpp
// Config: N=50000, D=768, k=10, 12 threads, 64 queries, alpha in {1.0, 0.0}, B in {1, 8}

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
#include <random>
#include <string>
#include <vector>

static const int CblasRowMajor = 101;
static const int CblasNoTrans = 111;
static const int CblasTrans = 112;
static const int LAPACK_ROW_MAJOR = 101;

using cblas_sgemm_fn = void (*)(int Order, int TransA, int TransB,
                                int M, int N, int K,
                                float alpha, const float* A, int lda,
                                const float* B, int ldb,
                                float beta, float* C, int ldc);
using set_threads_fn = void (*)(int);

static cblas_sgemm_fn g_sgemm = nullptr;
static set_threads_fn g_set_blas_threads = nullptr;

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
    g_set_blas_threads = reinterpret_cast<set_threads_fn>(reinterpret_cast<void*>(GetProcAddress(h, "scipy_openblas_set_num_threads")));
    if (!g_sgemm) g_sgemm = reinterpret_cast<cblas_sgemm_fn>(reinterpret_cast<void*>(GetProcAddress(h, "cblas_sgemm")));
    if (!g_set_blas_threads) g_set_blas_threads = reinterpret_cast<set_threads_fn>(reinterpret_cast<void*>(GetProcAddress(h, "openblas_set_num_threads")));
    return g_sgemm && g_set_blas_threads;
}

static constexpr int N_VEC = 50000;
static constexpr int D_DIM = 768;
static constexpr int TOP_K = 10;
static constexpr int NUM_THREADS = 12;
static constexpr int N_WARMUP = 8;
static constexpr int N_QUERIES = 64;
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

struct Candidate {
    float score;
    int32_t id;
};

struct TopKHeap {
    Candidate items[TOP_K];
    int count = 0;
    float min_score = -1e30f;

    inline void clear() { count = 0; min_score = -1e30f; }

    inline void push(int32_t id, float score) {
        if (count < TOP_K) {
            items[count++] = {score, id};
            if (count == TOP_K) {
                std::make_heap(items, items + TOP_K, [](const Candidate& a, const Candidate& b) {
                    return a.score > b.score;
                });
                min_score = items[0].score;
            }
        } else if (score > items[0].score) {
            items[0] = {score, id};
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

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_hadd_epi32(sum, sum);
    sum = _mm_hadd_epi32(sum, sum);
    return _mm_cvtsi128_si32(sum);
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

static inline uint16_t float_to_fp16_up(float v) {
    if (v <= 0.0f) return 0;
    uint16_t h = _cvtss_sh(v, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
    float back = _cvtsh_ss(h);
    if (back < v && h < 0x7bff) h += 1;
    return h;
}

static inline float fp16_to_float(uint16_t h) {
    return _cvtsh_ss(h);
}

struct Dataset {
    double alpha = 0.0;
    AlignedBuf<float> X;
    AlignedBuf<float> Q_warmup;
    AlignedBuf<float> Q_test;
    std::vector<std::vector<Candidate>> gt_test;
    std::vector<float> gt_tau;
};

static Dataset generate_dataset(double alpha, uint64_t seed) {
    Dataset ds;
    ds.alpha = alpha;
    ds.X.resize((size_t)N_VEC * D_DIM);
    ds.Q_warmup.resize((size_t)N_WARMUP * D_DIM);
    ds.Q_test.resize((size_t)N_QUERIES * D_DIM);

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

    std::vector<float> sig(D_DIM);
    for (int j = 0; j < D_DIM; ++j) {
        sig[j] = (float)std::pow((double)(j + 1), -0.5 * alpha);
    }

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
                h.push(i, dot_fp32_768(q, ds.X.data() + (size_t)i * D_DIM));
            }
        }
        TopKHeap merged;
        for (int t = 0; t < NUM_THREADS; ++t) merged.merge_from(thr_heaps[t]);
        ds.gt_test[q_idx] = merged.sorted_desc();
        ds.gt_tau[q_idx] = ds.gt_test[q_idx].back().score;
    }
    return ds;
}

static void verify_results(const Dataset& ds,
                           const std::vector<std::vector<Candidate>>& preds,
                           int& out_mismatches,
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
        if ((int)pr.size() != TOP_K) { ok = false; continue; }
        std::vector<int32_t> ids(TOP_K);
        std::vector<float> exact_scores(TOP_K);
        for (int r = 0; r < TOP_K; ++r) {
            ids[r] = pr[r].id;
            if (ids[r] < 0 || ids[r] >= N_VEC) {
                ok = false; exact_scores[r] = -1e30f;
            } else {
                exact_scores[r] = dot_fp32_768(q, ds.X.data() + (size_t)ids[r] * D_DIM);
            }
        }
        std::sort(ids.begin(), ids.end());
        for (int r = 1; r < TOP_K; ++r) if (ids[r] == ids[r - 1]) ok = false;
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
    out_mismatches = total_expected - total_hits;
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
// Baseline: B3_Int8_Asym (exact copy of bench_exact_mips.cpp B3Engine)
// ============================================================================
struct B3Meta {
    float x_min, scale, err_norm, c_norm, x_norm;
};

struct B3Engine {
    const float* X = nullptr;
    AlignedBuf<uint8_t> codes;
    AlignedBuf<B3Meta> meta;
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
                if (qv < 0) qv = 0; if (qv > 255) qv = 255;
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
        return hsum256_epi32(acc0);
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
            if (v < -127) v = -127; if (v > 127) v = 127;
            qt[j] = (int8_t)v;
            double d = (double)q[j] - (double)s_q * (double)v;
            dq_sq += d * d;
        }
        sum_q = (float)qsum;
        dq_norm = (float)(std::sqrt(dq_sq) * (1.0 + 1e-5) + 1e-6);
        q_norm = (float)std::sqrt(sq);
    }

    std::vector<Candidate> query_one(const float* q, uint64_t& reranks, uint64_t& bytes_read) {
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
        bytes_read = (uint64_t)N_VEC * (D_DIM + sizeof(B3Meta)) + reranks * (uint64_t)D_DIM * sizeof(float);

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

    std::vector<std::vector<Candidate>> query_batch8(const float* Q, uint64_t& reranks, uint64_t& bytes_read) {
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
                    int32_t di = hsum256_epi32(acc[b]);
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
        bytes_read = (uint64_t)N_VEC * (D_DIM + sizeof(B3Meta)) + reranks * (uint64_t)D_DIM * sizeof(float);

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
// Card I1: Clip-4 + Inverted Excess (4-bit on [-tau_i, tau_i] + excess + ||r_i||_2)
// tau_i = 2.4 * ||x_i||_2 / sqrt(D)
// u_ij in [0, 15] represents -tau_i + u_ij * (2*tau_i/15)
// Excess e_ij = x_ij - clip(x_ij, -tau_i, tau_i) stored in per-vector sparse list (uint16 j, float val)
//Wait: H1 card also mentioned CSC lists! Let's check:
// If we precompute <q, e_i> via CSC (iterating over ALL D dims with CSC lists) vs CSR (iterating per vector):
// With CSC: for j=0..D-1, for each (vec_id i, excess val) in col j: excess_acc[i] += q[j] * val!
//Wait: 50K * 4 bytes for excess_acc = 200KB (fits in L2 cache!) and only touches actual excess entries!
// Even better: in CSC, we don't store excess for vectors without outliers and it's vectorized or fast accumulation!
// Or CSR per vector i: even simpler and zero 200KB random write contention across threads!
// Let's check memory/bytes:
//   4-bit codes: N * 384 bytes
//   I1Meta per vector: {float x_min (-tau_i), float scale (2*tau_i/15), uint16 r_norm_fp16, uint16 c_norm_fp16, uint16 x_norm_fp16, uint16 n_excess} = 16 bytes
//   Wait: if we use CSC vs CSR, the exact same excess entries are read once per query (or once per batch of 8)!
//   Let's store CSR per vector (plus contiguous packed excess values) OR CSC! Actually, CSR per vector keeps all reads sequential per vector inside the OpenMP loop without needing an intermediate 200KB * 12threads buffer!
//   Wait: if we use FP16 or FP32 for excess val: card says x_i = c_hat^(4) + e_i + r_i, exact FP16 ||r_i||_2 ~ 0.092 ||x_i||_2.
//   If excess val is stored as FP16, then excess quantization error is absorbed into r_i too! That saves 2 bytes per excess entry (4 bytes total per excess: uint16 dim + uint16 fp16 val)!
// ============================================================================
struct I1Meta {
    float tau;         // clip threshold
    float scale;       // 2*tau / 15.0f
    uint16_t r_norm_h; // fp16 upper bound on ||r_i||_2
    uint16_t c_norm_h; // fp16 upper bound on ||u_i||_2
    uint16_t x_norm_h; // fp16 upper bound on ||x_i||_2
    uint16_t n_excess; // number of excess coordinates
    uint32_t exc_off;  // offset into CSR excess array
};

struct I1Engine {
    const float* X = nullptr;
    // Pack 4-bit codes in 384 bytes/vec: byte b stores (u_{2b} & 0xF) | ((u_{2b+1} & 0xF) << 4)
    // Even faster for AVX2 unpacking: pack 64 dims in 32 bytes where low nibbles = dims 0..31, high nibbles = dims 32..63!
    // Wait: with 32 bytes -> _mm256_and_si256(v, 0x0F) gives dims 0..31, _mm256_and_si256(_mm256_srli_epi16(v, 4), 0x0F) gives dims 32..63!
    // That's 1 load + 2 bitwise ops for 64 4-bit codes!!
    AlignedBuf<uint8_t> codes4; // N * 384 bytes
    AlignedBuf<I1Meta> meta;    // N
    AlignedBuf<uint16_t> exc_idx;
    AlignedBuf<uint16_t> exc_val_h;
    uint64_t total_excess = 0;
    double build_ms = 0.0;

    void init(const Dataset& ds) {
        double t0 = now_ms();
        X = ds.X.data();
        codes4.resize((size_t)N_VEC * (D_DIM / 2));
        meta.resize(N_VEC);

        std::vector<std::vector<uint16_t>> tmp_idx(N_VEC);
        std::vector<std::vector<uint16_t>> tmp_val(N_VEC);

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N_VEC; ++i) {
            const float* x = X + (size_t)i * D_DIM;
            double x_sq = 0.0;
            for (int j = 0; j < D_DIM; ++j) x_sq += (double)x[j] * (double)x[j];
            float x_norm = (float)std::sqrt(x_sq);
            float tau = 2.4f * x_norm / std::sqrt((float)D_DIM);
            float sc = (2.0f * tau) / 15.0f;
            float inv_sc = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;

            uint8_t* dst = codes4.data() + (size_t)i * (D_DIM / 2);
            double r_sq = 0.0, c_sq = 0.0;
            uint8_t u_tmp[D_DIM];
            for (int j = 0; j < D_DIM; ++j) {
                float xj = x[j];
                float xc = xj;
                float ex = 0.0f;
                if (xj > tau) { xc = tau; ex = xj - tau; }
                else if (xj < -tau) { xc = -tau; ex = xj + tau; }

                int u = (inv_sc > 0.0f) ? (int)std::lrint((xc + tau) * inv_sc) : 0;
                if (u < 0) u = 0; if (u > 15) u = 15;
                u_tmp[j] = (uint8_t)u;
                double c_val = -(double)tau + (double)sc * (double)u;
                double e_recon = 0.0;
                if (ex != 0.0f) {
                    uint16_t eh = _cvtss_sh(ex, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    e_recon = (double)_cvtsh_ss(eh);
                    tmp_idx[i].push_back((uint16_t)j);
                    tmp_val[i].push_back(eh);
                }
                double rj = (double)xj - c_val - e_recon;
                r_sq += rj * rj;
                c_sq += (double)u * (double)u;
            }
            // Pack 64 dims -> 32 bytes: low nibble = j+0..31, high nibble = j+32..63
            for (int g = 0; g < D_DIM; g += 64) {
                uint8_t* out32 = dst + (g / 2);
                for (int k = 0; k < 32; ++k) {
                    out32[k] = (uint8_t)(u_tmp[g + k] | (u_tmp[g + 32 + k] << 4));
                }
            }
            meta[i].tau = tau;
            meta[i].scale = sc;
            meta[i].r_norm_h = float_to_fp16_up((float)(std::sqrt(r_sq) * (1.0 + 1e-5) + 1e-6));
            meta[i].c_norm_h = float_to_fp16_up((float)(std::sqrt(c_sq) * (1.0 + 1e-5) + 1e-6));
            meta[i].x_norm_h = float_to_fp16_up((float)(x_norm * (1.0 + 1e-5) + 1e-6));
            meta[i].n_excess = (uint16_t)tmp_idx[i].size();
        }

        uint64_t off = 0;
        for (int i = 0; i < N_VEC; ++i) {
            meta[i].exc_off = (uint32_t)off;
            off += meta[i].n_excess;
        }
        total_excess = off;
        exc_idx.resize((size_t)off);
        exc_val_h.resize((size_t)off);
        for (int i = 0; i < N_VEC; ++i) {
            uint32_t o = meta[i].exc_off;
            for (size_t k = 0; k < tmp_idx[i].size(); ++k) {
                exc_idx[o + k] = tmp_idx[i][k];
                exc_val_h[o + k] = tmp_val[i][k];
            }
        }
        build_ms = now_ms() - t0;
    }

    static inline int32_t dot_u4_i8_768(const uint8_t* p4, const int8_t* qt) {
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        for (int g = 0; g < D_DIM; g += 64) {
            __m256i packed = _mm256_loadu_si256((const __m256i*)(p4 + (g >> 1)));
            __m256i lo4 = _mm256_and_si256(packed, mask0f);
            __m256i hi4 = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);
            __m256i q0 = _mm256_loadu_si256((const __m256i*)(qt + g));
            __m256i q1 = _mm256_loadu_si256((const __m256i*)(qt + g + 32));
            // maddubs_epi16(uint8, int8) -> int16 pairs, then madd_epi16(..., 1) -> int32!
            // Note max product per byte = 15 * 127 = 1905, sum of 2 = 3810 < 32767 (NO int16 overflow!)
            __m256i p0 = _mm256_maddubs_epi16(lo4, q0);
            __m256i p1 = _mm256_maddubs_epi16(hi4, q1);
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, _mm256_set1_epi16(1)));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, _mm256_set1_epi16(1)));
        }
        return hsum256_epi32(_mm256_add_epi32(acc0, acc1));
    }

    std::vector<Candidate> query_one(const float* q, uint64_t& reranks, uint64_t& bytes_read) {
        alignas(64) int8_t qt[D_DIM];
        float s_q, sum_q, dq_norm, q_norm;
        B3Engine::quantize_query(q, qt, s_q, sum_q, dq_norm, q_norm);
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
                int32_t di = dot_u4_i8_768(codes4.data() + (size_t)i * (D_DIM / 2), qt);
                const I1Meta& m = meta[i];
                // Compute excess inner product <q, e_i>
                float ex_dot = 0.0f;
                uint32_t off = m.exc_off;
                uint16_t ne = m.n_excess;
                for (uint16_t k = 0; k < ne; ++k) {
                    ex_dot += q[exc_idx[off + k]] * fp16_to_float(exc_val_h[off + k]);
                }
                float r_norm = fp16_to_float(m.r_norm_h);
                float c_norm = fp16_to_float(m.c_norm_h);
                float x_norm = fp16_to_float(m.x_norm_h);
                float ub = -m.tau * sum_q + (m.scale * s_q) * (float)di + ex_dot
                         + m.scale * dq_norm * c_norm
                         + q_norm * r_norm + eps_q * x_norm + 1e-5f;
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
        bytes_read = (uint64_t)N_VEC * ((D_DIM / 2) + sizeof(I1Meta))
                   + total_excess * 4ULL
                   + reranks * (uint64_t)D_DIM * sizeof(float);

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

    std::vector<std::vector<Candidate>> query_batch8(const float* Q, uint64_t& reranks, uint64_t& bytes_read) {
        alignas(64) int8_t qt[BATCH_8][D_DIM];
        float s_q[BATCH_8], sum_q[BATCH_8], dq_norm[BATCH_8], q_norm[BATCH_8], eps_q[BATCH_8];
        std::atomic<uint32_t> global_tau_bits[BATCH_8];
        TopKHeap seed_heaps[BATCH_8];
        int stride = N_VEC / 64;

        for (int b = 0; b < BATCH_8; ++b) {
            const float* q = Q + (size_t)b * D_DIM;
            B3Engine::quantize_query(q, qt[b], s_q[b], sum_q[b], dq_norm[b], q_norm[b]);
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
            const __m256i mask0f = _mm256_set1_epi8(0x0F);
            const __m256i ones16 = _mm256_set1_epi16(1);

            #pragma omp for schedule(dynamic, 1024) nowait
            for (int i = 0; i < N_VEC; ++i) {
                if ((i & 63) == 0) {
                    for (int b = 0; b < BATCH_8; ++b) {
                        float g = atomic_load_float(global_tau_bits[b]);
                        if (g > loc_tau[b]) loc_tau[b] = g;
                    }
                }
                const uint8_t* p4 = codes4.data() + (size_t)i * (D_DIM / 2);
                __m256i acc[BATCH_8];
                for (int b = 0; b < BATCH_8; ++b) acc[b] = _mm256_setzero_si256();
                for (int g = 0; g < D_DIM; g += 64) {
                    __m256i packed = _mm256_loadu_si256((const __m256i*)(p4 + (g >> 1)));
                    __m256i lo4 = _mm256_and_si256(packed, mask0f);
                    __m256i hi4 = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);
                    for (int b = 0; b < BATCH_8; ++b) {
                        __m256i q0 = _mm256_loadu_si256((const __m256i*)(qt[b] + g));
                        __m256i q1 = _mm256_loadu_si256((const __m256i*)(qt[b] + g + 32));
                        __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo4, q0), ones16);
                        __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi4, q1), ones16);
                        acc[b] = _mm256_add_epi32(acc[b], _mm256_add_epi32(s0, s1));
                    }
                }
                const I1Meta& m = meta[i];
                float ex_dot[BATCH_8] = {0};
                uint32_t off = m.exc_off;
                uint16_t ne = m.n_excess;
                for (uint16_t k = 0; k < ne; ++k) {
                    uint16_t idx = exc_idx[off + k];
                    float val = fp16_to_float(exc_val_h[off + k]);
                    for (int b = 0; b < BATCH_8; ++b) {
                        ex_dot[b] += Q[(size_t)b * D_DIM + idx] * val;
                    }
                }
                float r_norm = fp16_to_float(m.r_norm_h);
                float c_norm = fp16_to_float(m.c_norm_h);
                float x_norm = fp16_to_float(m.x_norm_h);

                for (int b = 0; b < BATCH_8; ++b) {
                    int32_t di = hsum256_epi32(acc[b]);
                    float ub = -m.tau * sum_q[b] + (m.scale * s_q[b]) * (float)di + ex_dot[b]
                             + m.scale * dq_norm[b] * c_norm
                             + q_norm[b] * r_norm + eps_q[b] * x_norm + 1e-5f;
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
        bytes_read = (uint64_t)N_VEC * ((D_DIM / 2) + sizeof(I1Meta))
                   + total_excess * 4ULL
                   + reranks * (uint64_t)D_DIM * sizeof(float);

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
// Card I2: Centered-Tail Bit-Split Int8
// Stage 1: scan top m=4 bits u^(4) in [0,15] (centered at mu_4 = 7.5: x_hat_4 = x_min + s_i*(16*h + 7.5))
//          with exact ||r^(4)||_2 bound.
// Stage 2: for survivors of Stage 1, read bit 3 (5th bitplane, D/8 = 96 bytes) to refine to m=5 (mu_5 = 3.5)
//          with ||r^(5)||_2 bound.
// Stage 3: for survivors of Stage 2, exact FP32 rerank!
// ============================================================================
struct I2Meta {
    float x_min;
    float scale;
    uint16_t r4_norm_h;
    uint16_t r5_norm_h;
    uint16_t c4_norm_h;
    uint16_t c5_norm_h;
    uint16_t x_norm_h;
    uint16_t pad;
};

struct I2Engine {
    const float* X = nullptr;
    AlignedBuf<uint8_t> codes4; // N * 384 bytes (top 4 bits, packed 64 dims -> 32 bytes)
    AlignedBuf<uint8_t> bit5;   // N * 96 bytes (bit 3 of uint8 code, 1 bit per dim)
    AlignedBuf<I2Meta> meta;    // N * 20 bytes
    double build_ms = 0.0;

    void init(const Dataset& ds) {
        double t0 = now_ms();
        X = ds.X.data();
        codes4.resize((size_t)N_VEC * (D_DIM / 2));
        bit5.resize((size_t)N_VEC * (D_DIM / 8));
        meta.resize(N_VEC);

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N_VEC; ++i) {
            const float* x = X + (size_t)i * D_DIM;
            float mn = x[0], mx = x[0];
            for (int j = 1; j < D_DIM; ++j) {
                if (x[j] < mn) mn = x[j];
                if (x[j] > mx) mx = x[j];
            }
            float sc = (mx - mn) / 255.0f;
            float inv_sc = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
            uint8_t u4[D_DIM], b5[D_DIM];
            double r4_sq = 0.0, r5_sq = 0.0, c4_sq = 0.0, c5_sq = 0.0, x_sq = 0.0;
            for (int j = 0; j < D_DIM; ++j) {
                int qv = (inv_sc > 0.0f) ? (int)std::lrint((x[j] - mn) * inv_sc) : 0;
                if (qv < 0) qv = 0; if (qv > 255) qv = 255;
                int h4 = qv >> 4;        // [0..15]
                int bit = (qv >> 3) & 1; // 5th bit
                int h5 = qv >> 3;        // [0..31]
                u4[j] = (uint8_t)h4;
                b5[j] = (uint8_t)bit;

                double x4 = (double)mn + (double)sc * (16.0 * h4 + 7.5);
                double x5 = (double)mn + (double)sc * (8.0 * h5 + 3.5);
                double d4 = (double)x[j] - x4;
                double d5 = (double)x[j] - x5;
                r4_sq += d4 * d4;
                r5_sq += d5 * d5;
                c4_sq += (16.0 * h4) * (16.0 * h4);
                c5_sq += (8.0 * h5) * (8.0 * h5);
                x_sq += (double)x[j] * (double)x[j];
            }
            uint8_t* dst4 = codes4.data() + (size_t)i * (D_DIM / 2);
            for (int g = 0; g < D_DIM; g += 64) {
                uint8_t* out32 = dst4 + (g / 2);
                for (int k = 0; k < 32; ++k) {
                    out32[k] = (uint8_t)(u4[g + k] | (u4[g + 32 + k] << 4));
                }
            }
            uint8_t* dst5 = bit5.data() + (size_t)i * (D_DIM / 8);
            for (int g = 0; g < D_DIM; g += 8) {
                uint8_t byte_v = 0;
                for (int k = 0; k < 8; ++k) byte_v |= (b5[g + k] << k);
                dst5[g >> 3] = byte_v;
            }
            meta[i].x_min = mn;
            meta[i].scale = sc;
            meta[i].r4_norm_h = float_to_fp16_up((float)(std::sqrt(r4_sq) * (1.0 + 1e-5) + 1e-6));
            meta[i].r5_norm_h = float_to_fp16_up((float)(std::sqrt(r5_sq) * (1.0 + 1e-5) + 1e-6));
            meta[i].c4_norm_h = float_to_fp16_up((float)(std::sqrt(c4_sq) * (1.0 + 1e-5) + 1e-6));
            meta[i].c5_norm_h = float_to_fp16_up((float)(std::sqrt(c5_sq) * (1.0 + 1e-5) + 1e-6));
            meta[i].x_norm_h  = float_to_fp16_up((float)(std::sqrt(x_sq) * (1.0 + 1e-5) + 1e-6));
        }
        build_ms = now_ms() - t0;
    }

    static inline int32_t dot_bit_i8_768(const uint8_t* b5, const int8_t* qt) {
        int32_t sum = 0;
        for (int g = 0; g < D_DIM; g += 8) {
            uint8_t mask = b5[g >> 3];
            if (mask) {
                for (int k = 0; k < 8; ++k) {
                    if (mask & (1u << k)) sum += qt[g + k];
                }
            }
        }
        return sum;
    }

    std::vector<Candidate> query_one(const float* q, uint64_t& bit5_reads, uint64_t& reranks, uint64_t& bytes_read) {
        alignas(64) int8_t qt[D_DIM];
        float s_q, sum_q, dq_norm, q_norm;
        B3Engine::quantize_query(q, qt, s_q, sum_q, dq_norm, q_norm);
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
        std::atomic<uint64_t> total_reranks{0}, total_b5{0};

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            TopKHeap& h = thr_heaps[tid];
            uint64_t loc_reranks = 0, loc_b5 = 0;
            float loc_tau = atomic_load_float(global_tau_bits);

            #pragma omp for schedule(dynamic, 1024) nowait
            for (int i = 0; i < N_VEC; ++i) {
                if ((i & 63) == 0) {
                    float g = atomic_load_float(global_tau_bits);
                    if (g > loc_tau) loc_tau = g;
                }
                int32_t d4 = I1Engine::dot_u4_i8_768(codes4.data() + (size_t)i * (D_DIM / 2), qt);
                const I2Meta& m = meta[i];
                float r4_norm = fp16_to_float(m.r4_norm_h);
                float c4_norm = fp16_to_float(m.c4_norm_h);
                float x_norm = fp16_to_float(m.x_norm_h);

                float ub4 = (m.x_min + 7.5f * m.scale) * sum_q + (16.0f * m.scale * s_q) * (float)d4
                          + m.scale * dq_norm * c4_norm
                          + q_norm * r4_norm + eps_q * x_norm + 1e-5f;
                if (ub4 >= loc_tau) {
                    loc_b5++;
                    int32_t db = dot_bit_i8_768(bit5.data() + (size_t)i * (D_DIM / 8), qt);
                    float r5_norm = fp16_to_float(m.r5_norm_h);
                    float c5_norm = fp16_to_float(m.c5_norm_h);
                    float ub5 = (m.x_min + 3.5f * m.scale) * sum_q
                              + (m.scale * s_q) * (float)(16 * d4 + 8 * db)
                              + m.scale * dq_norm * c5_norm
                              + q_norm * r5_norm + eps_q * x_norm + 1e-5f;
                    if (ub5 >= loc_tau) {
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
            }
            total_reranks.fetch_add(loc_reranks, std::memory_order_relaxed);
            total_b5.fetch_add(loc_b5, std::memory_order_relaxed);
        }
        reranks += total_reranks.load();
        bit5_reads = total_b5.load();
        bytes_read = (uint64_t)N_VEC * ((D_DIM / 2) + sizeof(I2Meta))
                   + bit5_reads * (uint64_t)(D_DIM / 8)
                   + reranks * (uint64_t)D_DIM * sizeof(float);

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

    std::vector<std::vector<Candidate>> query_batch8(const float* Q, uint64_t& bit5_reads, uint64_t& reranks, uint64_t& bytes_read) {
        alignas(64) int8_t qt[BATCH_8][D_DIM];
        float s_q[BATCH_8], sum_q[BATCH_8], dq_norm[BATCH_8], q_norm[BATCH_8], eps_q[BATCH_8];
        std::atomic<uint32_t> global_tau_bits[BATCH_8];
        TopKHeap seed_heaps[BATCH_8];
        int stride = N_VEC / 64;

        for (int b = 0; b < BATCH_8; ++b) {
            const float* q = Q + (size_t)b * D_DIM;
            B3Engine::quantize_query(q, qt[b], s_q[b], sum_q[b], dq_norm[b], q_norm[b]);
            eps_q[b] = 2e-4f * q_norm[b];
            for (int s = 0; s < 64; ++s) {
                int idx = s * stride;
                seed_heaps[b].push(idx, dot_fp32_768(q, X + (size_t)idx * D_DIM));
            }
            atomic_store_float(global_tau_bits[b], seed_heaps[b].min_score);
        }
        reranks = BATCH_8 * 64;

        TopKHeap thr_heaps[NUM_THREADS][BATCH_8];
        std::atomic<uint64_t> total_reranks{0}, total_b5{0};

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            uint64_t loc_reranks = 0, loc_b5 = 0;
            float loc_tau[BATCH_8];
            for (int b = 0; b < BATCH_8; ++b) loc_tau[b] = atomic_load_float(global_tau_bits[b]);
            const __m256i mask0f = _mm256_set1_epi8(0x0F);
            const __m256i ones16 = _mm256_set1_epi16(1);

            #pragma omp for schedule(dynamic, 1024) nowait
            for (int i = 0; i < N_VEC; ++i) {
                if ((i & 63) == 0) {
                    for (int b = 0; b < BATCH_8; ++b) {
                        float g = atomic_load_float(global_tau_bits[b]);
                        if (g > loc_tau[b]) loc_tau[b] = g;
                    }
                }
                const uint8_t* p4 = codes4.data() + (size_t)i * (D_DIM / 2);
                __m256i acc[BATCH_8];
                for (int b = 0; b < BATCH_8; ++b) acc[b] = _mm256_setzero_si256();
                for (int g = 0; g < D_DIM; g += 64) {
                    __m256i packed = _mm256_loadu_si256((const __m256i*)(p4 + (g >> 1)));
                    __m256i lo4 = _mm256_and_si256(packed, mask0f);
                    __m256i hi4 = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);
                    for (int b = 0; b < BATCH_8; ++b) {
                        __m256i q0 = _mm256_loadu_si256((const __m256i*)(qt[b] + g));
                        __m256i q1 = _mm256_loadu_si256((const __m256i*)(qt[b] + g + 32));
                        __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo4, q0), ones16);
                        __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi4, q1), ones16);
                        acc[b] = _mm256_add_epi32(acc[b], _mm256_add_epi32(s0, s1));
                    }
                }
                const I2Meta& m = meta[i];
                float r4_norm = fp16_to_float(m.r4_norm_h);
                float c4_norm = fp16_to_float(m.c4_norm_h);
                float x_norm = fp16_to_float(m.x_norm_h);
                bool loaded_b5 = false;
                const uint8_t* b5_ptr = bit5.data() + (size_t)i * (D_DIM / 8);

                for (int b = 0; b < BATCH_8; ++b) {
                    int32_t d4 = hsum256_epi32(acc[b]);
                    float ub4 = (m.x_min + 7.5f * m.scale) * sum_q[b] + (16.0f * m.scale * s_q[b]) * (float)d4
                              + m.scale * dq_norm[b] * c4_norm
                              + q_norm[b] * r4_norm + eps_q[b] * x_norm + 1e-5f;
                    if (ub4 >= loc_tau[b]) {
                        if (!loaded_b5) { loc_b5++; loaded_b5 = true; }
                        int32_t db = dot_bit_i8_768(b5_ptr, qt[b]);
                        float r5_norm = fp16_to_float(m.r5_norm_h);
                        float c5_norm = fp16_to_float(m.c5_norm_h);
                        float ub5 = (m.x_min + 3.5f * m.scale) * sum_q[b]
                                  + (m.scale * s_q[b]) * (float)(16 * d4 + 8 * db)
                                  + m.scale * dq_norm[b] * c5_norm
                                  + q_norm[b] * r5_norm + eps_q[b] * x_norm + 1e-5f;
                        if (ub5 >= loc_tau[b]) {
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
            }
            total_reranks.fetch_add(loc_reranks, std::memory_order_relaxed);
            total_b5.fetch_add(loc_b5, std::memory_order_relaxed);
        }
        reranks += total_reranks.load();
        bit5_reads = total_b5.load();
        bytes_read = (uint64_t)N_VEC * ((D_DIM / 2) + sizeof(I2Meta))
                   + bit5_reads * (uint64_t)(D_DIM / 8)
                   + reranks * (uint64_t)D_DIM * sizeof(float);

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

struct RowOut {
    double alpha;
    std::string method;
    int B;
    double med_ms, p95_ms;
    double rerank_pct, prune_pct, bit5_pct;
    double bytes_mb;
    double recall_pct;
    int mismatches;
    float max_err;
    bool valid;
};

int main() {
    if (!load_openblas()) return 1;
    omp_set_num_threads(NUM_THREADS);
    g_set_blas_threads(NUM_THREADS);

    std::vector<RowOut> rows;
    for (auto [alpha, seed] : std::vector<std::pair<double, uint64_t>>{{1.0, 2002ULL}, {0.0, 3003ULL}}) {
        std::cout << "\n=== Generating Dataset alpha=" << alpha << " (N=" << N_VEC << ", D=" << D_DIM << ") ===\n";
        Dataset ds = generate_dataset(alpha, seed);

        B3Engine b3; b3.init(ds);
        I1Engine i1; i1.init(ds);
        I2Engine i2; i2.init(ds);
        std::cout << "Build ms: B3=" << b3.build_ms << ", I1=" << i1.build_ms << " (avg excess="
                  << (double)i1.total_excess / N_VEC << "), I2=" << i2.build_ms << "\n";

        auto run_b3 = [&]() {
            uint64_t rr = 0, br = 0;
            for (int w = 0; w < N_WARMUP; ++w) b3.query_one(ds.Q_warmup.data() + (size_t)w * D_DIM, rr, br);
            std::vector<double> t1(N_QUERIES);
            std::vector<std::vector<Candidate>> p1(N_QUERIES);
            uint64_t s_rr1 = 0, s_br1 = 0;
            for (int q = 0; q < N_QUERIES; ++q) {
                double t0 = now_ms();
                p1[q] = b3.query_one(ds.Q_test.data() + (size_t)q * D_DIM, rr, br);
                t1[q] = now_ms() - t0;
                s_rr1 += rr; s_br1 += br;
            }
            RowOut r1{alpha, "B3_Int8_Asym", 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, false};
            compute_latency_stats(t1, r1.med_ms, r1.p95_ms);
            r1.rerank_pct = 100.0 * s_rr1 / (double)((uint64_t)N_QUERIES * N_VEC);
            r1.prune_pct = 100.0 - r1.rerank_pct;
            r1.bytes_mb = (double)s_br1 / (double)N_QUERIES / (1024.0 * 1024.0);
            verify_results(ds, p1, r1.mismatches, r1.recall_pct, r1.max_err, r1.valid);
            rows.push_back(r1);

            b3.query_batch8(ds.Q_warmup.data(), rr, br);
            std::vector<double> t8(N_QUERIES / BATCH_8);
            std::vector<std::vector<Candidate>> p8(N_QUERIES);
            uint64_t s_rr8 = 0, s_br8 = 0;
            for (int b = 0; b < N_QUERIES / BATCH_8; ++b) {
                double t0 = now_ms();
                auto res = b3.query_batch8(ds.Q_test.data() + (size_t)b * BATCH_8 * D_DIM, rr, br);
                t8[b] = (now_ms() - t0) / (double)BATCH_8;
                s_rr8 += rr; s_br8 += br;
                for (int k = 0; k < BATCH_8; ++k) p8[b * BATCH_8 + k] = std::move(res[k]);
            }
            RowOut r8{alpha, "B3_Int8_Asym", 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, false};
            compute_latency_stats(t8, r8.med_ms, r8.p95_ms);
            r8.rerank_pct = 100.0 * s_rr8 / (double)((uint64_t)N_QUERIES * N_VEC);
            r8.prune_pct = 100.0 - r8.rerank_pct;
            r8.bytes_mb = (double)s_br8 / (double)(N_QUERIES / BATCH_8) / (1024.0 * 1024.0);
            verify_results(ds, p8, r8.mismatches, r8.recall_pct, r8.max_err, r8.valid);
            rows.push_back(r8);
        };

        auto run_i1 = [&]() {
            uint64_t rr = 0, br = 0;
            for (int w = 0; w < N_WARMUP; ++w) i1.query_one(ds.Q_warmup.data() + (size_t)w * D_DIM, rr, br);
            std::vector<double> t1(N_QUERIES);
            std::vector<std::vector<Candidate>> p1(N_QUERIES);
            uint64_t s_rr1 = 0, s_br1 = 0;
            for (int q = 0; q < N_QUERIES; ++q) {
                double t0 = now_ms();
                p1[q] = i1.query_one(ds.Q_test.data() + (size_t)q * D_DIM, rr, br);
                t1[q] = now_ms() - t0;
                s_rr1 += rr; s_br1 += br;
            }
            RowOut r1{alpha, "I1_Clip4_Excess", 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, false};
            compute_latency_stats(t1, r1.med_ms, r1.p95_ms);
            r1.rerank_pct = 100.0 * s_rr1 / (double)((uint64_t)N_QUERIES * N_VEC);
            r1.prune_pct = 100.0 - r1.rerank_pct;
            r1.bytes_mb = (double)s_br1 / (double)N_QUERIES / (1024.0 * 1024.0);
            verify_results(ds, p1, r1.mismatches, r1.recall_pct, r1.max_err, r1.valid);
            rows.push_back(r1);

            i1.query_batch8(ds.Q_warmup.data(), rr, br);
            std::vector<double> t8(N_QUERIES / BATCH_8);
            std::vector<std::vector<Candidate>> p8(N_QUERIES);
            uint64_t s_rr8 = 0, s_br8 = 0;
            for (int b = 0; b < N_QUERIES / BATCH_8; ++b) {
                double t0 = now_ms();
                auto res = i1.query_batch8(ds.Q_test.data() + (size_t)b * BATCH_8 * D_DIM, rr, br);
                t8[b] = (now_ms() - t0) / (double)BATCH_8;
                s_rr8 += rr; s_br8 += br;
                for (int k = 0; k < BATCH_8; ++k) p8[b * BATCH_8 + k] = std::move(res[k]);
            }
            RowOut r8{alpha, "I1_Clip4_Excess", 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, false};
            compute_latency_stats(t8, r8.med_ms, r8.p95_ms);
            r8.rerank_pct = 100.0 * s_rr8 / (double)((uint64_t)N_QUERIES * N_VEC);
            r8.prune_pct = 100.0 - r8.rerank_pct;
            r8.bytes_mb = (double)s_br8 / (double)(N_QUERIES / BATCH_8) / (1024.0 * 1024.0);
            verify_results(ds, p8, r8.mismatches, r8.recall_pct, r8.max_err, r8.valid);
            rows.push_back(r8);
        };

        auto run_i2 = [&]() {
            uint64_t b5 = 0, rr = 0, br = 0;
            for (int w = 0; w < N_WARMUP; ++w) i2.query_one(ds.Q_warmup.data() + (size_t)w * D_DIM, b5, rr, br);
            std::vector<double> t1(N_QUERIES);
            std::vector<std::vector<Candidate>> p1(N_QUERIES);
            uint64_t s_b51 = 0, s_rr1 = 0, s_br1 = 0;
            for (int q = 0; q < N_QUERIES; ++q) {
                double t0 = now_ms();
                p1[q] = i2.query_one(ds.Q_test.data() + (size_t)q * D_DIM, b5, rr, br);
                t1[q] = now_ms() - t0;
                s_b51 += b5; s_rr1 += rr; s_br1 += br;
            }
            RowOut r1{alpha, "I2_BitSplit_4p1", 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, false};
            compute_latency_stats(t1, r1.med_ms, r1.p95_ms);
            r1.rerank_pct = 100.0 * s_rr1 / (double)((uint64_t)N_QUERIES * N_VEC);
            r1.prune_pct = 100.0 - r1.rerank_pct;
            r1.bit5_pct = 100.0 * s_b51 / (double)((uint64_t)N_QUERIES * N_VEC);
            r1.bytes_mb = (double)s_br1 / (double)N_QUERIES / (1024.0 * 1024.0);
            verify_results(ds, p1, r1.mismatches, r1.recall_pct, r1.max_err, r1.valid);
            rows.push_back(r1);

            i2.query_batch8(ds.Q_warmup.data(), b5, rr, br);
            std::vector<double> t8(N_QUERIES / BATCH_8);
            std::vector<std::vector<Candidate>> p8(N_QUERIES);
            uint64_t s_b58 = 0, s_rr8 = 0, s_br8 = 0;
            for (int b = 0; b < N_QUERIES / BATCH_8; ++b) {
                double t0 = now_ms();
                auto res = i2.query_batch8(ds.Q_test.data() + (size_t)b * BATCH_8 * D_DIM, b5, rr, br);
                t8[b] = (now_ms() - t0) / (double)BATCH_8;
                s_b58 += b5; s_rr8 += rr; s_br8 += br;
                for (int k = 0; k < BATCH_8; ++k) p8[b * BATCH_8 + k] = std::move(res[k]);
            }
            RowOut r8{alpha, "I2_BitSplit_4p1", 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, false};
            compute_latency_stats(t8, r8.med_ms, r8.p95_ms);
            r8.rerank_pct = 100.0 * s_rr8 / (double)((uint64_t)N_QUERIES * N_VEC);
            r8.prune_pct = 100.0 - r8.rerank_pct;
            r8.bit5_pct = 100.0 * s_b58 / (double)((uint64_t)N_QUERIES * N_VEC);
            r8.bytes_mb = (double)s_br8 / (double)(N_QUERIES / BATCH_8) / (1024.0 * 1024.0);
            verify_results(ds, p8, r8.mismatches, r8.recall_pct, r8.max_err, r8.valid);
            rows.push_back(r8);
        };

        run_b3();
        run_i1();
        run_i2();
    }

    std::cout << "\nalpha | Method            | B | Med(ms) | P95(ms) | Bytes(MiB) | Rerank% | Bit5% | Recall% | Mismatch | Valid\n";
    for (const auto& r : rows) {
        std::cout << std::fixed << std::setprecision(1) << std::setw(5) << r.alpha << " | "
                  << std::left << std::setw(17) << r.method << " | "
                  << std::right << r.B << " | "
                  << std::setprecision(3) << std::setw(7) << r.med_ms << " | "
                  << std::setw(7) << r.p95_ms << " | "
                  << std::setprecision(2) << std::setw(10) << r.bytes_mb << " | "
                  << std::setw(7) << r.rerank_pct << " | "
                  << std::setw(5) << r.bit5_pct << " | "
                  << std::setw(7) << r.recall_pct << " | "
                  << std::setw(8) << r.mismatches << " | "
                  << (r.valid ? "OK" : "FAIL") << "\n";
    }

    std::ofstream jf("C:\\Users\\Het\\.gemini\\antigravity\\scratch\\research-vault\\notes\\hunt\\2026-12-29-test-hunt\\i1_i2_raw.json");
    jf << "[\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        jf << "  {\"alpha\": " << r.alpha << ", \"method\": \"" << r.method << "\", \"B\": " << r.B
           << ", \"med_ms\": " << r.med_ms << ", \"p95_ms\": " << r.p95_ms
           << ", \"bytes_mb\": " << r.bytes_mb << ", \"rerank_pct\": " << r.rerank_pct
           << ", \"bit5_pct\": " << r.bit5_pct << ", \"recall_pct\": " << r.recall_pct
           << ", \"mismatches\": " << r.mismatches << ", \"max_err\": " << r.max_err
           << ", \"valid\": " << (r.valid ? "true" : "false") << "}"
           << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "]\n";
    return 0;
}
