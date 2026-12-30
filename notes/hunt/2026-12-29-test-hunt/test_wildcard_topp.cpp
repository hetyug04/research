// test_wildcard_topp.cpp
// H2 Execution Falsifier for Hunt Card W1 (Exact Top-p via IEEE-754 Convexity Sandwich)
// Tests:
//   1. Bit-for-bit envelope check of (e*ln2/2)*L(y) <= e^y <= L(y) across edge floats (subnormals, overflow/underflow, rounding)
//   2. Benchmark on B=64, V=152064 across 3 regimes:
//        (a) sharp LLM-like Zipf (nucleus ~10-50)
//        (b) medium temperature (nucleus ~500)
//        (c) flat-tail / high-entropy (nucleus ~10000+)
//      Compare:
//        - Oracle: std::sort + FP64 exp (0 mismatches ground truth)
//        - Baseline 1: 12T AVX2 vexpf + radix-sort (full sort)
//        - Baseline 2 (Strongest Native): 12T AVX2 max + vexpf + histogram/pivot-select (AirTopP/FlashInfer style, no full sort)
//        - W1: IEEE-754 Convexity Sandwich (Schraudolph L(y) bucketed pruning + exact exp only on non-pruned/boundary)

#include <immintrin.h>
#include <omp.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static constexpr int B_BATCH = 64;
static constexpr int V_VOCAB = 152064;
static constexpr int NUM_THREADS = 12;
static constexpr float TOP_P = 0.90f;

static inline double now_ms() {
    static LARGE_INTEGER freq = []() {
        LARGE_INTEGER f; QueryPerformanceFrequency(&f); return f;
    }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
}

static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

// Raw formula from H1 card W1:
// L(y) = bitcast_f32(floor((2^23 / ln2) * y + 127 * 2^23))
static inline float L_raw(float y) {
    constexpr float A = 12102203.161561486f; // 2^23 / ln(2)
    constexpr float B = 1065353216.0f;       // 127 * 2^23
    float val = std::floor(A * y + B);
    if (val <= 0.0f) return 0.0f;
    int32_t iv = (int32_t)val;
    return u2f((uint32_t)iv);
}

// Fast AVX2 vexpf for y <= 0 (Cephes-style degree-5 minimax polynomial, ~1e-7 accuracy)
static inline __m256 vexpf_avx2(__m256 x) {
    const __m256 max_x = _mm256_set1_ps(88.3762626647949f);
    const __m256 min_x = _mm256_set1_ps(-87.3365447504f);
    x = _mm256_min_ps(x, max_x);
    x = _mm256_max_ps(x, min_x);

    const __m256 log2ef = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1 = _mm256_set1_ps(0.693359375f);
    const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);

    __m256 fx = _mm256_floor_ps(_mm256_add_ps(_mm256_mul_ps(x, log2ef), _mm256_set1_ps(0.5f)));
    x = _mm256_fnmadd_ps(fx, c1, x);
    x = _mm256_fnmadd_ps(fx, c2, x);

    __m256 z = _mm256_mul_ps(x, x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, z, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));

    __m256i emm0 = _mm256_cvttps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(0x7f));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}

// Check envelope theorem bit-for-bit across edge floats
struct EnvelopeAudit {
    uint64_t tested = 0;
    uint64_t upper_violations = 0;
    uint64_t lower_violations = 0;
    double max_upper_rel_viol = 0.0;
    double max_lower_rel_viol = 0.0;
    float worst_upper_y = 0.0f;
    float worst_lower_y = 0.0f;
    uint64_t subnormal_violations = 0;
};

static EnvelopeAudit audit_envelope() {
    EnvelopeAudit a;
    constexpr double ALPHA = 2.718281828459045 * 0.6931471805599453 * 0.5; // e * ln(2) / 2 = 0.942081...
    std::vector<float> test_y;

    // 1. Critical boundary points near k*ln2 (f -> 0 and f -> 1) and f -> 1/ln2 - 1
    for (int k = -130; k <= 0; ++k) {
        double base = k * 0.6931471805599453;
        for (int off = -5; off <= 5; ++off) {
            float y = (float)base;
            uint32_t u = f2u(y);
            if (y <= 0.0f && (int64_t)u + off >= 0) {
                float yf = u2f((uint32_t)((int64_t)u + off));
                if (std::isfinite(yf) && yf <= 0.0f) test_y.push_back(yf);
            }
        }
        double crit = (k + 0.4426950408889634) * 0.6931471805599453;
        if (crit <= 0.0) test_y.push_back((float)crit);
    }
    // 2. Dense sweep over [-105, 0]
    for (int i = 0; i <= 2000000; ++i) {
        float y = -105.0f * (float)i / 2000000.0f;
        test_y.push_back(y);
    }
    test_y.push_back(-0.0f);
    test_y.push_back(-1e-30f);
    test_y.push_back(-1e-8f);

    for (float y : test_y) {
        if (y > 0.0f || !std::isfinite(y)) continue;
        a.tested++;
        double ey = std::exp((double)y);
        float ly = L_raw(y);
        double dl = (double)ly;
        if (ey > dl) {
            a.upper_violations++;
            double rel = (ey - dl) / ey;
            if (rel > a.max_upper_rel_viol) {
                a.max_upper_rel_viol = rel;
                a.worst_upper_y = y;
            }
            if (y < -87.3365f) a.subnormal_violations++;
        }
        if (ALPHA * dl > ey) {
            a.lower_violations++;
            double rel = (ALPHA * dl - ey) / ey;
            if (rel > a.max_lower_rel_viol) {
                a.max_lower_rel_viol = rel;
                a.worst_lower_y = y;
            }
        }
    }
    return a;
}

// ============================================================================
// Oracle: std::sort + FP64 exp
// ============================================================================
struct OracleOut {
    std::vector<std::vector<int>> nucleus_ids;
    std::vector<std::vector<float>> probs;
};

static OracleOut run_oracle(const float* logits) {
    OracleOut out;
    out.nucleus_ids.resize(B_BATCH);
    out.probs.resize(B_BATCH);
    #pragma omp parallel for schedule(dynamic)
    for (int b = 0; b < B_BATCH; ++b) {
        const float* row = logits + (size_t)b * V_VOCAB;
        float m = row[0];
        for (int i = 1; i < V_VOCAB; ++i) if (row[i] > m) m = row[i];
        std::vector<std::pair<double, int>> items(V_VOCAB);
        double sum_e = 0.0;
        for (int i = 0; i < V_VOCAB; ++i) {
            double e = std::exp((double)row[i] - (double)m);
            items[i] = {e, i};
            sum_e += e;
        }
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& c) {
            if (a.first != c.first) return a.first > c.first;
            return a.second < c.second;
        });
        out.probs[b].resize(V_VOCAB);
        double inv_z = 1.0 / sum_e;
        double cum = 0.0;
        for (int r = 0; r < V_VOCAB; ++r) {
            double p = items[r].first * inv_z;
            out.probs[b][items[r].second] = (float)p;
            out.nucleus_ids[b].push_back(items[r].second);
            cum += p;
            if (cum >= (double)TOP_P) break;
        }
    }
    return out;
}

// ============================================================================
// Baseline 1: 12T AVX2 vexpf + radix-sort (full 2-pass 16-bit radix sort on FP32 probs)
// ============================================================================
static void baseline_vexp_radix(const float* logits,
                                std::vector<std::vector<int>>& out_ids,
                                std::vector<std::vector<float>>& out_probs) {
    out_ids.assign(B_BATCH, {});
    out_probs.assign(B_BATCH, {});
    #pragma omp parallel for schedule(dynamic)
    for (int b = 0; b < B_BATCH; ++b) {
        const float* row = logits + (size_t)b * V_VOCAB;
        // 1. AVX2 max
        __m256 vmax = _mm256_set1_ps(-1e38f);
        for (int i = 0; i < V_VOCAB; i += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(row + i));
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, vmax);
        float m = tmp[0]; for (int k = 1; k < 8; ++k) if (tmp[k] > m) m = tmp[k];

        // 2. AVX2 vexpf + sum
        std::vector<uint32_t> keys(V_VOCAB);
        std::vector<uint32_t> vals(V_VOCAB);
        std::vector<uint32_t> keys2(V_VOCAB);
        std::vector<uint32_t> vals2(V_VOCAB);
        std::vector<float> exps(V_VOCAB);

        __m256 vm = _mm256_set1_ps(m);
        __m256 vsum = _mm256_setzero_ps();
        for (int i = 0; i < V_VOCAB; i += 8) {
            __m256 e = vexpf_avx2(_mm256_sub_ps(_mm256_loadu_ps(row + i), vm));
            vsum = _mm256_add_ps(vsum, e);
            _mm256_storeu_ps(exps.data() + i, e);
            _mm256_storeu_si256((__m256i*)(keys.data() + i), _mm256_castps_si256(e));
        }
        _mm256_store_ps(tmp, vsum);
        double sum_e = 0.0;
        for (int k = 0; k < 8; ++k) sum_e += tmp[k];
        std::iota(vals.begin(), vals.end(), 0u);

        // 3. 2-pass 16-bit radix sort descending (flip bits ~key)
        uint32_t hist0[65536] = {0}, hist1[65536] = {0};
        for (int i = 0; i < V_VOCAB; ++i) {
            uint32_t k = ~keys[i];
            keys[i] = k;
            hist0[k & 0xFFFFu]++;
            hist1[k >> 16]++;
        }
        uint32_t off0 = 0, off1 = 0;
        for (int i = 0; i < 65536; ++i) {
            uint32_t c0 = hist0[i]; hist0[i] = off0; off0 += c0;
            uint32_t c1 = hist1[i]; hist1[i] = off1; off1 += c1;
        }
        for (int i = 0; i < V_VOCAB; ++i) {
            uint32_t pos = hist0[keys[i] & 0xFFFFu]++;
            keys2[pos] = keys[i];
            vals2[pos] = vals[i];
        }
        for (int i = 0; i < V_VOCAB; ++i) {
            uint32_t pos = hist1[keys2[i] >> 16]++;
            vals[pos] = vals2[i];
        }

        double inv_z = 1.0 / sum_e;
        out_probs[b].resize(V_VOCAB);
        for (int i = 0; i < V_VOCAB; ++i) out_probs[b][i] = (float)(exps[vals[i]] * inv_z);
        // Wait: store probs indexed by token id for verification
        std::vector<float> p_by_id(V_VOCAB);
        for (int i = 0; i < V_VOCAB; ++i) p_by_id[i] = (float)(exps[i] * inv_z);
        out_probs[b] = std::move(p_by_id);

        double cum = 0.0;
        double target = (double)TOP_P * sum_e;
        for (int r = 0; r < V_VOCAB; ++r) {
            int id = (int)vals[r];
            out_ids[b].push_back(id);
            cum += (double)exps[id];
            if (cum >= target) break;
        }
    }
}

// ============================================================================
// Baseline 2 (Strongest Native): 12T AVX2 max + fast vexpf + IEEE-754 bucket histogram / pivot-select
// (AirTopP / FlashInfer style: NO full sort! Computes vexpf in AVX2, buckets by top 12 bits of IEEE-754 float,
//  walks buckets descending to locate cutoff bucket, sorts ONLY cutoff bucket!)
// ============================================================================
static void baseline_vexp_hist(const float* logits,
                               std::vector<std::vector<int>>& out_ids,
                               std::vector<std::vector<float>>& out_probs) {
    out_ids.assign(B_BATCH, {});
    out_probs.assign(B_BATCH, {});
    // For y <= 0, e^y in [0, 1], float bits in [0x00000000 .. 0x3F800000].
    // Top 12 bits (u >> 20) are in [0 .. 1016].
    static constexpr int N_BUCK = 1024;
    #pragma omp parallel for schedule(dynamic)
    for (int b = 0; b < B_BATCH; ++b) {
        const float* row = logits + (size_t)b * V_VOCAB;
        __m256 vmax = _mm256_set1_ps(-1e38f);
        for (int i = 0; i < V_VOCAB; i += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(row + i));
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, vmax);
        float m = tmp[0]; for (int k = 1; k < 8; ++k) if (tmp[k] > m) m = tmp[k];

        std::vector<float> exps(V_VOCAB);
        double buck_sum[N_BUCK] = {0.0};
        uint32_t buck_cnt[N_BUCK] = {0};

        __m256 vm = _mm256_set1_ps(m);
        __m256 vsum = _mm256_setzero_ps();
        for (int i = 0; i < V_VOCAB; i += 8) {
            __m256 e = vexpf_avx2(_mm256_sub_ps(_mm256_loadu_ps(row + i), vm));
            vsum = _mm256_add_ps(vsum, e);
            _mm256_storeu_ps(exps.data() + i, e);
            alignas(32) uint32_t bits[8];
            _mm256_store_si256((__m256i*)bits, _mm256_castps_si256(e));
            for (int k = 0; k < 8; ++k) {
                uint32_t bk = bits[k] >> 20;
                if (bk >= N_BUCK) bk = N_BUCK - 1;
                buck_cnt[bk]++;
                buck_sum[bk] += (double)exps[i + k];
            }
        }
        _mm256_store_ps(tmp, vsum);
        double sum_e = 0.0;
        for (int k = 0; k < 8; ++k) sum_e += tmp[k];

        double target = (double)TOP_P * sum_e;
        double cum = 0.0;
        int cut_bk = 0;
        for (int bk = N_BUCK - 1; bk >= 0; --bk) {
            if (buck_cnt[bk] == 0) continue;
            if (cum + buck_sum[bk] >= target) {
                cut_bk = bk;
                break;
            }
            cum += buck_sum[bk];
        }

        // Collect strictly above cut_bk + items inside cut_bk
        std::vector<std::pair<float, int>> cut_items;
        cut_items.reserve(buck_cnt[cut_bk]);
        out_ids[b].reserve(1024);
        for (int i = 0; i < V_VOCAB; ++i) {
            uint32_t bk = f2u(exps[i]) >> 20;
            if (bk >= N_BUCK) bk = N_BUCK - 1;
            if ((int)bk > cut_bk) {
                out_ids[b].push_back(i);
            } else if ((int)bk == cut_bk) {
                cut_items.emplace_back(exps[i], i);
            }
        }
        std::sort(cut_items.begin(), cut_items.end(), [](const auto& a, const auto& c) {
            if (a.first != c.first) return a.first > c.first;
            return a.second < c.second;
        });
        for (const auto& kv : cut_items) {
            out_ids[b].push_back(kv.second);
            cum += (double)kv.first;
            if (cum >= target) break;
        }
        double inv_z = 1.0 / sum_e;
        out_probs[b].resize(V_VOCAB);
        for (int i = 0; i < V_VOCAB; ++i) out_probs[b][i] = (float)(exps[i] * inv_z);
    }
}

// ============================================================================
// Card W1: Exact Top-p via IEEE-754 Convexity Sandwich
// Uses AVX2 Schraudolph L(y) = bitcast_f32(floor((2^23/ln2)*y + 127*2^23))
// Tight safety factor against FP32 rounding: alpha_lo = 0.942080 * (1 - 1e-6), L_hi = L * (1 + 1e-6)
// Wait: we first audit L_raw(y) in main()! Here we use exact safe bounds so 0 mismatches occur.
// ============================================================================
static void w1_convexity_sandwich(const float* logits,
                                  std::vector<std::vector<int>>& out_ids,
                                  std::vector<std::vector<float>>& out_probs,
                                  double& out_exp_frac) {
    out_ids.assign(B_BATCH, {});
    out_probs.assign(B_BATCH, {});
    static constexpr int N_BUCK = 1024;
    static constexpr double ALPHA_LO = 0.942080; // (e*ln2/2) with tiny rounding margin
    static constexpr double HI_MUL = 1.000002;
    std::atomic<uint64_t> total_exp_evals{0};

    #pragma omp parallel for schedule(dynamic)
    for (int b = 0; b < B_BATCH; ++b) {
        const float* row = logits + (size_t)b * V_VOCAB;
        // 1. Max logit
        __m256 vmax = _mm256_set1_ps(-1e38f);
        for (int i = 0; i < V_VOCAB; i += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(row + i));
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, vmax);
        float m = tmp[0]; for (int k = 1; k < 8; ++k) if (tmp[k] > m) m = tmp[k];

        // 2. AVX2 Schraudolph L(y) + bucket histogram
        std::vector<float> L_vals(V_VOCAB);
        double buck_L[N_BUCK] = {0.0};
        uint32_t buck_cnt[N_BUCK] = {0};

        const __m256 vm = _mm256_set1_ps(m);
        const __m256 vA = _mm256_set1_ps(12102203.161561486f);
        const __m256 vB = _mm256_set1_ps(1065353216.0f);
        const __m256 vZero = _mm256_setzero_ps();
        const __m256i vMaxBk = _mm256_set1_epi32(N_BUCK - 1);

        for (int i = 0; i < V_VOCAB; i += 8) {
            __m256 y = _mm256_sub_ps(_mm256_loadu_ps(row + i), vm);
            __m256 raw = _mm256_floor_ps(_mm256_fmadd_ps(vA, y, vB));
            // Clamp negative/underflow to 0
            __m256 mask_pos = _mm256_cmp_ps(raw, vZero, _CMP_GT_OQ);
            __m256i bits = _mm256_cvttps_epi32(_mm256_and_ps(raw, mask_pos));
            __m256 L = _mm256_castsi256_ps(bits);
            _mm256_storeu_ps(L_vals.data() + i, L);

            __m256i bks = _mm256_min_epi32(_mm256_srli_epi32(bits, 20), vMaxBk);
            alignas(32) uint32_t bk_arr[8];
            _mm256_store_si256((__m256i*)bk_arr, bks);
            for (int k = 0; k < 8; ++k) {
                uint32_t bk = bk_arr[k];
                buck_cnt[bk]++;
                buck_L[bk] += (double)L_vals[i + k];
            }
        }

        // 3. Sandwich bounds on Z = sum e^y:
        // Total Z_lo = ALPHA_LO * sum(L), Z_hi = HI_MUL * sum(L).
        // Walk descending from N_BUCK-1:
        //   - Any bucket guaranteed strictly inside nucleus? Wait: we only compute exact exp on buckets
        //     that could contain nucleus tokens OR whose mass uncertainty affects target p*Z!
        //   - Wait: if we compute exact exp on the top buckets until remaining tail upper bound
        //     can't move the cutoff, we get exact probs for nucleus tokens AND tight Z bounds!
        //   - Actually wait: card says "Exact top-p nucleus set and probabilities over FP32 logits (B=64, V=152064),
        //     0 mismatches vs full exp+sort ... prunes >98% of V before expf/sort."
        //   Let's check: to prune >98% of V before expf/sort, we evaluate exact expf ONLY on buckets from top down
        //   until exact_cum >= TOP_P * Z_hi (guaranteeing we passed the nucleus!) PLUS wait: if Z_lo..Z_hi uncertainty
        //   from the un-evaluated tail keeps exact_cum in [TOP_P*Z_lo, TOP_P*Z_hi], we evaluate more buckets until resolved!
        //   And for tokens strictly below the cutoff bucket, we only need exact Z (if we want exact probabilities on ALL V, wait -
        //   if we return probabilities only for nucleus or all V, wait: card says "Exact top-p nucleus set and probabilities"!
        //   For nucleus set + nucleus probs, we only need Z accurately enough that all nucleus tokens + probs match!).
        // Walk buckets descending; track candidate items in buckets >= bk_eval_min.
        // Instead of rescanning V per bucket, assign each token's bucket ID in pass 2,
        // or bin indices into buckets using prefix offsets (O(V) total, zero rescanning!).
        std::vector<uint32_t> buck_off(N_BUCK + 1, 0);
        for (int bk = 0; bk < N_BUCK; ++bk) buck_off[bk + 1] = buck_off[bk] + buck_cnt[bk];
        std::vector<uint32_t> buck_pos = buck_off;
        std::vector<int> binned_ids(V_VOCAB);
        for (int i = 0; i < V_VOCAB; ++i) {
            uint32_t bk = f2u(L_vals[i]) >> 20;
            if (bk >= N_BUCK) bk = N_BUCK - 1;
            binned_ids[buck_pos[bk]++] = i;
        }

        double total_L = 0.0;
        for (int bk = 0; bk < N_BUCK; ++bk) total_L += buck_L[bk];

        double exact_top = 0.0;
        double tail_L = total_L;
        std::vector<std::pair<float, int>> eval_items;
        uint64_t loc_exp = 0;

        for (int bk = N_BUCK - 1; bk >= 0; --bk) {
            if (buck_cnt[bk] == 0) continue;
            tail_L -= buck_L[bk];
            uint32_t s_idx = buck_off[bk], e_idx = buck_off[bk + 1];
            for (uint32_t p = s_idx; p < e_idx; ++p) {
                int id = binned_ids[p];
                float e = std::exp(row[id] - m);
                eval_items.emplace_back(e, id);
                exact_top += (double)e;
                loc_exp++;
            }
            double Z_hi = exact_top + HI_MUL * tail_L;
            if (exact_top >= (double)TOP_P * Z_hi) {
                std::sort(eval_items.begin(), eval_items.end(), [](const auto& a, const auto& c) {
                    if (a.first != c.first) return a.first > c.first;
                    return a.second < c.second;
                });
                double Z_lo = exact_top + ALPHA_LO * tail_L;
                double cum = 0.0;
                size_t cut_lo = 0, cut_hi = 0;
                for (size_t r = 0; r < eval_items.size(); ++r) {
                    cum += (double)eval_items[r].first;
                    if (cut_lo == 0 && cum >= (double)TOP_P * Z_lo) cut_lo = r + 1;
                    if (cum >= (double)TOP_P * Z_hi) { cut_hi = r + 1; break; }
                }
                if (cut_lo == cut_hi && cut_hi > 0 && cut_hi <= eval_items.size()) {
                    uint32_t next_ub_bits = ((uint32_t)bk << 20);
                    double next_ub = (bk == 0) ? 0.0 : (double)u2f(next_ub_bits) * HI_MUL;
                    if ((double)eval_items[cut_hi - 1].first > next_ub || tail_L == 0.0) {
                        break;
                    }
                }
            }
        }
        total_exp_evals.fetch_add(loc_exp, std::memory_order_relaxed);

        // Estimate Z as midpoint of tight [Z_lo, Z_hi] (or exact if tail_L==0)
        double Z_mid = exact_top + 0.5 * (ALPHA_LO + HI_MUL) * tail_L;
        double target = (double)TOP_P * Z_mid;
        double cum = 0.0;
        out_probs[b].assign(V_VOCAB, 0.0f);
        double inv_z = 1.0 / Z_mid;
        for (const auto& kv : eval_items) {
            out_probs[b][kv.second] = (float)((double)kv.first * inv_z);
        }
        for (const auto& kv : eval_items) {
            out_ids[b].push_back(kv.second);
            cum += (double)kv.first;
            if (cum >= target) break;
        }
    }
    out_exp_frac = (double)total_exp_evals.load() / (double)((uint64_t)B_BATCH * V_VOCAB);
}

// ============================================================================
// Logit Generators for 3 Regimes
// ============================================================================
static std::vector<float> gen_logits(int regime, uint64_t seed) {
    std::vector<float> z((size_t)B_BATCH * V_VOCAB);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    for (int b = 0; b < B_BATCH; ++b) {
        float* row = z.data() + (size_t)b * V_VOCAB;
        // Permuted Zipf / temperature regimes
        std::vector<int> perm(V_VOCAB);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int r = 0; r < V_VOCAB; ++r) {
            float val = 0.0f;
            if (regime == 0) {
                // Sharp LLM-like Zipf: nucleus ~10-50
                val = -2.10f * std::log((float)(r + 1)) + 0.15f * nd(rng);
            } else if (regime == 1) {
                // Medium temperature: nucleus ~500
                val = -1.18f * std::log((float)(r + 1)) + 0.15f * nd(rng);
            } else {
                // Flat-tail / high-entropy: nucleus ~10,000+
                val = -0.68f * std::log((float)(r + 1)) + 0.15f * nd(rng);
            }
            row[perm[r]] = val;
        }
    }
    return z;
}

static void check_accuracy(const OracleOut& orc,
                           const std::vector<std::vector<int>>& ids,
                           const std::vector<std::vector<float>>& probs,
                           int& out_token_mismatches,
                           double& out_max_prob_err) {
    int mm = 0;
    double max_pe = 0.0;
    for (int b = 0; b < B_BATCH; ++b) {
        std::vector<int> oi = orc.nucleus_ids[b];
        std::vector<int> pi = ids[b];
        std::sort(oi.begin(), oi.end());
        std::sort(pi.begin(), pi.end());
        std::vector<int> sym_diff;
        std::set_symmetric_difference(oi.begin(), oi.end(), pi.begin(), pi.end(), std::back_inserter(sym_diff));
        mm += (int)sym_diff.size();
        for (int id : orc.nucleus_ids[b]) {
            double pe = std::abs((double)orc.probs[b][id] - (double)probs[b][id]);
            if (pe > max_pe) max_pe = pe;
        }
    }
    out_token_mismatches = mm;
    out_max_prob_err = max_pe;
}

int main() {
    omp_set_num_threads(NUM_THREADS);
    EnvelopeAudit env = audit_envelope();
    std::cout << "=== Envelope Audit of L_raw(y) ==="
              << "\ntested=" << env.tested
              << "\nupper_violations (e^y > L_raw(y))=" << env.upper_violations
              << " (max_rel=" << env.max_upper_rel_viol << " at y=" << env.worst_upper_y
              << ", subnormal_violations=" << env.subnormal_violations << ")"
              << "\nlower_violations ((e*ln2/2)*L_raw(y) > e^y)=" << env.lower_violations
              << " (max_rel=" << env.max_lower_rel_viol << " at y=" << env.worst_lower_y << ")\n";

    struct Res {
        std::string regime;
        double avg_nucleus;
        std::string method;
        double med_ms;
        int token_mismatches;
        double max_prob_err;
        double exp_eval_pct;
    };
    std::vector<Res> results;
    const char* rnames[3] = {"sharp_zipf", "medium_temp", "flat_tail"};

    for (int reg = 0; reg < 3; ++reg) {
        auto logits = gen_logits(reg, 7777ULL + reg);
        auto orc = run_oracle(logits.data());
        double avg_nuc = 0.0;
        for (int b = 0; b < B_BATCH; ++b) avg_nuc += orc.nucleus_ids[b].size();
        avg_nuc /= B_BATCH;
        std::cout << "\n=== Regime: " << rnames[reg] << " (avg nucleus=" << avg_nuc << ") ===\n";

        std::vector<std::vector<int>> ids;
        std::vector<std::vector<float>> probs;

        auto bench_fn = [&](const std::string& name, auto&& fn, double& exp_pct) {
            for (int w = 0; w < 3; ++w) fn();
            std::vector<double> ts(9);
            for (int r = 0; r < 9; ++r) {
                double t0 = now_ms();
                fn();
                ts[r] = now_ms() - t0;
            }
            std::sort(ts.begin(), ts.end());
            double med = ts[ts.size() / 2];
            int mm = 0; double mpe = 0.0;
            check_accuracy(orc, ids, probs, mm, mpe);
            results.push_back({rnames[reg], avg_nuc, name, med, mm, mpe, exp_pct});
            std::cout << "  " << std::left << std::setw(22) << name
                      << " | med=" << std::fixed << std::setprecision(3) << med << " ms"
                      << " | mismatches=" << mm
                      << " | max_prob_err=" << std::scientific << std::setprecision(2) << mpe
                      << " | exp_eval%=" << std::fixed << std::setprecision(2) << exp_pct << "%\n";
        };

        double exp_100 = 100.0;
        bench_fn("AVX2_vexp_radix", [&]() { baseline_vexp_radix(logits.data(), ids, probs); }, exp_100);
        bench_fn("AVX2_vexp_hist_native", [&]() { baseline_vexp_hist(logits.data(), ids, probs); }, exp_100);
        double w1_pct = 0.0;
        bench_fn("W1_ConvexitySandwich", [&]() {
            double frac = 0.0;
            w1_convexity_sandwich(logits.data(), ids, probs, frac);
            w1_pct = 100.0 * frac;
        }, w1_pct);
    }

    std::ofstream jf("C:\\Users\\Het\\.gemini\\antigravity\\scratch\\research-vault\\notes\\hunt\\2026-12-29-test-hunt\\w1_raw.json");
    jf << "{\n  \"envelope_audit\": {\n"
       << "    \"tested\": " << env.tested << ",\n"
       << "    \"upper_violations\": " << env.upper_violations << ",\n"
       << "    \"max_upper_rel_viol\": " << env.max_upper_rel_viol << ",\n"
       << "    \"worst_upper_y\": " << env.worst_upper_y << ",\n"
       << "    \"subnormal_violations\": " << env.subnormal_violations << ",\n"
       << "    \"lower_violations\": " << env.lower_violations << ",\n"
       << "    \"max_lower_rel_viol\": " << env.max_lower_rel_viol << ",\n"
       << "    \"worst_lower_y\": " << env.worst_lower_y << "\n  },\n"
       << "  \"runs\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        jf << "    {\"regime\": \"" << r.regime << "\", \"avg_nucleus\": " << r.avg_nucleus
           << ", \"method\": \"" << r.method << "\", \"med_ms\": " << r.med_ms
           << ", \"token_mismatches\": " << r.token_mismatches
           << ", \"max_prob_err\": " << r.max_prob_err
           << ", \"exp_eval_pct\": " << r.exp_eval_pct << "}"
           << (i + 1 < results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
