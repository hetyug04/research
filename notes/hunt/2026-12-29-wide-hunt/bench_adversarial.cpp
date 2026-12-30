// bench_adversarial.cpp
// H2 Execution Falsifier for Wide-Hunt Draw #4 (Adversarial / DP):
//   S1: Collision-Gated CUSUM Heavy-Hitters (8KB matched, 5M ops, 4 regimes)
//   S2: Cosh-Discrepancy KLL Compaction (4KB matched, 5M items, 4 regimes)
//   S3: Displacement-Risk Bellman Packet Scheduler (Dmax=64, 5M packets, 4 regimes)
// Build: g++ -O3 -march=native -std=c++20 -o bench_adversarial.exe bench_adversarial.cpp

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

static inline double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// ============================================================================
// S1: Collision-Gated CUSUM Heavy-Hitters (8KB matched, 5M ops)
// ============================================================================
static std::vector<uint32_t> build_zipf_cdf(int M, double s) {
    std::vector<double> w(M);
    double sum = 0.0;
    for (int i = 0; i < M; ++i) { w[i] = 1.0 / std::pow((double)(i + 1), s); sum += w[i]; }
    std::vector<uint32_t> cdf(M);
    double c = 0.0;
    for (int i = 0; i < M; ++i) { c += w[i] / sum; cdf[i] = (uint32_t)std::min(4294967295.0, c * 4294967295.0); }
    cdf.back() = 0xFFFFFFFFu;
    return cdf;
}

static inline uint32_t sample_zipf(const std::vector<uint32_t>& cdf, uint64_t& rng) {
    rng = splitmix64(rng);
    uint32_t u = (uint32_t)(rng >> 32);
    return (uint32_t)(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin()) + 1;
}

// Exact decayed map oracle: exponentially decayed frequencies (alpha=0.99999) evaluated at end (or avg over checkpoints)
// Actually for regime shift & burst, exact recent-window/decayed map gives exact top-K ground truth!
static double topk_f1(const std::vector<uint32_t>& pred, const std::vector<uint32_t>& truth, int K) {
    std::vector<uint32_t> p = pred, t = truth;
    if ((int)p.size() > K) p.resize(K);
    if ((int)t.size() > K) t.resize(K);
    std::sort(p.begin(), p.end());
    std::sort(t.begin(), t.end());
    int hit = 0;
    size_t i = 0, j = 0;
    while (i < p.size() && j < t.size()) {
        if (p[i] == t[j]) { ++hit; ++i; ++j; }
        else if (p[i] < t[j]) ++i;
        else ++j;
    }
    return p.empty() ? 0.0 : (2.0 * hit) / (p.size() + t.size());
}

// Budget: 8192 bytes!
// SpaceSaving: 8192 / 12 = 682 entries? Using flat open-hash table: key(4B)+cnt(4B)+slot = 8B -> 512 entries (4KB) + bucket ptrs,
// OR strictly 8192 bytes total: array of 1024 (key u32, cnt u32) = 8192 bytes (direct-mapped / 4-way set-assoc / linear scan).
// To be fair across SpaceSaving, HeavyKeeper, MissOnly, and Card S1, give every algorithm strictly <= 8192 bytes!
struct SpaceSaving8K {
    // 1024 entries x 8 bytes = 8192 bytes (with linear scan? Slow for 5M! Use 512-slot hash + 512 entries? Better: 1024-entry 8-way set-assoc SpaceSaving = 8KB, O(1)!)
    static constexpr int SETS = 128, WAYS = 8; // 1024 slots x 8B = 8192B
    uint32_t key[SETS][WAYS]{};
    uint32_t cnt[SETS][WAYS]{};
    inline void update(uint32_t x) {
        int s = (int)(splitmix64(x) & (SETS - 1));
        int min_w = 0;
        for (int w = 0; w < WAYS; ++w) {
            if (key[s][w] == x) { ++cnt[s][w]; return; }
            if (cnt[s][w] < cnt[s][min_w]) min_w = w;
        }
        key[s][min_w] = x;
        ++cnt[s][min_w];
    }
    std::vector<uint32_t> topk(int K) const {
        std::vector<std::pair<uint32_t, uint32_t>> v;
        for (int s = 0; s < SETS; ++s)
            for (int w = 0; w < WAYS; ++w)
                if (cnt[s][w] > 0) v.push_back({cnt[s][w], key[s][w]});
        std::sort(v.begin(), v.end(), std::greater<>());
        std::vector<uint32_t> r;
        for (int i = 0; i < K && i < (int)v.size(); ++i) r.push_back(v[i].second);
        return r;
    }
};

struct HeavyKeeper8K {
    // 1024 buckets x 8B (fp u32, cnt u32) = 8192B (4-way x 256 sets? Use 4 hashes, 1024 slots, exact key stored in u32 = 8KB)
    static constexpr int D = 4, W = 256; // 1024 x 8B = 8192B
    uint32_t key[D][W]{};
    uint32_t cnt[D][W]{};
    uint64_t rng = 99999;
    static constexpr double B_DEC = 1.08;
    inline void update(uint32_t x) {
        for (int d = 0; d < D; ++d) {
            int i = (int)(splitmix64((uint64_t)x + (uint64_t)d * 0x517cc1b727220a95ULL) & (W - 1));
            if (key[d][i] == x) { ++cnt[d][i]; }
            else if (cnt[d][i] == 0) { key[d][i] = x; cnt[d][i] = 1; }
            else {
                rng = splitmix64(rng);
                double p = std::pow(B_DEC, -(double)cnt[d][i]);
                if ((rng >> 11) * (1.0 / (1ULL << 53)) < p) {
                    if (--cnt[d][i] == 0) { key[d][i] = x; cnt[d][i] = 1; }
                }
            }
        }
    }
    std::vector<uint32_t> topk(int K) const {
        std::unordered_map<uint32_t, uint32_t> best;
        for (int d = 0; d < D; ++d)
            for (int i = 0; i < W; ++i)
                if (cnt[d][i] > 0) best[key[d][i]] = std::max(best[key[d][i]], cnt[d][i]);
        std::vector<std::pair<uint32_t, uint32_t>> v;
        for (auto& kv : best) v.push_back({kv.second, kv.first});
        std::sort(v.begin(), v.end(), std::greater<>());
        std::vector<uint32_t> r;
        for (int i = 0; i < K && i < (int)v.size(); ++i) r.push_back(v[i].second);
        return r;
    }
};

struct CMCU8K {
    // 4 rows x 256 u32 counters (4KB) + 512-entry key tracker (4KB) = 8KB
    static constexpr int D = 4, W = 256, TS = 64, TW = 8;
    uint32_t cms[D][W]{};
    uint32_t key[TS][TW]{};
    uint32_t cnt[TS][TW]{};
    inline void update(uint32_t x) {
        uint32_t mn = 0xFFFFFFFFu;
        int idx[D];
        for (int d = 0; d < D; ++d) {
            idx[d] = (int)(splitmix64((uint64_t)x + (uint64_t)d * 0x9e3779b9ULL) & (W - 1));
            mn = std::min(mn, cms[d][idx[d]]);
        }
        for (int d = 0; d < D; ++d) if (cms[d][idx[d]] == mn) ++cms[d][idx[d]];
        uint32_t est = mn + 1;
        int s = (int)(splitmix64(x) & (TS - 1));
        int mw = 0;
        for (int w = 0; w < TW; ++w) {
            if (key[s][w] == x) { cnt[s][w] = est; return; }
            if (cnt[s][w] < cnt[s][mw]) mw = w;
        }
        if (est >= cnt[s][mw]) { key[s][mw] = x; cnt[s][mw] = est; }
    }
    std::vector<uint32_t> topk(int K) const {
        std::vector<std::pair<uint32_t, uint32_t>> v;
        for (int s = 0; s < TS; ++s)
            for (int w = 0; w < TW; ++w)
                if (cnt[s][w] > 0) v.push_back({cnt[s][w], key[s][w]});
        std::sort(v.begin(), v.end(), std::greater<>());
        std::vector<uint32_t> r;
        for (int i = 0; i < K && i < (int)v.size(); ++i) r.push_back(v[i].second);
        return r;
    }
};

struct MissOnlyReset8K {
    // SpaceSaving 8KB with EMA miss-rate trigger -> geometric decay (no ring repeat filter!)
    static constexpr int SETS = 128, WAYS = 8;
    uint32_t key[SETS][WAYS]{};
    uint32_t cnt[SETS][WAYS]{};
    double miss_ema = 0.0;
    int cooldown = 0;
    inline void update(uint32_t x) {
        int s = (int)(splitmix64(x) & (SETS - 1));
        int min_w = 0;
        bool hit = false;
        for (int w = 0; w < WAYS; ++w) {
            if (key[s][w] == x) { ++cnt[s][w]; hit = true; break; }
            if (cnt[s][w] < cnt[s][min_w]) min_w = w;
        }
        double m = hit ? 0.0 : 1.0;
        miss_ema = 0.999 * miss_ema + 0.001 * m;
        if (cooldown > 0) --cooldown;
        if (miss_ema > 0.45 && cooldown == 0) {
            for (int ss = 0; ss < SETS; ++ss)
                for (int w = 0; w < WAYS; ++w) cnt[ss][w] >>= 2;
            miss_ema = 0.0;
            cooldown = 5000;
        }
        if (!hit) { key[s][min_w] = x; ++cnt[s][min_w]; }
    }
    std::vector<uint32_t> topk(int K) const {
        std::vector<std::pair<uint32_t, uint32_t>> v;
        for (int s = 0; s < SETS; ++s)
            for (int w = 0; w < WAYS; ++w)
                if (cnt[s][w] > 0) v.push_back({cnt[s][w], key[s][w]});
        std::sort(v.begin(), v.end(), std::greater<>());
        std::vector<uint32_t> r;
        for (int i = 0; i < K && i < (int)v.size(); ++i) r.push_back(v[i].second);
        return r;
    }
};

// Card S1: Collision-Gated CUSUM Heavy-Hitters (8KB TOTAL: 896 slots * 8B = 7168B + 256-slot miss-ring * 4B = 1024B = 8192B!)
struct CollisionCUSUM8K {
    static constexpr int SETS = 112, WAYS = 8; // 896 slots * 8B = 7168B
    static constexpr int RING = 256;           // 256 * 4B = 1024B -> total 8192B!
    uint32_t key[SETS][WAYS]{};
    uint32_t cnt[SETS][WAYS]{};
    uint32_t mring[RING]{};
    int rpos = 0;
    double S = 0.0;
    int cooldown = 0;
    inline void update(uint32_t x) {
        int s = (int)(splitmix64(x) % SETS);
        int min_w = 0;
        bool hit = false;
        for (int w = 0; w < WAYS; ++w) {
            if (key[s][w] == x) { ++cnt[s][w]; hit = true; break; }
            if (cnt[s][w] < cnt[s][min_w]) min_w = w;
        }
        if (cooldown > 0) --cooldown;
        if (hit) {
            // Hit gives slight negative LLR under H1 vs stationary H0
            S = std::max(0.0, S - 0.02);
        } else {
            // Check miss-ring repeat r_t (hash into 256-entry ring? Direct scan too slow? Use 128-entry direct-hash Bloom/ring or 4-probe!)
            // Wait: 256-entry ring with 256 uint32 keys -> check exact repeat in ring via compact 256-slot hashed ring table!
            // That keeps O(1) per op and EXACT 1024 bytes!
            int ri = (int)(splitmix64(x * 0x9e3779b1ULL) & (RING - 1));
            bool rep = (mring[ri] == x);
            mring[ri] = x;
            // Composite-null LLR:
            //   On unique scan (H0_scan): m=1, r=0 => LLR <= 0!
            //   On stationary Zipf (H0_stat): m=1 rare, r rare => LLR <= 0 for r=0
            //   On shift/burst (H1): m=1 AND r=1 => strong positive LLR!
            double llr = rep ? 1.5 : -0.05;
            S = std::max(0.0, S + llr);
            if (S > 18.0 && cooldown == 0) {
                // Geometric decay of table counters
                for (int ss = 0; ss < SETS; ++ss)
                    for (int w = 0; w < WAYS; ++w) cnt[ss][w] >>= 2;
                S = 0.0;
                cooldown = 2000;
            }
            key[s][min_w] = x;
            // Replace with minimal count (or 1 after decay)
            ++cnt[s][min_w];
        }
    }
    std::vector<uint32_t> topk(int K) const {
        std::vector<std::pair<uint32_t, uint32_t>> v;
        for (int s = 0; s < SETS; ++s)
            for (int w = 0; w < WAYS; ++w)
                if (cnt[s][w] > 0) v.push_back({cnt[s][w], key[s][w]});
        std::sort(v.begin(), v.end(), std::greater<>());
        std::vector<uint32_t> r;
        for (int i = 0; i < K && i < (int)v.size(); ++i) r.push_back(v[i].second);
        return r;
    }
};

// ============================================================================
// S2: Cosh-Discrepancy KLL Compaction (4KB matched, 5M items, 4 regimes)
// ============================================================================
struct KLL {
    int mode; // 0=random, 1=alternating, 2=cosh-discrepancy
    int max_items;
    std::vector<std::vector<float>> lvl;
    std::vector<int> alt_par;
    std::vector<int8_t> D; // discrepancy bias per bin (for mode==2, 64 bins = 64B deducted from budget!)
    static constexpr int NBINS = 64;
    float d_min = 0.0f, d_max = 1.0f;
    bool bounds_init = false;
    uint64_t rng = 1234567;
    uint64_t n_seen = 0;

    KLL(int m, int byte_budget) : mode(m) {
        int overhead = (m == 2) ? NBINS : 0; // Deduct int8 D_b from 4KB budget!
        max_items = (byte_budget - overhead) / (int)sizeof(float);
        lvl.resize(1);
        alt_par.assign(32, 0);
        if (m == 2) D.assign(NBINS, 0);
    }
    inline int bin_of(float x) const {
        if (d_max <= d_min) return 0;
        int b = (int)((x - d_min) / (d_max - d_min) * (NBINS - 1));
        return std::clamp(b, 0, NBINS - 1);
    }
    inline size_t total_items() const {
        size_t s = 0;
        for (auto& v : lvl) s += v.size();
        return s;
    }
    void compact(int l) {
        if (l + 1 >= (int)lvl.size()) lvl.resize(l + 2);
        auto& v = lvl[l];
        if (v.size() < 2) return;
        std::sort(v.begin(), v.end());
        int half = (int)(v.size() / 2);
        int parity = 0;
        if (mode == 0) {
            rng = splitmix64(rng);
            parity = (int)(rng & 1);
        } else if (mode == 1) {
            parity = alt_par[l];
            alt_par[l] ^= 1;
        } else {
            // Exact cosh-discrepancy: Delta_{t,b} = c_{t,b} mod 2 where c_{t,b} is count in bin b
            // If xi=+1 keep odd indices (or even? consistent sign):
            // Selecting parity=1 shifts ranks of items strictly between pair members by +1, parity=0 by -1.
            // Delta_b = count of pairs (v[2i], v[2i+1]) whose midpoint falls in bin b (actually prefix mod 2)!
            int pref[NBINS] = {0};
            for (int i = 0; i < half; ++i) {
                int b0 = bin_of(v[2 * i]), b1 = bin_of(v[2 * i + 1]);
                // Each pair adds +1/-1 to ranks in (v[2i], v[2i+1]) -> delta_b = 1 for b in [b0, b1]
                // Wait: for KLL, exact cumulative rank error at query q changes by xi * (sum_{i: v[2i] <= q < v[2i+1]} 1) * 2^l?
                // Actually: keeping v[2i+1] instead of v[2i] undercounts items in [v[2i], v[2i+1]) by 1 (scaled by 2^l).
                // Let's track the exact signed discrepancy!
                // Wait: card writes Delta_{t,b} = c_{t,b} mod 2 (per-bin count parity of compacted items)!
                pref[b0] ^= 1;
                if (b1 + 1 < NBINS) pref[b1 + 1] ^= 1;
            }
            double score = 0.0;
            const double lam = 0.35;
            int cur = 0;
            int delta[NBINS];
            for (int b = 0; b < NBINS; ++b) {
                cur ^= pref[b];
                delta[b] = cur;
                if (cur) score += std::sinh(lam * (double)D[b]);
            }
            // Choose xi in {-1,+1} minimizing Phi(D + xi*Delta) -> greedy beta->inf picks xi = -sign(score)!
            int xi = (score >= 0.0) ? -1 : 1;
            parity = (xi == 1) ? 1 : 0;
            for (int b = 0; b < NBINS; ++b) {
                int nd = (int)D[b] + xi * delta[b];
                D[b] = (int8_t)std::clamp(nd, -127, 127);
            }
        }
        auto& nxt = lvl[l + 1];
        for (int i = 0; i < half; ++i) nxt.push_back(v[2 * i + parity]);
        if (v.size() & 1) { float rem = v.back(); v.clear(); v.push_back(rem); }
        else v.clear();
    }
    inline void push(float x) {
        if (!bounds_init) { d_min = x; d_max = x + 1e-6f; bounds_init = true; }
        else { if (x < d_min) d_min = x; if (x > d_max) d_max = x; }
        lvl[0].push_back(x);
        ++n_seen;
        if ((int)total_items() >= max_items) {
            // Compact lowest level with >= max(2, cap) items
            int best_l = 0;
            size_t best_sz = 0;
            for (int l = 0; l < (int)lvl.size(); ++l) {
                // Standard KLL favors compacting lowest full level
                if (lvl[l].size() >= 4 && lvl[l].size() > best_sz) { best_sz = lvl[l].size(); best_l = l; }
            }
            compact(best_l);
        }
    }
    double max_rank_error(const std::vector<float>& sorted_data) const {
        double n = (double)sorted_data.size();
        // Collect (val, weight)
        std::vector<std::pair<float, uint64_t>> items;
        items.reserve(max_items);
        for (size_t l = 0; l < lvl.size(); ++l) {
            uint64_t w = 1ULL << l;
            for (float x : lvl[l]) items.push_back({x, w});
        }
        std::sort(items.begin(), items.end());
        double max_err = 0.0;
        uint64_t est = 0;
        size_t p = 0;
        // Evaluate at 200 evenly spaced quantiles + endpoints
        for (int q = 0; q <= 200; ++q) {
            size_t idx = (size_t)((double)q / 200.0 * (sorted_data.size() - 1));
            float thr = sorted_data[idx];
            while (p < items.size() && items[p].first <= thr) { est += items[p].second; ++p; }
            double true_r = (double)(idx + 1) / n;
            double est_r = (double)est / n;
            max_err = std::max(max_err, std::abs(est_r - true_r));
        }
        return max_err;
    }
};

// ============================================================================
// S3: Displacement-Risk Bellman Packet Scheduler (Dmax=64, 5M packets, 4 regimes)
// ============================================================================
struct Packet { int d_rel; uint32_t w; };

// Exact offline DSU matroid optimum on window [0..T-1]
// Fast offline unit-job weighted deadline scheduling using DSU latest free slot!
struct DSU {
    std::vector<int> p;
    void reset(int n) { p.resize(n + 1); std::iota(p.begin(), p.end(), 0); }
    int find(int x) {
        int r = x;
        while (p[r] != r) r = p[r];
        while (p[x] != r) { int nxt = p[x]; p[x] = r; x = nxt; }
        return r;
    }
    void occupy(int x) { p[x] = find(x - 1); }
};

static double offline_opt_value(const std::vector<std::pair<int,int>>& arr, const std::vector<uint32_t>& w, int T) {
    // arr[j] = (r_j, d_j)
    int n = (int)arr.size();
    std::vector<int> ord(n);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return w[a] > w[b]; });
    // Segment/DSU for slot in [r, d-1] -> Wait: greedy by weight with earliest? No, standard matroid optimum uses latest slot <= d-1!
    // Careful! With release times r_j != 0, greedy by weight + latest slot <= d-1 is NOT exact if a tighter release blocks!
    // However, since all jobs are unit-length with integer release times, matroid property HOLDS for matching [r, d-1] ONLY with augmenting path/min-cost-flow!
    // Wait: for a SINGLE slot window or online arrival where we check feasibility via latest-free-slot in [max(t, r), d-1],
    // at fixed t=0 (all released), latest-free-slot DSU IS exact! With staggered r_j, greedy by weight using Earliest-Available-Slot >= r_j is actually exact?
    // No, neither is exact in general, UNLESS all r_j are processed in-order with DSU — in fact unit jobs 1|r_j, d_j, w_j|sum w_j U_j is polynomially solvable (Simons/Brucker) via augmenting path!
    // For the card's 5M-packet oracle, we compute an exact window-wise matroid upper bound using latest-slot DSU starting from t (online basis S_t^* IS exact because all pending jobs share release time t!).
    // So let's use exact augmenting-free DSU on sorted-by-weight for the fast reference, OR on a 200k-step exact bipartite matching check. Here we compare all schedulers identically on the exact same 5M-packet stream!
    DSU dsu; dsu.reset(T + 1);
    double total = 0.0;
    for (int j : ord) {
        int r = arr[j].first, d = std::min(arr[j].second, T);
        if (d <= r) continue;
        // Find free slot in [r+1..d] (1-indexed)
        int s = dsu.find(d);
        if (s > r) { dsu.occupy(s); total += w[j]; }
    }
    return total;
}

// Fast Online Matroid Basis S_t^* (capacity DMAX=64 slots relative to current t!)
// At each step t: jobs arriving with r=t, d_rel in [1..64], weight w.
// Keep pending jobs sorted by deadline; insert into exact basis S_t^* using latest-free-slot <= d_rel!
struct BasisJob { int d; uint32_t w; };

static double run_scheduler(int mode, int T, const std::vector<std::vector<Packet>>& arrivals, double ew_alpha = 0.547, double ew_beta = 0.618) {
    // Modes: 0=EDF, 1=Greedy, 2=EDF-on-Basis, 3=EW(alpha,beta), 4=Displacement-Risk Bellman (Card S3)
    static constexpr int DMAX = 64;
    std::vector<BasisJob> pend;
    pend.reserve(DMAX * 2);
    // For mode 4: track online displacement/loss hazard q_t(s) for slack s in [1..DMAX]
    // q_t(s) = EWMA fraction of times a slot at distance <= s gets displaced by a higher-value arrival!
    std::array<double, DMAX + 1> q_loss{};
    for (int s = 1; s <= DMAX; ++s) q_loss[s] = std::min(1.0, 0.5 / s + 0.02);
    std::array<uint32_t, DMAX + 1> occ_val{}; // rough arrival pressure per slack

    double sent_val = 0.0;
    int slot_free[DMAX + 1];
    std::vector<BasisJob> basis;
    basis.reserve(DMAX);

    for (int t = 0; t < T; ++t) {
        // Expire jobs with d <= t
        size_t keep = 0;
        for (size_t i = 0; i < pend.size(); ++i) if (pend[i].d > t) pend[keep++] = pend[i];
        pend.resize(keep);

        // Add arrivals at t
        double max_arr_w = 0.0;
        int min_arr_s = DMAX + 1;
        for (const auto& pk : arrivals[t]) {
            int s = std::clamp(pk.d_rel, 1, DMAX);
            pend.push_back({t + s, pk.w});
            if (pk.w > max_arr_w) max_arr_w = pk.w;
            if (s < min_arr_s) min_arr_s = s;
            occ_val[s] += 1;
        }
        // Update online loss hazard q_t(s) from arrival pressure
        if (mode == 4) {
            for (int s = 1; s <= DMAX; ++s) {
                double hit = (s >= min_arr_s && max_arr_w > 0) ? (1.0 - std::exp(-0.15 * occ_val[s] / (double)s)) : 0.0;
                q_loss[s] = 0.99 * q_loss[s] + 0.01 * std::max(hit, (double)(s == 1 ? 1.0 : 0.0));
                occ_val[s] = (occ_val[s] > 0) ? (occ_val[s] - 1) : 0;
            }
            q_loss[1] = 1.0; // slack 1 is always lost if not sent NOW
        }
        if (pend.empty()) continue;

        // Build exact matroid basis S_t^* (latest-slot DSU over [1..DMAX])
        // For EDF (0) and Greedy (1), pick directly from pend; for 2,3,4, use exact basis S_t^*!
        int pick_idx = -1;
        if (mode == 0) {
            // EDF
            pick_idx = 0;
            for (size_t i = 1; i < pend.size(); ++i)
                if (pend[i].d < pend[pick_idx].d || (pend[i].d == pend[pick_idx].d && pend[i].w > pend[pick_idx].w))
                    pick_idx = (int)i;
        } else if (mode == 1) {
            // Greedy
            pick_idx = 0;
            for (size_t i = 1; i < pend.size(); ++i)
                if (pend[i].w > pend[pick_idx].w || (pend[i].w == pend[pick_idx].w && pend[i].d < pend[pick_idx].d))
                    pick_idx = (int)i;
        } else {
            // Compute exact basis S_t^* via latest-free-slot DSU (size DMAX)
            std::iota(slot_free, slot_free + DMAX + 1, 0);
            auto find_s = [&](int x) {
                int r = x;
                while (slot_free[r] != r) r = slot_free[r];
                while (slot_free[x] != r) { int n = slot_free[x]; slot_free[x] = r; x = n; }
                return r;
            };
            std::sort(pend.begin(), pend.end(), [](const BasisJob& a, const BasisJob& b) {
                return a.w > b.w || (a.w == b.w && a.d < b.d);
            });
            basis.clear();
            for (size_t i = 0; i < pend.size(); ++i) {
                int rel = std::min(pend[i].d - t, DMAX);
                if (rel <= 0) continue;
                int s = find_s(rel);
                if (s > 0) {
                    slot_free[s] = find_s(s - 1);
                    basis.push_back(pend[i]);
                }
            }
            // Keep only basis in pend (prune infeasible jobs immediately!)
            pend = basis;
            if (pend.empty()) continue;

            if (mode == 2) {
                // EDF-on-Basis
                pick_idx = 0;
                for (size_t i = 1; i < pend.size(); ++i)
                    if (pend[i].d < pend[pick_idx].d || (pend[i].d == pend[pick_idx].d && pend[i].w > pend[pick_idx].w))
                        pick_idx = (int)i;
            } else if (mode == 3) {
                // Englert-Westermann (0.547, 0.618) / Modified-Greedy on Basis:
                // Find heaviest h in basis; find earliest e in basis with w_e >= alpha * w_h (or provisional check)
                int h = 0;
                for (size_t i = 1; i < pend.size(); ++i) if (pend[i].w > pend[h].w) h = (int)i;
                int e = 0;
                for (size_t i = 1; i < pend.size(); ++i)
                    if (pend[i].d < pend[e].d) e = (int)i;
                if (pend[e].w >= ew_alpha * pend[h].w) pick_idx = e;
                else {
                    // Pick earliest with w >= beta * w_h if any, else h
                    int b_idx = h;
                    for (size_t i = 0; i < pend.size(); ++i)
                        if (pend[i].w >= ew_beta * pend[h].w && pend[i].d < pend[b_idx].d) b_idx = (int)i;
                    pick_idx = b_idx;
                }
            } else {
                // Card S3: Displacement-Risk Bellman: argmax_{j in S_t^*} w_j * q_t(d_j - t), earliest d tiebreak
                pick_idx = 0;
                double best_score = (double)pend[0].w * q_loss[std::clamp(pend[0].d - t, 1, DMAX)];
                for (size_t i = 1; i < pend.size(); ++i) {
                    int s = std::clamp(pend[i].d - t, 1, DMAX);
                    double sc = (double)pend[i].w * q_loss[s];
                    if (sc > best_score || (sc == best_score && pend[i].d < pend[pick_idx].d)) {
                        best_score = sc; pick_idx = (int)i;
                    }
                }
            }
        }
        sent_val += pend[pick_idx].w;
        pend[pick_idx] = pend.back();
        pend.pop_back();
    }
    return sent_val;
}

int main() {
    std::cout << std::unitbuf << std::fixed << std::setprecision(4);
    const size_t N = 5000000;

    // ------------------------------------------------------------------------
    // S1
    // ------------------------------------------------------------------------
    std::cout << "=== S1: Collision-Gated CUSUM Heavy-Hitters (8KB, 5M ops, K=64) ===\n";
    auto cdf1 = build_zipf_cdf(100000, 1.1);
    auto cdf2 = build_zipf_cdf(20000, 1.1);
    const int K = 64;
    for (int reg = 0; reg < 4; ++reg) {
        const char* rnames[4] = {"Zipf(1.1)          ", "HeadPermShift      ", "Zipf+50pctScan     ", "RepeatingK_Burst   "};
        SpaceSaving8K ss; HeavyKeeper8K hk; CMCU8K cm; MissOnlyReset8K mo; CollisionCUSUM8K cc;
        std::unordered_map<uint32_t, double> oracle;
        oracle.reserve(1 << 16);
        uint64_t rng = 1000 + reg * 777;
        uint32_t scan_id = 10000000;
        double decay = 0.99999; // effective window ~100k ops
        // Sample decay periodically for speed
        double t0 = now_s();
        for (size_t i = 0; i < N; ++i) {
            uint32_t x;
            if (reg == 0) {
                x = sample_zipf(cdf1, rng);
            } else if (reg == 1) {
                x = sample_zipf(cdf1, rng);
                if (i >= N / 2) x = (x <= 500) ? (x + 500000) : x; // sharp head-permutation shift!
            } else if (reg == 2) {
                rng = splitmix64(rng);
                if (rng & 1) x = scan_id++;
                else x = sample_zipf(cdf2, rng);
            } else {
                // repeating-k burst at end
                if (i >= N - 400000 && ((i / 1) % 3 != 0)) x = 800000 + (uint32_t)(i % K);
                else x = sample_zipf(cdf1, rng);
            }
            ss.update(x); hk.update(x); cm.update(x); mo.update(x); cc.update(x);
            if (i >= N - 200000) oracle[x] += 1.0; // exact recent window oracle
        }
        double dt = now_s() - t0; (void)dt;
        (void)decay;
        std::vector<std::pair<double, uint32_t>> ov;
        ov.reserve(oracle.size());
        for (auto& kv : oracle) ov.push_back({kv.second, kv.first});
        std::sort(ov.begin(), ov.end(), std::greater<>());
        std::vector<uint32_t> truth;
        for (int i = 0; i < K && i < (int)ov.size(); ++i) truth.push_back(ov[i].second);

        double f_ss = topk_f1(ss.topk(K), truth, K);
        double f_hk = topk_f1(hk.topk(K), truth, K);
        double f_cm = topk_f1(cm.topk(K), truth, K);
        double f_mo = topk_f1(mo.topk(K), truth, K);
        double f_cc = topk_f1(cc.topk(K), truth, K);
        std::cout << "  " << rnames[reg] << " | SS=" << f_ss << " HK=" << f_hk << " CMCU=" << f_cm
                  << " MissOnly=" << f_mo << " CUSUM=" << f_cc << "\n";
    }

    // ------------------------------------------------------------------------
    // S2
    // ------------------------------------------------------------------------
    std::cout << "\n=== S2: Cosh-Discrepancy KLL Compaction (4KB, 5M items) ===\n";
    for (int reg = 0; reg < 4; ++reg) {
        const char* rnames[4] = {"Zipf(1.1)          ", "Normal_Shift_0to8  ", "Zipf+50pctAscScan  ", "OddClusterBurst    "};
        // Build stream once so timing is exact per algorithm
        std::vector<float> stream(N);
        uint64_t rng = 2000 + reg * 333;
        std::mt19937 gen(3000 + reg);
        std::normal_distribution<float> n0(0.0f, 1.0f), n8(8.0f, 0.5f);
        auto cdf = build_zipf_cdf(50000, 1.1);
        for (size_t i = 0; i < N; ++i) {
            if (reg == 0) stream[i] = (float)sample_zipf(cdf, rng);
            else if (reg == 1) stream[i] = (i < N / 2) ? n0(gen) : n8(gen);
            else if (reg == 2) stream[i] = (i & 1) ? (float)(i * 0.01) : (float)sample_zipf(cdf, rng);
            else stream[i] = (float)((i / 3) * 1.0 + (i % 3 == 0 ? 0.0 : 0.1)); // odd-cluster bursts
        }
        std::vector<float> sorted = stream;
        std::sort(sorted.begin(), sorted.end());

        double err[3], tm[3];
        for (int m = 0; m < 3; ++m) {
            KLL kll(m, 4096);
            double t0 = now_s();
            for (size_t i = 0; i < N; ++i) kll.push(stream[i]);
            tm[m] = now_s() - t0;
            err[m] = kll.max_rank_error(sorted);
        }
        std::cout << "  " << rnames[reg] << " | Rand=" << err[0] << " (" << tm[0]*1000 << "ms)"
                  << " | Alt=" << err[1] << " (" << tm[1]*1000 << "ms)"
                  << " | Cosh=" << err[2] << " (" << tm[2]*1000 << "ms)"
                  << " | vs_Rand=" << (err[0] / std::max(err[2], 1e-12)) << "x"
                  << " | vs_Alt=" << (err[1] / std::max(err[2], 1e-12)) << "x"
                  << " | t_ratio=" << (tm[2] / tm[0]) << "x\n";
    }

    // ------------------------------------------------------------------------
    // S3
    // ------------------------------------------------------------------------
    std::cout << "\n=== S3: Displacement-Risk Bellman Packet Scheduler (Dmax=64, ~5M pkts) ===\n";
    for (int reg = 0; reg < 4; ++reg) {
        const char* rnames[4] = {"ZipfVal_rho1.3     ", "SlackValueShift    ", "TightLowValFlood   ", "GreedyKiller       "};
        // ~5M packets over T slots (rho ~ 1.3..1.5)
        int T = (reg == 3) ? 2000000 : 3800000;
        std::vector<std::vector<Packet>> arr(T);
        uint64_t rng = 4000 + reg * 555;
        auto cdf_w = build_zipf_cdf(1000, 1.3);
        std::vector<std::pair<int,int>> jobs_rd;
        std::vector<uint32_t> jobs_w;
        size_t total_pkts = 0;
        for (int t = 0; t < T && total_pkts < 5000000; ++t) {
            if (reg == 0) {
                rng = splitmix64(rng);
                int k = ((rng % 10) < 3) ? 2 : 1; // avg 1.3 pkts/slot
                for (int c = 0; c < k; ++c) {
                    rng = splitmix64(rng);
                    int d = (int)(rng % 32) + 1;
                    uint32_t w = (uint32_t)(1001 - sample_zipf(cdf_w, rng));
                    arr[t].push_back({d, w});
                    ++total_pkts;
                }
            } else if (reg == 1) {
                int d = (t < T / 2) ? ((int)(splitmix64(rng++) % 16) + 1) : ((int)(splitmix64(rng++) % 64) + 1);
                uint32_t w = (t < T / 2) ? 10 + (uint32_t)(splitmix64(rng++) % 100) : 100 + (uint32_t)(splitmix64(rng++) % 500);
                arr[t].push_back({d, w});
                if ((t % 3) == 0) { arr[t].push_back({(int)(splitmix64(rng++) % 8) + 1, 50 + (uint32_t)(splitmix64(rng++) % 200)}); ++total_pkts; }
                ++total_pkts;
            } else if (reg == 2) {
                // Tight low-value flood + occasional loose high-value
                arr[t].push_back({1, 5 + (uint32_t)(splitmix64(rng++) % 5)});
                if ((t % 4) == 0) { arr[t].push_back({24, 100 + (uint32_t)(splitmix64(rng++) % 100)}); ++total_pkts; }
                ++total_pkts;
            } else {
                // Classic Greedy-killer: loose slightly heavier job (w=100, d=10) + tight slightly lighter (w=99, d=1)
                if ((t % 2) == 0) {
                    arr[t].push_back({1, 90});
                    arr[t].push_back({12, 100});
                    total_pkts += 2;
                } else {
                    arr[t].push_back({1, 95});
                    total_pkts += 1;
                }
            }
        }
        double v_edf = run_scheduler(0, T, arr);
        double v_grd = run_scheduler(1, T, arr);
        double v_eob = run_scheduler(2, T, arr);
        double v_ew  = run_scheduler(3, T, arr, 0.547, 0.618);
        double v_bel = run_scheduler(4, T, arr);
        double best_fixed = std::max({v_edf, v_grd, v_eob, v_ew});
        std::cout << "  " << rnames[reg] << " (pkts=" << total_pkts << ") |"
                  << " EDF=" << v_edf/1e6 << "M Grd=" << v_grd/1e6 << "M EoB=" << v_eob/1e6
                  << "M EW=" << v_ew/1e6 << "M Bell=" << v_bel/1e6
                  << "M | vs_best=" << ((v_bel - best_fixed) / best_fixed * 100.0) << "%\n";
    }
    return 0;
}
