// bench_destroy.cpp
// H2 Execution Falsifier for Wide-Hunt Draw #2 (Destroy):
//   G1: Watch-Free 3-SAT BCP (AVX2 3-bit machine vs tuned 2WL w/ blockers + inline binary)
//   G2: Queue-Free Exact Weighted APSP w in [1,16] (64-src bit-parallel ring vs 4-ary Dijkstra & Dial, 20T)
//   G3: Stack-Free Exact K4 Counting (upper-tri bit-matrix popcnt vs tuned kClist, 20T)
// Build: g++ -O3 -march=native -fopenmp -std=c++20 -mavx2 -o bench_destroy.exe bench_destroy.cpp

#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

static inline double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// ============================================================================
// G1: Watch-Free 3-SAT BCP vs Tuned 2WL (blockers + inline binary clauses)
// ============================================================================
struct CNF {
    int n_vars = 0;
    std::vector<std::array<int, 3>> c3; // 3-clauses (lit = 2*v + sign, sign=0 pos, 1 neg)
    std::vector<std::array<int, 2>> c2; // binary clauses
    std::vector<int> units;
};

static CNF gen_random_3sat(int n, double ratio, uint64_t seed) {
    std::mt19937_64 rng(seed);
    int m = static_cast<int>(n * ratio);
    CNF cnf;
    cnf.n_vars = n;
    for (int i = 0; i < m; ++i) {
        int v0 = rng() % n, v1 = rng() % n, v2 = rng() % n;
        while (v1 == v0) v1 = rng() % n;
        while (v2 == v0 || v2 == v1) v2 = rng() % n;
        cnf.c3.push_back({2*v0 + (int)(rng()&1), 2*v1 + (int)(rng()&1), 2*v2 + (int)(rng()&1)});
    }
    return cnf;
}

static CNF gen_grid_3col(int H, int W, uint64_t seed) {
    // Grid 3-coloring: 3*H*W vars; at-least-one (3-clause) + at-most-one (3 binary) + edge conflicts (3 binary)
    // Kept m <= 4096! e.g. H=16, W=16 -> 256 nodes, 768 vars, 256*4 + ~480*3 = ~2464 clauses <= 4096!
    std::mt19937_64 rng(seed);
    CNF cnf;
    int nv = 3 * H * W;
    cnf.n_vars = nv;
    auto vid = [&](int r, int c, int k) { return (r * W + c) * 3 + k; };
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            int a = vid(r,c,0), b = vid(r,c,1), d = vid(r,c,2);
            cnf.c3.push_back({2*a, 2*b, 2*d});
            cnf.c2.push_back({2*a+1, 2*b+1});
            cnf.c2.push_back({2*a+1, 2*d+1});
            cnf.c2.push_back({2*b+1, 2*d+1});
            if (r + 1 < H) {
                for (int k = 0; k < 3; ++k)
                    cnf.c2.push_back({2*vid(r,c,k)+1, 2*vid(r+1,c,k)+1});
            }
            if (c + 1 < W) {
                for (int k = 0; k < 3; ++k)
                    cnf.c2.push_back({2*vid(r,c,k)+1, 2*vid(r,c+1,k)+1});
            }
        }
    }
    // Add a few random symmetry-breaking / pinning unit/binary constraints so search triggers conflicts
    int pins = (int)(rng() % 4) + 1;
    for (int p = 0; p < pins; ++p) {
        int r = rng() % H, c = rng() % W, k = rng() % 3;
        cnf.units.push_back(2 * vid(r, c, k));
    }
    return cnf;
}

// Baseline: Tuned 2WL with blocker literals & inline binary clauses
struct Solver2WL {
    int n, nlit;
    std::vector<int8_t> val; // -1 undef, 0 false, 1 true (indexed by var)
    std::vector<int> trail;
    std::vector<int> trail_lim;
    size_t qhead = 0;
    std::vector<std::array<int, 3>> c3;
    std::vector<std::vector<int>> bin; // bin[lit] = list of implied lits (~lit -> other)
    struct Watch { int blocker; int cid; };
    std::vector<std::vector<Watch>> ws;
    uint64_t props = 0, conflicts = 0;

    explicit Solver2WL(const CNF& cnf) : n(cnf.n_vars), nlit(2 * cnf.n_vars), val(n, -1), bin(nlit), ws(nlit), c3(cnf.c3) {
        for (auto& b : cnf.c2) {
            bin[b[0] ^ 1].push_back(b[1]);
            bin[b[1] ^ 1].push_back(b[0]);
        }
        for (int i = 0; i < (int)c3.size(); ++i) {
            auto& cl = c3[i];
            ws[cl[0] ^ 1].push_back({cl[1], i});
            ws[cl[1] ^ 1].push_back({cl[0], i});
        }
    }
    inline int8_t lit_val(int l) const {
        int8_t v = val[l >> 1];
        return v < 0 ? -1 : (v ^ (l & 1));
    }
    inline bool enqueue(int l) {
        int8_t lv = lit_val(l);
        if (lv >= 0) return lv == 1;
        val[l >> 1] = static_cast<int8_t>((l & 1) ^ 1);
        trail.push_back(l);
        return true;
    }
    bool propagate() {
        while (qhead < trail.size()) {
            int p = trail[qhead++];
            ++props;
            // 1. Inline binary clauses
            for (int q : bin[p]) {
                if (!enqueue(q)) { ++conflicts; return false; }
            }
            // 2. 2WL with blocker literals
            auto& wl = ws[p];
            size_t j = 0;
            for (size_t i = 0; i < wl.size(); ++i) {
                Watch w = wl[i];
                if (lit_val(w.blocker) == 1) { wl[j++] = w; continue; }
                auto& cl = c3[w.cid];
                int fp = p ^ 1;
                if (cl[0] == fp) std::swap(cl[0], cl[1]);
                int first = cl[0];
                if (lit_val(first) == 1) { wl[j++] = {first, w.cid}; continue; }
                // Check cl[2]
                if (lit_val(cl[2]) != 0) {
                    std::swap(cl[1], cl[2]);
                    ws[cl[1] ^ 1].push_back({first, w.cid});
                    continue;
                }
                wl[j++] = {first, w.cid};
                if (!enqueue(first)) {
                    // Copy remaining watches
                    while (++i < wl.size()) wl[j++] = wl[i];
                    wl.resize(j);
                    ++conflicts;
                    return false;
                }
            }
            wl.resize(j);
        }
        return true;
    }
    void new_level() { trail_lim.push_back((int)trail.size()); }
    void backtrack() {
        int lim = trail_lim.back(); trail_lim.pop_back();
        while ((int)trail.size() > lim) {
            int l = trail.back(); trail.pop_back();
            val[l >> 1] = -1;
        }
        qhead = trail.size();
    }
    // Fixed deterministic DPLL up to node budget (same search tree for both solvers!)
    int solve_dpll(int max_decisions, int& dec_used) {
        if (!propagate()) return 0;
        // Pick first unassigned variable (deterministic across solvers)
        int pick = -1;
        for (int v = 0; v < n; ++v) if (val[v] < 0) { pick = v; break; }
        if (pick < 0) return 1; // SAT
        if (dec_used >= max_decisions) return 2; // budget hit
        ++dec_used;
        new_level();
        enqueue(2 * pick);
        int r = solve_dpll(max_decisions, dec_used);
        if (r == 1 || r == 2) return r;
        backtrack();
        new_level();
        enqueue(2 * pick + 1);
        r = solve_dpll(max_decisions, dec_used);
        if (r == 1 || r == 2) return r;
        backtrack();
        return 0;
    }
};

// Card G1: Watch-Free 3-SAT BCP (AVX2 256-clause blocks, 3 bits/clause: sat, s1, s0)
struct SolverWatchFree {
    int n, nlit, nblk, ncl;
    std::vector<int8_t> val;
    std::vector<int> trail;
    std::vector<int> trail_lim;
    size_t qhead = 0;
    // Block state: aligned 32-byte arrays of 256-bit blocks
    std::vector<__m256i> sat, s1, s0;
    struct Snap { std::vector<__m256i> sat, s1, s0; int tlim; };
    std::vector<Snap> snaps;
    // pos[lit][blk] and neg[lit][blk]
    std::vector<__m256i> pos, neg; // size nlit * nblk
    // Clause literals stored ONLY for reading on unit bits
    std::vector<std::array<int, 3>> clits; // 2-clauses have clits[cid][2] == -1
    uint64_t props = 0, conflicts = 0;

    explicit SolverWatchFree(const CNF& cnf) : n(cnf.n_vars), nlit(2 * cnf.n_vars), val(n, -1) {
        ncl = (int)(cnf.c3.size() + cnf.c2.size());
        nblk = (ncl + 255) / 256;
        sat.assign(nblk, _mm256_setzero_si256());
        s1.assign(nblk, _mm256_setzero_si256());
        s0.assign(nblk, _mm256_setzero_si256());
        pos.assign((size_t)nlit * nblk, _mm256_setzero_si256());
        neg.assign((size_t)nlit * nblk, _mm256_setzero_si256());
        clits.resize(nblk * 256, {-1, -1, -1});

        auto set_bit = [&](std::vector<__m256i>& arr, int idx, int cid) {
            int b = cid >> 8, off = cid & 255;
            uint64_t* w = reinterpret_cast<uint64_t*>(&arr[(size_t)idx * nblk + b]);
            w[off >> 6] |= (1ULL << (off & 63));
        };
        int cid = 0;
        for (auto& c : cnf.c3) {
            clits[cid] = c;
            for (int k = 0; k < 3; ++k) {
                set_bit(pos, c[k], cid);
                set_bit(neg, c[k] ^ 1, cid);
            }
            ++cid;
        }
        for (auto& c : cnf.c2) {
            clits[cid] = {c[0], c[1], -1};
            // Binary init: s0 = 1
            int b = cid >> 8, off = cid & 255;
            uint64_t* w = reinterpret_cast<uint64_t*>(&s0[b]);
            w[off >> 6] |= (1ULL << (off & 63));
            for (int k = 0; k < 2; ++k) {
                set_bit(pos, c[k], cid);
                set_bit(neg, c[k] ^ 1, cid);
            }
            ++cid;
        }
        snaps.reserve(n + 4);
    }
    inline int8_t lit_val(int l) const {
        int8_t v = val[l >> 1];
        return v < 0 ? -1 : (v ^ (l & 1));
    }
    inline bool enqueue(int l) {
        int8_t lv = lit_val(l);
        if (lv >= 0) return lv == 1;
        val[l >> 1] = static_cast<int8_t>((l & 1) ^ 1);
        trail.push_back(l);
        return true;
    }
    bool propagate() {
        const __m256i ones = _mm256_set1_epi64x(-1);
        while (qhead < trail.size()) {
            int l = trail[qhead++];
            ++props;
            const __m256i* pl = &pos[(size_t)l * nblk];
            const __m256i* nl = &neg[(size_t)l * nblk];
            for (int b = 0; b < nblk; ++b) {
                __m256i msat = _mm256_or_si256(sat[b], pl[b]);
                __m256i nb = nl[b];
                __m256i ms0 = s0[b];
                __m256i ms1 = s1[b];
                __m256i c = _mm256_and_si256(ms0, nb);
                ms0 = _mm256_xor_si256(ms0, nb);
                ms1 = _mm256_xor_si256(ms1, c);
                sat[b] = msat; s0[b] = ms0; s1[b] = ms1;

                __m256i unsat = _mm256_andnot_si256(msat, ones);
                __m256i conf = _mm256_and_si256(unsat, _mm256_and_si256(ms1, ms0));
                if (!_mm256_testz_si256(conf, conf)) { ++conflicts; return false; }

                __m256i unit = _mm256_and_si256(_mm256_and_si256(unsat, _mm256_andnot_si256(ms0, ms1)), nb);
                if (!_mm256_testz_si256(unit, unit)) {
                    alignas(32) uint64_t uw[4];
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(uw), unit);
                    for (int w = 0; w < 4; ++w) {
                        uint64_t bits = uw[w];
                        while (bits) {
                            int tz = __builtin_ctzll(bits);
                            bits &= bits - 1;
                            int cid = (b << 8) + (w << 6) + tz;
                            const auto& cl = clits[cid];
                            int imp = -1;
                            if (lit_val(cl[0]) < 0) imp = cl[0];
                            else if (lit_val(cl[1]) < 0) imp = cl[1];
                            else if (cl[2] >= 0 && lit_val(cl[2]) < 0) imp = cl[2];
                            if (imp >= 0) {
                                if (!enqueue(imp)) { ++conflicts; return false; }
                            } else {
                                // Already satisfied or conflict
                                if (lit_val(cl[0]) != 1 && lit_val(cl[1]) != 1 && (cl[2] < 0 || lit_val(cl[2]) != 1)) {
                                    ++conflicts; return false;
                                }
                            }
                        }
                    }
                }
            }
        }
        return true;
    }
    void new_level() {
        snaps.push_back({sat, s1, s0, (int)trail.size()});
    }
    void backtrack() {
        auto& sn = snaps.back();
        sat = std::move(sn.sat); s1 = std::move(sn.s1); s0 = std::move(sn.s0);
        int lim = sn.tlim;
        snaps.pop_back();
        while ((int)trail.size() > lim) {
            int l = trail.back(); trail.pop_back();
            val[l >> 1] = -1;
        }
        qhead = trail.size();
    }
    int solve_dpll(int max_decisions, int& dec_used) {
        if (!propagate()) return 0;
        int pick = -1;
        for (int v = 0; v < n; ++v) if (val[v] < 0) { pick = v; break; }
        if (pick < 0) return 1;
        if (dec_used >= max_decisions) return 2;
        ++dec_used;
        new_level();
        enqueue(2 * pick);
        int r = solve_dpll(max_decisions, dec_used);
        if (r == 1 || r == 2) return r;
        backtrack();
        new_level();
        enqueue(2 * pick + 1);
        r = solve_dpll(max_decisions, dec_used);
        if (r == 1 || r == 2) return r;
        backtrack();
        return 0;
    }
};

// ============================================================================
// G2: Queue-Free Exact Weighted APSP (w in [1,16], 20T)
// ============================================================================
struct WGraph {
    int V;
    std::vector<int> head;
    std::vector<int> to;
    std::vector<uint8_t> wt;
};

static WGraph make_wgrid(int side, int W, uint64_t seed) {
    std::mt19937_64 rng(seed);
    int V = side * side;
    std::vector<std::vector<std::pair<int,uint8_t>>> adj(V);
    auto add = [&](int u, int v, uint8_t w) { adj[u].push_back({v, w}); adj[v].push_back({u, w}); };
    for (int r = 0; r < side; ++r) {
        for (int c = 0; c < side; ++c) {
            int u = r * side + c;
            if (r + 1 < side) add(u, (r + 1) * side + c, (uint8_t)((rng() % W) + 1));
            if (c + 1 < side) add(u, r * side + (c + 1), (uint8_t)((rng() % W) + 1));
        }
    }
    WGraph g; g.V = V; g.head.resize(V + 1, 0);
    for (int u = 0; u < V; ++u) {
        g.head[u + 1] = g.head[u] + (int)adj[u].size();
        for (auto& e : adj[u]) { g.to.push_back(e.first); g.wt.push_back(e.second); }
    }
    return g;
}

static WGraph make_wba(int V, int m_attach, int W, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<std::vector<std::pair<int,uint8_t>>> adj(V);
    std::vector<int> pool; pool.reserve(V * m_attach * 2);
    int k0 = m_attach + 1;
    for (int i = 0; i < k0; ++i)
        for (int j = i + 1; j < k0; ++j) {
            uint8_t w = (uint8_t)((rng() % W) + 1);
            adj[i].push_back({j, w}); adj[j].push_back({i, w});
            pool.push_back(i); pool.push_back(j);
        }
    for (int v = k0; v < V; ++v) {
        std::vector<int> chosen;
        while ((int)chosen.size() < m_attach) {
            int u = pool[rng() % pool.size()];
            if (std::find(chosen.begin(), chosen.end(), u) == chosen.end()) chosen.push_back(u);
        }
        for (int u : chosen) {
            uint8_t w = (uint8_t)((rng() % W) + 1);
            adj[v].push_back({u, w}); adj[u].push_back({v, w});
            pool.push_back(v); pool.push_back(u);
        }
    }
    WGraph g; g.V = V; g.head.resize(V + 1, 0);
    for (int u = 0; u < V; ++u) {
        g.head[u + 1] = g.head[u] + (int)adj[u].size();
        for (auto& e : adj[u]) { g.to.push_back(e.first); g.wt.push_back(e.second); }
    }
    return g;
}

// Baseline 1: 4-ary Heap Dijkstra (20T)
static std::pair<uint64_t, int> apsp_dijkstra4(const WGraph& g) {
    int V = g.V;
    uint64_t total_dist = 0;
    int diam = 0;
    #pragma omp parallel reduction(+:total_dist) reduction(max:diam)
    {
        std::vector<int> dist(V);
        std::vector<std::pair<int,int>> heap;
        heap.reserve(V * 2);
        auto push_h = [&](int d, int u) {
            heap.push_back({d, u});
            size_t i = heap.size() - 1;
            while (i > 0) {
                size_t p = (i - 1) >> 2;
                if (heap[p].first <= heap[i].first) break;
                std::swap(heap[p], heap[i]);
                i = p;
            }
        };
        auto pop_h = [&]() {
            auto top = heap[0];
            heap[0] = heap.back(); heap.pop_back();
            size_t sz = heap.size(), i = 0;
            while (true) {
                size_t c = (i << 2) + 1;
                if (c >= sz) break;
                size_t best = c;
                for (size_t k = 1; k < 4 && c + k < sz; ++k)
                    if (heap[c + k].first < heap[best].first) best = c + k;
                if (heap[i].first <= heap[best].first) break;
                std::swap(heap[i], heap[best]);
                i = best;
            }
            return top;
        };
        #pragma omp for schedule(dynamic, 16)
        for (int s = 0; s < V; ++s) {
            std::fill(dist.begin(), dist.end(), 0x3FFFFFFF);
            dist[s] = 0;
            heap.clear();
            push_h(0, s);
            int local_max = 0;
            uint64_t local_sum = 0;
            while (!heap.empty()) {
                auto [d, u] = pop_h();
                if (d != dist[u]) continue;
                local_sum += d;
                if (d > local_max) local_max = d;
                for (int e = g.head[u]; e < g.head[u + 1]; ++e) {
                    int v = g.to[e], nd = d + g.wt[e];
                    if (nd < dist[v]) { dist[v] = nd; push_h(nd, v); }
                }
            }
            total_dist += local_sum;
            if (local_max > diam) diam = local_max;
        }
    }
    return {total_dist, diam};
}

// Baseline 2: Tuned Dial's Bucket Queue (W=16, 20T)
static std::pair<uint64_t, int> apsp_dial(const WGraph& g, int W) {
    int V = g.V;
    int B = W + 1;
    uint64_t total_dist = 0;
    int diam = 0;
    #pragma omp parallel reduction(+:total_dist) reduction(max:diam)
    {
        std::vector<int> dist(V);
        std::vector<std::vector<int>> bk(B);
        for (auto& v : bk) v.reserve(256);
        #pragma omp for schedule(dynamic, 16)
        for (int s = 0; s < V; ++s) {
            std::fill(dist.begin(), dist.end(), 0x3FFFFFFF);
            for (auto& v : bk) v.clear();
            dist[s] = 0;
            bk[0].push_back(s);
            int remaining = 1;
            int cur_d = 0;
            int local_max = 0;
            uint64_t local_sum = 0;
            while (remaining > 0) {
                int bi = cur_d % B;
                auto& bvec = bk[bi];
                if (bvec.empty()) { ++cur_d; continue; }
                while (!bvec.empty()) {
                    int u = bvec.back(); bvec.pop_back(); --remaining;
                    if (dist[u] != cur_d) continue;
                    local_sum += cur_d;
                    if (cur_d > local_max) local_max = cur_d;
                    for (int e = g.head[u]; e < g.head[u + 1]; ++e) {
                        int v = g.to[e], nd = cur_d + g.wt[e];
                        if (nd < dist[v]) {
                            dist[v] = nd;
                            bk[nd % B].push_back(v);
                            ++remaining;
                        }
                    }
                }
                ++cur_d;
            }
            total_dist += local_sum;
            if (local_max > diam) diam = local_max;
        }
    }
    return {total_dist, diam};
}

// Card G2: Queue-Free 64-source Bit-Parallel Ring (W=16, 20T)
static std::pair<uint64_t, int> apsp_ring64(const WGraph& g, int W) {
    int V = g.V;
    int B = W + 1;
    int nbatch = (V + 63) / 64;
    uint64_t total_dist = 0;
    int diam = 0;
    #pragma omp parallel reduction(+:total_dist) reduction(max:diam)
    {
        std::vector<uint64_t> seen(V);
        std::vector<uint64_t> ring((size_t)B * V);
        #pragma omp for schedule(dynamic, 1)
        for (int bi = 0; bi < nbatch; ++bi) {
            std::fill(seen.begin(), seen.end(), 0ULL);
            std::fill(ring.begin(), ring.end(), 0ULL);
            int s0 = bi * 64;
            int cnt = std::min(64, V - s0);
            uint64_t* r0 = ring.data();
            for (int k = 0; k < cnt; ++k) r0[s0 + k] |= (1ULL << k);
            uint64_t batch_sum = 0;
            int local_max = 0;
            int d = 0;
            int last_active = 0;
            while (d - last_active <= W) {
                int slot = d % B;
                uint64_t* rcur = ring.data() + (size_t)slot * V;
                bool any = false;
                for (int v = 0; v < V; ++v) {
                    uint64_t rw = rcur[v];
                    if (rw == 0) continue;
                    rcur[v] = 0;
                    uint64_t act = rw & ~seen[v];
                    if (act == 0) continue;
                    any = true;
                    seen[v] |= act;
                    batch_sum += (uint64_t)d * (uint64_t)__builtin_popcountll(act);
                    for (int e = g.head[v]; e < g.head[v + 1]; ++e) {
                        int u = g.to[e];
                        int ns = d + g.wt[e];
                        int nslot = ns % B;
                        ring[(size_t)nslot * V + u] |= act;
                    }
                }
                if (any) { last_active = d; local_max = d; }
                ++d;
            }
            total_dist += batch_sum;
            if (local_max > diam) diam = local_max;
        }
    }
    return {total_dist, diam};
}

// ============================================================================
// G3: Stack-Free Exact K4 Counting (20T)
// ============================================================================
struct DAG {
    int V;
    std::vector<int> head, to;
};

static DAG make_king_grid(int side) {
    int V = side * side;
    std::vector<std::vector<int>> adj(V);
    const int dr[8] = {-1,-1,-1,0,0,1,1,1};
    const int dc[8] = {-1,0,1,-1,1,-1,0,1};
    for (int r = 0; r < side; ++r)
        for (int c = 0; c < side; ++c) {
            int u = r * side + c;
            for (int d = 0; d < 8; ++d) {
                int nr = r + dr[d], nc = c + dc[d];
                if (nr >= 0 && nr < side && nc >= 0 && nc < side)
                    adj[u].push_back(nr * side + nc);
            }
        }
    std::vector<int> deg(V);
    for (int u = 0; u < V; ++u) deg[u] = (int)adj[u].size();
    // Relabel vertices in exact (deg, id) topological order so raw IDs match DAG orientation!
    std::vector<int> order(V), rank(V);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return deg[a] < deg[b] || (deg[a] == deg[b] && a < b);
    });
    for (int r = 0; r < V; ++r) rank[order[r]] = r;
    DAG g; g.V = V; g.head.resize(V + 1, 0);
    for (int ru = 0; ru < V; ++ru) {
        int u = order[ru];
        std::vector<int> out;
        for (int v : adj[u]) if (rank[v] > ru) out.push_back(rank[v]);
        std::sort(out.begin(), out.end());
        g.head[ru + 1] = g.head[ru] + (int)out.size();
        g.to.insert(g.to.end(), out.begin(), out.end());
    }
    return g;
}

static DAG make_ba_dag(int V, int m_attach, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<std::vector<int>> adj(V);
    std::vector<int> pool; pool.reserve(V * m_attach * 2);
    int k0 = m_attach + 1;
    for (int i = 0; i < k0; ++i)
        for (int j = i + 1; j < k0; ++j) {
            adj[i].push_back(j); adj[j].push_back(i);
            pool.push_back(i); pool.push_back(j);
        }
    for (int v = k0; v < V; ++v) {
        std::vector<int> chosen;
        while ((int)chosen.size() < m_attach) {
            int u = pool[rng() % pool.size()];
            if (std::find(chosen.begin(), chosen.end(), u) == chosen.end()) chosen.push_back(u);
        }
        for (int u : chosen) {
            adj[v].push_back(u); adj[u].push_back(v);
            pool.push_back(v); pool.push_back(u);
        }
    }
    std::vector<int> deg(V);
    for (int u = 0; u < V; ++u) deg[u] = (int)adj[u].size();
    std::vector<int> order(V), rank(V);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return deg[a] < deg[b] || (deg[a] == deg[b] && a < b);
    });
    for (int r = 0; r < V; ++r) rank[order[r]] = r;
    DAG g; g.V = V; g.head.resize(V + 1, 0);
    for (int ru = 0; ru < V; ++ru) {
        int u = order[ru];
        std::vector<int> out;
        for (int v : adj[u]) if (rank[v] > ru) out.push_back(rank[v]);
        std::sort(out.begin(), out.end());
        g.head[ru + 1] = g.head[ru] + (int)out.size();
        g.to.insert(g.to.end(), out.begin(), out.end());
    }
    return g;
}

// Baseline: Tuned kClist (Danisch 2018) for K4 (label[V] array, degree-oriented DAG, 20T)
static uint64_t k4_kclist(const DAG& g) {
    int V = g.V;
    uint64_t cnt = 0;
    #pragma omp parallel reduction(+:cnt)
    {
        std::vector<uint8_t> lab(V, 0);
        std::vector<int> sub2; sub2.reserve(256);
        std::vector<int> sub3; sub3.reserve(64);
        #pragma omp for schedule(dynamic, 64)
        for (int u = 0; u < V; ++u) {
            int us = g.head[u], ue = g.head[u + 1];
            if (ue - us < 3) continue;
            for (int e = us; e < ue; ++e) lab[g.to[e]] = 1;
            for (int e = us; e < ue; ++e) {
                int v = g.to[e];
                sub2.clear();
                for (int ev = g.head[v]; ev < g.head[v + 1]; ++ev) {
                    int w = g.to[ev];
                    if (lab[w] == 1) { sub2.push_back(w); lab[w] = 2; }
                }
                for (int w : sub2) {
                    for (int ew = g.head[w]; ew < g.head[w + 1]; ++ew) {
                        if (lab[g.to[ew]] == 2) ++cnt;
                    }
                }
                for (int w : sub2) lab[w] = 1;
            }
            for (int e = us; e < ue; ++e) lab[g.to[e]] = 0;
        }
    }
    return cnt;
}

// Card G3: Stack-Free Exact K4 Counting (upper-tri bit-matrix popcnt, zero V-sized arrays!)
static uint64_t k4_bitmatrix(const DAG& g) {
    int V = g.V;
    uint64_t cnt = 0;
    #pragma omp parallel reduction(+:cnt)
    {
        std::vector<uint64_t> adj;
        #pragma omp for schedule(dynamic, 64)
        for (int u = 0; u < V; ++u) {
            int us = g.head[u], ue = g.head[u + 1];
            int d = ue - us;
            if (d < 3) continue;
            int nw = (d + 63) >> 6;
            adj.assign((size_t)d * nw, 0ULL);
            const int* nu = g.to.data() + us;
            // Build upper-triangular bit-matrix by 2-pointer merge of sorted N+(u), N+(v)
            for (int i = 0; i < d; ++i) {
                int v = nu[i];
                int vs = g.head[v], ve = g.head[v + 1];
                int p = i + 1, q = vs;
                uint64_t* row = adj.data() + (size_t)i * nw;
                while (p < d && q < ve) {
                    int a = nu[p], b = g.to[q];
                    if (a == b) { row[p >> 6] |= (1ULL << (p & 63)); ++p; ++q; }
                    else if (a < b) ++p;
                    else ++q;
                }
            }
            // Count K4 via popcnt(w & adj[j][b]) + words c > b
            for (int i = 0; i < d; ++i) {
                const uint64_t* ri = adj.data() + (size_t)i * nw;
                for (int b = i >> 6; b < nw; ++b) {
                    uint64_t w = ri[b];
                    while (w) {
                        int tz = __builtin_ctzll(w);
                        w &= w - 1;
                        int j = (b << 6) + tz;
                        const uint64_t* rj = adj.data() + (size_t)j * nw;
                        uint64_t c = __builtin_popcountll(w & rj[b]);
                        for (int k = b + 1; k < nw; ++k) c += __builtin_popcountll(ri[k] & rj[k]);
                        cnt += c;
                    }
                }
            }
        }
    }
    return cnt;
}

int main() {
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== G1: Watch-Free 3-SAT BCP ===\n";
    {
        double t_2wl_r = 0, t_wf_r = 0; int err_r = 0; uint64_t pr_2wl = 0, pr_wf = 0;
        for (int i = 0; i < 100; ++i) {
            int n = 150 + (i % 101);
            CNF cnf = gen_random_3sat(n, 4.26, 1000 + i);
            Solver2WL s1(cnf); int d1 = 0;
            double t0 = now_s(); int r1 = s1.solve_dpll(400, d1); t_2wl_r += now_s() - t0;
            SolverWatchFree s2(cnf); int d2 = 0;
            t0 = now_s(); int r2 = s2.solve_dpll(400, d2); t_wf_r += now_s() - t0;
            pr_2wl += s1.props; pr_wf += s2.props;
            if (r1 != r2 || s1.props != s2.props || s1.conflicts != s2.conflicts) ++err_r;
        }
        std::cout << "  random_3sat_100 (n=150..250, 4.26): 2WL=" << t_2wl_r*1000 << "ms | WF=" << t_wf_r*1000
                  << "ms | speedup=" << (t_2wl_r / t_wf_r) << "x | props=" << pr_2wl << "/" << pr_wf << " | errs=" << err_r << "\n";

        double t_2wl_g = 0, t_wf_g = 0; int err_g = 0; uint64_t pg_2wl = 0, pg_wf = 0;
        for (int i = 0; i < 20; ++i) {
            CNF cnf = gen_grid_3col(14, 14, 5000 + i); // 588 vars, ~1800 clauses <= 4096
            Solver2WL s1(cnf); for (int u : cnf.units) s1.enqueue(u); int d1 = 0;
            double t0 = now_s(); int r1 = s1.solve_dpll(400, d1); t_2wl_g += now_s() - t0;
            SolverWatchFree s2(cnf); for (int u : cnf.units) s2.enqueue(u); int d2 = 0;
            t0 = now_s(); int r2 = s2.solve_dpll(400, d2); t_wf_g += now_s() - t0;
            pg_2wl += s1.props; pg_wf += s2.props;
            if (r1 != r2 || s1.props != s2.props || s1.conflicts != s2.conflicts) ++err_g;
        }
        std::cout << "  grid_3col_20 (14x14, m<=4096)     : 2WL=" << t_2wl_g*1000 << "ms | WF=" << t_wf_g*1000
                  << "ms | speedup=" << (t_2wl_g / t_wf_g) << "x | props=" << pg_2wl << "/" << pg_wf << " | errs=" << err_g << "\n";
    }

    std::cout << "\n=== G2: Queue-Free Exact Weighted APSP (w in [1,16], 20T) ===\n";
    auto run_g2 = [&](const std::string& name, const WGraph& g) {
        double t0 = now_s(); auto r_dij = apsp_dijkstra4(g); double td = now_s() - t0;
        t0 = now_s(); auto r_dial = apsp_dial(g, 16); double tl = now_s() - t0;
        t0 = now_s(); auto r_ring = apsp_ring64(g, 16); double tr = now_s() - t0;
        int err = (r_dij != r_dial || r_dij != r_ring) ? 1 : 0;
        double best_base = std::min(td, tl);
        std::cout << "  " << name << " (V=" << g.V << ", E=" << g.to.size()/2 << "):"
                  << " dij4=" << td*1000 << "ms | dial=" << tl*1000 << "ms | ring64=" << tr*1000 << "ms"
                  << " | vs_best=" << (best_base / tr) << "x | err=" << err
                  << " | W=" << r_ring.first << " D=" << r_ring.second << "\n";
    };
    run_g2("grid_64x64 ", make_wgrid(64, 16, 101));
    run_g2("grid_100x100", make_wgrid(100, 16, 102));
    run_g2("BA_4096_m5 ", make_wba(4096, 5, 16, 201));
    run_g2("BA_8192_m5 ", make_wba(8192, 5, 16, 202));

    std::cout << "\n=== G3: Stack-Free Exact K4 Counting (20T) ===\n";
    auto run_g3 = [&](const std::string& name, const DAG& g) {
        double t0 = now_s(); uint64_t c1 = k4_kclist(g); double t1 = now_s() - t0;
        t0 = now_s(); uint64_t c2 = k4_bitmatrix(g); double t2 = now_s() - t0;
        int err = (c1 != c2) ? 1 : 0;
        std::cout << "  " << name << " (V=" << g.V << ", E=" << g.to.size() << "):"
                  << " kClist=" << t1*1000 << "ms | bitmat=" << t2*1000 << "ms"
                  << " | speedup=" << (t1 / t2) << "x | K4=" << c2 << " | err=" << err << "\n";
    };
    run_g3("king_128x128", make_king_grid(128));
    run_g3("king_256x256", make_king_grid(256));
    run_g3("BA_20k_m8   ", make_ba_dag(20000, 8, 301));
    run_g3("BA_100k_m8  ", make_ba_dag(100000, 8, 302));
    return 0;
}
