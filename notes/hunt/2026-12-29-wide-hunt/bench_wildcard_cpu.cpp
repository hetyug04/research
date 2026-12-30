// bench_wildcard_cpu.cpp
// H2 Execution Falsifier for Wide-Hunt Draw #5 Cards W2 & W3:
//   W2: Exact LZ4 Multi-Pattern Search (64 MB repetitive JSON/log corpus, 8-15x LZ4, K=64 patterns len 8-24)
//   W3: Quantile 32Y xor 32Z 3D AABB Bitmask (N=10^5 boxes, 90% clustered, 10% wide, ~5-20 overlaps/box)
// Build: g++ -O3 -march=native -std=c++20 -mavx2 -o bench_wildcard_cpu.exe bench_wildcard_cpu.cpp

#include <immintrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <queue>
#include <random>
#include <string>
#include <vector>

static inline double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// ============================================================================
// Genuine LZ4 block compressor & decompressor (spec-compliant)
// ============================================================================
static size_t lz4_compress_fast(const uint8_t* src, size_t src_len, uint8_t* dst) {
    constexpr int HASH_LOG = 15;
    constexpr int HASH_SZ = 1 << HASH_LOG;
    std::vector<uint32_t> htab(HASH_SZ, 0xFFFFFFFFu);
    auto hash4 = [](uint32_t v) -> uint32_t { return (v * 2654435761u) >> (32 - HASH_LOG); };
    uint8_t* op = dst;
    size_t pos = 0, anchor = 0;
    const size_t limit = src_len >= 12 ? src_len - 12 : 0;
    while (pos < limit) {
        uint32_t v; std::memcpy(&v, src + pos, 4);
        uint32_t h = hash4(v);
        uint32_t ref = htab[h];
        htab[h] = static_cast<uint32_t>(pos);
        if (ref == 0xFFFFFFFFu || pos - ref > 65535) { ++pos; continue; }
        uint32_t rv; std::memcpy(&rv, src + ref, 4);
        if (rv != v) { ++pos; continue; }
        size_t mlen = 4;
        while (pos + mlen < src_len - 5 && src[pos + mlen] == src[ref + mlen]) ++mlen;
        size_t lit_len = pos - anchor;
        uint8_t* tok = op++;
        size_t lcode = lit_len >= 15 ? 15 : lit_len;
        size_t mcode = (mlen - 4) >= 15 ? 15 : (mlen - 4);
        *tok = static_cast<uint8_t>((lcode << 4) | mcode);
        if (lit_len >= 15) {
            size_t rem = lit_len - 15;
            while (rem >= 255) { *op++ = 255; rem -= 255; }
            *op++ = static_cast<uint8_t>(rem);
        }
        if (lit_len > 0) { std::memcpy(op, src + anchor, lit_len); op += lit_len; }
        uint16_t off = static_cast<uint16_t>(pos - ref);
        std::memcpy(op, &off, 2); op += 2;
        if (mlen - 4 >= 15) {
            size_t rem = mlen - 4 - 15;
            while (rem >= 255) { *op++ = 255; rem -= 255; }
            *op++ = static_cast<uint8_t>(rem);
        }
        pos += mlen;
        anchor = pos;
    }
    size_t lit_len = src_len - anchor;
    uint8_t* tok = op++;
    *tok = static_cast<uint8_t>((lit_len >= 15 ? 15 : lit_len) << 4);
    if (lit_len >= 15) {
        size_t rem = lit_len - 15;
        while (rem >= 255) { *op++ = 255; rem -= 255; }
        *op++ = static_cast<uint8_t>(rem);
    }
    if (lit_len > 0) { std::memcpy(op, src + anchor, lit_len); op += lit_len; }
    return static_cast<size_t>(op - dst);
}

// ============================================================================
// W2: Exact LZ4 Multi-Pattern Search (K=64, len 8-24)
// ============================================================================
struct AhoCorasick {
    struct Node {
        int next[256];
        int fail = 0;
        uint32_t out_cnt = 0; // number of patterns ending here (for K=64, max len<=24)
        uint64_t out_mask = 0;
        Node() { std::fill(next, next + 256, -1); }
    };
    std::vector<Node> tr;
    AhoCorasick() { tr.emplace_back(); }
    void add(const std::string& s, int id) {
        int u = 0;
        for (unsigned char c : s) {
            if (tr[u].next[c] < 0) { tr[u].next[c] = (int)tr.size(); tr.emplace_back(); }
            u = tr[u].next[c];
        }
        tr[u].out_cnt++;
        tr[u].out_mask |= (1ULL << id);
    }
    void build() {
        std::queue<int> q;
        for (int c = 0; c < 256; ++c) {
            if (tr[0].next[c] >= 0) q.push(tr[0].next[c]);
            else tr[0].next[c] = 0;
        }
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (int c = 0; c < 256; ++c) {
                int v = tr[u].next[c];
                if (v >= 0) {
                    int f = tr[u].fail;
                    tr[v].fail = tr[f].next[c];
                    tr[v].out_cnt += tr[tr[v].fail].out_cnt;
                    tr[v].out_mask |= tr[tr[v].fail].out_mask;
                    q.push(v);
                } else {
                    tr[u].next[c] = tr[tr[u].fail].next[c];
                }
            }
        }
    }
    inline void scan_range(const uint8_t* buf, size_t len, size_t base_pos, uint64_t& cnt, uint64_t& xor_hash,
                           const std::array<int, 64>& plen) const {
        int u = 0;
        for (size_t i = 0; i < len; ++i) {
            u = tr[u].next[buf[i]];
            if (__builtin_expect(tr[u].out_cnt != 0, 0)) {
                uint64_t m = tr[u].out_mask;
                size_t end_p = base_pos + i + 1;
                while (m) {
                    int id = __builtin_ctzll(m); m &= m - 1;
                    size_t st = end_p - plen[id];
                    ++cnt;
                    xor_hash ^= (st ^ ((uint64_t)id << 32));
                }
            }
        }
    }
    // Same scan but also sets 1-bit hit[start & 65535] bitmap (for Card W2!)
    inline void scan_set_bitmap(const uint8_t* buf, size_t len, size_t base_pos, uint64_t* hit,
                                uint64_t& cnt, uint64_t& xor_hash, const std::array<int, 64>& plen) const {
        int u = 0;
        for (size_t i = 0; i < len; ++i) {
            u = tr[u].next[buf[i]];
            if (__builtin_expect(tr[u].out_cnt != 0, 0)) {
                uint64_t m = tr[u].out_mask;
                size_t end_p = base_pos + i + 1;
                while (m) {
                    int id = __builtin_ctzll(m); m &= m - 1;
                    size_t st = end_p - plen[id];
                    hit[(st & 65535) >> 6] |= (1ULL << (st & 63));
                    ++cnt;
                    xor_hash ^= (st ^ ((uint64_t)id << 32));
                }
            }
        }
    }
};

// Baseline 2: Tuned L2-streaming LZ4 decode + fast SIMD first-byte-mask multi-pattern matcher (Teddy-like 2-byte hash!)
struct FastFirstByteFilter {
    // 256-entry 64-bit mask of patterns starting with byte c; for byte pairs, 65536-bitset (8KB L1!)
    // Exact check on hits!
    std::array<uint8_t, 8192> pair_lut{};
    std::vector<std::string> pats;
    std::array<std::vector<int>, 256> by_first;
    void build(const std::vector<std::string>& ps) {
        pats = ps;
        for (int i = 0; i < (int)ps.size(); ++i) {
            uint16_t k = (uint8_t)ps[i][0] | ((uint16_t)(uint8_t)ps[i][1] << 8);
            pair_lut[k >> 3] |= (1u << (k & 7));
            by_first[(uint8_t)ps[i][0]].push_back(i);
        }
    }
    inline void scan(const uint8_t* buf, size_t len, size_t base_pos, uint64_t& cnt, uint64_t& xor_hash) const {
        if (len < 8) return;
        size_t i = 0;
        for (; i + 1 < len; ++i) {
            uint16_t k = buf[i] | ((uint16_t)buf[i + 1] << 8);
            if (__builtin_expect(pair_lut[k >> 3] & (1u << (k & 7)), 0)) {
                for (int id : by_first[buf[i]]) {
                    const auto& p = pats[id];
                    if (i + p.size() <= len && std::memcmp(buf + i, p.data(), p.size()) == 0) {
                        ++cnt;
                        xor_hash ^= ((base_pos + i) ^ ((uint64_t)id << 32));
                    }
                }
            }
        }
    }
};

// Note: Even faster SIMD Teddy-style baseline: AVX2 2-byte nibble mask (checks 32 positions at once!)
struct Avx2TeddyFilter {
    // 16-byte shuffle masks for lo/hi nibbles of byte 0 and byte 1 (8 buckets)
    alignas(32) uint8_t lo0[32]{}, hi0[32]{}, lo1[32]{}, hi1[32]{};
    std::vector<std::string> pats;
    std::array<std::vector<int>, 8> buckets;
    void build(const std::vector<std::string>& ps) {
        pats = ps;
        for (int i = 0; i < (int)ps.size(); ++i) {
            uint8_t b = 1u << (i & 7);
            buckets[i & 7].push_back(i);
            uint8_t c0 = (uint8_t)ps[i][0], c1 = (uint8_t)ps[i][1];
            lo0[c0 & 15] |= b; lo0[16 + (c0 & 15)] |= b;
            hi0[c0 >> 4] |= b; hi0[16 + (c0 >> 4)] |= b;
            lo1[c1 & 15] |= b; lo1[16 + (c1 & 15)] |= b;
            hi1[c1 >> 4] |= b; hi1[16 + (c1 >> 4)] |= b;
        }
    }
    inline void scan(const uint8_t* buf, size_t len, size_t base_pos, uint64_t& cnt, uint64_t& xor_hash) const {
        if (len < 8) return;
        const __m256i mlo0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(lo0));
        const __m256i mhi0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(hi0));
        const __m256i mlo1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(lo1));
        const __m256i mhi1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(hi1));
        const __m256i nmask = _mm256_set1_epi8(0x0F);
        const __m256i zero = _mm256_setzero_si256();
        size_t i = 0;
        for (; i + 33 <= len; i += 32) {
            __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i));
            __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + i + 1));
            __m256i r0 = _mm256_and_si256(_mm256_shuffle_epi8(mlo0, _mm256_and_si256(v0, nmask)),
                                          _mm256_shuffle_epi8(mhi0, _mm256_and_si256(_mm256_srli_epi16(v0, 4), nmask)));
            __m256i r1 = _mm256_and_si256(_mm256_shuffle_epi8(mlo1, _mm256_and_si256(v1, nmask)),
                                          _mm256_shuffle_epi8(mhi1, _mm256_and_si256(_mm256_srli_epi16(v1, 4), nmask)));
            __m256i res = _mm256_and_si256(r0, r1);
            uint32_t m = static_cast<uint32_t>(~_mm256_movemask_epi8(_mm256_cmpeq_epi8(res, zero)));
            while (m) {
                int pos = __builtin_ctz(m); m &= m - 1;
                size_t p = i + pos;
                for (int id = 0; id < (int)pats.size(); ++id) {
                    const auto& pat = pats[id];
                    if (p + pat.size() <= len && std::memcmp(buf + p, pat.data(), pat.size()) == 0) {
                        ++cnt;
                        xor_hash ^= ((base_pos + p) ^ ((uint64_t)id << 32));
                    }
                }
            }
        }
        for (; i + 8 <= len; ++i) {
            for (int id = 0; id < (int)pats.size(); ++id) {
                const auto& pat = pats[id];
                if (i + pat.size() <= len && std::memcmp(buf + i, pat.data(), pat.size()) == 0) {
                    ++cnt;
                    xor_hash ^= ((base_pos + i) ^ ((uint64_t)id << 32));
                }
            }
        }
    }
};

// Also fast LZ4 decode + scan
static std::pair<uint64_t, uint64_t> w2_decode_ac(const uint8_t* comp, size_t clen, uint8_t* out, size_t raw_len,
                                                  const AhoCorasick& ac, const std::array<int, 64>& plen) {
    const uint8_t* ip = comp, *iend = comp + clen;
    uint8_t* op = out;
    while (ip < iend) {
        uint8_t tok = *ip++;
        size_t llit = tok >> 4;
        if (llit == 15) { uint8_t b; do { b = *ip++; llit += b; } while (b == 255); }
        if (ip + llit >= iend) { std::memcpy(op, ip, llit); op += llit; break; }
        std::memcpy(op, ip, llit); ip += llit; op += llit;
        uint16_t off; std::memcpy(&off, ip, 2); ip += 2;
        size_t mlen = (tok & 0x0F) + 4;
        if ((tok & 0x0F) == 15) { uint8_t b; do { b = *ip++; mlen += b; } while (b == 255); }
        uint8_t* match = op - off;
        if (off >= 8) { for (size_t k = 0; k < mlen; k += 8) std::memcpy(op + k, match + k, 8); op += mlen; }
        else { for (size_t k = 0; k < mlen; ++k) *op++ = *match++; }
    }
    uint64_t cnt = 0, xh = 0;
    ac.scan_range(out, raw_len, 0, cnt, xh, plen);
    return {cnt, xh};
}

// Baseline 2: L2-streaming LZ4 decode + AVX2 Teddy (or 2-byte LUT) on 256KB ring/chunks
static std::pair<uint64_t, uint64_t> w2_decode_teddy(const uint8_t* comp, size_t clen, uint8_t* out, size_t raw_len,
                                                     const Avx2TeddyFilter& tf) {
    const uint8_t* ip = comp, *iend = comp + clen;
    uint8_t* op = out;
    while (ip < iend) {
        uint8_t tok = *ip++;
        size_t llit = tok >> 4;
        if (llit == 15) { uint8_t b; do { b = *ip++; llit += b; } while (b == 255); }
        if (ip + llit >= iend) { std::memcpy(op, ip, llit); op += llit; break; }
        std::memcpy(op, ip, llit); ip += llit; op += llit;
        uint16_t off; std::memcpy(&off, ip, 2); ip += 2;
        size_t mlen = (tok & 0x0F) + 4;
        if ((tok & 0x0F) == 15) { uint8_t b; do { b = *ip++; mlen += b; } while (b == 255); }
        uint8_t* match = op - off;
        if (off >= 8) { for (size_t k = 0; k < mlen; k += 8) std::memcpy(op + k, match + k, 8); op += mlen; }
        else { for (size_t k = 0; k < mlen; ++k) *op++ = *match++; }
    }
    uint64_t cnt = 0, xh = 0;
    tf.scan(out, raw_len, 0, cnt, xh);
    return {cnt, xh};
}

// Card W2: Exact LZ4 Multi-Pattern Search (skip interior of matches >= 2m-1, scan only boundaries + literals!)
// Note: Wait — exact count + offset XOR hash requires knowing EVERY hit's (start, id) or reusing prior hit records!
// Let's keep a 64KB ring of hit lists (or compact circular array of uint32 (src_pos, id) + head/tail!) so we can
// STILL reproduce exact count AND exact offset XOR hash when skipping an interior match `[0, L-m]`!
// Wait: for an interior match of length `copy_len = L - m + 1` at `dst = pos`, every start `s` in `[src, src + copy_len)`
// that had a hit in the 64KB sliding window produces a hit at `dst + (s - src)` with the exact same `id`!
static std::pair<uint64_t, uint64_t> w2_skip_lz4(const uint8_t* comp, size_t clen, uint8_t* out, size_t raw_len,
                                                 const FastFirstByteFilter& flt, int max_m) {
    // Wait: to keep the 8KB L1 bitmap idea EXACT + compute exact XOR hash, track both:
    //   1. `uint64_t hit[1024]` (8KB L1 bitmap: does ANY pattern start at `p & 65535`?)
    //   2. `hit_pos` / `hit_id` ring (compact 65536-slot direct array or sparse sorted deque of hits!)
    // Actually on a corpus with ~100k hits across 64MB (~0.15% density), a sparse sorted list of hits within the 64KB window
    // is only ~100 entries! When checking an interior match [src, src+len), we can clear old bitmap bits, check `hit` words
    // in [src, src+len) using fast 64-bit word scan (OR skip straight to hits!), AND map to destination offsets!
    const uint8_t* ip = comp, *iend = comp + clen;
    uint8_t* op = out;
    size_t pos = 0;
    uint64_t cnt = 0, xh = 0;
    uint64_t hit_bm[1024] = {0}; // 8KB L1 bitmap!
    // Compact ring of hit details for exact XOR hash (indexed by small hash or sorted vector of active hits)
    struct HitRec { size_t start; uint32_t id; };
    std::vector<HitRec> hlog;
    hlog.reserve(1 << 16);
    size_t h_head = 0;

    auto clear_bm_range = [&](size_t a, size_t b) {
        // Clear bits for positions [a, b) (mod 65536) before overwriting those ring slots
        if (b - a >= 65536) { std::memset(hit_bm, 0, sizeof(hit_bm)); return; }
        size_t s = a & 65535, e = b & 65535;
        auto clr_lin = [&](size_t l, size_t r) {
            size_t wl = l >> 6, wr = (r - 1) >> 6;
            if (wl == wr) {
                uint64_t mask = (~0ULL << (l & 63)) & (~0ULL >> (63 - ((r - 1) & 63)));
                hit_bm[wl] &= ~mask;
            } else {
                hit_bm[wl] &= ~(~0ULL << (l & 63));
                for (size_t w = wl + 1; w < wr; ++w) hit_bm[w] = 0;
                hit_bm[wr] &= ~(~0ULL >> (63 - ((r - 1) & 63)));
            }
        };
        if (s < e) clr_lin(s, e);
        else if (b > a) { clr_lin(s, 65536); if (e > 0) clr_lin(0, e); }
    };

    auto scan_starts = [&](size_t start_lo, size_t start_hi) {
        // Scan exact starts in [start_lo, start_hi) against output buffer `out`
        if (start_hi > raw_len) start_hi = raw_len;
        for (size_t p = start_lo; p < start_hi; ++p) {
            if (p + 1 >= raw_len) break;
            uint16_t k = out[p] | ((uint16_t)out[p + 1] << 8);
            if (__builtin_expect(flt.pair_lut[k >> 3] & (1u << (k & 7)), 0)) {
                for (int id : flt.by_first[out[p]]) {
                    const auto& pat = flt.pats[id];
                    if (p + pat.size() <= raw_len && std::memcmp(out + p, pat.data(), pat.size()) == 0) {
                        hit_bm[(p & 65535) >> 6] |= (1ULL << (p & 63));
                        hlog.push_back({p, (uint32_t)id});
                        ++cnt;
                        xh ^= (p ^ ((uint64_t)id << 32));
                    }
                }
            }
        }
    };

    // Track up to where starts have been finalized
    size_t finalized = 0;
    while (ip < iend) {
        uint8_t tok = *ip++;
        size_t llit = tok >> 4;
        if (llit == 15) { uint8_t b; do { b = *ip++; llit += b; } while (b == 255); }
        bool last_lit = (ip + llit >= iend);
        std::memcpy(op, ip, llit); ip += llit; op += llit;
        size_t new_pos = pos + llit;
        // Literal bytes finalize starts up to new_pos - (max_m - 1) ONLY after we know next bytes!
        // To keep logic airtight & fast: wait until at least max_m-1 bytes exist beyond `finalized`, then finalize!
        clear_bm_range(pos, new_pos);
        if (last_lit) {
            scan_starts(finalized, new_pos);
            finalized = new_pos;
            pos = new_pos;
            break;
        }
        // Finalize pending starts up to new_pos - max_m + 1
        if (new_pos > finalized + (size_t)max_m) {
            size_t upto = new_pos - (max_m - 1);
            scan_starts(finalized, upto);
            finalized = upto;
        }
        pos = new_pos;

        uint16_t off; std::memcpy(&off, ip, 2); ip += 2;
        size_t mlen = (tok & 0x0F) + 4;
        if ((tok & 0x0F) == 15) { uint8_t b; do { b = *ip++; mlen += b; } while (b == 255); }
        uint8_t* match = op - off;
        if (off >= 8) { for (size_t k = 0; k < mlen; k += 8) std::memcpy(op + k, match + k, 8); op += mlen; }
        else { for (size_t k = 0; k < mlen; ++k) *op++ = *match++; }

        clear_bm_range(pos, pos + mlen);
        size_t src = pos - off;
        if (off >= mlen && mlen >= (size_t)(2 * max_m - 1) && src + (mlen - max_m + 1) <= finalized) {
            // Fast path! First finalize the left boundary [finalized, pos)
            scan_starts(finalized, pos);
            // Interior starts [pos, pos + interior_len) are bit-identical copies of [src, src + interior_len)!
            size_t interior_len = mlen - (max_m - 1);
            // Copy matching bits from hlog in [src, src + interior_len) using binary search / head pointer!
            while (h_head < hlog.size() && hlog[h_head].start + 65536 < pos) ++h_head;
            // Fast bitmap check: test 64-bit words of [src, src + interior_len)
            size_t cur_p = src, end_p = src + interior_len;
            bool any_hit = false;
            while (cur_p < end_p) {
                size_t sp = cur_p & 65535;
                size_t chunk = std::min(end_p - cur_p, 64 - (sp & 63));
                uint64_t mask = (chunk == 64) ? ~0ULL : (((1ULL << chunk) - 1ULL) << (sp & 63));
                if (hit_bm[sp >> 6] & mask) { any_hit = true; break; }
                cur_p += chunk;
            }
            if (any_hit) {
                auto it = std::lower_bound(hlog.begin() + h_head, hlog.end(), src,
                                           [](const HitRec& a, size_t v) { return a.start < v; });
                size_t base_sz = hlog.size();
                size_t k_idx = (size_t)(it - hlog.begin());
                for (; k_idx < base_sz && hlog[k_idx].start < src + interior_len; ++k_idx) {
                    size_t dst_st = pos + (hlog[k_idx].start - src);
                    uint32_t id = hlog[k_idx].id;
                    hit_bm[(dst_st & 65535) >> 6] |= (1ULL << (dst_st & 63));
                    hlog.push_back({dst_st, id});
                    ++cnt;
                    xh ^= (dst_st ^ ((uint64_t)id << 32));
                }
            }
            finalized = pos + interior_len;
        }
        pos += mlen;
    }
    if (finalized < raw_len) scan_starts(finalized, raw_len);
    return {cnt, xh};
}

// ============================================================================
// W3: Quantile 32Y xor 32Z 3D AABB Bitmask (N=10^5 boxes)
// ============================================================================
struct Box { float x0, y0, z0, x1, y1, z1; };

static std::vector<Box> make_boxes(int N, uint64_t seed) {
    // 90% clustered, 10% wide -> ~5-20 overlaps/box!
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_real_distribution<float> sz_sm(0.35f, 0.75f);
    std::uniform_real_distribution<float> sz_lg(2.5f, 5.5f);
    std::vector<Box> b(N);
    // 20 cluster centers in [0, 100]^3
    float cx[20], cy[20], cz[20];
    for (int c = 0; c < 20; ++c) { cx[c] = u01(rng) * 90 + 5; cy[c] = u01(rng) * 90 + 5; cz[c] = u01(rng) * 90 + 5; }
    std::normal_distribution<float> cl(0.0f, 3.8f);
    for (int i = 0; i < N; ++i) {
        if (i % 10 == 0) {
            float x = u01(rng) * 90, y = u01(rng) * 90, z = u01(rng) * 90;
            float s = sz_lg(rng);
            b[i] = {x, y, z, x + s, y + s, z + s};
        } else {
            int c = i % 20;
            float x = cx[c] + cl(rng), y = cy[c] + cl(rng), z = cz[c] + cl(rng);
            float s = sz_sm(rng);
            b[i] = {x, y, z, x + s, y + s, z + s};
        }
    }
    return b;
}

// Baseline 1: AVX2 SOA Sweep-and-Prune (SAP) on X-sorted boxes
static std::pair<uint64_t, uint64_t> aabb_avx2_sap(const std::vector<Box>& boxes) {
    int N = (int)boxes.size();
    std::vector<int> ord(N);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return boxes[a].x0 < boxes[b].x0; });
    std::vector<float> x0(N+8, 1e30f), x1(N+8, -1e30f), y0(N+8, 1e30f), y1(N+8, -1e30f), z0(N+8, 1e30f), z1(N+8, -1e30f);
    for (int i = 0; i < N; ++i) {
        const auto& b = boxes[ord[i]];
        x0[i] = b.x0; x1[i] = b.x1; y0[i] = b.y0; y1[i] = b.y1; z0[i] = b.z0; z1[i] = b.z1;
    }
    uint64_t cnt = 0, xh = 0;
    for (int i = 0; i < N; ++i) {
        float xi1 = x1[i], yi0 = y0[i], yi1 = y1[i], zi0 = z0[i], zi1 = z1[i];
        __m256 vyi0 = _mm256_set1_ps(yi0), vyi1 = _mm256_set1_ps(yi1);
        __m256 vzi0 = _mm256_set1_ps(zi0), vzi1 = _mm256_set1_ps(zi1);
        int j = i + 1;
        for (; j + 8 <= N && x0[j] <= xi1; j += 8) {
            __m256 my = _mm256_and_ps(_mm256_cmp_ps(_mm256_loadu_ps(&y0[j]), vyi1, _CMP_LE_OQ),
                                      _mm256_cmp_ps(_mm256_loadu_ps(&y1[j]), vyi0, _CMP_GE_OQ));
            __m256 mz = _mm256_and_ps(_mm256_cmp_ps(_mm256_loadu_ps(&z0[j]), vzi1, _CMP_LE_OQ),
                                      _mm256_cmp_ps(_mm256_loadu_ps(&z1[j]), vzi0, _CMP_GE_OQ));
            int m = _mm256_movemask_ps(_mm256_and_ps(my, mz));
            while (m) {
                int k = __builtin_ctz(m); m &= m - 1;
                if (x0[j + k] <= xi1) {
                    int a = ord[i], b = ord[j + k];
                    if (a > b) std::swap(a, b);
                    ++cnt; xh ^= ((uint64_t)a << 20) ^ (uint64_t)b;
                }
            }
        }
        for (; j < N && x0[j] <= xi1; ++j) {
            if (y0[j] <= yi1 && y1[j] >= yi0 && z0[j] <= zi1 && z1[j] >= zi0) {
                int a = ord[i], b = ord[j];
                if (a > b) std::swap(a, b);
                ++cnt; xh ^= ((uint64_t)a << 20) ^ (uint64_t)b;
            }
        }
    }
    return {cnt, xh};
}

// Baseline 2: Uniform 3D Grid (spatial cell list, deduped via cell origin test!)
static std::pair<uint64_t, uint64_t> aabb_uniform_grid(const std::vector<Box>& boxes) {
    int N = (int)boxes.size();
    // 64^3 cells over [-20, 120]^3 (cell size ~2.1875) -> skip wide boxes into a separate list!
    constexpr int G = 32;
    const float lo = -20.0f, inv_c = G / 140.0f;
    auto cidx = [&](float v) { return std::clamp((int)((v - lo) * inv_c), 0, G - 1); };
    // Put boxes spanning > 2 cells in any axis into wide list; small boxes into grid cells
    std::vector<int> cell_cnt(G * G * G + 1, 0);
    std::vector<int> wide;
    std::vector<int> small_id;
    small_id.reserve(N);
    struct BBoxCell { uint8_t x0,y0,z0,x1,y1,z1; };
    std::vector<BBoxCell> bc(N);
    for (int i = 0; i < N; ++i) {
        bc[i] = {(uint8_t)cidx(boxes[i].x0), (uint8_t)cidx(boxes[i].y0), (uint8_t)cidx(boxes[i].z0),
                 (uint8_t)cidx(boxes[i].x1), (uint8_t)cidx(boxes[i].y1), (uint8_t)cidx(boxes[i].z1)};
        int dx = bc[i].x1 - bc[i].x0, dy = bc[i].y1 - bc[i].y0, dz = bc[i].z1 - bc[i].z0;
        if (dx > 2 || dy > 2 || dz > 2) wide.push_back(i);
        else {
            small_id.push_back(i);
            for (int z = bc[i].z0; z <= bc[i].z1; ++z)
                for (int y = bc[i].y0; y <= bc[i].y1; ++y)
                    for (int x = bc[i].x0; x <= bc[i].x1; ++x)
                        ++cell_cnt[(z * G + y) * G + x + 1];
        }
    }
    for (int c = 1; c <= G * G * G; ++c) cell_cnt[c] += cell_cnt[c - 1];
    std::vector<int> head = cell_cnt;
    std::vector<int> items(cell_cnt.back());
    for (int i : small_id) {
        for (int z = bc[i].z0; z <= bc[i].z1; ++z)
            for (int y = bc[i].y0; y <= bc[i].y1; ++y)
                for (int x = bc[i].x0; x <= bc[i].x1; ++x)
                    items[head[(z * G + y) * G + x]++] = i;
    }
    auto hit = [&](int a, int b) {
        const auto& A = boxes[a], &B = boxes[b];
        return A.x0 <= B.x1 && A.x1 >= B.x0 && A.y0 <= B.y1 && A.y1 >= B.y0 && A.z0 <= B.z1 && A.z1 >= B.z0;
    };
    uint64_t cnt = 0, xh = 0;
    auto emit = [&](int a, int b) {
        if (a > b) std::swap(a, b);
        ++cnt; xh ^= ((uint64_t)a << 20) ^ (uint64_t)b;
    };
    // Small-small via canonical cell dedup: emit only in the cell (max(x0), max(y0), max(z0))!
    for (int z = 0; z < G; ++z)
        for (int y = 0; y < G; ++y)
            for (int x = 0; x < G; ++x) {
                int c = (z * G + y) * G + x;
                int s = cell_cnt[c], e = cell_cnt[c + 1];
                for (int p = s; p < e; ++p) {
                    int a = items[p];
                    for (int q = p + 1; q < e; ++q) {
                        int b = items[q];
                        if (std::max(bc[a].x0, bc[b].x0) == x &&
                            std::max(bc[a].y0, bc[b].y0) == y &&
                            std::max(bc[a].z0, bc[b].z0) == z && hit(a, b))
                            emit(a, b);
                    }
                }
            }
    // Wide-all via simple SAP over wide vs sorted small? Actually only a few wide boxes? Check count!
    std::vector<int> all_x(N); std::iota(all_x.begin(), all_x.end(), 0);
    std::sort(all_x.begin(), all_x.end(), [&](int a, int b) { return boxes[a].x0 < boxes[b].x0; });
    std::vector<float> ax0(N); for (int i = 0; i < N; ++i) ax0[i] = boxes[all_x[i]].x0;
    // Wait: sorting once works for wide-wide and wide-small via upper_bound!
    for (int wi : wide) {
        const auto& W = boxes[wi];
        // Find all boxes with x0 <= W.x1 (wait: wide box could start after small box ends, so check against grid cells!)
        for (int z = bc[wi].z0; z <= bc[wi].z1; ++z)
            for (int y = bc[wi].y0; y <= bc[wi].y1; ++y)
                for (int x = bc[wi].x0; x <= bc[wi].x1; ++x) {
                    int c = (z * G + y) * G + x;
                    for (int p = cell_cnt[c]; p < cell_cnt[c + 1]; ++p) {
                        int b = items[p];
                        if (std::max(bc[wi].x0, bc[b].x0) == x &&
                            std::max(bc[wi].y0, bc[b].y0) == y &&
                            std::max(bc[wi].z0, bc[b].z0) == z && hit(wi, b))
                            emit(wi, b);
                    }
                }
    }
    // Wide-wide via SAP
    std::sort(wide.begin(), wide.end(), [&](int a, int b) { return boxes[a].x0 < boxes[b].x0; });
    for (size_t i = 0; i < wide.size(); ++i) {
        int a = wide[i]; float ax1 = boxes[a].x1;
        for (size_t j = i + 1; j < wide.size() && boxes[wide[j]].x0 <= ax1; ++j)
            if (hit(a, wide[j])) emit(a, wide[j]);
    }
    return {cnt, xh};
}

// Baseline 3: Flat-Array BVH (median-split on longest axis)
struct BVHNode { float x0, y0, z0, x1, y1, z1; int left, right; }; // right < 0 -> leaf with count=-right, start=left
static std::pair<uint64_t, uint64_t> aabb_bvh(const std::vector<Box>& boxes) {
    int N = (int)boxes.size();
    std::vector<int> idx(N); std::iota(idx.begin(), idx.end(), 0);
    std::vector<BVHNode> nodes; nodes.reserve(N);
    auto build = [&](auto& self, int l, int r) -> int {
        int nid = (int)nodes.size();
        nodes.push_back({});
        float x0=1e30f,y0=1e30f,z0=1e30f,x1=-1e30f,y1=-1e30f,z1=-1e30f;
        for (int i = l; i < r; ++i) {
            const auto& b = boxes[idx[i]];
            x0=std::min(x0,b.x0); y0=std::min(y0,b.y0); z0=std::min(z0,b.z0);
            x1=std::max(x1,b.x1); y1=std::max(y1,b.y1); z1=std::max(z1,b.z1);
        }
        nodes[nid] = {x0,y0,z0,x1,y1,z1,0,0};
        if (r - l <= 8) { nodes[nid].left = l; nodes[nid].right = -(r - l); return nid; }
        float dx = x1-x0, dy = y1-y0, dz = z1-z0;
        int mid = (l + r) / 2;
        if (dx >= dy && dx >= dz) std::nth_element(idx.begin()+l, idx.begin()+mid, idx.begin()+r, [&](int a,int b){return boxes[a].x0+boxes[a].x1 < boxes[b].x0+boxes[b].x1;});
        else if (dy >= dz)        std::nth_element(idx.begin()+l, idx.begin()+mid, idx.begin()+r, [&](int a,int b){return boxes[a].y0+boxes[a].y1 < boxes[b].y0+boxes[b].y1;});
        else                      std::nth_element(idx.begin()+l, idx.begin()+mid, idx.begin()+r, [&](int a,int b){return boxes[a].z0+boxes[a].z1 < boxes[b].z0+boxes[b].z1;});
        int lc = self(self, l, mid);
        int rc = self(self, mid, r);
        nodes[nid].left = lc; nodes[nid].right = rc;
        return nid;
    };
    build(build, 0, N);
    uint64_t cnt = 0, xh = 0;
    int stack[64];
    for (int i = 0; i < N; ++i) {
        const auto& A = boxes[i];
        int sp = 0; stack[sp++] = 0;
        while (sp > 0) {
            const auto& nd = nodes[stack[--sp]];
            if (nd.x0 > A.x1 || nd.x1 < A.x0 || nd.y0 > A.y1 || nd.y1 < A.y0 || nd.z0 > A.z1 || nd.z1 < A.z0) continue;
            if (nd.right < 0) {
                int s = nd.left, c = -nd.right;
                for (int k = s; k < s + c; ++k) {
                    int b = idx[k];
                    if (b <= i) continue;
                    const auto& B = boxes[b];
                    if (A.x0 <= B.x1 && A.x1 >= B.x0 && A.y0 <= B.y1 && A.y1 >= B.y0 && A.z0 <= B.z1 && A.z1 >= B.z0) {
                        ++cnt; xh ^= ((uint64_t)i << 20) ^ (uint64_t)b;
                    }
                }
            } else {
                stack[sp++] = nd.left; stack[sp++] = nd.right;
            }
        }
    }
    return {cnt, xh};
}

// Card W3: Quantile 32Y xor 32Z 3D AABB Bitmask (including quantile build time!)
static std::pair<uint64_t, uint64_t> aabb_quantile_mask64(const std::vector<Box>& boxes) {
    int N = (int)boxes.size();
    // Step 1: Build 32 empirical quantiles on Y and Z (via subsampling or full nth_element)
    // Sample 4096 centers -> guaranteed monotonic 32-bucket splitters!
    float qy[31], qz[31];
    std::vector<float> sy, sz; sy.reserve(N); sz.reserve(N);
    int step = std::max(1, N / 4096);
    for (int i = 0; i < N; i += step) {
        sy.push_back(0.5f * (boxes[i].y0 + boxes[i].y1));
        sz.push_back(0.5f * (boxes[i].z0 + boxes[i].z1));
    }
    std::sort(sy.begin(), sy.end());
    std::sort(sz.begin(), sz.end());
    for (int k = 0; k < 31; ++k) {
        qy[k] = sy[(size_t)(k + 1) * sy.size() / 32];
        qz[k] = sz[(size_t)(k + 1) * sz.size() / 32];
    }
    auto qbin = [](const float q[31], float v) -> uint32_t {
        return static_cast<uint32_t>(std::upper_bound(q, q + 31, v) - q);
    };
    // Step 2: Sort by x0 and pack uint64_t mask = my | (mz << 32)
    std::vector<int> ord(N); std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return boxes[a].x0 < boxes[b].x0; });
    std::vector<float> x0(N+4, 1e30f), x1(N+4, -1e30f), y0(N+4), y1(N+4), z0(N+4), z1(N+4);
    std::vector<uint64_t> mask(N+4, 0ULL);
    for (int i = 0; i < N; ++i) {
        const auto& b = boxes[ord[i]];
        x0[i] = b.x0; x1[i] = b.x1; y0[i] = b.y0; y1[i] = b.y1; z0[i] = b.z0; z1[i] = b.z1;
        uint32_t by0 = qbin(qy, b.y0), by1 = qbin(qy, b.y1);
        uint32_t bz0 = qbin(qz, b.z0), bz1 = qbin(qz, b.z1);
        uint32_t my = static_cast<uint32_t>((2ULL << by1) - (1ULL << by0));
        uint32_t mz = static_cast<uint32_t>((2ULL << bz1) - (1ULL << bz0));
        mask[i] = (uint64_t)my | ((uint64_t)mz << 32);
    }
    // Step 3: AVX2 4x64-bit mask filter in SAP loop!
    uint64_t cnt = 0, xh = 0;
    const __m256i zero = _mm256_setzero_si256();
    for (int i = 0; i < N; ++i) {
        float xi1 = x1[i], yi0 = y0[i], yi1 = y1[i], zi0 = z0[i], zi1 = z1[i];
        uint64_t mi = mask[i];
        __m256i vmi = _mm256_set1_epi64x((int64_t)mi);
        // Zero mask test for BOTH 32-bit halves (my_i & my_j != 0) AND (mz_i & mz_j != 0)!
        int j = i + 1;
        for (; j + 4 <= N && x0[j] <= xi1; j += 4) {
            __m256i a = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&mask[j])), vmi);
            __m256i eq = _mm256_cmpeq_epi32(a, zero);
            // If eq has EITHER 32-bit half == 0, pair is eliminated!
            // So survivor iff neither half is 0: (~movemask_ps(eq)) has both bits (2k, 2k+1) set!
            int nz = ~_mm256_movemask_ps(_mm256_castsi256_ps(eq)) & 0xFF;
            int surv = nz & (nz >> 1) & 0x55;
            while (surv) {
                int k = __builtin_ctz(surv) >> 1; surv &= surv - 1;
                int jj = j + k;
                if (x0[jj] <= xi1 && y0[jj] <= yi1 && y1[jj] >= yi0 && z0[jj] <= zi1 && z1[jj] >= zi0) {
                    int a0 = ord[i], b0 = ord[jj];
                    if (a0 > b0) std::swap(a0, b0);
                    ++cnt; xh ^= ((uint64_t)a0 << 20) ^ (uint64_t)b0;
                }
            }
        }
        for (; j < N && x0[j] <= xi1; ++j) {
            uint64_t mm = mask[j] & mi;
            if ((uint32_t)mm && (uint32_t)(mm >> 32)) {
                if (y0[j] <= yi1 && y1[j] >= yi0 && z0[j] <= zi1 && z1[j] >= zi0) {
                    int a0 = ord[i], b0 = ord[j];
                    if (a0 > b0) std::swap(a0, b0);
                    ++cnt; xh ^= ((uint64_t)a0 << 20) ^ (uint64_t)b0;
                }
            }
        }
    }
    return {cnt, xh};
}

int main() {
    std::cout << std::fixed << std::setprecision(3);

    // ------------------------------------------------------------------------
    // W2: 64 MB repetitive JSON/log corpus (actually LZ4-compressed 8-15x!)
    // ------------------------------------------------------------------------
    std::cout << "=== W2: Exact LZ4 Multi-Pattern Search (64 MB, K=64 patterns) ===\n";
    const size_t RAW_LEN = 64u * 1024u * 1024u;
    std::vector<uint8_t> raw(RAW_LEN);
    {
        const char* lines[] = {
            R"({"ts":"2026-12-29T00:12:34Z","svc":"auth-gateway","lvl":"INFO","msg":"token refresh succeeded for session","lat_ms":12.4,"code":200})" "\n",
            R"({"ts":"2026-12-29T00:12:35Z","svc":"billing-core","lvl":"WARN","msg":"retry scheduled after upstream timeout","lat_ms":410.2,"code":504})" "\n",
            R"({"ts":"2026-12-29T00:12:36Z","svc":"ingest-worker","lvl":"ERROR","msg":"checksum mismatch on parquet block footer","lat_ms":88.9,"code":500})" "\n",
            R"({"ts":"2026-12-29T00:12:37Z","svc":"search-index","lvl":"INFO","msg":"compaction finished segment merge complete","lat_ms":305.1,"code":200})" "\n",
            R"({"ts":"2026-12-29T00:12:38Z","svc":"edge-router","lvl":"INFO","msg":"tls handshake completed with session ticket","lat_ms":4.7,"code":200})" "\n",
        };
        std::mt19937 rng(4242);
        size_t pos = 0;
        while (pos < RAW_LEN) {
            const char* ln = lines[rng() % 5];
            size_t l = std::strlen(ln);
            size_t cp = std::min(l, RAW_LEN - pos);
            std::memcpy(raw.data() + pos, ln, cp);
            pos += cp;
            // Slight random mutation in 1 out of 25 lines to make compression realistic ~10-12x!
            if (rng() % 25 == 0 && pos >= 20) raw[pos - 15] = '0' + (rng() % 10);
        }
    }
    std::vector<uint8_t> comp(RAW_LEN + RAW_LEN / 100 + 1024);
    size_t clen = lz4_compress_fast(raw.data(), RAW_LEN, comp.data());
    comp.resize(clen);
    double ratio = (double)RAW_LEN / (double)clen;

    // 64 patterns of lengths 8..24 (mix of present and absent!)
    std::vector<std::string> pats = {
        "auth-gateway", "billing-core", "ingest-worker", "search-index", "edge-router",
        "token refresh", "upstream timeout", "checksum mismatch", "parquet block footer",
        "compaction finished", "segment merge", "tls handshake", "session ticket",
        "\"code\":504", "\"code\":500", "\"lvl\":\"ERROR\"", "\"lvl\":\"WARN\"",
        "retry scheduled", "lat_ms\":410.2", "2026-12-29T00:12:36Z", "NONEXISTENT_KEY_1",
        "DEAD_LETTER_QUEUE", "FATAL_KERNEL_PANIC", "ZERO_COPY_BYPASS",
    };
    std::mt19937 rngp(99);
    while (pats.size() < 64) {
        int len = 8 + (rngp() % 17);
        size_t off = rngp() % (RAW_LEN - len);
        if (rngp() % 3 == 0) {
            std::string s(len, 'X');
            for (int c = 0; c < len; ++c) s[c] = 'A' + (rngp() % 26);
            pats.push_back(s);
        } else {
            pats.emplace_back(reinterpret_cast<const char*>(raw.data() + off), len);
        }
    }
    AhoCorasick ac;
    std::array<int, 64> plen{};
    int max_m = 0;
    for (int i = 0; i < 64; ++i) { ac.add(pats[i], i); plen[i] = (int)pats[i].size(); max_m = std::max(max_m, plen[i]); }
    ac.build();
    FastFirstByteFilter flt; flt.build(pats);
    Avx2TeddyFilter teddy; teddy.build(pats);

    std::vector<uint8_t> out_buf(RAW_LEN + 64);
    double t0 = now_s(); auto r_ac = w2_decode_ac(comp.data(), clen, out_buf.data(), RAW_LEN, ac, plen); double dt_ac = now_s() - t0;
    t0 = now_s(); auto r_td = w2_decode_teddy(comp.data(), clen, out_buf.data(), RAW_LEN, teddy); double dt_td = now_s() - t0;
    t0 = now_s(); auto r_sk = w2_skip_lz4(comp.data(), clen, out_buf.data(), RAW_LEN, flt, max_m); double dt_sk = now_s() - t0;
    // Also measure raw fast 2-byte LUT decode+scan baseline for apples-to-apples
    t0 = now_s();
    uint64_t c_bl = 0, x_bl = 0;
    flt.scan(out_buf.data(), RAW_LEN, 0, c_bl, x_bl);
    double dt_flt_only = now_s() - t0;

    std::cout << "  LZ4 ratio=" << ratio << "x (comp=" << clen/1024.0/1024.0 << " MB), max_m=" << max_m << "\n"
              << "  decode+AC     : " << dt_ac*1000 << " ms | cnt=" << r_ac.first << " xh=" << std::hex << r_ac.second << std::dec << "\n"
              << "  decode+Teddy  : " << dt_td*1000 << " ms | cnt=" << r_td.first << " err=" << (r_td != r_ac) << "\n"
              << "  Card_W2_Skip  : " << dt_sk*1000 << " ms | cnt=" << r_sk.first << " err=" << (r_sk != r_ac)
              << " | vs_AC=" << (dt_ac / dt_sk) << "x | vs_Teddy=" << (dt_td / dt_sk) << "x\n"
              << "  (scan-only 2B-LUT=" << dt_flt_only*1000 << " ms)\n";

    // ------------------------------------------------------------------------
    // W3: Quantile 32Y xor 32Z 3D AABB Bitmask (N=10^5 boxes)
    // ------------------------------------------------------------------------
    std::cout << "\n=== W3: Quantile 32Y xor 32Z 3D AABB Bitmask (N=100k) ===\n";
    auto boxes = make_boxes(100000, 202612);
    t0 = now_s(); auto w_sap = aabb_avx2_sap(boxes); double dt_sap = now_s() - t0;
    t0 = now_s(); auto w_grd = aabb_uniform_grid(boxes); double dt_grd = now_s() - t0;
    t0 = now_s(); auto w_bvh = aabb_bvh(boxes); double dt_bvh = now_s() - t0;
    t0 = now_s(); auto w_q64 = aabb_quantile_mask64(boxes); double dt_q64 = now_s() - t0;
    double best_base = std::min({dt_sap, dt_grd, dt_bvh});
    std::cout << "  overlaps=" << w_sap.first << " (avg " << (2.0 * w_sap.first / boxes.size()) << "/box)\n"
              << "  AVX2_SAP      : " << dt_sap*1000 << " ms\n"
              << "  Uniform_Grid  : " << dt_grd*1000 << " ms | err=" << (w_grd != w_sap) << "\n"
              << "  BVH_median    : " << dt_bvh*1000 << " ms | err=" << (w_bvh != w_sap) << "\n"
              << "  Quantile_64b  : " << dt_q64*1000 << " ms | err=" << (w_q64 != w_sap)
              << " | vs_SAP=" << (dt_sap / dt_q64) << "x | vs_best=" << (best_base / dt_q64) << "x\n";
    return 0;
}
