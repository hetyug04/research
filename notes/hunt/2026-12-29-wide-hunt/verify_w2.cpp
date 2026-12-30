// verify_w2.cpp
// Realistic 10-12x LZ4 corpus with SPARSE grep patterns (real log-search regime!)
// Build: g++ -O3 -march=native -std=c++20 -mavx2 -o verify_w2.exe verify_w2.cpp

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

static size_t lz4_comp(const uint8_t* src, size_t len, uint8_t* dst) {
    constexpr int HL = 15, HS = 1 << HL;
    std::vector<uint32_t> ht(HS, 0xFFFFFFFFu);
    auto h4 = [](uint32_t v) { return (v * 2654435761u) >> (32 - HL); };
    uint8_t* op = dst;
    size_t pos = 0, anc = 0, lim = len >= 12 ? len - 12 : 0;
    while (pos < lim) {
        uint32_t v; std::memcpy(&v, src + pos, 4);
        uint32_t h = h4(v), ref = ht[h]; ht[h] = (uint32_t)pos;
        if (ref == 0xFFFFFFFFu || pos - ref > 65535) { ++pos; continue; }
        uint32_t rv; std::memcpy(&rv, src + ref, 4);
        if (rv != v) { ++pos; continue; }
        size_t ml = 4;
        while (pos + ml < len - 5 && src[pos + ml] == src[ref + ml]) ++ml;
        size_t ll = pos - anc;
        *op++ = (uint8_t)(((ll >= 15 ? 15 : ll) << 4) | ((ml - 4) >= 15 ? 15 : (ml - 4)));
        if (ll >= 15) { size_t r = ll - 15; while (r >= 255) { *op++ = 255; r -= 255; } *op++ = (uint8_t)r; }
        if (ll) { std::memcpy(op, src + anc, ll); op += ll; }
        uint16_t off = (uint16_t)(pos - ref); std::memcpy(op, &off, 2); op += 2;
        if (ml - 4 >= 15) { size_t r = ml - 4 - 15; while (r >= 255) { *op++ = 255; r -= 255; } *op++ = (uint8_t)r; }
        pos += ml; anc = pos;
    }
    size_t ll = len - anc;
    *op++ = (uint8_t)((ll >= 15 ? 15 : ll) << 4);
    if (ll >= 15) { size_t r = ll - 15; while (r >= 255) { *op++ = 255; r -= 255; } *op++ = (uint8_t)r; }
    if (ll) { std::memcpy(op, src + anc, ll); op += ll; }
    return (size_t)(op - dst);
}

struct AC {
    struct Node { int next[256]; int fail = 0; uint32_t oc = 0; uint64_t om = 0; Node(){ std::fill(next,next+256,-1);} };
    std::vector<Node> tr; AC(){ tr.emplace_back(); }
    void add(const std::string& s, int id) {
        int u = 0; for (unsigned char c : s) { if (tr[u].next[c] < 0) { tr[u].next[c] = (int)tr.size(); tr.emplace_back(); } u = tr[u].next[c]; }
        tr[u].oc++; tr[u].om |= (1ULL << id);
    }
    void build() {
        std::queue<int> q;
        for (int c = 0; c < 256; ++c) { if (tr[0].next[c] >= 0) q.push(tr[0].next[c]); else tr[0].next[c] = 0; }
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (int c = 0; c < 256; ++c) {
                int v = tr[u].next[c];
                if (v >= 0) {
                    int f = tr[u].fail; tr[v].fail = tr[f].next[c];
                    tr[v].oc += tr[tr[v].fail].oc; tr[v].om |= tr[tr[v].fail].om; q.push(v);
                } else tr[u].next[c] = tr[tr[u].fail].next[c];
            }
        }
    }
    void scan(const uint8_t* buf, size_t len, uint64_t& cnt, uint64_t& xh, const std::array<int,64>& plen) const {
        int u = 0;
        for (size_t i = 0; i < len; ++i) {
            u = tr[u].next[buf[i]];
            if (__builtin_expect(tr[u].oc != 0, 0)) {
                uint64_t m = tr[u].om; size_t ep = i + 1;
                while (m) { int id = __builtin_ctzll(m); m &= m-1; ++cnt; xh ^= ((ep - plen[id]) ^ ((uint64_t)id << 32)); }
            }
        }
    }
};

struct PairLUT {
    std::array<uint8_t, 8192> lut{};
    std::vector<std::string> pats;
    std::array<std::vector<int>, 256> bf;
    void build(const std::vector<std::string>& ps) {
        pats = ps;
        for (int i = 0; i < (int)ps.size(); ++i) {
            uint16_t k = (uint8_t)ps[i][0] | ((uint16_t)(uint8_t)ps[i][1] << 8);
            lut[k >> 3] |= (1u << (k & 7)); bf[(uint8_t)ps[i][0]].push_back(i);
        }
    }
    inline void scan(const uint8_t* buf, size_t len, uint64_t& cnt, uint64_t& xh) const {
        for (size_t i = 0; i + 1 < len; ++i) {
            uint16_t k = buf[i] | ((uint16_t)buf[i + 1] << 8);
            if (__builtin_expect(lut[k >> 3] & (1u << (k & 7)), 0)) {
                for (int id : bf[buf[i]]) {
                    const auto& p = pats[id];
                    if (i + p.size() <= len && std::memcmp(buf + i, p.data(), p.size()) == 0) {
                        ++cnt; xh ^= (i ^ ((uint64_t)id << 32));
                    }
                }
            }
        }
    }
};

static size_t lz4_dec(const uint8_t* comp, size_t clen, uint8_t* out) {
    const uint8_t* ip = comp, *iend = comp + clen; uint8_t* op = out;
    while (ip < iend) {
        uint8_t tok = *ip++;
        size_t ll = tok >> 4; if (ll == 15) { uint8_t b; do { b = *ip++; ll += b; } while (b == 255); }
        if (ip + ll >= iend) { std::memcpy(op, ip, ll); op += ll; break; }
        std::memcpy(op, ip, ll); ip += ll; op += ll;
        uint16_t off; std::memcpy(&off, ip, 2); ip += 2;
        size_t ml = (tok & 0x0F) + 4; if ((tok & 0x0F) == 15) { uint8_t b; do { b = *ip++; ml += b; } while (b == 255); }
        uint8_t* match = op - off;
        if (off >= 8) { for (size_t k = 0; k < ml; k += 8) std::memcpy(op + k, match + k, 8); op += ml; }
        else { for (size_t k = 0; k < ml; ++k) *op++ = *match++; }
    }
    return (size_t)(op - out);
}

static std::pair<uint64_t, uint64_t> w2_skip(const uint8_t* comp, size_t clen, uint8_t* out, size_t raw_len,
                                             const PairLUT& flt, int max_m) {
    const uint8_t* ip = comp, *iend = comp + clen; uint8_t* op = out;
    size_t pos = 0, finalized = 0, h_head = 0;
    uint64_t cnt = 0, xh = 0;
    uint64_t hit_bm[1024] = {0};
    struct HitRec { size_t start; uint32_t id; };
    std::vector<HitRec> hlog; hlog.reserve(1 << 16);
    auto clr = [&](size_t a, size_t b) {
        if (b - a >= 65536) { std::memset(hit_bm, 0, sizeof(hit_bm)); return; }
        size_t s = a & 65535, e = b & 65535;
        auto cl = [&](size_t l, size_t r) {
            size_t wl = l >> 6, wr = (r - 1) >> 6;
            if (wl == wr) hit_bm[wl] &= ~((~0ULL << (l & 63)) & (~0ULL >> (63 - ((r - 1) & 63))));
            else {
                hit_bm[wl] &= ~(~0ULL << (l & 63));
                for (size_t w = wl + 1; w < wr; ++w) hit_bm[w] = 0;
                hit_bm[wr] &= ~(~0ULL >> (63 - ((r - 1) & 63)));
            }
        };
        if (s < e) cl(s, e); else if (b > a) { cl(s, 65536); if (e > 0) cl(0, e); }
    };
    auto scan_s = [&](size_t lo, size_t hi) {
        if (hi > raw_len) hi = raw_len;
        for (size_t p = lo; p < hi && p + 1 < raw_len; ++p) {
            uint16_t k = out[p] | ((uint16_t)out[p + 1] << 8);
            if (__builtin_expect(flt.lut[k >> 3] & (1u << (k & 7)), 0)) {
                for (int id : flt.bf[out[p]]) {
                    const auto& pat = flt.pats[id];
                    if (p + pat.size() <= raw_len && std::memcmp(out + p, pat.data(), pat.size()) == 0) {
                        hit_bm[(p & 65535) >> 6] |= (1ULL << (p & 63));
                        hlog.push_back({p, (uint32_t)id});
                        ++cnt; xh ^= (p ^ ((uint64_t)id << 32));
                    }
                }
            }
        }
    };
    while (ip < iend) {
        uint8_t tok = *ip++;
        size_t ll = tok >> 4; if (ll == 15) { uint8_t b; do { b = *ip++; ll += b; } while (b == 255); }
        bool last = (ip + ll >= iend);
        std::memcpy(op, ip, ll); ip += ll; op += ll;
        size_t np = pos + ll; clr(pos, np);
        if (last) { scan_s(finalized, np); finalized = np; pos = np; break; }
        if (np > finalized + (size_t)max_m) { size_t u = np - (max_m - 1); scan_s(finalized, u); finalized = u; }
        pos = np;
        uint16_t off; std::memcpy(&off, ip, 2); ip += 2;
        size_t ml = (tok & 0x0F) + 4; if ((tok & 0x0F) == 15) { uint8_t b; do { b = *ip++; ml += b; } while (b == 255); }
        uint8_t* match = op - off;
        if (off >= 8) { for (size_t k = 0; k < ml; k += 8) std::memcpy(op + k, match + k, 8); op += ml; }
        else { for (size_t k = 0; k < ml; ++k) *op++ = *match++; }
        clr(pos, pos + ml);
        size_t src = pos - off;
        if (off >= ml && ml >= (size_t)(2 * max_m - 1) && src + (ml - max_m + 1) <= finalized) {
            scan_s(finalized, pos);
            size_t ilen = ml - (max_m - 1);
            while (h_head < hlog.size() && hlog[h_head].start + 65536 < pos) ++h_head;
            size_t cp = src, ep = src + ilen; bool any = false;
            while (cp < ep) {
                size_t sp = cp & 65535;
                size_t ch = std::min(ep - cp, 64 - (sp & 63));
                uint64_t mask = (ch == 64) ? ~0ULL : (((1ULL << ch) - 1ULL) << (sp & 63));
                if (hit_bm[sp >> 6] & mask) { any = true; break; }
                cp += ch;
            }
            if (any) {
                auto it = std::lower_bound(hlog.begin() + h_head, hlog.end(), src, [](const HitRec& a, size_t v){ return a.start < v; });
                size_t bsz = hlog.size(), ki = (size_t)(it - hlog.begin());
                for (; ki < bsz && hlog[ki].start < src + ilen; ++ki) {
                    size_t dst_st = pos + (hlog[ki].start - src); uint32_t id = hlog[ki].id;
                    hit_bm[(dst_st & 65535) >> 6] |= (1ULL << (dst_st & 63));
                    hlog.push_back({dst_st, id}); ++cnt; xh ^= (dst_st ^ ((uint64_t)id << 32));
                }
            }
            finalized = pos + ilen;
        }
        pos += ml;
    }
    if (finalized < raw_len) scan_s(finalized, raw_len);
    return {cnt, xh};
}

int main() {
    std::cout << std::fixed << std::setprecision(3);
    const size_t RAW = 64u * 1024u * 1024u;
    std::vector<uint8_t> raw(RAW);
    const char* lines[] = {
        R"({"ts":"2026-12-29T00:12:34Z","svc":"auth-gateway","lvl":"INFO","msg":"token refresh succeeded for session","lat_ms":12.4,"code":200})" "\n",
        R"({"ts":"2026-12-29T00:12:35Z","svc":"billing-core","lvl":"WARN","msg":"retry scheduled after upstream timeout","lat_ms":410.2,"code":504})" "\n",
        R"({"ts":"2026-12-29T00:12:36Z","svc":"ingest-worker","lvl":"ERROR","msg":"checksum mismatch on parquet block footer","lat_ms":88.9,"code":500})" "\n",
        R"({"ts":"2026-12-29T00:12:37Z","svc":"search-index","lvl":"INFO","msg":"compaction finished segment merge complete","lat_ms":305.1,"code":200})" "\n",
    };
    std::mt19937 rng(777);
    size_t pos = 0;
    while (pos < RAW) {
        const char* ln = lines[rng() % 4];
        size_t l = std::strlen(ln), cp = std::min(l, RAW - pos);
        std::memcpy(raw.data() + pos, ln, cp);
        // Inject realistic request_id hex chars to land right at ~10-12x LZ4 ratio!
        if (cp > 30) {
            for (int k = 0; k < 6; ++k) raw[pos + 18 + k] = "0123456789abcdef"[rng() & 15];
        }
        pos += cp;
    }
    // Plant 500 rare anomaly signatures!
    const char* needle = "FATAL_DISK_CRC_ERR_99";
    for (int i = 0; i < 500; ++i) {
        size_t off = (rng() % (RAW - 64));
        std::memcpy(raw.data() + off, needle, std::strlen(needle));
    }
    std::vector<uint8_t> comp(RAW + RAW / 64 + 1024);
    size_t clen = lz4_comp(raw.data(), RAW, comp.data());
    comp.resize(clen);

    // 64 rare/absent patterns (len 8-24) — realistic security/anomaly grep!
    std::vector<std::string> pats = {needle};
    while (pats.size() < 64) {
        int len = 10 + (rng() % 15);
        std::string s(len, 'Z');
        for (int c = 0; c < len; ++c) s[c] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789"[rng() % 37];
        pats.push_back(s);
    }
    AC ac; PairLUT flt; std::array<int, 64> plen{}; int max_m = 0;
    for (int i = 0; i < 64; ++i) { ac.add(pats[i], i); plen[i] = (int)pats[i].size(); max_m = std::max(max_m, plen[i]); }
    ac.build(); flt.build(pats);

    std::vector<uint8_t> out(RAW + 64);
    double t0 = now_s(); lz4_dec(comp.data(), clen, out.data()); double dt_dec = now_s() - t0;
    t0 = now_s(); lz4_dec(comp.data(), clen, out.data()); uint64_t ca = 0, xa = 0; ac.scan(out.data(), RAW, ca, xa, plen); double dt_ac = now_s() - t0;
    t0 = now_s(); lz4_dec(comp.data(), clen, out.data()); uint64_t cl = 0, xl = 0; flt.scan(out.data(), RAW, cl, xl); double dt_lut = now_s() - t0;
    t0 = now_s(); auto rs = w2_skip(comp.data(), clen, out.data(), RAW, flt, max_m); double dt_sk = now_s() - t0;

    std::cout << "=== W2 Realistic Sparse-Grep (64 MB, ratio=" << (double)RAW/clen << "x, hits=" << ca << ") ===\n"
              << "  LZ4 decode only : " << dt_dec*1000 << " ms\n"
              << "  decode+AC       : " << dt_ac*1000  << " ms | cnt=" << ca << " xh=" << std::hex << xa << std::dec << "\n"
              << "  decode+2B-LUT   : " << dt_lut*1000 << " ms | err=" << (cl != ca || xl != xa) << "\n"
              << "  Card_W2_Skip    : " << dt_sk*1000  << " ms | err=" << (rs.first != ca || rs.second != xa)
              << " | vs_AC=" << (dt_ac / dt_sk) << "x | vs_2B-LUT=" << (dt_lut / dt_sk) << "x\n";
    return 0;
}
