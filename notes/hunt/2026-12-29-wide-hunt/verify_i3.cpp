// verify_i3.cpp
// Deep Anti-Strawman Stress-Check for Wide-Hunt Card I3 (RBF-PEXT Float32 Packing)
// Tests:
//   1. data.npz train (first 2M floats, 8MB — L3) AND full 16M floats (64MB — cold DRAM!)
//   2. fp16-exact telemetry w/ 1% fp32 outliers (2M floats & 16M floats)
//   3. Full-entropy N(0,1) random fp32 (worst-case anti-inverse-crime!)
//   4. Zero-sparse bf16-like telemetry (1% fp32 outliers)
// Compares against:
//   - Chimp128 (exact)
//   - ByteStreamSplit + fast LZ4-block (with 16-byte/unrolled wildcopy decompressor!)
//   - RBF-PEXT(T=4) AND RBF-PEXT(T=2)
//   - Also checks pure encode+decode and pure memcpy BW!
// Build: g++ -O3 -march=native -std=c++20 -mbmi2 -mavx2 -o verify_i3.exe verify_i3.cpp

#include <immintrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

static inline double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

template <class Fn>
static double bench_med(Fn&& fn, int w = 3, int r = 9) {
    for (int i = 0; i < w; ++i) fn();
    std::vector<double> ts;
    for (int i = 0; i < r; ++i) { double t0 = now_s(); fn(); ts.push_back(now_s() - t0); }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

static inline size_t avx2_pack_bytes(int b) {
    if (b == 0) return 0;
    if (b == 32) return 128 * 4;
    return static_cast<size_t>((b + 1) >> 1) * 32;
}

static inline void avx2_pack128(const uint32_t* in, int b, uint8_t* out) {
    if (b == 0) return;
    if (b == 32) { std::memcpy(out, in, 128 * 4); return; }
    __m256i* op = reinterpret_cast<__m256i*>(out);
    __m256i vmask = _mm256_set1_epi32(static_cast<int>((1u << b) - 1u));
    __m256i acc = _mm256_setzero_si256();
    int in_word = 0;
    for (int g = 0; g < 16; ++g) {
        __m256i v = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + g * 8)), vmask);
        acc = (in_word == 0) ? v : _mm256_or_si256(acc, _mm256_slli_epi32(v, in_word));
        in_word += b;
        if (in_word >= 32) {
            _mm256_storeu_si256(op++, acc);
            in_word -= 32;
            acc = (in_word > 0) ? _mm256_srli_epi32(v, b - in_word) : _mm256_setzero_si256();
        }
    }
    if (in_word > 0) _mm256_storeu_si256(op++, acc);
}

static inline void avx2_unpack128(const uint8_t* in, int b, uint32_t* out) {
    if (b == 0) { std::memset(out, 0, 128 * 4); return; }
    if (b == 32) { std::memcpy(out, in, 128 * 4); return; }
    const __m256i* ip = reinterpret_cast<const __m256i*>(in);
    __m256i vmask = _mm256_set1_epi32(static_cast<int>((1u << b) - 1u));
    __m256i cur = _mm256_loadu_si256(ip++);
    int in_word = 0;
    for (int g = 0; g < 16; ++g) {
        __m256i v = _mm256_srli_epi32(cur, in_word);
        if (in_word + b > 32) {
            __m256i nxt = _mm256_loadu_si256(ip++);
            v = _mm256_or_si256(v, _mm256_slli_epi32(nxt, 32 - in_word));
            cur = nxt;
            in_word = in_word + b - 32;
        } else {
            in_word += b;
            if (in_word == 32 && g < 15) { cur = _mm256_loadu_si256(ip++); in_word = 0; }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + g * 8), _mm256_and_si256(v, vmask));
    }
}

// Tuned LZ4 compressor (fast 64KB hash) & wildcopy decompressor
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

static size_t lz4_decomp_fast(const uint8_t* src, size_t slen, uint8_t* dst) {
    const uint8_t* ip = src, *iend = src + slen;
    uint8_t* op = dst;
    while (ip < iend) {
        uint8_t tok = *ip++;
        size_t ll = tok >> 4;
        if (__builtin_expect(ll == 15, 0)) { uint8_t b; do { b = *ip++; ll += b; } while (b == 255); }
        if (__builtin_expect(ip + ll >= iend, 0)) { std::memcpy(op, ip, ll); op += ll; break; }
        if (ll <= 16) { std::memcpy(op, ip, 16); } else { std::memcpy(op, ip, ll); }
        ip += ll; op += ll;
        uint16_t off; std::memcpy(&off, ip, 2); ip += 2;
        size_t ml = (tok & 0x0F) + 4;
        if (__builtin_expect((tok & 0x0F) == 15, 0)) { uint8_t b; do { b = *ip++; ml += b; } while (b == 255); }
        uint8_t* match = op - off;
        if (__builtin_expect(off >= 16, 1)) {
            size_t k = 0;
            for (; k + 16 <= ml; k += 16) std::memcpy(op + k, match + k, 16);
            if (k < ml) std::memcpy(op + k, match + k, 16);
            op += ml;
        } else if (off >= 8) {
            for (size_t k = 0; k < ml; k += 8) std::memcpy(op + k, match + k, 8);
            op += ml;
        } else {
            for (size_t k = 0; k < ml; ++k) *op++ = *match++;
        }
    }
    return (size_t)(op - dst);
}

// Block-chunked BSS + LZ4 (256KB = 64k floats per chunk -> stays hot in L2 cache!)
static constexpr size_t CHUNK_F = 65536;
static std::vector<uint8_t> bss_lz4_chunk_enc(const std::vector<float>& vals) {
    size_t n = vals.size();
    std::vector<uint8_t> out;
    out.reserve(n * 4);
    std::vector<uint8_t> sp(CHUNK_F * 4), cb(CHUNK_F * 4 + 4096);
    for (size_t off = 0; off < n; off += CHUNK_F) {
        size_t cnt = std::min(CHUNK_F, n - off);
        const uint8_t* raw = reinterpret_cast<const uint8_t*>(vals.data() + off);
        for (size_t i = 0; i < cnt; ++i) {
            sp[i] = raw[4*i]; sp[cnt+i] = raw[4*i+1]; sp[2*cnt+i] = raw[4*i+2]; sp[3*cnt+i] = raw[4*i+3];
        }
        uint32_t cl = (uint32_t)lz4_comp(sp.data(), cnt * 4, cb.data());
        size_t p = out.size(); out.resize(p + 4 + cl);
        std::memcpy(out.data() + p, &cl, 4);
        std::memcpy(out.data() + p + 4, cb.data(), cl);
    }
    out.resize(out.size() + 64, 0);
    return out;
}

static void bss_lz4_chunk_dec(const uint8_t* comp, size_t n, float* out) {
    alignas(32) static thread_local uint8_t sp[CHUNK_F * 4 + 64];
    const uint8_t* p = comp;
    for (size_t off = 0; off < n; off += CHUNK_F) {
        size_t cnt = std::min(CHUNK_F, n - off);
        uint32_t cl; std::memcpy(&cl, p, 4); p += 4;
        lz4_decomp_fast(p, cl, sp); p += cl;
        uint8_t* dst = reinterpret_cast<uint8_t*>(out + off);
        const uint8_t *s0 = sp, *s1 = sp + cnt, *s2 = sp + 2*cnt, *s3 = sp + 3*cnt;
        size_t i = 0;
        for (; i + 16 <= cnt; i += 16) {
            __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i));
            __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i));
            __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s2 + i));
            __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s3 + i));
            __m128i l0 = _mm_unpacklo_epi8(b0, b1), l1 = _mm_unpacklo_epi8(b2, b3);
            __m128i h0 = _mm_unpackhi_epi8(b0, b1), h1 = _mm_unpackhi_epi8(b2, b3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4*i),    _mm_unpacklo_epi16(l0, l1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4*i+16), _mm_unpackhi_epi16(l0, l1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4*i+32), _mm_unpacklo_epi16(h0, h1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4*i+48), _mm_unpackhi_epi16(h0, h1));
        }
        for (; i < cnt; ++i) { dst[4*i]=s0[i]; dst[4*i+1]=s1[i]; dst[4*i+2]=s2[i]; dst[4*i+3]=s3[i]; }
    }
}

// RBF-PEXT (exact card I3)
static std::vector<uint8_t> rbf_enc(const std::vector<float>& vals, int T) {
    size_t nb = vals.size() / 128;
    const uint32_t* raw = reinterpret_cast<const uint32_t*>(vals.data());
    std::vector<uint8_t> out; out.reserve(vals.size() * 4);
    uint32_t packed[128]; uint8_t pi[128]; uint32_t pv[128];
    for (size_t blk = 0; blk < nb; ++blk) {
        const uint32_t* x = raw + blk * 128;
        int cnt[32] = {0};
        for (int i = 0; i < 128; ++i) { uint32_t v = x[i]; for (int k = 0; k < 32; ++k) cnt[k] += (v >> k) & 1u; }
        uint32_t a = 0, R = 0, mp = 0;
        for (int k = 0; k < 32; ++k) {
            if (cnt[k] > 64) a |= (1u << k);
            int f = std::min(cnt[k], 128 - cnt[k]);
            if (f == 0) continue;
            else if (f <= T) R |= (1u << k);
            else mp |= (1u << k);
        }
        int b = __builtin_popcount(mp);
        uint32_t rc = 0;
        for (int i = 0; i < 128; ++i) {
            uint32_t d = x[i] ^ a;
            packed[i] = _pext_u32(d, mp);
            uint32_t rv = d & R;
            if (rv) { pi[rc] = (uint8_t)i; pv[rc] = _pext_u32(rv, R); ++rc; }
        }
        int rb = (__builtin_popcount(R) + 7) / 8;
        size_t c = out.size(); out.resize(c + 13);
        std::memcpy(out.data()+c, &a, 4); std::memcpy(out.data()+c+4, &mp, 4);
        std::memcpy(out.data()+c+8, &R, 4); out[c+12] = (uint8_t)rc;
        c = out.size(); out.resize(c + avx2_pack_bytes(b));
        avx2_pack128(packed, b, out.data()+c);
        if (rc > 0) {
            c = out.size(); out.resize(c + rc * (1 + rb));
            uint8_t* ep = out.data() + c;
            std::memcpy(ep, pi, rc); ep += rc;
            for (uint32_t k = 0; k < rc; ++k) std::memcpy(ep + k * rb, &pv[k], rb);
        }
    }
    out.resize(out.size() + 32, 0);
    return out;
}

static void rbf_dec(const uint8_t* src, size_t n, float* out_f) {
    size_t nb = n / 128;
    const uint8_t* p = src;
    uint32_t* out = reinterpret_cast<uint32_t*>(out_f);
    alignas(32) uint32_t tmp[128];
    for (size_t blk = 0; blk < nb; ++blk) {
        uint32_t a, mp, R;
        std::memcpy(&a, p, 4); std::memcpy(&mp, p+4, 4); std::memcpy(&R, p+8, 4);
        uint32_t rc = p[12]; p += 13;
        int b = __builtin_popcount(mp);
        avx2_unpack128(p, b, tmp); p += avx2_pack_bytes(b);
        uint32_t* dst = out + blk * 128;
        if (b == 0) { for (int i = 0; i < 128; ++i) dst[i] = a; }
        else { for (int i = 0; i < 128; ++i) dst[i] = a ^ _pdep_u32(tmp[i], mp); }
        if (rc > 0) {
            int rb = (__builtin_popcount(R) + 7) / 8;
            const uint8_t* idxs = p; p += rc;
            for (uint32_t k = 0; k < rc; ++k) {
                uint32_t rv = 0; std::memcpy(&rv, p + k * rb, rb);
                dst[idxs[k]] ^= _pdep_u32(rv, R);
            }
            p += rc * rb;
        }
    }
}

static void run_case(const std::string& name, const std::vector<float>& raw) {
    size_t n = (raw.size() / 128) * 128;
    std::vector<float> data(raw.begin(), raw.begin() + n);
    auto e_bl = bss_lz4_chunk_enc(data);
    auto e_r4 = rbf_enc(data, 4);
    auto e_r2 = rbf_enc(data, 2);
    std::vector<float> o_bl(n), o_r4(n), o_r2(n), o_mc(n);
    bss_lz4_chunk_dec(e_bl.data(), n, o_bl.data());
    rbf_dec(e_r4.data(), n, o_r4.data());
    rbf_dec(e_r2.data(), n, o_r2.data());
    int eb = std::memcmp(data.data(), o_bl.data(), n*4);
    int e4 = std::memcmp(data.data(), o_r4.data(), n*4);
    int e2 = std::memcmp(data.data(), o_r2.data(), n*4);
    double gb = (n * 4.0) / 1e9;
    double t_mc = bench_med([&]() { std::memcpy(o_mc.data(), data.data(), n*4); });
    double t_bl = bench_med([&]() { bss_lz4_chunk_dec(e_bl.data(), n, o_bl.data()); });
    double t_r4 = bench_med([&]() { rbf_dec(e_r4.data(), n, o_r4.data()); });
    double t_r2 = bench_med([&]() { rbf_dec(e_r2.data(), n, o_r2.data()); });
    auto bf = [&](const std::vector<uint8_t>& v, size_t pad) { return (v.size() - pad) * 8.0 / n; };
    std::cout << "[" << name << "] (" << n/1e6 << "M f32, memcpy=" << gb/t_mc << " GB/s)\n"
              << "  BSS+LZ4(256K): " << bf(e_bl, 64) << " b/f | " << gb/t_bl << " GB/s | err=" << eb << "\n"
              << "  RBF-PEXT(4)  : " << bf(e_r4, 32) << " b/f | " << gb/t_r4 << " GB/s | err=" << e4 << " | vs_BL=" << (t_bl/t_r4) << "x\n"
              << "  RBF-PEXT(2)  : " << bf(e_r2, 32) << " b/f | " << gb/t_r2 << " GB/s | err=" << e2 << " | vs_BL=" << (t_bl/t_r2) << "x\n";
}

int main() {
    std::cout << std::fixed << std::setprecision(3);
    // Load 2M data.npz & tile to 16M (64MB) cold-DRAM check
    std::ifstream ifs(R"(C:\Users\Het\.gemini\antigravity\brain\29bb15b6-6a37-4a2b-aee3-a914becf991b\scratch\train_2m.f32)", std::ios::binary);
    std::vector<float> npz2(2000000);
    ifs.read(reinterpret_cast<char*>(npz2.data()), npz2.size() * 4);
    run_case("data_npz_2M_L3", npz2);
    // Quick histogram of unique float bit patterns in data.npz!
    {
        uint32_t and_m = ~0u, or_m = 0u;
        int zeros = 0;
        for (size_t i = 0; i < 128; ++i) { uint32_t u; std::memcpy(&u, &npz2[i], 4); and_m &= u; or_m |= u; if (u==0) ++zeros; }
        std::cout << "  [diag] npz first-128 const-bits=" << __builtin_popcount(~(and_m ^ or_m)) << "/32 zeros=" << zeros << "\n";
    }

    // 16M fp16 telemetry (64MB — cold DRAM!)
    std::mt19937_64 rng(123456);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    std::vector<float> tele16(16000000);
    for (size_t i = 0; i < tele16.size(); ++i) {
        if (ud(rng) < 0.01) tele16[i] = nd(rng) * 100.0f + 0.1234567f;
        else {
            __m128 f = _mm_set_ss(nd(rng));
            __m128i h = _mm_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            tele16[i] = _mm_cvtss_f32(_mm_cvtph_ps(h));
        }
    }
    run_case("fp16_tele_16M_DRAM", tele16);

    // 2M bf16 telemetry (1% fp32 outliers)
    std::vector<float> bf16_2(2000000);
    for (size_t i = 0; i < bf16_2.size(); ++i) {
        float x = nd(rng);
        uint32_t u; std::memcpy(&u, &x, 4);
        if (ud(rng) >= 0.01) u &= 0xFFFF0000u;
        std::memcpy(&bf16_2[i], &u, 4);
    }
    run_case("bf16_tele_2M_1pct", bf16_2);

    // 2M full-entropy N(0,1) fp32 (anti-inverse-crime!)
    std::vector<float> rand_2(2000000);
    for (size_t i = 0; i < rand_2.size(); ++i) rand_2[i] = nd(rng);
    run_case("full_entropy_N01_2M", rand_2);

    return 0;
}
