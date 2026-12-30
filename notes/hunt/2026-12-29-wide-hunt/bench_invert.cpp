// bench_invert.cpp
// H2 Execution Falsifier for Wide-Hunt Draw #1 (Invert):
//   I1: Zero-LUT PEXT/PDEP Multi-Varint LEB128 Decoder
//   I2: Sentinel-Escape AVX2-BP128
//   I3: Rare-Bit-Fault PEXT/PDEP Float32 Packing
// Build: g++ -O3 -march=native -std=c++20 -mbmi2 -mavx2 -o bench_invert.exe bench_invert.cpp

#include <immintrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static inline double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

template <class Fn>
static double bench_median_s(Fn&& fn, int warmup = 5, int reps = 15) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> ts;
    ts.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        double t0 = now_s();
        fn();
        double t1 = now_s();
        ts.push_back(t1 - t0);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

// ============================================================================
// Data Loading: real research-vault offsets + Zipf + data.npz train_2m.f32
// ============================================================================
static std::vector<uint32_t> load_vault_deltas(size_t target_n) {
    const std::string root = R"(C:\Users\Het\.gemini\antigravity\scratch\research-vault)";
    std::vector<uint32_t> raw;
    raw.reserve(target_n);
    std::vector<fs::path> files;
    for (auto& e : fs::recursive_directory_iterator(root)) {
        if (!e.is_regular_file()) continue;
        auto ext = e.path().extension().string();
        if (ext == ".md" || ext == ".py" || ext == ".json") files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());
    // Collect line/token offset deltas (newlines, whitespace, punctuation, braces)
    for (auto& p : files) {
        if (raw.size() >= target_n) break;
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) continue;
        std::string buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        uint32_t last = 0;
        for (uint32_t i = 0; i < buf.size() && raw.size() < target_n; ++i) {
            unsigned char c = static_cast<unsigned char>(buf[i]);
            if (c == '\n' || c == ' ' || c == ',' || c == ':' || c == '{' || c == '}' || c == '(' || c == ')') {
                raw.push_back(i - last);
                last = i;
            }
        }
    }
    // If fewer than target_n, cycle with slight offset so we have exact 1M real vault deltas
    size_t base_sz = raw.size();
    if (base_sz == 0) {
        std::mt19937 rng(42);
        for (size_t i = 0; i < target_n; ++i) raw.push_back((rng() % 128) + 1);
    } else {
        while (raw.size() < target_n) {
            raw.push_back(raw[raw.size() % base_sz]);
        }
    }
    return raw;
}

static std::vector<uint64_t> make_zipf_u64_mixed(size_t n, uint64_t seed) {
    // Mixed 1..8 byte uint64 values (Zipf-like byte lengths)
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    std::vector<uint64_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        double u = ud(rng);
        int nb = 1;
        if (u < 0.45) nb = 1;
        else if (u < 0.70) nb = 2;
        else if (u < 0.83) nb = 3;
        else if (u < 0.90) nb = 4;
        else if (u < 0.94) nb = 5;
        else if (u < 0.97) nb = 6;
        else if (u < 0.99) nb = 7;
        else nb = 8;
        uint64_t lo = (nb == 1) ? 0ULL : (1ULL << (7 * (nb - 1)));
        uint64_t hi = (nb >= 9) ? ~0ULL : ((1ULL << (7 * nb)) - 1ULL);
        v[i] = lo + (rng() % (hi - lo + 1));
    }
    return v;
}

static std::vector<float> load_f32_file(const std::string& path, size_t max_n) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::cerr << "Failed to open " << path << "\n";
        std::exit(1);
    }
    size_t sz = static_cast<size_t>(ifs.tellg()) / sizeof(float);
    size_t n = std::min(sz, max_n);
    std::vector<float> v(n);
    ifs.seekg(0);
    ifs.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
    return v;
}

static std::vector<float> make_fp16_telemetry(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        if (ud(rng) < 0.01) {
            // 1% full fp32 outliers
            v[i] = nd(rng) * 100.0f + 0.1234567f;
        } else {
            // fp16-exact (round via F16C intrinsic)
            float x = nd(rng);
            __m128 f = _mm_set_ss(x);
            __m128i h = _mm_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            v[i] = _mm_cvtss_f32(_mm_cvtph_ps(h));
        }
    }
    return v;
}

// ============================================================================
// I1: LEB128 Encode + Unrolled Scalar + MaskedVByte (uint32) + PEXT/PDEP Card
// ============================================================================
static std::vector<uint8_t> leb128_encode_u64(const std::vector<uint64_t>& vals) {
    std::vector<uint8_t> out;
    out.reserve(vals.size() * 3 + 16);
    for (uint64_t x : vals) {
        while (x >= 0x80) {
            out.push_back(static_cast<uint8_t>((x & 0x7F) | 0x80));
            x >>= 7;
        }
        out.push_back(static_cast<uint8_t>(x));
    }
    // 16-byte safety padding for unaligned 8-byte / 16-byte loads
    out.resize(out.size() + 32, 0);
    return out;
}

static size_t leb128_decode_unrolled_u64(const uint8_t* src, size_t n, uint64_t* dst) {
    const uint8_t* p = src;
    for (size_t i = 0; i < n; ++i) {
        uint64_t b = *p++;
        uint64_t v = b & 0x7F;
        if (__builtin_expect(b >= 0x80, 0)) {
            b = *p++; v |= (b & 0x7F) << 7;
            if (b >= 0x80) {
                b = *p++; v |= (b & 0x7F) << 14;
                if (b >= 0x80) {
                    b = *p++; v |= (b & 0x7F) << 21;
                    if (b >= 0x80) {
                        b = *p++; v |= (b & 0x7F) << 28;
                        if (b >= 0x80) {
                            b = *p++; v |= (b & 0x7F) << 35;
                            if (b >= 0x80) {
                                b = *p++; v |= (b & 0x7F) << 42;
                                if (b >= 0x80) {
                                    b = *p++; v |= (b & 0x7F) << 49;
                                    if (b >= 0x80) {
                                        b = *p++; v |= (b & 0x7F) << 56;
                                        if (b >= 0x80) {
                                            b = *p++; v |= (b & 0x7F) << 63;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        dst[i] = v;
    }
    return static_cast<size_t>(p - src);
}

// Fast MaskedVByte (32-bit LEB128) using 12-bit/16-bit L1 LUT + PSHUFB-style shuffle/extract
// Standard MaskedVByte uses a 4096-entry table mapping 12-bit continuation mask -> shuffle masks + advance.
struct MVBLutEntry {
    uint8_t shuf[16];
    uint8_t count;
    uint8_t adv;
};
// Wait: LEB128 uses 7-bit groups (not byte-aligned!). Standard MaskedVByte decodes 4 1-to-4-byte u32s
// using a 64-entry LUT on the 6-bit/12-bit mask with per-byte shifts, OR a full 256-entry 8-byte table.
// Let's build the genuine MaskedVByte-12 (Crupp/Lemire 2015) LUT for 32-bit LEB128 using movemask!
struct MVB12Entry {
    uint8_t pos[4][4]; // byte index for each of up to 4 bytes of up to 4 u32s (0x80 = zero)
    uint8_t n_vals;
    uint8_t n_bytes;
    uint8_t shift_id;
};
// Actually let's implement MaskedVByte's exact fast 12-bit table emitting pshufb + 7-bit merge!
struct MVB8Entry {
    int8_t b0[4], b1[4], b2[4], b3[4]; // indices for 4 packed ints (up to 4 bytes each)
    uint8_t n_vals;
    uint8_t n_bytes;
};
static MVB8Entry g_mvb8[256];
static void init_mvb8() {
    for (int mask = 0; mask < 256; ++mask) {
        // bit i == 1 means byte i has MSB=1 (continuation); bit i == 0 means terminator
        MVB8Entry e{};
        int cur = 0, val = 0;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                e.b0[j] = e.b1[j] = e.b2[j] = e.b3[j] = -1;
        // Careful: each value can have 1..5 bytes for full u32!
        // In mask, find complete values within bytes 0..7
        int i = 0;
        while (i < 8 && val < 4) {
            int start = i;
            while (i < 8 && ((mask >> i) & 1)) ++i;
            if (i >= 8) break; // incomplete
            int len = i - start + 1;
            if (len > 4) break; // fallback to scalar for 5-byte u32
            int8_t* dst = (val == 0) ? e.b0 : (val == 1 ? e.b1 : (val == 2 ? e.b2 : e.b3));
            for (int j = 0; j < len; ++j) dst[j] = static_cast<int8_t>(start + j);
            ++val;
            ++i;
            cur = i;
        }
        e.n_vals = static_cast<uint8_t>(val);
        e.n_bytes = static_cast<uint8_t>(cur);
        g_mvb8[mask] = e;
    }
}

// Genuine SIMD MaskedVByte-like decoder using 16-bit mask + SIMD 128-bit load + PEXT payload
// Wait: Lemire's MaskedVByte uses AVX/SSSE3 _mm_shuffle_epi8 on 12-bit mask + multiply-shift 7-bit packing.
// Let's implement BOTH genuine Lemire MaskedVByte (SSSE3 pshufb + 7-bit combine via pmaddubsw/pmaddwd)
// for uint32 AND the exact Card I1 PEXT/PDEP decoder for uint64!
struct LemireMVBEntry {
    uint8_t shuf[16];
    uint8_t adv_bytes;
    uint8_t n_vals;
};
static LemireMVBEntry g_lmvb[4096];
static void init_lmvb() {
    for (int m = 0; m < 4096; ++m) {
        // bit i = 1 means terminator (MSB == 0) for Lemire inverted mask!
        LemireMVBEntry e{};
        std::memset(e.shuf, 0x80, 16);
        int pos = 0, val = 0;
        while (pos < 12 && val < 4) {
            int start = pos;
            while (pos < 12 && !((m >> pos) & 1)) ++pos;
            if (pos >= 12) break;
            int len = pos - start + 1;
            if (len > 4) break;
            for (int j = 0; j < len; ++j) e.shuf[val * 4 + j] = static_cast<uint8_t>(start + j);
            ++val;
            ++pos;
            e.adv_bytes = static_cast<uint8_t>(pos);
        }
        e.n_vals = static_cast<uint8_t>(val);
        g_lmvb[m] = e;
    }
}

// Fast SSSE3/AVX2 MaskedVByte (uint32, 1..4B fast path, 5B fallback)
// Note: each 32-bit lane holds 4 7-bit bytes [b0, b1, b2, b3] (with MSB=0 after masking with 0x7F):
//   val = b0 + (b1<<7) + (b2<<14) + (b3<<21)
// With pmaddubsw([1, 128, 1, 128]) -> [b0 + 128*b1, b2 + 128*b3] (16-bit),
// then pmaddwd([1, 16384]) -> b0 + 128*b1 + 16384*b2 + 2097152*b3 (exact 32-bit!).
// THAT is textbook SIMD MaskedVByte — a very strong native baseline!
static size_t masked_vbyte_decode_u32(const uint8_t* src, size_t n, uint32_t* dst) {
    const uint8_t* p = src;
    size_t i = 0;
    const __m128i mask7f = _mm_set1_epi8(0x7F);
    const __m128i mask7f_16 = _mm_set1_epi16(0x007F);
    const __m128i mul_w  = _mm_set1_epi32((16384 << 16) | 1);
    while (i + 4 <= n) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        uint32_t cont = static_cast<uint32_t>(_mm_movemask_epi8(v));
        uint32_t term = (~cont) & 0x0FFFu;
        const auto& e = g_lmvb[term];
        if (__builtin_expect(e.n_vals > 0, 1)) {
            __m128i sh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(e.shuf));
            __m128i s = _mm_and_si128(_mm_shuffle_epi8(v, sh), mask7f);
            __m128i lo = _mm_and_si128(s, mask7f_16);
            __m128i hi = _mm_srli_epi16(s, 8);
            __m128i p16 = _mm_or_si128(lo, _mm_slli_epi16(hi, 7));
            __m128i p32 = _mm_madd_epi16(p16, mul_w);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), p32);
            i += e.n_vals;
            p += e.adv_bytes;
        } else {
            // 5-byte u32 fallback
            uint32_t b = *p++;
            uint32_t x = b & 0x7F;
            uint32_t sh = 7;
            while (b >= 0x80) { b = *p++; x |= (b & 0x7F) << sh; sh += 7; }
            dst[i++] = x;
        }
    }
    while (i < n) {
        uint32_t b = *p++;
        uint32_t x = b & 0x7F;
        uint32_t sh = 7;
        while (b >= 0x80) { b = *p++; x |= (b & 0x7F) << sh; sh += 7; }
        dst[i++] = x;
    }
    return static_cast<size_t>(p - src);
}

// Card I1: Zero-LUT PEXT/PDEP Multi-Varint LEB128 Decoder (exact formula from H1 card!)
static size_t pext_pdep_leb128_decode_u64(const uint8_t* src, size_t n, uint64_t* dst) {
    const uint8_t* p = src;
    size_t i = 0;
    const uint64_t PAYLOAD_MASK = 0x7F7F7F7F7F7F7F7FULL;
    const uint64_t MSB_MASK     = 0x8080808080808080ULL;
    const uint64_t STRIDE7_MSB  = 0x0081020408102040ULL; // bit 6, 13, 20, 27, 34, 41, 48, 55
    while (i + 8 <= n) {
        uint64_t w;
        std::memcpy(&w, p, 8);
        uint64_t msb = _pext_u64(w, MSB_MASK);
        uint64_t term = (~msb) & 0xFFULL;
        if (__builtin_expect(term != 0, 1)) {
            uint64_t payload = _pext_u64(w, PAYLOAD_MASK);
            uint64_t e = _pdep_u64(term, STRIDE7_MSB);
            uint64_t t_prev = _blsi_u64(e);
            uint64_t seg = t_prev ^ (t_prev - 1ULL);
            dst[i++] = _pext_u64(payload, seg);
            e ^= t_prev;
            while (e) {
                uint64_t t_k = _blsi_u64(e);
                seg = (t_k - t_prev) << 1;
                dst[i++] = _pext_u64(payload, seg);
                t_prev = t_k;
                e ^= t_k;
            }
            p += 64 - _lzcnt_u64(term);
        } else {
            // 9-10 byte scalar fallback
            uint64_t b = *p++;
            uint64_t v = b & 0x7F;
            uint32_t sh = 7;
            while (b >= 0x80) { b = *p++; v |= (b & 0x7F) << sh; sh += 7; }
            dst[i++] = v;
        }
    }
    while (i < n) {
        uint64_t b = *p++;
        uint64_t v = b & 0x7F;
        uint32_t sh = 7;
        while (b >= 0x80) { b = *p++; v |= (b & 0x7F) << sh; sh += 7; }
        dst[i++] = v;
    }
    return static_cast<size_t>(p - src);
}

// Note: Also double-check edge case! At the end of stream, the fast loop may decode past n up to n+7?
// We guard `while (i + 8 <= n)` and since each 8-byte chunk has at most 8 1-byte varints, i never exceeds n!

// ============================================================================
// I2: SIMD-BP128, StreamVByte, FastPFOR-like (pos[] + patch pass), Sentinel-Escape AVX2-BP128
// ============================================================================
static inline int bit_width_u32(uint32_t x) {
    return x == 0 ? 0 : (32 - __builtin_clz(x));
}

// Standard 128-element vertical-style (4x32 or 8x16 lanes) AVX2 bitpack helper for b in [0..32]
// Using 16 vectors of 8 uint32s (128 ints total) stored lane-major: word k holds lane l's bit slice.
// Specifically, bitpack128_pack_avx2 packs 128 uint32s into b*16 bytes (4 * b * 4? 128 * b / 8 = 16*b bytes = 4*b __m256i? No, 128*b/256 = b/2 __m256i; simpler: 16 groups of 8 lanes -> b*4 uint32 words per 8-lane chunk -> 16*b bytes total).
// Even cleaner: standard Lemire BP128 lane-parallel packing with 8 AVX2 lanes (16 iterations of 8 = 128 ints),
// word-packed in uint32_t per lane: 32*b bits across 128 = 4*b __m256i words!
static inline size_t avx2_pack_bytes(int b) {
    if (b == 0) return 0;
    if (b == 32) return 128 * 4;
    return static_cast<size_t>((b + 1) >> 1) * 32;
}

static inline void avx2_pack128(const uint32_t* in, int b, uint8_t* out) {
    if (b == 0) return;
    if (b == 32) { std::memcpy(out, in, 128 * 4); return; }
    __m256i* op = reinterpret_cast<__m256i*>(out);
    uint32_t mask = (b == 32) ? 0xFFFFFFFFu : ((1u << b) - 1u);
    __m256i vmask = _mm256_set1_epi32(static_cast<int>(mask));
    // Pack 16 groups of 8 ints -> 16*b/32 = b/2 __m256i? Better: emit 16*b 32-bit words per lane group = 4*b __m256i!
    // Actually: 16 ints per lane (16*8=128 ints). Bit-offset in 32-bit word per lane advances by b each step.
    __m256i acc = _mm256_setzero_si256();
    int in_word = 0;
    for (int g = 0; g < 16; ++g) {
        __m256i v = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + g * 8)), vmask);
        if (in_word == 0) {
            acc = v;
        } else {
            acc = _mm256_or_si256(acc, _mm256_slli_epi32(v, in_word));
        }
        in_word += b;
        if (in_word >= 32) {
            _mm256_storeu_si256(op++, acc);
            in_word -= 32;
            if (in_word > 0) {
                acc = _mm256_srli_epi32(v, b - in_word);
            } else {
                acc = _mm256_setzero_si256();
            }
        }
    }
    if (in_word > 0) _mm256_storeu_si256(op++, acc);
}

static inline void avx2_unpack128(const uint8_t* in, int b, uint32_t* out) {
    if (b == 0) { std::memset(out, 0, 128 * 4); return; }
    if (b == 32) { std::memcpy(out, in, 128 * 4); return; }
    const __m256i* ip = reinterpret_cast<const __m256i*>(in);
    uint32_t mask = (1u << b) - 1u;
    __m256i vmask = _mm256_set1_epi32(static_cast<int>(mask));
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
            if (in_word == 32 && g < 15) {
                cur = _mm256_loadu_si256(ip++);
                in_word = 0;
            }
        }
        v = _mm256_and_si256(v, vmask);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + g * 8), v);
    }
}

// 1. SIMD-BP128 (plain)
static std::vector<uint8_t> bp128_encode(const std::vector<uint32_t>& data) {
    size_t nb = data.size() / 128;
    std::vector<uint8_t> out(nb * 128 * 4 + nb + 64);
    uint8_t* p = out.data();
    for (size_t blk = 0; blk < nb; ++blk) {
        const uint32_t* x = data.data() + blk * 128;
        uint32_t mx = 0;
        for (int i = 0; i < 128; ++i) mx |= x[i];
        int b = bit_width_u32(mx);
        *p++ = static_cast<uint8_t>(b);
        avx2_pack128(x, b, p);
        p += avx2_pack_bytes(b);
    }
    out.resize(static_cast<size_t>(p - out.data()) + 32);
    return out;
}

static size_t bp128_decode(const uint8_t* src, size_t n, uint32_t* dst) {
    size_t nb = n / 128;
    const uint8_t* p = src;
    for (size_t blk = 0; blk < nb; ++blk) {
        int b = *p++;
        avx2_unpack128(p, b, dst + blk * 128);
        p += avx2_pack_bytes(b);
    }
    return static_cast<size_t>(p - src);
}

// 2. StreamVByte (genuine Lemire SSSE3 4-value key byte + pshufb)
struct SVBEntry { uint8_t shuf[16]; uint8_t len; };
static SVBEntry g_svb[256];
static void init_svb() {
    for (int k = 0; k < 256; ++k) {
        SVBEntry e{};
        std::memset(e.shuf, 0x80, 16);
        uint8_t off = 0;
        for (int j = 0; j < 4; ++j) {
            int l = ((k >> (2 * j)) & 3) + 1;
            for (int c = 0; c < l; ++c) e.shuf[j * 4 + c] = off++;
        }
        e.len = off;
        g_svb[k] = e;
    }
}

static std::vector<uint8_t> streamvbyte_encode(const std::vector<uint32_t>& data) {
    size_t n = data.size();
    size_t nkeys = n / 4;
    std::vector<uint8_t> out(4 + nkeys + n * 4 + 32);
    uint8_t* keys = out.data();
    uint8_t* p = out.data() + nkeys;
    for (size_t g = 0; g < nkeys; ++g) {
        uint8_t k = 0;
        for (int j = 0; j < 4; ++j) {
            uint32_t v = data[g * 4 + j];
            int l = (v < (1u << 8)) ? 1 : (v < (1u << 16)) ? 2 : (v < (1u << 24)) ? 3 : 4;
            k |= static_cast<uint8_t>((l - 1) << (2 * j));
            std::memcpy(p, &v, l);
            p += l;
        }
        keys[g] = k;
    }
    out.resize(static_cast<size_t>(p - out.data()) + 32);
    return out;
}

static void streamvbyte_decode(const uint8_t* src, size_t n, uint32_t* dst) {
    size_t nkeys = n / 4;
    const uint8_t* keys = src;
    const uint8_t* p = src + nkeys;
    for (size_t g = 0; g < nkeys; ++g) {
        const auto& e = g_svb[keys[g]];
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        __m128i sh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(e.shuf));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + g * 4), _mm_shuffle_epi8(v, sh));
        p += e.len;
    }
}

// 3. FastPFOR-style (optimal b minimizing total block bits + pos[] + second scatter-patch pass)
static std::vector<uint8_t> fastpfor_encode(const std::vector<uint32_t>& data) {
    size_t nb = data.size() / 128;
    std::vector<uint8_t> out;
    out.reserve(data.size() * 2);
    uint32_t base[128];
    uint8_t pos[128];
    uint32_t exc[128];
    for (size_t blk = 0; blk < nb; ++blk) {
        const uint32_t* x = data.data() + blk * 128;
        int hist[33] = {0};
        for (int i = 0; i < 128; ++i) hist[bit_width_u32(x[i])]++;
        int best_b = 32;
        size_t best_bits = 128 * 32;
        int n_exc = 0;
        for (int b = 32; b >= 0; --b) {
            if (b < 32) n_exc += hist[b + 1];
            // Cost: 128*b + n_exc * (8 + max_exc_bits) -> compute exact max_exc_bits
            uint32_t hi_max = 0;
            uint32_t limit = (b == 32) ? 0xFFFFFFFFu : ((b == 0) ? 0u : ((1u << b) - 1u));
            int c = 0;
            if (b < 32) {
                for (int i = 0; i < 128; ++i) {
                    if (x[i] > limit) { hi_max |= (x[i] >> b); ++c; }
                }
            }
            int eb = bit_width_u32(hi_max);
            size_t cost = 16 + avx2_pack_bytes(b) * 8 + (c > 0 ? (8 + static_cast<size_t>(c) * (8 + eb)) : 0);
            if (cost < best_bits) { best_bits = cost; best_b = b; }
        }
        uint32_t mask = (best_b == 32) ? 0xFFFFFFFFu : ((best_b == 0) ? 0u : ((1u << best_b) - 1u));
        int ne = 0;
        uint32_t hi_max = 0;
        for (int i = 0; i < 128; ++i) {
            base[i] = x[i] & mask;
            if (best_b < 32 && x[i] > mask) {
                pos[ne] = static_cast<uint8_t>(i);
                exc[ne] = x[i] >> best_b;
                hi_max |= exc[ne];
                ++ne;
            }
        }
        int eb = bit_width_u32(hi_max);
        out.push_back(static_cast<uint8_t>(best_b));
        out.push_back(static_cast<uint8_t>(ne));
        size_t cur = out.size();
        out.resize(cur + avx2_pack_bytes(best_b));
        avx2_pack128(base, best_b, out.data() + cur);
        if (ne > 0) {
            out.push_back(static_cast<uint8_t>(eb));
            size_t pcur = out.size();
            out.resize(pcur + ne);
            std::memcpy(out.data() + pcur, pos, ne);
            // Byte-aligned fast exception packing (eb rounded to 8/16/32 bits or bitpacked)
            int ebytes = (eb <= 8) ? 1 : (eb <= 16 ? 2 : 4);
            size_t ecur = out.size();
            out.resize(ecur + ne * ebytes);
            uint8_t* ep = out.data() + ecur;
            for (int k = 0; k < ne; ++k) {
                if (ebytes == 1) ep[k] = static_cast<uint8_t>(exc[k]);
                else if (ebytes == 2) { uint16_t v = static_cast<uint16_t>(exc[k]); std::memcpy(ep + 2 * k, &v, 2); }
                else { std::memcpy(ep + 4 * k, &exc[k], 4); }
            }
        }
    }
    out.resize(out.size() + 32, 0);
    return out;
}

static void fastpfor_decode(const uint8_t* src, size_t n, uint32_t* dst) {
    size_t nb = n / 128;
    const uint8_t* p = src;
    for (size_t blk = 0; blk < nb; ++blk) {
        int b = *p++;
        int ne = *p++;
        uint32_t* out = dst + blk * 128;
        avx2_unpack128(p, b, out);
        p += avx2_pack_bytes(b);
        if (ne > 0) {
            int eb = *p++;
            const uint8_t* pos = p;
            p += ne;
            if (eb <= 8) {
                for (int k = 0; k < ne; ++k) out[pos[k]] |= static_cast<uint32_t>(p[k]) << b;
                p += ne;
            } else if (eb <= 16) {
                for (int k = 0; k < ne; ++k) {
                    uint16_t v; std::memcpy(&v, p + 2 * k, 2);
                    out[pos[k]] |= static_cast<uint32_t>(v) << b;
                }
                p += 2 * ne;
            } else {
                for (int k = 0; k < ne; ++k) {
                    uint32_t v; std::memcpy(&v, p + 4 * k, 4);
                    out[pos[k]] |= v << b;
                }
                p += 4 * ne;
            }
        }
    }
}

// 4. Card I2: Sentinel-Escape AVX2-BP128 (zero pos[], single-pass decode!)
static std::vector<uint8_t> sentinel_bp128_encode(const std::vector<uint32_t>& data) {
    size_t nb = data.size() / 128;
    std::vector<uint8_t> out;
    out.reserve(data.size() * 2);
    uint32_t base[128];
    uint32_t exc[128];
    for (size_t blk = 0; blk < nb; ++blk) {
        const uint32_t* x = data.data() + blk * 128;
        uint32_t mx = 0;
        for (int i = 0; i < 128; ++i) mx |= x[i];
        int max_b = bit_width_u32(mx);
        int best_b = max_b;
        size_t best_cost = 8 + static_cast<size_t>(128) * max_b;
        if (max_b == 0) {
            out.push_back(0);
            continue;
        }
        // Try b in [1..31] using sentinel s = (1u<<b)-1; also allow b=32 (no sentinel)
        for (int b = 1; b <= 31 && b < max_b; ++b) {
            uint32_t s = (1u << b) - 1u;
            int ne = 0;
            uint32_t rmax = 0;
            for (int i = 0; i < 128; ++i) {
                if (x[i] >= s) { rmax |= (x[i] - s); ++ne; }
            }
            int eb = bit_width_u32(rmax);
            int ebits = (eb <= 8) ? 8 : (eb <= 16 ? 16 : 32);
            size_t cost = 8 + static_cast<size_t>(128) * b + (ne > 0 ? (8 + static_cast<size_t>(ne) * ebits) : 0);
            if (cost < best_cost) { best_cost = cost; best_b = b; }
        }
        if (best_b == 32) {
            out.push_back(32);
            size_t cur = out.size();
            out.resize(cur + 128 * 4);
            std::memcpy(out.data() + cur, x, 128 * 4);
            continue;
        }
        uint32_t s = (1u << best_b) - 1u;
        int ne = 0;
        uint32_t rmax = 0;
        for (int i = 0; i < 128; ++i) {
            if (x[i] >= s) {
                base[i] = s;
                exc[ne] = x[i] - s;
                rmax |= exc[ne];
                ++ne;
            } else {
                base[i] = x[i];
            }
        }
        int eb = bit_width_u32(rmax);
        int ebytes = (eb <= 8) ? 1 : (eb <= 16 ? 2 : 4);
        // Header: byte b | (flag<<6) where flag=0 means no exceptions, 1=1B, 2=2B, 3=4B
        uint8_t flag = (ne == 0) ? 0 : (ebytes == 1 ? 1 : (ebytes == 2 ? 2 : 3));
        out.push_back(static_cast<uint8_t>(best_b | (flag << 6)));
        size_t cur = out.size();
        out.resize(cur + avx2_pack_bytes(best_b));
        avx2_pack128(base, best_b, out.data() + cur);
        if (ne > 0) {
            size_t ecur = out.size();
            out.resize(ecur + ne * ebytes);
            uint8_t* ep = out.data() + ecur;
            for (int k = 0; k < ne; ++k) {
                if (ebytes == 1) ep[k] = static_cast<uint8_t>(exc[k]);
                else if (ebytes == 2) { uint16_t v = static_cast<uint16_t>(exc[k]); std::memcpy(ep + 2 * k, &v, 2); }
                else std::memcpy(ep + 4 * k, &exc[k], 4);
            }
        }
    }
    out.resize(out.size() + 32, 0);
    return out;
}

template <int EBYTES>
static inline void sentinel_unpack_block(const uint8_t* in, int b, const uint8_t*& exc_p, uint32_t* out) {
    const __m256i* ip = reinterpret_cast<const __m256i*>(in);
    uint32_t s = (1u << b) - 1u;
    __m256i vmask = _mm256_set1_epi32(static_cast<int>(s));
    __m256i cur = _mm256_loadu_si256(ip++);
    int in_word = 0;
    alignas(32) uint32_t tmp[8];
    for (int g = 0; g < 16; ++g) {
        __m256i v = _mm256_srli_epi32(cur, in_word);
        if (in_word + b > 32) {
            __m256i nxt = _mm256_loadu_si256(ip++);
            v = _mm256_or_si256(v, _mm256_slli_epi32(nxt, 32 - in_word));
            cur = nxt;
            in_word = in_word + b - 32;
        } else {
            in_word += b;
            if (in_word == 32 && g < 15) {
                cur = _mm256_loadu_si256(ip++);
                in_word = 0;
            }
        }
        v = _mm256_and_si256(v, vmask);
        if constexpr (EBYTES == 0) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + g * 8), v);
        } else {
            int m = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, vmask)));
            if (__builtin_expect(m == 0, 1)) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + g * 8), v);
            } else {
                _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), v);
                while (m) {
                    int idx = __builtin_ctz(m);
                    m &= m - 1;
                    uint32_t r;
                    if constexpr (EBYTES == 1) { r = *exc_p++; }
                    else if constexpr (EBYTES == 2) { uint16_t r16; std::memcpy(&r16, exc_p, 2); exc_p += 2; r = r16; }
                    else { std::memcpy(&r, exc_p, 4); exc_p += 4; }
                    tmp[idx] = s + r;
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + g * 8), _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp)));
            }
        }
    }
}

static void sentinel_bp128_decode(const uint8_t* src, size_t n, uint32_t* dst) {
    size_t nb = n / 128;
    const uint8_t* p = src;
    for (size_t blk = 0; blk < nb; ++blk) {
        uint8_t h = *p++;
        int b = h & 0x3F;
        int flag = h >> 6;
        uint32_t* out = dst + blk * 128;
        if (b == 0) {
            std::memset(out, 0, 128 * 4);
        } else if (b == 32) {
            std::memcpy(out, p, 128 * 4);
            p += 128 * 4;
        } else {
            const uint8_t* data_p = p;
            const uint8_t* exc_p = p + avx2_pack_bytes(b);
            if (flag == 0) {
                sentinel_unpack_block<0>(data_p, b, exc_p, out);
                p = exc_p;
            } else if (flag == 1) {
                sentinel_unpack_block<1>(data_p, b, exc_p, out);
                p = exc_p;
            } else if (flag == 2) {
                sentinel_unpack_block<2>(data_p, b, exc_p, out);
                p = exc_p;
            } else {
                sentinel_unpack_block<4>(data_p, b, exc_p, out);
                p = exc_p;
            }
        }
    }
}

// ============================================================================
// I3: Chimp128, ByteStreamSplit + LZ4-fast, Card I3 Rare-Bit-Fault PEXT/PDEP
// ============================================================================

// Genuine LZ4-block compressor & fast decompressor (spec-compliant hash-table LZ4!)
static size_t lz4_compress_fast(const uint8_t* src, size_t src_len, uint8_t* dst) {
    constexpr int HASH_LOG = 14;
    constexpr int HASH_SZ = 1 << HASH_LOG;
    std::array<uint32_t, HASH_SZ> htab{};
    htab.fill(0xFFFFFFFFu);

    auto hash4 = [](uint32_t v) -> uint32_t { return (v * 2654435761u) >> (32 - HASH_LOG); };
    uint8_t* op = dst;
    size_t pos = 0, anchor = 0;
    const size_t limit = src_len >= 12 ? src_len - 12 : 0;

    while (pos < limit) {
        uint32_t v; std::memcpy(&v, src + pos, 4);
        uint32_t h = hash4(v);
        uint32_t ref = htab[h];
        htab[h] = static_cast<uint32_t>(pos);
        uint32_t rv = 0;
        if (ref != 0xFFFFFFFFu && pos - ref <= 65535) {
            std::memcpy(&rv, src + ref, 4);
        } else {
            ++pos; continue;
        }
        if (rv != v) { ++pos; continue; }

        // Match found! Extend length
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
    // Last literals
    size_t lit_len = src_len - anchor;
    uint8_t* tok = op++;
    size_t lcode = lit_len >= 15 ? 15 : lit_len;
    *tok = static_cast<uint8_t>(lcode << 4);
    if (lit_len >= 15) {
        size_t rem = lit_len - 15;
        while (rem >= 255) { *op++ = 255; rem -= 255; }
        *op++ = static_cast<uint8_t>(rem);
    }
    if (lit_len > 0) { std::memcpy(op, src + anchor, lit_len); op += lit_len; }
    return static_cast<size_t>(op - dst);
}

static size_t lz4_decompress_fast(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap) {
    const uint8_t* ip = src;
    const uint8_t* iend = src + src_len;
    uint8_t* op = dst;
    uint8_t* oend = dst + dst_cap;
    while (ip < iend) {
        uint8_t tok = *ip++;
        size_t llit = tok >> 4;
        if (llit == 15) {
            uint8_t b;
            do { b = *ip++; llit += b; } while (b == 255);
        }
        if (ip + llit >= iend) {
            std::memcpy(op, ip, llit);
            op += llit;
            break;
        }
        std::memcpy(op, ip, llit);
        ip += llit; op += llit;
        uint16_t off; std::memcpy(&off, ip, 2); ip += 2;
        size_t mlen = (tok & 0x0F) + 4;
        if ((tok & 0x0F) == 15) {
            uint8_t b;
            do { b = *ip++; mlen += b; } while (b == 255);
        }
        uint8_t* match = op - off;
        if (off >= 8) {
            for (size_t k = 0; k < mlen; k += 8) std::memcpy(op + k, match + k, 8);
            op += mlen;
        } else {
            for (size_t k = 0; k < mlen; ++k) *op++ = *match++;
        }
    }
    return static_cast<size_t>(op - dst);
}

// ByteStreamSplit + LZ4-fast (block-based 256KB chunks for L2 friendliness)
static std::vector<uint8_t> bss_lz4_encode(const std::vector<float>& vals) {
    const size_t n = vals.size();
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(vals.data());
    std::vector<uint8_t> split(n * 4);
    for (size_t i = 0; i < n; ++i) {
        split[i]         = raw[4 * i + 0];
        split[n + i]     = raw[4 * i + 1];
        split[2 * n + i] = raw[4 * i + 2];
        split[3 * n + i] = raw[4 * i + 3];
    }
    std::vector<uint8_t> comp(split.size() + split.size() / 200 + 64);
    size_t clen = lz4_compress_fast(split.data(), split.size(), comp.data());
    comp.resize(clen + 32);
    return comp;
}

static void bss_lz4_decode(const uint8_t* comp, size_t clen, size_t n, uint8_t* scratch, float* out) {
    lz4_decompress_fast(comp, clen, scratch, n * 4 + 64);
    uint8_t* dst = reinterpret_cast<uint8_t*>(out);
    const uint8_t* s0 = scratch;
    const uint8_t* s1 = scratch + n;
    const uint8_t* s2 = scratch + 2 * n;
    const uint8_t* s3 = scratch + 3 * n;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i));
        __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i));
        __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s2 + i));
        __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s3 + i));
        __m128i l0 = _mm_unpacklo_epi8(b0, b1);
        __m128i l1 = _mm_unpacklo_epi8(b2, b3);
        __m128i h0 = _mm_unpackhi_epi8(b0, b1);
        __m128i h1 = _mm_unpackhi_epi8(b2, b3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4 * i + 0),  _mm_unpacklo_epi16(l0, l1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4 * i + 16), _mm_unpackhi_epi16(l0, l1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4 * i + 32), _mm_unpacklo_epi16(h0, h1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4 * i + 48), _mm_unpackhi_epi16(h0, h1));
    }
    for (; i < n; ++i) {
        dst[4 * i + 0] = s0[i]; dst[4 * i + 1] = s1[i];
        dst[4 * i + 2] = s2[i]; dst[4 * i + 3] = s3[i];
    }
}

// Chimp128 (Liakos et al., VLDB 2022) for 32-bit float bit patterns
struct BitWriter {
    std::vector<uint64_t> buf;
    uint64_t cur = 0;
    int bits = 0;
    void write(uint64_t v, int n) {
        if (n == 0) return;
        v &= (n == 64 ? ~0ULL : ((1ULL << n) - 1ULL));
        cur |= (v << bits);
        bits += n;
        if (bits >= 64) {
            buf.push_back(cur);
            int rem = bits - 64;
            cur = (rem > 0) ? (v >> (n - rem)) : 0;
            bits = rem;
        }
    }
    void flush() { if (bits > 0) buf.push_back(cur); buf.push_back(0); buf.push_back(0); }
};

struct BitReader {
    const uint64_t* buf;
    size_t idx = 0;
    uint64_t cur;
    int bits = 0;
    explicit BitReader(const uint64_t* b) : buf(b), cur(b[0]) {}
    uint64_t read(int n) {
        if (n == 0) return 0;
        uint64_t mask = (n == 64 ? ~0ULL : ((1ULL << n) - 1ULL));
        if (bits + n <= 64) {
            uint64_t v = (cur >> bits) & mask;
            bits += n;
            if (bits == 64) { bits = 0; cur = buf[++idx]; }
            return v;
        }
        int lo = 64 - bits;
        uint64_t v = cur >> bits;
        cur = buf[++idx];
        v |= (cur & ((1ULL << (n - lo)) - 1ULL)) << lo;
        bits = n - lo;
        return v;
    }
};

// Simple Chimp128 for float32 (exact bit-for-bit, 128-slot ring buffer, 14-bit LSB hash)
static std::vector<uint64_t> chimp128_encode(const std::vector<float>& vals) {
    BitWriter bw;
    size_t n = vals.size();
    uint32_t ring[128] = {};
    int hidx[16384];
    std::memset(hidx, -1, sizeof(hidx));
    uint32_t first; std::memcpy(&first, &vals[0], 4);
    bw.write(first, 32);
    ring[0] = first;
    hidx[first & 0x3FFF] = 0;
    int stored_lead = 64;
    static constexpr uint8_t LEAD_ROUND[33] = {
        0,0,0,0,0,0,0,0, 8,8,8,8, 12,12,12,12, 16,16, 18,18, 20,20, 22,22,
        24,24,24,24,24,24,24,24, 24
    };
    static constexpr uint8_t LEAD_CODE[25] = {
        0,0,0,0,0,0,0,0, 1,0,0,0, 2,0,0,0, 3,0, 4,0, 5,0, 6,0, 7
    };
    for (size_t i = 1; i < n; ++i) {
        uint32_t v; std::memcpy(&v, &vals[i], 4);
        int key = static_cast<int>(v & 0x3FFF);
        int cand = hidx[key];
        int ref_idx = static_cast<int>((i - 1) & 127);
        uint32_t x = v ^ ring[ref_idx];
        int trail = x ? __builtin_ctz(x) : 32;
        bool use_ring = false;
        if (cand >= 0 && static_cast<int>(i) - cand <= 128) {
            uint32_t cx = v ^ ring[cand & 127];
            int ctrail = cx ? __builtin_ctz(cx) : 32;
            if (ctrail > 13) { x = cx; trail = ctrail; ref_idx = cand & 127; use_ring = true; }
        }
        int lead = x ? LEAD_ROUND[__builtin_clz(x)] : 32;
        if (x == 0) {
            bw.write(0, 2);
            if (use_ring) { bw.write(1, 1); bw.write(ref_idx, 7); }
            else bw.write(0, 1);
        } else if (trail > 13 && use_ring) {
            bw.write(1, 2); // flag 01: ring match with trailing zeros
            bw.write(ref_idx, 7);
            bw.write(LEAD_CODE[std::min(lead, 24)], 3);
            int sig = 32 - lead - trail;
            bw.write(sig, 5); // sig in 1..18 -> store sig
            bw.write(x >> trail, sig);
            stored_lead = lead;
        } else if (lead == stored_lead) {
            bw.write(2, 2); // flag 10: same lead
            bw.write(x, 32 - lead);
        } else {
            bw.write(3, 2); // flag 11: new lead
            bw.write(LEAD_CODE[std::min(lead, 24)], 3);
            bw.write(x, 32 - lead);
            stored_lead = lead;
        }
        ring[i & 127] = v;
        hidx[key] = static_cast<int>(i);
    }
    bw.flush();
    return bw.buf;
}

static void chimp128_decode(const uint64_t* buf, size_t n, float* out) {
    static constexpr int CODE_LEAD[8] = {0, 8, 12, 16, 18, 20, 22, 24};
    BitReader br(buf);
    uint32_t ring[128] = {};
    uint32_t first = static_cast<uint32_t>(br.read(32));
    ring[0] = first;
    std::memcpy(out, &first, 4);
    int stored_lead = 0;
    for (size_t i = 1; i < n; ++i) {
        uint64_t fl = br.read(2);
        uint32_t v;
        if (fl == 0) {
            uint64_t ur = br.read(1);
            int ridx = ur ? static_cast<int>(br.read(7)) : static_cast<int>((i - 1) & 127);
            v = ring[ridx];
        } else if (fl == 1) {
            int ridx = static_cast<int>(br.read(7));
            int lead = CODE_LEAD[br.read(3)];
            int sig = static_cast<int>(br.read(5));
            int trail = 32 - lead - sig;
            uint32_t x = static_cast<uint32_t>(br.read(sig)) << trail;
            v = ring[ridx] ^ x;
            stored_lead = lead;
        } else if (fl == 2) {
            uint32_t x = static_cast<uint32_t>(br.read(32 - stored_lead));
            v = ring[(i - 1) & 127] ^ x;
        } else {
            int lead = CODE_LEAD[br.read(3)];
            uint32_t x = static_cast<uint32_t>(br.read(32 - lead));
            v = ring[(i - 1) & 127] ^ x;
            stored_lead = lead;
        }
        ring[i & 127] = v;
        std::memcpy(out + i, &v, 4);
    }
}

// Card I3: Rare-Bit-Fault PEXT/PDEP Float32 Packing (128-float blocks)
static std::vector<uint8_t> rbf_pext_encode(const std::vector<float>& vals, int T = 4) {
    size_t n = vals.size();
    size_t nb = n / 128;
    const uint32_t* raw = reinterpret_cast<const uint32_t*>(vals.data());
    std::vector<uint8_t> out;
    out.reserve(n * 4);
    uint32_t packed[128];
    for (size_t blk = 0; blk < nb; ++blk) {
        const uint32_t* x = raw + blk * 128;
        int cnt[32] = {0};
        for (int i = 0; i < 128; ++i) {
            uint32_t v = x[i];
            for (int k = 0; k < 32; ++k) cnt[k] += (v >> k) & 1u;
        }
        uint32_t a = 0, R = 0, mp = 0;
        for (int k = 0; k < 32; ++k) {
            if (cnt[k] > 64) a |= (1u << k);
            int f = std::min(cnt[k], 128 - cnt[k]);
            if (f == 0) continue;
            else if (f <= T) R |= (1u << k);
            else mp |= (1u << k);
        }
        int b = __builtin_popcount(mp);
        uint32_t r_cnt = 0;
        uint8_t p_idx[128];
        uint32_t p_val[128];
        for (int i = 0; i < 128; ++i) {
            uint32_t d = x[i] ^ a;
            packed[i] = _pext_u32(d, mp);
            uint32_t rv = d & R;
            if (rv) {
                p_idx[r_cnt] = static_cast<uint8_t>(i);
                p_val[r_cnt] = _pext_u32(rv, R);
                ++r_cnt;
            }
        }
        int rbits = __builtin_popcount(R);
        int rbytes = (rbits + 7) / 8;
        // Header: a(4), mp(4), R(4), r_cnt(1) = 13 bytes
        size_t cur = out.size();
        out.resize(cur + 13);
        std::memcpy(out.data() + cur, &a, 4);
        std::memcpy(out.data() + cur + 4, &mp, 4);
        std::memcpy(out.data() + cur + 8, &R, 4);
        out[cur + 12] = static_cast<uint8_t>(r_cnt);
        // Pack 128 b-bit values using avx2_pack128!
        cur = out.size();
        out.resize(cur + avx2_pack_bytes(b));
        avx2_pack128(packed, b, out.data() + cur);
        if (r_cnt > 0) {
            cur = out.size();
            out.resize(cur + r_cnt * (1 + rbytes));
            uint8_t* ep = out.data() + cur;
            std::memcpy(ep, p_idx, r_cnt);
            ep += r_cnt;
            for (uint32_t k = 0; k < r_cnt; ++k) {
                std::memcpy(ep + k * rbytes, &p_val[k], rbytes);
            }
        }
    }
    out.resize(out.size() + 32, 0);
    return out;
}

static void rbf_pext_decode(const uint8_t* src, size_t n, float* out_f) {
    size_t nb = n / 128;
    const uint8_t* p = src;
    uint32_t* out = reinterpret_cast<uint32_t*>(out_f);
    alignas(32) uint32_t tmp[128];
    for (size_t blk = 0; blk < nb; ++blk) {
        uint32_t a, mp, R;
        std::memcpy(&a, p, 4);
        std::memcpy(&mp, p + 4, 4);
        std::memcpy(&R, p + 8, 4);
        uint32_t r_cnt = p[12];
        p += 13;
        int b = __builtin_popcount(mp);
        avx2_unpack128(p, b, tmp);
        p += avx2_pack_bytes(b);
        uint32_t* dst = out + blk * 128;
        if (b == 0) {
            for (int i = 0; i < 128; ++i) dst[i] = a;
        } else {
            for (int i = 0; i < 128; ++i) dst[i] = a ^ _pdep_u32(tmp[i], mp);
        }
        if (r_cnt > 0) {
            int rbytes = (__builtin_popcount(R) + 7) / 8;
            const uint8_t* idxs = p;
            p += r_cnt;
            for (uint32_t k = 0; k < r_cnt; ++k) {
                uint32_t rv = 0;
                std::memcpy(&rv, p + k * rbytes, rbytes);
                dst[idxs[k]] ^= _pdep_u32(rv, R);
            }
            p += r_cnt * rbytes;
        }
    }
}

int main() {
    init_lmvb();
    init_svb();
    const size_t N = 1000000;
    const size_t N128 = (N / 128) * 128;

    auto vault_u32 = load_vault_deltas(N);
    auto vault_u64 = std::vector<uint64_t>(vault_u32.begin(), vault_u32.end());
    auto zipf_u64  = make_zipf_u64_mixed(N, 424242);
    std::vector<uint32_t> zipf_u32_clamped(N);
    for (size_t i = 0; i < N; ++i) zipf_u32_clamped[i] = static_cast<uint32_t>(zipf_u64[i] & 0xFFFFFFFFULL);

    // Raw-bit deltas of data.npz for I2
    auto f32_npz = load_f32_file(R"(C:\Users\Het\.gemini\antigravity\brain\29bb15b6-6a37-4a2b-aee3-a914becf991b\scratch\train_2m.f32)", 2000000);
    std::vector<uint32_t> npz_u32(N128);
    uint32_t prev = 0;
    for (size_t i = 0; i < N128; ++i) {
        uint32_t cur; std::memcpy(&cur, &f32_npz[i], 4);
        npz_u32[i] = cur ^ prev;
        prev = cur;
    }

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== I1: Zero-LUT PEXT/PDEP Multi-Varint LEB128 Decoder ===\n";
    auto run_i1 = [&](const std::string& label, const std::vector<uint64_t>& vals, bool also_mvb32) {
        auto enc = leb128_encode_u64(vals);
        size_t enc_bytes = enc.size() - 32;
        double gb_out = (vals.size() * 8.0) / 1e9;
        double gb_in  = enc_bytes / 1e9;

        std::vector<uint64_t> o1(vals.size()), o2(vals.size());
        leb128_decode_unrolled_u64(enc.data(), vals.size(), o1.data());
        pext_pdep_leb128_decode_u64(enc.data(), vals.size(), o2.data());
        int err_u = std::memcmp(vals.data(), o1.data(), vals.size() * 8);
        int err_p = std::memcmp(vals.data(), o2.data(), vals.size() * 8);

        double t_unr = bench_median_s([&]() { leb128_decode_unrolled_u64(enc.data(), vals.size(), o1.data()); });
        double t_px  = bench_median_s([&]() { pext_pdep_leb128_decode_u64(enc.data(), vals.size(), o2.data()); });

        std::cout << "  " << label << " | bytes=" << enc_bytes << " (" << (8.0 * enc_bytes / vals.size()) << " b/v)"
                  << " | unrolled=" << (gb_out / t_unr) << " GB/s_out (" << (gb_in / t_unr) << " GB/s_in, err=" << err_u << ")"
                  << " | pext_pdep=" << (gb_out / t_px) << " GB/s_out (" << (gb_in / t_px) << " GB/s_in, err=" << err_p << ")"
                  << " | vs_unr=" << (t_unr / t_px) << "x";

        double t_mvb = 0.0;
        int err_mvb = 0;
        if (also_mvb32) {
            std::vector<uint32_t> v32(vals.size()), om(vals.size());
            for (size_t i = 0; i < vals.size(); ++i) v32[i] = static_cast<uint32_t>(vals[i]);
            masked_vbyte_decode_u32(enc.data(), vals.size(), om.data());
            err_mvb = std::memcmp(v32.data(), om.data(), vals.size() * 4);
            t_mvb = bench_median_s([&]() { masked_vbyte_decode_u32(enc.data(), vals.size(), om.data()); });
            double gb_mvb_in = enc_bytes / 1e9;
            std::cout << " | mvb32=" << ((vals.size() * 4.0 / 1e9) / t_mvb) << " GB/s_out ("
                      << (gb_mvb_in / t_mvb) << " GB/s_in, err=" << err_mvb << ")"
                      << " | px_in/mvb_in=" << (t_mvb / t_px) << "x";
        }
        std::cout << "\n";
        return std::array<double, 5>{gb_in / t_unr, gb_in / t_px, t_unr / t_px, also_mvb32 ? (gb_in / t_mvb) : 0.0, (double)(err_u || err_p || err_mvb)};
    };
    auto i1_vault = run_i1("vault_offsets_1M", vault_u64, true);
    auto i1_zipf  = run_i1("zipf_mixed_1..8B", zipf_u64, false);

    // Also run MVB32 on Zipf u32
    {
        std::vector<uint64_t> z32_64(zipf_u32_clamped.begin(), zipf_u32_clamped.end());
        auto i1_z32 = run_i1("zipf_u32_1..5B  ", z32_64, true);
        (void)i1_z32;
    }

    std::cout << "\n=== I2: Sentinel-Escape AVX2-BP128 ===\n";
    auto run_i2 = [&](const std::string& label, const std::vector<uint32_t>& raw) {
        std::vector<uint32_t> data(raw.begin(), raw.begin() + N128);
        auto e_bp  = bp128_encode(data);
        auto e_svb = streamvbyte_encode(data);
        auto e_fp  = fastpfor_encode(data);
        auto e_sen = sentinel_bp128_encode(data);

        std::vector<uint32_t> o_bp(N128), o_svb(N128), o_fp(N128), o_sen(N128);
        bp128_decode(e_bp.data(), N128, o_bp.data());
        streamvbyte_decode(e_svb.data(), N128, o_svb.data());
        fastpfor_decode(e_fp.data(), N128, o_fp.data());
        sentinel_bp128_decode(e_sen.data(), N128, o_sen.data());

        int err_bp  = std::memcmp(data.data(), o_bp.data(), N128 * 4);
        int err_svb = std::memcmp(data.data(), o_svb.data(), N128 * 4);
        int err_fp  = std::memcmp(data.data(), o_fp.data(), N128 * 4);
        int err_sen = std::memcmp(data.data(), o_sen.data(), N128 * 4);

        double gb = (N128 * 4.0) / 1e9;
        double t_bp  = bench_median_s([&]() { bp128_decode(e_bp.data(), N128, o_bp.data()); });
        double t_svb = bench_median_s([&]() { streamvbyte_decode(e_svb.data(), N128, o_svb.data()); });
        double t_fp  = bench_median_s([&]() { fastpfor_decode(e_fp.data(), N128, o_fp.data()); });
        double t_sen = bench_median_s([&]() { sentinel_bp128_decode(e_sen.data(), N128, o_sen.data()); });

        auto bpi = [&](const std::vector<uint8_t>& v) { return (v.size() - 32) * 8.0 / N128; };
        std::cout << "  " << label << "\n"
                  << "    BP128   : " << bpi(e_bp)  << " b/i | " << (gb / t_bp)  << " GB/s | err=" << err_bp  << "\n"
                  << "    SVB     : " << bpi(e_svb) << " b/i | " << (gb / t_svb) << " GB/s | err=" << err_svb << "\n"
                  << "    FastPFOR: " << bpi(e_fp)  << " b/i | " << (gb / t_fp)  << " GB/s | err=" << err_fp  << "\n"
                  << "    Sentinel: " << bpi(e_sen) << " b/i | " << (gb / t_sen) << " GB/s | err=" << err_sen
                  << " | vs_FP_spd=" << (t_fp / t_sen) << "x | vs_FP_bits=" << ((bpi(e_sen) - bpi(e_fp)) / bpi(e_fp) * 100.0) << "%\n";
        return std::array<double, 8>{bpi(e_bp), gb/t_bp, bpi(e_svb), gb/t_svb, bpi(e_fp), gb/t_fp, bpi(e_sen), gb/t_sen};
    };
    auto i2_vault = run_i2("vault_offsets_1M", vault_u32);
    auto i2_npz   = run_i2("data_npz_xor_deltas", npz_u32);
    // Also skewed synthetic 2% outliers (card mentions 1-3% outliers)
    std::vector<uint32_t> skew(N128);
    {
        std::mt19937 rng(777);
        for (size_t i = 0; i < N128; ++i) {
            skew[i] = (rng() % 100 < 2) ? ((rng() % (1u << 24)) + 1000) : (rng() % 64);
        }
    }
    auto i2_skew = run_i2("skew_2pct_outliers", skew);

    std::cout << "\n=== I3: Rare-Bit-Fault PEXT/PDEP Float32 Packing ===\n";
    auto run_i3 = [&](const std::string& label, const std::vector<float>& raw_f) {
        size_t n = (raw_f.size() / 128) * 128;
        std::vector<float> data(raw_f.begin(), raw_f.begin() + n);
        auto e_ch = chimp128_encode(data);
        auto e_bl = bss_lz4_encode(data);
        auto e_rb = rbf_pext_encode(data, 4);

        std::vector<float> o_ch(n), o_bl(n), o_rb(n);
        std::vector<uint8_t> scratch(n * 4 + 128);
        size_t bl_clen = e_bl.size() - 32;

        chimp128_decode(e_ch.data(), n, o_ch.data());
        bss_lz4_decode(e_bl.data(), bl_clen, n, scratch.data(), o_bl.data());
        rbf_pext_decode(e_rb.data(), n, o_rb.data());

        int err_ch = std::memcmp(data.data(), o_ch.data(), n * 4);
        int err_bl = std::memcmp(data.data(), o_bl.data(), n * 4);
        int err_rb = std::memcmp(data.data(), o_rb.data(), n * 4);

        double gb = (n * 4.0) / 1e9;
        double t_ch = bench_median_s([&]() { chimp128_decode(e_ch.data(), n, o_ch.data()); }, 2, 5);
        double t_bl = bench_median_s([&]() { bss_lz4_decode(e_bl.data(), bl_clen, n, scratch.data(), o_bl.data()); }, 3, 9);
        double t_rb = bench_median_s([&]() { rbf_pext_decode(e_rb.data(), n, o_rb.data()); }, 3, 9);

        double b_ch = (e_ch.size() - 2) * 64.0 / n;
        double b_bl = bl_clen * 8.0 / n;
        double b_rb = (e_rb.size() - 32) * 8.0 / n;

        std::cout << "  " << label << " (n=" << n << ")\n"
                  << "    Chimp128   : " << b_ch << " b/f | " << (gb / t_ch) << " GB/s | err=" << err_ch << "\n"
                  << "    BSS+LZ4    : " << b_bl << " b/f | " << (gb / t_bl) << " GB/s | err=" << err_bl << "\n"
                  << "    RBF-PEXT(4): " << b_rb << " b/f | " << (gb / t_rb) << " GB/s | err=" << err_rb
                  << " | vs_Chimp=" << (t_ch / t_rb) << "x | vs_BSS+LZ4=" << (t_bl / t_rb) << "x\n";
    };
    auto tele_f32 = make_fp16_telemetry(2000000, 123456);
    run_i3("data_npz_train_2M", f32_npz);
    run_i3("fp16_telemetry_2M", tele_f32);

    (void)i1_vault; (void)i1_zipf; (void)i2_vault; (void)i2_npz; (void)i2_skew;
    return 0;
}
