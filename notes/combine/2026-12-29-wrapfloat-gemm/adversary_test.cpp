// adversary_test.cpp
// Constructs an exact worst-case coherent-rounding adversary for IEEE-754 FP64 FMA
// where EVERY single FMA step rounds strictly UP by (0.5 ULP - 1), proving the exact
// O(K^2) break point of WrapFloat-32 on int32 and validating K-chunked certification!

#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using cblas_dgemm_fn = void (*)(int, int, int, int, int, int,
                                double, const double*, int, const double*, int,
                                double, double*, int);
using set_threads_fn = void (*)(int);

static inline __int128 double_to_int128_round(double x) {
    x = std::rint(x);
    if (x == 0.0) return 0;
    uint64_t bits; std::memcpy(&bits, &x, sizeof(bits));
    bool neg = (bits >> 63) != 0;
    int exp = (int)((bits >> 52) & 0x7FF) - 1023;
    uint64_t mant = (bits & ((1ULL << 52) - 1)) | (1ULL << 52);
    __uint128_t mag = (exp < 52) ? (mant >> (52 - exp)) : ((__uint128_t)mant << (exp - 52));
    return neg ? -(__int128)mag : (__int128)mag;
}

static inline int double_exp(double x) {
    if (x == 0.0) return -1023;
    uint64_t bits; std::memcpy(&bits, &x, sizeof(bits));
    return (int)((bits >> 52) & 0x7FF) - 1023;
}

int main() {
    std::string dll_path =
        "C:\\Users\\Het\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\scipy.libs\\libscipy_openblas-48c358d105077551cc9cc3ba79387ed5.dll";
    HMODULE h = LoadLibraryA(dll_path.c_str());
    auto dgemm = reinterpret_cast<cblas_dgemm_fn>(reinterpret_cast<void*>(GetProcAddress(h, "scipy_cblas_dgemm")));
    auto set_t = reinterpret_cast<set_threads_fn>(reinterpret_cast<void*>(GetProcAddress(h, "scipy_openblas_set_num_threads")));
    set_t(1);

    std::ostringstream js;
    js << "{\n  \"coherent_rounding_adversary_int32\": [\n";
    bool first = true;
    const int64_t a_val = (1LL << 31) - 1; // 2^31 - 1 (odd: == -1 mod 2^m for all m <= 31)

    std::cout << std::fixed << std::setprecision(4);
    for (int K : {512, 1024, 2048, 3072, 4096, 5120, 6144, 8192, 16384}) {
        std::vector<int32_t> A(K), B(K);
        std::vector<double> Ad(K), Bd(K);
        double s = 0.0;
        __int128 exact = 0;
        uint32_t u32 = 0;

        for (int k = 0; k < K; ++k) {
            // Predict exponent of s + a_val * ~2^31
            double est = s + (double)a_val * (double)a_val;
            int e = double_exp(est);
            int ulp_shift = std::max(0, e - 52);
            int64_t b_k;
            if (ulp_shift >= 2 && ulp_shift <= 30) {
                uint64_t U = 1ULL << ulp_shift;
                // Choose b_k near 2^31 - U such that a_val * b_k == (U/2 + 1) mod U
                // Since a_val == -1 (mod U), we want b_k == (U/2 - 1) mod U!
                int64_t base = ((1LL << 31) - (int64_t)U);
                b_k = base + (int64_t)(U / 2) - 1;
            } else {
                b_k = a_val;
            }
            A[k] = (int32_t)a_val;
            B[k] = (int32_t)b_k;
            Ad[k] = (double)A[k];
            Bd[k] = (double)B[k];
            s = std::fma(Ad[k], Bd[k], s);
            exact += (__int128)A[k] * (__int128)B[k];
            u32 += (uint32_t)A[k] * (uint32_t)B[k];
        }

        // Test 1: Sequential FMA WrapFloat-32
        __int128 c_seq = double_to_int128_round(s);
        double err_seq = (double)(c_seq - exact);
        __int128 wf_seq = c_seq + (__int128)(int32_t)(u32 - (uint32_t)c_seq);
        bool fail_seq = (wf_seq != exact);

        // Test 2: Real OpenBLAS dgemm (embedded in 16xK * Kx16 to trigger full AVX2 microkernel)
        int M16 = 16, N16 = 16;
        std::vector<double> A16((size_t)M16 * K), B16((size_t)K * N16), C16((size_t)M16 * N16, 0.0);
        for (int i = 0; i < M16; ++i) for (int k = 0; k < K; ++k) A16[(size_t)i * K + k] = Ad[k];
        for (int k = 0; k < K; ++k) for (int j = 0; j < N16; ++j) B16[(size_t)k * N16 + j] = Bd[k];
        dgemm(101, 111, 111, M16, N16, K, 1.0, A16.data(), K, B16.data(), N16, 0.0, C16.data(), N16);

        __int128 c_blas = double_to_int128_round(C16[0]);
        double err_blas = (double)(c_blas - exact);
        __int128 wf_blas = c_blas + (__int128)(int32_t)(u32 - (uint32_t)c_blas);
        bool fail_blas = (wf_blas != exact);

        // Test 3: K-chunked WrapFloat-32 (chunk size 2048, using OpenBLAS on each chunk!)
        __int128 c_chunked = 0;
        for (int k0 = 0; k0 < K; k0 += 2048) {
            int kb = std::min(2048, K - k0);
            std::vector<double> Ac((size_t)M16 * kb), Bc((size_t)kb * N16), Cc((size_t)M16 * N16, 0.0);
            for (int i = 0; i < M16; ++i) for (int k = 0; k < kb; ++k) Ac[(size_t)i * kb + k] = Ad[k0 + k];
            for (int k = 0; k < kb; ++k) for (int j = 0; j < N16; ++j) Bc[(size_t)k * N16 + j] = Bd[k0 + k];
            dgemm(101, 111, 111, M16, N16, kb, 1.0, Ac.data(), kb, Bc.data(), N16, 0.0, Cc.data(), N16);
            uint32_t u_blk = 0;
            for (int k = k0; k < k0 + kb; ++k) u_blk += (uint32_t)A[k] * (uint32_t)B[k];
            __int128 ct = double_to_int128_round(Cc[0]);
            c_chunked += ct + (__int128)(int32_t)(u_blk - (uint32_t)ct);
        }
        bool fail_chunked = (c_chunked != exact);

        // Theoretical half-ULP coherent bound ~ (1/2) * (1/2) * K^2 * 2^62 * 2^-52 = K^2 * 2^8
        double jr_bound = (double)(K - 1) * std::ldexp(1.0, -53) * (double)K * (double)a_val * (double)a_val;
        double err_diff_mod = (double)(wf_blas - exact); // 0 if exact, ±k*2^32 if failed!

        std::cout << "K=" << std::setw(5) << K
                  << " | seq_fma e/2^31=" << std::setw(7) << err_seq / 2147483648.0 << (fail_seq ? " [SILENT FAIL]" : " [ok]         ")
                  << " | openblas e/2^31=" << std::setw(7) << err_blas / 2147483648.0 << (fail_blas ? " [SILENT FAIL]" : " [ok]         ")
                  << " | K-chunk(2048)=" << (fail_chunked ? "[FAIL]" : "[EXACT]")
                  << " | JR_bnd/2^31=" << jr_bound / 2147483648.0 << "\n";

        if (!first) js << ",\n";
        first = false;
        js << "    {\"K\": " << K
           << ", \"seq_fma_err_over_2p31\": " << err_seq / 2147483648.0
           << ", \"seq_fma_fail\": " << (fail_seq ? "true" : "false")
           << ", \"openblas_err_over_2p31\": " << err_blas / 2147483648.0
           << ", \"openblas_fail\": " << (fail_blas ? "true" : "false")
           << ", \"openblas_wf_residual_in_2p32\": " << err_diff_mod / 4294967296.0
           << ", \"k_chunk_2048_fail\": " << (fail_chunked ? "true" : "false")
           << ", \"jr_bound_over_2p31\": " << jr_bound / 2147483648.0 << "}";
    }
    js << "\n  ]\n}\n";

    std::string out_json =
        "C:\\Users\\Het\\.gemini\\antigravity\\scratch\\research-vault\\notes\\combine\\2026-12-29-wrapfloat-gemm\\adversary_results.json";
    std::ofstream ofs(out_json);
    ofs << js.str();
    ofs.close();
    std::cout << "Saved JSON to: " << out_json << "\n";
    return 0;
}
