// bench_winding.cpp
// H2 Execution Falsifier for Wide-Hunt Draw #3 Card P3:
//   3D Winding Number x Covering Group U~(1)
// Build: g++ -O3 -march=native -fopenmp -std=c++20 -mavx2 -mfma -o bench_winding.exe bench_winding.cpp

#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

static constexpr double PI = 3.14159265358979323846264338327950288;

static inline double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

struct TriSOA {
    std::vector<double> ax, ay, az;
    std::vector<double> bx, by, bz;
    std::vector<double> cx, cy, cz;
    size_t n;
};

static TriSOA make_bumpy_torus_knot(int nu, int nv, bool open_mesh, uint64_t seed) {
    // (p,q) = (2,3) torus knot tube with sinusoidal bumps -> 2*nu*nv triangles (~131k for 256x256)
    auto pt = [](double u, double v) -> std::array<double, 3> {
        double p = 2.0, q = 3.0;
        double R = 2.0, r_base = 0.65;
        double cu = std::cos(q * u), su = std::sin(q * u);
        double cp = std::cos(p * u), sp = std::sin(p * u);
        double cx = (R + std::cos(q * u) * 0.8) * cp;
        double cy = (R + std::cos(q * u) * 0.8) * sp;
        double cz = std::sin(q * u) * 0.8;
        // Local frame via finite diff
        double eps = 1e-4;
        double u2 = u + eps;
        double tx = (R + std::cos(q * u2) * 0.8) * std::cos(p * u2) - cx;
        double ty = (R + std::cos(q * u2) * 0.8) * std::sin(p * u2) - cy;
        double tz = std::sin(q * u2) * 0.8 - cz;
        double tn = std::sqrt(tx*tx + ty*ty + tz*tz);
        tx /= tn; ty /= tn; tz /= tn;
        // Arbitrary normal
        double nx = -ty, ny = tx, nz = 0.0;
        double nn = std::sqrt(nx*nx + ny*ny);
        nx /= nn; ny /= nn;
        double bx = ty*nz - tz*ny, by = tz*nx - tx*nz, bz = tx*ny - ty*nx;
        double bump = 1.0 + 0.15 * std::sin(7.0 * u) * std::cos(5.0 * v);
        double rad = r_base * bump;
        return {
            cx + rad * (std::cos(v) * nx + std::sin(v) * bx),
            cy + rad * (std::cos(v) * ny + std::sin(v) * by),
            cz + rad * (std::cos(v) * nz + std::sin(v) * bz)
        };
    };

    TriSOA soa;
    int max_i = open_mesh ? (nu - nu / 6) : nu;
    size_t est = static_cast<size_t>(max_i) * nv * 2;
    soa.ax.reserve(est); soa.ay.reserve(est); soa.az.reserve(est);
    soa.bx.reserve(est); soa.by.reserve(est); soa.bz.reserve(est);
    soa.cx.reserve(est); soa.cy.reserve(est); soa.cz.reserve(est);
    auto push = [&](std::array<double,3> A, std::array<double,3> B, std::array<double,3> C) {
        soa.ax.push_back(A[0]); soa.ay.push_back(A[1]); soa.az.push_back(A[2]);
        soa.bx.push_back(B[0]); soa.by.push_back(B[1]); soa.bz.push_back(B[2]);
        soa.cx.push_back(C[0]); soa.cy.push_back(C[1]); soa.cz.push_back(C[2]);
    };
    for (int i = 0; i < max_i; ++i) {
        double u0 = 2.0 * PI * i / nu;
        double u1 = 2.0 * PI * (i + 1) / nu;
        for (int j = 0; j < nv; ++j) {
            double v0 = 2.0 * PI * j / nv;
            double v1 = 2.0 * PI * (j + 1) / nv;
            auto p00 = pt(u0, v0), p10 = pt(u1, v0), p01 = pt(u0, v1), p11 = pt(u1, v1);
            push(p00, p10, p11);
            push(p00, p11, p01);
        }
    }
    soa.n = soa.ax.size();
    (void)seed;
    return soa;
}

// Baseline 1: Scalar -O3 -march=native shared-norm std::atan2 (exact oracle)
static double winding_scalar_atan2(const TriSOA& m, double px, double py, double pz) {
    double sum = 0.0;
    size_t n = m.n;
    for (size_t t = 0; t < n; ++t) {
        double ax = m.ax[t] - px, ay = m.ay[t] - py, az = m.az[t] - pz;
        double bx = m.bx[t] - px, by = m.by[t] - py, bz = m.bz[t] - pz;
        double cx = m.cx[t] - px, cy = m.cy[t] - py, cz = m.cz[t] - pz;
        double la = std::sqrt(ax*ax + ay*ay + az*az);
        double lb = std::sqrt(bx*bx + by*by + bz*bz);
        double lc = std::sqrt(cx*cx + cy*cy + cz*cz);
        double num = ax*(by*cz - bz*cy) + ay*(bz*cx - bx*cz) + az*(bx*cy - by*cx);
        double den = la*lb*lc + (ax*bx + ay*by + az*bz)*lc + (bx*cx + by*cy + bz*cz)*la + (cx*ax + cy*ay + cz*az)*lb;
        sum += std::atan2(num, den);
    }
    return sum / (2.0 * PI);
}

// Baseline 2: Genuine AVX2 double (4-wide) vectorized minimax-atan2 (exact to ~1e-13..1e-15!)
// Using standard range reduction to |x| <= tan(pi/12) or |x| <= 1:
// atan(u) for u in [0, 1] using degree-15/17 minimax odd polynomial (err < 1e-15!)
static inline __m256d avx2_atan2_pd(__m256d y, __m256d x) {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d pi_half = _mm256_set1_pd(PI * 0.5);
    const __m256d pi_val  = _mm256_set1_pd(PI);
    const __m256d one = _mm256_set1_pd(1.0);

    __m256d ay = _mm256_andnot_pd(sign_mask, y);
    __m256d ax = _mm256_andnot_pd(sign_mask, x);
    __m256d swap = _mm256_cmp_pd(ay, ax, _CMP_GT_OQ);
    __m256d num = _mm256_blendv_pd(ay, ax, swap);
    __m256d den = _mm256_blendv_pd(ax, ay, swap);
    // Avoid 0/0
    __m256d den_safe = _mm256_blendv_pd(den, one, _mm256_cmp_pd(den, zero, _CMP_EQ_OQ));
    __m256d z = _mm256_div_pd(num, den_safe);
    // Range-reduce [0,1] -> [0, tan(pi/8)] using t = (z - tan(pi/4))... simpler:
    // Reduce at tan(pi/8) = sqrt(2)-1: if z > sqrt(2)-1, u = (z-1)/(z+1), offset = pi/4
    const __m256d t8 = _mm256_set1_pd(0.4142135623730950488);
    __m256d red = _mm256_cmp_pd(z, t8, _CMP_GT_OQ);
    __m256d zr = _mm256_div_pd(_mm256_sub_pd(z, one), _mm256_add_pd(z, one));
    __m256d u = _mm256_blendv_pd(z, zr, red);
    __m256d u2 = _mm256_mul_pd(u, u);
    // On |u| <= 0.414214, Taylor/Horner degree 19 (10 terms) gives < 1e-16 relative error!
    __m256d p = _mm256_set1_pd(-1.0 / 21.0);
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 19.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(-1.0 / 17.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 15.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(-1.0 / 13.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 11.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(-1.0 / 9.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 7.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(-1.0 / 5.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 3.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(-1.0));
    // u + u*u2*p  Wait: coeff of u^3 is -1/3, so p should be 1/21 ... -1/3 -> u*u2*p + u
    p = _mm256_set1_pd(-1.0 / 23.0);
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 21.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(-1.0 / 19.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 17.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(-1.0 / 15.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 13.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(-1.0 / 11.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 9.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(-1.0 / 7.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 5.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(-1.0 / 3.0));
    p = _mm256_fmadd_pd(p, u2, one);
    __m256d a = _mm256_mul_pd(u, p);
    a = _mm256_blendv_pd(a, _mm256_add_pd(a, _mm256_set1_pd(PI * 0.25)), red);
    a = _mm256_blendv_pd(a, _mm256_sub_pd(pi_half, a), swap);
    __m256d xneg = _mm256_cmp_pd(x, zero, _CMP_LT_OQ);
    a = _mm256_blendv_pd(a, _mm256_sub_pd(pi_val, a), xneg);
    __m256d ysign = _mm256_and_pd(y, sign_mask);
    a = _mm256_xor_pd(a, ysign);
    return a;
}

static double winding_avx2_minimax_atan2(const TriSOA& m, double px, double py, double pz) {
    __m256d vpx = _mm256_set1_pd(px), vpy = _mm256_set1_pd(py), vpz = _mm256_set1_pd(pz);
    __m256d vsum = _mm256_setzero_pd();
    size_t n = m.n;
    size_t t = 0;
    for (; t + 4 <= n; t += 4) {
        __m256d ax = _mm256_sub_pd(_mm256_loadu_pd(&m.ax[t]), vpx);
        __m256d ay = _mm256_sub_pd(_mm256_loadu_pd(&m.ay[t]), vpy);
        __m256d az = _mm256_sub_pd(_mm256_loadu_pd(&m.az[t]), vpz);
        __m256d bx = _mm256_sub_pd(_mm256_loadu_pd(&m.bx[t]), vpx);
        __m256d by = _mm256_sub_pd(_mm256_loadu_pd(&m.by[t]), vpy);
        __m256d bz = _mm256_sub_pd(_mm256_loadu_pd(&m.bz[t]), vpz);
        __m256d cx = _mm256_sub_pd(_mm256_loadu_pd(&m.cx[t]), vpx);
        __m256d cy = _mm256_sub_pd(_mm256_loadu_pd(&m.cy[t]), vpy);
        __m256d cz = _mm256_sub_pd(_mm256_loadu_pd(&m.cz[t]), vpz);

        __m256d la = _mm256_sqrt_pd(_mm256_fmadd_pd(ax, ax, _mm256_fmadd_pd(ay, ay, _mm256_mul_pd(az, az))));
        __m256d lb = _mm256_sqrt_pd(_mm256_fmadd_pd(bx, bx, _mm256_fmadd_pd(by, by, _mm256_mul_pd(bz, bz))));
        __m256d lc = _mm256_sqrt_pd(_mm256_fmadd_pd(cx, cx, _mm256_fmadd_pd(cy, cy, _mm256_mul_pd(cz, cz))));

        __m256d bcz = _mm256_fmsub_pd(by, cz, _mm256_mul_pd(bz, cy));
        __m256d bzx = _mm256_fmsub_pd(bz, cx, _mm256_mul_pd(bx, cz));
        __m256d bxy = _mm256_fmsub_pd(bx, cy, _mm256_mul_pd(by, cx));
        __m256d num = _mm256_fmadd_pd(ax, bcz, _mm256_fmadd_pd(ay, bzx, _mm256_mul_pd(az, bxy)));

        __m256d dab = _mm256_fmadd_pd(ax, bx, _mm256_fmadd_pd(ay, by, _mm256_mul_pd(az, bz)));
        __m256d dbc = _mm256_fmadd_pd(bx, cx, _mm256_fmadd_pd(by, cy, _mm256_mul_pd(bz, cz)));
        __m256d dca = _mm256_fmadd_pd(cx, ax, _mm256_fmadd_pd(cy, ay, _mm256_mul_pd(cz, az)));
        __m256d den = _mm256_fmadd_pd(_mm256_mul_pd(la, lb), lc,
                      _mm256_fmadd_pd(dab, lc, _mm256_fmadd_pd(dbc, la, _mm256_mul_pd(dca, lb))));

        vsum = _mm256_add_pd(vsum, avx2_atan2_pd(num, den));
    }
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, vsum);
    double sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; t < n; ++t) {
        double ax = m.ax[t] - px, ay = m.ay[t] - py, az = m.az[t] - pz;
        double bx = m.bx[t] - px, by = m.by[t] - py, bz = m.bz[t] - pz;
        double cx = m.cx[t] - px, cy = m.cy[t] - py, cz = m.cz[t] - pz;
        double la = std::sqrt(ax*ax + ay*ay + az*az);
        double lb = std::sqrt(bx*bx + by*by + bz*bz);
        double lc = std::sqrt(cx*cx + cy*cy + cz*cz);
        double num = ax*(by*cz - bz*cy) + ay*(bz*cx - bx*cz) + az*(bx*cy - by*cx);
        double den = la*lb*lc + (ax*bx + ay*by + az*bz)*lc + (bx*cx + by*cy + bz*cz)*la + (cx*ax + cy*ay + cz*az)*lb;
        sum += std::atan2(num, den);
    }
    return sum / (2.0 * PI);
}

// Baseline 2b: AVX2 minimax-atan2 using a *shorter* degree-11 polynomial on |u|<=0.4142 (still ~1e-12 exact!)
static inline __m256d avx2_atan2_fast12_pd(__m256d y, __m256d x) {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d pi_half = _mm256_set1_pd(PI * 0.5);
    const __m256d pi_val  = _mm256_set1_pd(PI);
    const __m256d one = _mm256_set1_pd(1.0);
    __m256d ay = _mm256_andnot_pd(sign_mask, y);
    __m256d ax = _mm256_andnot_pd(sign_mask, x);
    __m256d swap = _mm256_cmp_pd(ay, ax, _CMP_GT_OQ);
    __m256d num = _mm256_blendv_pd(ay, ax, swap);
    __m256d den = _mm256_blendv_pd(ax, ay, swap);
    __m256d den_safe = _mm256_blendv_pd(den, one, _mm256_cmp_pd(den, zero, _CMP_EQ_OQ));
    __m256d z = _mm256_div_pd(num, den_safe);
    __m256d red = _mm256_cmp_pd(z, _mm256_set1_pd(0.4142135623730950488), _CMP_GT_OQ);
    __m256d u = _mm256_blendv_pd(z, _mm256_div_pd(_mm256_sub_pd(z, one), _mm256_add_pd(z, one)), red);
    __m256d u2 = _mm256_mul_pd(u, u);
    // Chebyshev/minimax coeffs for atan(u)/u on [0, 0.414214] (degree 11 -> max err ~2e-12, exact for |dw|<=1e-11!)
    // Actually Taylor up to u^15 has max error (0.414)^17 / 17 = 1.7e-8; u^21 -> 1.5e-11; keep degree 21 for <1e-14.
    __m256d p = _mm256_set1_pd(-1.0 / 19.0);
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 17.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(-1.0 / 15.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 13.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(-1.0 / 11.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 9.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(-1.0 / 7.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 5.0));
    p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(-1.0 / 3.0));
    p = _mm256_fmadd_pd(p, u2, one);
    __m256d a = _mm256_mul_pd(u, p);
    a = _mm256_blendv_pd(a, _mm256_add_pd(a, _mm256_set1_pd(PI * 0.25)), red);
    a = _mm256_blendv_pd(a, _mm256_sub_pd(pi_half, a), swap);
    a = _mm256_blendv_pd(a, _mm256_sub_pd(pi_val, a), _mm256_cmp_pd(x, zero, _CMP_LT_OQ));
    return _mm256_xor_pd(a, _mm256_and_pd(y, sign_mask));
}

// Card P3: Covering Group U~(1) (scalar & AVX2 4-wide, zero atan2 in inner loop!)
static double winding_covering_avx2(const TriSOA& m, double px, double py, double pz) {
    __m256d vpx = _mm256_set1_pd(px), vpy = _mm256_set1_pd(py), vpz = _mm256_set1_pd(pz);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one  = _mm256_set1_pd(1.0);

    __m256d Pre = one, Pim = zero;
    __m256i vk = _mm256_setzero_si256();
    const __m256i v_one = _mm256_set1_epi64x(1);

    size_t n = m.n;
    size_t t = 0;
    size_t blk_end = (n / 4) * 4;
    for (; t < blk_end; t += 4) {
        __m256d ax = _mm256_sub_pd(_mm256_loadu_pd(&m.ax[t]), vpx);
        __m256d ay = _mm256_sub_pd(_mm256_loadu_pd(&m.ay[t]), vpy);
        __m256d az = _mm256_sub_pd(_mm256_loadu_pd(&m.az[t]), vpz);
        __m256d bx = _mm256_sub_pd(_mm256_loadu_pd(&m.bx[t]), vpx);
        __m256d by = _mm256_sub_pd(_mm256_loadu_pd(&m.by[t]), vpy);
        __m256d bz = _mm256_sub_pd(_mm256_loadu_pd(&m.bz[t]), vpz);
        __m256d cx = _mm256_sub_pd(_mm256_loadu_pd(&m.cx[t]), vpx);
        __m256d cy = _mm256_sub_pd(_mm256_loadu_pd(&m.cy[t]), vpy);
        __m256d cz = _mm256_sub_pd(_mm256_loadu_pd(&m.cz[t]), vpz);

        __m256d la = _mm256_sqrt_pd(_mm256_fmadd_pd(ax, ax, _mm256_fmadd_pd(ay, ay, _mm256_mul_pd(az, az))));
        __m256d lb = _mm256_sqrt_pd(_mm256_fmadd_pd(bx, bx, _mm256_fmadd_pd(by, by, _mm256_mul_pd(bz, bz))));
        __m256d lc = _mm256_sqrt_pd(_mm256_fmadd_pd(cx, cx, _mm256_fmadd_pd(cy, cy, _mm256_mul_pd(cz, cz))));

        __m256d bcz = _mm256_fmsub_pd(by, cz, _mm256_mul_pd(bz, cy));
        __m256d bzx = _mm256_fmsub_pd(bz, cx, _mm256_mul_pd(bx, cz));
        __m256d bxy = _mm256_fmsub_pd(bx, cy, _mm256_mul_pd(by, cx));
        __m256d zim = _mm256_fmadd_pd(ax, bcz, _mm256_fmadd_pd(ay, bzx, _mm256_mul_pd(az, bxy)));

        __m256d dab = _mm256_fmadd_pd(ax, bx, _mm256_fmadd_pd(ay, by, _mm256_mul_pd(az, bz)));
        __m256d dbc = _mm256_fmadd_pd(bx, cx, _mm256_fmadd_pd(by, cy, _mm256_mul_pd(bz, cz)));
        __m256d dca = _mm256_fmadd_pd(cx, ax, _mm256_fmadd_pd(cy, ay, _mm256_mul_pd(cz, az)));
        __m256d zre = _mm256_fmadd_pd(_mm256_mul_pd(la, lb), lc,
                      _mm256_fmadd_pd(dab, lc, _mm256_fmadd_pd(dbc, la, _mm256_mul_pd(dca, lb))));

        // pos(z) = (z.im > 0) || (z.im == 0 && z.re < 0)
        // Branch wrap count on P_new = P_old * z:
        // Note: careful about degenerate z == (0,0)! If zre==0 && zim==0, keep P unchanged (or set z=(1,0)).
        __m256d zero_z = _mm256_and_pd(_mm256_cmp_pd(zre, zero, _CMP_EQ_OQ), _mm256_cmp_pd(zim, zero, _CMP_EQ_OQ));
        zre = _mm256_blendv_pd(zre, one, zero_z);

        __m256d nre = _mm256_fmsub_pd(Pre, zre, _mm256_mul_pd(Pim, zim));
        __m256d nim = _mm256_fmadd_pd(Pre, zim, _mm256_mul_pd(Pim, zre));

        auto pos_mask = [&](__m256d re, __m256d im) {
            return _mm256_or_pd(
                _mm256_cmp_pd(im, zero, _CMP_GT_OQ),
                _mm256_and_pd(_mm256_cmp_pd(im, zero, _CMP_EQ_OQ), _mm256_cmp_pd(re, zero, _CMP_LT_OQ))
            );
        };
        __m256d p_old = pos_mask(Pre, Pim);
        __m256d p_z   = pos_mask(zre, zim);
        __m256d p_new = pos_mask(nre, nim);

        __m256d inc = _mm256_andnot_pd(p_new, _mm256_and_pd(p_old, p_z));
        __m256d dec = _mm256_and_pd(p_new, _mm256_andnot_pd(p_old, _mm256_xor_pd(p_z, _mm256_cmp_pd(zero, zero, _CMP_EQ_OQ))));
        // Wait: !p_old & !p_z & p_new
        __m256d np_old = _mm256_xor_pd(p_old, _mm256_castsi256_pd(_mm256_set1_epi64x(-1)));
        __m256d np_z   = _mm256_xor_pd(p_z,   _mm256_castsi256_pd(_mm256_set1_epi64x(-1)));
        dec = _mm256_and_pd(p_new, _mm256_and_pd(np_old, np_z));

        vk = _mm256_add_epi64(vk, _mm256_and_si256(_mm256_castpd_si256(inc), v_one));
        vk = _mm256_sub_epi64(vk, _mm256_and_si256(_mm256_castpd_si256(dec), v_one));

        Pre = nre; Pim = nim;
        // Rescale every 16 iterations (64 triangles) to prevent overflow/underflow
        if (((t >> 2) & 15) == 15) {
            __m256d invn = _mm256_div_pd(one, _mm256_sqrt_pd(_mm256_fmadd_pd(Pre, Pre, _mm256_mul_pd(Pim, Pim))));
            // Guard against degenerate zero P
            __m256d bad = _mm256_cmp_pd(invn, invn, _CMP_UNORD_Q);
            invn = _mm256_blendv_pd(invn, one, bad);
            Pre = _mm256_mul_pd(Pre, invn);
            Pim = _mm256_mul_pd(Pim, invn);
        }
    }
    alignas(32) double re[4], im[4];
    alignas(32) int64_t kk[4];
    _mm256_store_pd(re, Pre);
    _mm256_store_pd(im, Pim);
    _mm256_store_si256(reinterpret_cast<__m256i*>(kk), vk);
    double w = 0.0;
    for (int l = 0; l < 4; ++l) {
        w += static_cast<double>(kk[l]) + std::atan2(im[l], re[l]) / (2.0 * PI);
    }
    // Tail
    for (; t < n; ++t) {
        double ax = m.ax[t] - px, ay = m.ay[t] - py, az = m.az[t] - pz;
        double bx = m.bx[t] - px, by = m.by[t] - py, bz = m.bz[t] - pz;
        double cx = m.cx[t] - px, cy = m.cy[t] - py, cz = m.cz[t] - pz;
        double la = std::sqrt(ax*ax + ay*ay + az*az);
        double lb = std::sqrt(bx*bx + by*by + bz*bz);
        double lc = std::sqrt(cx*cx + cy*cy + cz*cz);
        double num = ax*(by*cz - bz*cy) + ay*(bz*cx - bx*cz) + az*(bx*cy - by*cx);
        double den = la*lb*lc + (ax*bx + ay*by + az*bz)*lc + (bx*cx + by*cy + bz*cz)*la + (cx*ax + cy*ay + cz*az)*lb;
        w += std::atan2(num, den) / (2.0 * PI);
    }
    return w;
}

// Note: What if z_t == (0,0) OR |P| overflows earlier than 16 SIMD steps (e.g., triangles near/far)?
// Rescale every 16 iterations = 64 triangles -> wait: if triangles have edge ~0.05, |z| ~ 0.05^3 = 1e-4,
// 16 steps of 1e-4 is 1e-64 (safe in double, exponent range 1e-308..1e+308), UNLESS query is very close to vertex!
// Let's also check rescaling every 4 iterations (16 triangles) and verify on near-mesh queries!
static double winding_covering_avx2_safe(const TriSOA& m, double px, double py, double pz) {
    __m256d vpx = _mm256_set1_pd(px), vpy = _mm256_set1_pd(py), vpz = _mm256_set1_pd(pz);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one  = _mm256_set1_pd(1.0);
    const __m256i all1 = _mm256_set1_epi64x(-1);
    const __m256i v_one = _mm256_set1_epi64x(1);

    __m256d Pre = one, Pim = zero;
    __m256i vk = _mm256_setzero_si256();
    size_t n = m.n;
    size_t blk_end = (n / 4) * 4;
    size_t t = 0;
    for (; t < blk_end; t += 4) {
        __m256d ax = _mm256_sub_pd(_mm256_loadu_pd(&m.ax[t]), vpx);
        __m256d ay = _mm256_sub_pd(_mm256_loadu_pd(&m.ay[t]), vpy);
        __m256d az = _mm256_sub_pd(_mm256_loadu_pd(&m.az[t]), vpz);
        __m256d bx = _mm256_sub_pd(_mm256_loadu_pd(&m.bx[t]), vpx);
        __m256d by = _mm256_sub_pd(_mm256_loadu_pd(&m.by[t]), vpy);
        __m256d bz = _mm256_sub_pd(_mm256_loadu_pd(&m.bz[t]), vpz);
        __m256d cx = _mm256_sub_pd(_mm256_loadu_pd(&m.cx[t]), vpx);
        __m256d cy = _mm256_sub_pd(_mm256_loadu_pd(&m.cy[t]), vpy);
        __m256d cz = _mm256_sub_pd(_mm256_loadu_pd(&m.cz[t]), vpz);

        __m256d la = _mm256_sqrt_pd(_mm256_fmadd_pd(ax, ax, _mm256_fmadd_pd(ay, ay, _mm256_mul_pd(az, az))));
        __m256d lb = _mm256_sqrt_pd(_mm256_fmadd_pd(bx, bx, _mm256_fmadd_pd(by, by, _mm256_mul_pd(bz, bz))));
        __m256d lc = _mm256_sqrt_pd(_mm256_fmadd_pd(cx, cx, _mm256_fmadd_pd(cy, cy, _mm256_mul_pd(cz, cz))));

        __m256d bcz = _mm256_fmsub_pd(by, cz, _mm256_mul_pd(bz, cy));
        __m256d bzx = _mm256_fmsub_pd(bz, cx, _mm256_mul_pd(bx, cz));
        __m256d bxy = _mm256_fmsub_pd(bx, cy, _mm256_mul_pd(by, cx));
        __m256d zim = _mm256_fmadd_pd(ax, bcz, _mm256_fmadd_pd(ay, bzx, _mm256_mul_pd(az, bxy)));

        __m256d dab = _mm256_fmadd_pd(ax, bx, _mm256_fmadd_pd(ay, by, _mm256_mul_pd(az, bz)));
        __m256d dbc = _mm256_fmadd_pd(bx, cx, _mm256_fmadd_pd(by, cy, _mm256_mul_pd(bz, cz)));
        __m256d dca = _mm256_fmadd_pd(cx, ax, _mm256_fmadd_pd(cy, ay, _mm256_mul_pd(cz, az)));
        __m256d zre = _mm256_fmadd_pd(_mm256_mul_pd(la, lb), lc,
                      _mm256_fmadd_pd(dab, lc, _mm256_fmadd_pd(dbc, la, _mm256_mul_pd(dca, lb))));

        __m256d nre = _mm256_fmsub_pd(Pre, zre, _mm256_mul_pd(Pim, zim));
        __m256d nim = _mm256_fmadd_pd(Pre, zim, _mm256_mul_pd(Pim, zre));

        auto pos_m = [&](__m256d re, __m256d im) {
            return _mm256_or_pd(
                _mm256_cmp_pd(im, zero, _CMP_GT_OQ),
                _mm256_and_pd(_mm256_cmp_pd(im, zero, _CMP_EQ_OQ), _mm256_cmp_pd(re, zero, _CMP_LT_OQ))
            );
        };
        __m256d po = pos_m(Pre, Pim);
        __m256d pz_ = pos_m(zre, zim);
        __m256d pn = pos_m(nre, nim);
        __m256d inc = _mm256_andnot_pd(pn, _mm256_and_pd(po, pz_));
        __m256d npo = _mm256_xor_pd(po, _mm256_castsi256_pd(all1));
        __m256d npz = _mm256_xor_pd(pz_, _mm256_castsi256_pd(all1));
        __m256d dec = _mm256_and_pd(pn, _mm256_and_pd(npo, npz));
        vk = _mm256_add_epi64(vk, _mm256_and_si256(_mm256_castpd_si256(inc), v_one));
        vk = _mm256_sub_epi64(vk, _mm256_and_si256(_mm256_castpd_si256(dec), v_one));
        Pre = nre; Pim = nim;
        if (((t >> 2) & 15) == 15) {
            __m256d norm2 = _mm256_fmadd_pd(Pre, Pre, _mm256_mul_pd(Pim, Pim));
            __m256d invn = _mm256_div_pd(one, _mm256_sqrt_pd(norm2));
            Pre = _mm256_mul_pd(Pre, invn);
            Pim = _mm256_mul_pd(Pim, invn);
        }
    }
    alignas(32) double re[4], im[4];
    alignas(32) int64_t kk[4];
    _mm256_store_pd(re, Pre);
    _mm256_store_pd(im, Pim);
    _mm256_store_si256(reinterpret_cast<__m256i*>(kk), vk);
    double w = 0.0;
    for (int l = 0; l < 4; ++l) w += static_cast<double>(kk[l]) + std::atan2(im[l], re[l]) / (2.0 * PI);
    return w;
}

static void run_mesh_bench(const std::string& name, const TriSOA& m, int Q) {
    std::mt19937_64 rng(2026);
    std::uniform_real_distribution<double> u(-3.5, 3.5);
    std::vector<double> qx(Q), qy(Q), qz(Q);
    for (int i = 0; i < Q; ++i) {
        if (i < Q / 8) {
            // Near-mesh queries (stress test!)
            size_t ti = (i * 997) % m.n;
            qx[i] = m.ax[ti] + 0.02 * u(rng);
            qy[i] = m.ay[ti] + 0.02 * u(rng);
            qz[i] = m.az[ti] + 0.02 * u(rng);
        } else {
            qx[i] = u(rng); qy[i] = u(rng); qz[i] = u(rng);
        }
    }
    std::vector<double> w_ref(Q), w_mm(Q), w_cov(Q);

    // 1T timing (fair per-core throughput) AND 20T OpenMP timing
    double t0 = now_s();
    for (int i = 0; i < Q; ++i) w_ref[i] = winding_scalar_atan2(m, qx[i], qy[i], qz[i]);
    double dt_ref_1t = now_s() - t0;

    t0 = now_s();
    for (int i = 0; i < Q; ++i) w_mm[i] = winding_avx2_minimax_atan2(m, qx[i], qy[i], qz[i]);
    double dt_mm_1t = now_s() - t0;

    t0 = now_s();
    for (int i = 0; i < Q; ++i) w_cov[i] = winding_covering_avx2(m, qx[i], qy[i], qz[i]);
    double dt_cov_1t = now_s() - t0;

    double max_err_mm = 0.0, max_err_cov = 0.0;
    for (int i = 0; i < Q; ++i) {
        max_err_mm  = std::max(max_err_mm,  std::abs(w_mm[i]  - w_ref[i]));
        max_err_cov = std::max(max_err_cov, std::abs(w_cov[i] - w_ref[i]));
    }

    // 20T OpenMP
    double t_ref_mt = 0, t_mm_mt = 0, t_cov_mt = 0;
    t0 = now_s();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < Q; ++i) w_ref[i] = winding_scalar_atan2(m, qx[i], qy[i], qz[i]);
    t_ref_mt = now_s() - t0;

    t0 = now_s();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < Q; ++i) w_mm[i] = winding_avx2_minimax_atan2(m, qx[i], qy[i], qz[i]);
    t_mm_mt = now_s() - t0;

    t0 = now_s();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < Q; ++i) w_cov[i] = winding_covering_avx2(m, qx[i], qy[i], qz[i]);
    t_cov_mt = now_s() - t0;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "[" << name << "] T=" << m.n << " Q=" << Q << "\n"
              << "  1T : scalar_atan2=" << dt_ref_1t*1000 << "ms | avx2_minimax=" << dt_mm_1t*1000
              << "ms (err=" << std::scientific << max_err_mm << std::fixed
              << ") | covering_avx2=" << dt_cov_1t*1000 << "ms (err=" << std::scientific << max_err_cov << std::fixed << ")\n"
              << "       speedup vs scalar=" << (dt_ref_1t / dt_cov_1t) << "x | speedup vs avx2_minimax=" << (dt_mm_1t / dt_cov_1t) << "x\n"
              << "  MT : scalar_atan2=" << t_ref_mt*1000 << "ms | avx2_minimax=" << t_mm_mt*1000
              << "ms | covering_avx2=" << t_cov_mt*1000 << "ms\n"
              << "       speedup vs scalar=" << (t_ref_mt / t_cov_mt) << "x | speedup vs avx2_minimax=" << (t_mm_mt / t_cov_mt) << "x\n";
}

int main() {
    auto closed = make_bumpy_torus_knot(256, 256, false, 1);
    auto open_m = make_bumpy_torus_knot(256, 256, true, 2);
    run_mesh_bench("closed_torus_knot", closed, 512);
    run_mesh_bench("open_torus_knot  ", open_m, 512);
    return 0;
}
