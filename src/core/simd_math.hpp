#pragma once

// Cross-platform bit-deterministic SIMD math primitives for ARM64 NEON, x86-64 AVX2,
// and baseline x86-64 SSE2, with portable scalar fallback. All IEEE operations avoid
// FMA contraction so every backend evaluates the same rounding sequence as
// detm::exp_det / detm::log1p_det.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/det_math.hpp"

#if defined(__aarch64__) && !defined(MITER_NO_NEON)
#include <arm_neon.h>
#define MITER_SIMD_NEON 1
#endif

#if defined(__AVX2__) && !defined(MITER_NO_AVX2)
#include <immintrin.h>
#define MITER_SIMD_AVX2 1
#endif

#if (defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__)) && !defined(MITER_NO_SSE2)
#include <emmintrin.h>
#define MITER_SIMD_SSE2 1
#endif

namespace miter::simd_math {

// Bit-identical vectorized detm::exp_det over n doubles (strictly non-FMA).
// Values outside [-708.0, 709.0] or NaN fall back to detm::exp_det.
inline void exp_det_array(const double* __restrict in, double* __restrict out,
                          std::size_t n) noexcept {
    constexpr double kLo = -708.0;
    constexpr double kHi = 709.0;
    std::size_t i = 0U;

#if defined(MITER_SIMD_AVX2)
    const __m256d v_lo = _mm256_set1_pd(kLo);
    const __m256d v_hi = _mm256_set1_pd(kHi);
    const __m256d v_invln2 = _mm256_set1_pd(detm::kInvLn2);
    const __m256d v_half = _mm256_set1_pd(0.5);
    const __m256d v_ln2hi = _mm256_set1_pd(detm::kLn2Hi);
    const __m256d v_ln2lo = _mm256_set1_pd(detm::kLn2Lo);
    const __m256d v_one = _mm256_set1_pd(1.0);
    const __m256d v_c2 = _mm256_set1_pd(1.0 / 2.0);
    const __m256d v_c3 = _mm256_set1_pd(1.0 / 6.0);
    const __m256d v_c4 = _mm256_set1_pd(1.0 / 24.0);
    const __m256d v_c5 = _mm256_set1_pd(1.0 / 120.0);
    const __m256d v_c6 = _mm256_set1_pd(1.0 / 720.0);
    const __m256d v_c7 = _mm256_set1_pd(1.0 / 5040.0);
    const __m256d v_c8 = _mm256_set1_pd(1.0 / 40320.0);
    const __m256d v_c9 = _mm256_set1_pd(1.0 / 362880.0);
    const __m256d v_c10 = _mm256_set1_pd(1.0 / 3628800.0);
    const __m256d v_c11 = _mm256_set1_pd(1.0 / 39916800.0);
    const __m256d v_c12 = _mm256_set1_pd(1.0 / 479001600.0);
    const __m256d v_c13 = _mm256_set1_pd(1.0 / 6227020800.0);
    const __m256i v_bias = _mm256_set1_epi64x(1023);

    for (; i + 4U <= n; i += 4U) {
        const __m256d x = _mm256_loadu_pd(in + i);
        const __m256d ok = _mm256_and_pd(_mm256_cmp_pd(x, v_lo, _CMP_GE_OQ),
                                         _mm256_cmp_pd(x, v_hi, _CMP_LE_OQ));
        const int mask = _mm256_movemask_pd(ok);
        if (mask != 0xF) {
            for (std::size_t j = 0U; j < 4U; ++j) {
                out[i + j] = detm::exp_det(in[i + j]);
            }
            continue;
        }
        const __m256d k = _mm256_floor_pd(_mm256_add_pd(_mm256_mul_pd(x, v_invln2), v_half));
        const __m256d r = _mm256_sub_pd(_mm256_sub_pd(x, _mm256_mul_pd(k, v_ln2hi)),
                                        _mm256_mul_pd(k, v_ln2lo));
        const __m256d r2 = _mm256_mul_pd(r, r);
        const __m256d r4 = _mm256_mul_pd(r2, r2);
        const __m256d r8 = _mm256_mul_pd(r4, r4);
        const __m256d a0 = _mm256_add_pd(v_one, r);
        const __m256d a1 = _mm256_add_pd(v_c2, _mm256_mul_pd(r, v_c3));
        const __m256d a2 = _mm256_add_pd(v_c4, _mm256_mul_pd(r, v_c5));
        const __m256d a3 = _mm256_add_pd(v_c6, _mm256_mul_pd(r, v_c7));
        const __m256d a4 = _mm256_add_pd(v_c8, _mm256_mul_pd(r, v_c9));
        const __m256d a5 = _mm256_add_pd(v_c10, _mm256_mul_pd(r, v_c11));
        const __m256d a6 = _mm256_add_pd(v_c12, _mm256_mul_pd(r, v_c13));
        const __m256d b0 = _mm256_add_pd(a0, _mm256_mul_pd(r2, a1));
        const __m256d b1 = _mm256_add_pd(a2, _mm256_mul_pd(r2, a3));
        const __m256d b2 = _mm256_add_pd(a4, _mm256_mul_pd(r2, a5));
        const __m256d c0 = _mm256_add_pd(b0, _mm256_mul_pd(r4, b1));
        const __m256d c1 = _mm256_add_pd(b2, _mm256_mul_pd(r4, a6));
        const __m256d p = _mm256_add_pd(c0, _mm256_mul_pd(r8, c1));
        const __m128i ki32 = _mm256_cvttpd_epi32(k);
        const __m256i ki64 = _mm256_cvtepi32_epi64(ki32);
        const __m256d scale =
            _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(ki64, v_bias), 52));
        _mm256_storeu_pd(out + i, _mm256_mul_pd(p, scale));
    }
#elif defined(MITER_SIMD_SSE2)
    // Pure baseline x86-64 SSE2 2-lane path (works on portable wheels without -mavx2 / SSE4.1).
    const __m128d v_lo = _mm_set1_pd(kLo);
    const __m128d v_hi = _mm_set1_pd(kHi);
    const __m128d v_invln2 = _mm_set1_pd(detm::kInvLn2);
    const __m128d v_half = _mm_set1_pd(0.5);
    const __m128d v_ln2hi = _mm_set1_pd(detm::kLn2Hi);
    const __m128d v_ln2lo = _mm_set1_pd(detm::kLn2Lo);
    const __m128d v_one = _mm_set1_pd(1.0);
    const __m128d v_c2 = _mm_set1_pd(1.0 / 2.0);
    const __m128d v_c3 = _mm_set1_pd(1.0 / 6.0);
    const __m128d v_c4 = _mm_set1_pd(1.0 / 24.0);
    const __m128d v_c5 = _mm_set1_pd(1.0 / 120.0);
    const __m128d v_c6 = _mm_set1_pd(1.0 / 720.0);
    const __m128d v_c7 = _mm_set1_pd(1.0 / 5040.0);
    const __m128d v_c8 = _mm_set1_pd(1.0 / 40320.0);
    const __m128d v_c9 = _mm_set1_pd(1.0 / 362880.0);
    const __m128d v_c10 = _mm_set1_pd(1.0 / 3628800.0);
    const __m128d v_c11 = _mm_set1_pd(1.0 / 39916800.0);
    const __m128d v_c12 = _mm_set1_pd(1.0 / 479001600.0);
    const __m128d v_c13 = _mm_set1_pd(1.0 / 6227020800.0);

    for (; i + 2U <= n; i += 2U) {
        const __m128d x = _mm_loadu_pd(in + i);
        const __m128d ok = _mm_and_pd(_mm_cmpge_pd(x, v_lo), _mm_cmple_pd(x, v_hi));
        if (_mm_movemask_pd(ok) != 0x3) {
            out[i] = detm::exp_det(in[i]);
            out[i + 1U] = detm::exp_det(in[i + 1U]);
            continue;
        }
        const __m128d t = _mm_add_pd(_mm_mul_pd(x, v_invln2), v_half);
        // Exact floor in pure SSE2 via trunc-to-int32 and subtract 1 if trunc > t.
        const __m128i ki32 = _mm_cvttpd_epi32(t);
        const __m128d tr = _mm_cvtepi32_pd(ki32);
        const __m128d adj = _mm_and_pd(_mm_cmpgt_pd(tr, t), v_one);
        const __m128d k = _mm_sub_pd(tr, adj);
        const __m128d r =
            _mm_sub_pd(_mm_sub_pd(x, _mm_mul_pd(k, v_ln2hi)), _mm_mul_pd(k, v_ln2lo));
        const __m128d r2 = _mm_mul_pd(r, r);
        const __m128d r4 = _mm_mul_pd(r2, r2);
        const __m128d r8 = _mm_mul_pd(r4, r4);
        const __m128d a0 = _mm_add_pd(v_one, r);
        const __m128d a1 = _mm_add_pd(v_c2, _mm_mul_pd(r, v_c3));
        const __m128d a2 = _mm_add_pd(v_c4, _mm_mul_pd(r, v_c5));
        const __m128d a3 = _mm_add_pd(v_c6, _mm_mul_pd(r, v_c7));
        const __m128d a4 = _mm_add_pd(v_c8, _mm_mul_pd(r, v_c9));
        const __m128d a5 = _mm_add_pd(v_c10, _mm_mul_pd(r, v_c11));
        const __m128d a6 = _mm_add_pd(v_c12, _mm_mul_pd(r, v_c13));
        const __m128d b0 = _mm_add_pd(a0, _mm_mul_pd(r2, a1));
        const __m128d b1 = _mm_add_pd(a2, _mm_mul_pd(r2, a3));
        const __m128d b2 = _mm_add_pd(a4, _mm_mul_pd(r2, a5));
        const __m128d c0 = _mm_add_pd(b0, _mm_mul_pd(r4, b1));
        const __m128d c1 = _mm_add_pd(b2, _mm_mul_pd(r4, a6));
        const __m128d p = _mm_add_pd(c0, _mm_mul_pd(r8, c1));
        const __m128i ki_final = _mm_cvttpd_epi32(k);
        const std::int64_t k0 = static_cast<std::int64_t>(_mm_cvtsi128_si32(ki_final)) + 1023;
        const std::int64_t k1 =
            static_cast<std::int64_t>(_mm_cvtsi128_si32(_mm_srli_si128(ki_final, 4))) + 1023;
        const __m128d scale =
            _mm_castsi128_pd(_mm_set_epi64x(k1 << 52, k0 << 52));
        _mm_storeu_pd(out + i, _mm_mul_pd(p, scale));
    }
#elif defined(MITER_SIMD_NEON)
    const float64x2_t v_lo = vdupq_n_f64(kLo);
    const float64x2_t v_hi = vdupq_n_f64(kHi);
    const float64x2_t v_invln2 = vdupq_n_f64(detm::kInvLn2);
    const float64x2_t v_half = vdupq_n_f64(0.5);
    const float64x2_t v_ln2hi = vdupq_n_f64(detm::kLn2Hi);
    const float64x2_t v_ln2lo = vdupq_n_f64(detm::kLn2Lo);
    const float64x2_t v_one = vdupq_n_f64(1.0);
    const float64x2_t v_c2 = vdupq_n_f64(1.0 / 2.0);
    const float64x2_t v_c3 = vdupq_n_f64(1.0 / 6.0);
    const float64x2_t v_c4 = vdupq_n_f64(1.0 / 24.0);
    const float64x2_t v_c5 = vdupq_n_f64(1.0 / 120.0);
    const float64x2_t v_c6 = vdupq_n_f64(1.0 / 720.0);
    const float64x2_t v_c7 = vdupq_n_f64(1.0 / 5040.0);
    const float64x2_t v_c8 = vdupq_n_f64(1.0 / 40320.0);
    const float64x2_t v_c9 = vdupq_n_f64(1.0 / 362880.0);
    const float64x2_t v_c10 = vdupq_n_f64(1.0 / 3628800.0);
    const float64x2_t v_c11 = vdupq_n_f64(1.0 / 39916800.0);
    const float64x2_t v_c12 = vdupq_n_f64(1.0 / 479001600.0);
    const float64x2_t v_c13 = vdupq_n_f64(1.0 / 6227020800.0);
    const int64x2_t v_bias = vdupq_n_s64(1023);

    for (; i + 2U <= n; i += 2U) {
        const float64x2_t x = vld1q_f64(in + i);
        const uint64x2_t ok = vandq_u64(vcgeq_f64(x, v_lo), vcleq_f64(x, v_hi));
        if ((vgetq_lane_u64(ok, 0) & vgetq_lane_u64(ok, 1)) == 0U) {
            out[i] = detm::exp_det(in[i]);
            out[i + 1U] = detm::exp_det(in[i + 1U]);
            continue;
        }
        const float64x2_t k = vrndmq_f64(vaddq_f64(vmulq_f64(x, v_invln2), v_half));
        const float64x2_t r = vsubq_f64(vsubq_f64(x, vmulq_f64(k, v_ln2hi)), vmulq_f64(k, v_ln2lo));
        const float64x2_t r2 = vmulq_f64(r, r);
        const float64x2_t r4 = vmulq_f64(r2, r2);
        const float64x2_t r8 = vmulq_f64(r4, r4);
        const float64x2_t a0 = vaddq_f64(v_one, r);
        const float64x2_t a1 = vaddq_f64(v_c2, vmulq_f64(r, v_c3));
        const float64x2_t a2 = vaddq_f64(v_c4, vmulq_f64(r, v_c5));
        const float64x2_t a3 = vaddq_f64(v_c6, vmulq_f64(r, v_c7));
        const float64x2_t a4 = vaddq_f64(v_c8, vmulq_f64(r, v_c9));
        const float64x2_t a5 = vaddq_f64(v_c10, vmulq_f64(r, v_c11));
        const float64x2_t a6 = vaddq_f64(v_c12, vmulq_f64(r, v_c13));
        const float64x2_t b0 = vaddq_f64(a0, vmulq_f64(r2, a1));
        const float64x2_t b1 = vaddq_f64(a2, vmulq_f64(r2, a3));
        const float64x2_t b2 = vaddq_f64(a4, vmulq_f64(r2, a5));
        const float64x2_t c0 = vaddq_f64(b0, vmulq_f64(r4, b1));
        const float64x2_t c1 = vaddq_f64(b2, vmulq_f64(r4, a6));
        const float64x2_t p = vaddq_f64(c0, vmulq_f64(r8, c1));
        const int64x2_t ki64 = vcvtq_s64_f64(k);
        const float64x2_t scale = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(ki64, v_bias), 52));
        vst1q_f64(out + i, vmulq_f64(p, scale));
    }
#endif

    for (; i < n; ++i) {
        out[i] = detm::exp_det(in[i]);
    }
}

// Compute out_p[k] = exp_det(z[k] + u[k] - mx) for k = 0..K-1 and return sum(out_p[k]).
inline double exp_det_shifted_sum(const double* __restrict z, const double* __restrict u,
                                  double mx, double* __restrict out_p, std::size_t K) noexcept {
    if (K <= 64U) {
        double tmp[64];
        if (u != nullptr) {
            for (std::size_t k = 0U; k < K; ++k) {
                tmp[k] = (z[k] + u[k]) - mx;
            }
        } else {
            for (std::size_t k = 0U; k < K; ++k) {
                tmp[k] = z[k] - mx;
            }
        }
        exp_det_array(tmp, out_p, K);
        double se = 0.0;
        for (std::size_t k = 0U; k < K; ++k) {
            se += out_p[k];
        }
        return se;
    }
    double se = 0.0;
    if (u != nullptr) {
        for (std::size_t k = 0U; k < K; ++k) {
            out_p[k] = detm::exp_det((z[k] + u[k]) - mx);
            se += out_p[k];
        }
    } else {
        for (std::size_t k = 0U; k < K; ++k) {
            out_p[k] = detm::exp_det(z[k] - mx);
            se += out_p[k];
        }
    }
    return se;
}

#if defined(MITER_SIMD_SSE2)
// Pure SSE2 branchless select: mask ? b : a (no SSE4.1 _mm_blendv_pd needed).
inline __m128d sse2_select_pd(__m128d a, __m128d b, __m128d mask) noexcept {
    return _mm_or_pd(_mm_and_pd(mask, b), _mm_andnot_pd(mask, a));
}

// Exact 2-lane pure SSE2 non-FMA translation of detm::log1p_det for finite x >= 0.
inline __m128d log1p_det_x2_sse2(__m128d x) noexcept {
    const __m128d one = _mm_set1_pd(1.0);
    const __m128d u = _mm_add_pd(one, x);
    const __m128i ui = _mm_castpd_si128(u);
    const __m128i mant_mask = _mm_set1_epi64x(0x000FFFFFFFFFFFFFULL);
    const __m128i exp_one = _mm_set1_epi64x(0x3FF0000000000000ULL);
    const __m128i k0 = _mm_sub_epi64(_mm_srli_epi64(ui, 52), _mm_set1_epi64x(1023));
    __m128d m = _mm_castsi128_pd(_mm_or_si128(_mm_and_si128(ui, mant_mask), exp_one));
    const __m128d big = _mm_cmpge_pd(m, _mm_set1_pd(detm::kSqrt2));
    m = sse2_select_pd(m, _mm_mul_pd(m, _mm_set1_pd(0.5)), big);
    const __m128i ki = _mm_add_epi64(k0, _mm_and_si128(_mm_castpd_si128(big), _mm_set1_epi64x(1)));
    const std::int64_t k_lo_i = static_cast<std::int64_t>(_mm_cvtsi128_si32(ki));
    const std::int64_t k_hi_i =
        static_cast<std::int64_t>(_mm_cvtsi128_si32(_mm_srli_si128(ki, 8)));
    const __m128d kd = _mm_set_pd(static_cast<double>(k_hi_i), static_cast<double>(k_lo_i));
    const __m128d f = _mm_sub_pd(m, one);
    const __m128d s = _mm_div_pd(f, _mm_add_pd(_mm_set1_pd(2.0), f));
    const __m128d z = _mm_mul_pd(s, s);
    const __m128d z2 = _mm_mul_pd(z, z);
    const __m128d z4 = _mm_mul_pd(z2, z2);
    const __m128d z8 = _mm_mul_pd(z4, z4);
    const __m128d e0 = _mm_add_pd(_mm_set1_pd(1.0 / 3.0), _mm_mul_pd(z, _mm_set1_pd(1.0 / 5.0)));
    const __m128d e1 = _mm_add_pd(_mm_set1_pd(1.0 / 7.0), _mm_mul_pd(z, _mm_set1_pd(1.0 / 9.0)));
    const __m128d e2 = _mm_add_pd(_mm_set1_pd(1.0 / 11.0), _mm_mul_pd(z, _mm_set1_pd(1.0 / 13.0)));
    const __m128d e3 = _mm_add_pd(_mm_set1_pd(1.0 / 15.0), _mm_mul_pd(z, _mm_set1_pd(1.0 / 17.0)));
    const __m128d e4 = _mm_add_pd(_mm_set1_pd(1.0 / 19.0), _mm_mul_pd(z, _mm_set1_pd(1.0 / 21.0)));
    const __m128d f0 = _mm_add_pd(e0, _mm_mul_pd(z2, e1));
    const __m128d f1 = _mm_add_pd(e2, _mm_mul_pd(z2, e3));
    const __m128d f2 = _mm_add_pd(e4, _mm_mul_pd(z2, _mm_set1_pd(1.0 / 23.0)));
    const __m128d p = _mm_add_pd(_mm_add_pd(f0, _mm_mul_pd(z4, f1)), _mm_mul_pd(z8, f2));
    const __m128d s2 = _mm_add_pd(s, s);
    const __m128d logm = _mm_add_pd(s2, _mm_mul_pd(s2, _mm_mul_pd(z, p)));
    const __m128d corr = _mm_div_pd(_mm_sub_pd(x, _mm_sub_pd(u, one)), u);
    return _mm_add_pd(_mm_mul_pd(kd, _mm_set1_pd(detm::kLn2Hi)),
                      _mm_add_pd(logm, _mm_add_pd(corr, _mm_mul_pd(kd, _mm_set1_pd(detm::kLn2Lo)))));
}

inline void sec_h_pair_sse2(double gl, double hl, double capl, double gr, double hr, double capr,
                            double sh_r, bool use_pade, double& sl_out, double& sr_out) noexcept {
    const __m128d gv = _mm_set_pd(std::fabs(gr), std::fabs(gl));
    const __m128d hv = _mm_set_pd(hr, hl);
    const __m128d r_g = _mm_mul_pd(_mm_set1_pd(sh_r), gv);
    const __m128d xv = _mm_div_pd(r_g, hv);
    __m128d sv;
    double x0 = 0.0;
    double x1 = 0.0;
    _mm_store_sd(&x0, xv);
    _mm_storeh_pd(&x1, xv);
    const __m128d zero = _mm_setzero_pd();
    const __m128d nz = _mm_cmpgt_pd(xv, zero);
    if (use_pade && std::max(x0, x1) <= 1.0) {
        const __m128d one = _mm_set1_pd(1.0);
        const __m128d num = _mm_add_pd(
            one, _mm_mul_pd(xv, _mm_add_pd(_mm_set1_pd(1.2), _mm_mul_pd(xv, _mm_set1_pd(0.3)))));
        const __m128d den = _mm_add_pd(
            one, _mm_mul_pd(xv, _mm_add_pd(_mm_set1_pd(0.7),
                                           _mm_mul_pd(xv, _mm_set1_pd(1.0 / 30.0)))));
        sv = _mm_mul_pd(hv, _mm_div_pd(num, den));
    } else {
        const __m128d lg = log1p_det_x2_sse2(xv);
        sv = _mm_div_pd(r_g, lg);
    }
    sv = sse2_select_pd(hv, sv, nz);
    const __m128d capv = _mm_set_pd(capr, capl);
    const __m128d over = _mm_cmpge_pd(sv, capv);
    sv = sse2_select_pd(sv, _mm_max_pd(capv, hv), over);
    _mm_store_sd(&sl_out, sv);
    _mm_storeh_pd(&sr_out, sv);
}
#endif

#if defined(MITER_SIMD_AVX2)
// 8-lane AVX2 fast integer division computing floor((d << 6) / R) (exact mirror of neon_bin4_u32).
inline __m256i avx2_bin8_u32(__m256i d, __m256i vM, __m256i vR) noexcept {
    const __m256i v1 = _mm256_set1_epi32(1);
    const __m256i ones = _mm256_set1_epi64x(-1);
    const __m256i d_hi = _mm256_srli_epi64(d, 32);
    const __m256i p_lo = _mm256_srli_epi64(_mm256_mul_epu32(d, vM), 32);
    const __m256i p_hi = _mm256_mul_epu32(d_hi, vM);
    const __m256i q = _mm256_blend_epi32(p_lo, p_hi, 0xAA);
    const __m256i q1 = _mm256_add_epi32(q, v1);
    const __m256i lhs_lo = _mm256_mul_epu32(q1, vR);
    const __m256i rhs_lo = _mm256_slli_epi64(_mm256_and_si256(d, _mm256_set1_epi64x(0xFFFFFFFFLL)), 6);
    const __m256i le_lo = _mm256_xor_si256(_mm256_cmpgt_epi64(lhs_lo, rhs_lo), ones);
    const __m256i q1_hi = _mm256_srli_epi64(q1, 32);
    const __m256i lhs_hi = _mm256_mul_epu32(q1_hi, vR);
    const __m256i rhs_hi = _mm256_slli_epi64(d_hi, 6);
    const __m256i le_hi = _mm256_xor_si256(_mm256_cmpgt_epi64(lhs_hi, rhs_hi), ones);
    const __m256i corr = _mm256_blend_epi32(le_lo, _mm256_slli_epi64(le_hi, 32), 0xAA);
    return _mm256_sub_epi32(q, corr);
}
#endif

} // namespace miter::simd_math
