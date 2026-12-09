#include "data/quantizer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace miter {

namespace {

// kQ16MaxCode / (hi - lo) for hi > lo. When hi - lo overflows (finite values near +-DBL_MAX),
// the span is halved first, so the column keeps a linear scale instead of becoming constant.
// Finite spans take the plain division, unchanged.
double linear_scale(double lo, double hi) noexcept {
    const double span = hi - lo;
    if (std::isfinite(span)) {
        return static_cast<double>(kQ16MaxCode) / span;
    }
    return (0.5 * static_cast<double>(kQ16MaxCode)) / ((0.5 * hi) - (0.5 * lo));
}

bool knot_gaps_finite(const std::vector<double>& knots) noexcept {
    for (std::size_t i = 1U; i < knots.size(); ++i) {
        if (!std::isfinite(knots[i] - knots[i - 1U])) {
            return false;
        }
    }
    return true;
}

/**
 * Outlier guard of the linear map (audit 2026-12-05, DATA#1 / OBLIQUE#1). The 0.01% and 99.99%
 * clip quantiles exclude nothing below 10,000 rows (the type-7 quantile at 0.9999 lies between the
 * two largest values), so one extreme value set the scale and the other rows shared one or two
 * codes: the feature vanished for axis and oblique splits.
 *
 * The bulk is the values between the k-th smallest and the k-th largest, k = max(1, floor(1% of
 * n)), so at least the most extreme value on each side is outside it. Values more than
 * kQ16FenceWidths bulk widths beyond the bulk are outliers. Only when lo or hi lies past such a
 * fence does anything change: that end moves to the most extreme value inside the fence plus a
 * margin of 1/kQ16OutlierMarginDiv of the inside range, so the inside values spread over the codes
 * as in a clean column and the outliers saturate in the end code, apart from them. Columns whose lo
 * and hi are inside the fences keep their codes exactly; a bulk of zero width (a constant column
 * with rare other values) is left alone.
 */
void apply_outlier_fences(const std::vector<double>& sorted, double& lo, double& hi) {
    const std::size_t n = sorted.size();
    const std::size_t k = std::max<std::size_t>(
        1U, static_cast<std::size_t>(std::floor(kQ16BulkTail * static_cast<double>(n))));
    if (n < 2U * k + 2U) {
        return;
    }
    const double b_lo = sorted[k];
    const double b_hi = sorted[n - 1U - k];
    const double width = b_hi - b_lo;
    if (!(width > 0.0) || !std::isfinite(width)) {
        return;
    }
    const double fence_lo = b_lo - kQ16FenceWidths * width;
    const double fence_hi = b_hi + kQ16FenceWidths * width;
    const bool cut_lo = std::isfinite(fence_lo) && lo < fence_lo;
    const bool cut_hi = std::isfinite(fence_hi) && hi > fence_hi;
    if (!cut_lo && !cut_hi) {
        return;
    }
    // Most extreme values inside the fences (b_lo and b_hi are inside, so both exist).
    const double in_lo = cut_lo ? *std::lower_bound(sorted.begin(), sorted.end(), fence_lo) : lo;
    const double in_hi =
        cut_hi ? *(std::upper_bound(sorted.begin(), sorted.end(), fence_hi) - 1) : hi;
    const double margin = (in_hi - in_lo) / kQ16OutlierMarginDiv;
    if (cut_lo) {
        lo = in_lo - margin;
    }
    if (cut_hi) {
        hi = in_hi + margin;
    }
}

template <typename FloatT>
Q16Quantizer fit_strided_impl(const FloatT* data, std::size_t n, std::size_t stride,
                              QuantizerMode mode) {
    if (n == 0) {
        throw std::invalid_argument("Q16Quantizer::fit requires at least 1 row");
    }
    if (data == nullptr) {
        throw std::invalid_argument("Q16Quantizer::fit received null data pointer");
    }
    if (stride == 0) {
        throw std::invalid_argument("Q16Quantizer::fit requires stride >= 1");
    }
    if (mode == QuantizerMode::AutoDataset) {
        throw std::invalid_argument(
            "QuantizerMode::AutoDataset must be resolved per-dataset via Dataset::fit");
    }

    std::vector<double> vals;
    vals.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(data[i * stride]);
        if (std::isfinite(v)) {
            vals.push_back(v);
        }
    }

    if (vals.empty()) {
        return Q16Quantizer{0.0, 0.0, true, {}};
    }

    std::sort(vals.begin(), vals.end());

    double lo = quantile_type7_sorted(vals, kQ16QuantileLo);
    double hi = quantile_type7_sorted(vals, kQ16QuantileHi);
    if (hi == lo) {
        lo = vals.front();
        hi = vals.back();
    }

    if (hi <= lo) {
        return Q16Quantizer{lo, 0.0, true, {}};
    }
    apply_outlier_fences(vals, lo, hi);

    const double scale = linear_scale(lo, hi);
    // A span below about kQ16MaxCode / DBL_MAX (values near 1e-304 or smaller) has no finite
    // linear scale; such a column takes quantile knots, whose gaps stay finite, instead of
    // being treated as constant.
    const bool linear_ok = std::isfinite(scale) && scale > 0.0;

    Q16Quantizer linear{lo, linear_ok ? scale : 0.0, false, {}};
    if (linear_ok && mode == QuantizerMode::Linear) {
        return linear;
    }
    if (linear_ok && mode == QuantizerMode::Auto) {
        if (vals.size() < 64U) {
            return linear;
        }
        std::size_t min_span = kQ16MaxCode + 1U;
        double prev_q = quantile_type7_sorted(vals, 0.0);
        for (std::size_t s = 1U; s <= 16U; ++s) {
            const double cur_q = quantile_type7_sorted(vals, static_cast<double>(s) / 16.0);
            if (cur_q > prev_q) {
                const std::uint16_t u0 = linear.encode_u16(prev_q);
                const std::uint16_t u1 = linear.encode_u16(cur_q);
                const auto slice_span = static_cast<std::size_t>(u1 - u0);
                if (slice_span < min_span) {
                    min_span = slice_span;
                }
            }
            prev_q = cur_q;
        }
        if (min_span >= kQ16AutoMinSliceSpan) {
            return linear;
        }
    }

    std::vector<double> knots;
    knots.reserve(kQ16QuantileIntervals + 1U);
    for (std::size_t m = 0U; m <= kQ16QuantileIntervals; ++m) {
        const double q = quantile_type7_sorted(
            vals, static_cast<double>(m) / static_cast<double>(kQ16QuantileIntervals));
        if (knots.empty() || q > knots.back()) {
            knots.push_back(q);
        }
    }
    if (knots.size() <= 2U) {
        if (!(knots.back() > knots.front())) {
            return Q16Quantizer{knots.front(), 0.0, true, {}};
        }
        const double k_scale = linear_scale(knots.front(), knots.back());
        if (!std::isfinite(k_scale) || k_scale <= 0.0) {
            if (knots.size() == 2U && knot_gaps_finite(knots)) {
                return Q16Quantizer{knots.front(), 0.0, false, std::move(knots)};
            }
            return Q16Quantizer{knots.front(), 0.0, true, {}};
        }
        return Q16Quantizer{knots.front(), k_scale, false, {}};
    }
    if (!knot_gaps_finite(knots)) {
        // Neighbouring knots further apart than DBL_MAX: the linear scale handles that range.
        return linear_ok ? linear : Q16Quantizer{knots.front(), 0.0, true, {}};
    }
    return Q16Quantizer{knots.front(), 0.0, false, std::move(knots)};
}

} // namespace

double quantile_type7_sorted(std::span<const double> sorted, double q) {
    if (sorted.empty()) {
        throw std::invalid_argument("quantile_type7_sorted requires a non-empty span");
    }
    if (!(q >= 0.0 && q <= 1.0)) {
        throw std::invalid_argument("quantile_type7_sorted requires q in [0, 1]");
    }
    if (sorted.size() == 1) {
        return sorted[0];
    }

    const double pos = q * static_cast<double>(sorted.size() - 1);
    const auto lo_idx = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi_idx = std::min(lo_idx + 1, sorted.size() - 1);
    const double frac = pos - static_cast<double>(lo_idx);
    const double a = sorted[lo_idx];
    const double b = sorted[hi_idx];
    if (a == b || frac == 0.0) {
        return a;
    }
    const double gap = b - a;
    if (!std::isfinite(gap)) {
        // b - a overflows only for finite values near +-DBL_MAX; interpolate without it.
        return (a * (1.0 - frac)) + (b * frac);
    }
    return a + frac * gap;
}

Q16Quantizer Q16Quantizer::fit(std::span<const double> values, QuantizerMode mode) {
    return fit_strided_impl(values.data(), values.size(), 1, mode);
}

Q16Quantizer Q16Quantizer::fit_strided(const double* data, std::size_t n, std::size_t stride,
                                       QuantizerMode mode) {
    return fit_strided_impl(data, n, stride, mode);
}

Q16Quantizer Q16Quantizer::fit_strided(const float* data, std::size_t n, std::size_t stride,
                                       QuantizerMode mode) {
    return fit_strided_impl(data, n, stride, mode);
}

std::uint16_t Q16Quantizer::encode_u16(double x) const noexcept {
    if (std::isnan(x)) {
        return kQ16NanCode;
    }
    if (is_constant) {
        return 0;
    }
    const auto max_code_d = static_cast<double>(kQ16MaxCode);
    if (!knots.empty()) {
        if (x <= knots.front()) {
            return 0;
        }
        if (x >= knots.back()) {
            return kQ16MaxCode;
        }
        const auto it = std::upper_bound(knots.begin(), knots.end(), x);
        const auto idx = static_cast<std::size_t>(it - knots.begin()) - 1U;
        const double denom = knots[idx + 1U] - knots[idx];
        const double frac = std::clamp((denom > 0.0) ? ((x - knots[idx]) / denom) : 0.0, 0.0, 1.0);
        const double m_inv = max_code_d / static_cast<double>(knots.size() - 1U);
        const double pos = (static_cast<double>(idx) + frac) * m_inv;
        const double rounded = std::floor(pos + 0.5);
        if (rounded <= 0.0) {
            return 0;
        }
        if (rounded >= max_code_d) {
            return kQ16MaxCode;
        }
        return static_cast<std::uint16_t>(rounded);
    }

    const double v = (x - lo) * scale;
    if (v <= 0.0) {
        return 0;
    }
    if (v >= max_code_d) {
        return kQ16MaxCode;
    }

    // Use floor(v + 0.5) explicitly per frozen spec (independent of FP rounding mode).
    const double rounded = std::floor(v + 0.5);
    if (rounded <= 0.0) {
        return 0;
    }
    if (rounded >= max_code_d) {
        return kQ16MaxCode;
    }
    return static_cast<std::uint16_t>(rounded);
}

std::int32_t Q16Quantizer::encode_fine(double x) const noexcept {
    if (std::isnan(x)) {
        return kOblFineNanCode;
    }
    constexpr std::int32_t kFineOffset = kQ16CodeOffset * kOblFineScale;
    if (is_constant) {
        return -kFineOffset;
    }
    const double fine = static_cast<double>(kOblFineScale);
    const double max_fine_d = static_cast<double>(kQ16MaxCode) * fine;
    double v = 0.0;
    if (!knots.empty()) {
        if (x <= knots.front()) {
            return -kFineOffset;
        }
        if (x >= knots.back()) {
            return static_cast<std::int32_t>(kQ16MaxCode) * kOblFineScale - kFineOffset;
        }
        const auto it = std::upper_bound(knots.begin(), knots.end(), x);
        const auto idx = static_cast<std::size_t>(it - knots.begin()) - 1U;
        const double denom = knots[idx + 1U] - knots[idx];
        const double frac = std::clamp((denom > 0.0) ? ((x - knots[idx]) / denom) : 0.0, 0.0, 1.0);
        const double m_inv =
            static_cast<double>(kQ16MaxCode) / static_cast<double>(knots.size() - 1U);
        v = (static_cast<double>(idx) + frac) * m_inv * fine;
    } else {
        v = (x - lo) * scale * fine;
    }
    // Same order of checks as encode_u16 (v <= 0 first), so NaN-free inputs never reach the cast
    // out of range.
    if (v <= 0.0) {
        return -kFineOffset;
    }
    if (v >= max_fine_d) {
        return static_cast<std::int32_t>(kQ16MaxCode) * kOblFineScale - kFineOffset;
    }
    const double rounded = std::floor(v + 0.5);
    if (rounded >= max_fine_d) {
        return static_cast<std::int32_t>(kQ16MaxCode) * kOblFineScale - kFineOffset;
    }
    return static_cast<std::int32_t>(rounded) - kFineOffset;
}

} // namespace miter
