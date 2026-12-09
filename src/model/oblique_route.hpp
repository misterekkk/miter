#pragma once

#include <miter/model.hpp>

#include <cstdint>

#include "data/quantizer.hpp"

namespace miter {

/// MITER_EXP_BRD=oblnan0: the side of a k <= 3 oblique node with `oblique_nan_fill` for the row's
/// signed codes c[0..k) (kQ16SignedNanCode = NaN): true = left. A NaN input takes its fill code
/// (its z = 0 point) in the exact int32 projection; a row with all k inputs NaN goes the
/// nan_go_left way. The training partition (symmetric_tree.cpp) routes with the same rule.
inline bool oblique_fill_goes_left(const Node& nd, const std::int16_t* c) noexcept {
    std::int32_t acc = 0;
    unsigned nn = 0U;
    for (std::uint8_t q = 0; q < nd.oblique_k; ++q) {
        std::int32_t x = c[q];
        if (x == kQ16SignedNanCode) {
            ++nn;
            x = nd.oblique_fill[q];
        }
        acc += static_cast<std::int32_t>(nd.oblique_weights[q]) * x;
    }
    return (nn == nd.oblique_k) ? nd.nan_go_left : (acc < nd.threshold_i32);
}

/// MITER_EXP_BRD=oblfine: the exact int64 projection of k <= 3 fine codes c[0..k)
/// (kOblFineNanCode = NaN). With `nan_fill` a NaN input takes fill[q] * 2^8 (its z = 0 point) and
/// the row is missing only when all k inputs are NaN; without it any NaN input makes the row
/// missing. Returns false for a missing row. The split search (symmetric_oblique.cpp), the
/// training partition and the evaluator all project through this function.
inline bool oblique_fine_project(const std::int32_t* c, const std::int16_t* w,
                                 const std::int16_t* fill, std::uint8_t k, bool nan_fill,
                                 std::int64_t& acc) noexcept {
    acc = 0;
    unsigned nn = 0U;
    for (std::uint8_t q = 0; q < k; ++q) {
        std::int64_t x = c[q];
        if (c[q] == kOblFineNanCode) {
            if (!nan_fill) {
                return false;
            }
            ++nn;
            x = static_cast<std::int64_t>(fill[q]) * kOblFineScale;
        }
        acc += static_cast<std::int64_t>(w[q]) * x;
    }
    return nn < k;
}

/// MITER_EXP_BRD=oblfine: the side of an `oblique_fine` node for the row's fine codes c[0..k):
/// true = left.
inline bool oblique_fine_goes_left(const Node& nd, const std::int32_t* c) noexcept {
    std::int64_t acc = 0;
    if (!oblique_fine_project(c, nd.oblique_weights, nd.oblique_fill, nd.oblique_k,
                              nd.oblique_nan_fill, acc)) {
        return nd.nan_go_left;
    }
    return acc < nd.oblique_threshold_i64;
}

} // namespace miter
