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

} // namespace miter
