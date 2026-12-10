#pragma once

// MITER_EXP_CTRREG=borders (research switch, off by default; notes/ctr_borders): regression CTRs
// on the binarized target, as CatBoost's default regression CTR "Borders" (catboost
// private/libs/options/cat_feature_options.cpp, catboost_options.cpp SetCtrDefaults): the target
// is cut at one border (TargetBorderCount = 1) chosen by MinEntropy (library/cpp/grid_creator:
// over the sorted distinct values with their counts, the cut minimising sum_bins c log c, i.e.
// the most balanced cut that respects ties; the border is the midpoint of the two values around
// it), and the TargetMean CTR then is the ordered, prior-shrunk share of rows with y > border,
// with the priors 0, 0.5, 1 (weight ctr_prior_weight) and uniform [0, 1] CTR borders: miter's
// binary path. One extreme y moves a category's share by at most one row, not by its size.
// Off (unset, "", "0", "off"): the regression CTR is the mean of the raw target, as before.
// Pure comparisons and detm::log_det: platform and thread-count independent.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/det_math.hpp"

namespace miter::exp_ctrreg {

/// True with MITER_EXP_CTRREG=borders; throws on an unknown value.
inline bool borders_from_env() {
    const char* v = std::getenv("MITER_EXP_CTRREG"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr) {
        return false;
    }
    const std::string s(v);
    if (s.empty() || s == "0" || s == "off") {
        return false;
    }
    if (s == "borders") {
        return true;
    }
    throw std::invalid_argument("MITER_EXP_CTRREG: unknown value '" + s + "' (borders | off)");
}

/// CatBoost's MinEntropy border with one border on y (unweighted counts of the distinct values):
/// the cut after the t-th distinct value minimising L ln(L + 1e-8) + R ln(R + 1e-8), the first t
/// on ties; returns (v_t + v_{t+1}) / 2. False when y has fewer than two distinct finite values.
inline bool min_entropy_border(std::span<const double> y, double& border) {
    std::vector<double> s;
    s.reserve(y.size());
    for (const double v : y) {
        if (std::isfinite(v)) {
            s.push_back(v);
        }
    }
    std::sort(s.begin(), s.end());
    std::vector<double> vals;
    std::vector<double> cum; // rows <= vals[t]
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (vals.empty() || s[i] != vals.back()) {
            vals.push_back(s[i]);
            cum.push_back(0.0);
        }
        cum.back() = static_cast<double>(i + 1U);
    }
    if (vals.size() < 2U) {
        return false;
    }
    const double n = static_cast<double>(s.size());
    auto pen = [](double w) { return w * detm::log_det(w + 1e-8); };
    std::size_t best_t = 0U;
    double best = pen(cum[0]) + pen(n - cum[0]);
    for (std::size_t t = 1; t + 1U < vals.size(); ++t) {
        const double e = pen(cum[t]) + pen(n - cum[t]);
        if (e < best) {
            best = e;
            best_t = t;
        }
    }
    border = 0.5 * vals[best_t] + 0.5 * vals[best_t + 1U];
    if (!(border > vals[best_t]) || !(border < vals[best_t + 1U])) {
        border = vals[best_t]; // adjacent doubles: y > border still separates them
    }
    return true;
}

/// out[i] = 1 if y[i] > border else 0.
inline void binarize(std::span<const double> y, double border, std::vector<double>& out) {
    out.resize(y.size());
    for (std::size_t i = 0; i < y.size(); ++i) {
        out[i] = (y[i] > border) ? 1.0 : 0.0;
    }
}

} // namespace miter::exp_ctrreg
