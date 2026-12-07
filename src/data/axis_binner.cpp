#include "data/axis_binner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "data/quantizer.hpp"

namespace miter {

namespace {

/**
 * np.quantile(sorted, q, method="linear") bit for bit (numpy 2.x `_quantile`):
 *   virtual index vi = (n - 1) * q (`_QuantileMethods["linear"]`), prev = floor(vi) (clamped to the
 * ends), gamma = vi - prev, and the two-sided `_lerp` (a + d*g for g < 0.5, b - d*(1 - g)
 * otherwise). Requires -ffp-contract=off (set in CMake).
 */
template <typename SortedAt>
double quantile_numpy_linear(std::size_t n, double q, const SortedAt& sorted_at) {
    const double vi = static_cast<double>(n - 1U) * q;
    if (vi >= static_cast<double>(n - 1U)) {
        return sorted_at(n - 1U);
    }
    if (vi < 0.0) {
        return sorted_at(0U);
    }
    const double prev = std::floor(vi);
    const auto prev_idx = static_cast<std::size_t>(prev);
    const double a = sorted_at(prev_idx);
    const double b = sorted_at(prev_idx + 1U);
    const double gamma = vi - prev;
    const double d = b - a;
    return (gamma >= 0.5) ? (b - d * (1.0 - gamma)) : (a + d * gamma);
}

/// LightGBM's `min_data_in_bin` default: a distinct value gets its own bin only if the bin and
/// the rest of the bin it is cut from keep at least this many rows.
constexpr std::size_t kMinRowsPerValueBin = 3U;

/**
 * Columns with at most max_bin distinct codes: give each distinct code its own bin, as LightGBM
 * does (bin.cpp, GreedyFindBin with num_distinct_values <= max_bin; min_data_in_bin = 3). The
 * quantile edges place a border only where a value holds about 1/max_bin of the rows, so a 0/1
 * flag on 0.3% of the rows had a single bin and no axis split could use it (audit 2026-12-05,
 * DATA#2). Existing edges are kept as they are (columns whose values are already apart keep
 * identical edges); a border is added at a distinct code that has none when both sides of the cut
 * keep at least kMinRowsPerValueBin rows. `run_end[j]` is the cumulative row count up to and
 * including the j-th distinct code `run_code[j]`.
 */
void add_rare_value_edges(const std::vector<std::size_t>& run_end,
                          const std::vector<std::uint16_t>& run_code,
                          std::vector<std::uint16_t>& edges) {
    const std::size_t m = run_code.size();
    // has_edge[j]: some edge e has run_code[j-1] < e <= run_code[j] (a border between j-1 and j).
    std::vector<std::uint8_t> has_edge(m, 0U);
    {
        std::size_t j = 1U;
        for (const std::uint16_t e : edges) {
            while (j < m && run_code[j] < e) {
                ++j;
            }
            if (j < m && run_code[j - 1U] < e) {
                has_edge[j] = 1U;
            }
        }
    }
    const auto rows_before = [&](std::size_t j) {
        return j == 0U ? std::size_t{0} : run_end[j - 1U];
    };
    std::vector<std::uint16_t> added;
    std::size_t bin_start = 0U; // rows before the current bin
    std::size_t next_edge = 1U; // first j >= current with has_edge[j], or m
    for (std::size_t j = 1U; j < m; ++j) {
        if (has_edge[j] != 0U) {
            bin_start = rows_before(j);
            continue;
        }
        if (next_edge <= j) {
            next_edge = j + 1U;
            while (next_edge < m && has_edge[next_edge] == 0U) {
                ++next_edge;
            }
        }
        const std::size_t left = rows_before(j) - bin_start;
        const std::size_t right = rows_before(next_edge) - rows_before(j);
        if (left >= kMinRowsPerValueBin && right >= kMinRowsPerValueBin) {
            added.push_back(run_code[j]);
            bin_start = rows_before(j);
        }
    }
    if (!added.empty()) {
        edges.insert(edges.end(), added.begin(), added.end());
        std::sort(edges.begin(), edges.end());
    }
}

/**
 * Removes every edge whose bin below it holds no training code (an edge at or below the smallest
 * code, or a second edge between the same two distinct codes). The partition of the training rows
 * is unchanged and at most `run_code.size() - 1` edges remain. Called only when the rare-value
 * edges pushed the count past max_bin - 1: a quantile edge at the smallest code (a column whose
 * minimum holds more than 1/max_bin of the rows) plus a border at each of max_bin distinct codes
 * gave max_bin edges, 256 bins, a NaN bin that wrapped to 0 in uint8 and histograms one bin past
 * their 256-bin buffers (outside audit 2026-12-07, Bug 1). Other columns keep their edges.
 */
void drop_empty_bin_edges(const std::vector<std::uint16_t>& run_code,
                          std::vector<std::uint16_t>& edges) {
    std::vector<std::uint16_t> kept;
    kept.reserve(edges.size());
    std::size_t j = 0U; // first distinct code >= the previous kept edge
    for (const std::uint16_t e : edges) {
        // The bin [previous kept edge, e) holds a code iff run_code[j] < e.
        if (j < run_code.size() && run_code[j] < e) {
            kept.push_back(e);
            while (j < run_code.size() && run_code[j] < e) {
                ++j;
            }
        }
    }
    edges = std::move(kept);
}

} // namespace

AxisBinner AxisBinner::fit(std::span<const std::uint16_t> codes, int max_bin) {
    if (codes.empty()) {
        throw std::invalid_argument("AxisBinner::fit requires at least 1 row");
    }
    if (max_bin < 2 || max_bin > 255) {
        throw std::invalid_argument("AxisBinner::fit requires max_bin in [2, 255]");
    }

    std::vector<std::uint32_t> counts(static_cast<std::size_t>(kQ16MaxCode) + 1U, 0U);
    std::size_t nan_count = 0;
    for (const std::uint16_t c : codes) {
        if (c == kQ16NanCode) {
            ++nan_count;
        } else {
            ++counts[c];
        }
    }

    std::size_t n_valid = 0;
    std::size_t n_distinct = 0;
    for (std::uint32_t u = 0; u <= kQ16MaxCode; ++u) {
        n_valid += counts[u];
        n_distinct += (counts[u] > 0U) ? 1U : 0U;
    }

    AxisBinner binner;
    binner.has_nan = (nan_count > 0);
    if (n_distinct <= 1U) {
        binner.num_bins = 1;
        return binner;
    }

    // Sorted non-NaN codes as (cumulative end index, code) runs, for order statistics.
    std::vector<std::size_t> run_end;
    std::vector<std::uint16_t> run_code;
    run_end.reserve(n_distinct);
    run_code.reserve(n_distinct);
    std::size_t cum = 0;
    for (std::uint32_t u = 0; u <= kQ16MaxCode; ++u) {
        if (counts[u] > 0U) {
            cum += counts[u];
            run_end.push_back(cum);
            run_code.push_back(static_cast<std::uint16_t>(u));
        }
    }
    const auto sorted_at = [&](std::size_t idx) -> double {
        const auto it = std::upper_bound(run_end.begin(), run_end.end(), idx);
        return static_cast<double>(run_code[static_cast<std::size_t>(it - run_end.begin())]);
    };

    // Research rule (prototype `_fit_binning`): edges = np.unique(np.quantile(u, qs)) with
    // qs = np.linspace(0, 1, max_bin + 1)[1:-1]; bin(u) = searchsorted(edges, u, side="right").
    // For integer codes, `u >= e` <=> `u >= ceil(e)`, so the integer thresholds are
    // unique(ceil(e)); distinct float edges with the same ceil only bound bins that contain no
    // integer code, so the partition of every possible input is identical to the prototype's.
    const double step = 1.0 / static_cast<double>(max_bin); // np.linspace: i * (delta / div)
    binner.edges.reserve(static_cast<std::size_t>(max_bin) - 1U);
    for (int i = 1; i < max_bin; ++i) {
        const double q = static_cast<double>(i) * step;
        const double e = quantile_numpy_linear(n_valid, q, sorted_at);
        const auto t = static_cast<std::uint16_t>(std::ceil(e));
        if (binner.edges.empty() || t > binner.edges.back()) {
            binner.edges.push_back(t);
        }
    }
    if (n_distinct <= static_cast<std::size_t>(max_bin)) {
        add_rare_value_edges(run_end, run_code, binner.edges);
        if (binner.edges.size() > static_cast<std::size_t>(max_bin) - 1U) {
            drop_empty_bin_edges(run_code, binner.edges);
        }
    }
    if (binner.edges.size() > static_cast<std::size_t>(max_bin) - 1U) {
        throw std::logic_error("AxisBinner::fit: more than max_bin bins");
    }
    binner.num_bins = static_cast<std::uint16_t>(binner.edges.size() + 1U);
    return binner;
}

std::uint8_t AxisBinner::bin(std::uint16_t u) const noexcept {
    if (u == kQ16NanCode) {
        return nan_bin();
    }
    const auto it = std::upper_bound(edges.begin(), edges.end(), u);
    return static_cast<std::uint8_t>(it - edges.begin());
}

void AxisBinner::transform(std::span<const std::uint16_t> codes, std::uint8_t* out) const noexcept {
    const std::size_t n = codes.size();
    if (n < 4096U) {
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = bin(codes[i]);
        }
        return;
    }

    // Build an exact 64K lookup table (heap-allocated to keep OpenMP worker stacks small).
    std::vector<std::uint8_t> lut(65536U);
    std::size_t cur = 0U;
    for (std::size_t b = 0; b < edges.size(); ++b) {
        const std::size_t next_u = std::min<std::size_t>(edges[b], kQ16NanCode);
        if (next_u > cur) {
            std::fill(lut.begin() + static_cast<std::ptrdiff_t>(cur),
                      lut.begin() + static_cast<std::ptrdiff_t>(next_u),
                      static_cast<std::uint8_t>(b));
            cur = next_u;
        }
    }
    const std::uint8_t last_bin = static_cast<std::uint8_t>(edges.size());
    std::fill(lut.begin() + static_cast<std::ptrdiff_t>(cur),
              lut.begin() + static_cast<std::ptrdiff_t>(kQ16NanCode), last_bin);
    lut[kQ16NanCode] = nan_bin();

    const std::uint16_t* src = codes.data();
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = lut[src[i]];
    }
}

} // namespace miter
