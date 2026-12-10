#pragma once

#include <miter/params.hpp>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "core/histogram.hpp"
#include "data/dataset.hpp"
#include "util/aligned_buffer.hpp"
#include "util/fast_div.hpp"

namespace miter {

inline constexpr int kObliqueBins = 64;
inline constexpr int kObliqueWeightScale = 16384; // 2^14
inline constexpr int kObliqueMaxK = 8;
inline constexpr std::size_t kObliqueScratchLimitInts = 8'000'000U; // ~32 MB
inline constexpr std::size_t kObliqueMicroBlock = 256U;

std::int16_t round_half_away_i16(double v) noexcept;
bool quantize_oblique_weights(const double* w, int k, std::int16_t* wq) noexcept;

inline std::uint8_t oblique_bin_index(std::int64_t p, std::int64_t pmin,
                                      std::int64_t range) noexcept {
    return static_cast<std::uint8_t>(((p - pmin) * static_cast<std::int64_t>(kObliqueBins)) /
                                     range);
}

inline std::int64_t oblique_bin_threshold(std::int64_t pmin, std::int64_t range, int b) noexcept {
    return pmin + ((static_cast<std::int64_t>(b + 1) * range +
                    static_cast<std::int64_t>(kObliqueBins - 1)) /
                   static_cast<std::int64_t>(kObliqueBins));
}

/// MITER_EXP_OBL_QBINS (research switch, off by default): equal-count bin edges for an oblique
/// projection instead of kObliqueBins equal-width bins. `sorted` holds the node's v >= 1 valid
/// projections in ascending order. Edge i (1..kObliqueBins-1) is sorted[i * v / kObliqueBins], kept
/// when it is above the minimum and the previous edge (ties collapse); the rest are `pad` (> every
/// value). A value p falls in bin upper_bound(edges, p), so a split after bin b is "p < edges[b]",
/// the same threshold form as the equal-width bins: the model stores it unchanged.
inline void oblique_equal_count_edges(const std::int64_t* sorted, std::size_t v, std::int64_t pad,
                                      std::int64_t* edges) noexcept {
    std::size_t ne = 0U;
    for (std::size_t i = 1U; i < static_cast<std::size_t>(kObliqueBins); ++i) {
        const std::int64_t e = sorted[(i * v) / static_cast<std::size_t>(kObliqueBins)];
        if (e > sorted[0] && (ne == 0U || e > edges[ne - 1U])) {
            edges[ne++] = e;
        }
    }
    for (; ne < static_cast<std::size_t>(kObliqueBins - 1); ++ne) {
        edges[ne] = pad;
    }
}

inline std::uint8_t oblique_qbin_index(const std::int64_t* edges, std::int64_t p) noexcept {
    return static_cast<std::uint8_t>(std::upper_bound(edges, edges + (kObliqueBins - 1), p) -
                                     edges);
}

/// MSD radix selection: afterwards a[i] for every global position i in ranks[ra..rb) (ascending,
/// within [off, off + n)) holds the value a full ascending sort of a[0, n) would put there. Digits
/// are 8 bits of (x - vmin) from bit `shift` down; buckets that hold no requested rank are left
/// unsorted, buckets of at most 64 values are sorted (one rank: nth_element). `tmp` is scratch of n
/// values.
inline void oblique_radix_select(std::int64_t* a, std::int64_t* tmp, std::size_t n, std::size_t off,
                                 const std::size_t* ranks, std::size_t ra, std::size_t rb,
                                 std::int64_t vmin, unsigned shift) noexcept {
    if (ra >= rb || n < 2U) {
        return;
    }
    if (n <= 64U) {
        if (rb - ra == 1U) {
            std::nth_element(a, a + (ranks[ra] - off), a + n);
        } else {
            std::sort(a, a + n);
        }
        return;
    }
    const auto digit = [vmin, shift](std::int64_t x) {
        return static_cast<std::size_t>((static_cast<std::uint64_t>(x - vmin) >> shift) & 255U);
    };
    std::size_t start[257] = {};
    for (std::size_t i = 0U; i < n; ++i) {
        ++start[digit(a[i]) + 1U];
    }
    for (std::size_t b = 0U; b < 256U; ++b) {
        start[b + 1U] += start[b];
    }
    const unsigned next = (shift > 8U) ? shift - 8U : 0U;
    if (start[digit(a[0]) + 1U] - start[digit(a[0])] == n) {
        // One bucket holds everything: go one digit down without moving values.
        if (shift > 0U) {
            oblique_radix_select(a, tmp, n, off, ranks, ra, rb, vmin, next);
        }
        return;
    }
    std::size_t pos[256];
    std::memcpy(pos, start, sizeof(pos));
    for (std::size_t i = 0U; i < n; ++i) {
        tmp[pos[digit(a[i])]++] = a[i];
    }
    std::memcpy(a, tmp, n * sizeof(std::int64_t));
    if (shift == 0U) {
        return; // every bucket holds one value
    }
    std::size_t r = ra;
    for (std::size_t b = 0U; b < 256U && r < rb; ++b) {
        const std::size_t hi = off + start[b + 1U];
        const std::size_t r0 = r;
        while (r < rb && ranks[r] < hi) {
            ++r;
        }
        if (r > r0) {
            oblique_radix_select(a + start[b], tmp + start[b], start[b + 1U] - start[b],
                                 off + start[b], ranks, r0, r, vmin, next);
        }
    }
}

/// oblique_equal_count_edges on unsorted values: the same edges (order statistics, found by
/// oblique_radix_select instead of a sort). `vals` (v >= 1 values in [vmin, vmax]) is reordered;
/// `tmp` is scratch of v values.
inline void oblique_equal_count_edges_unsorted(std::int64_t* vals, std::int64_t* tmp, std::size_t v,
                                               std::int64_t vmin, std::int64_t vmax,
                                               std::int64_t pad, std::int64_t* edges) noexcept {
    constexpr auto kE = static_cast<std::size_t>(kObliqueBins - 1);
    std::size_t ranks[kE];
    for (std::size_t i = 1U; i <= kE; ++i) {
        ranks[i - 1U] = (i * v) / static_cast<std::size_t>(kObliqueBins);
    }
    const auto width =
        static_cast<unsigned>(std::bit_width(static_cast<std::uint64_t>(vmax - vmin)));
    oblique_radix_select(vals, tmp, v, 0U, ranks, 0U, kE, vmin, (width > 8U) ? width - 8U : 0U);
    std::size_t ne = 0U;
    for (std::size_t i = 0U; i < kE; ++i) {
        const std::int64_t e = vals[ranks[i]];
        if (e > vmin && (ne == 0U || e > edges[ne - 1U])) {
            edges[ne++] = e;
        }
    }
    for (; ne < kE; ++ne) {
        edges[ne] = pad;
    }
}

/// oblique_qbin_index as a branchless binary search: `edges64` is the kObliqueBins - 1 edges
/// followed by one value above every p (the pad). Same index as upper_bound over the edges.
inline std::uint8_t oblique_qbin_index64(const std::int64_t* edges64, std::int64_t p) noexcept {
    static_assert(kObliqueBins == 64, "six halving steps");
    std::size_t pos = 0U;
    pos += (edges64[pos + 31U] <= p) ? 32U : 0U;
    pos += (edges64[pos + 15U] <= p) ? 16U : 0U;
    pos += (edges64[pos + 7U] <= p) ? 8U : 0U;
    pos += (edges64[pos + 3U] <= p) ? 4U : 0U;
    pos += (edges64[pos + 1U] <= p) ? 2U : 0U;
    pos += (edges64[pos] <= p) ? 1U : 0U;
    return static_cast<std::uint8_t>(pos);
}

struct ObliqueSplitCandidate {
    double gain = -std::numeric_limits<double>::infinity();
    std::uint8_t k = 0;
    std::uint32_t features[kObliqueMaxK] = {};
    std::uint32_t num_indices[kObliqueMaxK] = {};
    std::int16_t weights[kObliqueMaxK] = {};
    std::int64_t threshold = 0;
    bool nan_go_left = true;
    bool valid = false;
    // MITER_EXP_BRD=obl: the distinct hybrid edges the scan tried (the family's cut count for A1 /
    // B2, as an axis feature's a1_codes - 1); 0 = kObliqueBins - 1 (every other path).
    std::uint32_t n_cuts = 0U;
    // MITER_EXP_BRD=oblnan0: a NaN input takes fill[q] (its code at z = 0) inside the projection;
    // only a row with all k inputs NaN goes to the missing side (nan_go_left).
    bool nan_fill = false;
    std::int16_t fill[kObliqueMaxK] = {};
    // MITER_EXP_BRD=oblfine (k <= 3): weights x 24-bit fine codes (fill[q] counts as fill[q] *
    // 2^8); threshold is on that int64 scale.
    bool fine = false;
};

struct ObliqueCandMeta {
    std::uint32_t fn[3] = {};
    std::int16_t w[3] = {};
    std::uint16_t uf[3] = {};
    std::uint8_t k = 0;
    std::uint8_t has_nan = 0;
};

struct ObliqueScratch {
    std::vector<std::uint32_t> eligible_features;
    std::vector<std::uint32_t> eligible_num_indices;
    std::vector<std::uint8_t> num_has_nan;
    std::size_t max_m = 0;
    // Candidates drawn per node in the current tree (== max_m unless feature_fraction < 1).
    std::size_t cur_m = 0;
    // Full eligible pool (set once in prepare); eligible_* above is the per-tree view.
    std::vector<std::uint32_t> all_eligible_features;
    std::vector<std::uint32_t> all_eligible_num_indices;
    std::size_t max_chunks = 0;
    std::size_t max_used_feats = 0;
    std::size_t max_threads = 1;

    AlignedBuffer<std::int32_t> proj_buf;
    AlignedBuffer<HistBin> hists;
    AlignedBuffer<HistBin> wave_hists;
    AlignedBuffer<std::int16_t> thread_feat_buf;
    std::vector<const std::int16_t*> thread_col_ptrs;

    std::vector<ObliqueCandMeta> cand_meta;
    std::vector<std::uint8_t> cand_k;
    std::vector<std::uint32_t> cand_num_idx;
    std::vector<std::uint32_t> cand_feat;
    std::vector<std::int16_t> cand_w;
    std::vector<std::uint8_t> cand_has_nan;
    std::vector<std::uint32_t> used_num_feats;
    std::vector<std::int32_t> num_to_used;

    std::vector<std::int32_t> cand_pmin;
    std::vector<std::int32_t> cand_pmax;
    std::vector<std::int32_t> cand_valid_cnt;
    std::vector<double> cand_g_nan;
    std::vector<double> cand_h_nan;
    std::vector<std::int32_t> cand_c_nan;

    std::vector<std::int32_t> chunk_pmin;
    std::vector<std::int32_t> chunk_pmax;
    std::vector<std::int32_t> chunk_valid_cnt;
    std::vector<double> chunk_g_nan;
    std::vector<double> chunk_h_nan;
    std::vector<std::int32_t> chunk_c_nan;

    std::vector<std::uint32_t> active_cands;
    std::vector<std::int64_t> active_ranges;
    std::vector<FastDiv64> active_divs;
    std::vector<ObliqueSplitCandidate> i64_candidates;

    // MITER_EXP_QB=dual: per dataset feature, the input feature it codes (a dual copy's source,
    // else the feature itself); empty without dual copies.
    std::vector<std::uint32_t> feature_group;
    // MITER_EXP_BRD=obldual0 (set before prepare): the dual copies (quantile codes) are left out
    // of the projection pool, so p_e and m = m_mult ceil(sqrt(p_e)) count the input features only.
    bool exclude_dual = false;

    /// MITER_EXP_QB=dual: a projection never combines a feature with its own dual copy (both code
    /// the same column; outside audit 2026-12-07, Bug 7: 2 of 16 chosen oblique splits on 10
    /// skewed features were such self-pairs). A pick that shares its input feature with an
    /// earlier pick is re-drawn from the same candidate's stream; false if no valid set was found
    /// in 64 draws (the candidate is skipped). Without dual copies nothing is drawn or changed.
    template <class Rng>
    bool separate_dual_pairs(std::uint32_t* picked, std::size_t k, std::size_t p_elig,
                             Rng& rng) const noexcept {
        if (feature_group.empty()) {
            return true;
        }
        const auto grp = [&](std::uint32_t e) { return feature_group[eligible_features[e]]; };
        for (std::size_t q = 1U; q < k; ++q) {
            const auto clash = [&](std::uint32_t e) {
                for (std::size_t r = 0U; r < q; ++r) {
                    if (picked[r] == e || grp(picked[r]) == grp(e)) {
                        return true;
                    }
                }
                return false;
            };
            int tries = 0;
            while (clash(picked[q])) {
                if (++tries > 64) {
                    return false;
                }
                picked[q] = static_cast<std::uint32_t>(rng.next_u64() % p_elig);
            }
        }
        return true;
    }

    /// positions_per_row: MITER_EXP_MC=shex grows on that many stacked copies of each row (the
    /// row-position buffers and chunk counts scale with it); 1 otherwise.
    void prepare(const Dataset& ds, const Params& params, std::size_t positions_per_row = 1U);

    /// Restrict the projection pool to features with selected[feature] != 0 and recompute cur_m
    /// (m_mult * ceil(sqrt(p_eligible))), as the plan's p_eligible "after feature_fraction".
    void restrict_pool(const std::vector<std::uint8_t>& selected, const Params& params);
};

ObliqueSplitCandidate find_best_oblique_split(const Dataset& ds, const std::int16_t* codes_base,
                                              std::size_t leaf_code_offset, bool is_contiguous_leaf,
                                              const std::uint32_t* leaf_rows, std::size_t n_leaf,
                                              const float* g_seq, const float* h_seq,
                                              double parent_g, double parent_h,
                                              std::int32_t parent_c, std::size_t tree_index,
                                              std::uint32_t node_id, const Params& params,
                                              ObliqueScratch& scratch) noexcept;

} // namespace miter
