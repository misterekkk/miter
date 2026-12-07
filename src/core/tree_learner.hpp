#pragma once

#include <miter/model.hpp>
#include <miter/params.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/histogram.hpp"
#include "core/oblique.hpp"
#include "core/symmetric_tree.hpp"
#include "data/dataset.hpp"
#include "util/aligned_buffer.hpp"

namespace miter {

struct TreeWorkspace {
    FeatureHistLayout layout;
    HistPool pool;
    ObliqueScratch oblique;
    SymmetricWorkspace sym;
    AlignedBuffer<HistBin> axis_wave_hists;
    std::vector<std::uint32_t> row_indices;
    std::vector<std::uint32_t> tmp_left;
    std::vector<std::uint32_t> tmp_right;
    std::vector<std::uint8_t> split_flags;
    std::vector<double> chunk_g;
    std::vector<double> chunk_h;
    std::vector<std::uint32_t> chunk_left_counts;
    std::vector<std::uint32_t> chunk_left_offs;
    std::vector<std::uint32_t> chunk_right_offs;
    std::vector<float> g_ordered;
    std::vector<float> h_ordered;
    // honest_min_depth as resolved for this fit (kHonestOff or 0..8; "auto" already applied).
    int honest_min_depth = kHonestOff;
    // MITER_EXP_EBCAT on leaf-wise trees (read once per fit), and the current tree's noise
    // variance v = sum g^2 / sum h over its rows (-1 = off). Symmetric trees use sym.ebcat.
    bool ebcat = false;
    bool ebcat_smooth = false; // its "smooth" token
    double ebcat_v = -1.0;

    // Leaf-contiguous working buffers for large datasets (bagging_fraction == 1.0): eliminates
    // scattered row_indices gathers across tree depth while preserving exact row ordering.
    AlignedBuffer<float> work_g;
    AlignedBuffer<float> work_h;
    AlignedBuffer<float> work_f32_tmp_l;
    AlignedBuffer<float> work_f32_tmp_r;
    AlignedBuffer<std::int16_t> work_codes;
    AlignedBuffer<std::int16_t> work_col_tmp;
    std::size_t work_code_threads = 1;

    // feature_fraction: full active lists (the layout's lists are narrowed per tree).
    std::vector<std::uint32_t> base_active_features;
    std::vector<std::uint32_t> base_active_num_features;
    std::vector<std::uint32_t> base_active_cat_features;
    std::vector<std::uint8_t> feature_selected;
    std::vector<std::uint32_t> feature_perm;
    // MITER_EXP_QB=dual: per feature, the source of a dual copy (kNotDualCopy otherwise); empty
    // without copies. feature_fraction draws the input features and a copy follows its source.
    static constexpr std::uint32_t kNotDualCopy = 0xFFFFFFFFU;
    std::vector<std::uint32_t> dual_copy_source;
    // bagging_fraction: rows outside the bag of the current tree, and feature -> sub-indices.
    std::vector<std::uint32_t> oob_rows;
    // bagging_fraction with CTR splits: bit d of row r = row r's side (1 = right) of the tree's
    // CTR split at level d, from the ordered (online) CTR the split was chosen on. Out-of-bag rows
    // follow these bits instead of the full-data CTR table, which holds their own label.
    std::vector<std::uint8_t> oob_ctr_bits;
    std::vector<std::size_t> feature_to_num_idx;
    std::vector<std::size_t> feature_to_cat_idx;

    void prepare(const Dataset& ds, const Params& params);
};

Tree grow_tree(const Dataset& ds, const float* g, const float* h, const Params& params,
               std::size_t tree_index, TreeWorkspace& ws, double* train_scores,
               const CtrGrowContext* ctr_ctx = nullptr);

Tree grow_axis_tree(const Dataset& ds, const float* g, const float* h, const Params& params,
                    TreeWorkspace& ws, double* train_scores);

} // namespace miter
