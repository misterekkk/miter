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
    // bagging_fraction: rows outside the bag of the current tree, and feature -> sub-indices.
    std::vector<std::uint32_t> oob_rows;
    // MITER_EXP_MVS (fast MVS): this tree's sample is row_indices[0, mvs_n_root) ascending, with
    // weighted g, h already in g_ordered / h_ordered (mvs_pre_gathered) and weights in mvs_wt; the
    // rest in oob_rows. mvs_leaf_of holds every row's leaf after mvs_route_all_rows.
    bool mvs_active = false;
    bool mvs_pre_gathered = false;
    std::size_t mvs_n_root = 0U;
    double mvs_last_leaf = -1.0;
    double mvs_rate_mult = 1.0;         // esc=: doubled on validation stalls (and rule sticky)
    double mvs_try_mult = 1.0;          // rule=se sticky=0: this tree's doubling
    bool mvs_rule_fail = false;         // rule=se: set by the builder when a level fails the check
    const float* mvs_score_g = nullptr; // class-major K x n gradients to score rows (shared mc)
    std::size_t mvs_score_k = 0U;
    double mvs_rate_override = 0.0; // gate=snr: this tree's solved rate (0 = configured rate)
    double mvs_snr_s = 0.0;         // gate=snr: last tree's signal sum_l (G^2 - Q) / (H + lam)
    double mvs_snr_n = 0.0;      // gate=snr: last tree's noise sum_l Q / (H + lam) (0 = none yet)
    bool mvs_ready = false;      // prepare() sized the MVS buffers for this fit
    std::vector<double> mvs_wt;  // per sample position: 1 / p
    std::vector<double> mvs_qgg; // rule=se: (1 - p) * (w*g)^2 per sample position
    std::vector<double> mvs_qgh; // rule=se: (1 - p) * (w*g)*(w*h) per sample position
    std::vector<double> mvs_qhh; // rule=se: (1 - p) * (w*h)^2 per sample position
    double mvs_samp_g[256] = {}; // rule=eff: weighted sample leaf g sums
    double mvs_samp_h[256] = {}; // rule=eff: weighted sample leaf h sums
    double mvs_eff_ema = 1.0;    // rule=eff: EMA of Newton step efficiency
    std::size_t mvs_eff_trees = 0U; // rule=eff: trees since last rate double
    std::vector<std::uint8_t> mvs_leaf_of;
    std::vector<std::int16_t> mvs_codes; // sample's numeric codes, column-major (oblique search)
    // Per row, bit d = went right at CTR level d, from the online CTR values every row has while
    // the tree grows (so rows outside the sample see what the base's training rows see).
    std::vector<std::uint8_t> mvs_ctr_bits;
    std::vector<double> mvs_scratch; // 2 x kMvsBlock per thread
    std::vector<std::size_t> mvs_blk_cnt;
    std::vector<std::size_t> feature_to_num_idx;
    std::vector<std::size_t> feature_to_cat_idx;

    void prepare(const Dataset& ds, const Params& params);
};

Tree grow_tree(const Dataset& ds, const float* g, const float* h, const Params& params,
               std::size_t tree_index, TreeWorkspace& ws, double* train_scores,
               const CtrGrowContext* ctr_ctx = nullptr);

/// MITER_EXP_MVS: every row's leaf, level by level through the finished symmetric tree (CTR levels
/// from ws.mvs_ctr_bits), into ws.mvs_leaf_of.
void mvs_route_all_rows(const Dataset& ds, const Params& params, const Tree& tree,
                        TreeWorkspace& ws);

/// lam=cb's state: mean |leaf value| of a finished single-output tree.
void mvs_set_last_leaf(const Tree& tree, TreeWorkspace& ws) noexcept;

/// MITER_EXP_MVS rule=eff: update Newton efficiency EMA and double rate if below threshold.
void mvs_update_eff(TreeWorkspace& ws, std::size_t L, const double* G_all, const double* H_all,
                    double lam);

Tree grow_axis_tree(const Dataset& ds, const float* g, const float* h, const Params& params,
                    TreeWorkspace& ws, double* train_scores);

} // namespace miter
