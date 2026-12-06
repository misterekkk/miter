#pragma once

#include <miter/model.hpp>
#include <miter/params.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/ctr.hpp"
#include "core/histogram.hpp"
#include "core/oblique.hpp"
#include "data/dataset.hpp"
#include "util/aligned_buffer.hpp"

namespace miter {

struct TreeWorkspace;

struct CtrGrowContext {
    CtrTrainingState* state = nullptr;
    Model* model = nullptr;
    const double* target_y = nullptr;
    double prior = 0.0;
    const double* sample_weight = nullptr;
    std::uint32_t target_id = 0;
    bool is_unit_target = false;
    /// Selects the CTR permutation: perm = perm_seq % ctr_n_permutations. Unset: the tree index
    /// (one tree per round). Multiclass rounds hold K trees, so the booster sets it per round
    /// (audit 2026-12-05, CTR#2: with tree_index = t*K (+k), K a multiple of 4 used one
    /// permutation).
    static constexpr std::size_t kPermSeqTree = static_cast<std::size_t>(-1);
    std::size_t perm_seq = kPermSeqTree;
};

/// Default depth of symmetric trees when max_depth is -1, by the rows the trees are fit on
/// (n_fit): 5 below 5,000, 6 from 5,000 to below 20,000, 8 from 20,000 (DPC confirmation
/// 2026-12-06, notes depth_patience; never 7). An explicit max_depth always wins.
inline constexpr std::size_t kSymDepthRows6 = 5000U;
inline constexpr std::size_t kSymDepthRows8 = 20000U;
constexpr int default_symmetric_depth(std::size_t n_fit) noexcept {
    return n_fit < kSymDepthRows6 ? 5 : (n_fit < kSymDepthRows8 ? 6 : 8);
}

struct SymmetricWorkspace {
    std::size_t max_depth = 0;
    std::size_t max_level_leaves = 0; // 1 << (max_depth - 1)
    std::size_t max_prev_leaves = 0;  // max_level_leaves / 2
    std::size_t prev_axis_total_bins = 0;
    bool use_axis_sub = false;
    bool compact_trees = false; // store the trees in the oblivious form (compact_trees_enabled)
    std::size_t max_threads = 1;
    std::size_t max_chunks = 0;

    AlignedBuffer<std::uint8_t> leaf_ids;
    std::vector<HistBin> ctr_group_hists; // CTR jobs' histograms, built kGroup at a time
    // CTR histograms of the previous level, one per scored job, for histogram subtraction. Valid
    // only for (ctr_prev_tree, ctr_prev_depth); an empty hist means the job's was not kept.
    struct CtrLevelHist {
        CtrProjection proj;
        CtrKind kind = CtrKind::TargetMean;
        std::uint8_t prior_id = 0;
        std::size_t stride = 0;
        std::vector<HistBin> hist;
    };
    std::vector<CtrLevelHist> ctr_prev;
    std::vector<CtrLevelHist> ctr_cur;
    std::size_t ctr_prev_tree = static_cast<std::size_t>(-1);
    std::size_t ctr_prev_depth = static_cast<std::size_t>(-1);
    AlignedBuffer<HistBin> oblique_thread_hists;
    AlignedBuffer<HistBin> wave_hists;
    std::vector<std::size_t> prev_axis_offsets;
    AlignedBuffer<HistBin> prev_axis_hists;
    AlignedBuffer<std::uint32_t> small_rows;
    AlignedBuffer<std::uint8_t> small_pairs;
    AlignedBuffer<float> small_g;
    AlignedBuffer<float> small_h;
    std::vector<std::size_t> chunk_small_counts;
    std::vector<std::size_t> chunk_small_offs;
    bool unit_h = false;
    std::vector<double> chunk_leaf_g;
    std::vector<double> chunk_leaf_h;
    std::vector<std::int32_t> chunk_leaf_c;
    // oblique_sample_rows: the strided sample and the exact refit of the winning direction.
    std::vector<std::uint32_t> samp_rows;
    std::vector<float> samp_g;
    std::vector<float> samp_h;
    std::vector<std::uint8_t> samp_leaf;
    std::vector<std::uint64_t> samp_qw; // MITER_EXP_QHIST packed words of the sample
    std::vector<HistBin> samp_hist;
    std::vector<std::int64_t> samp_proj;
    std::vector<HistBin> multi_hists;      // single-threaded grouped oblique pass2
    std::vector<HistBin> axis_multi_hists; // grouped axis histograms, 4 per thread
    std::vector<std::int32_t> samp_proj32; // k <= 3 refit on contiguous rows
    std::vector<std::int64_t> samp_chunk_min;
    std::vector<std::int64_t> samp_chunk_max;
    std::vector<std::int16_t> samp_codes; // sampled rows' codes, column-major (no bagging only)
    std::size_t samp_codes_stride = 0;    // row stride samp_codes was built for; 0 = none
    // efb: bundles of mutually exclusive numeric features. A bundle column holds 0 where every
    // member is at its default (most frequent) bin, else 1 + member offset + the member's bin slot.
    struct EfbBundle {
        std::vector<std::uint32_t> members;
        std::uint16_t n_bins = 0;
        std::size_t prev_offset = 0;
    };
    std::vector<EfbBundle> efb_bundles;
    std::vector<std::int32_t> efb_bundle_of;    // per feature: bundle index or -1
    std::vector<std::uint16_t> efb_offset_of;   // per feature: first bundle bin of its slots
    std::vector<std::uint8_t> efb_default_code; // per feature: its default bin code
    AlignedBuffer<std::uint8_t> efb_cols;       // n_bundles x n rows
    AlignedBuffer<HistBin> efb_hists;           // n_bundles x max_level_leaves x 256

    // MITER_EXP_QHIST (research switch, off by default): quantized gradients per tree.
    struct QHistConfig {
        int bits = 0;      // 0 = off; else gradient levels |q_g| <= 2^(bits-1)-1, q_h <= 2^bits-1
        bool renew = true; // leaf values from the exact gradients
        bool int_kernels = true; // integer histogram kernels (else double kernels, same result)
    } qcfg;
    bool q_int = false;       // this tree: integer kernels active
    double q_gs = 1.0;        // this tree's gradient step (a power of two)
    double q_hs = 1.0;        // this tree's hessian step (a power of two)
    AlignedBuffer<float> q_g; // dequantized gradients q_g * q_gs (in the order of g_seq)
    AlignedBuffer<float> q_h;
    AlignedBuffer<std::uint64_t> q_w;      // packed per-row words (q_g level, q_h level, 1)
    AlignedBuffer<std::uint64_t> small_qw; // collect_small_pair_rows' rows, packed words
    unsigned q_hshift = 0U;                // bit offset of the hessian field (= count width)
    unsigned q_gshift = 0U;                // bit offset of the gradient field
    AlignedBuffer<QBin> q_axis;            // mirrors axis_multi_hists
    AlignedBuffer<QBin> q_prev;            // mirrors prev_axis_hists
    AlignedBuffer<QBin> q_obl;             // mirrors multi_hists
    AlignedBuffer<QBin> q_obl1;            // mirrors oblique_thread_hists

    // honest_min_depth: gradients with B rows zeroed (the split search's view) and each row's
    // half (1 = B), in the order of g_seq.
    std::vector<float> honest_g;
    std::vector<float> honest_h;
    std::vector<std::uint8_t> honest_b;

    void prepare(const Dataset& ds, const Params& params);
};

Tree grow_symmetric_tree(const Dataset& ds, const float* g, const float* h, const Params& params,
                         std::size_t tree_index, TreeWorkspace& ws, std::size_t n_root,
                         bool bagging, double* train_scores,
                         const CtrGrowContext* ctr_ctx = nullptr);

} // namespace miter
