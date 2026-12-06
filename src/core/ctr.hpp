#pragma once

#include <miter/model.hpp>
#include <miter/params.hpp>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "data/dataset.hpp"

namespace miter {

inline constexpr std::uint32_t kMissingCatHash = 0x9e3779b9U;
inline constexpr std::uint64_t kCtrHashMagic = 0x4906ba494954cb65ULL;
inline constexpr std::size_t kMaxCtrCacheBytes = 128ULL * 1024ULL * 1024ULL;

std::uint32_t cat_hash_string(std::string_view s) noexcept;

inline std::uint64_t combine_cat_hash(std::uint64_t a, std::uint64_t b) noexcept {
    return kCtrHashMagic * (a + kCtrHashMagic * b);
}

inline std::uint64_t ctr_slot_of(std::uint64_t key, std::uint64_t mask) noexcept {
    return (key ^ (key >> 29U)) & mask;
}

float lookup_ctr_table(const CtrTable& table, std::uint64_t key) noexcept;

struct CtrScratch {
    std::vector<std::uint64_t> keys;
    std::vector<std::uint32_t> gens;
    std::vector<double> w_sum;
    std::vector<double> wy_sum;
    std::vector<std::uint32_t> cnt;
    std::uint64_t mask = 0;
    std::uint32_t cur_gen = 0;

    void prepare(std::size_t n_rows);
    void next_generation() noexcept;
};

struct CtrSplitCandidate {
    CtrProjection proj;
    CtrKind kind = CtrKind::TargetMean;
    std::uint8_t prior_id = 0;
    double prior_value = 0.0;
    std::uint8_t bin_idx = 0;
    float threshold = 0.0f;
    double gain = -1.0;
    bool valid = false;
};

struct CtrRegisteredSpec {
    CtrProjection proj;
    CtrKind kind = CtrKind::TargetMean;
    std::uint32_t target_id = 0;
    std::uint8_t prior_id = 0;
    double prior_value = 0.0;
};

struct CtrCacheKey {
    CtrProjection proj;
    CtrKind kind = CtrKind::TargetMean;
    std::uint32_t target_id = 0;
    std::uint32_t perm_idx = 0;
    std::uint8_t prior_id = 0;

    bool operator==(const CtrCacheKey& other) const = default;
};

struct CtrCacheKeyHash {
    std::size_t operator()(const CtrCacheKey& k) const noexcept;
};

struct CtrCachedCol {
    std::vector<std::uint8_t> bins;
    std::vector<float> borders;
    std::size_t n_unique_keys = 0;

    std::size_t byte_size() const noexcept { return bins.size() + borders.size() * sizeof(float); }
};

struct CtrThreadScratch {
    CtrScratch scratch;
    CtrScratch grp_scratch; // fit(groups=): per-(key, group) sums (M2); empty otherwise
    std::vector<std::uint64_t> proj_hashes;
    std::vector<float> ctr_vals;
    std::vector<float> sample_vals;
};

class CtrTrainingState {
public:
    void prepare(const Dataset& ds, const Params& params, std::size_t n_classes = 1U);

    std::size_t n_rows = 0;
    std::size_t n_perms = 0;
    int effective_max_complexity = 0;
    std::vector<std::vector<std::uint32_t>> perms;
    // fit(groups=) (M2): the row -> dense group id map whose own-group rows each statistic leaves
    // out (the Dataset's, nullptr = none). time ordering (M4) lives in perms.
    const std::uint32_t* excl_group = nullptr;
    CtrScratch scratch;
    std::vector<CtrThreadScratch> thread_scratches;
    std::vector<std::size_t> cat_cardinalities;
    // Split gain of each feature (indexed by feature) in the trees grown so far: categorical
    // splits, and CTR splits shared among their projection's features. Ranks combination partners.
    std::vector<double> cat_split_gain;

    // Quantized 1-byte CTR cache across levels and trees (FIFO-bounded to kMaxCtrCacheBytes).
    std::unordered_map<CtrCacheKey, CtrCachedCol, CtrCacheKeyHash> cache;
    std::deque<CtrCacheKey> cache_order;
    std::size_t cache_bytes = 0;

    // Winning split bins copied once per level for advancing tree leaf_ids.
    std::vector<std::uint8_t> win_ctr_bins;
    std::uint8_t win_ctr_bin_idx = 0;

    // Model-wide deduplicated CTR definitions registered during boosting.
    std::vector<CtrRegisteredSpec> specs;
    std::vector<std::uint8_t> finalized;
    std::size_t finalized_count = 0;

    std::uint32_t register_ctr(const CtrProjection& proj, CtrKind kind, std::uint32_t target_id,
                               std::uint8_t prior_id, double prior_value, Model& model);
};

// Resolve effective max CTR complexity (-1 = auto, else clamp/pass params.max_ctr_complexity).
int resolve_effective_ctr_complexity(const Dataset& ds,
                                     const std::vector<std::size_t>& cat_cardinalities,
                                     const Params& params, std::size_t n_classes = 1U) noexcept;

// Compute projection hashes for all rows [0, n_rows) in dataset.
void compute_projection_hashes(const Dataset& ds, const CtrProjection& proj,
                               std::uint64_t* out_hashes) noexcept;

void compute_projection_hashes(const Dataset& ds, std::span<const std::uint32_t> cat_features,
                               std::uint64_t* out_hashes) noexcept;

// Compute projection hashes for all rows [0, td.n_rows) in TransformedData.
void compute_projection_hashes(const TransformedData& td,
                               const std::vector<std::size_t>& feature_to_cat_idx,
                               std::span<const std::uint32_t> cat_features,
                               std::uint64_t* out_hashes) noexcept;

// Compute online ordered CTRs into out_vals[0..n_rows) (indexed by row id) along perm.
// For CtrKind::Counter, computes normalized log1p(count) / log1p(max_count) independent of y/perm.
void compute_online_ctr(const std::uint64_t* proj_hashes, std::size_t n_rows,
                        std::span<const std::uint32_t> perm, const double* y,
                        const double* sample_weight, double prior, double prior_weight,
                        CtrKind kind, CtrScratch& scratch, float* out_vals) noexcept;

// Compute TargetMean online ordered CTRs for multiple priors in a single permutation pass.
// out_vals_col_major must have space for priors.size() * n_rows floats. Returns unique key count.
// excl_group != nullptr (fit(groups=), M2): a row's statistic leaves out every earlier row of its
// own group (excl_group[i] = row i's dense group id), so it never uses its own group's labels;
// grp_scratch holds the per-(key, group) sums. Rows of a singleton group are unchanged (nothing
// to leave out); with one group every statistic is the prior.
std::size_t compute_online_ctr_multi_prior(const std::uint64_t* proj_hashes, std::size_t n_rows,
                                           std::span<const std::uint32_t> perm, const double* y,
                                           const double* sample_weight,
                                           std::span<const double> priors, double prior_weight,
                                           CtrScratch& scratch, float* out_vals_col_major,
                                           const std::uint32_t* excl_group = nullptr,
                                           CtrScratch* grp_scratch = nullptr) noexcept;

// fit(groups=, time=) (M2 / M4): the CTR permutations. perm p starts as the random row shuffle
// p (the same draws as without structure). groups: groups are shuffled with the same stream
// (dense ids by first appearance, so singleton groups give the row shuffle back) and each group's
// rows form one block. time: the result is stably sorted by time rank, so equal times keep the
// random order (all-equal time = no change). Writes n_rows entries to out.
void build_structured_ctr_perm(std::size_t n_rows, std::uint64_t random_state, std::size_t p,
                               const std::uint32_t* groups, std::uint32_t n_groups,
                               const std::uint32_t* time_rank, std::vector<std::uint32_t>& out);

// Compute normalized Counter CTRs into out_vals[0..n_rows). Returns unique key count.
std::size_t compute_online_counter(const std::uint64_t* proj_hashes, std::size_t n_rows,
                                   CtrScratch& scratch, float* out_vals) noexcept;

// Uniform O(1) binning on [0, 1] matching bin <= b <=> val < borders[b] bit-for-bit.
std::uint16_t build_uniform_unit_borders_and_bins(const float* ctr_vals, std::size_t n_rows,
                                                  int max_borders, std::vector<float>& borders_out,
                                                  std::uint8_t* out_bins);

// Extract up to max_borders data-quantile thresholds from active rows and bin active rows.
std::uint16_t build_ctr_borders_and_bins(const float* ctr_vals, const std::uint32_t* active_rows,
                                         std::size_t n_active, bool is_contiguous, int max_borders,
                                         std::vector<float>& sample_buf,
                                         std::vector<float>& borders_out, std::uint8_t* out_bins);

// Finalize any newly registered CTR tables into model.ctr_tables.
void finalize_pending_ctr_tables(const Dataset& ds, CtrTrainingState& state, const double* target_y,
                                 double prior, const double* sample_weight, double prior_weight,
                                 std::uint32_t current_target_id, Model& model,
                                 CtrScratch& scratch);

} // namespace miter
