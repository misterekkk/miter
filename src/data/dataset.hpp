#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "data/axis_binner.hpp"
#include "data/cat_encoder.hpp"
#include "data/quantizer.hpp"
#include "util/aligned_buffer.hpp"

namespace miter {

enum class FeatureKind : std::uint8_t {
    Numeric = 0,
    Categorical = 1,
};

struct DataConfig {
    int max_bin = 255;
    int min_data_per_group = kDefaultMinDataPerGroup;
    int max_categories = kDefaultMaxCategories;
    int n_jobs = 1;
    QuantizerMode quantizer_mode = QuantizerMode::Linear;
};

struct NumericColumnView {
    const double* f64 = nullptr;
    const float* f32 = nullptr;
    std::size_t row_stride = 1;
};

struct CategoricalColumnView {
    std::vector<std::string> vocab;
    const std::int32_t* indices = nullptr; // < 0 means missing
};

struct TransformedData {
    std::size_t n_rows = 0;
    std::size_t n_num_features = 0;
    std::size_t n_features = 0;
    AlignedBuffer<std::int16_t> codes_col_major;
    AlignedBuffer<std::uint8_t> bins_col_major;
    AlignedBuffer<std::uint32_t> cat_hashes_col_major;
};

/**
 * @brief Training dataset holding column-major Q16r signed codes (numeric features) and
 *        column-major uint8 bin indices (all features), plus fitted quantizers/binners/encoders.
 */
class Dataset {
public:
    static Dataset fit_numeric(const double* data, std::size_t n_rows, std::size_t n_cols,
                               bool col_major, const DataConfig& cfg = {},
                               std::vector<std::string> feature_names = {});

    static Dataset fit_numeric(const float* data, std::size_t n_rows, std::size_t n_cols,
                               bool col_major, const DataConfig& cfg = {},
                               std::vector<std::string> feature_names = {});

    static Dataset fit_mixed(std::size_t n_rows, std::vector<FeatureKind> kinds,
                             std::vector<std::string> feature_names,
                             const std::vector<NumericColumnView>& num_cols,
                             const std::vector<CategoricalColumnView>& cat_cols,
                             const DataConfig& cfg = {});

    TransformedData transform_numeric(const double* data, std::size_t n_rows, std::size_t n_cols,
                                      bool col_major, int n_jobs = 1) const;

    TransformedData transform_numeric(const float* data, std::size_t n_rows, std::size_t n_cols,
                                      bool col_major, int n_jobs = 1) const;

    TransformedData transform_mixed(std::size_t n_rows,
                                    const std::vector<NumericColumnView>& num_cols,
                                    const std::vector<CategoricalColumnView>& cat_cols,
                                    int n_jobs = 1) const;

    std::size_t n_rows() const noexcept { return n_rows_; }

    std::size_t n_features() const noexcept { return n_features_; }

    std::size_t n_num_features() const noexcept { return n_num_features_; }

    std::size_t n_cat_features() const noexcept { return n_cat_features_; }

    const DataConfig& config() const noexcept { return config_; }

    const std::vector<FeatureKind>& feature_kinds() const noexcept { return feature_kinds_; }

    const std::vector<std::string>& feature_names() const noexcept { return feature_names_; }

    const std::vector<std::size_t>& num_feature_indices() const noexcept {
        return num_feature_indices_;
    }

    const std::vector<std::size_t>& cat_feature_indices() const noexcept {
        return cat_feature_indices_;
    }

    const Q16Quantizer& quantizer(std::size_t num_idx) const { return quantizers_.at(num_idx); }

    const std::vector<Q16Quantizer>& quantizers() const noexcept { return quantizers_; }

    const AxisBinner& binner(std::size_t feature_idx) const;

    const CatEncoder& cat_encoder(std::size_t feature_idx) const;

    std::uint16_t num_bins_for_feature(std::size_t feature_idx) const;

    std::size_t num_sub_index(std::size_t feature_idx) const noexcept {
        return feature_to_sub_idx_[feature_idx];
    }

    std::size_t cat_sub_index(std::size_t feature_idx) const noexcept {
        return feature_to_sub_idx_[feature_idx];
    }

    const AlignedBuffer<std::int16_t>& codes_col_major() const noexcept { return codes_col_major_; }

    const AlignedBuffer<std::uint8_t>& bins_col_major() const noexcept { return bins_col_major_; }

    const AlignedBuffer<std::uint32_t>& cat_hashes_col_major() const noexcept {
        return cat_hashes_col_major_;
    }

    /// Row structure for fit(groups=, time=) (notes/grouped_temporal/IMPL_REPORT.md). groups:
    /// dense group ids 0..n_groups-1 (one per row) or empty; time: dense time ranks 0..T-1 (equal
    /// time = equal rank) or empty. Both empty = no structure (every mechanism off). Throws
    /// std::invalid_argument on a length mismatch or an id out of range.
    void set_row_structure(std::vector<std::uint32_t> groups, std::uint32_t n_groups,
                           std::vector<std::uint32_t> time_rank);
    const std::vector<std::uint32_t>& row_groups() const noexcept { return row_groups_; }
    std::uint32_t n_groups() const noexcept { return n_groups_; }
    const std::vector<std::uint32_t>& row_time() const noexcept { return row_time_; }
    bool has_groups() const noexcept { return !row_groups_.empty(); }
    bool has_time() const noexcept { return !row_time_.empty(); }
    /// fit(groups=) M5 (core/exp_re.hpp): per-group covariates for the correlated-random-effects
    /// constraint, row-major n_groups x q (the groups' mean numeric features, standardised), or
    /// empty. Throws std::invalid_argument on a size mismatch or a non-finite value.
    void set_group_covariates(std::vector<double> xbar, std::size_t q);
    const std::vector<double>& group_covariates() const noexcept { return group_xbar_; }
    std::size_t n_group_covariates() const noexcept { return group_q_; }

private:
    std::size_t n_rows_ = 0;
    std::size_t n_features_ = 0;
    std::size_t n_num_features_ = 0;
    std::size_t n_cat_features_ = 0;
    DataConfig config_;
    std::vector<FeatureKind> feature_kinds_;
    std::vector<std::string> feature_names_;
    std::vector<std::size_t> num_feature_indices_;
    std::vector<std::size_t> cat_feature_indices_;
    std::vector<std::size_t> feature_to_sub_idx_;
    std::vector<Q16Quantizer> quantizers_;
    std::vector<AxisBinner> binners_;
    std::vector<CatEncoder> cat_encoders_;
    AlignedBuffer<std::int16_t> codes_col_major_;
    AlignedBuffer<std::uint8_t> bins_col_major_;
    AlignedBuffer<std::uint32_t> cat_hashes_col_major_;
    std::vector<std::uint32_t> row_groups_;
    std::uint32_t n_groups_ = 0U;
    std::vector<std::uint32_t> row_time_;
    std::vector<double> group_xbar_;
    std::size_t group_q_ = 0U;
};

} // namespace miter
