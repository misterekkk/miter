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
    // MITER_EXP_BRD=oblfine: the first n_fine_cols numeric columns' 24-bit fine codes
    // (Q16Quantizer::encode_fine), column-major; empty when the training Dataset has none.
    std::vector<std::int32_t> fine_codes_col_major;
    std::size_t n_fine_cols = 0;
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

    /// MITER_EXP_QB=dual: the features the caller passes in (n_features() minus the dual copies).
    std::size_t n_input_features() const noexcept { return n_features_ - dual_source_.size(); }

    /// MITER_EXP_QB=dual: for each copy (features n_input_features() .. n_features() - 1, in
    /// order), the input feature it copies; a copy holds the same raw values with quantile codes.
    /// Empty without the switch.
    const std::vector<std::size_t>& dual_source() const noexcept { return dual_source_; }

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

    /// MITER_EXP_BRD=oblraw (or oblfaith; research switch, off by default): the raw values of the
    /// input numeric column `num_idx` (NaN kept), for the oblique whitener's moments; nullptr
    /// without the switch, for a dual copy, or when the input numeric columns hold more than
    /// kMaxRawCells values.
    [[nodiscard]] const double* raw_num_col(std::size_t num_idx) const noexcept {
        return (num_idx < n_raw_cols_) ? raw_num_.data() + num_idx * n_rows_ : nullptr;
    }
    static constexpr std::size_t kMaxRawCells = 50000000U; // 400 MB of doubles

    /// MITER_EXP_BRD=oblfine (research switch, off by default): the 24-bit fine codes of the input
    /// numeric columns (num_idx < n_fine_cols(), column-major, n_rows() per column) for the
    /// oblique projections; nullptr without the switch or above kMaxFineCells values.
    [[nodiscard]] const std::int32_t* fine_codes() const noexcept {
        return (n_fine_cols_ > 0U) ? fine_codes_.data() : nullptr;
    }
    [[nodiscard]] std::size_t n_fine_cols() const noexcept { return n_fine_cols_; }
    static constexpr std::size_t kMaxFineCells = 100000000U; // 400 MB of int32

    /// Row structure for fit(groups=, time=) (notes/port_v4/KEYED_PORT.md; at most one of the two).
    /// groups: dense group ids 0..n_groups-1 (one per row, first-appearance order) or empty; time:
    /// dense time ranks 0..T-1 (equal time = equal rank, sorted) or empty. Both empty = no
    /// structure. Throws std::invalid_argument on a length mismatch, an id out of range or both.
    void set_row_structure(std::vector<std::uint32_t> groups, std::uint32_t n_groups,
                           std::vector<std::uint32_t> time_rank);
    [[nodiscard]] const std::vector<std::uint32_t>& row_groups() const noexcept {
        return row_groups_;
    }
    [[nodiscard]] std::uint32_t n_groups() const noexcept { return n_groups_; }
    [[nodiscard]] const std::vector<std::uint32_t>& row_time() const noexcept { return row_time_; }
    [[nodiscard]] std::uint32_t n_eras() const noexcept { return n_eras_; }
    [[nodiscard]] bool has_groups() const noexcept { return !row_groups_.empty(); }
    [[nodiscard]] bool has_time() const noexcept { return !row_time_.empty(); }
    [[nodiscard]] bool has_keys() const noexcept { return has_groups() || has_time(); }

private:
    static Dataset fit_mixed_core(std::size_t n_rows, std::vector<FeatureKind> kinds,
                                  std::vector<std::string> feature_names,
                                  const std::vector<NumericColumnView>& num_cols,
                                  const std::vector<CategoricalColumnView>& cat_cols,
                                  const DataConfig& cfg, std::size_t n_dual);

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
    std::vector<std::size_t> dual_source_;
    std::vector<Q16Quantizer> quantizers_;
    std::vector<AxisBinner> binners_;
    std::vector<CatEncoder> cat_encoders_;
    AlignedBuffer<std::int16_t> codes_col_major_;
    AlignedBuffer<std::uint8_t> bins_col_major_;
    AlignedBuffer<std::uint32_t> cat_hashes_col_major_;
    std::vector<double> raw_num_; // MITER_EXP_BRD=oblraw: n_raw_cols_ columns of n_rows_ values
    std::size_t n_raw_cols_ = 0;
    std::vector<std::int32_t> fine_codes_; // MITER_EXP_BRD=oblfine: n_fine_cols_ columns
    std::size_t n_fine_cols_ = 0;
    std::vector<std::uint32_t> row_groups_; // fit(groups=): dense ids, empty = none
    std::uint32_t n_groups_ = 0U;
    std::vector<std::uint32_t> row_time_; // fit(time=): dense ranks, empty = none
    std::uint32_t n_eras_ = 0U;
};

} // namespace miter
