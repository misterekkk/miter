#pragma once

#include <miter/model.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "data/dataset.hpp"

namespace miter {

class Evaluator {
public:
    static void predict_raw(const Model& model, const double* data, std::size_t n_rows,
                            std::size_t n_cols, bool col_major, double* out,
                            std::size_t num_iteration = 0, int n_jobs = 1);

    static void predict_raw(const Model& model, const float* data, std::size_t n_rows,
                            std::size_t n_cols, bool col_major, double* out,
                            std::size_t num_iteration = 0, int n_jobs = 1);

    static void predict_raw_views(const Model& model, std::size_t n_rows,
                                  const std::vector<NumericColumnView>& num_cols, double* out,
                                  std::size_t num_iteration = 0, int n_jobs = 1);

    static void predict_raw_mixed(const Model& model, std::size_t n_rows,
                                  const std::vector<NumericColumnView>& num_cols,
                                  const std::vector<CategoricalColumnView>& cat_cols, double* out,
                                  std::size_t num_iteration = 0, int n_jobs = 1);

    static void predict_proba_from_raw(const double* raw, std::size_t n_rows, double* proba_2col);

    static void predict_proba_softmax(const double* raw, std::size_t n_rows,
                                      std::uint32_t n_classes, double* proba_out);

    /// Adds the tree's value to `scores[i]` for each row. A vector tree (K values per leaf) adds
    /// class k's value to `scores[k * n_rows + i]` (class-major), all K classes in one walk.
    /// `fine_col_major` (MITER_EXP_BRD=oblfine): the first n_fine_cols numeric columns' fine codes,
    /// n_rows per column, for oblique_fine splits.
    static void add_tree_predictions_from_codes(
        const Tree& tree, const std::int16_t* codes_col_major, std::size_t n_rows,
        std::size_t n_num_features, const std::vector<std::size_t>& feature_to_num_idx,
        double* scores, const std::uint8_t* bins_col_major = nullptr, int n_jobs = 1,
        const std::uint32_t* row_subset = nullptr, std::size_t n_subset = 0,
        const Model* model = nullptr, const std::uint32_t* cat_hashes_col_major = nullptr,
        const std::vector<std::size_t>* feature_to_cat_idx = nullptr,
        const std::int32_t* fine_col_major = nullptr, std::size_t n_fine_cols = 0) noexcept;
};

} // namespace miter
