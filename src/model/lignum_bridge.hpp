#pragma once

#include <miter/model.hpp>

#include <lignum/model.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "data/dataset.hpp"

namespace miter {

/**
 * @brief Lightweight metadata needed by lignum_predict_raw without copying Model::trees / CTRs.
 */
struct LignumModelMeta {
    Objective objective = Objective::Regression;
    std::uint32_t n_classes = 1;
    std::size_t n_features = 0;
    std::vector<std::uint8_t> feature_kinds;
    std::vector<CatFeatureInfo> cat_features;
    /// lignum's inputs carry the categories' hashes (CTR tables or FREQ features).
    bool has_ctr = false;
    /// FREQ features: lignum columns after the hash columns, filled by lignum from its tables.
    std::size_t n_freq = 0;

    static LignumModelMeta from_model(const Model& model);
};

/**
 * @brief Builds a lignum model from a miter model (ARCHITECTURE.md, "Prediction").
 *
 * Numeric columns are passed to lignum as raw values; categorical columns are passed as
 * miter's category codes (0..K-1, OTHER = K, MISSING = K + 1), with 32-bit string hashes appended
 * at `n_features + sub_idx` when native CTR tables or FREQ features are present. FREQ feature i is
 * lignum column `n_features + n_cat + i`, a lignum freq column: lignum fills it with the count its
 * table (after the CTR tables) gives the row's hash.
 * Raw scores equal Evaluator::predict_raw bit for bit.
 *
 * keep_oblivious: trees stored in the oblivious form go to lignum as oblivious trees, so a model
 * whose trees all are builds lignum's symmetric kernel directly, without lignum's node trees
 * (lignum::Model::symmetric_only: no save, no compiled mode). Otherwise they go out in their
 * full form, as before the oblivious form existed. Raw scores are the same either way.
 */
lignum::Model to_lignum(const Model& model, std::size_t num_iteration = 0, bool binned = true,
                        std::size_t first_round = 0, bool keep_oblivious = false);

/**
 * @brief Raw scores of `lm` (built by to_lignum from `meta`) for miter's column views.
 *
 * Uses lignum::predict_columns when the binned kernel is available (zero row-major copy for
 * DataFrames, float32, strided arrays, and mixed inputs), or passes C-contiguous float64 arrays
 * directly to lm.predict_raw. Equal to Evaluator::predict_raw_mixed / predict_raw_views bit for
 * bit.
 *
 * from_out: `out` already holds the raw scores of the model's earlier rounds; this range's trees
 * are added to them in order (lignum predict_raw_from; the base scores are not added). Ranges of
 * rounds chained this way equal the whole model bit for bit.
 */
void lignum_predict_raw(const lignum::Model& lm, const LignumModelMeta& meta, std::size_t n_rows,
                        const std::vector<NumericColumnView>& num_cols,
                        const std::vector<CategoricalColumnView>& cat_cols, double* out, int n_jobs,
                        bool from_out = false);

void lignum_predict_raw(const lignum::Model& lm, const Model& model, std::size_t n_rows,
                        const std::vector<NumericColumnView>& num_cols,
                        const std::vector<CategoricalColumnView>& cat_cols, double* out, int n_jobs,
                        bool from_out = false);

} // namespace miter
