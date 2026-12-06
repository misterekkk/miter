#pragma once

#include <miter/model.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace miter {

/**
 * @brief A miter tree in lignum's normalised split semantics (ARCHITECTURE.md, "Prediction").
 *
 * Numeric:     go right iff isnan(x) ? default_right : x >= threshold   (raw double input)
 * Categorical: go right iff the row's miter category code is NOT in `cat_left_codes`; a code in
 *              `cat_absent_codes` goes both ways (weights absent_left, 1 - absent_left)
 * Oblique:     go right iff any of the k inputs is NaN ? default_right : P >= oblique_threshold,
 *              P = sum_q weights[q] * (u(x_{features[q]}) - 32768) in int32, u = Q16 code.
 * Ctr:         go right iff ctr_value >= float(threshold) (feature is CTR table index)
 *
 * Axis splits need no quantization: miter's `u >= t` is exactly `x >= axis_raw_threshold(q, t)`.
 * A NaN-vs-rest split (t = 65535: every non-NaN value left) is exported with threshold -inf and
 * swapped children / flipped default direction, which routes every input identically.
 */
struct RawNode {
    enum class Kind : std::uint8_t { Leaf = 0, Numeric = 1, Categorical = 2, Oblique = 3, Ctr = 4 };
    Kind kind = Kind::Leaf;
    bool default_right = false;
    std::uint32_t left = 0;
    std::uint32_t right = 0;
    std::uint32_t feature = 0;                 // Numeric / Categorical: input column; Ctr: table id
    double threshold = 0.0;                    // Numeric / Ctr
    double value = 0.0;                        // Leaf (already scaled by the learning rate)
    std::vector<std::uint16_t> cat_left_codes; // Categorical: sorted codes going left
    // Categorical, MITER_EXP_CATROUTE: codes with no training rows at the split (sorted) go down
    // both children, left with probability absent_left (empty: none; see Tree::cat_routes).
    std::vector<std::uint16_t> cat_absent_codes;
    double absent_left = 0.0;
    std::uint8_t k = 0;                    // Oblique: 2 or 3
    std::uint32_t features[3] = {0, 0, 0}; // Oblique: input columns
    std::int16_t weights[3] = {0, 0, 0};
    std::int32_t oblique_threshold = 0;
};

struct RawTree {
    std::vector<RawNode> nodes; // node 0 is the root
    /// Vector tree (shared multiclass round): K values per leaf, leaf l (the l-th leaf node in
    /// node order; the leaves are last) at [l * K, (l + 1) * K). Empty for a single-output tree.
    std::vector<double> leaf_values;
    /// Oblivious form (export_raw_tree with keep_oblivious): `nodes` holds one split per level,
    /// root level first (children unused), and `leaf_values` every leaf's value(s) in lignum's
    /// leaf order (a row going right at level d sets bit depth - 1 - d), single-output trees too.
    bool oblivious = false;
};

/// `RawForest::tree_outputs` entry of a vector tree: it adds to every class.
inline constexpr std::uint16_t kRawTreeOutputAll = 0xFFFF;

struct RawForest {
    double init_score = 0.0;
    std::uint32_t n_classes = 1;
    std::vector<double> init_scores;         // K entries when Multiclass
    std::vector<std::uint16_t> tree_outputs; // output class per tree when Multiclass (or All)
    Objective objective = Objective::Regression;
    std::vector<QuantizerInfo> quantizers; // per input column (used by oblique splits)
    std::vector<RawTree> trees;            // model order, truncated to the iteration count
    std::size_t first_tree = 0;            // model index of the first exported tree
    std::size_t n_trees = 0;               // trees in the exported range
};

/**
 * @brief Smallest double x (never NaN) with encode_u16(x) >= t under quantizer `q`.
 *
 * Exact by bisection over the ordered doubles; encode is monotone non-decreasing in x.
 * t == 0 gives -infinity (every non-NaN value goes right).
 */
double axis_raw_threshold(const QuantizerInfo& q, std::uint16_t t);

/// Whether a multiclass model in the per-class layout has K trees of one structure in every
/// round (the leaves last): a model saved before vector trees (format 1) by a shared fit.
bool model_rounds_share_structure(const Model& model);

/// Stores such rounds once, as vector trees (K values per leaf); a no-op otherwise. Predictions,
/// importances and lignum exports are unchanged bit for bit.
void compact_shared_rounds(Model& model);

/**
 * @brief Converts the first `num_iteration` trees (0 = best_iteration, or all) of a miter model.
 * @throws std::invalid_argument for oblique splits with k > 3 (not exported).
 */
/// Rounds [first_round, num_iteration) only when first_round > 0; such a part carries zero base
/// scores, so the raw scores of consecutive parts add up to the whole model's.
/// with_trees = false leaves `trees` empty (the range is in first_tree / n_trees): to_lignum
/// exports one tree at a time with export_raw_tree, never holding a copy of the whole forest.
RawForest export_raw_forest(const Model& model, std::size_t num_iteration = 0,
                            std::size_t first_round = 0, bool with_trees = true);

/// Tree `tree_index` of the model in lignum's split semantics (as in export_raw_forest). An
/// oblivious tree goes out in its full form, or in the oblivious form with `keep_oblivious`.
RawTree export_raw_tree(const Model& model, std::size_t tree_index, bool keep_oblivious = false);

} // namespace miter
