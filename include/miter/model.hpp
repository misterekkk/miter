#pragma once

#include <miter/params.hpp>

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace miter {

enum class Objective : std::uint8_t {
    Regression = 0,
    Binary = 1,
    Multiclass = 2,
};

enum class NodeKind : std::uint8_t {
    Leaf = 0,
    Axis = 1,
    Oblique = 2,
    Categorical = 3,
    Ctr = 4,
};

struct Node {
    NodeKind kind = NodeKind::Leaf;
    bool nan_go_left = true;
    std::uint8_t oblique_k = 0;
    // MITER_EXP_BRD=oblnan0 (oblique k <= 3 only): a NaN input takes oblique_fill[q] (its code at
    // z = 0) in the projection; the row goes the nan_go_left way only when all k inputs are NaN.
    // false (every model without the switch): any NaN input sends the row the nan_go_left way.
    bool oblique_nan_fill = false;
    // MITER_EXP_BRD=oblfine (oblique k <= 3 only): the projection runs on the inputs' 24-bit fine
    // codes (Q16Quantizer::encode_fine; a fill code counts as oblique_fill[q] * 2^8) and the row
    // goes left iff P < oblique_threshold_i64 (threshold_i32 unused). false: the Q16 int32 rule.
    bool oblique_fine = false;
    std::uint32_t left_child = 0;
    std::uint32_t right_child = 0;
    std::uint32_t feature = 0;
    std::uint16_t threshold_u16 = 0; // Axis: right iff u >= threshold_u16 (left iff u < threshold)
    std::int32_t threshold_i32 = 0;  // Oblique (k <= 3): left iff P < threshold_i32
    float ctr_threshold = 0.0f;      // Ctr: left iff ctr_val < ctr_threshold
    std::uint32_t oblique_features[3] = {0, 0, 0};
    std::int16_t oblique_weights[3] = {0, 0, 0};
    std::int16_t oblique_fill[3] = {0, 0, 0}; // signed codes; used only when oblique_nan_fill
    std::int64_t oblique_threshold_i64 = 0;   // Oblique with oblique_fine: left iff P < it
    std::uint32_t overflow_offset = 0;   // Index into Tree::oblique_overflow when oblique_k > 3
    std::uint32_t cat_bitset_offset = 0; // Index into Tree::cat_bitsets when kind == Categorical
    double leaf_value = 0.0;             // Scaled by learning_rate
    double split_gain = 0.0;
};

enum class CtrKind : std::uint8_t {
    TargetMean = 0,
    Counter = 1,
};

struct CtrProjection {
    std::vector<std::uint32_t> cat_features;

    bool operator==(const CtrProjection&) const = default;
    auto operator<=>(const CtrProjection&) const = default;
    std::size_t complexity() const noexcept { return cat_features.size(); }
};

struct CtrTable {
    std::uint32_t projection = 0;
    CtrKind kind = CtrKind::TargetMean;
    float default_value = 0.0f;
    std::vector<std::uint64_t> keys;
    std::vector<std::uint32_t> slots; // 0 = empty, else entry + 1
    std::vector<float> values;
    std::uint64_t mask = 0;
};

struct CatBitset {
    std::array<std::uint64_t, 4> words = {0ULL, 0ULL, 0ULL, 0ULL};
};

inline void cat_bitset_set(CatBitset& bs, std::uint8_t code) noexcept {
    bs.words[static_cast<std::size_t>(code) >> 6U] |=
        (std::uint64_t{1} << (static_cast<unsigned int>(code) & 63U));
}

inline bool cat_bitset_test(const CatBitset& bs, std::uint8_t code) noexcept {
    return ((bs.words[static_cast<std::size_t>(code) >> 6U] >>
             (static_cast<unsigned int>(code) & 63U)) &
            1ULL) != 0ULL;
}

struct ObliqueOverflow {
    std::vector<std::uint32_t> features;
    std::vector<std::int16_t> weights;
    std::int64_t threshold_i64 = 0;
};

/// A tree in one of two forms.
///
/// Full form (`oblivious == false`): `nodes` is a binary tree, node 0 the root.
///
/// Oblivious form (`oblivious == true`, a symmetric tree stored compactly): `nodes` holds one
/// split per level, root level first (`depth() == nodes.size()`, at most 8). A level's node carries
/// the split exactly as each node of that level in the full form, its `split_gain` is the level's
/// gain and its child links are unused (0). There are no leaf nodes: `n_leaves == 2^depth` and the
/// leaf values are in `leaf_values` (`n_leaves` values, or `n_leaves * K` for a vector tree). A row
/// that goes right at level d sets bit (depth - 1 - d) of its leaf index, which is the leaf's
/// position among the last `n_leaves` nodes of the full form.
struct Tree {
    std::vector<Node> nodes;
    std::vector<ObliqueOverflow> oblique_overflow;
    std::vector<CatBitset> cat_bitsets;
    std::uint32_t n_leaves = 1;
    /// Vector tree (a shared multiclass round): one structure, K leaf values per leaf. Empty for a
    /// single-output tree in the full form. The leaves are the last `n_leaves` nodes (the symmetric
    /// layout); leaf `l` (node `nodes.size() - n_leaves + l`) holds values `[l * K, (l + 1) * K)`
    /// in class order, and its `Node::leaf_value` is unused (0). In the oblivious form it holds
    /// every leaf's value(s), single-output trees included (K = 1).
    std::vector<double> leaf_values;
    bool oblivious = false;

    [[nodiscard]] bool is_vector() const noexcept {
        return oblivious ? (leaf_values.size() > n_leaves) : !leaf_values.empty();
    }
    /// Index of a leaf node among the leaves (vector trees in the full form only).
    [[nodiscard]] std::size_t leaf_slot(std::uint32_t node_id) const noexcept {
        return static_cast<std::size_t>(node_id) - (nodes.size() - n_leaves);
    }
    /// Levels of an oblivious tree.
    [[nodiscard]] std::size_t depth() const noexcept { return nodes.size(); }
};

struct QuantizerInfo {
    double lo = 0.0;
    double scale = 0.0;
    bool is_constant = true;
    std::vector<double> knots;
};

struct CatFeatureInfo {
    std::vector<std::string> categories;
};

struct Model {
    std::string miter_version;
    Objective objective = Objective::Regression;
    double init_score = 0.0;
    std::uint32_t n_classes = 1;
    std::vector<double> init_scores;
    double learning_rate = 0.05;
    std::size_t n_features = 0;
    std::size_t best_iteration = 0;
    Params params;
    std::vector<std::string> feature_names;
    /// A classifier's class labels as text, one per class in class order, and how to read them
    /// back (`class_label_type`, a numpy dtype string such as "<U3", "<i8", "|b1" or "object").
    /// Set by the Python estimator so that a loaded model predicts the labels it was trained on;
    /// empty (and not written to JSON) for the labels 0..K-1, which a model without them uses.
    /// Training and prediction ignore them.
    std::vector<std::string> class_labels;
    std::string class_label_type;
    /// The Python estimator's settings that `params` cannot give back (such as "auto" values that
    /// resolved at fit time), as a JSON object text; empty, and not written to JSON, when there
    /// are none. Opaque here: training and prediction ignore it.
    std::string estimator_params;
    /// MITER_EXP_L10 (research switch, R6 lever 10): the Python estimator's accepted kernel blend
    /// (training features, KernelPrior coefficients, weight) as a versioned JSON object text;
    /// empty, and not written to JSON, without one. Opaque here: C++ prediction ignores it (the
    /// blend is applied by the Python estimator, python/miter/_l10.py).
    std::string kernel_prior;
    std::vector<std::uint8_t> feature_kinds; // 0 = Numeric, 1 = Categorical
    std::vector<QuantizerInfo> quantizers;
    std::vector<CatFeatureInfo> cat_features;
    std::vector<CtrProjection> ctr_projections;
    std::vector<CtrTable> ctr_tables;
    /// The CTR keys' chain (core/ctr.hpp ctr_hash_first): 0 = from h0 (models saved before
    /// fix-ctr1; a 3-column key was symmetric in its first and third column), 1 = from
    /// combine(0, h0) as CatBoost. Fits set kCtrHashSchemeCurrent; a load keeps the file's.
    std::uint8_t ctr_hash_scheme = 0;
    /// MITER_EXP_QB=dual: for each dual copy (features n_input_features() .. n_features - 1, in
    /// order), the input feature whose raw values it reads with its own (quantile) quantizer.
    /// Empty, and not written to JSON, without the switch.
    std::vector<std::uint32_t> dual_source;
    /// MITER_EXP_BRD=oblraw (research switch): the oblique whitener's raw moments, one triple
    /// (feature index, mean, population SD) per feature whose z came from its raw floats. Not read
    /// by prediction (the int16 weights and the oblnan0 fill codes in the nodes carry them); kept
    /// so a model documents its projection scale. Empty, and not written to JSON, otherwise.
    std::vector<double> oblique_raw_moments;
    /// Boosting rounds in order. A multiclass round is either K single-output trees (class k at
    /// position round * K + k) or, for shared rounds (`multiclass_trees` shared / auto), one vector
    /// tree. A model uses one layout for all its rounds.
    std::vector<Tree> trees;

    /// Features a caller passes to predict: n_features minus the MITER_EXP_QB=dual copies.
    [[nodiscard]] std::size_t n_input_features() const noexcept {
        return n_features - dual_source.size();
    }
    /// Number of classes (outputs) for multiclass, otherwise 1.
    [[nodiscard]] std::size_t n_outputs() const noexcept {
        return (objective == Objective::Multiclass && n_classes > 1U)
                   ? static_cast<std::size_t>(n_classes)
                   : std::size_t{1};
    }
    /// Whether the rounds are stored as vector trees (one tree per shared multiclass round).
    [[nodiscard]] bool shared_rounds() const noexcept {
        return !trees.empty() && trees.front().is_vector();
    }
    /// Trees stored per boosting round: 1 for vector trees and single-output models, else K.
    [[nodiscard]] std::size_t trees_per_round() const noexcept {
        return shared_rounds() ? std::size_t{1} : n_outputs();
    }
    /// Complete boosting rounds stored.
    [[nodiscard]] std::size_t n_rounds() const noexcept { return trees.size() / trees_per_round(); }
    /// Rounds a prediction uses: num_iteration = 0 means best_iteration (capped at the stored
    /// rounds), otherwise the first num_iteration rounds.
    /// @throws std::invalid_argument when num_iteration > n_rounds(). After early stopping only
    /// the rounds up to best_iteration are kept, so asking for more is an error (as in CatBoost
    /// and XGBoost), not a silent fall back to the best iteration.
    [[nodiscard]] std::size_t rounds_to_predict(std::size_t num_iteration) const;

    std::vector<std::uint64_t> feature_importances_split() const;
    std::vector<double> feature_importances_gain() const;
};

} // namespace miter
