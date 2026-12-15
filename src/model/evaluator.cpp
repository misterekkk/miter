#include "model/evaluator.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/ctr.hpp"
#include "core/objective.hpp"
#include "data/quantizer.hpp"
#include "model/oblique_route.hpp"
#include "util/threading.hpp"

namespace miter {

namespace {

// The probability links stay on the system's exp: predictions must equal lignum's bit for bit
// (tests/python/test_lignum_parity.py), and lignum uses std::exp. The fitted model is the same on
// every platform (training uses core/det_math.hpp); only this last step follows libm.
double sigmoid_libm(double z) noexcept {
    if (z >= 0.0) {
        return 1.0 / (1.0 + std::exp(-z));
    }
    const double ez = std::exp(z);
    return ez / (1.0 + ez);
}

constexpr std::size_t kEvalBlockRows = 256;

template <typename FloatT>
std::vector<NumericColumnView> make_eval_views(const FloatT* data, std::size_t n_rows,
                                               std::size_t n_cols, bool col_major) {
    if (n_rows == 0 || n_cols == 0) {
        return {};
    }
    if (data == nullptr) {
        throw std::invalid_argument("Evaluator received null input pointer");
    }
    std::vector<NumericColumnView> views;
    views.reserve(n_cols);
    const std::size_t stride = col_major ? 1U : n_cols;
    for (std::size_t j = 0; j < n_cols; ++j) {
        const FloatT* col_ptr = col_major ? (data + j * n_rows) : (data + j);
        NumericColumnView v;
        if constexpr (std::is_same_v<FloatT, double>) {
            v.f64 = col_ptr;
        } else {
            v.f32 = col_ptr;
        }
        v.row_stride = stride;
        views.push_back(v);
    }
    return views;
}

/// MITER_EXP_QB=dual: the caller's numeric columns (the input features') followed by one view per
/// dual copy, which reads its source column. The input unchanged when the model has no copies or
/// the count does not match (the caller's count check then reports it).
std::vector<NumericColumnView> with_dual_views(const Model& model,
                                               const std::vector<NumericColumnView>& num_cols) {
    if (model.dual_source.empty()) {
        return num_cols;
    }
    std::size_t n_num_in = 0U;
    for (std::size_t f = 0; f < model.n_input_features() && f < model.feature_kinds.size(); ++f) {
        n_num_in += model.feature_kinds[f] == 0U ? 1U : 0U;
    }
    if (num_cols.size() != n_num_in) {
        return num_cols;
    }
    std::vector<NumericColumnView> out = num_cols;
    for (const std::uint32_t src : model.dual_source) {
        std::size_t j = 0U;
        for (std::size_t f = 0; f < src && f < model.feature_kinds.size(); ++f) {
            j += model.feature_kinds[f] == 0U ? 1U : 0U;
        }
        if (j >= num_cols.size()) {
            throw std::invalid_argument("Model dual_source points at a non-numeric feature");
        }
        out.push_back(num_cols[j]);
    }
    return out;
}

/// MITER_EXP_QB=dual: fold the copies' entries (the last dual_source.size()) into their sources.
template <typename T>
void fold_dual(const std::vector<std::uint32_t>& dual_source, std::vector<T>& v) {
    if (dual_source.empty() || v.size() < dual_source.size()) {
        return;
    }
    const std::size_t n_in = v.size() - dual_source.size();
    for (std::size_t c = 0; c < dual_source.size(); ++c) {
        if (dual_source[c] < n_in) {
            v[dual_source[c]] += v[n_in + c];
        }
    }
    v.resize(n_in);
}

float eval_ctr_value(const Model& model, std::uint32_t ctr_id, const std::uint32_t* cat_hashes_base,
                     std::size_t cat_col_stride, std::size_t row_offset,
                     const std::size_t* feature_to_cat_idx) noexcept {
    const CtrTable& tbl = model.ctr_tables[ctr_id];
    const CtrProjection& proj = model.ctr_projections[tbl.projection];
    if (proj.cat_features.empty()) {
        return tbl.default_value;
    }
    std::uint64_t h = ctr_hash_first(
        static_cast<std::uint64_t>(
            cat_hashes_base[feature_to_cat_idx[proj.cat_features[0]] * cat_col_stride +
                            row_offset]),
        model.ctr_hash_scheme);
    for (std::size_t k = 1U; k < proj.cat_features.size(); ++k) {
        const auto hf = static_cast<std::uint64_t>(
            cat_hashes_base[feature_to_cat_idx[proj.cat_features[k]] * cat_col_stride +
                            row_offset]);
        h = combine_cat_hash(h, hf);
    }
    return lookup_ctr_table(tbl, h);
}

/// Whether the row goes left at split `node` of `tree`.
bool goes_left_u16(const Tree& tree, const Node& node, const std::uint16_t* row_codes,
                   const Model* model, const std::uint32_t* row_cat_hashes,
                   const std::size_t* feature_to_cat_idx,
                   const std::int32_t* row_fine = nullptr) noexcept {
    bool go_left = false;
    if (node.kind == NodeKind::Axis) {
        const std::uint16_t u = row_codes[node.feature];
        go_left = (u == kQ16NanCode) ? node.nan_go_left : (u < node.threshold_u16);
    } else if (node.kind == NodeKind::Categorical) {
        const auto code = static_cast<std::uint8_t>(row_codes[node.feature]);
        go_left = cat_bitset_test(tree.cat_bitsets[node.cat_bitset_offset], code);
    } else if (node.kind == NodeKind::Ctr) {
        const float val =
            eval_ctr_value(*model, node.feature, row_cat_hashes, 1U, 0U, feature_to_cat_idx);
        go_left = (val < node.ctr_threshold);
    } else {
        const std::uint8_t k = node.oblique_k;
        if (k <= 3U && node.oblique_fine) { // MITER_EXP_BRD=oblfine
            if (row_fine == nullptr) {
                return node.nan_go_left; // not reached: predict_raw_* fill row_fine for such models
            }
            const std::int32_t cs[3] = {
                row_fine[node.oblique_features[0]], row_fine[node.oblique_features[1]],
                (k == 3U) ? row_fine[node.oblique_features[2]] : std::int32_t{0}};
            go_left = oblique_fine_goes_left(node, cs);
        } else if (k <= 3U) {
            const std::uint16_t u0 = row_codes[node.oblique_features[0]];
            const std::uint16_t u1 = row_codes[node.oblique_features[1]];
            const std::uint16_t u2 =
                (k == 3U) ? row_codes[node.oblique_features[2]] : std::uint16_t{0};
            if (node.oblique_nan_fill) { // MITER_EXP_BRD=oblnan0
                const std::int16_t cs[3] = {Q16Quantizer::to_signed_code(u0),
                                            Q16Quantizer::to_signed_code(u1),
                                            Q16Quantizer::to_signed_code(u2)};
                go_left = oblique_fill_goes_left(node, cs);
            } else if (u0 == kQ16NanCode || u1 == kQ16NanCode || (k == 3U && u2 == kQ16NanCode)) {
                go_left = node.nan_go_left;
            } else {
                const std::int32_t c0 = Q16Quantizer::to_signed_code(u0);
                const std::int32_t c1 = Q16Quantizer::to_signed_code(u1);
                const std::int32_t c2 =
                    (k == 3U) ? static_cast<std::int32_t>(Q16Quantizer::to_signed_code(u2)) : 0;
                const std::int32_t p32 = static_cast<std::int32_t>(node.oblique_weights[0]) * c0 +
                                         static_cast<std::int32_t>(node.oblique_weights[1]) * c1 +
                                         static_cast<std::int32_t>(node.oblique_weights[2]) * c2;
                go_left = (p32 < node.threshold_i32);
            }
        } else {
            const auto& ov = tree.oblique_overflow[node.overflow_offset];
            std::int64_t acc = 0;
            bool missing = false;
            for (std::uint8_t q = 0; q < k; ++q) {
                const std::uint16_t u = row_codes[ov.features[q]];
                if (u == kQ16NanCode) {
                    missing = true;
                    break;
                }
                acc += static_cast<std::int64_t>(ov.weights[q]) *
                       static_cast<std::int64_t>(Q16Quantizer::to_signed_code(u));
            }
            go_left = missing ? node.nan_go_left : (acc < ov.threshold_i64);
        }
    }
    return go_left;
}

/// Walks the tree for one row: the id of the leaf node it reaches (full form) or the leaf's index
/// (oblivious form: bit depth - 1 - d set when the row goes right at level d).
std::uint32_t leaf_of_u16(const Tree& tree, const std::uint16_t* row_codes, const Model* model,
                          const std::uint32_t* row_cat_hashes,
                          const std::size_t* feature_to_cat_idx,
                          const std::int32_t* row_fine = nullptr) noexcept {
    if (tree.oblivious) {
        std::uint32_t leaf = 0U;
        for (const Node& node : tree.nodes) {
            const bool go_left = goes_left_u16(tree, node, row_codes, model, row_cat_hashes,
                                               feature_to_cat_idx, row_fine);
            leaf = (leaf << 1U) | (go_left ? 0U : 1U);
        }
        return leaf;
    }
    std::uint32_t nid = 0U;
    for (;;) {
        const Node& node = tree.nodes[nid];
        if (node.kind == NodeKind::Leaf) {
            return nid;
        }
        const bool go_left = goes_left_u16(tree, node, row_codes, model, row_cat_hashes,
                                           feature_to_cat_idx, row_fine);
        nid = go_left ? node.left_child : node.right_child;
    }
}

double eval_tree_u16(const Tree& tree, const std::uint16_t* row_codes, const Model* model = nullptr,
                     const std::uint32_t* row_cat_hashes = nullptr,
                     const std::size_t* feature_to_cat_idx = nullptr,
                     const std::int32_t* row_fine = nullptr) noexcept {
    const std::uint32_t leaf =
        leaf_of_u16(tree, row_codes, model, row_cat_hashes, feature_to_cat_idx, row_fine);
    return tree.oblivious ? tree.leaf_values[leaf] : tree.nodes[leaf].leaf_value;
}

/// Adds round `t` of a multiclass model to the row's K scores `dst` (one walk for a vector tree,
/// one per class otherwise); each class still sums its rounds in model order.
void add_round_u16(const Model& model, std::size_t t, std::size_t K, const std::uint16_t* row_codes,
                   double* dst, const std::uint32_t* row_cat_hashes = nullptr,
                   const std::size_t* feature_to_cat_idx = nullptr,
                   const std::int32_t* row_fine = nullptr) noexcept {
    if (model.shared_rounds()) {
        const Tree& tree = model.trees[t];
        const std::uint32_t leaf =
            leaf_of_u16(tree, row_codes, &model, row_cat_hashes, feature_to_cat_idx, row_fine);
        const std::size_t slot = tree.oblivious ? leaf : tree.leaf_slot(leaf);
        const double* v = tree.leaf_values.data() + slot * K;
        for (std::size_t k = 0; k < K; ++k) {
            dst[k] += v[k];
        }
    } else {
        for (std::size_t k = 0; k < K; ++k) {
            dst[k] += eval_tree_u16(model.trees[t * K + k], row_codes, &model, row_cat_hashes,
                                    feature_to_cat_idx, row_fine);
        }
    }
}

/// MITER_EXP_BRD=oblfine: per feature, whether an oblique split of the first `n_rounds` rounds
/// projects it on fine codes (empty when none does).
std::vector<std::uint8_t> fine_features_of(const Model& model, std::size_t n_rounds) {
    std::vector<std::uint8_t> used;
    const std::size_t per_round =
        (model.objective == Objective::Multiclass && model.n_classes > 1U && !model.shared_rounds())
            ? static_cast<std::size_t>(model.n_classes)
            : 1U;
    const std::size_t n_trees = std::min(model.trees.size(), n_rounds * per_round);
    for (std::size_t t = 0; t < n_trees; ++t) {
        for (const Node& nd : model.trees[t].nodes) {
            if (nd.kind == NodeKind::Oblique && nd.oblique_k <= 3U && nd.oblique_fine) {
                if (used.empty()) {
                    used.assign(model.n_features, 0U);
                }
                for (std::uint8_t q = 0; q < nd.oblique_k; ++q) {
                    used[nd.oblique_features[q]] = 1U;
                }
            }
        }
    }
    return used;
}

/// The layout `SymmetricTreeLearner` writes: level d is nodes 2^d - 1 .. 2^(d+1) - 2, all with
/// the same split (only the first holds its gain).
bool is_symmetric_tree_layout(const Tree& tree) noexcept {
    const std::size_t nl = tree.n_leaves;
    if (nl < 2U || (nl & (nl - 1U)) != 0U || tree.nodes.size() != 2U * nl - 1U) {
        return false;
    }
    std::size_t depth = 0U;
    for (std::size_t v = nl; v > 1U; v >>= 1U) {
        ++depth;
    }
    for (std::size_t d = 0U; d < depth; ++d) {
        const std::size_t start = (std::size_t{1} << d) - 1U;
        const std::size_t cnt = std::size_t{1} << d;
        const Node& first = tree.nodes[start];
        if (first.kind == NodeKind::Leaf) {
            return false;
        }
        for (std::size_t k = 0U; k < cnt; ++k) {
            const std::size_t u = start + k;
            const Node& nd = tree.nodes[u];
            if (nd.kind != first.kind || nd.left_child != static_cast<std::uint32_t>(2U * u + 1U) ||
                nd.right_child != static_cast<std::uint32_t>(2U * u + 2U)) {
                return false;
            }
            if (nd.kind == NodeKind::Axis || nd.kind == NodeKind::Categorical ||
                nd.kind == NodeKind::Ctr) {
                if (nd.feature != first.feature) {
                    return false;
                }
            } else if (nd.kind == NodeKind::Oblique) {
                if (nd.oblique_k != first.oblique_k) {
                    return false;
                }
            }
        }
    }
    return true;
}

} // namespace

std::size_t Model::rounds_to_predict(std::size_t num_iteration) const {
    const std::size_t stored = n_rounds();
    if (num_iteration == 0U) {
        return std::min(best_iteration, stored);
    }
    if (num_iteration > stored) {
        throw std::invalid_argument(
            "num_iteration=" + std::to_string(num_iteration) + " is more than the " +
            std::to_string(stored) +
            " boosting rounds the model holds (best_iteration=" + std::to_string(best_iteration) +
            "; early stopping keeps only the rounds up to the best iteration); use a value <= " +
            std::to_string(stored) + ", or the default for the best iteration");
    }
    return num_iteration;
}

std::vector<std::uint64_t> Model::feature_importances_split() const {
    std::vector<std::uint64_t> counts(n_features, 0U);
    const std::size_t n_trees = std::min(best_iteration, n_rounds()) * trees_per_round();
    // A vector tree stands for K class trees of one structure: it counts K times (as the K
    // copies of a per-class layout of the same round would).
    const std::size_t copies = shared_rounds() ? n_outputs() : 1U;
    // A symmetric tree's level is one split, written into each of its 2^d nodes: count it once.
    auto count_node = [&](const Tree& tree, const Node& node) {
        if (node.kind == NodeKind::Axis || node.kind == NodeKind::Categorical) {
            if (node.feature < n_features) {
                counts[node.feature] += 1U;
            }
        } else if (node.kind == NodeKind::Ctr) {
            if (node.feature < ctr_tables.size()) {
                const std::uint32_t pi = ctr_tables[node.feature].projection;
                if (pi < ctr_projections.size()) {
                    for (const std::uint32_t f : ctr_projections[pi].cat_features) {
                        if (f < n_features) {
                            counts[f] += 1U;
                        }
                    }
                }
            }
        } else if (node.kind == NodeKind::Oblique) {
            const std::uint8_t k = node.oblique_k;
            if (k <= 3U) {
                for (std::uint8_t q = 0; q < k; ++q) {
                    if (node.oblique_features[q] < n_features) {
                        counts[node.oblique_features[q]] += 1U;
                    }
                }
            } else {
                const auto& ov = tree.oblique_overflow[node.overflow_offset];
                for (const std::uint32_t f : ov.features) {
                    if (f < n_features) {
                        counts[f] += 1U;
                    }
                }
            }
        }
    };
    for (std::size_t tc = 0; tc < n_trees * copies; ++tc) {
        const auto& tree = trees[tc / copies];
        if (tree.oblivious) {
            // One node per level; the full form's level holds 2^d copies of it, counted once in
            // a symmetric model (as below) and 2^d times otherwise.
            const bool once = params.grow_policy == GrowPolicy::Symmetric;
            for (std::size_t d = 0U; d < tree.nodes.size(); ++d) {
                const std::size_t reps = once ? 1U : (std::size_t{1} << d);
                for (std::size_t r = 0U; r < reps; ++r) {
                    count_node(tree, tree.nodes[d]);
                }
            }
        } else if (params.grow_policy == GrowPolicy::Symmetric && is_symmetric_tree_layout(tree)) {
            for (std::size_t level_start = 0U; level_start < tree.n_leaves - 1U;
                 level_start = 2U * level_start + 1U) {
                count_node(tree, tree.nodes[level_start]);
            }
        } else {
            for (const Node& node : tree.nodes) {
                count_node(tree, node);
            }
        }
    }
    fold_dual(dual_source, counts);
    return counts;
}

std::vector<double> Model::feature_importances_gain() const {
    std::vector<double> gains(n_features, 0.0);
    const std::size_t n_trees = std::min(best_iteration, n_rounds()) * trees_per_round();
    // A vector tree stands for K class trees of one structure: it counts K times (as the K
    // copies of a per-class layout of the same round would).
    const std::size_t copies = shared_rounds() ? n_outputs() : 1U;
    for (std::size_t tc = 0; tc < n_trees * copies; ++tc) {
        const auto& tree = trees[tc / copies];
        // An oblivious tree's nodes are its levels, each with the level's gain: the full form's
        // other nodes of a level hold gain 0, and adding 0 leaves a sum that starts at +0 as is.
        for (const Node& node : tree.nodes) {
            if (node.kind == NodeKind::Axis || node.kind == NodeKind::Categorical) {
                if (node.feature < n_features) {
                    gains[node.feature] += node.split_gain;
                }
            } else if (node.kind == NodeKind::Ctr) {
                if (node.feature < ctr_tables.size()) {
                    const std::uint32_t pi = ctr_tables[node.feature].projection;
                    if (pi < ctr_projections.size()) {
                        for (const std::uint32_t f : ctr_projections[pi].cat_features) {
                            if (f < n_features) {
                                gains[f] += node.split_gain;
                            }
                        }
                    }
                }
            } else if (node.kind == NodeKind::Oblique) {
                const std::uint8_t k = node.oblique_k;
                if (k <= 3U) {
                    for (std::uint8_t q = 0; q < k; ++q) {
                        if (node.oblique_features[q] < n_features) {
                            gains[node.oblique_features[q]] += node.split_gain;
                        }
                    }
                } else {
                    const auto& ov = tree.oblique_overflow[node.overflow_offset];
                    for (const std::uint32_t f : ov.features) {
                        if (f < n_features) {
                            gains[f] += node.split_gain;
                        }
                    }
                }
            }
        }
    }
    fold_dual(dual_source, gains);
    return gains;
}

void Evaluator::predict_raw(const Model& model, const double* data, std::size_t n_rows,
                            std::size_t n_cols, bool col_major, double* out,
                            std::size_t num_iteration, int n_jobs) {
    if (n_rows == 0U) {
        return;
    }
    if (n_cols != model.n_input_features()) {
        throw std::invalid_argument("Evaluator::predict_raw feature count mismatch");
    }
    auto views = make_eval_views(data, n_rows, n_cols, col_major);
    predict_raw_views(model, n_rows, views, out, num_iteration, n_jobs);
}

void Evaluator::predict_raw(const Model& model, const float* data, std::size_t n_rows,
                            std::size_t n_cols, bool col_major, double* out,
                            std::size_t num_iteration, int n_jobs) {
    if (n_rows == 0U) {
        return;
    }
    if (n_cols != model.n_input_features()) {
        throw std::invalid_argument("Evaluator::predict_raw feature count mismatch");
    }
    auto views = make_eval_views(data, n_rows, n_cols, col_major);
    predict_raw_views(model, n_rows, views, out, num_iteration, n_jobs);
}

void Evaluator::predict_raw_views(const Model& model, std::size_t n_rows,
                                  const std::vector<NumericColumnView>& num_cols_in, double* out,
                                  std::size_t num_iteration, int n_jobs) {
    if (n_rows == 0U) {
        return;
    }
    const std::vector<NumericColumnView> num_cols = with_dual_views(model, num_cols_in);
    if (out == nullptr) {
        throw std::invalid_argument("Evaluator received null output pointer");
    }
    const std::size_t p = model.n_features;
    if (num_cols.size() != p || model.quantizers.size() != p || model.feature_kinds.size() != p) {
        throw std::invalid_argument("Evaluator feature count mismatch");
    }
    for (std::size_t f = 0; f < p; ++f) {
        if (model.feature_kinds[f] != 0U) {
            throw std::invalid_argument(
                "Model contains categorical features; use predict_raw_mixed instead");
        }
    }

    const std::size_t K = (model.objective == Objective::Multiclass && model.n_classes > 1U)
                              ? static_cast<std::size_t>(model.n_classes)
                              : 1U;
    if (K > 1U && model.init_scores.size() != K) {
        throw std::invalid_argument("Multiclass model init_scores size mismatch");
    }
    const std::size_t n_rounds = model.rounds_to_predict(num_iteration);

    std::vector<Q16Quantizer> quantizers(p);
    for (std::size_t f = 0; f < p; ++f) {
        quantizers[f] = Q16Quantizer{model.quantizers[f].lo, model.quantizers[f].scale,
                                     model.quantizers[f].is_constant, model.quantizers[f].knots};
    }
    // MITER_EXP_BRD=oblfine: the fine codes of the features fine oblique splits project.
    const std::vector<std::uint8_t> fine_used = fine_features_of(model, n_rounds);
    const bool has_fine = !fine_used.empty();

    const std::size_t n_blocks = (n_rows + kEvalBlockRows - 1U) / kEvalBlockRows;
    const int n_threads = resolve_num_threads(n_jobs);

    auto eval_block = [&](std::size_t blk_idx, std::uint16_t* block_codes,
                          std::int32_t* block_fine) noexcept {
        const std::size_t base = blk_idx * kEvalBlockRows;
        const std::size_t blk = std::min(kEvalBlockRows, n_rows - base);

        for (std::size_t f = 0; f < p; ++f) {
            const NumericColumnView& col = num_cols[f];
            const Q16Quantizer& q = quantizers[f];
            const bool fine_f = has_fine && fine_used[f] != 0U;
            if (col.f64 != nullptr) {
                for (std::size_t r = 0; r < blk; ++r) {
                    const double x = col.f64[(base + r) * col.row_stride];
                    block_codes[r * p + f] = q.encode_u16(x);
                    if (fine_f) {
                        block_fine[r * p + f] = q.encode_fine(x);
                    }
                }
            } else {
                for (std::size_t r = 0; r < blk; ++r) {
                    const double x = static_cast<double>(col.f32[(base + r) * col.row_stride]);
                    block_codes[r * p + f] = q.encode_u16(x);
                    if (fine_f) {
                        block_fine[r * p + f] = q.encode_fine(x);
                    }
                }
            }
        }

        if (K == 1U) {
            for (std::size_t r = 0; r < blk; ++r) {
                double score = model.init_score;
                const std::uint16_t* row_codes = block_codes + r * p;
                const std::int32_t* row_fine = has_fine ? block_fine + r * p : nullptr;
                for (std::size_t t = 0; t < n_rounds; ++t) {
                    score += eval_tree_u16(model.trees[t], row_codes, nullptr, nullptr, nullptr,
                                           row_fine);
                }
                out[base + r] = score;
            }
        } else {
            for (std::size_t r = 0; r < blk; ++r) {
                const std::uint16_t* row_codes = block_codes + r * p;
                const std::int32_t* row_fine = has_fine ? block_fine + r * p : nullptr;
                double* dst = out + (base + r) * K;
                for (std::size_t k = 0; k < K; ++k) {
                    dst[k] = model.init_scores[k];
                }
                for (std::size_t t = 0; t < n_rounds; ++t) {
                    add_round_u16(model, t, K, row_codes, dst, nullptr, nullptr, row_fine);
                }
            }
        }
    };
    const std::size_t fine_elems = has_fine ? kEvalBlockRows * p : 0U;

    if (n_threads > 1 && n_rows >= 4096U && n_blocks >= 2U) {
#ifdef _OPENMP
        const std::size_t block_elems = kEvalBlockRows * p;
        std::vector<std::uint16_t> all_block_codes(static_cast<std::size_t>(n_threads) *
                                                   block_elems);
        std::vector<std::int32_t> all_block_fine(static_cast<std::size_t>(n_threads) * fine_elems);
#pragma omp parallel num_threads(n_threads)
        {
            const auto tid = static_cast<std::size_t>(omp_get_thread_num());
            std::uint16_t* block_codes = all_block_codes.data() + tid * block_elems;
            std::int32_t* block_fine = all_block_fine.data() + tid * fine_elems;
#pragma omp for schedule(static)
            for (std::ptrdiff_t bi = 0; bi < static_cast<std::ptrdiff_t>(n_blocks); ++bi) {
                eval_block(static_cast<std::size_t>(bi), block_codes, block_fine);
            }
        }
#endif
    } else {
        std::vector<std::uint16_t> block_codes(kEvalBlockRows * p);
        std::vector<std::int32_t> block_fine(fine_elems);
        for (std::size_t bi = 0; bi < n_blocks; ++bi) {
            eval_block(bi, block_codes.data(), block_fine.data());
        }
    }
}

void Evaluator::predict_raw_mixed(const Model& model, std::size_t n_rows,
                                  const std::vector<NumericColumnView>& num_cols_in,
                                  const std::vector<CategoricalColumnView>& cat_cols, double* out,
                                  std::size_t num_iteration, int n_jobs) {
    if (n_rows == 0U) {
        return;
    }
    const std::vector<NumericColumnView> num_cols = with_dual_views(model, num_cols_in);
    if (out == nullptr) {
        throw std::invalid_argument("Evaluator received null output pointer");
    }
    const std::size_t p = model.n_features;
    if (model.feature_kinds.size() != p || model.quantizers.size() != p ||
        model.cat_features.size() != p) {
        throw std::invalid_argument("Model feature metadata size mismatch");
    }

    std::size_t expected_num = 0U;
    std::size_t expected_cat = 0U;
    for (std::size_t f = 0; f < p; ++f) {
        if (model.feature_kinds[f] == 0U) {
            ++expected_num;
        } else {
            ++expected_cat;
        }
    }
    if (num_cols.size() != expected_num || cat_cols.size() != expected_cat) {
        throw std::invalid_argument("Evaluator mixed feature count mismatch");
    }

    struct MixedColMeta {
        bool is_cat = false;
        std::size_t sub_idx = 0U;
        Q16Quantizer quant;
        std::uint8_t other_code = 0U;
        std::uint8_t missing_code = 1U;
        std::vector<std::uint8_t> vocab_to_code;
        std::vector<std::uint32_t> vocab_hashes;
    };

    const bool has_ctrs = !model.ctr_tables.empty();
    std::vector<MixedColMeta> meta(p);
    std::vector<std::size_t> feature_to_cat_idx(p, 0U);
    std::size_t n_idx = 0U;
    std::size_t c_idx = 0U;
    for (std::size_t f = 0; f < p; ++f) {
        if (model.feature_kinds[f] == 0U) {
            meta[f].is_cat = false;
            meta[f].sub_idx = n_idx++;
            meta[f].quant =
                Q16Quantizer{model.quantizers[f].lo, model.quantizers[f].scale,
                             model.quantizers[f].is_constant, model.quantizers[f].knots};
        } else {
            const auto& cats = model.cat_features[f].categories;
            const auto other = static_cast<std::uint8_t>(cats.size());
            const auto missing = static_cast<std::uint8_t>(cats.size() + 1U);
            std::unordered_map<std::string_view, std::uint8_t> map;
            map.reserve(cats.size());
            for (std::size_t k = 0; k < cats.size(); ++k) {
                map.emplace(std::string_view(cats[k]), static_cast<std::uint8_t>(k));
            }
            const auto& col = cat_cols[c_idx];
            if (col.indices == nullptr) {
                throw std::invalid_argument("CategoricalColumnView received null indices pointer");
            }
            meta[f].is_cat = true;
            meta[f].sub_idx = c_idx;
            feature_to_cat_idx[f] = c_idx;
            ++c_idx;
            meta[f].other_code = other;
            meta[f].missing_code = missing;
            meta[f].vocab_to_code.resize(col.vocab.size(), other);
            if (has_ctrs) {
                meta[f].vocab_hashes.resize(col.vocab.size());
            }
            for (std::size_t v = 0; v < col.vocab.size(); ++v) {
                if (const auto it = map.find(std::string_view(col.vocab[v])); it != map.end()) {
                    meta[f].vocab_to_code[v] = it->second;
                }
                if (has_ctrs) {
                    meta[f].vocab_hashes[v] = cat_hash_string(col.vocab[v]);
                }
            }
        }
    }

    const std::size_t K = (model.objective == Objective::Multiclass && model.n_classes > 1U)
                              ? static_cast<std::size_t>(model.n_classes)
                              : 1U;
    if (K > 1U && model.init_scores.size() != K) {
        throw std::invalid_argument("Multiclass model init_scores size mismatch");
    }
    const std::size_t n_rounds = model.rounds_to_predict(num_iteration);

    const std::size_t n_blocks = (n_rows + kEvalBlockRows - 1U) / kEvalBlockRows;
    const int n_threads = resolve_num_threads(n_jobs);

    // MITER_EXP_BRD=oblfine: the fine codes of the features fine oblique splits project.
    const std::vector<std::uint8_t> fine_used = fine_features_of(model, n_rounds);
    const bool has_fine = !fine_used.empty();
    const std::size_t fine_elems = has_fine ? kEvalBlockRows * p : 0U;

    auto eval_block = [&](std::size_t blk_idx, std::uint16_t* block_codes,
                          std::uint32_t* block_cat_hashes, std::int32_t* block_fine) noexcept {
        const std::size_t base = blk_idx * kEvalBlockRows;
        const std::size_t blk = std::min(kEvalBlockRows, n_rows - base);

        for (std::size_t f = 0; f < p; ++f) {
            const MixedColMeta& m = meta[f];
            if (!m.is_cat) {
                const NumericColumnView& col = num_cols[m.sub_idx];
                const bool fine_f = has_fine && fine_used[f] != 0U;
                if (col.f64 != nullptr) {
                    for (std::size_t r = 0; r < blk; ++r) {
                        const double x = col.f64[(base + r) * col.row_stride];
                        block_codes[r * p + f] = m.quant.encode_u16(x);
                        if (fine_f) {
                            block_fine[r * p + f] = m.quant.encode_fine(x);
                        }
                    }
                } else {
                    for (std::size_t r = 0; r < blk; ++r) {
                        const double x = static_cast<double>(col.f32[(base + r) * col.row_stride]);
                        block_codes[r * p + f] = m.quant.encode_u16(x);
                        if (fine_f) {
                            block_fine[r * p + f] = m.quant.encode_fine(x);
                        }
                    }
                }
            } else {
                const CategoricalColumnView& col = cat_cols[m.sub_idx];
                const std::size_t vocab_sz = m.vocab_to_code.size();
                if (has_ctrs) {
                    for (std::size_t r = 0; r < blk; ++r) {
                        const std::int32_t idx = col.indices[base + r];
                        const bool valid = idx >= 0 && static_cast<std::size_t>(idx) < vocab_sz;
                        block_codes[r * p + f] = static_cast<std::uint16_t>(
                            valid ? m.vocab_to_code[static_cast<std::size_t>(idx)]
                                  : m.missing_code);
                        block_cat_hashes[r * expected_cat + m.sub_idx] =
                            valid ? m.vocab_hashes[static_cast<std::size_t>(idx)] : kMissingCatHash;
                    }
                } else {
                    for (std::size_t r = 0; r < blk; ++r) {
                        const std::int32_t idx = col.indices[base + r];
                        const std::uint8_t code =
                            (idx < 0 || static_cast<std::size_t>(idx) >= vocab_sz)
                                ? m.missing_code
                                : m.vocab_to_code[static_cast<std::size_t>(idx)];
                        block_codes[r * p + f] = static_cast<std::uint16_t>(code);
                    }
                }
            }
        }

        if (K == 1U) {
            for (std::size_t r = 0; r < blk; ++r) {
                double score = model.init_score;
                const std::uint16_t* row_codes = block_codes + r * p;
                const std::uint32_t* row_cats =
                    has_ctrs ? (block_cat_hashes + r * expected_cat) : nullptr;
                const std::int32_t* row_fine = has_fine ? block_fine + r * p : nullptr;
                for (std::size_t t = 0; t < n_rounds; ++t) {
                    score += eval_tree_u16(model.trees[t], row_codes, &model, row_cats,
                                           feature_to_cat_idx.data(), row_fine);
                }
                out[base + r] = score;
            }
        } else {
            for (std::size_t r = 0; r < blk; ++r) {
                const std::uint16_t* row_codes = block_codes + r * p;
                const std::uint32_t* row_cats =
                    has_ctrs ? (block_cat_hashes + r * expected_cat) : nullptr;
                const std::int32_t* row_fine = has_fine ? block_fine + r * p : nullptr;
                double* dst = out + (base + r) * K;
                for (std::size_t k = 0; k < K; ++k) {
                    dst[k] = model.init_scores[k];
                }
                for (std::size_t t = 0; t < n_rounds; ++t) {
                    add_round_u16(model, t, K, row_codes, dst, row_cats, feature_to_cat_idx.data(),
                                  row_fine);
                }
            }
        }
    };

    const std::size_t cat_buf_elems = has_ctrs ? (kEvalBlockRows * expected_cat) : 0U;
    if (n_threads > 1 && n_rows >= 4096U && n_blocks >= 2U) {
#ifdef _OPENMP
        const std::size_t block_elems = kEvalBlockRows * p;
        std::vector<std::uint16_t> all_block_codes(static_cast<std::size_t>(n_threads) *
                                                   block_elems);
        std::vector<std::uint32_t> all_block_cats(static_cast<std::size_t>(n_threads) *
                                                  cat_buf_elems);
        std::vector<std::int32_t> all_block_fine(static_cast<std::size_t>(n_threads) * fine_elems);
#pragma omp parallel num_threads(n_threads)
        {
            const auto tid = static_cast<std::size_t>(omp_get_thread_num());
            std::uint16_t* block_codes = all_block_codes.data() + tid * block_elems;
            std::uint32_t* block_cat_hashes =
                (cat_buf_elems > 0U) ? (all_block_cats.data() + tid * cat_buf_elems) : nullptr;
            std::int32_t* block_fine = all_block_fine.data() + tid * fine_elems;
#pragma omp for schedule(static)
            for (std::ptrdiff_t bi = 0; bi < static_cast<std::ptrdiff_t>(n_blocks); ++bi) {
                eval_block(static_cast<std::size_t>(bi), block_codes, block_cat_hashes, block_fine);
            }
        }
#endif
    } else {
        std::vector<std::uint16_t> block_codes(kEvalBlockRows * p);
        std::vector<std::uint32_t> block_cat_hashes(cat_buf_elems);
        std::vector<std::int32_t> block_fine(fine_elems);
        for (std::size_t bi = 0; bi < n_blocks; ++bi) {
            eval_block(bi, block_codes.data(), block_cat_hashes.data(), block_fine.data());
        }
    }
}

void Evaluator::predict_proba_from_raw(const double* raw, std::size_t n_rows, double* proba_2col) {
    for (std::size_t i = 0; i < n_rows; ++i) {
        const double p1 = sigmoid_libm(raw[i]);
        proba_2col[2U * i] = 1.0 - p1;
        proba_2col[2U * i + 1U] = p1;
    }
}

void Evaluator::predict_proba_softmax(const double* raw, std::size_t n_rows,
                                      std::uint32_t n_classes, double* proba_out) {
    if (n_rows == 0U) {
        return;
    }
    if (raw == nullptr || proba_out == nullptr) {
        throw std::invalid_argument("Evaluator::predict_proba_softmax received null pointer");
    }
    if (n_classes < 2U) {
        throw std::invalid_argument("predict_proba_softmax requires n_classes >= 2");
    }
    const auto K = static_cast<std::size_t>(n_classes);
    for (std::size_t i = 0; i < n_rows; ++i) {
        const double* src = raw + i * K;
        double* dst = proba_out + i * K;
        double max_z = src[0];
        for (std::size_t k = 1U; k < K; ++k) {
            max_z = std::max(max_z, src[k]);
        }
        double sum_exp = 0.0;
        for (std::size_t k = 0U; k < K; ++k) {
            const double e = std::exp(src[k] - max_z);
            dst[k] = e;
            sum_exp += e;
        }
        const double inv_sum = 1.0 / sum_exp;
        for (std::size_t k = 0U; k < K; ++k) {
            dst[k] *= inv_sum;
        }
    }
}

void Evaluator::add_tree_predictions_from_codes(
    const Tree& tree, const std::int16_t* codes_col_major, std::size_t n_rows,
    std::size_t n_num_features, const std::vector<std::size_t>& feature_to_num_idx, double* scores,
    const std::uint8_t* bins_col_major, int n_jobs, const std::uint32_t* row_subset,
    std::size_t n_subset, const Model* model, const std::uint32_t* cat_hashes_col_major,
    const std::vector<std::size_t>* feature_to_cat_idx, const std::int32_t* fine_col_major,
    std::size_t n_fine_cols) noexcept {
    const int n_threads = resolve_num_threads(n_jobs);
    // With a row subset only rows row_subset[0, n_subset) are scored (n_rows stays the stride).
    const std::size_t n_iter = (row_subset != nullptr) ? n_subset : n_rows;
    const bool use_omp = (n_threads > 1) && (n_iter >= 4096U);
    const bool has_codes = (n_num_features > 0U && codes_col_major != nullptr);
    const bool has_ctrs =
        (model != nullptr && cat_hashes_col_major != nullptr && feature_to_cat_idx != nullptr);
    const std::size_t vec_k = tree.is_vector() ? tree.leaf_values.size() / tree.n_leaves : 0U;

    // Direction of row i at split `node`: 0 left, 1 right, -1 when the inputs it needs were not
    // given (the row's walk stops and the tree adds nothing to it).
    auto direction = [&](const Node& node, std::size_t i) noexcept -> int {
        bool go_left = false;
        if (node.kind == NodeKind::Axis) {
            if (!has_codes) {
                return -1;
            }
            const std::size_t num_idx = feature_to_num_idx[node.feature];
            const std::uint16_t u =
                Q16Quantizer::to_unsigned_code(codes_col_major[num_idx * n_rows + i]);
            go_left = (u == kQ16NanCode) ? node.nan_go_left : (u < node.threshold_u16);
        } else if (node.kind == NodeKind::Categorical) {
            if (bins_col_major == nullptr) {
                return -1;
            }
            const std::uint8_t code =
                bins_col_major[static_cast<std::size_t>(node.feature) * n_rows + i];
            go_left = cat_bitset_test(tree.cat_bitsets[node.cat_bitset_offset], code);
        } else if (node.kind == NodeKind::Ctr) {
            if (!has_ctrs) {
                return -1;
            }
            const float val = eval_ctr_value(*model, node.feature, cat_hashes_col_major, n_rows, i,
                                             feature_to_cat_idx->data());
            go_left = (val < node.ctr_threshold);
        } else {
            if (!has_codes) {
                return -1;
            }
            const std::uint8_t k = node.oblique_k;
            if (k <= 3U && node.oblique_fine) { // MITER_EXP_BRD=oblfine
                std::int32_t cs[3] = {0, 0, 0};
                for (std::uint8_t q = 0; q < k; ++q) {
                    const std::size_t num_idx = feature_to_num_idx[node.oblique_features[q]];
                    if (fine_col_major == nullptr || num_idx >= n_fine_cols) {
                        return -1;
                    }
                    cs[q] = fine_col_major[num_idx * n_rows + i];
                }
                go_left = oblique_fine_goes_left(node, cs);
            } else if (k <= 3U) {
                const std::int16_t c0 =
                    codes_col_major[feature_to_num_idx[node.oblique_features[0]] * n_rows + i];
                const std::int16_t c1 =
                    codes_col_major[feature_to_num_idx[node.oblique_features[1]] * n_rows + i];
                const std::int16_t c2 =
                    (k == 3U)
                        ? codes_col_major[feature_to_num_idx[node.oblique_features[2]] * n_rows + i]
                        : static_cast<std::int16_t>(0);
                if (node.oblique_nan_fill) { // MITER_EXP_BRD=oblnan0
                    const std::int16_t cs[3] = {c0, c1, c2};
                    go_left = oblique_fill_goes_left(node, cs);
                } else if (c0 == kQ16SignedNanCode || c1 == kQ16SignedNanCode ||
                           (k == 3U && c2 == kQ16SignedNanCode)) {
                    go_left = node.nan_go_left;
                } else {
                    const std::int32_t p32 =
                        static_cast<std::int32_t>(node.oblique_weights[0]) * c0 +
                        static_cast<std::int32_t>(node.oblique_weights[1]) * c1 +
                        static_cast<std::int32_t>(node.oblique_weights[2]) * c2;
                    go_left = (p32 < node.threshold_i32);
                }
            } else {
                const auto& ov = tree.oblique_overflow[node.overflow_offset];
                std::int64_t acc = 0;
                bool missing = false;
                for (std::uint8_t q = 0; q < k; ++q) {
                    const std::int16_t c =
                        codes_col_major[feature_to_num_idx[ov.features[q]] * n_rows + i];
                    if (c == kQ16SignedNanCode) {
                        missing = true;
                        break;
                    }
                    acc += static_cast<std::int64_t>(ov.weights[q]) * static_cast<std::int64_t>(c);
                }
                go_left = missing ? node.nan_go_left : (acc < ov.threshold_i64);
            }
        }
        return go_left ? 0 : 1;
    };

    auto score_row = [&](std::size_t i) noexcept {
        if (tree.oblivious) {
            std::size_t leaf = 0U;
            for (const Node& node : tree.nodes) {
                const int dir = direction(node, i);
                if (dir < 0) {
                    return;
                }
                leaf = (leaf << 1U) | static_cast<std::size_t>(dir);
            }
            if (vec_k == 0U) {
                scores[i] += tree.leaf_values[leaf];
            } else {
                const double* v = tree.leaf_values.data() + leaf * vec_k;
                for (std::size_t k = 0; k < vec_k; ++k) {
                    scores[k * n_rows + i] += v[k];
                }
            }
            return;
        }
        std::uint32_t nid = 0U;
        for (;;) {
            const Node& node = tree.nodes[nid];
            if (node.kind == NodeKind::Leaf) {
                if (vec_k == 0U) {
                    scores[i] += node.leaf_value;
                } else {
                    const double* v = tree.leaf_values.data() + tree.leaf_slot(nid) * vec_k;
                    for (std::size_t k = 0; k < vec_k; ++k) {
                        scores[k * n_rows + i] += v[k];
                    }
                }
                break;
            }
            const int dir = direction(node, i);
            if (dir < 0) {
                break;
            }
            nid = (dir == 0) ? node.left_child : node.right_child;
        }
    };

    if (use_omp) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n_iter); ++i) {
            const auto t = static_cast<std::size_t>(i);
            score_row(row_subset != nullptr ? row_subset[t] : t);
        }
    } else {
        for (std::size_t t = 0; t < n_iter; ++t) {
            score_row(row_subset != nullptr ? row_subset[t] : t);
        }
    }
}

} // namespace miter
