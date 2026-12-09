#include "model/lignum_export.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

#include "data/quantizer.hpp"
#include "model/oblivious.hpp"

namespace miter {

namespace {

// Order-preserving bijection between non-NaN doubles and signed 64-bit keys
// (-0.0 and +0.0 map to neighbouring keys; both encode identically).
std::int64_t double_key(double d) noexcept {
    const auto i = std::bit_cast<std::int64_t>(d);
    return (i < 0) ? (std::numeric_limits<std::int64_t>::min() - i) : i;
}

double key_double(std::int64_t k) noexcept {
    const std::int64_t i = (k < 0) ? (std::numeric_limits<std::int64_t>::min() - k) : k;
    return std::bit_cast<double>(i);
}

} // namespace

double axis_raw_threshold(const QuantizerInfo& q, std::uint16_t t) {
    if (t == 0U) {
        return -std::numeric_limits<double>::infinity();
    }
    if (t > kQ16MaxCode) {
        throw std::invalid_argument("axis_raw_threshold: threshold above the largest code");
    }
    const Q16Quantizer quant{q.lo, q.scale, q.is_constant, q.knots};
    // Invariant: encode(key_double(lo)) < t <= encode(key_double(hi)).
    std::uint64_t lo =
        static_cast<std::uint64_t>(double_key(-std::numeric_limits<double>::infinity()));
    std::uint64_t hi =
        static_cast<std::uint64_t>(double_key(std::numeric_limits<double>::infinity()));
    if (quant.encode_u16(key_double(static_cast<std::int64_t>(hi))) < t) {
        throw std::invalid_argument(
            "axis_raw_threshold: threshold not reachable (constant feature)");
    }
    if (quant.encode_u16(key_double(static_cast<std::int64_t>(lo))) >= t) {
        return -std::numeric_limits<double>::infinity();
    }
    // Unsigned arithmetic: the key range spans the whole int64 range.
    while (hi - lo > 1U) {
        const std::uint64_t mid = lo + (hi - lo) / 2U;
        if (quant.encode_u16(key_double(static_cast<std::int64_t>(mid))) >= t) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return key_double(static_cast<std::int64_t>(hi));
}

bool model_rounds_share_structure(const Model& model) {
    const std::size_t K =
        (model.objective == Objective::Multiclass && model.n_classes > 1U) ? model.n_classes : 1U;
    if (K < 2U || model.trees.empty() || model.trees.size() % K != 0U || model.shared_rounds()) {
        return false;
    }
    auto same = [](const Tree& a, const Tree& b) {
        if (a.nodes.size() != b.nodes.size() || a.n_leaves != b.n_leaves ||
            !a.leaf_values.empty() || !b.leaf_values.empty() ||
            a.cat_bitsets.size() != b.cat_bitsets.size() ||
            a.oblique_overflow.size() != b.oblique_overflow.size()) {
            return false;
        }
        for (std::size_t i = 0; i < a.nodes.size(); ++i) {
            const Node& x = a.nodes[i];
            const Node& y = b.nodes[i];
            if (x.kind != y.kind || std::bit_cast<std::uint64_t>(x.split_gain) !=
                                        std::bit_cast<std::uint64_t>(y.split_gain)) {
                return false;
            }
            if (x.kind == NodeKind::Leaf) {
                continue;
            }
            if (x.nan_go_left != y.nan_go_left || x.oblique_k != y.oblique_k ||
                x.left_child != y.left_child || x.right_child != y.right_child ||
                x.feature != y.feature || x.threshold_u16 != y.threshold_u16 ||
                x.threshold_i32 != y.threshold_i32 ||
                std::bit_cast<std::uint32_t>(x.ctr_threshold) !=
                    std::bit_cast<std::uint32_t>(y.ctr_threshold) ||
                !std::equal(std::begin(x.oblique_features), std::end(x.oblique_features),
                            std::begin(y.oblique_features)) ||
                !std::equal(std::begin(x.oblique_weights), std::end(x.oblique_weights),
                            std::begin(y.oblique_weights)) ||
                x.oblique_nan_fill != y.oblique_nan_fill || x.oblique_fine != y.oblique_fine ||
                x.oblique_threshold_i64 != y.oblique_threshold_i64 ||
                !std::equal(std::begin(x.oblique_fill), std::end(x.oblique_fill),
                            std::begin(y.oblique_fill)) ||
                x.overflow_offset != y.overflow_offset ||
                x.cat_bitset_offset != y.cat_bitset_offset ||
                std::bit_cast<std::uint64_t>(x.leaf_value) !=
                    std::bit_cast<std::uint64_t>(y.leaf_value)) {
                return false;
            }
        }
        for (std::size_t i = 0; i < a.cat_bitsets.size(); ++i) {
            if (a.cat_bitsets[i].words != b.cat_bitsets[i].words) {
                return false;
            }
        }
        return a.oblique_overflow.empty(); // overflow splits are not exported (k > 3)
    };
    auto leaves_last = [](const Tree& t) {
        if (t.n_leaves == 0U || t.n_leaves > t.nodes.size()) {
            return false;
        }
        const std::size_t first_leaf = t.nodes.size() - t.n_leaves;
        for (std::size_t i = 0; i < t.nodes.size(); ++i) {
            if ((t.nodes[i].kind == NodeKind::Leaf) != (i >= first_leaf)) {
                return false;
            }
        }
        return true;
    };
    for (std::size_t r = 0; r < model.trees.size(); r += K) {
        if (!leaves_last(model.trees[r])) {
            return false;
        }
        for (std::size_t k = 1; k < K; ++k) {
            if (!same(model.trees[r], model.trees[r + k])) {
                return false;
            }
        }
    }
    return true;
}

void compact_shared_rounds(Model& model) {
    if (!model_rounds_share_structure(model)) {
        return;
    }
    const std::size_t K = model.n_outputs();
    std::vector<Tree> rounds;
    rounds.reserve(model.trees.size() / K);
    for (std::size_t r = 0; r < model.trees.size(); r += K) {
        Tree t = std::move(model.trees[r]);
        const std::size_t L = t.n_leaves;
        const std::size_t first_leaf = t.nodes.size() - L;
        t.leaf_values.resize(L * K);
        for (std::size_t l = 0; l < L; ++l) {
            for (std::size_t k = 0; k < K; ++k) {
                const Tree& src = (k == 0U) ? t : model.trees[r + k];
                t.leaf_values[l * K + k] = src.nodes[first_leaf + l].leaf_value;
            }
        }
        for (std::size_t l = 0; l < L; ++l) {
            t.nodes[first_leaf + l].leaf_value = 0.0;
        }
        rounds.push_back(std::move(t));
    }
    model.trees = std::move(rounds);
}

RawForest export_raw_forest(const Model& model, std::size_t num_iteration, std::size_t first_round,
                            bool with_trees) {
    const std::uint32_t K =
        (model.objective == Objective::Multiclass && model.n_classes > 1U) ? model.n_classes : 1U;
    if (K > 1U && model.init_scores.size() != K) {
        throw std::invalid_argument("export_raw_forest: multiclass init_scores size mismatch");
    }
    RawForest out;
    out.init_score = model.init_score;
    out.n_classes = K;
    out.init_scores = model.init_scores;
    out.objective = model.objective;
    out.quantizers = model.quantizers;
    const std::size_t per_round = model.trees_per_round();
    const std::size_t n_rounds = model.rounds_to_predict(num_iteration);
    if (first_round > n_rounds) {
        throw std::invalid_argument("export_raw_forest: first_round beyond the model's rounds");
    }
    if (first_round > 0U) {
        out.init_score = 0.0;
        std::fill(out.init_scores.begin(), out.init_scores.end(), 0.0);
    }
    const std::size_t t0 = first_round * per_round;
    const std::size_t n_trees = n_rounds * per_round - t0;
    out.first_tree = t0;
    out.n_trees = n_trees;
    if (K > 1U) {
        out.tree_outputs.resize(n_trees);
        for (std::size_t t = 0; t < n_trees; ++t) {
            out.tree_outputs[t] = model.shared_rounds() ? kRawTreeOutputAll
                                                        : static_cast<std::uint16_t>((t0 + t) % K);
        }
    }
    if (with_trees) {
        out.trees.reserve(n_trees);
        for (std::size_t t = 0; t < n_trees; ++t) {
            out.trees.push_back(export_raw_tree(model, t0 + t, false));
        }
    }
    return out;
}

namespace {

/// Split `n` of `tree` in lignum's semantics, its children `left` / `right` (as miter's: left on
/// a miter "left" decision). Returns true when the children were swapped: a NaN-vs-rest split
/// (threshold 65535) goes out as threshold -inf with the children swapped and the default flipped.
/// `cache` remembers the last axis threshold found (the nodes of a symmetric level share it).
struct AxisCache {
    std::uint32_t feature = 0U;
    std::uint16_t u16 = 0U;
    double threshold = 0.0;
    bool valid = false;
};

bool export_split(const Model& model, const Tree& tree, const Node& n, std::uint32_t left,
                  std::uint32_t right, RawNode& r, AxisCache& cache) {
    r.left = left;
    r.right = right;
    r.default_right = !n.nan_go_left;
    switch (n.kind) {
    case NodeKind::Leaf:
        r.kind = RawNode::Kind::Leaf;
        r.value = n.leaf_value;
        break;
    case NodeKind::Axis:
        r.kind = RawNode::Kind::Numeric;
        r.feature = n.feature;
        if (n.threshold_u16 == kQ16NanCode) {
            // NaN-vs-rest split: every non-NaN value goes left. No double x satisfies
            // encode(x) >= 65535, so swap the children: threshold -inf sends every
            // non-NaN value right (to the old left child), NaN takes the flipped default.
            r.threshold = -std::numeric_limits<double>::infinity();
            r.left = right;
            r.right = left;
            r.default_right = n.nan_go_left;
            return true;
        }
        if (!cache.valid || cache.feature != n.feature || cache.u16 != n.threshold_u16) {
            cache.threshold = axis_raw_threshold(model.quantizers.at(n.feature), n.threshold_u16);
            cache.feature = n.feature;
            cache.u16 = n.threshold_u16;
            cache.valid = true;
        }
        r.threshold = cache.threshold;
        break;
    case NodeKind::Categorical: {
        r.kind = RawNode::Kind::Categorical;
        r.feature = n.feature;
        const CatBitset& bs = tree.cat_bitsets.at(n.cat_bitset_offset);
        for (unsigned c = 0; c < 256U; ++c) {
            if (cat_bitset_test(bs, static_cast<std::uint8_t>(c))) {
                r.cat_left_codes.push_back(static_cast<std::uint16_t>(c));
            }
        }
        // Missing values arrive as the MISSING code, never as NaN.
        r.default_right = false;
        break;
    }
    case NodeKind::Oblique:
        if (n.oblique_k > 3U) {
            throw std::invalid_argument("export_raw_forest: oblique split with k = " +
                                        std::to_string(n.oblique_k) + " (only k <= 3 is exported)");
        }
        if (n.oblique_nan_fill) {
            // MITER_EXP_BRD=oblnan0: lignum has no NaN fill; miter's evaluator predicts instead.
            throw std::invalid_argument(
                "export_raw_forest: oblique split with NaN fill codes (MITER_EXP_BRD=oblnan0)");
        }
        if (n.oblique_fine) {
            // MITER_EXP_BRD=oblfine: lignum routes on Q16 codes; miter's evaluator predicts
            // instead.
            throw std::invalid_argument(
                "export_raw_forest: oblique split on fine codes (MITER_EXP_BRD=oblfine)");
        }
        r.kind = RawNode::Kind::Oblique;
        r.k = n.oblique_k;
        for (int q = 0; q < 3; ++q) {
            r.features[q] = n.oblique_features[q];
            r.weights[q] = (q < n.oblique_k) ? n.oblique_weights[q] : std::int16_t{0};
        }
        if (r.k == 2U) {
            r.features[2] =
                r.features[0]; // weight 0: contributes nothing, NaN check is a duplicate
        }
        r.oblique_threshold = n.threshold_i32;
        break;
    case NodeKind::Ctr:
        r.kind = RawNode::Kind::Ctr;
        r.feature = n.feature;
        r.threshold = static_cast<double>(n.ctr_threshold);
        r.default_right = false;
        break;
    }
    return false;
}

} // namespace

RawTree export_raw_tree(const Model& model, std::size_t tree_index, bool keep_oblivious) {
    const Tree& stored = model.trees.at(tree_index);
    RawTree rt;
    AxisCache cache;
    if (stored.oblivious && keep_oblivious) {
        // One split per level; a level going out with swapped children (NaN-vs-rest) flips its
        // bit of every leaf's index (bit depth - 1 - d for level d).
        const std::size_t depth = stored.depth();
        rt.oblivious = true;
        rt.nodes.resize(depth);
        std::size_t flip = 0U;
        for (std::size_t d = 0; d < depth; ++d) {
            if (export_split(model, stored, stored.nodes[d], 0U, 0U, rt.nodes[d], cache)) {
                flip |= std::size_t{1} << (depth - 1U - d);
            }
        }
        const std::size_t n_leaves = std::size_t{1} << depth;
        const std::size_t width = stored.leaf_values.size() / n_leaves;
        if (flip == 0U) {
            rt.leaf_values = stored.leaf_values;
        } else {
            rt.leaf_values.resize(stored.leaf_values.size());
            for (std::size_t l = 0; l < n_leaves; ++l) {
                std::copy_n(stored.leaf_values.data() + ((l ^ flip) * width), width,
                            rt.leaf_values.data() + (l * width));
            }
        }
        return rt;
    }
    // lignum takes binary trees: an oblivious tree goes out in its full form (the nodes the
    // symmetric learner wrote before the oblivious form existed).
    Tree expanded;
    if (stored.oblivious) {
        expanded = expand_oblivious(stored);
    }
    const Tree& tree = stored.oblivious ? expanded : stored;
    rt.leaf_values = tree.leaf_values;
    rt.nodes.resize(tree.nodes.size());
    for (std::size_t i = 0; i < tree.nodes.size(); ++i) {
        const Node& n = tree.nodes[i];
        export_split(model, tree, n, n.left_child, n.right_child, rt.nodes[i], cache);
    }
    return rt;
}

} // namespace miter
