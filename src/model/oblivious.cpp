#include "model/oblivious.hpp"

#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace miter {

namespace {

/// Every field of a split node but its children, gain and the offsets of its category set /
/// oblique weights (compared by content in `same_tables`), doubles and floats bit for bit.
bool same_split(const Node& a, const Node& b) noexcept {
    for (int q = 0; q < 3; ++q) {
        if (a.oblique_features[q] != b.oblique_features[q] ||
            a.oblique_weights[q] != b.oblique_weights[q]) {
            return false;
        }
    }
    return a.kind == b.kind && a.nan_go_left == b.nan_go_left && a.oblique_k == b.oblique_k &&
           a.feature == b.feature && a.threshold_u16 == b.threshold_u16 &&
           a.threshold_i32 == b.threshold_i32 &&
           std::bit_cast<std::uint32_t>(a.ctr_threshold) ==
               std::bit_cast<std::uint32_t>(b.ctr_threshold) &&
           std::bit_cast<std::uint64_t>(a.leaf_value) == std::bit_cast<std::uint64_t>(b.leaf_value);
}

/// Whether split `a` of tree `ta` and split `b` of tree `tb` (equal by same_split) have the same
/// category set (Categorical) or weights and threshold (Oblique, k > 3). False for an offset out
/// of range.
bool same_tables(const Tree& ta, const Node& a, const Tree& tb, const Node& b) noexcept {
    if (a.kind == NodeKind::Categorical) {
        // MITER_EXP_CATROUTE: the routes of absent codes too (weights bit for bit).
        const CatRoute* ra = ta.cat_route(a);
        const CatRoute* rb = tb.cat_route(b);
        if ((ra == nullptr) != (rb == nullptr) ||
            (ra != nullptr && (ra->absent.words != rb->absent.words ||
                               std::bit_cast<std::uint64_t>(ra->left_weight) !=
                                   std::bit_cast<std::uint64_t>(rb->left_weight)))) {
            return false;
        }
        return a.cat_bitset_offset < ta.cat_bitsets.size() &&
               b.cat_bitset_offset < tb.cat_bitsets.size() &&
               ta.cat_bitsets[a.cat_bitset_offset].words ==
                   tb.cat_bitsets[b.cat_bitset_offset].words;
    }
    if (a.kind == NodeKind::Oblique && a.oblique_k > 3U) {
        if (a.overflow_offset >= ta.oblique_overflow.size() ||
            b.overflow_offset >= tb.oblique_overflow.size()) {
            return false;
        }
        const ObliqueOverflow& x = ta.oblique_overflow[a.overflow_offset];
        const ObliqueOverflow& y = tb.oblique_overflow[b.overflow_offset];
        return x.features == y.features && x.weights == y.weights &&
               x.threshold_i64 == y.threshold_i64 && x.features.size() == a.oblique_k &&
               x.weights.size() == a.oblique_k;
    }
    return a.cat_bitset_offset == b.cat_bitset_offset && a.overflow_offset == b.overflow_offset;
}

/// A leaf node as the symmetric learner writes it: a default node with kind Leaf and a value.
bool is_plain_leaf(const Node& n) noexcept {
    Node ref;
    ref.kind = NodeKind::Leaf;
    ref.leaf_value = n.leaf_value;
    return same_split(n, ref) && n.left_child == 0U && n.right_child == 0U &&
           n.cat_bitset_offset == 0U && n.overflow_offset == 0U &&
           std::bit_cast<std::uint64_t>(n.split_gain) == 0U;
}

} // namespace

namespace {
std::atomic<int> g_compact_override{-1};
} // namespace

void set_compact_trees_override(int value) noexcept {
    g_compact_override.store(value);
}

bool compact_trees_enabled() noexcept {
    const int forced = g_compact_override.load();
    if (forced >= 0) {
        return forced != 0;
    }
    // Read before any training thread starts; nothing in miter writes the environment.
    // On unless the variable is exactly "0" (the opt-out).
    const char* v = std::getenv("MITER_EXP_COMPACT_TREES"); // NOLINT(concurrency-mt-unsafe)
    return v == nullptr || std::strcmp(v, "0") != 0;
}

Tree expand_oblivious(const Tree& tree) {
    if (!tree.oblivious) {
        return tree;
    }
    const std::size_t depth = tree.depth();
    const std::size_t n_leaves = std::size_t{1} << depth;
    const bool vector = tree.is_vector();
    Tree out;
    out.oblique_overflow = tree.oblique_overflow;
    out.cat_bitsets = tree.cat_bitsets;
    out.cat_routes = tree.cat_routes;
    out.n_leaves = static_cast<std::uint32_t>(n_leaves);
    if (vector) {
        out.leaf_values = tree.leaf_values;
    }
    out.nodes.resize(2U * n_leaves - 1U);
    for (std::size_t d = 0U; d < depth; ++d) {
        const std::size_t level_start = (std::size_t{1} << d) - 1U;
        const std::size_t level_cnt = std::size_t{1} << d;
        for (std::size_t k = 0U; k < level_cnt; ++k) {
            const std::size_t u = level_start + k;
            Node nd = tree.nodes[d];
            nd.left_child = static_cast<std::uint32_t>(2U * u + 1U);
            nd.right_child = static_cast<std::uint32_t>(2U * u + 2U);
            nd.split_gain = (k == 0U) ? tree.nodes[d].split_gain : 0.0;
            out.nodes[u] = nd;
        }
    }
    for (std::size_t l = 0U; l < n_leaves; ++l) {
        Node& ln = out.nodes[(n_leaves - 1U) + l];
        ln.kind = NodeKind::Leaf;
        ln.leaf_value = vector ? 0.0 : tree.leaf_values[l];
    }
    return out;
}

bool to_oblivious(const Tree& tree, Tree& out) {
    if (tree.oblivious) {
        out = tree;
        return true;
    }
    const std::size_t nl = tree.n_leaves;
    if (nl < 1U || (nl & (nl - 1U)) != 0U || tree.nodes.size() != 2U * nl - 1U) {
        return false;
    }
    const auto depth = static_cast<std::size_t>(std::countr_zero(nl));
    if (depth > kMaxObliviousDepth) {
        return false;
    }
    const bool vector = tree.is_vector();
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
            if (!same_split(nd, first) || !same_tables(tree, nd, tree, first) ||
                nd.left_child != static_cast<std::uint32_t>(2U * u + 1U) ||
                nd.right_child != static_cast<std::uint32_t>(2U * u + 2U)) {
                return false;
            }
            if (k > 0U && std::bit_cast<std::uint64_t>(nd.split_gain) != 0U) {
                return false;
            }
        }
    }
    for (std::size_t l = 0U; l < nl; ++l) {
        const Node& ln = tree.nodes[(nl - 1U) + l];
        if (!is_plain_leaf(ln) || (vector && std::bit_cast<std::uint64_t>(ln.leaf_value) != 0U)) {
            return false;
        }
    }
    // One category set / oblique weight list per level, in level order (as training writes them;
    // a loaded full tree holds one per node).
    Tree t;
    t.oblivious = true;
    t.n_leaves = tree.n_leaves;
    t.nodes.reserve(depth);
    for (std::size_t d = 0U; d < depth; ++d) {
        Node nd = tree.nodes[(std::size_t{1} << d) - 1U];
        nd.left_child = 0U;
        nd.right_child = 0U;
        if (nd.kind == NodeKind::Categorical) {
            if (const CatRoute* r = tree.cat_route(nd)) { // MITER_EXP_CATROUTE
                t.cat_routes.resize(t.cat_bitsets.size());
                t.cat_routes.push_back(*r);
            }
            t.cat_bitsets.push_back(tree.cat_bitsets[nd.cat_bitset_offset]);
            nd.cat_bitset_offset = static_cast<std::uint32_t>(t.cat_bitsets.size() - 1U);
        } else if (nd.kind == NodeKind::Oblique && nd.oblique_k > 3U) {
            t.oblique_overflow.push_back(tree.oblique_overflow[nd.overflow_offset]);
            nd.overflow_offset = static_cast<std::uint32_t>(t.oblique_overflow.size() - 1U);
        }
        t.nodes.push_back(nd);
    }
    if (vector) {
        t.leaf_values = tree.leaf_values;
    } else {
        t.leaf_values.resize(nl);
        for (std::size_t l = 0U; l < nl; ++l) {
            t.leaf_values[l] = tree.nodes[(nl - 1U) + l].leaf_value;
        }
    }
    out = std::move(t);
    return true;
}

std::size_t compact_model_trees(Model& model) {
    if (model.params.grow_policy != GrowPolicy::Symmetric) {
        return 0U;
    }
    std::size_t converted = 0U;
    for (Tree& tree : model.trees) {
        if (tree.oblivious) {
            continue;
        }
        Tree t;
        if (to_oblivious(tree, t)) {
            tree = std::move(t);
            ++converted;
        }
    }
    return converted;
}

Model expand_model_trees(const Model& model) {
    Model out = model;
    for (Tree& tree : out.trees) {
        if (tree.oblivious) {
            tree = expand_oblivious(tree);
        }
    }
    return out;
}

} // namespace miter
