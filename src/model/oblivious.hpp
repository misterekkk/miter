#pragma once

#include <miter/model.hpp>

#include <cstddef>

namespace miter {

/// Deepest oblivious tree miter writes or reads (symmetric trees grow to max_depth 1..8).
inline constexpr std::size_t kMaxObliviousDepth = 8U;

/// Whether symmetric trees are stored in the oblivious form (`Tree::oblivious`): the default.
/// The environment variable MITER_EXP_COMPACT_TREES=0 opts out (full trees, as miter 0.1, and
/// models load in the full form). Read when training starts and when a model is loaded.
[[nodiscard]] bool compact_trees_enabled() noexcept;

/// Tests: 1 / 0 force compact_trees_enabled() on / off, -1 (the default) reads the environment.
void set_compact_trees_override(int value) noexcept;

/// The full form of an oblivious tree, node for node as the symmetric learner writes it: level d
/// is nodes 2^d - 1 .. 2^(d+1) - 2 (children 2u + 1 and 2u + 2), every node of a level a copy of
/// the level's split with the gain on the level's first node only (0 on the others), then the
/// leaves. Leaves hold their value (single-output) or 0 with the values in `leaf_values` (vector
/// tree). A tree already in the full form is returned unchanged.
[[nodiscard]] Tree expand_oblivious(const Tree& tree);

/// The oblivious form of a full tree, if `expand_oblivious` gives it back: depth <=
/// kMaxObliviousDepth and every field of every node as the symmetric learner writes it (doubles
/// bit for bit; category sets and k > 3 oblique weights compared by content, since a loaded tree
/// holds one per node where training shares one per level). Returns false (and leaves `out`
/// alone) for any other tree, which then stays in the full form. For a tree training wrote,
/// expand_oblivious(out) equals `tree` exactly.
[[nodiscard]] bool to_oblivious(const Tree& tree, Tree& out);

/// Stores every tree of a symmetric model (`params.grow_policy` Symmetric) that `to_oblivious`
/// accepts in the oblivious form; others stay as they are. Returns the number of trees converted.
std::size_t compact_model_trees(Model& model);

/// The model with every tree in the full form (the layout of models saved before the oblivious
/// form existed).
[[nodiscard]] Model expand_model_trees(const Model& model);

} // namespace miter
