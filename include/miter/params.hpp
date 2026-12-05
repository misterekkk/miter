#pragma once

#include <cstdint>

namespace miter {

/**
 * @brief Tree growth strategy: best-first leaf-wise (default) or level-wise symmetric (oblivious).
 */
enum class GrowPolicy : std::uint8_t {
    Leafwise = 0,
    Symmetric = 1,
};

/**
 * @brief Numeric feature quantization strategy to 16-bit codes.
 */
enum class QuantizerMode : std::uint8_t {
    Linear = 0,
    Quantile = 1,
    Auto = 2,
    /// One choice for the whole dataset: quantile codes for every numeric feature when the median
    /// numeric feature is heavy-tailed (log1p(excess kurtosis) >= 3 on the training rows), else
    /// linear.
    AutoDataset = 3,
};

/**
 * @brief Multiclass tree layout.
 *
 * `PerClass`: one tree per class per round. `Shared`: one symmetric structure per round, grown on a
 * random projection of the class gradients, with per-class leaf values (needs symmetric trees,
 * no bagging, at most 64 classes). `Auto`: `Shared` when those hold and there are at least 4
 * classes, else `PerClass` (E24a).
 */
enum class MulticlassTrees : std::uint8_t {
    Auto = 0,
    PerClass = 1,
    Shared = 2,
};

inline constexpr int kCtrComplexityAuto = -1;
/// honest_min_depth: off and "auto" (the default; see Params::honest_min_depth).
inline constexpr int kHonestOff = -1;
inline constexpr int kHonestAuto = -2;

/**
 * @brief Training and model hyperparameters for miter.
 *
 * Default values are the research protocol defaults (see ARCHITECTURE.md).
 */
struct Params {
    int n_estimators = 5000;
    double learning_rate = 0.05;
    int num_leaves = 31;
    int max_depth = -1;
    GrowPolicy grow_policy = GrowPolicy::Leafwise;
    int min_data_in_leaf = 20;
    double min_sum_hessian_in_leaf = 1e-3;
    double lambda_l2 = 1.0;
    double min_gain_to_split = 0.0;
    int max_bin = 255;
    int max_cat_to_onehot = 4;
    int min_data_per_group = 1;
    int max_categories = 253;
    double cat_smooth = 10.0;
    double cat_l2 = 10.0;
    int max_cat_threshold = 32;
    int m_mult = 2;
    int k_proj = 0;
    int oblique_max_depth = -1;
    int early_stopping_rounds = 50;
    /// Adaptive patience (AutoGluon's AdaptiveES): stop after
    /// max(early_stopping_rounds, round(early_stopping_rate * best_round + early_stopping_offset))
    /// rounds without improvement, best_round counted from 0. Rate 0 keeps the fixed patience.
    double early_stopping_rate = 0.0;
    int early_stopping_offset = 0;
    /// Also stop when the best validation loss fell by at most this fraction of the total
    /// improvement so far (initial loss - best loss) over the last `patience` rounds; 0 = off
    /// (patience only). Catches fits whose loss improves by ever smaller amounts forever.
    double early_stopping_tolerance = 1e-3;
    double time_limit = 0.0;
    /// Compute the training-set loss after every round (TrainResult::train_loss). Off: the list
    /// stays empty and each round skips one pass over the training rows. Training itself is the
    /// same either way. Not stored in model files.
    bool record_train_loss = false;
    int n_jobs = -1;
    std::uint64_t random_state = 0;
    /// Per-tree fraction of features (axis + categorical candidates and oblique pool), in (0, 1].
    double feature_fraction = 1.0;
    /// Per-tree fraction of rows (exact-size sample without replacement), in (0, 1].
    double bagging_fraction = 1.0;
    /// Axis candidates: one random valid threshold per feature instead of the best one.
    bool extra_trees = false;
    /// Symmetric trees: when a level has more rows than this, oblique directions are chosen on a
    /// deterministic sample of this many rows (one per block, at a hashed offset); the winner's
    /// threshold and gain are then computed exactly on all rows (0 = off).
    int oblique_sample_rows = 0;
    /// Symmetric trees: bundle mutually exclusive sparse numeric features (e.g. one-hot columns)
    /// into one histogram pass per bundle; splits stay on the original features (false = off).
    bool efb = false;
    /// CatBoost-style native online ordered CTR max combination complexity
    /// (-1 = auto, 0 = off, 1..3). Default 2 (E18): pairs of features.
    int max_ctr_complexity = 2;
    /// Smoothing prior weight for native online ordered CTRs (> 0).
    double ctr_prior_weight = 1.0;
    /// Number of deterministic permutations cycled across trees for native CTRs (>= 1).
    int ctr_n_permutations = 4;
    /// Maximum split borders discretized per native CTR candidate (in [1, 255]).
    int ctr_max_borders = 15;
    /// Native CTR splits only on categorical features with more categories than this; features
    /// with fewer are left to K1 splits (0 = the `max_cat_to_onehot` bound alone). Default 4
    /// (stage 5, CTRMC4): with `max_cat_to_onehot = 4`, CTRs on every feature with 5+ categories.
    int ctr_min_cardinality = 4;
    /// Sample-size-aware complexity regularization weight for native CTR combinations (>= 0).
    double ctr_model_size_reg = 0.5;
    /// CTR combinations: each projection used in the tree is extended with at most this many
    /// categorical features, those with the most split gain in this fit's earlier trees (ties: more
    /// categories first, then the lower index). 0 = every active categorical feature. Default 4
    /// (E18).
    int ctr_max_combo_partners = 4;
    /// Combinations (complexity 2 and 3) only with at least this many training rows; below, single
    /// features only (0 = no bound). Does not apply to "auto", which has its own small-sample rule.
    int ctr_combo_min_rows = 1000;
    /// Per-feature 16-bit numeric quantization mode (Linear, Quantile, or Auto).
    QuantizerMode quantizer_mode = QuantizerMode::Linear;
    /// Multiclass tree layout (see MulticlassTrees). Default Auto (E24a).
    MulticlassTrees multiclass_trees = MulticlassTrees::Auto;
    /// Symmetric trees: honest split selection (UnbiasedGBM-style, stage 4 "H3"). Each tree splits
    /// its rows by a hash into halves A and B; every level is chosen on A, and a level deeper than
    /// this value is kept only if its gain measured with B's gradients is > 0 (leaf values use
    /// all rows). kHonestOff (-1): off. kHonestAuto (-2, the default since stage 4 + its
    /// BeyondArena transfer check): 3 for binary fits of symmetric trees with at most 1,000
    /// training rows, else off. 0..8: on for every symmetric fit. Leaf-wise trees are unchanged.
    /// Changes training only.
    int honest_min_depth = kHonestAuto;
};

} // namespace miter
