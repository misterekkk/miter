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
};

inline constexpr int kCtrComplexityAuto = -1;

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
    int min_data_per_group = 100;
    int max_categories = 253;
    double cat_smooth = 10.0;
    double cat_l2 = 10.0;
    int max_cat_threshold = 32;
    int m_mult = 2;
    int k_proj = 0;
    int oblique_max_depth = -1;
    int early_stopping_rounds = 50;
    double time_limit = 0.0;
    int n_jobs = -1;
    std::uint64_t random_state = 0;
    /// Per-tree fraction of features (axis + categorical candidates and oblique pool), in (0, 1].
    double feature_fraction = 1.0;
    /// Per-tree fraction of rows (exact-size sample without replacement), in (0, 1].
    double bagging_fraction = 1.0;
    /// Axis candidates: one random valid threshold per feature instead of the best one.
    bool extra_trees = false;
    /// Symmetric trees: when a level has more rows than this, oblique directions are chosen on a
    /// deterministic strided sample of this many rows; the winner's threshold and gain are then
    /// computed exactly on all rows (0 = off).
    int oblique_sample_rows = 0;
    /// Symmetric trees: bundle mutually exclusive sparse numeric features (e.g. one-hot columns)
    /// into one histogram pass per bundle; splits stay on the original features (false = off).
    bool efb = false;
    /// CatBoost-style native online ordered CTR max combination complexity
    /// (-1 = auto, 0 = off, 1..3).
    int max_ctr_complexity = 1;
    /// Smoothing prior weight for native online ordered CTRs (> 0).
    double ctr_prior_weight = 1.0;
    /// Number of deterministic permutations cycled across trees for native CTRs (>= 1).
    int ctr_n_permutations = 4;
    /// Maximum split borders discretized per native CTR candidate (in [1, 255]).
    int ctr_max_borders = 15;
    /// Native CTR splits only on categorical features with more categories than this; features
    /// with fewer are left to K1 splits (0 = the `max_cat_to_onehot` bound alone).
    int ctr_min_cardinality = 16;
    /// Multiclass curvature: false = 2p(1-p) (the diagonal-dominance bound), true = |p - y|, which
    /// bounds every leaf value by 1 and does not vanish on rare classes (experiment E9).
    bool multiclass_residual_hessian = false;
    /// Multiclass curvature when multiclass_residual_hessian is false (experiment E11): 0 =
    /// 2p(1-p), 2 = K/(K-1) p(1-p) (LightGBM), 3 = 0.51 max(1, 2 p_y) |p - y| (XGBoost PR #12537,
    /// empirical).
    int multiclass_hessian_rule = 0;
    /// Multiclass tree structure (experiment E12): 0 = one tree per class per round; otherwise one
    /// symmetric structure per round shared by the K classes, grown on a one-column sketch of the
    /// gradient matrix with unit hessians (SketchBoost; CatBoost scores splits without hessians),
    /// 1 = random projection G v, v ~ N(0, I) per round, 2 = the class with the largest sum of g^2.
    /// Each class then gets its own Newton leaf values on that structure.
    int multiclass_shared_tree = 0;
    /// Binary objective: Newton steps per leaf value (1 = the single step from the split's gradient
    /// sums; > 1 refines each leaf on its own rows, as CatBoost does for Logloss) (experiment E9).
    int leaf_newton_steps = 1;
    /// Binary objective: bound on |leaf value| before the learning rate (0 = none) (experiment E9).
    double max_delta_step = 0.0;
    /// Symmetric trees: noise in split selection (CatBoost's random_strength). Each candidate's
    /// score sqrt(gain + parent) gets N(0, sd^2), sd = random_strength * rms(g) / sqrt(mean h) *
    /// n / (n + exp(round * learning_rate)), so it fades as the model grows; 0 = off (experiment
    /// E10).
    double random_strength = 0.0;
    /// Sample-size-aware complexity regularization weight for native CTR combinations (>= 0).
    double ctr_model_size_reg = 0.5;
    /// Whether to allow binary numeric-split x categorical CTR combinations.
    bool ctr_num_combinations = false;
    /// Multiplicative gain hurdle required for numeric x categorical CTR splits (>= 1.0).
    double ctr_num_gain_margin = 1.0;
    /// Maximum tree depth at which Axis splits are recorded for numeric x cat CTR (-1 = all).
    int ctr_num_max_depth = -1;
    /// Progressive penalty for creating brand-new numeric x cat CTR projections (>= 0.0).
    double ctr_new_table_penalty = 0.0;
    /// When true, numeric x cat combinations skip low-cardinality (<= max_cat_to_onehot) cats.
    bool ctr_num_skip_onehot = false;
    /// CatBoost-style numeric x categorical CTRs (experiment E14): the base of a combination is
    /// every axis split of the current tree so far (not one split), plus one categorical feature.
    bool ctr_num_tree_base = false;
    /// Per-feature 16-bit numeric quantization mode (Linear, Quantile, or Auto).
    QuantizerMode quantizer_mode = QuantizerMode::Linear;
};

} // namespace miter
