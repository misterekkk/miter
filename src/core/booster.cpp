#include "core/booster.hpp"

#include <miter/miter.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "core/ctr.hpp"
#include "core/objective.hpp"
#include "core/rng.hpp"
#include "core/symmetric_tree.hpp"
#include "core/tree_learner.hpp"
#include "model/evaluator.hpp"

namespace miter {

namespace {

constexpr std::uint64_t kPurposeSharedSketch = 0x5E12U;
/// Shared multiclass trees: largest K (one random projection coefficient per class on the stack).
constexpr std::size_t kSharedMaxClasses = 64U;
/// `MulticlassTrees::Auto` uses shared trees from this many classes on (E24a: k0 = 4).
constexpr std::size_t kSharedAutoMinClasses = 4U;

/// Whether this multiclass fit grows one shared symmetric structure per round (E24a `SH_RP`)
/// instead of one tree per class.
bool use_shared_multiclass(const Params& params, std::size_t K) {
    const bool eligible = params.grow_policy == GrowPolicy::Symmetric &&
                          params.bagging_fraction >= 1.0 && K <= kSharedMaxClasses;
    switch (params.multiclass_trees) {
    case MulticlassTrees::PerClass:
        return false;
    case MulticlassTrees::Shared:
        if (!eligible) {
            throw std::invalid_argument("multiclass_trees='shared' requires symmetric trees, "
                                        "bagging_fraction = 1 and at most 64 classes");
        }
        return true;
    case MulticlassTrees::Auto:
        return eligible && K >= kSharedAutoMinClasses;
    }
    return false;
}

/// Rounds without improvement after which training stops. best_iter counts rounds (1 for the
/// first), so AutoGluon's best_round, counted from 0, is best_iter - 1.
int early_stopping_patience(const Params& params, std::size_t best_iter) {
    if (params.early_stopping_rate == 0.0) {
        return params.early_stopping_rounds;
    }
    const double best_round = best_iter > 0U ? static_cast<double>(best_iter - 1U) : 0.0;
    const double adaptive = std::round(params.early_stopping_rate * best_round +
                                       static_cast<double>(params.early_stopping_offset));
    constexpr double kMaxInt = static_cast<double>(std::numeric_limits<int>::max());
    const int clamped = (!std::isfinite(adaptive) || adaptive >= kMaxInt)
                            ? std::numeric_limits<int>::max()
                            : static_cast<int>(std::max(0.0, adaptive));
    return std::max(params.early_stopping_rounds, clamped);
}

void prune_unused_ctr_tables(Model& model) {
    if (model.ctr_tables.empty()) {
        return;
    }
    const std::size_t n_tables = model.ctr_tables.size();
    std::vector<std::uint8_t> table_used(n_tables, 0U);
    for (const Tree& tree : model.trees) {
        for (const Node& nd : tree.nodes) {
            if (nd.kind == NodeKind::Ctr && nd.feature < n_tables) {
                table_used[nd.feature] = 1U;
            }
        }
    }

    std::vector<std::uint32_t> table_remap(n_tables, 0U);
    std::vector<CtrTable> kept_tables;
    kept_tables.reserve(n_tables);
    std::vector<std::uint8_t> proj_used(model.ctr_projections.size(), 0U);
    for (std::size_t id = 0; id < n_tables; ++id) {
        if (table_used[id] != 0U) {
            table_remap[id] = static_cast<std::uint32_t>(kept_tables.size());
            const std::uint32_t pid = model.ctr_tables[id].projection;
            if (pid < proj_used.size()) {
                proj_used[pid] = 1U;
            }
            kept_tables.push_back(std::move(model.ctr_tables[id]));
        }
    }
    if (kept_tables.size() == n_tables) {
        model.ctr_tables = std::move(kept_tables);
        return;
    }

    std::vector<std::uint32_t> proj_remap(model.ctr_projections.size(), 0U);
    std::vector<CtrProjection> kept_projs;
    kept_projs.reserve(model.ctr_projections.size());
    for (std::size_t p = 0; p < model.ctr_projections.size(); ++p) {
        if (proj_used[p] != 0U) {
            proj_remap[p] = static_cast<std::uint32_t>(kept_projs.size());
            kept_projs.push_back(std::move(model.ctr_projections[p]));
        }
    }
    for (CtrTable& tbl : kept_tables) {
        tbl.projection = proj_remap[tbl.projection];
    }
    for (Tree& tree : model.trees) {
        for (Node& nd : tree.nodes) {
            if (nd.kind == NodeKind::Ctr) {
                nd.feature = table_remap[nd.feature];
            }
        }
    }
    model.ctr_tables = std::move(kept_tables);
    model.ctr_projections = std::move(kept_projs);
}

// MITER_EXP_LINESEARCH (experiment, off by default): Friedman's whole-tree line search. After a
// tree is grown (its shrunk step d_i = lr * t_i), rho* = argmin_rho L(F_prev + rho * t) and the
// step becomes lr * rho* * t (scores and leaf values scaled by rho*). Values: unset or "0" = off;
// "newton" = 1-D Newton on the training loss; "armijo" = backtracking from rho = 1 (halving until
// L(F + rho t) <= L(F) + 1e-4 rho g.t) on the training loss; "newton_val" = 1-D Newton on the
// validation rows (the early-stopping rows: biased, an upper bound). MITER_EXP_LINESEARCH_LOG=1
// prints rho* per round to stderr.
int linesearch_mode() {
    const char* v = std::getenv("MITER_EXP_LINESEARCH"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || std::strcmp(v, "0") == 0) {
        return 0;
    }
    if (std::strcmp(v, "armijo") == 0) {
        return 2;
    }
    if (std::strcmp(v, "newton_val") == 0) {
        return 3;
    }
    return 1;
}

double ls_loss(Objective objective, std::span<const double> prev, std::span<const double> delta,
               std::span<const double> y, std::span<const double> w, double scale) {
    double s = 0.0;
    for (std::size_t i = 0; i < prev.size(); ++i) {
        const double f = prev[i] + scale * delta[i];
        const double wi = w.empty() ? 1.0 : w[i];
        if (objective == Objective::Binary) {
            s += wi *
                 ((f > 0.0 ? f + std::log1p(std::exp(-f)) : std::log1p(std::exp(f))) - y[i] * f);
        } else {
            s += wi * 0.5 * (f - y[i]) * (f - y[i]);
        }
    }
    return s;
}

double armijo_rho(Objective objective, std::span<const double> prev, std::span<const double> delta,
                  std::span<const double> y, std::span<const double> w, double lr) {
    double gt = 0.0; // directional derivative along t = delta / lr at rho = 0
    for (std::size_t i = 0; i < prev.size(); ++i) {
        const double wi = w.empty() ? 1.0 : w[i];
        const double gi = (objective == Objective::Binary)
                              ? (1.0 / (1.0 + std::exp(-prev[i])) - y[i])
                              : (prev[i] - y[i]);
        gt += wi * gi * delta[i] / lr;
    }
    const double l0 = ls_loss(objective, prev, delta, y, w, 0.0);
    double rho = 1.0;
    for (int it = 0; it < 30; ++it) {
        if (ls_loss(objective, prev, delta, y, w, rho / lr) <= l0 + 1e-4 * rho * gt) {
            return rho;
        }
        rho *= 0.5;
    }
    return rho;
}

double whole_tree_rho(Objective objective, std::span<const double> prev,
                      std::span<const double> delta, std::span<const double> y,
                      std::span<const double> w, double lr) {
    const std::size_t n = prev.size();
    double rho = 1.0;
    for (int it = 0; it < 8; ++it) {
        double d1 = 0.0;
        double d2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double t = delta[i] / lr;
            const double f = prev[i] + rho * t;
            const double wi = w.empty() ? 1.0 : w[i];
            if (objective == Objective::Binary) {
                const double p = 1.0 / (1.0 + std::exp(-f));
                d1 += wi * (p - y[i]) * t;
                d2 += wi * std::max(p * (1.0 - p), 1e-16) * t * t;
            } else {
                d1 += wi * (f - y[i]) * t;
                d2 += wi * t * t;
            }
        }
        if (!(d2 > 0.0)) {
            break;
        }
        const double step = d1 / d2;
        rho = std::clamp(rho - step, 0.05, 20.0);
        if (std::abs(step) < 1e-7) {
            break;
        }
    }
    return rho;
}

void scale_tree(Tree& tree, double factor) {
    for (double& v : tree.leaf_values) {
        v *= factor;
    }
    for (Node& nd : tree.nodes) {
        if (nd.kind == NodeKind::Leaf) {
            nd.leaf_value *= factor;
        }
    }
}

void validate_params(const Params& params) {
    if (params.n_estimators < 1) {
        throw std::invalid_argument("n_estimators must be >= 1");
    }
    if (!std::isfinite(params.early_stopping_rate) || params.early_stopping_rate < 0.0) {
        throw std::invalid_argument("early_stopping_rate must be finite and >= 0");
    }
    if (params.early_stopping_offset < 0) {
        throw std::invalid_argument("early_stopping_offset must be >= 0");
    }
    if (!std::isfinite(params.learning_rate) || params.learning_rate <= 0.0) {
        throw std::invalid_argument("learning_rate must be finite and > 0");
    }
    if (params.num_leaves < 2) {
        throw std::invalid_argument("num_leaves must be >= 2");
    }
    if (params.grow_policy != GrowPolicy::Leafwise && params.grow_policy != GrowPolicy::Symmetric) {
        throw std::invalid_argument("grow_policy must be Leafwise or Symmetric");
    }
    if (params.grow_policy == GrowPolicy::Symmetric) {
        const int sym_depth = (params.max_depth > 0) ? params.max_depth : 6;
        if (sym_depth < 1 || sym_depth > 8) {
            throw std::invalid_argument(
                "For symmetric grow_policy, max_depth must be -1 or in [1, 8]");
        }
    }
    if (params.min_data_in_leaf < 1) {
        throw std::invalid_argument("min_data_in_leaf must be >= 1");
    }
    if (!std::isfinite(params.min_sum_hessian_in_leaf) || params.min_sum_hessian_in_leaf < 0.0) {
        throw std::invalid_argument("min_sum_hessian_in_leaf must be finite and >= 0");
    }
    if (!std::isfinite(params.lambda_l2) || params.lambda_l2 < 0.0) {
        throw std::invalid_argument("lambda_l2 must be finite and >= 0");
    }
    if (!std::isfinite(params.min_gain_to_split) || params.min_gain_to_split < 0.0) {
        throw std::invalid_argument("min_gain_to_split must be finite and >= 0");
    }
    if (params.max_bin < 2 || params.max_bin > 255) {
        throw std::invalid_argument("max_bin must be in [2, 255]");
    }
    if (params.max_cat_to_onehot < 1) {
        throw std::invalid_argument("max_cat_to_onehot must be >= 1");
    }
    if (params.min_data_per_group < 1) {
        throw std::invalid_argument("min_data_per_group must be >= 1");
    }
    if (params.max_categories < 1 || params.max_categories > 253) {
        throw std::invalid_argument("max_categories must be in [1, 253]");
    }
    if (!std::isfinite(params.cat_smooth) || params.cat_smooth < 0.0) {
        throw std::invalid_argument("cat_smooth must be finite and >= 0");
    }
    if (!std::isfinite(params.cat_l2) || params.cat_l2 < 0.0) {
        throw std::invalid_argument("cat_l2 must be finite and >= 0");
    }
    if (params.max_cat_threshold < 1) {
        throw std::invalid_argument("max_cat_threshold must be >= 1");
    }
    if (params.m_mult < 0) {
        throw std::invalid_argument("m_mult must be >= 0");
    }
    if (!(params.feature_fraction > 0.0 && params.feature_fraction <= 1.0)) {
        throw std::invalid_argument("feature_fraction must be in (0, 1]");
    }
    if (!(params.bagging_fraction > 0.0 && params.bagging_fraction <= 1.0)) {
        throw std::invalid_argument("bagging_fraction must be in (0, 1]");
    }
    if (params.k_proj != 0 && (params.k_proj < 2 || params.k_proj > 8)) {
        throw std::invalid_argument("k_proj must be 0 or in [2, 8]");
    }
    if (params.max_ctr_complexity != kCtrComplexityAuto &&
        (params.max_ctr_complexity < 0 || params.max_ctr_complexity > 3)) {
        throw std::invalid_argument("max_ctr_complexity must be -1 (auto) or in [0, 3]");
    }
    if (!std::isfinite(params.ctr_prior_weight) || params.ctr_prior_weight <= 0.0) {
        throw std::invalid_argument("ctr_prior_weight must be finite and > 0");
    }
    if (params.ctr_n_permutations < 1) {
        throw std::invalid_argument("ctr_n_permutations must be >= 1");
    }
    if (params.ctr_max_borders < 1 || params.ctr_max_borders > 255) {
        throw std::invalid_argument("ctr_max_borders must be in [1, 255]");
    }
    if (!std::isfinite(params.ctr_model_size_reg) || params.ctr_model_size_reg < 0.0) {
        throw std::invalid_argument("ctr_model_size_reg must be finite and >= 0");
    }
    if (params.quantizer_mode != QuantizerMode::Linear &&
        params.quantizer_mode != QuantizerMode::Quantile &&
        params.quantizer_mode != QuantizerMode::Auto &&
        params.quantizer_mode != QuantizerMode::AutoDataset) {
        throw std::invalid_argument("quantizer_mode must be Linear, Quantile, Auto or AutoDataset");
    }
}

double compute_weighted_target_mean(std::span<const double> y,
                                    std::span<const double> sample_weight) noexcept {
    double wy = 0.0;
    double sw = 0.0;
    const bool has_w = !sample_weight.empty();
    for (std::size_t i = 0; i < y.size(); ++i) {
        const double w = has_w ? sample_weight[i] : 1.0;
        wy += w * y[i];
        sw += w;
    }
    return (sw > 0.0) ? (wy / sw) : 0.0;
}

} // namespace

TrainResult fit_booster(const Dataset& ds, Objective objective, std::span<const double> y,
                        std::span<const double> sample_weight, const TransformedData* valid_ds,
                        std::span<const double> y_valid,
                        std::span<const double> valid_sample_weight, const Params& params) {
    validate_params(params);
    if (y.size() != ds.n_rows()) {
        throw std::invalid_argument("Target array y length must match dataset n_rows");
    }
    if (objective == Objective::Multiclass) {
        const std::uint32_t k_classes = infer_and_validate_multiclass_targets(y, sample_weight, 0U);
        if (k_classes < 2U) {
            throw std::invalid_argument("Multiclass objective requires at least 2 classes");
        }
        const auto K = static_cast<std::size_t>(k_classes);
        const bool has_valid = (valid_ds != nullptr);
        if (has_valid) {
            if (valid_ds->n_features != ds.n_features() ||
                valid_ds->n_num_features != ds.n_num_features()) {
                throw std::invalid_argument("Validation dataset feature count mismatch");
            }
            if (y_valid.size() != valid_ds->n_rows) {
                throw std::invalid_argument("Validation target y_valid length mismatch");
            }
            infer_and_validate_multiclass_targets(y_valid, valid_sample_weight, k_classes);
        }

        const std::size_t n = ds.n_rows();
        const std::size_t p = ds.n_features();

        Model model;
        model.miter_version = std::string(version());
        model.objective = Objective::Multiclass;
        model.init_score = 0.0;
        model.n_classes = k_classes;
        model.init_scores =
            compute_multiclass_init_scores(y, sample_weight, k_classes, params.n_jobs);
        model.learning_rate = params.learning_rate;
        model.n_features = p;
        model.params = params;
        model.feature_names = ds.feature_names();
        model.feature_kinds.resize(p);
        model.quantizers.resize(p);
        model.cat_features.resize(p);
        std::vector<std::size_t> feature_to_num_idx(p, 0U);

        const auto& kinds = ds.feature_kinds();
        for (std::size_t f = 0; f < p; ++f) {
            model.feature_kinds[f] = (kinds[f] == FeatureKind::Categorical) ? 1U : 0U;
        }
        const auto& num_indices = ds.num_feature_indices();
        for (std::size_t j = 0; j < num_indices.size(); ++j) {
            const std::size_t f = num_indices[j];
            const auto& q = ds.quantizer(j);
            model.quantizers[f] = QuantizerInfo{q.lo, q.scale, q.is_constant, q.knots};
            feature_to_num_idx[f] = j;
        }
        for (const std::size_t f : ds.cat_feature_indices()) {
            model.cat_features[f].categories = ds.cat_encoder(f).categories;
        }

        std::vector<double> scores(K * n);
        std::vector<double> valid_scores(has_valid ? K * valid_ds->n_rows : 0U);
        for (std::size_t k = 0; k < K; ++k) {
            std::fill(scores.begin() + static_cast<std::ptrdiff_t>(k * n),
                      scores.begin() + static_cast<std::ptrdiff_t>((k + 1U) * n),
                      model.init_scores[k]);
            if (has_valid) {
                std::fill(valid_scores.begin() + static_cast<std::ptrdiff_t>(k * valid_ds->n_rows),
                          valid_scores.begin() +
                              static_cast<std::ptrdiff_t>((k + 1U) * valid_ds->n_rows),
                          model.init_scores[k]);
            }
        }
        std::vector<float> g(K * n);
        std::vector<float> h(K * n);

        TreeWorkspace ws;
        ws.prepare(ds, params);

        bool ctr_active =
            ((params.max_ctr_complexity > 0 || params.max_ctr_complexity == kCtrComplexityAuto) &&
             ds.n_cat_features() > 0U && params.grow_policy == GrowPolicy::Symmetric);
        CtrTrainingState ctr_state;
        std::vector<double> mc_class_y;
        std::vector<double> mc_class_prior;
        if (ctr_active) {
            ctr_state.prepare(ds, params, K);
            if (ctr_state.effective_max_complexity == 0) {
                ctr_active = false;
            }
        }
        if (ctr_active) {
            mc_class_y.resize(K * n);
            mc_class_prior.assign(K, 0.0);
            const bool has_w = !sample_weight.empty();
            double total_w = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double w = has_w ? sample_weight[i] : 1.0;
                total_w += w;
                const auto yi = static_cast<std::size_t>(y[i]);
                mc_class_y[yi * n + i] = 1.0;
                mc_class_prior[yi] += w;
            }
            if (total_w > 0.0) {
                for (std::size_t k = 0; k < K; ++k) {
                    mc_class_prior[k] /= total_w;
                }
            }
        }

        const bool shared = use_shared_multiclass(params, K);
        std::vector<float> sketch_g;
        std::vector<float> sketch_h;
        if (shared) {
            sketch_g.resize(n);
            sketch_h.resize(n);
        }

        TrainResult result;
        result.train_loss.reserve(static_cast<std::size_t>(params.n_estimators));
        if (has_valid) {
            result.valid_loss.reserve(static_cast<std::size_t>(params.n_estimators));
        }

        double best_val = std::numeric_limits<double>::infinity();
        std::size_t best_iter = 0U;
        int since_best = 0;
        const auto start_clock = std::chrono::steady_clock::now();

        for (int t = 0; t < params.n_estimators; ++t) {
            if (params.time_limit > 0.0 && t > 0) {
                const double elapsed =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start_clock)
                        .count();
                if (elapsed >= params.time_limit) {
                    break;
                }
            }

            compute_multiclass_gradients(scores.data(), n, k_classes, y, sample_weight, g.data(),
                                         h.data(), params.n_jobs);
            if (shared) {
                // One symmetric structure per round, grown on a random projection of the K
                // gradients (fresh Gaussian coefficients each round, unit hessians); each class
                // then gets its own Newton leaf values on that structure.
                double v[kSharedMaxClasses] = {};
                CounterRng rng(params.random_state, static_cast<std::uint64_t>(t), 0U, 0U,
                               kPurposeSharedSketch);
                for (std::size_t k = 0U; k < K; ++k) {
                    v[k] = rng.next_normal();
                }
                for (std::size_t i = 0U; i < n; ++i) {
                    double acc = 0.0;
                    for (std::size_t k = 0U; k < K; ++k) {
                        acc += v[k] * static_cast<double>(g[k * n + i]);
                    }
                    sketch_g[i] = static_cast<float>(acc);
                    sketch_h[i] =
                        sample_weight.empty() ? 1.0F : static_cast<float>(sample_weight[i]);
                }
                // CTR tables of a shared round use one class's target, cycling over the classes.
                CtrGrowContext shared_ctx;
                const std::size_t ctr_k = static_cast<std::size_t>(t) % K;
                if (ctr_active) {
                    shared_ctx.state = &ctr_state;
                    shared_ctx.model = &model;
                    shared_ctx.target_y = mc_class_y.data() + ctr_k * n;
                    shared_ctx.prior = mc_class_prior[ctr_k];
                    shared_ctx.sample_weight =
                        sample_weight.empty() ? nullptr : sample_weight.data();
                    shared_ctx.target_id = static_cast<std::uint32_t>(ctr_k);
                    shared_ctx.is_unit_target = true;
                }
                Tree shape = grow_tree(ds, sketch_g.data(), sketch_h.data(), params,
                                       static_cast<std::size_t>(t) * K, ws, nullptr,
                                       ctr_active ? &shared_ctx : nullptr);
                if (ctr_active) {
                    finalize_pending_ctr_tables(ds, ctr_state, shared_ctx.target_y,
                                                shared_ctx.prior, shared_ctx.sample_weight,
                                                params.ctr_prior_weight, shared_ctx.target_id,
                                                model, ctr_state.scratch);
                }
                const std::size_t L = shape.n_leaves;
                const std::uint8_t* leaf_of = ws.sym.leaf_ids.data();
                std::vector<double> G(L);
                std::vector<double> H(L);
                std::vector<std::int64_t> C(L);
                // One vector tree per round: the shared structure, K leaf values per leaf (in
                // the oblivious form they replace the sketch's single values).
                Tree tree = std::move(shape);
                tree.leaf_values.assign(L * K, 0.0);
                for (std::size_t k = 0U; k < K; ++k) {
                    std::fill(G.begin(), G.end(), 0.0);
                    std::fill(H.begin(), H.end(), 0.0);
                    std::fill(C.begin(), C.end(), 0);
                    for (std::size_t i = 0U; i < n; ++i) {
                        const std::size_t l = leaf_of[i];
                        G[l] += static_cast<double>(g[k * n + i]);
                        H[l] += static_cast<double>(h[k * n + i]);
                        ++C[l];
                    }
                    std::vector<double> val(L);
                    for (std::size_t l = 0U; l < L; ++l) {
                        const double denom = H[l] + params.lambda_l2;
                        val[l] = (C[l] > 0 && denom > 0.0) ? params.learning_rate * (-G[l] / denom)
                                                           : 0.0;
                        tree.leaf_values[l * K + k] = val[l];
                    }
                    double* sk = scores.data() + k * n;
                    for (std::size_t i = 0U; i < n; ++i) {
                        sk[i] += val[leaf_of[i]];
                    }
                }
                if (!tree.oblivious) {
                    const std::size_t first_leaf = tree.nodes.size() - L;
                    for (std::size_t l = 0U; l < L; ++l) {
                        tree.nodes[first_leaf + l].leaf_value = 0.0;
                    }
                }
                model.trees.push_back(std::move(tree));
            } else {
                for (std::size_t k = 0; k < K; ++k) {
                    CtrGrowContext ctr_ctx;
                    if (ctr_active) {
                        ctr_ctx.state = &ctr_state;
                        ctr_ctx.model = &model;
                        ctr_ctx.target_y = mc_class_y.data() + k * n;
                        ctr_ctx.prior = mc_class_prior[k];
                        ctr_ctx.sample_weight =
                            sample_weight.empty() ? nullptr : sample_weight.data();
                        ctr_ctx.target_id = static_cast<std::uint32_t>(k);
                        ctr_ctx.is_unit_target = true;
                    }
                    Tree tree = grow_tree(ds, g.data() + k * n, h.data() + k * n, params,
                                          static_cast<std::size_t>(t) * K + k, ws,
                                          scores.data() + k * n, ctr_active ? &ctr_ctx : nullptr);
                    if (ctr_active) {
                        finalize_pending_ctr_tables(ds, ctr_state, ctr_ctx.target_y, ctr_ctx.prior,
                                                    ctr_ctx.sample_weight, params.ctr_prior_weight,
                                                    ctr_ctx.target_id, model, ctr_state.scratch);
                    }
                    model.trees.push_back(std::move(tree));
                }
            }

            result.train_loss.push_back(compute_multiclass_loss(scores.data(), n, k_classes, y,
                                                                sample_weight, params.n_jobs));

            if (has_valid) {
                const std::int16_t* valid_codes =
                    (valid_ds->n_num_features > 0U) ? valid_ds->codes_col_major.data() : nullptr;
                const std::uint32_t* valid_cat_hashes =
                    ctr_active ? valid_ds->cat_hashes_col_major.data() : nullptr;
                // A vector tree adds all K classes in one call (scores are class-major).
                const std::size_t per_round = shared ? 1U : K;
                const std::size_t tree_base = model.trees.size() - per_round;
                for (std::size_t k = 0; k < per_round; ++k) {
                    Evaluator::add_tree_predictions_from_codes(
                        model.trees[tree_base + k], valid_codes, valid_ds->n_rows,
                        valid_ds->n_num_features, feature_to_num_idx,
                        valid_scores.data() + k * valid_ds->n_rows, valid_ds->bins_col_major.data(),
                        params.n_jobs, nullptr, 0U, ctr_active ? &model : nullptr, valid_cat_hashes,
                        ctr_active ? &ws.feature_to_cat_idx : nullptr);
                }
                const double vloss =
                    compute_multiclass_loss(valid_scores.data(), valid_ds->n_rows, k_classes,
                                            y_valid, valid_sample_weight, params.n_jobs);
                result.valid_loss.push_back(vloss);

                if (vloss < best_val - 1e-12) {
                    best_val = vloss;
                    best_iter = model.n_rounds();
                    since_best = 0;
                } else {
                    ++since_best;
                    if (params.early_stopping_rounds > 0 &&
                        since_best >= early_stopping_patience(params, best_iter)) {
                        break;
                    }
                }
            }
        }

        if (has_valid && params.early_stopping_rounds > 0 && best_iter > 0U) {
            model.best_iteration = best_iter;
            model.trees.resize(best_iter * model.trees_per_round());
            prune_unused_ctr_tables(model);
        } else {
            model.best_iteration = model.n_rounds();
        }

        // Convert class-major scores [k * n + i] -> row-major [i * K + k] to match Evaluator.
        std::vector<double> row_major_scores(K * n);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t k = 0; k < K; ++k) {
                row_major_scores[i * K + k] = scores[k * n + i];
            }
        }
        result.model = std::move(model);
        result.final_train_scores = std::move(row_major_scores);
        return result;
    }

    if (y.size() != ds.n_rows()) {
        throw std::invalid_argument("Target array y length must match dataset n_rows");
    }
    validate_targets_and_weights(objective, y, sample_weight);

    const bool has_valid = (valid_ds != nullptr);
    if (has_valid) {
        if (valid_ds->n_features != ds.n_features() ||
            valid_ds->n_num_features != ds.n_num_features()) {
            throw std::invalid_argument("Validation dataset feature count mismatch");
        }
        if (y_valid.size() != valid_ds->n_rows) {
            throw std::invalid_argument("Validation target y_valid length mismatch");
        }
        validate_targets_and_weights(objective, y_valid, valid_sample_weight);
    }

    const std::size_t n = ds.n_rows();
    const std::size_t p = ds.n_features();

    Model model;
    model.miter_version = std::string(version());
    model.objective = objective;
    model.init_score = compute_init_score(objective, y, sample_weight, params.n_jobs);
    model.learning_rate = params.learning_rate;
    model.n_features = p;
    model.params = params;
    model.feature_names = ds.feature_names();
    model.feature_kinds.resize(p);
    model.quantizers.resize(p);
    model.cat_features.resize(p);
    std::vector<std::size_t> feature_to_num_idx(p, 0U);

    const auto& kinds = ds.feature_kinds();
    for (std::size_t f = 0; f < p; ++f) {
        model.feature_kinds[f] = (kinds[f] == FeatureKind::Categorical) ? 1U : 0U;
    }
    const auto& num_indices = ds.num_feature_indices();
    for (std::size_t j = 0; j < num_indices.size(); ++j) {
        const std::size_t f = num_indices[j];
        const auto& q = ds.quantizer(j);
        model.quantizers[f] = QuantizerInfo{q.lo, q.scale, q.is_constant, q.knots};
        feature_to_num_idx[f] = j;
    }
    for (const std::size_t f : ds.cat_feature_indices()) {
        model.cat_features[f].categories = ds.cat_encoder(f).categories;
    }

    // MITER_EXP_INIT_TRAIN / MITER_EXP_INIT_VALID (experiment, off by default): start from given
    // raw scores (files of little-endian float64, one per training / validation row) instead of the
    // constant init score, which is then 0 in the model (its predictions are the trees' sum only).
    const char* init_train_env =
        std::getenv("MITER_EXP_INIT_TRAIN"); // NOLINT(concurrency-mt-unsafe)
    const char* init_valid_env =
        std::getenv("MITER_EXP_INIT_VALID"); // NOLINT(concurrency-mt-unsafe)
    if (init_train_env != nullptr && init_train_env[0] != '\0') {
        model.init_score = 0.0;
    }
    std::vector<double> scores(n, model.init_score);
    std::vector<double> valid_scores(has_valid ? valid_ds->n_rows : 0U, model.init_score);
    const auto read_init = [](const char* path, std::vector<double>& out) {
        std::FILE* f = std::fopen(path, "rb"); // NOLINT(cppcoreguidelines-owning-memory)
        if (f == nullptr) {
            throw std::invalid_argument("MITER_EXP_INIT_*: cannot open file");
        }
        const std::size_t got = std::fread(out.data(), sizeof(double), out.size(), f);
        const int extra = std::fgetc(f);
        std::fclose(f); // NOLINT(cppcoreguidelines-owning-memory)
        if (got != out.size() || extra != EOF) {
            throw std::invalid_argument("MITER_EXP_INIT_*: file length does not match the rows");
        }
    };
    if (init_train_env != nullptr && init_train_env[0] != '\0') {
        read_init(init_train_env, scores);
        if (has_valid) {
            if (init_valid_env == nullptr || init_valid_env[0] == '\0') {
                throw std::invalid_argument("MITER_EXP_INIT_TRAIN needs MITER_EXP_INIT_VALID");
            }
            read_init(init_valid_env, valid_scores);
        }
    }
    std::vector<float> g(n);
    std::vector<float> h(n);

    TreeWorkspace ws;
    ws.prepare(ds, params);

    bool ctr_active =
        ((params.max_ctr_complexity > 0 || params.max_ctr_complexity == kCtrComplexityAuto) &&
         ds.n_cat_features() > 0U && params.grow_policy == GrowPolicy::Symmetric);
    CtrTrainingState ctr_state;
    CtrGrowContext ctr_ctx;
    if (ctr_active) {
        ctr_state.prepare(ds, params, objective == Objective::Binary ? 2U : 1U);
        if (ctr_state.effective_max_complexity == 0) {
            ctr_active = false;
        }
    }
    if (ctr_active) {
        ctr_ctx.state = &ctr_state;
        ctr_ctx.model = &model;
        ctr_ctx.target_y = y.data();
        ctr_ctx.prior = compute_weighted_target_mean(y, sample_weight);
        ctr_ctx.sample_weight = sample_weight.empty() ? nullptr : sample_weight.data();
        ctr_ctx.target_id = 0U;
        ctr_ctx.is_unit_target = (objective == Objective::Binary);
    }

    TrainResult result;
    result.train_loss.reserve(static_cast<std::size_t>(params.n_estimators));
    if (has_valid) {
        result.valid_loss.reserve(static_cast<std::size_t>(params.n_estimators));
    }

    double best_val = std::numeric_limits<double>::infinity();
    std::size_t best_iter = 0U;
    int since_best = 0;
    const auto start_clock = std::chrono::steady_clock::now();

    const int ls_mode = linesearch_mode();
    const char* ls_log_env =
        std::getenv("MITER_EXP_LINESEARCH_LOG"); // NOLINT(concurrency-mt-unsafe)
    const bool ls_log = ls_log_env != nullptr && std::strcmp(ls_log_env, "1") == 0;
    std::vector<double> ls_prev;
    std::vector<double> ls_vprev;
    std::vector<double> ls_delta(ls_mode != 0 ? n : 0U);
    for (int t = 0; t < params.n_estimators; ++t) {
        if (params.time_limit > 0.0 && t > 0) {
            const double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start_clock)
                    .count();
            if (elapsed >= params.time_limit) {
                break;
            }
        }

        compute_gradients(objective, scores, y, sample_weight, g.data(), h.data(), params.n_jobs);
        if (ls_mode != 0) {
            ls_prev = scores;
            if (ls_mode == 3) {
                ls_vprev = valid_scores;
            }
        }
        Tree tree = grow_tree(ds, g.data(), h.data(), params, static_cast<std::size_t>(t), ws,
                              scores.data(), ctr_active ? &ctr_ctx : nullptr);
        if (ls_mode != 0) {
            for (std::size_t i = 0; i < n; ++i) {
                ls_delta[i] = scores[i] - ls_prev[i];
            }
            if (ls_mode != 3) {
                const double rho = (ls_mode == 2)
                                       ? armijo_rho(objective, ls_prev, ls_delta, y, sample_weight,
                                                    params.learning_rate)
                                       : whole_tree_rho(objective, ls_prev, ls_delta, y,
                                                        sample_weight, params.learning_rate);
                for (std::size_t i = 0; i < n; ++i) {
                    scores[i] = ls_prev[i] + rho * ls_delta[i];
                }
                scale_tree(tree, rho);
                if (ls_log) {
                    std::fprintf(stderr, "LS %d %.6f\n", t,
                                 rho); // NOLINT(cppcoreguidelines-pro-type-vararg)
                }
            }
        }
        if (ctr_active) {
            finalize_pending_ctr_tables(ds, ctr_state, ctr_ctx.target_y, ctr_ctx.prior,
                                        ctr_ctx.sample_weight, params.ctr_prior_weight,
                                        ctr_ctx.target_id, model, ctr_state.scratch);
        }
        model.trees.push_back(std::move(tree));

        result.train_loss.push_back(
            compute_loss(objective, scores, y, sample_weight, params.n_jobs));

        if (has_valid) {
            const std::int16_t* valid_codes =
                (valid_ds->n_num_features > 0U) ? valid_ds->codes_col_major.data() : nullptr;
            const std::uint32_t* valid_cat_hashes =
                ctr_active ? valid_ds->cat_hashes_col_major.data() : nullptr;
            Evaluator::add_tree_predictions_from_codes(
                model.trees.back(), valid_codes, valid_ds->n_rows, valid_ds->n_num_features,
                feature_to_num_idx, valid_scores.data(), valid_ds->bins_col_major.data(),
                params.n_jobs, nullptr, 0U, ctr_active ? &model : nullptr, valid_cat_hashes,
                ctr_active ? &ws.feature_to_cat_idx : nullptr);
            if (ls_mode == 3) {
                const std::size_t nv = valid_scores.size();
                std::vector<double> vdelta(nv);
                for (std::size_t i = 0; i < nv; ++i) {
                    vdelta[i] = valid_scores[i] - ls_vprev[i];
                }
                const double rho = whole_tree_rho(objective, ls_vprev, vdelta, y_valid,
                                                  valid_sample_weight, params.learning_rate);
                for (std::size_t i = 0; i < nv; ++i) {
                    valid_scores[i] = ls_vprev[i] + rho * vdelta[i];
                }
                for (std::size_t i = 0; i < n; ++i) {
                    scores[i] = ls_prev[i] + rho * ls_delta[i];
                }
                scale_tree(model.trees.back(), rho);
                result.train_loss.back() =
                    compute_loss(objective, scores, y, sample_weight, params.n_jobs);
                if (ls_log) {
                    std::fprintf(stderr, "LS %d %.6f\n", t,
                                 rho); // NOLINT(cppcoreguidelines-pro-type-vararg)
                }
            }
            const double vloss =
                compute_loss(objective, valid_scores, y_valid, valid_sample_weight, params.n_jobs);
            result.valid_loss.push_back(vloss);

            if (vloss < best_val - 1e-12) {
                best_val = vloss;
                best_iter = model.trees.size();
                since_best = 0;
            } else {
                ++since_best;
                if (params.early_stopping_rounds > 0 &&
                    since_best >= early_stopping_patience(params, best_iter)) {
                    break;
                }
            }
        }
    }

    if (has_valid && params.early_stopping_rounds > 0 && best_iter > 0U) {
        model.best_iteration = best_iter;
        model.trees.resize(best_iter);
        prune_unused_ctr_tables(model);
    } else {
        model.best_iteration = model.trees.size();
    }

    result.model = std::move(model);
    result.final_train_scores = std::move(scores);
    return result;
}

TrainResult fit_axis_booster(const Dataset& ds, Objective objective, std::span<const double> y,
                             std::span<const double> sample_weight, const TransformedData* valid_ds,
                             std::span<const double> y_valid,
                             std::span<const double> valid_sample_weight, const Params& params) {
    Params ax = params;
    ax.m_mult = 0;
    return fit_booster(ds, objective, y, sample_weight, valid_ds, y_valid, valid_sample_weight, ax);
}

} // namespace miter
