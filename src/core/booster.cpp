#include "core/booster.hpp"

#include <miter/miter.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "core/ctr.hpp"
#include "core/objective.hpp"
#include "core/rng.hpp"
#include "core/shared_multiclass_exp.hpp"
#include "core/symmetric_tree.hpp"
#include "core/tree_learner.hpp"
#include "model/evaluator.hpp"
#include "util/threading.hpp"

namespace miter {

namespace {

constexpr std::uint64_t kPurposeSharedSketch = 0x5E12U;
constexpr std::uint64_t kPurposeSharedSketchOrtho = 0x5E13U; // MITER_EXP_SH_ORTHO
constexpr std::size_t kMaxSymLeaves = 256U;                  // symmetric trees: max_depth <= 8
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

/// MITER_EXP_SH_FH: full-Hessian Newton leaf values of a shared round, lv[l * K + k] =
/// -lr (S_l + lambda I)^-1 G_l with S_l = sum_{i in l} w_i (diag p_i - p_i p_i^T) and p_i the
/// softmax of the round's scores. Sums run over the rows in order (thread-count invariant). A
/// leaf whose system is not SPD (lambda <= 0) falls back to the diagonal step of shared trees.
void full_hessian_leaves(const double* scores, const float* g, const float* h, const double* w,
                         std::size_t n, std::size_t K, const std::uint8_t* leaf_of, std::size_t L,
                         const std::int64_t* counts, double lam, double lr, double* S, double* G,
                         double* Hd, double* lv) {
    std::fill(S, S + L * K * K, 0.0);
    std::fill(G, G + L * K, 0.0);
    std::fill(Hd, Hd + L * K, 0.0);
    double p[kFullHessianMaxClasses];
    for (std::size_t i = 0U; i < n; ++i) {
        const std::size_t l = leaf_of[i];
        double max_z = scores[i];
        for (std::size_t k = 1U; k < K; ++k) {
            max_z = std::max(max_z, scores[k * n + i]);
        }
        double sum_exp = 0.0;
        for (std::size_t k = 0U; k < K; ++k) {
            p[k] = std::exp(scores[k * n + i] - max_z);
            sum_exp += p[k];
        }
        const double inv_sum = 1.0 / sum_exp;
        const double wi = (w == nullptr) ? 1.0 : w[i];
        double* Sl = S + l * K * K;
        double* Gl = G + l * K;
        double* Hl = Hd + l * K;
        for (std::size_t a = 0U; a < K; ++a) {
            p[a] *= inv_sum;
        }
        for (std::size_t a = 0U; a < K; ++a) {
            Gl[a] += static_cast<double>(g[a * n + i]);
            Hl[a] += static_cast<double>(h[a * n + i]);
            const double wpa = wi * p[a];
            Sl[a * K + a] += wpa;
            for (std::size_t b = 0U; b <= a; ++b) {
                Sl[a * K + b] -= wpa * p[b];
            }
        }
    }
    std::vector<double> work(K * K);
    double x[kFullHessianMaxClasses];
    for (std::size_t l = 0U; l < L; ++l) {
        double* Sl = S + l * K * K;
        const double* Gl = G + l * K;
        if (counts[l] <= 0) {
            for (std::size_t k = 0U; k < K; ++k) {
                lv[l * K + k] = 0.0;
            }
            continue;
        }
        for (std::size_t a = 0U; a < K; ++a) {
            for (std::size_t b = a + 1U; b < K; ++b) {
                Sl[a * K + b] = Sl[b * K + a];
            }
        }
        if (full_hessian_newton_step(Sl, Gl, lam, K, work.data(), x)) {
            for (std::size_t k = 0U; k < K; ++k) {
                lv[l * K + k] = lr * x[k];
            }
        } else {
            for (std::size_t k = 0U; k < K; ++k) {
                const double denom = Hd[l * K + k] + lam;
                lv[l * K + k] = (denom > 0.0) ? lr * (-Gl[k] / denom) : 0.0;
            }
        }
    }
}

/// honest_min_depth for one fit: "auto" is 3 for binary fits of symmetric trees with at most
/// kHonestAutoMaxRows training rows (stage 4, S4B_H3), else off; leaf-wise trees are always off.
constexpr std::size_t kHonestAutoMaxRows = 1000U;
constexpr int kHonestAutoDepth = 3;

int resolve_honest_min_depth(const Params& params, Objective objective, std::size_t n_rows) {
    if (params.grow_policy != GrowPolicy::Symmetric) {
        return kHonestOff;
    }
    if (params.honest_min_depth == kHonestAuto) {
        return (objective == Objective::Binary && n_rows <= kHonestAutoMaxRows) ? kHonestAutoDepth
                                                                                : kHonestOff;
    }
    return params.honest_min_depth;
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
    if (params.honest_min_depth != kHonestOff && params.honest_min_depth != kHonestAuto &&
        (params.honest_min_depth < 0 || params.honest_min_depth > 8)) {
        throw std::invalid_argument("honest_min_depth must be -1 (off), -2 (auto) or in [0, 8]");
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
    const int honest_min_depth = resolve_honest_min_depth(params, objective, ds.n_rows());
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
        model.params.honest_min_depth = honest_min_depth;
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
        ws.honest_min_depth = honest_min_depth;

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
        const int n_threads = std::max(resolve_num_threads(params.n_jobs), 1);
        static_cast<void>(n_threads); // read only by the OpenMP pragmas below
        std::vector<float> sketch_g;
        std::vector<float> sketch_h;
        if (shared) {
            sketch_g.resize(n);
            sketch_h.resize(n);
        }
        // Experimental shared-tree variants (shared_multiclass_exp.hpp); all off = today's fit.
        const SharedMulticlassExp sh_exp =
            shared ? shared_multiclass_exp_from_env() : SharedMulticlassExp{};
        const bool sh_fh = sh_exp.fh && K <= kFullHessianMaxClasses;
        std::vector<double> ortho_basis(sh_exp.ortho ? K * (K - 1U) : 0U);
        std::vector<double> fh_S(sh_fh ? kMaxSymLeaves * K * K : 0U);
        std::vector<double> fh_G(sh_fh ? kMaxSymLeaves * K : 0U);
        std::vector<double> fh_Hd(sh_fh ? kMaxSymLeaves * K : 0U);
        // SH_TB: the round cap x min(K, tb) and the patience x K, so that a shared fit gets the
        // tree budget of a per-class fit (one tree per round instead of K).
        int round_cap = params.n_estimators;
        long long patience_mult = 1;
        if (shared && sh_exp.tb > 0) {
            const long long mult = std::min<long long>(static_cast<long long>(K), sh_exp.tb);
            round_cap = static_cast<int>(
                std::min<long long>(static_cast<long long>(params.n_estimators) * mult,
                                    static_cast<long long>(std::numeric_limits<int>::max())));
            patience_mult = static_cast<long long>(K);
        }

        TrainResult result;
        if (params.record_train_loss) {
            result.train_loss.reserve(static_cast<std::size_t>(params.n_estimators));
        }
        if (has_valid) {
            result.valid_loss.reserve(static_cast<std::size_t>(params.n_estimators));
        }

        double best_val = std::numeric_limits<double>::infinity();
        std::size_t best_iter = 0U;
        int since_best = 0;
        const auto start_clock = std::chrono::steady_clock::now();

        for (int t = 0; t < round_cap; ++t) {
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
                if (sh_exp.ortho && K >= 2U) {
                    const auto tu = static_cast<std::uint64_t>(t);
                    const std::uint64_t m = K - 1U;
                    ortho_sketch_direction(params.random_state, tu / m, kPurposeSharedSketchOrtho,
                                           K, static_cast<std::size_t>(tu % m), ortho_basis.data(),
                                           v);
                } else {
                    CounterRng rng(params.random_state, static_cast<std::uint64_t>(t), 0U, 0U,
                                   kPurposeSharedSketch);
                    for (std::size_t k = 0U; k < K; ++k) {
                        v[k] = rng.next_normal();
                    }
                }
                // SH_HW: the sketch's hessian is the projection of the class hessians.
                const bool hw = sh_exp.hw;
                double v2[kSharedMaxClasses] = {};
                if (hw) {
                    double v2_sum = 0.0;
                    for (std::size_t k = 0U; k < K; ++k) {
                        v2_sum += v[k] * v[k];
                    }
                    for (std::size_t k = 0U; k < K; ++k) {
                        v2[k] =
                            (v2_sum > 0.0) ? v[k] * v[k] / v2_sum : 1.0 / static_cast<double>(K);
                    }
                }
                const float* hp_all = h.data();
                // Per row, independent of the others: parallel without changing a bit.
                const float* gp = g.data();
                float* skg = sketch_g.data();
                float* skh = sketch_h.data();
                const double* swp = sample_weight.empty() ? nullptr : sample_weight.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads) if (n_threads > 1 && n >= 32768U)
#endif
                for (std::ptrdiff_t is = 0; is < static_cast<std::ptrdiff_t>(n); ++is) {
                    const auto i = static_cast<std::size_t>(is);
                    double acc = 0.0;
                    for (std::size_t k = 0U; k < K; ++k) {
                        acc += v[k] * static_cast<double>(gp[k * n + i]);
                    }
                    skg[i] = static_cast<float>(acc);
                    if (hw) {
                        double hacc = 0.0;
                        for (std::size_t k = 0U; k < K; ++k) {
                            hacc += v2[k] * static_cast<double>(hp_all[k * n + i]);
                        }
                        skh[i] = static_cast<float>(hacc);
                    } else {
                        skh[i] = (swp == nullptr) ? 1.0F : static_cast<float>(swp[i]);
                    }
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
                // One vector tree per round: the shared structure, K leaf values per leaf (in
                // the oblivious form they replace the sketch's single values). Each class's sums
                // run over the rows in order, so the classes can run in parallel exactly.
                Tree tree = std::move(shape);
                tree.leaf_values.assign(L * K, 0.0);
                std::vector<std::int64_t> C(L, 0);
                for (std::size_t i = 0U; i < n; ++i) {
                    ++C[leaf_of[i]];
                }
                double* lv = tree.leaf_values.data();
                const float* gq = g.data();
                const float* h_ptr = h.data();
                double* sc = scores.data();
                const double lam = params.lambda_l2;
                const double lr = params.learning_rate;
                if (sh_fh) {
                    full_hessian_leaves(scores.data(), gq, h_ptr,
                                        sample_weight.empty() ? nullptr : sample_weight.data(), n,
                                        K, leaf_of, L, C.data(), lam, lr, fh_S.data(), fh_G.data(),
                                        fh_Hd.data(), lv);
                    for (std::size_t k = 0U; k < K; ++k) {
                        double* sk = sc + k * n;
                        for (std::size_t i = 0U; i < n; ++i) {
                            sk[i] += lv[static_cast<std::size_t>(leaf_of[i]) * K + k];
                        }
                    }
                } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)                                                      \
    num_threads(n_threads) if (n_threads > 1 && n >= 8192U)
#endif
                    for (std::ptrdiff_t ks = 0; ks < static_cast<std::ptrdiff_t>(K); ++ks) {
                        const auto k = static_cast<std::size_t>(ks);
                        double G[kMaxSymLeaves] = {};
                        double H[kMaxSymLeaves] = {};
                        double val[kMaxSymLeaves] = {};
                        const float* gk = gq + k * n;
                        const float* hk = h_ptr + k * n;
                        for (std::size_t i = 0U; i < n; ++i) {
                            const std::size_t l = leaf_of[i];
                            G[l] += static_cast<double>(gk[i]);
                            H[l] += static_cast<double>(hk[i]);
                        }
                        for (std::size_t l = 0U; l < L; ++l) {
                            const double denom = H[l] + lam;
                            val[l] = (C[l] > 0 && denom > 0.0) ? lr * (-G[l] / denom) : 0.0;
                            lv[l * K + k] = val[l];
                        }
                        double* sk = sc + k * n;
                        for (std::size_t i = 0U; i < n; ++i) {
                            sk[i] += val[leaf_of[i]];
                        }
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

            if (params.record_train_loss) {
                result.train_loss.push_back(compute_multiclass_loss(scores.data(), n, k_classes, y,
                                                                    sample_weight, params.n_jobs));
            }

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
                        static_cast<long long>(since_best) >=
                            static_cast<long long>(early_stopping_patience(params, best_iter)) *
                                patience_mult) {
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
    model.params.honest_min_depth = honest_min_depth;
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

    std::vector<double> scores(n, model.init_score);
    std::vector<double> valid_scores(has_valid ? valid_ds->n_rows : 0U, model.init_score);
    std::vector<float> g(n);
    std::vector<float> h(n);

    TreeWorkspace ws;
    ws.prepare(ds, params);
    ws.honest_min_depth = honest_min_depth;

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
    if (params.record_train_loss) {
        result.train_loss.reserve(static_cast<std::size_t>(params.n_estimators));
    }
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

        compute_gradients(objective, scores, y, sample_weight, g.data(), h.data(), params.n_jobs);
        Tree tree = grow_tree(ds, g.data(), h.data(), params, static_cast<std::size_t>(t), ws,
                              scores.data(), ctr_active ? &ctr_ctx : nullptr);
        if (ctr_active) {
            finalize_pending_ctr_tables(ds, ctr_state, ctr_ctx.target_y, ctr_ctx.prior,
                                        ctr_ctx.sample_weight, params.ctr_prior_weight,
                                        ctr_ctx.target_id, model, ctr_state.scratch);
        }
        model.trees.push_back(std::move(tree));

        if (params.record_train_loss) {
            result.train_loss.push_back(
                compute_loss(objective, scores, y, sample_weight, params.n_jobs));
        }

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
