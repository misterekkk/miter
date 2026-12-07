#include "core/booster.hpp"

#include <miter/miter.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/ctr.hpp"
#include "core/exp_noise.hpp"
#include "core/exp_step.hpp"
#include "core/objective.hpp"
#include "core/rng.hpp"
#include "core/symmetric_tree.hpp"
#include "core/tree_learner.hpp"
#include "model/evaluator.hpp"
#include "util/threading.hpp"

namespace miter {

namespace {

constexpr std::uint64_t kPurposeSharedSketch = 0x5E12U;
constexpr std::size_t kMaxSymLeaves = 256U; // symmetric trees: max_depth <= 8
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

/// MITER_EXP_ES=pz0 after round r (exp_step.hpp): at a checkpoint round the per-row validation
/// losses (from `losses(buf)`) are kept, and true (stop) when the paired z of the per-row
/// improvement since the checkpoint one patience back is <= 0, i.e. the validation loss is no
/// lower than it was one patience ago (only when may_stop: STEP=refit keeps the checkpoints for the
/// round-limit signal alone). The adaptive patience is the default stop's.
template <class LossFn>
bool pz0_checkpoint(const Params& params, bool may_stop, std::size_t r, std::size_t best_iter,
                    exp_step::PairedWindow& pw, LossFn&& losses, std::vector<float>& buf) {
    if (!pw.is_checkpoint(r)) {
        return false;
    }
    losses(buf);
    bool stop = false;
    const auto p = static_cast<std::size_t>(early_stopping_patience(params, best_iter));
    if (may_stop && r > p) {
        const exp_step::PairedWindow::Checkpoint* c = pw.at_or_before(r - p);
        if (c != nullptr && c->round < r && pw.z(c->loss, buf) <= 0.0) {
            stop = true;
        }
    }
    // No later window starts before r' - patience(r') >= r - patience(r) (rate <= 1).
    if (params.early_stopping_rate <= 1.0) {
        const auto pmax = static_cast<std::size_t>(early_stopping_patience(params, r));
        if (r > pmax + 1U) {
            pw.drop_before(r - pmax - 1U);
        }
    }
    pw.add(r, buf);
    return stop;
}

/// MITER_EXP_ES=pz0 when the fit ran all n_estimators rounds: the paired z of the improvement
/// over the last patience window (the "still improving at the round limit" signal).
void pz0_limit(const Params& params, std::size_t rounds, std::size_t best_iter,
               const exp_step::PairedWindow& pw, const std::vector<float>& now,
               TrainResult& result) {
    const auto p = static_cast<std::size_t>(early_stopping_patience(params, best_iter));
    if (rounds <= p) {
        return;
    }
    const exp_step::PairedWindow::Checkpoint* c = pw.at_or_before(rounds - p);
    if (c != nullptr && c->round < rounds) {
        result.es_limit_z = pw.z(c->loss, now);
        result.es_limit_window = rounds - c->round;
    }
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
    if (!std::isfinite(params.time_limit) || params.time_limit < 0.0) {
        throw std::invalid_argument("time_limit must be finite and >= 0 (0 = no limit)");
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
    if (params.max_depth == 0 || params.max_depth < -1) {
        // 0 and other negatives were taken as 6 (symmetric) or as "no split" (leaf-wise).
        throw std::invalid_argument("max_depth must be -1 (symmetric trees: 5, 6 or 8 by training "
                                    "rows; leaf-wise: no limit) or >= 1");
    }
    if (params.grow_policy == GrowPolicy::Symmetric) {
        const int sym_depth = (params.max_depth > 0) ? params.max_depth : 8; // -1 resolves to 5..8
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
    if (params.oblique_sample_rows != 0 && params.oblique_sample_rows < kMinObliqueSampleRows) {
        // A sample of 1 row finds no oblique split; a few rows give near-random directions.
        throw std::invalid_argument("oblique_sample_rows must be 0 (off) or >= 64");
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

        // MITER_EXP_ES / MITER_EXP_STEP (research switches, off by default; exp_step.hpp).
        const exp_step::StepMode step_mode = exp_step::step_mode_from_env();
        const bool es_pz0 =
            exp_step::es_pz0_from_env() && has_valid && params.early_stopping_rounds > 0;
        static_cast<void>(exp_step::es_pick_auc_from_env()); // binary only; validated here too
        // STEP=refit needs the round-limit signal (the Python estimator refits), not the stop.
        const bool pz_track = (es_pz0 || step_mode == exp_step::StepMode::Refit) && has_valid &&
                              params.early_stopping_rounds > 0;
        exp_step::StepController step(
            step_mode, params.learning_rate,
            std::getenv("MITER_EXP_STEP_LOG")); // NOLINT(concurrency-mt-unsafe)
        const bool step_stats = step.wants_stats() && params.grow_policy == GrowPolicy::Symmetric;
        ws.sym.step_stats = step_stats;
        Params round_params = params;
        exp_step::PairedWindow pw;
        pw.init(valid_sample_weight);
        std::vector<float> pw_loss;
        // MITER_EXP_STEP=ladder (exp_step.hpp): needs a validation set and early stopping.
        const bool ladder_on = step_mode == exp_step::StepMode::Ladder && has_valid &&
                               params.early_stopping_rounds > 0;
        exp_step::Ladder ladder(
            ladder_on, params.learning_rate,
            step_mode == exp_step::StepMode::Ladder ? exp_step::ladder_top_from_env() : 1);
        std::vector<double> snap_scores; // the training / validation scores at the best round
        std::vector<double> snap_valid;  // (ladder's upper rungs only)
        if (ladder_on) {
            snap_scores = scores;
            snap_valid = valid_scores;
        }
        std::size_t trained = 0U;
        // MITER_EXP_PROBE (exp_step.hpp, class Probe): needs a validation set and early stopping.
        exp_step::Probe probe(has_valid && params.early_stopping_rounds > 0 && !ladder_on
                                  ? exp_step::probe_from_env()
                                  : (static_cast<void>(exp_step::probe_from_env()), 0),
                              exp_step::probe_z_from_env(), exp_step::probe_e_from_env());
        std::vector<double> best_valid; // MITER_EXP_PROBE=zk: validation scores at the best round
        std::vector<float> pw_best;
        std::vector<double> path_valid; // MITER_EXP_PROBE=ek: scores at the stage's lowest loss
        std::vector<float> pw_path;
        // MITER_EXP_ACCEL (exp_step.hpp, class Accel): needs a validation set and early stopping.
        const exp_step::AccelSpec accel_spec = exp_step::accel_from_env();
        exp_step::Accel accel(has_valid && params.early_stopping_rounds > 0 ? accel_spec
                                                                            : exp_step::AccelSpec{},
                              params.learning_rate);
        if (accel_spec.mode != 0 && (step_mode == exp_step::StepMode::Snr ||
                                     step_mode == exp_step::StepMode::Ladder || probe.on())) {
            throw std::invalid_argument("MITER_EXP_ACCEL cannot be combined with "
                                        "MITER_EXP_STEP=snr / ladder or MITER_EXP_PROBE");
        }
        std::vector<double> accel_prev; // sig: validation scores at the last block end
        std::vector<double> accel_ext;
        std::vector<float> accel_loss_now;
        std::vector<float> accel_loss_ext;
        if (accel.sig()) {
            accel_prev = valid_scores;
        }
        int n_iter_limit = params.n_estimators; // + rounds a probe rollback discarded
        std::vector<double> cls_sig(step_stats ? K : 0U);
        std::vector<double> cls_tot(step_stats ? K : 0U);

        for (int t = 0; t < n_iter_limit; ++t) {
            round_params.learning_rate = ladder.on()      ? ladder.eta()
                                         : probe.active() ? params.learning_rate * probe.multiple()
                                         : accel.on()     ? accel.eta()
                                                          : step.eta();
            const Params& rp = (step.active() || ladder.on() || probe.active() || accel.on())
                                   ? round_params
                                   : params;
            // MITER_EXP_PROBE: rounds are numbered by the model's own count, so after a probe's
            // rollback the fit replays exactly the rounds it would have trained without the probe.
            const int t_id = probe.on() ? static_cast<int>(model.n_rounds()) : t;
            double round_sig = 0.0;
            double round_tot = 0.0;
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
                CounterRng rng(params.random_state, static_cast<std::uint64_t>(t_id), 0U, 0U,
                               kPurposeSharedSketch);
                for (std::size_t k = 0U; k < K; ++k) {
                    v[k] = rng.next_normal();
                }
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
                    skh[i] = (swp == nullptr) ? 1.0F : static_cast<float>(swp[i]);
                }
                // CTR tables of a shared round use one class's target, cycling over the classes.
                CtrGrowContext shared_ctx;
                const std::size_t ctr_k = static_cast<std::size_t>(t_id) % K;
                if (ctr_active) {
                    shared_ctx.state = &ctr_state;
                    shared_ctx.model = &model;
                    shared_ctx.target_y = mc_class_y.data() + ctr_k * n;
                    shared_ctx.prior = mc_class_prior[ctr_k];
                    shared_ctx.sample_weight =
                        sample_weight.empty() ? nullptr : sample_weight.data();
                    shared_ctx.target_id = static_cast<std::uint32_t>(ctr_k);
                    shared_ctx.is_unit_target = true;
                    // The target cycles over the classes every round and the permutation every
                    // K rounds, so each class's CTRs use every permutation in turn.
                    shared_ctx.perm_seq = static_cast<std::size_t>(t_id) / K;
                }
                Tree shape = grow_tree(ds, sketch_g.data(), sketch_h.data(), rp,
                                       static_cast<std::size_t>(t_id) * K, ws, nullptr,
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
                const double lr = rp.learning_rate;
                const bool loo_f = ws.sym.loo_f;
                const int a2 = ws.sym.a2;
                const bool a2_pq = a2 > 0 && ws.sym.ucfg.mode == 3; // MITER_EXP_UGAIN=pq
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
                    // MITER_EXP_A2: class k's Q = sum of g_ik^2 per leaf (diagonal, as G and H).
                    double Q[kMaxSymLeaves] = {};
                    double phi[kMaxSymLeaves] = {};
                    if (a2 > 0 || step_stats) {
                        for (std::size_t i = 0U; i < n; ++i) {
                            const auto gv = static_cast<double>(gk[i]);
                            Q[leaf_of[i]] += gv * gv;
                        }
                        if (a2_pq) {
                            // Class k's pooled-noise Q = H_lk * phi_lk (Smyth fit over the leaves).
                            double cnt[kMaxSymLeaves];
                            for (std::size_t l = 0U; l < L; ++l) {
                                cnt[l] = static_cast<double>(C[l]);
                            }
                            (void)exp_noise::fit_level(L, cnt, G, H, Q, phi);
                            for (std::size_t l = 0U; l < L; ++l) {
                                Q[l] = H[l] * phi[l];
                            }
                        }
                    }
                    if (step_stats) {
                        // MITER_EXP_STEP: class k's signal and total scores (exp_step.hpp).
                        double sig = 0.0;
                        double tot = 0.0;
                        for (std::size_t l = 0U; l < L; ++l) {
                            const double denom = H[l] + lam;
                            if (C[l] > 0 && denom > 0.0) {
                                sig += (G[l] * G[l] - Q[l]) / denom;
                                tot += G[l] * G[l] / denom;
                            }
                        }
                        cls_sig[k] = sig;
                        cls_tot[k] = tot;
                    }
                    for (std::size_t l = 0U; l < L; ++l) {
                        const double denom = H[l] + lam;
                        val[l] = (C[l] > 0 && denom > 0.0) ? lr * (-G[l] / denom) : 0.0;
                        if (a2 > 0 && val[l] != 0.0) {
                            val[l] = lr * ((-G[l] / denom) * a2_leaf_factor(a2, G[l], Q[l]));
                        }
                        lv[l * K + k] = val[l];
                    }
                    double* sk = sc + k * n;
                    if (loo_f) {
                        // MITER_EXP_LOO_F: class k's leave-one-out value of row i's leaf,
                        // -lr (G_lk - g_ik) / (H_lk - h_ik + lambda) (with MITER_EXP_A2 times its
                        // leave-one-out factor); the stored leaves are unchanged.
                        for (std::size_t i = 0U; i < n; ++i) {
                            const std::size_t l = leaf_of[i];
                            const auto gi = static_cast<double>(gk[i]);
                            const double denom = H[l] - static_cast<double>(hk[i]) + lam;
                            double v =
                                (C[l] > 0 && denom > 0.0) ? lr * (-(G[l] - gi) / denom) : 0.0;
                            if (a2 > 0 && v != 0.0) {
                                const double q_loo =
                                    a2_pq ? Q[l] - static_cast<double>(hk[i]) * phi[l]
                                          : Q[l] - gi * gi;
                                v = lr *
                                    ((-(G[l] - gi) / denom) * a2_leaf_factor(a2, G[l] - gi, q_loo));
                            }
                            sk[i] += v;
                        }
                    } else {
                        for (std::size_t i = 0U; i < n; ++i) {
                            sk[i] += val[leaf_of[i]];
                        }
                    }
                }
                for (std::size_t k = 0U; k < cls_sig.size(); ++k) {
                    round_sig += cls_sig[k];
                    round_tot += cls_tot[k];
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
                        ctr_ctx.perm_seq = static_cast<std::size_t>(t_id); // one per round
                    }
                    Tree tree = grow_tree(ds, g.data() + k * n, h.data() + k * n, rp,
                                          static_cast<std::size_t>(t_id) * K + k, ws,
                                          scores.data() + k * n, ctr_active ? &ctr_ctx : nullptr);
                    if (step_stats) {
                        round_sig += ws.sym.step_sig;
                        round_tot += ws.sym.step_tot;
                    }
                    if (ctr_active) {
                        finalize_pending_ctr_tables(ds, ctr_state, ctr_ctx.target_y, ctr_ctx.prior,
                                                    ctr_ctx.sample_weight, params.ctr_prior_weight,
                                                    ctr_ctx.target_id, model, ctr_state.scratch);
                    }
                    model.trees.push_back(std::move(tree));
                }
            }

            ++trained;
            if (params.record_train_loss) {
                result.train_loss.push_back(compute_multiclass_loss(scores.data(), n, k_classes, y,
                                                                    sample_weight, params.n_jobs));
            }

            if (!has_valid && step.wants_stats()) {
                step.after_round(model.n_rounds(), round_sig, round_tot,
                                 std::numeric_limits<double>::quiet_NaN());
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
                if (step.wants_stats()) {
                    step.after_round(model.n_rounds(), round_sig, round_tot, vloss);
                }

                if (ladder.on()) {
                    // MITER_EXP_STEP=ladder: as in the single-output loop below.
                    const bool improved = vloss < best_val - 1e-12;
                    ladder.after_round(improved);
                    if (improved) {
                        best_val = vloss;
                        best_iter = model.n_rounds();
                        if (!ladder.at_base()) {
                            snap_scores = scores;
                            snap_valid = valid_scores;
                        }
                    } else if (ladder.since_best() >= static_cast<double>(early_stopping_patience(
                                                          params, ladder.best_effective()))) {
                        if (ladder.at_base()) {
                            break;
                        }
                        model.trees.resize(best_iter * model.trees_per_round());
                        scores = snap_scores;
                        valid_scores = snap_valid;
                        result.valid_loss.resize(best_iter);
                        if (params.record_train_loss) {
                            result.train_loss.resize(best_iter);
                        }
                        ladder.rollback_and_halve(best_iter);
                        continue;
                    }
                    if (pz_track && ladder.at_base() &&
                        pz0_checkpoint(
                            params, es_pz0, model.n_rounds(), ladder.best_effective(), pw,
                            [&](std::vector<float>& out) {
                                exp_step::row_losses(Objective::Multiclass, valid_scores.data(),
                                                     valid_ds->n_rows, k_classes, y_valid, out);
                            },
                            pw_loss)) {
                        break;
                    }
                    continue;
                }
                if (accel.on()) {
                    // MITER_EXP_ACCEL: as in the single-output loop below.
                    const bool improved = vloss < best_val - 1e-12;
                    accel.after_round(improved);
                    if (improved) {
                        best_val = vloss;
                        best_iter = model.n_rounds();
                    } else if (accel.since_best() >=
                               static_cast<std::size_t>(
                                   early_stopping_patience(params, accel.tau_best()))) {
                        break;
                    }
                    const auto mc_rows = [&](const std::vector<double>& sc,
                                             std::vector<float>& out) {
                        exp_step::row_losses(Objective::Multiclass, sc.data(), valid_ds->n_rows,
                                             k_classes, y_valid, out);
                    };
                    if (pz_track &&
                        pz0_checkpoint(
                            params, es_pz0, accel.tau(), accel.tau_best(), pw,
                            [&](std::vector<float>& out) { mc_rows(valid_scores, out); },
                            pw_loss)) {
                        break;
                    }
                    if (accel.block_end()) {
                        accel_ext.resize(valid_scores.size());
                        for (std::size_t i = 0U; i < valid_scores.size(); ++i) {
                            accel_ext[i] = 2.0 * valid_scores[i] - accel_prev[i];
                        }
                        mc_rows(valid_scores, accel_loss_now);
                        mc_rows(accel_ext, accel_loss_ext);
                        const auto d = pw.mean_se(accel_loss_now, &accel_loss_ext);
                        accel.decide(d.mean, d.se);
                        accel_prev = valid_scores;
                    }
                    continue;
                }
                if (probe.active()) {
                    // MITER_EXP_PROBE: as in the single-output loop below.
                    bool back = vloss < best_val - 1e-12;
                    bool inconclusive = false;
                    if (probe.e_mode()) {
                        const auto rows = [&](const std::vector<double>& sc,
                                              std::vector<float>& out) {
                            exp_step::row_losses(Objective::Multiclass, sc.data(), valid_ds->n_rows,
                                                 k_classes, y_valid, out);
                        };
                        if (probe.path_low(vloss)) {
                            path_valid = valid_scores;
                        }
                        if (back) {
                            probe.saw_new_best();
                            rows(best_valid, pw_best);
                            rows(valid_scores, pw_loss);
                            const auto d = pw.mean_se(pw_best, &pw_loss);
                            back = d.mean - exp_step::kLimitZ * d.se > 0.0;
                        }
                        bool stage2 = false;
                        if (!back && probe.tick()) {
                            rows(best_valid, pw_best);
                            rows(path_valid, pw_path);
                            const auto d = pw.mean_se(pw_best, &pw_path);
                            const double delta = pw.mean_se(pw_best, nullptr).se;
                            if (d.mean + exp_step::kLimitZ * d.se < delta) {
                                break;
                            }
                            if (d.mean - exp_step::kLimitZ * d.se > 0.0) {
                                back = true;
                            } else if (!probe.stage2()) {
                                stage2 = true;
                            } else if (probe.saw()) {
                                back = true;
                            } else {
                                break;
                            }
                        }
                        if (back || stage2) {
                            const std::size_t keep = probe.start_rounds();
                            n_iter_limit += static_cast<int>(model.n_rounds() - keep);
                            model.trees.resize(keep * model.trees_per_round());
                            scores = snap_scores;
                            valid_scores = snap_valid;
                            result.valid_loss.resize(keep);
                            if (params.record_train_loss) {
                                result.train_loss.resize(keep);
                            }
                            if (stage2) {
                                probe.start_stage2();
                            } else {
                                since_best = probe.saved_since();
                                probe.found();
                            }
                        }
                        continue;
                    }
                    if (!back && probe.tick()) {
                        if (!probe.z_mode()) {
                            break;
                        }
                        exp_step::row_losses(Objective::Multiclass, best_valid.data(),
                                             valid_ds->n_rows, k_classes, y_valid, pw_best);
                        exp_step::row_losses(Objective::Multiclass, valid_scores.data(),
                                             valid_ds->n_rows, k_classes, y_valid, pw_loss);
                        if (pw.z(pw_best, pw_loss) <= -exp_step::kLimitZ) {
                            break;
                        }
                        back = inconclusive = true;
                    }
                    if (back) {
                        const std::size_t keep = probe.start_rounds();
                        n_iter_limit += static_cast<int>(model.n_rounds() - keep);
                        model.trees.resize(keep * model.trees_per_round());
                        scores = snap_scores;
                        valid_scores = snap_valid;
                        result.valid_loss.resize(keep);
                        if (params.record_train_loss) {
                            result.train_loss.resize(keep);
                        }
                        since_best = probe.saved_since();
                        if (inconclusive) {
                            probe.inconclusive();
                        } else {
                            probe.found();
                        }
                    }
                    continue;
                }
                if (vloss < best_val - 1e-12) {
                    best_val = vloss;
                    best_iter = model.n_rounds();
                    since_best = 0;
                    probe.new_best();
                    if (probe.keeps_best()) {
                        best_valid = valid_scores;
                    }
                } else {
                    ++since_best;
                    if (params.early_stopping_rounds > 0 &&
                        since_best >= early_stopping_patience(params, best_iter)) {
                        break;
                    }
                }
                if (pz_track && pz0_checkpoint(
                                    params, es_pz0, model.n_rounds(), best_iter, pw,
                                    [&](std::vector<float>& out) {
                                        exp_step::row_losses(Objective::Multiclass,
                                                             valid_scores.data(), valid_ds->n_rows,
                                                             k_classes, y_valid, out);
                                    },
                                    pw_loss)) {
                    break;
                }
                if (since_best > 0 &&
                    probe.should_start(since_best, early_stopping_patience(params, best_iter))) {
                    snap_scores = scores;
                    snap_valid = valid_scores;
                    probe.start(model.n_rounds(), since_best,
                                early_stopping_patience(params, best_iter));
                }
            }
        }

        const bool ran_all =
            ladder.on()
                ? (trained == static_cast<std::size_t>(params.n_estimators) && ladder.at_base())
                : model.n_rounds() == static_cast<std::size_t>(params.n_estimators);
        if (pz_track && ran_all) {
            exp_step::row_losses(Objective::Multiclass, valid_scores.data(), valid_ds->n_rows,
                                 k_classes, y_valid, pw_loss);
            pz0_limit(params, accel.on() ? accel.tau() : model.n_rounds(),
                      accel.on() ? accel.tau_best() : best_iter, pw, pw_loss, result);
        }
        if (step.active()) {
            result.step_lr = step.history();
        }
        if (ladder.on()) {
            result.step_lr = ladder.lr();
            result.step_rounds = trained;
        }
        if (accel.on()) {
            // MITER_EXP_ACCEL: probe_count / probe_found carry sig's blocks / 2x blocks.
            result.step_lr = accel.lr();
            result.step_rounds = trained;
            result.probe_count = accel.blocks();
            result.probe_found = accel.fast_blocks();
        }
        if (probe.on()) {
            result.step_rounds = trained;
            result.probe_count = probe.probes();
            result.probe_found = probe.found_count();
            result.probe_inconclusive = probe.inconclusive_count();
        }

        if (has_valid && params.early_stopping_rounds > 0 && best_iter > 0U) {
            result.best_iteration_metric = "logloss";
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

    // MITER_EXP_ES / MITER_EXP_STEP (research switches, off by default; exp_step.hpp).
    const exp_step::StepMode step_mode = exp_step::step_mode_from_env();
    const bool es_pz0 =
        exp_step::es_pz0_from_env() && has_valid && params.early_stopping_rounds > 0;
    // MITER_EXP_ESPICK=auc: binary with early stopping keeps the best-validation-AUC round up to
    // the stop (the stop itself stays on the loss).
    // Not with MITER_EXP_STEP=ladder (its rollbacks rewrite the rounds).
    const bool pick_auc = exp_step::es_pick_auc_from_env() && objective == Objective::Binary &&
                          has_valid && params.early_stopping_rounds > 0 &&
                          step_mode != exp_step::StepMode::Ladder;
    exp_step::AucPick auc_pick(pick_auc ? valid_ds->n_rows : 0U);
    std::vector<std::pair<double, std::uint32_t>> auc_buf;
    if (pick_auc) {
        result.valid_auc.reserve(static_cast<std::size_t>(params.n_estimators));
    }
    // STEP=refit needs the round-limit signal (the Python estimator refits), not the stop.
    const bool pz_track = (es_pz0 || step_mode == exp_step::StepMode::Refit) && has_valid &&
                          params.early_stopping_rounds > 0;
    exp_step::StepController step(
        step_mode, params.learning_rate,
        std::getenv("MITER_EXP_STEP_LOG")); // NOLINT(concurrency-mt-unsafe)
    const bool step_stats = step.wants_stats() && params.grow_policy == GrowPolicy::Symmetric;
    ws.sym.step_stats = step_stats;
    Params round_params = params;
    exp_step::PairedWindow pw;
    pw.init(valid_sample_weight);
    std::vector<float> pw_loss;
    // MITER_EXP_STEP=ladder (exp_step.hpp): needs a validation set and early stopping.
    const bool ladder_on =
        step_mode == exp_step::StepMode::Ladder && has_valid && params.early_stopping_rounds > 0;
    exp_step::Ladder ladder(
        ladder_on, params.learning_rate,
        step_mode == exp_step::StepMode::Ladder ? exp_step::ladder_top_from_env() : 1);
    std::vector<double> snap_scores; // the training / validation scores at the best round
    std::vector<double> snap_valid;  // (ladder's upper rungs only)
    if (ladder_on) {
        snap_scores = scores;
        snap_valid = valid_scores;
    }
    std::size_t trained = 0U;
    // MITER_EXP_PROBE (exp_step.hpp, class Probe): needs a validation set and early stopping.
    exp_step::Probe probe(has_valid && params.early_stopping_rounds > 0 && !ladder_on
                              ? exp_step::probe_from_env()
                              : (static_cast<void>(exp_step::probe_from_env()), 0),
                          exp_step::probe_z_from_env(), exp_step::probe_e_from_env());
    std::vector<double> best_valid; // MITER_EXP_PROBE=zk: validation scores at the best round
    std::vector<float> pw_best;
    std::vector<double> path_valid; // MITER_EXP_PROBE=ek: scores at the stage's lowest loss
    std::vector<float> pw_path;
    // MITER_EXP_ACCEL (exp_step.hpp, class Accel): needs a validation set and early stopping.
    const exp_step::AccelSpec accel_spec = exp_step::accel_from_env();
    exp_step::Accel accel(has_valid && params.early_stopping_rounds > 0 ? accel_spec
                                                                        : exp_step::AccelSpec{},
                          params.learning_rate);
    if (accel_spec.mode != 0 && (step_mode == exp_step::StepMode::Snr ||
                                 step_mode == exp_step::StepMode::Ladder || probe.on())) {
        throw std::invalid_argument("MITER_EXP_ACCEL cannot be combined with "
                                    "MITER_EXP_STEP=snr / ladder or MITER_EXP_PROBE");
    }
    std::vector<double> accel_prev; // sig: validation scores at the last block end
    std::vector<double> accel_ext;
    std::vector<float> accel_loss_now;
    std::vector<float> accel_loss_ext;
    if (accel.sig()) {
        accel_prev = valid_scores;
    }
    int n_iter_limit = params.n_estimators; // + rounds a probe rollback discarded

    for (int t = 0; t < n_iter_limit; ++t) {
        round_params.learning_rate = ladder.on()      ? ladder.eta()
                                     : probe.active() ? params.learning_rate * probe.multiple()
                                     : accel.on()     ? accel.eta()
                                                      : step.eta();
        const Params& rp =
            (step.active() || ladder.on() || probe.active() || accel.on()) ? round_params : params;
        // MITER_EXP_PROBE: rounds numbered by the model's own count (see the multiclass loop).
        const int t_id = probe.on() ? static_cast<int>(model.trees.size()) : t;
        if (params.time_limit > 0.0 && t > 0) {
            const double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start_clock)
                    .count();
            if (elapsed >= params.time_limit) {
                break;
            }
        }

        compute_gradients(objective, scores, y, sample_weight, g.data(), h.data(), params.n_jobs);
        Tree tree = grow_tree(ds, g.data(), h.data(), rp, static_cast<std::size_t>(t_id), ws,
                              scores.data(), ctr_active ? &ctr_ctx : nullptr);
        const double round_sig = step_stats ? ws.sym.step_sig : 0.0;
        const double round_tot = step_stats ? ws.sym.step_tot : 0.0;
        if (ctr_active) {
            finalize_pending_ctr_tables(ds, ctr_state, ctr_ctx.target_y, ctr_ctx.prior,
                                        ctr_ctx.sample_weight, params.ctr_prior_weight,
                                        ctr_ctx.target_id, model, ctr_state.scratch);
        }
        model.trees.push_back(std::move(tree));
        ++trained;

        if (params.record_train_loss) {
            result.train_loss.push_back(
                compute_loss(objective, scores, y, sample_weight, params.n_jobs));
        }

        if (!has_valid && step.wants_stats()) {
            step.after_round(model.trees.size(), round_sig, round_tot,
                             std::numeric_limits<double>::quiet_NaN());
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
            if (step.wants_stats()) {
                step.after_round(model.trees.size(), round_sig, round_tot, vloss);
            }
            if (pick_auc) {
                double auc = std::numeric_limits<double>::quiet_NaN();
                if (auc_pick.is_eval_round(model.trees.size()) && !probe.active()) {
                    auc = exp_step::weighted_auc(valid_scores.data(), valid_ds->n_rows, y_valid,
                                                 valid_sample_weight, auc_buf);
                    auc_pick.add(model.trees.size(), auc);
                }
                result.valid_auc.push_back(auc);
            }

            if (ladder.on()) {
                // MITER_EXP_STEP=ladder: patience in travel; at an upper rung the stop becomes
                // rollback to the best round + half the step (exp_step.hpp, class Ladder).
                const bool improved = vloss < best_val - 1e-12;
                ladder.after_round(improved);
                if (improved) {
                    best_val = vloss;
                    best_iter = model.trees.size();
                    if (!ladder.at_base()) {
                        snap_scores = scores;
                        snap_valid = valid_scores;
                    }
                } else if (ladder.since_best() >= static_cast<double>(early_stopping_patience(
                                                      params, ladder.best_effective()))) {
                    if (ladder.at_base()) {
                        break;
                    }
                    model.trees.resize(best_iter);
                    scores = snap_scores;
                    valid_scores = snap_valid;
                    result.valid_loss.resize(best_iter);
                    if (params.record_train_loss) {
                        result.train_loss.resize(best_iter);
                    }
                    ladder.rollback_and_halve(best_iter);
                    continue;
                }
                if (pz_track && ladder.at_base() &&
                    pz0_checkpoint(
                        params, es_pz0, model.trees.size(), ladder.best_effective(), pw,
                        [&](std::vector<float>& out) {
                            exp_step::row_losses(objective, valid_scores.data(), valid_ds->n_rows,
                                                 0U, y_valid, out);
                        },
                        pw_loss)) {
                    break;
                }
                continue;
            }
            if (accel.on()) {
                // MITER_EXP_ACCEL: patience and pz0 in travel; sig decides the next block's step
                // at each block end (exp_step.hpp, class Accel).
                const bool improved = vloss < best_val - 1e-12;
                accel.after_round(improved);
                if (improved) {
                    best_val = vloss;
                    best_iter = model.trees.size();
                } else if (accel.since_best() >= static_cast<std::size_t>(early_stopping_patience(
                                                     params, accel.tau_best()))) {
                    break;
                }
                const auto so_rows = [&](const std::vector<double>& sc, std::vector<float>& out) {
                    exp_step::row_losses(objective, sc.data(), valid_ds->n_rows, 0U, y_valid, out);
                };
                if (pz_track &&
                    pz0_checkpoint(
                        params, es_pz0, accel.tau(), accel.tau_best(), pw,
                        [&](std::vector<float>& out) { so_rows(valid_scores, out); }, pw_loss)) {
                    break;
                }
                if (accel.block_end()) {
                    accel_ext.resize(valid_scores.size());
                    for (std::size_t i = 0U; i < valid_scores.size(); ++i) {
                        accel_ext[i] = 2.0 * valid_scores[i] - accel_prev[i];
                    }
                    so_rows(valid_scores, accel_loss_now);
                    so_rows(accel_ext, accel_loss_ext);
                    const auto d = pw.mean_se(accel_loss_now, &accel_loss_ext);
                    accel.decide(d.mean, d.se);
                    accel_prev = valid_scores;
                }
                continue;
            }
            if (probe.active()) {
                // MITER_EXP_PROBE: a look-ahead round at k x the step (exp_step.hpp, Probe).
                bool back = vloss < best_val - 1e-12;
                bool inconclusive = false;
                if (probe.e_mode()) {
                    // MITER_EXP_PROBE=ek: two-scale probe, two-sided decision.
                    const auto rows = [&](const std::vector<double>& sc, std::vector<float>& out) {
                        exp_step::row_losses(objective, sc.data(), valid_ds->n_rows, 0U, y_valid,
                                             out);
                    };
                    if (probe.path_low(vloss)) {
                        path_valid = valid_scores;
                    }
                    if (back) {
                        probe.saw_new_best();
                        rows(best_valid, pw_best);
                        rows(valid_scores, pw_loss);
                        const auto d = pw.mean_se(pw_best, &pw_loss);
                        back = d.mean - exp_step::kLimitZ * d.se > 0.0;
                    }
                    bool stage2 = false;
                    if (!back && probe.tick()) {
                        rows(best_valid, pw_best);
                        rows(path_valid, pw_path);
                        const auto d = pw.mean_se(pw_best, &pw_path);
                        const double delta = pw.mean_se(pw_best, nullptr).se;
                        if (d.mean + exp_step::kLimitZ * d.se < delta) {
                            break; // equivalent: no meaningful improvement on this path
                        }
                        if (d.mean - exp_step::kLimitZ * d.se > 0.0) {
                            back = true;
                        } else if (!probe.stage2()) {
                            stage2 = true;
                        } else if (probe.saw()) {
                            back = true;
                        } else {
                            break;
                        }
                    }
                    if (back || stage2) {
                        const std::size_t keep = probe.start_rounds();
                        n_iter_limit += static_cast<int>(model.trees.size() - keep);
                        model.trees.resize(keep);
                        scores = snap_scores;
                        valid_scores = snap_valid;
                        result.valid_loss.resize(keep);
                        if (params.record_train_loss) {
                            result.train_loss.resize(keep);
                        }
                        if (pick_auc) {
                            result.valid_auc.resize(keep);
                        }
                        if (stage2) {
                            probe.start_stage2();
                        } else {
                            since_best = probe.saved_since();
                            probe.found();
                        }
                    }
                    continue;
                }
                if (!back && probe.tick()) {
                    if (!probe.z_mode()) {
                        break;
                    }
                    // MITER_EXP_PROBE=zk: stop only on a significantly worse end.
                    exp_step::row_losses(objective, best_valid.data(), valid_ds->n_rows, 0U,
                                         y_valid, pw_best);
                    exp_step::row_losses(objective, valid_scores.data(), valid_ds->n_rows, 0U,
                                         y_valid, pw_loss);
                    if (pw.z(pw_best, pw_loss) <= -exp_step::kLimitZ) {
                        break;
                    }
                    back = inconclusive = true;
                }
                if (back) {
                    // Improvement ahead: back to the probe's start, on at the fit's own step.
                    const std::size_t keep = probe.start_rounds();
                    n_iter_limit += static_cast<int>(model.trees.size() - keep);
                    model.trees.resize(keep);
                    scores = snap_scores;
                    valid_scores = snap_valid;
                    result.valid_loss.resize(keep);
                    if (params.record_train_loss) {
                        result.train_loss.resize(keep);
                    }
                    if (pick_auc) {
                        result.valid_auc.resize(keep);
                    }
                    since_best = probe.saved_since();
                    if (inconclusive) {
                        probe.inconclusive();
                    } else {
                        probe.found();
                    }
                }
                continue;
            }
            if (vloss < best_val - 1e-12) {
                best_val = vloss;
                best_iter = model.trees.size();
                since_best = 0;
                probe.new_best();
                if (probe.keeps_best()) {
                    best_valid = valid_scores;
                }
            } else {
                ++since_best;
                if (params.early_stopping_rounds > 0 &&
                    since_best >= early_stopping_patience(params, best_iter)) {
                    break;
                }
            }
            if (pz_track && pz0_checkpoint(
                                params, es_pz0, model.trees.size(), best_iter, pw,
                                [&](std::vector<float>& out) {
                                    exp_step::row_losses(objective, valid_scores.data(),
                                                         valid_ds->n_rows, 0U, y_valid, out);
                                },
                                pw_loss)) {
                break;
            }
            if (since_best > 0 &&
                probe.should_start(since_best, early_stopping_patience(params, best_iter))) {
                snap_scores = scores;
                snap_valid = valid_scores;
                probe.start(model.trees.size(), since_best,
                            early_stopping_patience(params, best_iter));
            }
        }
    }

    const bool ran_all =
        ladder.on() ? (trained == static_cast<std::size_t>(params.n_estimators) && ladder.at_base())
                    : model.trees.size() == static_cast<std::size_t>(params.n_estimators);
    if (pz_track && ran_all) {
        exp_step::row_losses(objective, valid_scores.data(), valid_ds->n_rows, 0U, y_valid,
                             pw_loss);
        pz0_limit(params, accel.on() ? accel.tau() : model.trees.size(),
                  accel.on() ? accel.tau_best() : best_iter, pw, pw_loss, result);
    }
    if (step.active()) {
        result.step_lr = step.history();
    }
    if (ladder.on()) {
        result.step_lr = ladder.lr();
        result.step_rounds = trained;
    }
    if (accel.on()) {
        // MITER_EXP_ACCEL: probe_count / probe_found carry sig's blocks / 2x blocks.
        result.step_lr = accel.lr();
        result.step_rounds = trained;
        result.probe_count = accel.blocks();
        result.probe_found = accel.fast_blocks();
    }
    if (probe.on()) {
        result.step_rounds = trained;
        result.probe_count = probe.probes();
        result.probe_found = probe.found_count();
        result.probe_inconclusive = probe.inconclusive_count();
    }

    if (has_valid && params.early_stopping_rounds > 0 && best_iter > 0U) {
        std::size_t keep = best_iter;
        result.best_iteration_metric = objective == Objective::Regression ? "l2" : "logloss";
        if (pick_auc && auc_pick.best_round() > 0U) {
            keep = auc_pick.best_round();
            result.best_iteration_metric = "auc";
        }
        model.best_iteration = keep;
        model.trees.resize(keep);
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
