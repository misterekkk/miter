#pragma once

#include <miter/model.hpp>
#include <miter/params.hpp>

#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "data/dataset.hpp"

namespace miter {

struct TrainResult {
    Model model;
    std::vector<double> train_loss;
    std::vector<double> valid_loss;
    /// Raw scores of the training rows after every round trained (row-major n x K), including
    /// the rounds after best_iteration that early stopping cut from `model`.
    std::vector<double> final_train_scores;
    /// MITER_EXP_ES=pz0 (research switch): when the fit ran all n_estimators rounds with early
    /// stopping on, the paired z of the per-row validation-loss improvement over the last
    /// patience window (es_limit_window rounds); NaN otherwise.
    double es_limit_z = std::numeric_limits<double>::quiet_NaN();
    std::size_t es_limit_window = 0U;
    /// MITER_EXP_STEP (research switch): the learning rate of every round trained; empty when off.
    std::vector<double> step_lr;
    /// MITER_EXP_ESPICK=auc (research switch, binary with early stopping): the validation AUC of
    /// every round trained (NaN at rounds off the AUC schedule or when undefined); empty when off.
    std::vector<double> valid_auc;
    /// The validation metric that chose best_iteration: the loss ("l2" regression, "logloss"
    /// classification), "auc" (MITER_EXP_ESPICK=auc), or "" when no round was chosen (no
    /// validation set or no early stopping).
    std::string best_iteration_metric;
    /// fit(groups=) M5 (MITER_EXP_GT_M5, core/exp_re.hpp): each training group's random intercept
    /// b_g (posterior mode on the link scale at the kept model: the F of best_iteration; the model
    /// never holds it) and the variance components; empty / NaN when M5 is off.
    std::vector<double> group_effects;
    std::vector<double> group_effect_var; // Var(b_g | y) per group (same layout)
    std::vector<double> re_tau2_by_class; // multiclass: tau2 per class (group_effects class-major)
    double re_tau2 = std::numeric_limits<double>::quiet_NaN();
    double re_phi = std::numeric_limits<double>::quiet_NaN();
};

/// init_offset / valid_offset (optional, regression and binary only): a per-row base prediction on
/// the link scale (LightGBM's init_score, XGBoost's base_margin) that the boosting starts from on
/// the training / validation rows. The model does not hold it: the caller adds its own base
/// prediction to predict()'s raw scores. Empty = none (the fit is unchanged bit for bit).
TrainResult fit_booster(const Dataset& ds, Objective objective, std::span<const double> y,
                        std::span<const double> sample_weight, const TransformedData* valid_ds,
                        std::span<const double> y_valid,
                        std::span<const double> valid_sample_weight, const Params& params,
                        std::span<const double> init_offset = {},
                        std::span<const double> valid_offset = {});

TrainResult fit_axis_booster(const Dataset& ds, Objective objective, std::span<const double> y,
                             std::span<const double> sample_weight, const TransformedData* valid_ds,
                             std::span<const double> y_valid,
                             std::span<const double> valid_sample_weight, const Params& params);

} // namespace miter
