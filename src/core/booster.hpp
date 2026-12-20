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
    /// MITER_EXP_BRD=raw (research switch, binary / regression): the fit's RELAY RAW depth (0:
    /// not chosen) and its selection log (one line).
    std::size_t raw_depth = 0U;
    std::string raw_info;
    /// fit(groups=) / fit(time=) (keyed lever 2): one line "kind=group|time units=U support=0|1
    /// mode=auto|iid raw_levels= raw_draws= wy_cals= wy_draws= block=" (the projected-null use);
    /// empty without keys.
    std::string keyed_info;
};

TrainResult fit_booster(const Dataset& ds, Objective objective, std::span<const double> y,
                        std::span<const double> sample_weight, const TransformedData* valid_ds,
                        std::span<const double> y_valid,
                        std::span<const double> valid_sample_weight, const Params& params,
                        std::span<const double> init_score = {},
                        std::span<const double> init_score_valid = {});

TrainResult fit_axis_booster(const Dataset& ds, Objective objective, std::span<const double> y,
                             std::span<const double> sample_weight, const TransformedData* valid_ds,
                             std::span<const double> y_valid,
                             std::span<const double> valid_sample_weight, const Params& params);

} // namespace miter
