#include "core/booster.hpp"

#include <miter/miter.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/ctr.hpp"
#include "core/exp_fable.hpp"
#include "core/exp_stat_hp.hpp"
#include "core/exp_v41.hpp"
#include "core/exp_keyed.hpp"
#include "core/exp_mc.hpp"
#include "core/exp_mcr6.hpp"
#include "core/exp_mcr6_depth.hpp"
#include "core/exp_noise.hpp"
#include "core/exp_prof.hpp"
#include "core/exp_step.hpp"
#include "core/objective.hpp"
#include "core/rng.hpp"
#include "core/symmetric_tree.hpp"
#include "core/tree_learner.hpp"
#include "data/quantizer.hpp"
#include "model/evaluator.hpp"
#include "util/threading.hpp"

namespace miter {

namespace {

constexpr std::uint64_t kPurposeSharedSketch = 0x5E12U;
constexpr std::uint64_t kPurposeMcr6Basis = 0x4D435206U; // MITER_EXP_MCR6: the split basis
constexpr std::size_t kMaxSymLeaves = 256U;              // symmetric trees: max_depth <= 8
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
        // A NaN z (fewer than 2 rows) never stops.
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

/// MITER_EXP_BRD=units (BRD v2.1 F2c/F2d; notes/miter_v2/PORT_W1.md): the prior precision of a
/// leaf value in the engine's hessian units is one row's information, its sup hessian (Jeffreys /
/// unit-information prior): 1/4 binary, 1/2 miter's softmax (2p(1-p)), 1 squared loss, each times
/// the mean sample weight (the prior scales with the rows' weights, so w -> c w leaves the fit
/// unchanged). lambda_l2 multiplies it (lambda_l2 = 1: one row). The prototype's prior is
/// c_unit (L_l / c_l) / (w_disp phi) in phi-divided units, i.e. c_unit L_bar in hessian units once
/// its MAP step is put in the BP's units (F2d's fix), and phi cancels; here L_bar uses the fit's
/// mean weight instead of each leaf's (the histograms do not carry weight sums).
/// MITER_EXP_BRD=nolam: the multiplier of the unit prior is 1 (lambda_l2 is not read); else
/// lambda_l2 (units: lambda_l2 = 1 is one row).
double brd_lambda(const Params& params, const SymmetricWorkspace& sym) {
    return sym.brd.nolam ? 1.0 : params.lambda_l2;
}

double brd_unit_info(Objective objective, std::span<const double> sample_weight) {
    double sup_h = 1.0;
    if (objective == Objective::Binary) {
        sup_h = 0.25;
    } else if (objective == Objective::Multiclass) {
        sup_h = 0.5;
    }
    if (sample_weight.empty()) {
        return sup_h;
    }
    double sw = 0.0;
    for (const double w : sample_weight) {
        sw += w;
    }
    const double mw = sw / static_cast<double>(sample_weight.size());
    return (mw > 0.0 && std::isfinite(mw)) ? sup_h * mw : sup_h;
}

/// MITER_EXP_BRD=stop / step (BRD v2.1 F8, test_stop_f8.py). Each round's evidence is the largest
/// SymmetricWorkspace::brd_dev of its trees (-1 for a round with no candidate) and its q the
/// largest brd_q. stop (incurr_noholdout; only without a validation set): stop when the rolling
/// mean evidence over the last W = max(10, ceil(1 / learning_rate)) rounds stays <= 0 for W
/// consecutive rounds; every round trained is kept (no rewind). stopv: the same stop also with a
/// validation set, beside its early stopping (whichever comes first ends the fit; the fit then
/// keeps the validation-best round as usual). step (incurr_step): once W rounds
/// are in, the step follows lr_t+1 = 0.9 lr_t + 0.1 lr (1 + clip((mean q - 0.5) / 0.4, 0, 1)
/// clip(mean ev / 3, 0, 1)), so it stays in [lr, 2 lr] and returns to lr as the evidence fades.
class BrdStop {
public:
    BrdStop(bool stop_on, bool step_on, double lr)
        : stop_(stop_on), step_(step_on), lr_(lr), cur_(lr) {
        w_ = static_cast<std::size_t>(std::max(10.0, std::ceil(1.0 / lr)));
        const char* lp = std::getenv("MITER_EXP_BRD_LOG"); // NOLINT(concurrency-mt-unsafe)
        if (on() && lp != nullptr && *lp != '\0') {
            log_ = std::fopen(lp, "a"); // NOLINT(cppcoreguidelines-owning-memory)
        }
    }
    BrdStop(const BrdStop&) = delete;
    BrdStop& operator=(const BrdStop&) = delete;
    ~BrdStop() {
        if (log_ != nullptr) {
            std::fclose(log_); // NOLINT(cppcoreguidelines-owning-memory)
        }
    }
    [[nodiscard]] bool on() const { return stop_ || step_; }
    [[nodiscard]] bool step_on() const { return step_; }
    /// The learning rate of the next round (step; lr without it).
    [[nodiscard]] double lr() const { return cur_; }
    /// The round's evidence and posterior; true = stop after this round.
    bool after_round(double ev, double q) {
        hist_.push_back(std::isfinite(ev) ? ev : -1.0);
        qhist_.push_back(std::isfinite(q) ? q : 0.0);
        if (log_ != nullptr) { // MITER_EXP_BRD_LOG: one line per round
            (void)std::fprintf(log_, "brd_stop round=%zu ev=%.6g q=%.6g streak=%zu lr=%.6g\n",
                               hist_.size(), hist_.back(), qhist_.back(), streak_, cur_);
        }
        if (hist_.size() < w_) {
            return false;
        }
        double sum = 0.0;
        double sq = 0.0;
        for (std::size_t i = hist_.size() - w_; i < hist_.size(); ++i) {
            sum += hist_[i];
            sq += qhist_[i];
        }
        const double mean_ev = sum / static_cast<double>(w_);
        const double mean_q = sq / static_cast<double>(w_);
        if (step_) {
            const double target = 1.0 + std::clamp((mean_q - 0.5) / 0.4, 0.0, 1.0) *
                                            std::clamp(mean_ev / 3.0, 0.0, 1.0);
            cur_ = 0.9 * cur_ + 0.1 * (lr_ * target);
        }
        if (!stop_) {
            return false;
        }
        if (mean_ev <= 0.0) {
            return ++streak_ >= w_;
        }
        streak_ = 0U;
        return false;
    }

private:
    bool stop_ = false;
    bool step_ = false;
    double lr_ = 0.1;
    double cur_ = 0.1;
    std::size_t w_ = 10U;
    std::size_t streak_ = 0U;
    std::vector<double> hist_;
    std::vector<double> qhist_;
    std::FILE* log_ = nullptr;
};

/// MITER_EXP_ES=pz0: the power-of-two factor of the per-row squared errors kept in float32 for
/// the paired z. 1 (no change) unless (16 max |y|)^2 exceeds 2^120: the squared errors of targets
/// near the 1e30 limit overflowed float32 to +inf, before - now gave NaN and z = 0 stopped the fit
/// at the first checkpoint (outside audit 2026-12-07, Bug 2). z does not depend on the scale (a
/// power of two scales every float exactly).
double pz0_loss_scale(Objective objective, std::span<const double> y,
                      std::span<const double> y_valid) {
    if (objective != Objective::Regression) {
        return 1.0;
    }
    double m = 0.0;
    for (const double v : y) {
        m = std::max(m, std::abs(v));
    }
    for (const double v : y_valid) {
        m = std::max(m, std::abs(v));
    }
    const double bound = 16.0 * m;
    if (!(bound * bound > 0x1p120)) {
        return 1.0;
    }
    int e = 0;
    (void)std::frexp(bound, &e); // bound < 2^e
    return std::ldexp(1.0, 120 - 2 * e);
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

/// MITER_EXP_BRD=oblraw: the whitener's raw moments (feature, mean, SD) into the model.
void store_oblique_raw_moments(const Dataset& ds, const TreeWorkspace& ws, Model& model) {
    const exp_obl::Whitener& wh = ws.sym.obl_wh;
    if (!ws.sym.brd.oblraw || !wh.built || wh.rcol.empty()) {
        return;
    }
    for (std::size_t j = 0; j < wh.rcol.size(); ++j) {
        if (wh.rcol[j] != nullptr) {
            model.oblique_raw_moments.push_back(static_cast<double>(ds.num_feature_indices()[j]));
            model.oblique_raw_moments.push_back(wh.rmean[j]);
            model.oblique_raw_moments.push_back(wh.rsd[j]);
        }
    }
}

/// MITER_EXP_MCR6: the fit's feature inputs from the Dataset: the sketch's numeric columns (raw
/// values when the Dataset keeps them, else the Q16 codes; median-imputed) and categorical codes,
/// and the depth probe's binned features and standardized oblique columns. QB=dual copies are left
/// out (the prototype has none).
void mcr6_inputs(const Dataset& ds, std::vector<std::vector<double>>& num,
                 std::vector<std::vector<std::int32_t>>& cat, exp_mcr6::ProbeData& pd) {
    const std::size_t n = ds.n_rows();
    pd.n = n;
    const std::size_t n_dual = ds.dual_source().size();
    const auto& num_idx = ds.num_feature_indices();
    const std::size_t n_in = num_idx.size() - std::min(n_dual, num_idx.size());
    const std::uint8_t* bins = ds.bins_col_major().data();
    const std::int16_t* codes = ds.codes_col_major().data();
    for (std::size_t j = 0; j < n_in; ++j) {
        const std::size_t f = num_idx[j];
        std::vector<double> x(n);
        const double* raw = ds.raw_num_col(j);
        std::vector<double> fin;
        for (std::size_t i = 0; i < n; ++i) {
            double v = 0.0;
            if (raw != nullptr) {
                v = raw[i];
            } else {
                const std::int16_t c = codes[j * n + i];
                v = (c == kQ16SignedNanCode) ? std::numeric_limits<double>::quiet_NaN()
                                             : static_cast<double>(c);
            }
            x[i] = v;
            if (!std::isnan(v)) {
                fin.push_back(v);
            }
        }
        double med = 0.0;
        if (!fin.empty()) {
            std::sort(fin.begin(), fin.end());
            const std::size_t m = fin.size();
            med = (m % 2U == 1U) ? fin[m / 2U] : 0.5 * (fin[m / 2U - 1U] + fin[m / 2U]);
        }
        for (double& v : x) {
            if (std::isnan(v)) {
                v = med;
            }
        }
        double mu = 0.0;
        double sd = 0.0;
        exp_mcr6::mean_sd(x.data(), n, mu, sd);
        if (sd > 1e-12) {
            std::vector<double> z(n);
            for (std::size_t i = 0; i < n; ++i) {
                z[i] = (x[i] - mu) / sd;
            }
            pd.obl_z.push_back(std::move(z));
        }
        num.push_back(std::move(x));
        pd.num_bins.push_back(bins + f * n);
        pd.num_nb.push_back(static_cast<int>(ds.num_bins_for_feature(f)));
    }
    for (const std::size_t f : ds.cat_feature_indices()) {
        std::vector<std::int32_t> c(n);
        for (std::size_t i = 0; i < n; ++i) {
            c[i] = bins[f * n + i];
        }
        cat.push_back(std::move(c));
        pd.cat_codes.push_back(bins + f * n);
        pd.cat_nb.push_back(static_cast<int>(ds.num_bins_for_feature(f)));
    }
}

/// MITER_EXP_MCR6: the largest C of a K-class fit, ceil(log2(K - 1)) (+ 1 for rounding), at most
/// K - 1 (C = min(K - 1, max(rank(S), k_mp)), both log2 ranks of a (K-1)-dimensional spectrum).
std::size_t mcr6_cmax(std::size_t K) {
    const auto lg = static_cast<std::size_t>(std::ceil(std::log2(static_cast<double>(K - 1U))));
    return std::min<std::size_t>(K - 1U, std::max<std::size_t>(1U, lg + 1U));
}

} // namespace

TrainResult fit_booster(const Dataset& ds, Objective objective, std::span<const double> y,
                        std::span<const double> sample_weight, const TransformedData* valid_ds,
                        std::span<const double> y_valid,
                        std::span<const double> valid_sample_weight, const Params& params,
                        std::span<const double> init_score,
                        std::span<const double> init_score_valid) {
    validate_params(params);
    const int honest_min_depth = resolve_honest_min_depth(params, objective, ds.n_rows());
    if (y.size() != ds.n_rows()) {
        throw std::invalid_argument("Target array y length must match dataset n_rows");
    }
    if (objective == Objective::Multiclass && ds.has_keys()) {
        // Keyed lever 2 is scalar only (SPEC_CPP.md "Keyed lever 2"): no vector keyed null.
        throw std::invalid_argument(
            "groups= / time= are not supported for multiclass fits (binary and regression only)");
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
        const bool has_init = !init_score.empty();
        if (has_init && init_score.size() != K * n) {
            throw std::invalid_argument("Multiclass init_score must have length n_rows * n_classes");
        }
        if (has_init && has_valid && init_score_valid.size() != K * valid_ds->n_rows) {
            throw std::invalid_argument(
                "Multiclass init_score_valid must have length n_valid * n_classes");
        }
        if (has_init) {
            model.init_scores.assign(K, 0.0);
        } else {
            model.init_scores =
                compute_multiclass_init_scores(y, sample_weight, k_classes, params.n_jobs);
        }
        model.learning_rate = params.learning_rate;
        model.n_features = p;
        model.params = params;
        model.params.honest_min_depth = honest_min_depth;
        model.feature_names = ds.feature_names();
        model.dual_source.assign(ds.dual_source().begin(), ds.dual_source().end());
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
        if (has_init) {
            // Row-major (n, K) -> class-major (K, n)
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t k = 0; k < K; ++k) {
                    scores[k * n + i] = init_score[i * K + k];
                }
            }
            if (has_valid) {
                const std::size_t nv = valid_ds->n_rows;
                for (std::size_t i = 0; i < nv; ++i) {
                    for (std::size_t k = 0; k < K; ++k) {
                        valid_scores[k * nv + i] = init_score_valid[i * K + k];
                    }
                }
            }
        } else {
            for (std::size_t k = 0; k < K; ++k) {
                std::fill(scores.begin() + static_cast<std::ptrdiff_t>(k * n),
                          scores.begin() + static_cast<std::ptrdiff_t>((k + 1U) * n),
                          model.init_scores[k]);
                if (has_valid) {
                    std::fill(valid_scores.begin() +
                                  static_cast<std::ptrdiff_t>(k * valid_ds->n_rows),
                              valid_scores.begin() +
                                  static_cast<std::ptrdiff_t>((k + 1U) * valid_ds->n_rows),
                              model.init_scores[k]);
                }
            }
        }
        std::vector<float> g(K * n);
        std::vector<float> h(K * n);

        // MITER_EXP_MC=shex (core/exp_mc.hpp): a shared round's structure is scored exactly, on K
        // stacked class copies of the rows; beyond K * 2^depth = 65536 cells (never for shared
        // trees: K <= 64), the sketch (Python warns).
        // MITER_EXP_MCR6 (core/exp_mcr6.hpp): the R6 multiclass engine, one stacked projected tree
        // per round for every K >= 3 (needs MITER_EXP_MC=shex and MITER_EXP_BRD's wy).
        const exp_mcr6::Config mcr6 = exp_mcr6::config_from_env();
        const char* l10_env = std::getenv("MITER_EXP_L10"); // NOLINT(concurrency-mt-unsafe)
        const std::string l10_str = (l10_env != nullptr) ? std::string(l10_env) : std::string();
        const bool hyb_lw = params.grow_policy == GrowPolicy::Leafwise &&
                            (l10_str.find("hyb2") != std::string::npos ||
                             l10_str.find("hyb3") != std::string::npos ||
                             l10_str.find("hyb4") != std::string::npos);
        const bool mcr6_on = mcr6.on && K >= 3U && !hyb_lw;
        if (mcr6_on) {
            if (exp_mc::mc_mode_from_env() != exp_mc::McMode::Exact) {
                throw std::invalid_argument("MITER_EXP_MCR6 needs MITER_EXP_MC=shex");
            }
            if (!brd_config_from_env().wy) {
                throw std::invalid_argument("MITER_EXP_MCR6 needs MITER_EXP_BRD's wy (or core)");
            }
            if (params.grow_policy != GrowPolicy::Symmetric || params.bagging_fraction < 1.0 ||
                params.multiclass_trees == MulticlassTrees::PerClass) {
                throw std::invalid_argument(
                    "MITER_EXP_MCR6 needs symmetric trees, no bagging and shared multiclass trees");
            }
        }
        const bool mc_exact = [&] {
            if (mcr6_on) {
                return true;
            }
            if (exp_mc::mc_mode_from_env() != exp_mc::McMode::Exact ||
                !use_shared_multiclass(params, K)) {
                return false;
            }
            const int dreq = (params.max_depth > 0) ? params.max_depth : default_symmetric_depth(n);
            return exp_mc::exact_fits(K, static_cast<std::size_t>(std::clamp(dreq, 1, 8)));
        }();
        TreeWorkspace ws;
        ws.sym.mc_k = mc_exact ? K : 1U;
        // MITER_EXP_MCR6: at most mcr6_cmax(K) stacked channels; room for A_FISHER_PROP's depth 8.
        std::size_t mcr6_depth = 0U;
        if (mcr6_on) {
            ws.sym.mc_k = mcr6_cmax(K);
            mcr6_depth = static_cast<std::size_t>(std::clamp(
                (params.max_depth > 0) ? params.max_depth : default_symmetric_depth(n), 1, 8));
        }
        {
            Params prep = params;
            if (mcr6_on && mcr6.fisher && params.max_depth <= 0) {
                prep.max_depth = 8;
            }
            ws.prepare(ds, prep);
        }
        ws.honest_min_depth = honest_min_depth;

        // MITER_EXP_MCR6 grows every round's tree without a CTR context (no CTR split, no table):
        // the CTR training state, the class targets and the validation's CTR lookup are not built.
        bool ctr_active =
            ((params.max_ctr_complexity > 0 || params.max_ctr_complexity == kCtrComplexityAuto) &&
             ds.n_cat_features() > 0U && params.grow_policy == GrowPolicy::Symmetric && !mcr6_on);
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

        const bool shared = mcr6_on || use_shared_multiclass(params, K);
        // MITER_EXP_SMALLH: the softmax R for the class trees and the class leaf values; the
        // shared structure grows on a unit-hessian sketch (R = 0).
        const double sh_r_cls = ws.sym.smallh ? smallh_loss_r(Objective::Multiclass) : 0.0;
        // The smoothness cap: rows * sup h, sup h = 1 / (4 R) (2p(1-p) <= 1/2); unknown with
        // weights.
        const double sh_hc_cls = (sh_r_cls > 0.0 && !ws.sym.smallh_nocap && sample_weight.empty())
                                     ? 0.25 / sh_r_cls
                                     : 0.0;
        // MITER_EXP_MC=shex: the stacked grower sees the classes' own g and h, as class trees do.
        const bool sketch = shared && !mc_exact;
        ws.sym.sh_r = sketch ? 0.0 : sh_r_cls;
        ws.sym.sh_hcap = sketch ? 0.0 : sh_hc_cls;
        // MITER_EXP_BRD=phi: Var(g) / h = 1/2 for miter's softmax (unweighted, class trees only).
        ws.sym.brd_u_ratio = (ws.sym.brd.phi && !sketch && sample_weight.empty()) ? 0.5 : 0.0;
        const int n_threads = std::max(resolve_num_threads(params.n_jobs), 1);
        static_cast<void>(n_threads); // read only by the OpenMP pragmas below
        std::vector<float> sketch_g;
        std::vector<float> sketch_h;
        if (sketch) {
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
        // MITER_EXP_ESPICK=mcs: ES_MCS's round choice (every task).
        const bool pick_mcs =
            exp_step::es_pick_mcs_from_env() && has_valid && params.early_stopping_rounds > 0;
        exp_step::McsPick mcs(pick_mcs ? valid_ds->n_rows : 0U, valid_sample_weight);
        std::vector<float> mcs_loss;
        // STEP=refit needs the round-limit signal (the Python estimator refits), not the stop.
        const bool pz_track = (es_pz0 || step_mode == exp_step::StepMode::Refit) && has_valid &&
                              params.early_stopping_rounds > 0;
        exp_step::StepController step(
            step_mode, params.learning_rate,
            std::getenv("MITER_EXP_STEP_LOG")); // NOLINT(concurrency-mt-unsafe)
        const bool step_stats = step.wants_stats() && params.grow_policy == GrowPolicy::Symmetric;
        ws.sym.step_stats = step_stats;
        Params round_params = params;
        // MITER_EXP_BRD (research switch, off by default): units scales lambda, phi gives the
        // class trees their nominal Var(g) / h, stop ends the fit in-currency (no validation set).
        const bool brd_units = ws.sym.brd.units;
        if (brd_units) {
            round_params.lambda_l2 =
                brd_lambda(params, ws.sym) * brd_unit_info(Objective::Multiclass, sample_weight);
        }
        // stop: per-class trees only. A shared round grows one structure on a random projection
        // of the K gradients (fresh each round); the prototype's K per-class evidences have no
        // settled counterpart there (open design item, notes/miter_v2/PORT_W1.md), so a shared
        // fit runs its n_estimators as without the switch.
        const bool brd_sym = !shared && params.grow_policy == GrowPolicy::Symmetric;
        BrdStop brd_stop(ws.sym.brd.stop && (!has_valid || ws.sym.brd.stopv) && brd_sym,
                         ws.sym.brd.step && brd_sym, params.learning_rate);
        if (brd_stop.step_on() && step.active()) {
            throw std::invalid_argument("MITER_EXP_BRD=step and MITER_EXP_STEP both set the step");
        }
        // MITER_EXP_BRD=bp: the class trees' exact softmax MAP leaves read the labels, the weights
        // and the scores at the round's start (brd_F0); the shared sketch's leaves are the
        // booster's K Newton vectors below (the grower's Gaussian leaf is discarded).
        std::vector<double> brd_F0;
        // MITER_EXP_BRD=shexbp: the shex tree's per-class softmax MAP leaves read the same.
        const bool shexbp = ws.sym.brd.bp && ws.sym.brd.shexbp && mc_exact;
        if (ws.sym.brd.bp) {
            ws.sym.brd_obj = (shared && !shexbp) ? 0 : 2;
            ws.sym.brd_y = y.data();
            ws.sym.brd_w = sample_weight.empty() ? nullptr : sample_weight.data();
            ws.sym.brd_K = K;
            ws.sym.brd_lunit = brd_unit_info(
                (shared && !shexbp) ? Objective::Regression : Objective::Multiclass, sample_weight);
        }
        exp_step::PairedWindow pw;
        pw.init(valid_sample_weight);
        std::vector<float> pw_loss;
        std::vector<double> cls_sig(step_stats ? K : 0U);
        std::vector<double> cls_tot(step_stats ? K : 0U);

        // MITER_EXP_MCR6: the fit's state (Helmert basis, population prior, sketch, depth D,
        // damping kappa) and the round's buffers.
        std::vector<double> m6_B;
        std::vector<double> m6_pi;
        std::vector<double> m6_Ux;
        std::size_t m6_dx = 0U;
        double m6_kappa = 0.0;
        std::vector<double> m6_P;
        std::vector<double> m6_Y;
        std::vector<float> m6_g;
        std::vector<float> m6_h;
        std::vector<std::uint32_t> m6_path;
        double m6_sumC = 0.0;
        double m6_sumgamma = 0.0;
        double m6_sumkappa = 0.0;
        std::size_t m6_trees = 0U;
        std::string m6_log;
        Params m6_params = params;
        // Sample weights (#58): frequency weights in every MC_R6 statistic (exp_mcr6.hpp): the
        // population prior, sketch, basis, depth probe, class statistics, leaf MAP and damping;
        // the grower's channels carry w g and w h as every weighted fit.
        const double* m6_w = sample_weight.empty() ? nullptr : sample_weight.data();
        double m6_wmax = 1.0;
        if (m6_w != nullptr) {
            m6_wmax = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                m6_wmax = std::max(m6_wmax, m6_w[i]);
            }
        }
        if (mcr6_on) {
            m6_B = exp_mcr6::helmert(K);
            m6_pi.assign(K, 0.0);
            double m6_n = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                m6_pi[static_cast<std::size_t>(y[i])] += exp_mcr6::wt(m6_w, i);
                m6_n += exp_mcr6::wt(m6_w, i);
            }
            for (double& v : m6_pi) {
                v = (v + 0.5) / (m6_n + 0.5 * static_cast<double>(K));
            }
            m6_Y.assign(K * n, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                m6_Y[static_cast<std::size_t>(y[i]) * n + i] = 1.0;
            }
            std::vector<std::vector<double>> num;
            std::vector<std::vector<std::int32_t>> cat;
            exp_mcr6::ProbeData pd;
            mcr6_inputs(ds, num, cat, pd);
            const auto cols = exp_mcr6::sketch_columns(n, num, cat, m6_w);
            m6_Ux = mcr6.f3 ? exp_mcr6::sketch_f3(n, cols, m6_dx, 64U, m6_w)
                            : exp_mcr6::sketch_r5(n, cols, m6_dx, 64U, m6_w);
            if (mcr6.fisher && params.max_depth <= 0) {
                // An explicit max_depth is the fit's D (V4 audit: fisher ignored it silently).
                // When per-row init_score is supplied, use the average initial softmax probability
                // for fisher_depth so the depth probe stays calibrated to the prior!
                std::vector<double> P0(K, 0.0);
                if (has_init) {
                    for (std::size_t i = 0; i < n; ++i) {
                        double mx = -std::numeric_limits<double>::infinity();
                        for (std::size_t k = 0; k < K; ++k) {
                            mx = std::max(mx, scores[k * n + i]);
                        }
                        double se = 0.0;
                        for (std::size_t k = 0; k < K; ++k) {
                            se += std::exp(scores[k * n + i] - mx);
                        }
                        for (std::size_t k = 0; k < K; ++k) {
                            P0[k] += std::exp(scores[k * n + i] - mx) / se;
                        }
                    }
                    const double inv_n = 1.0 / static_cast<double>(std::max<std::size_t>(n, 1U));
                    for (double& v : P0) {
                        v *= inv_n;
                    }
                } else {
                    double mx = -std::numeric_limits<double>::infinity();
                    for (std::size_t k = 0; k < K; ++k) {
                        mx = std::max(mx, model.init_scores[k]);
                    }
                    double se = 0.0;
                    for (std::size_t k = 0; k < K; ++k) {
                        P0[k] = std::exp(model.init_scores[k] - mx);
                        se += P0[k];
                    }
                    for (double& v : P0) {
                        v /= se;
                    }
                }
                exp_mcr6::DepthOpts dopt;
                dopt.log_more = mcr6.dlog;
                dopt.inter = mcr6.dint;
                dopt.occam = mcr6.occam;
                dopt.occam_from = mcr6.occam_from;
                const exp_mcr6::ProbeResult pr = exp_mcr6::fisher_depth(
                    pd, K, P0.data(), y.data(), static_cast<std::uint64_t>(params.random_state),
                    n_threads, 8U, 39U, 0.025, 8U, m6_w, dopt);
                mcr6_depth = std::min<std::size_t>(pr.D, 8U);
                m6_log = pr.log;
            }
            ws.sym.raw_depth = mcr6_depth;
            m6_P.assign(K * n, 0.0);
            // The grower's channels have R = 1 (each scaled by 1 / R_c): smallh's R and cap
            // L = R^2 / 4, Var(g) / h = 1, lambda in units of R^2 (the prototype's lam0 = R^2).
            m6_params.lambda_l2 = brd_lambda(params, ws.sym);
        }
        // v41_critique MITER_EXP_MCR6=stage: functional-ANOVA progressive depth escalation
        // (1 -> 2 -> 4 -> ... -> mcr6_depth), rewinding to the best validation snapshot between
        // stages so additive datasets stop shallow while deep-interaction datasets escalate cleanly.
        const bool m6_stage_on = mcr6_on && mcr6.stage && has_valid && mcr6_depth > 1U;
        std::vector<std::size_t> m6_stages;
        if (m6_stage_on) {
            for (std::size_t sd = 1U; sd < mcr6_depth; sd *= 2U) {
                m6_stages.push_back(sd);
            }
            m6_stages.push_back(mcr6_depth);
            ws.sym.raw_depth = m6_stages[0];
        }
        std::size_t m6_stage_idx = 0U;
        std::size_t m6_best_depth = m6_stage_on ? m6_stages[0] : mcr6_depth;
        std::vector<double> m6_best_scores;
        std::vector<double> m6_best_valid_scores;
        std::size_t m6_best_trees_n = 0U;
        double m6_best_kappa = 0.0;
        if (m6_stage_on) {
            m6_best_scores = scores;
            m6_best_valid_scores = valid_scores;
            m6_best_trees_n = 0U;
            m6_best_kappa = m6_kappa;
        }
        const bool prof_mc_on = exp_prof::enabled();
        if (prof_mc_on) {
            exp_prof::global().reset();
        }
        const auto prof_mc_t0 = prof_mc_on ? std::chrono::steady_clock::now()
                                           : std::chrono::steady_clock::time_point{};

        for (int t = 0; t < params.n_estimators; ++t) {
            round_params.learning_rate = brd_stop.step_on() ? brd_stop.lr() : step.eta();
            const Params& rp =
                (step.active() || brd_units || brd_stop.step_on()) ? round_params : params;
            double round_sig = 0.0;
            double round_tot = 0.0;
            double round_ev = -std::numeric_limits<double>::infinity(); // MITER_EXP_BRD=stop
            double round_q = 0.0;
            if (params.time_limit > 0.0 && t > 0) {
                const double elapsed =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start_clock)
                        .count();
                if (elapsed >= params.time_limit) {
                    break;
                }
            }

            if (!mcr6_on) { // MC_R6 grows on its own projected channels (V4 audit: K n wasted)
                compute_multiclass_gradients(scores.data(), n, k_classes, y, sample_weight,
                                             g.data(), h.data(), params.n_jobs);
            }
            if (ws.sym.brd.bp && (!shared || shexbp)) {
                brd_F0.assign(scores.begin(), scores.end());
                ws.sym.brd_F = brd_F0.data();
            }
            if (mcr6_on) {
                // MITER_EXP_MCR6: P, the split basis V (K x C), the C projected channels (stacked,
                // scaled to R = 1), one stacked tree, its leaves in class coordinates.
                for (std::size_t i = 0; i < n; ++i) {
                    double mx = -std::numeric_limits<double>::infinity();
                    for (std::size_t k = 0; k < K; ++k) {
                        mx = std::max(mx, scores[k * n + i]);
                    }
                    double se = 0.0;
                    for (std::size_t k = 0; k < K; ++k) {
                        const double e = detm::exp_det(scores[k * n + i] - mx);
                        m6_P[k * n + i] = e;
                        se += e;
                    }
                    for (std::size_t k = 0; k < K; ++k) {
                        m6_P[k * n + i] /= se;
                    }
                }
                CounterRng brng(params.random_state, static_cast<std::uint64_t>(t), 0U, 0U,
                                kPurposeMcr6Basis);
                exp_mcr6::BasisInfo binfo;
                std::vector<double> V;
                exp_mcr6::ProjStats fr;
                {
                    exp_prof::ScopedTimer prof_b(exp_prof::global().mcr6_basis_ns);
                    V = exp_mcr6::sample_basis(
                        n, K, m6_P.data(), m6_Y.data(), m6_Ux.empty() ? nullptr : m6_Ux.data(),
                        m6_dx, m6_B, static_cast<std::size_t>(t), mcr6.b3, mcr6.xmp,
                        [&brng]() { return brng.next_normal(); }, binfo, mcr6_cmax(K), m6_w,
                        mcr6.cmin2 ? 2U : 1U);
                    fr = exp_mcr6::proj_frame(n, K, m6_P.data(), y.data(), V.data(), binfo.C);
                }
                const std::size_t C = binfo.C;
                m6_g.assign(C * n, 0.0F);
                m6_h.assign(C * n, 0.0F);
                for (std::size_t c = 0; c < C; ++c) {
                    const double inv = 1.0 / fr.R[c];
                    for (std::size_t i = 0; i < n; ++i) {
                        const double wi = exp_mcr6::wt(m6_w, i);
                        m6_g[c * n + i] = static_cast<float>(wi * (fr.g[c * n + i] * inv));
                        m6_h[c * n + i] = static_cast<float>(wi * (fr.h[c * n + i] * inv * inv));
                    }
                }
                ws.sym.mc_k = C;
                ws.sym.mcr6_tree = true;
                ws.sym.maxt_stream = C; // one WY calibration stream per C (refresh on first use)
                ws.sym.maxt_round = static_cast<std::size_t>(t);
                ws.sym.sh_r = 1.0;
                ws.sym.sh_hcap = 0.25 * m6_wmax; // sup of a row's h (w h <= w / 4 per channel)
                ws.sym.brd_u_ratio = 1.0;
                ws.sym.brd_obj = 0;
                Tree tree;
                {
                    exp_prof::ScopedTimer prof_g(exp_prof::global().grow_total_ns);
                    tree = grow_tree(ds, m6_g.data(), m6_h.data(), m6_params,
                                     static_cast<std::size_t>(t) * K, ws, nullptr, nullptr);
                }
                if (prof_mc_on) {
                    exp_prof::global().n_trees.fetch_add(1U, std::memory_order_relaxed);
                }
                const std::size_t L = tree.n_leaves;
                std::size_t keep = 0U;
                while ((std::size_t{1} << keep) < L) {
                    ++keep;
                }
                m6_path.resize(n);
                const LeafId* lid = ws.sym.leaf_ids.data();
                const std::uint32_t mask = static_cast<std::uint32_t>(L - 1U);
                for (std::size_t i = 0; i < n; ++i) {
                    m6_path[i] = static_cast<std::uint32_t>(lid[i]) & mask;
                }
                exp_mcr6::LeafInput li;
                li.n = n;
                li.K = K;
                li.P = m6_P.data();
                li.y = y.data();
                li.F = scores.data();
                li.path = m6_path.data();
                li.keep = keep;
                li.q = ws.sym.mcr6_q;
                li.sandwich = ws.sym.mcr6_bincat;
                li.q.resize(keep, 1.0);
                li.sandwich.resize(keep, 0);
                li.V = V.data();
                li.C = C;
                li.B = &m6_B;
                li.pi = &m6_pi;
                li.kappa = m6_kappa;
                li.w = m6_w;
                li.n_threads = n_threads;
                std::vector<double> q_out;
                std::vector<double> raw;
                {
                    exp_prof::ScopedTimer prof_l(exp_prof::global().mcr6_leaves_ns);
                    raw = exp_mcr6::tree_leaves(li, mcr6, q_out);
                }
                double m6_dg = 0.0;
                double m6_ex = 0.0;
                if (mcr6.damp || step.mode() == exp_step::StepMode::Snr2) {
                    exp_prof::ScopedTimer prof_d(exp_prof::global().mcr6_damp_ns);
                    exp_mcr6::damp_probe(n, K, m6_P.data(), y.data(), scores.data(), m6_path.data(),
                                         raw, m6_dg, m6_ex, m6_w);
                    if (mcr6.damp) {
                        m6_kappa = exp_mcr6::damp_update(m6_kappa, m6_dg, m6_ex, mcr6.b6);
                    }
                }
                if (step.mode() == exp_step::StepMode::Snr2) {
                    round_sig = m6_dg;
                    round_tot = m6_ex;
                }
                const double lr = rp.learning_rate;
                tree.leaf_values.assign(L * K, 0.0);
                for (std::size_t l = 0; l < L; ++l) {
                    for (std::size_t k = 0; k < K; ++k) {
                        tree.leaf_values[l * K + k] = lr * raw[l * K + k];
                    }
                }
                for (std::size_t k = 0; k < K; ++k) {
                    double* sk = scores.data() + k * n;
                    for (std::size_t i = 0; i < n; ++i) {
                        sk[i] += tree.leaf_values[m6_path[i] * K + k];
                    }
                }
                if (!tree.oblivious) {
                    const std::size_t first_leaf = tree.nodes.size() - L;
                    for (std::size_t l = 0U; l < L; ++l) {
                        tree.nodes[first_leaf + l].leaf_value = 0.0;
                    }
                }
                m6_sumC += static_cast<double>(C);
                m6_sumgamma += binfo.gamma;
                m6_sumkappa += m6_kappa;
                ++m6_trees;
                model.trees.push_back(std::move(tree));
            } else if (shared) {
                // One symmetric structure per round, grown on a random projection of the K
                // gradients (fresh Gaussian coefficients each round, unit hessians); each class
                // then gets its own Newton leaf values on that structure. MITER_EXP_MC=shex: the
                // structure is grown on the K classes' own g and h (stacked), no projection.
                double v[kSharedMaxClasses] = {};
                CounterRng rng(params.random_state, static_cast<std::uint64_t>(t), 0U, 0U,
                               kPurposeSharedSketch);
                for (std::size_t k = 0U; k < K; ++k) {
                    v[k] = rng.next_normal();
                }
                // Per row, independent of the others: parallel without changing a bit.
                const float* gp = g.data();
                float* skg = sketch_g.data();
                float* skh = sketch_h.data();
                const double* swp = sample_weight.empty() ? nullptr : sample_weight.data();
                const std::size_t n_sk = sketch ? n : 0U;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads) if (n_threads > 1 && n >= 32768U)
#endif
                for (std::ptrdiff_t is = 0; is < static_cast<std::ptrdiff_t>(n_sk); ++is) {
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
                    shared_ctx.sign_known = false; // MITER_EXP_BRD=ctrbrd: a sketch, no sign
                    // The target cycles over the classes every round and the permutation every
                    // K rounds, so each class's CTRs use every permutation in turn.
                    shared_ctx.perm_seq = static_cast<std::size_t>(t) / K;
                }
                // MITER_EXP_BRD=units: the sketch's hessians are the weights (sup h = 1 per
                // row), the class leaves' are 2p(1-p) (rp's lambda below).
                std::optional<Params> sketch_params;
                if (brd_units && sketch) {
                    sketch_params.emplace(rp);
                    sketch_params->lambda_l2 =
                        brd_lambda(params, ws.sym) * brd_unit_info(Objective::Regression, sample_weight);
                }
                if (ws.sym.brd.wy) {
                    ws.sym.maxt_round = static_cast<std::size_t>(t); // wy's schedule: the round
                }
                Tree shape =
                    sketch ? grow_tree(ds, sketch_g.data(), sketch_h.data(),
                                       sketch_params ? *sketch_params : rp,
                                       static_cast<std::size_t>(t) * K, ws, nullptr,
                                       ctr_active ? &shared_ctx : nullptr)
                           : grow_tree(ds, g.data(), h.data(), rp, static_cast<std::size_t>(t) * K,
                                       ws, nullptr, ctr_active ? &shared_ctx : nullptr);
                round_ev = ws.sym.brd_dev;
                if (ctr_active) {
                    finalize_pending_ctr_tables(ds, ctr_state, shared_ctx.target_y,
                                                shared_ctx.prior, shared_ctx.sample_weight,
                                                params.ctr_prior_weight, shared_ctx.target_id,
                                                model, ctr_state.scratch);
                }
                const std::size_t L = shape.n_leaves;
                const LeafId* leaf_of = ws.sym.leaf_ids.data();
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
                const double lam = rp.lambda_l2; // params' unless MITER_EXP_BRD=units
                const double lr = rp.learning_rate;
                // MITER_EXP_BRD=shexbp: the grower's per-class posterior leaves replace the Newton
                // vectors (and, as for the class trees' bp leaves, LOO_F's per-row values).
                const bool bp_cells = shexbp && ws.sym.bp_cell_vals.size() == L * K;
                const bool loo_f = ws.sym.loo_f && !bp_cells;
                const int a2 = ws.sym.a2;
                const bool a2_pq = a2 > 0 && ws.sym.ucfg.mode == 3; // MITER_EXP_UGAIN=pq
                const bool sh_eb = ws.sym.smallh_eb; // MITER_EXP_SMALLH=eb (needs UGAIN=pq)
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
                    double eb_lam[kMaxSymLeaves] = {};
                    if (a2 > 0 || step_stats || sh_eb) {
                        for (std::size_t i = 0U; i < n; ++i) {
                            const auto gv = static_cast<double>(gk[i]);
                            Q[leaf_of[i]] += gv * gv;
                        }
                        if (a2_pq || sh_eb) {
                            // Class k's pooled-noise Q = H_lk * phi_lk (Smyth fit over the leaves).
                            double cnt[kMaxSymLeaves];
                            for (std::size_t l = 0U; l < L; ++l) {
                                cnt[l] = static_cast<double>(C[l]);
                            }
                            (void)exp_noise::fit_level(L, cnt, G, H, Q, phi, sh_r_cls, sh_hc_cls);
                            double hs[kMaxSymLeaves];
                            for (std::size_t l = 0U; l < L; ++l) {
                                hs[l] = exp_noise::sec_h(G[l], H[l], sh_r_cls, cnt[l] * sh_hc_cls);
                                Q[l] = hs[l] * phi[l];
                            }
                            if (sh_eb) {
                                // Class k's pooled leaf prior (exp_noise::leaf_tau2).
                                const double tau2 = exp_noise::leaf_tau2(L, cnt, G, hs, phi);
                                for (std::size_t l = 0U; l < L; ++l) {
                                    eb_lam[l] = exp_noise::eb_lambda(phi[l], tau2);
                                }
                            }
                        }
                    }
                    if (step_stats) {
                        // MITER_EXP_STEP: class k's signal and total scores (exp_step.hpp).
                        double sig = 0.0;
                        double tot = 0.0;
                        for (std::size_t l = 0U; l < L; ++l) {
                            const double denom =
                                exp_noise::sec_h(G[l], H[l], sh_r_cls,
                                                 static_cast<double>(C[l]) * sh_hc_cls) +
                                lam;
                            if (C[l] > 0 && denom > 0.0) {
                                sig += (G[l] * G[l] - Q[l]) / denom;
                                tot += G[l] * G[l] / denom;
                            }
                        }
                        cls_sig[k] = sig;
                        cls_tot[k] = tot;
                    }
                    for (std::size_t l = 0U; l < L; ++l) {
                        // MITER_EXP_SMALLH: the secant information (exp_noise::sec_h).
                        const double denom =
                            exp_noise::sec_h(G[l], H[l], sh_r_cls,
                                             static_cast<double>(C[l]) * sh_hc_cls) +
                            lam + eb_lam[l];
                        val[l] = (C[l] > 0 && denom > 0.0 && std::isfinite(denom))
                                     ? lr * (-G[l] / denom)
                                     : 0.0;
                        if (a2 > 0 && val[l] != 0.0 && !sh_eb) {
                            val[l] = lr * ((-G[l] / denom) * a2_leaf_factor(a2, G[l], Q[l]));
                        }
                        if (bp_cells) {
                            val[l] = ws.sym.bp_cell_vals[k * L + l];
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
                            const double denom =
                                exp_noise::sec_h(G[l] - gi, H[l] - static_cast<double>(hk[i]),
                                                 sh_r_cls,
                                                 static_cast<double>(C[l] - 1) * sh_hc_cls) +
                                lam + eb_lam[l];
                            double v = (C[l] > 0 && denom > 0.0 && std::isfinite(denom))
                                           ? lr * (-(G[l] - gi) / denom)
                                           : 0.0;
                            if (a2 > 0 && v != 0.0 && !sh_eb) {
                                const double hi = static_cast<double>(hk[i]);
                                double q_loo = Q[l] - gi * gi;
                                if (a2_pq) {
                                    q_loo = (sh_r_cls > 0.0)
                                                ? exp_noise::sec_h(G[l] - gi, H[l] - hi, sh_r_cls,
                                                                   static_cast<double>(C[l] - 1) *
                                                                       sh_hc_cls) *
                                                      phi[l]
                                                : Q[l] - hi * phi[l];
                                }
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
                        ctr_ctx.perm_seq = static_cast<std::size_t>(t); // one per round
                    }
                    ws.sym.maxt_stream = k; // MITER_EXP_SMALLH: per-class calibration
                    // Per-class streams (MITER_EXP_SMALLH, MITER_EXP_BRD=mccal): a stream's recal
                    // schedule runs on its own round t, not on the tree index t K + k (where class
                    // 0 of K = 3 never recalibrated after tree 0; bug-perclass-recal-index).
                    ws.sym.maxt_round = (ws.sym.brd.mccal || ws.sym.smallh || ws.sym.brd.wy)
                                            ? static_cast<std::size_t>(t)
                                            : static_cast<std::size_t>(-1);
                    ws.sym.brd_k = k; // MITER_EXP_BRD=bp: the class of the softmax MAP
                    Tree tree = grow_tree(ds, g.data() + k * n, h.data() + k * n, rp,
                                          static_cast<std::size_t>(t) * K + k, ws,
                                          scores.data() + k * n, ctr_active ? &ctr_ctx : nullptr);
                    if (step_stats) {
                        round_sig += ws.sym.step_sig;
                        round_tot += ws.sym.step_tot;
                    }
                    if (brd_stop.on()) {
                        const double dv = ws.sym.brd_dev;
                        round_ev = std::max(round_ev, std::isfinite(dv) ? dv : -1.0);
                        round_q = std::max(round_q, ws.sym.brd_q);
                    }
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

            if (!has_valid && step.wants_stats()) {
                if (mcr6_on && step.mode() == exp_step::StepMode::Snr2) {
                    step.after_round_mc(model.n_rounds(), round_sig, round_tot,
                                        std::numeric_limits<double>::quiet_NaN());
                } else {
                    step.after_round(model.n_rounds(), round_sig, round_tot,
                                     std::numeric_limits<double>::quiet_NaN());
                }
            }
            if (brd_stop.on() && brd_stop.after_round(round_ev, round_q)) {
                break;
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
                        ctr_active ? &ws.feature_to_cat_idx : nullptr,
                        valid_ds->n_fine_cols > 0U ? valid_ds->fine_codes_col_major.data()
                                                   : nullptr,
                        valid_ds->n_fine_cols);
                }
                const double vloss =
                    compute_multiclass_loss(valid_scores.data(), valid_ds->n_rows, k_classes,
                                            y_valid, valid_sample_weight, params.n_jobs);
                result.valid_loss.push_back(vloss);
                if (step.wants_stats()) {
                    if (mcr6_on && step.mode() == exp_step::StepMode::Snr2) {
                        step.after_round_mc(model.n_rounds(), round_sig, round_tot, vloss);
                    } else {
                        step.after_round(model.n_rounds(), round_sig, round_tot, vloss);
                    }
                }

                if (pick_mcs) {
                    const bool better = vloss < best_val - 1e-12;
                    if (better || mcs.due(model.n_rounds())) {
                        exp_step::row_losses(Objective::Multiclass, valid_scores.data(),
                                             valid_ds->n_rows, k_classes, y_valid, mcs_loss);
                        if (better) {
                            mcs.set_best(model.n_rounds(), mcs_loss);
                        }
                        if (mcs.due(model.n_rounds())) {
                            mcs.add(model.n_rounds(), mcs_loss);
                        }
                    }
                }
                if (vloss < best_val - 1e-12) {
                    best_val = vloss;
                    best_iter = model.n_rounds();
                    since_best = 0;
                    if (m6_stage_on) {
                        m6_best_depth = m6_stages[m6_stage_idx];
                        m6_best_scores = scores;
                        m6_best_valid_scores = valid_scores;
                        m6_best_trees_n = model.trees.size();
                        m6_best_kappa = m6_kappa;
                    }
                } else {
                    ++since_best;
                    // MITER_EXP_MCR6: patience max(rounds, round_even(.3 best + 20)) (R3 rule)
                    // unless the fit sets its own adaptive rule (early_stopping_rate > 0, e.g.
                    // early_stopping_rounds="adaptive"): that one is honoured (V4 audit).
                    const int base_pat =
                        (mcr6_on && params.early_stopping_rate == 0.0)
                            ? std::max(params.early_stopping_rounds,
                                       static_cast<int>(exp_mcr6::round_even(
                                           0.3 * static_cast<double>(best_iter) + 20.0)))
                            : early_stopping_patience(params, best_iter);
                    const int pat = (step.mode() == exp_step::StepMode::Snr2 && step.eta() > 0.0)
                                        ? std::max(10, static_cast<int>(std::round(
                                                           static_cast<double>(base_pat) *
                                                           std::clamp(params.learning_rate /
                                                                          step.eta(),
                                                                      0.5, 2.0))))
                                        : base_pat;
                    const bool is_inter_stage = m6_stage_on && (m6_stage_idx + 1U < m6_stages.size());
                    const int eff_pat = is_inter_stage ? std::max(20, pat / 3) : pat;
                    if (params.early_stopping_rounds > 0 && since_best >= eff_pat) {
                        if (is_inter_stage) {
                            scores = m6_best_scores;
                            valid_scores = m6_best_valid_scores;
                            model.trees.resize(m6_best_trees_n);
                            result.valid_loss.resize(m6_best_trees_n);
                            m6_kappa = m6_best_kappa;
                            best_iter = model.n_rounds();
                            since_best = 0;
                            if (pick_mcs) {
                                mcs.reset();
                                exp_step::row_losses(Objective::Multiclass, valid_scores.data(),
                                                     valid_ds->n_rows, k_classes, y_valid,
                                                     mcs_loss);
                                mcs.set_best(best_iter, mcs_loss);
                                mcs.add(best_iter, mcs_loss);
                            }
                            ++m6_stage_idx;
                            ws.sym.raw_depth = m6_stages[m6_stage_idx];
                            ws.sym.brd_streams.clear();
                            continue;
                        }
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
            }
        }

        if (pz_track && model.n_rounds() == static_cast<std::size_t>(params.n_estimators)) {
            exp_step::row_losses(Objective::Multiclass, valid_scores.data(), valid_ds->n_rows,
                                 k_classes, y_valid, pw_loss);
            pz0_limit(params, model.n_rounds(), best_iter, pw, pw_loss, result);
        }
        if (step.active()) {
            result.step_lr = step.history();
        }

        if (has_valid && params.early_stopping_rounds > 0 && best_iter > 0U) {
            result.best_iteration_metric = "logloss";
            if (pick_mcs && mcs.pick(model.n_rounds()) > 0U) {
                best_iter = mcs.pick(model.n_rounds());
                result.best_iteration_metric = "mcs";
            }
            model.best_iteration = best_iter;
            model.trees.resize(best_iter * model.trees_per_round());
        } else {
            model.best_iteration = model.n_rounds();
        }
        // Tables no kept tree uses (cut rounds; a CTR level H3 rejected) are dropped in every fit.
        prune_unused_ctr_tables(model);

        // Convert class-major scores [k * n + i] -> row-major [i * K + k] to match Evaluator.
        std::vector<double> row_major_scores(K * n);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t k = 0; k < K; ++k) {
                row_major_scores[i * K + k] = scores[k * n + i];
            }
        }
        store_oblique_raw_moments(ds, ws, model);
        if (mcr6_on && m6_trees > 0U) {
            // MITER_EXP_MCR6: D in raw_depth, the fit's summary in raw_info.
            char buf[200];
            const double nt = static_cast<double>(m6_trees);
            const std::size_t rep_d = m6_stage_on ? m6_best_depth : mcr6_depth;
            (void)std::snprintf(
                buf, sizeof buf, "mcr6 D=%zu capD=%zu C=%.4g gamma=%.4g kappa=%.4g dx=%zu trees=%zu stage=%d ",
                rep_d, mcr6_depth, m6_sumC / nt, m6_sumgamma / nt, m6_sumkappa / nt, m6_dx, m6_trees,
                m6_stage_on ? 1 : 0);
            result.raw_depth = rep_d;
            result.raw_info = std::string(buf) + m6_log;
        }
        if (prof_mc_on) {
            exp_prof::global().total_ns.store(
                static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::steady_clock::now() - prof_mc_t0)
                                               .count()),
                std::memory_order_relaxed);
            exp_prof::global().report("mc");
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
    const bool has_init = !init_score.empty();
    if (has_init && init_score.size() != n) {
        throw std::invalid_argument("init_score length must match dataset n_rows");
    }
    if (has_init && has_valid && init_score_valid.size() != valid_ds->n_rows) {
        throw std::invalid_argument("init_score_valid length must match validation n_rows");
    }
    model.init_score =
        has_init ? 0.0 : compute_init_score(objective, y, sample_weight, params.n_jobs);
    model.learning_rate = params.learning_rate;
    model.n_features = p;
    model.params = params;
    model.params.honest_min_depth = honest_min_depth;
    model.feature_names = ds.feature_names();
    model.dual_source.assign(ds.dual_source().begin(), ds.dual_source().end());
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

    std::vector<double> scores =
        has_init ? std::vector<double>(init_score.begin(), init_score.end())
                 : std::vector<double>(n, model.init_score);
    std::vector<double> valid_scores =
        has_valid
            ? (has_init ? std::vector<double>(init_score_valid.begin(), init_score_valid.end())
                        : std::vector<double>(valid_ds->n_rows, model.init_score))
            : std::vector<double>{};
    std::vector<float> g(n);
    std::vector<float> h(n);

    TreeWorkspace ws;
    ws.sym.raw_reg_hint = objective == Objective::Regression; // MITER_EXP_BRD=regcap8's room
    ws.prepare(ds, params);
    ws.honest_min_depth = honest_min_depth;
    ws.sym.sh_r = ws.sym.smallh ? smallh_loss_r(objective) : 0.0; // MITER_EXP_SMALLH
    ws.sym.sh_hcap = (ws.sym.sh_r > 0.0 && !ws.sym.smallh_nocap && sample_weight.empty())
                         ? 0.25 / ws.sym.sh_r
                         : 0.0;
    // MITER_EXP_BRD=phi: Var(g) / h = 1 for binary log loss (unweighted); regression keeps Smyth.
    ws.sym.brd_u_ratio =
        (ws.sym.brd.phi && objective == Objective::Binary && sample_weight.empty()) ? 1.0 : 0.0;
    ws.sym.brd_reg = objective == Objective::Regression; // MITER_EXP_BRD=regfaith
    // #57 (V4 triage): the floors of the BRD statistics on y-unit variances scale with Var(y), so
    // a fit on y * s is the fit on y times s (1 outside regression, or for a constant target).
    ws.sym.brd_vref = 1.0;
    if (objective == Objective::Regression && !y.empty()) {
        double sw = 0.0;
        double sy = 0.0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            const double w = sample_weight.empty() ? 1.0 : sample_weight[i];
            sw += w;
            sy += w * y[i];
        }
        const double my = (sw > 0.0) ? sy / sw : 0.0;
        double sv = 0.0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            const double w = sample_weight.empty() ? 1.0 : sample_weight[i];
            sv += w * (y[i] - my) * (y[i] - my);
        }
        const double v = (sw > 0.0) ? sv / sw : 0.0;
        if (v > 0.0 && std::isfinite(v)) {
            ws.sym.brd_vref = v;
        }
    }
    ws.sym.raw_task = true;       // MITER_EXP_BRD=raw: scalar fits only
    if (exp_v41::cfg().l10k) {
        // MITER_EXP_V41=l10k (research): an L10 inner fit grows the outer fit's RELAY RAW depth
        // (set per fit by _l10.py through MITER_V41_RAWK; read here, not cached).
        const char* rk = std::getenv("MITER_V41_RAWK"); // NOLINT(concurrency-mt-unsafe)
        if (rk != nullptr && *rk != '\0') {
            ws.sym.raw_depth = static_cast<std::size_t>(std::clamp(std::atoi(rk), 1, 8));
        }
    }
    ws.sym.keyed_raw_levels = 0U; // fit(groups=) / fit(time=): keyed lever 2 usage
    ws.sym.keyed_raw_draws = 0U;
    ws.sym.keyed_wy_cals = 0U;
    ws.sym.keyed_wy_draws = 0U;
    ws.sym.keyed_block = 0U;

    bool ctr_active =
        ((params.max_ctr_complexity > 0 || params.max_ctr_complexity == kCtrComplexityAuto) &&
         ds.n_cat_features() > 0U && params.grow_policy == GrowPolicy::Symmetric);
    CtrTrainingState ctr_state;
    CtrGrowContext ctr_ctx;
    std::vector<double> ctr_y_centred; // regression: y - prior for the CTR statistics (#57)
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
        if (objective == Objective::Regression) {
            // #57 (V4 triage): regression CTRs average y - prior (in double) instead of y, so the
            // float32 CTR values keep their resolution when y sits far from 0 (y + 1e6: float32
            // steps of 0.06 merged the CTR levels and moved the model). A constant shift of every
            // CTR value and table entry, the same at fit and predict: the order of the values, and
            // so the CTR bins and splits, does not depend on it.
            ctr_y_centred.resize(y.size());
            for (std::size_t i = 0; i < y.size(); ++i) {
                ctr_y_centred[i] = y[i] - ctr_ctx.prior;
            }
            ctr_ctx.target_y = ctr_y_centred.data();
            ctr_ctx.prior = 0.0;
        }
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
    const bool pick_auc = exp_step::es_pick_auc_from_env() && objective == Objective::Binary &&
                          has_valid && params.early_stopping_rounds > 0;
    exp_step::AucPick auc_pick(pick_auc ? valid_ds->n_rows : 0U);
    std::vector<std::pair<double, std::uint32_t>> auc_buf;
    // MITER_EXP_ESPICK=mcs: ES_MCS's round choice on top of whichever stop ends the fit.
    const bool pick_mcs =
        exp_step::es_pick_mcs_from_env() && has_valid && params.early_stopping_rounds > 0;
    exp_step::McsPick mcs(pick_mcs ? valid_ds->n_rows : 0U, valid_sample_weight);
    std::vector<float> mcs_loss;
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
    // MITER_EXP_BRD (research switch, off by default): units scales lambda (brd_unit_info), stop
    // ends a fit without a validation set in-currency (BrdStop).
    const bool brd_units = ws.sym.brd.units;
    if (brd_units) {
        round_params.lambda_l2 = brd_lambda(params, ws.sym) * brd_unit_info(objective, sample_weight);
    }
    const bool brd_sym = params.grow_policy == GrowPolicy::Symmetric;
    BrdStop brd_stop(ws.sym.brd.stop && (!has_valid || ws.sym.brd.stopv) && brd_sym,
                     ws.sym.brd.step && brd_sym, params.learning_rate);
    if (brd_stop.step_on() && step.active()) {
        throw std::invalid_argument("MITER_EXP_BRD=step and MITER_EXP_STEP both set the step");
    }
    // MITER_EXP_BRD=bp: binary leaves are the exact Bernoulli MAP (labels, weights; the scores are
    // the grower's train_scores); regression leaves the Gaussian posterior mean.
    if (ws.sym.brd.bp) {
        ws.sym.brd_obj = (objective == Objective::Binary) ? 1 : 0;
        ws.sym.brd_y = y.data();
        ws.sym.brd_w = sample_weight.empty() ? nullptr : sample_weight.data();
        ws.sym.brd_F = nullptr;
        ws.sym.brd_K = 1U;
        ws.sym.brd_k = 0U;
        ws.sym.brd_lunit = brd_unit_info(objective, sample_weight);
        // v41_critique MITER_EXP_BRD=ipi_bin: unweighted binary uses p_bar (1 - p_bar) instead of 0.25.
        if (ws.sym.brd.ipi_bin && objective == Objective::Binary && sample_weight.empty() &&
            n > 0U) {
            double sy = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                sy += y[i];
            }
            const double nd = static_cast<double>(n);
            const double p_bar = std::clamp(sy / nd, 0.5 / nd, 1.0 - 0.5 / nd);
            ws.sym.brd_lunit = p_bar * (1.0 - p_bar);
        }
    }
    exp_step::PairedWindow pw;
    pw.init(valid_sample_weight);
    std::vector<float> pw_loss;
    // Row losses kept as float32 (PZ0's paired window, ES_MCS's picks): squared errors of a
    // target near 2^64 overflow float32; pz0_loss_scale is a power of two (exact, 1 below 2^56).
    const double pz_scale =
        (pz_track || pick_mcs) ? pz0_loss_scale(objective, y, y_valid) : 1.0;
    // MITER_EXP_FABLE bb / gn: binary fits of the BRD phi engine without sample weights only.
    double fable_qbar = -1.0; // MITER_EXP_FABLE bbq
    int fable_type = 0;        // 1: the tree grown this round is a replicate tree
    double fable_w = 0.5;      // bbv: probability that the next tree is a replicate tree
    double fable_vprev = std::numeric_limits<double>::quiet_NaN();
    double fable_base = 0.0;   // bbv: running mean (rate = learning_rate) of the per-round gain
    bool fable_base_set = false;
    double fable_n[2] = {0.0, 0.0}; // bbv: per tree type, count / sum / sum of squares of the
    double fable_s[2] = {0.0, 0.0}; //      detrended validation gains
    double fable_ss[2] = {0.0, 0.0};
    double fable_lc = 1.0;      // sched=3: the learning-curve dose
    double fable_lc_ema = 0.0;  //          running mean of the per-round validation gain
    double fable_lc_peak = 0.0; //          its largest value so far
    bool fable_lc_set = false;
    double fable_sh0 = 0.0;  // v41 nfade=1: sum h of the first round (constant start)
    double fable_g2_0 = 0.0; // sched=4: mean g^2 of the first round
    double fable_r = 1.0;    //          mean g^2 now / that (the unexplained share)
    const double fable_u0 = (objective == Objective::Binary && sample_weight.empty() &&
                             params.grow_policy == GrowPolicy::Symmetric)
                                ? ws.sym.brd_u_ratio
                                : 0.0;
    const bool prof_sc_on = exp_prof::enabled();
    if (prof_sc_on) {
        exp_prof::global().reset();
    }
    const auto prof_sc_t0 = prof_sc_on ? std::chrono::steady_clock::now()
                                       : std::chrono::steady_clock::time_point{};

    for (int t = 0; t < params.n_estimators; ++t) {
        round_params.learning_rate = brd_stop.step_on() ? brd_stop.lr() : step.eta();
        const Params& rp =
            (step.active() || brd_units || brd_stop.step_on()) ? round_params : params;
        if (params.time_limit > 0.0 && t > 0) {
            const double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start_clock)
                    .count();
            if (elapsed >= params.time_limit) {
                break;
            }
        }

        compute_gradients(objective, scores, y, sample_weight, g.data(), h.data(), params.n_jobs);
        // MITER_EXP_FABLE (research hooks): this tree's split search reads one posterior replicate
        // of the data (serial draws keyed by (random_state, tree): the same at any thread count).
        // The first tree stays as is (RELAY RAW picks the fit's depth there). a = the dose in
        // [0, 1] of the Bayesian bootstrap weights w_i = 1 + a (e_i - 1), e_i ~ Exp(1).
        fable_type = 0;
        if (t == 0 && (exp_fable::cfg().nfade == 1 || exp_fable::cfg().nscale == 1) &&
            fable_u0 > 0.0) {
            double s0 = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                s0 += static_cast<double>(h[i]);
            }
            fable_sh0 = s0;
        }
        if (exp_fable::cfg().sched == 4 && fable_u0 > 0.0) {
            double s2 = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                s2 += static_cast<double>(g[i]) * static_cast<double>(g[i]);
            }
            s2 /= static_cast<double>(n);
            if (t == 0) {
                fable_g2_0 = s2;
            }
            fable_r = (fable_g2_0 > 0.0) ? std::clamp(s2 / fable_g2_0, 0.0, 1.0) : 0.0;
        }
        if (const auto& fb = exp_fable::cfg(); fb.any() && fable_u0 > 0.0 && t > 0) {
            CounterRng frng(params.random_state, static_cast<std::uint64_t>(t), 0U, 0U, 77U);
            // model-size decay of CatBoost's random_strength: sigmoid(ln n - t lr)
            // v41 nfade=1: the sample's information in unit rows (sup h = 1/4) instead of n.
            const double n_fade = (fb.nfade == 1) ? std::max(4.0 * fable_sh0, 1.0)
                                                  : static_cast<double>(n);
            double st = 1.0 / (1.0 + std::exp(static_cast<double>(t) * params.learning_rate -
                                              std::log(n_fade)));
            if (fb.nscale == 1) {
                // v41_critique nscale=1: fixed-horizon fade with n-vanishing Fisher amplitude.
                const double horizon_fade =
                    1.0 / (1.0 + std::exp(static_cast<double>(t) * params.learning_rate - 4.0));
                const double amp = 1.0 / std::sqrt(1.0 + fable_sh0 / 50.0);
                st = horizon_fade * amp;
            }
            if (exp_stat_hp::cfg().on) {
                st *= exp_stat_hp::cfg().noise;
            }
            const double qt = std::clamp(ws.sym.fable_q < 0.0 ? 1.0 : ws.sym.fable_q, 0.0, 1.0);
            fable_qbar = (fable_qbar < 0.0) ? qt
                                            : (1.0 - params.learning_rate) * fable_qbar +
                                                  params.learning_rate * qt;
            if (fb.sched == 1) {
                st = 1.0;
            } else if (fb.sched == 2) {
                st = fable_qbar;
            } else if (fb.sched == 3) {
                st = fable_lc;
            } else if (fb.sched == 4) {
                st = fable_r;
            }
            ws.sym.fable_sn = 0.0;
            double a = 0.0;
            if (fb.bbq) {
                a = 1.0 - fable_qbar; // evidence dose
            } else if (fb.bbt) {
                a = st;
            } else if (fb.bbtq) {
                a = st * (1.0 - fable_qbar);
            } else if (fb.bbv) {
                // held-out switch: this tree is a replicate tree with probability fable_w =
                // P(replicate trees lower the validation loss more per round than observed trees)
                a = (frng.next_uniform01() < fable_w) ? 1.0 : 0.0;
            } else if (fb.bbvt) {
                a = (frng.next_uniform01() < fable_w) ? st : 0.0;
            }
            if (a > 0.0) {
                fable_type = 1;
                for (std::size_t i = 0; i < n; ++i) {
                    const double w = 1.0 + a * (-std::log(frng.next_uniform01()) - 1.0);
                    g[i] = static_cast<float>(static_cast<double>(g[i]) * w);
                    h[i] = static_cast<float>(static_cast<double>(h[i]) * w);
                }
                ws.sym.brd_u_ratio = fable_u0 * (1.0 + a * a);
            } else if (fb.bb > 0) {
                for (std::size_t i = 0; i < n; ++i) {
                    double w = 0.0;
                    for (int k = 0; k < fb.bb; ++k) {
                        w -= std::log(frng.next_uniform01());
                    }
                    w /= static_cast<double>(fb.bb);
                    g[i] = static_cast<float>(static_cast<double>(g[i]) * w);
                    h[i] = static_cast<float>(static_cast<double>(h[i]) * w);
                }
                ws.sym.brd_u_ratio = fable_u0 * (1.0 + 1.0 / static_cast<double>(fb.bb));
            } else if (fb.gn > 0.0) {
                for (std::size_t i = 0; i < n; ++i) {
                    g[i] += static_cast<float>(fb.gn * frng.next_normal() *
                                               std::sqrt(std::max(static_cast<double>(h[i]), 0.0)));
                }
                ws.sym.brd_u_ratio = fable_u0 * (1.0 + fb.gn * fb.gn);
            } else if (fb.gnt > 0.0) {
                // CatBoost's random_strength in joint-draw form: every row's gradient gets
                // N(0, (st rms(g))^2), rms(g) = the current gradient size
                double sg2 = 0.0;
                double sh = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    sg2 += static_cast<double>(g[i]) * static_cast<double>(g[i]);
                    sh += static_cast<double>(h[i]);
                }
                const double sd = fb.gnt * st * std::sqrt(sg2 / static_cast<double>(n));
                if (fb.gnpart != 2) {
                    if (fb.gform == 1) { // v41: sd_i = gnt st |g_i|
                        for (std::size_t i = 0; i < n; ++i) {
                            const double gi = static_cast<double>(g[i]);
                            g[i] = static_cast<float>(gi + fb.gnt * st * std::fabs(gi) *
                                                               frng.next_normal());
                        }
                    } else if (fb.gform == 2) { // v41: sd_i = gnt st sqrt(h_i)
                        for (std::size_t i = 0; i < n; ++i) {
                            const double hi = std::max(static_cast<double>(h[i]), 0.0);
                            g[i] += static_cast<float>(fb.gnt * st * std::sqrt(hi) *
                                                       frng.next_normal());
                        }
                    } else {
                        for (std::size_t i = 0; i < n; ++i) {
                            g[i] += static_cast<float>(sd * frng.next_normal());
                        }
                    }
                }
                // The added variance in units of sum h: forms 0 and 1 add gnt^2 st^2 sum g^2 in
                // total, form 2 adds gnt^2 st^2 sum h.
                const double add = (fb.gform == 2)
                                       ? fb.gnt * fb.gnt * st * st
                                       : (sh > 0.0 ? sd * sd * static_cast<double>(n) / sh : 0.0);
                ws.sym.brd_u_ratio = (fb.gnpart == 1) ? fable_u0 : fable_u0 * (1.0 + add);
            } else if (fb.sn) {
                ws.sym.fable_sn = st;
                ws.sym.brd_u_ratio = fable_u0;
            } else {
                ws.sym.brd_u_ratio = fable_u0;
            }
        } else if (exp_v41::cfg().bn && fable_u0 > 0.0 && t > 0) {
            // v41 bn: Gemini's binnoise (reference port): g_i += sig_t sqrt(h_i) N(0, 1),
            // sig_t = min(2, sqrt(c0 ln(1 + p) / sum h)) exp(-t lr / tau); evidence scale x (1 + sig_t^2).
            double sh = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                sh += static_cast<double>(h[i]);
            }
            const auto& vc = exp_v41::cfg();
            const double p_in = static_cast<double>(std::max<std::size_t>(ds.n_input_features(), 1U));
            const double sig0 = std::min(2.0, std::sqrt(vc.bn_c * std::log1p(p_in) / std::max(sh, 1.0)));
            const double sig_t = sig0 * std::exp(-static_cast<double>(t) * params.learning_rate /
                                                 std::max(vc.bn_tau, 1e-6));
            if (sig_t >= 1e-3) {
                CounterRng frng(params.random_state, static_cast<std::uint64_t>(t), 0U, 0U, 77U);
                for (std::size_t i = 0; i < n; ++i) {
                    g[i] += static_cast<float>(sig_t * frng.next_normal() *
                                               std::sqrt(std::max(static_cast<double>(h[i]), 0.0)));
                }
                ws.sym.brd_u_ratio = fable_u0 * (1.0 + sig_t * sig_t);
            } else {
                ws.sym.brd_u_ratio = fable_u0;
            }
        }
        Tree tree;
        {
            exp_prof::ScopedTimer prof_g(exp_prof::global().grow_total_ns);
            tree = grow_tree(ds, g.data(), h.data(), rp, static_cast<std::size_t>(t), ws,
                             scores.data(), ctr_active ? &ctr_ctx : nullptr);
        }
        if (prof_sc_on) {
            exp_prof::global().n_trees.fetch_add(1U, std::memory_order_relaxed);
        }
        const double round_sig = step_stats ? ws.sym.step_sig : 0.0;
        const double round_tot = step_stats ? ws.sym.step_tot : 0.0;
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

        if (!has_valid && step.wants_stats()) {
            step.after_round(model.trees.size(), round_sig, round_tot,
                             std::numeric_limits<double>::quiet_NaN());
        }
        if (brd_stop.on() && brd_stop.after_round(ws.sym.brd_dev, ws.sym.brd_q)) {
            break;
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
                ctr_active ? &ws.feature_to_cat_idx : nullptr,
                valid_ds->n_fine_cols > 0U ? valid_ds->fine_codes_col_major.data() : nullptr,
                valid_ds->n_fine_cols);
            const double vloss =
                compute_loss(objective, valid_scores, y_valid, valid_sample_weight, params.n_jobs);
            if (exp_fable::cfg().sched == 3) {
                // learning-curve dose: running mean of the per-round validation gain / its peak
                if (std::isfinite(fable_vprev)) {
                    const double gain = fable_vprev - vloss;
                    fable_lc_ema = fable_lc_set ? (1.0 - params.learning_rate) * fable_lc_ema +
                                                      params.learning_rate * gain
                                                : gain;
                    fable_lc_set = true;
                    fable_lc_peak = std::max(fable_lc_peak, fable_lc_ema);
                    fable_lc = (fable_lc_peak > 0.0)
                                   ? std::clamp(fable_lc_ema / fable_lc_peak, 0.0, 1.0)
                                   : 0.0;
                }
                fable_vprev = vloss;
            } else if (exp_fable::cfg().bbv || exp_fable::cfg().bbvt) {
                // detrended per-round validation gain by tree type; Welch z -> fable_w
                if (std::isfinite(fable_vprev) && t > 0) {
                    const double gain = fable_vprev - vloss;
                    if (fable_base_set) {
                        const double d = gain - fable_base;
                        fable_n[fable_type] += 1.0;
                        fable_s[fable_type] += d;
                        fable_ss[fable_type] += d * d;
                    }
                    fable_base = fable_base_set ? (1.0 - params.learning_rate) * fable_base +
                                                      params.learning_rate * gain
                                                : gain;
                    fable_base_set = true;
                    if (fable_n[0] >= 2.0 && fable_n[1] >= 2.0) {
                        const double m0 = fable_s[0] / fable_n[0];
                        const double m1 = fable_s[1] / fable_n[1];
                        const double v0 = std::max(fable_ss[0] / fable_n[0] - m0 * m0, 0.0);
                        const double v1 = std::max(fable_ss[1] / fable_n[1] - m1 * m1, 0.0);
                        const double se = std::sqrt(v0 / fable_n[0] + v1 / fable_n[1]);
                        fable_w = (se > 0.0) ? 0.5 * std::erfc(-((m1 - m0) / se) / std::sqrt(2.0))
                                             : 0.5;
                    }
                }
                fable_vprev = vloss;
            }
            result.valid_loss.push_back(vloss);
            if (step.wants_stats()) {
                step.after_round(model.trees.size(), round_sig, round_tot, vloss);
            }
            if (pick_auc) {
                double auc = std::numeric_limits<double>::quiet_NaN();
                if (auc_pick.is_eval_round(model.trees.size())) {
                    auc = exp_step::weighted_auc(valid_scores.data(), valid_ds->n_rows, y_valid,
                                                 valid_sample_weight, auc_buf);
                    auc_pick.add(model.trees.size(), auc);
                }
                result.valid_auc.push_back(auc);
            }

            if (pick_mcs) {
                const bool better = vloss < best_val - 1e-12;
                if (better || mcs.due(model.trees.size())) {
                    exp_step::row_losses(objective, valid_scores.data(), valid_ds->n_rows, 0U,
                                         y_valid, mcs_loss, pz_scale);
                    if (better) {
                        mcs.set_best(model.trees.size(), mcs_loss);
                    }
                    if (mcs.due(model.trees.size())) {
                        mcs.add(model.trees.size(), mcs_loss);
                    }
                }
            }
            if (vloss < best_val - 1e-12) {
                best_val = vloss;
                best_iter = model.trees.size();
                since_best = 0;
            } else {
                ++since_best;
                const int base_pat = early_stopping_patience(params, best_iter);
                const int eff_pat = (step.mode() == exp_step::StepMode::Snr2 && step.eta() > 0.0)
                                        ? std::max(10, static_cast<int>(std::round(
                                                           static_cast<double>(base_pat) *
                                                           std::clamp(params.learning_rate /
                                                                          step.eta(),
                                                                      0.5, 2.0))))
                                        : base_pat;
                if (params.early_stopping_rounds > 0 && since_best >= eff_pat) {
                    break;
                }
            }
            if (pz_track && pz0_checkpoint(
                                params, es_pz0, model.trees.size(), best_iter, pw,
                                [&](std::vector<float>& out) {
                                    exp_step::row_losses(objective, valid_scores.data(),
                                                         valid_ds->n_rows, 0U, y_valid, out,
                                                         pz_scale);
                                },
                                pw_loss)) {
                break;
            }
        }
    }

    if (pz_track && model.trees.size() == static_cast<std::size_t>(params.n_estimators)) {
        exp_step::row_losses(objective, valid_scores.data(), valid_ds->n_rows, 0U, y_valid, pw_loss,
                             pz_scale);
        pz0_limit(params, model.trees.size(), best_iter, pw, pw_loss, result);
    }
    if (step.active()) {
        result.step_lr = step.history();
    }

    if (has_valid && params.early_stopping_rounds > 0 && best_iter > 0U) {
        std::size_t keep = best_iter;
        result.best_iteration_metric = objective == Objective::Regression ? "l2" : "logloss";
        if (pick_auc && auc_pick.best_round() > 0U) {
            keep = auc_pick.best_round();
            result.best_iteration_metric = "auc";
        }
        if (pick_mcs && mcs.pick(model.trees.size()) > 0U) {
            keep = mcs.pick(model.trees.size());
            result.best_iteration_metric = "mcs";
        }
        model.best_iteration = keep;
        model.trees.resize(keep);
    } else {
        model.best_iteration = model.trees.size();
    }
    // Tables no kept tree uses (cut rounds; a CTR level H3 rejected) are dropped in every fit
    // (outside audit 2026-12-07, Bug 4: they stayed in fits without early stopping).
    prune_unused_ctr_tables(model);

    store_oblique_raw_moments(ds, ws, model);
    result.raw_depth = ws.sym.raw_depth;
    result.raw_info = ws.sym.raw_log;
    if (prof_sc_on) {
        exp_prof::global().total_ns.store(
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - prof_sc_t0)
                                           .count()),
            std::memory_order_relaxed);
        exp_prof::global().report(objective == Objective::Binary ? "bin" : "reg");
    }
    if (ds.has_keys()) {
        // fit(groups=) / fit(time=): which nulls used the projected (keyed) draws.
        const std::size_t units = ds.has_groups() ? ds.n_groups() : ds.n_eras();
        const bool support = exp_keyed::keyed_active(ds.has_groups() ? exp_keyed::KeyKind::kGroup
                                                                     : exp_keyed::KeyKind::kTime,
                                                     units, ds.n_rows());
        const bool iid = exp_keyed::null_mode_from_env() == exp_keyed::NullMode::kIid;
        char buf[256];
        (void)std::snprintf(buf, sizeof buf,
                            "kind=%s units=%zu support=%d mode=%s raw_levels=%zu raw_draws=%zu "
                            "wy_cals=%zu wy_draws=%zu block=%zu",
                            ds.has_groups() ? "group" : "time", units, support ? 1 : 0,
                            iid ? "iid" : "auto", ws.sym.keyed_raw_levels, ws.sym.keyed_raw_draws,
                            ws.sym.keyed_wy_cals, ws.sym.keyed_wy_draws, ws.sym.keyed_block);
        result.keyed_info = buf;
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
