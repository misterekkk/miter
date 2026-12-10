#pragma once

// Research switches of the booster loop (off by default; exp/step):
//   MITER_EXP_ES=pz0   paired-window early stop + "still improving at the round limit" signal.
//   MITER_EXP_STEP=... adaptive model step size (the learning rate of each round).
//   MITER_EXP_STEP_LOG=path  diagnostic: one line per round (round, step, signal, total, val loss).
//   MITER_EXP_ESPICK=auc  binary objective: keep the round with the best validation AUC (the stop
//                      rule stays on the log-loss; exp/aucpick).
// Unset (or "0") leaves every fit bit-identical to a build without them.

#include <miter/model.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/det_math.hpp"

namespace miter::exp_step {

/// MITER_EXP_ES: false = off (unset, "" or "0"), true = "pz0".
inline bool es_pz0_from_env() {
    const char* v = std::getenv("MITER_EXP_ES"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return false;
    }
    if (std::string(v) == "pz0") {
        return true;
    }
    throw std::invalid_argument("MITER_EXP_ES: expected 0 or pz0, got " + std::string(v));
}

/// MITER_EXP_ESPICK: false = off (unset, "" or "0"), true = "auc".
inline bool es_pick_auc_from_env() {
    const char* v = std::getenv("MITER_EXP_ESPICK"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return false;
    }
    if (std::string(v) == "auc") {
        return true;
    }
    throw std::invalid_argument("MITER_EXP_ESPICK: expected 0 or auc, got " + std::string(v));
}

/// Exact (weighted) ROC AUC of scores against binary labels y (> 0.5 = positive): the weighted
/// Mann-Whitney statistic, tied scores counting one half. Rows sorted by (score, row index), so the
/// sums run in one fixed order: the result depends on the data only (not on threads). NaN when a
/// class has no weight or a score is not finite. buf: scratch, reused between calls.
inline double weighted_auc(const double* scores, std::size_t n, std::span<const double> y,
                           std::span<const double> w,
                           std::vector<std::pair<double, std::uint32_t>>& buf) {
    buf.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(scores[i])) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        buf[i] = {scores[i], static_cast<std::uint32_t>(i)};
    }
    std::sort(buf.begin(), buf.end());
    const bool has_w = !w.empty();
    double num = 0.0;
    double w_pos = 0.0;
    double w_neg = 0.0;
    std::size_t i = 0;
    while (i < n) {
        const double s = buf[i].first;
        double g_pos = 0.0;
        double g_neg = 0.0;
        for (; i < n && buf[i].first == s; ++i) {
            const std::uint32_t r = buf[i].second;
            const double wi = has_w ? w[r] : 1.0;
            if (y[r] > 0.5) {
                g_pos += wi;
            } else {
                g_neg += wi;
            }
        }
        num += g_pos * (w_neg + 0.5 * g_neg); // positives above every earlier negative
        w_pos += g_pos;
        w_neg += g_neg;
    }
    if (!(w_pos > 0.0) || !(w_neg > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return num / (w_pos * w_neg);
}

/// MITER_EXP_ESPICK=auc: the round with the best validation AUC so far. The AUC costs a sort of the
/// validation rows, so it is computed every `stride` rounds: stride = ceil(n_val / kRowsPerRound)
/// (every round up to 16384 validation rows, every 2nd up to 32768, ...), fixed by n_val alone, so
/// the schedule is deterministic. Ties keep the earlier round (an AUC must beat the best by 1e-12).
class AucPick {
public:
    static constexpr std::size_t kRowsPerRound = 16384U;

    explicit AucPick(std::size_t n_val)
        : stride_(std::max<std::size_t>(1U, (n_val + kRowsPerRound - 1U) / kRowsPerRound)) {}

    [[nodiscard]] std::size_t stride() const { return stride_; }
    [[nodiscard]] bool is_eval_round(std::size_t round) const { return round % stride_ == 0U; }

    /// Round r (1-based) with validation AUC a (NaN: undefined, ignored).
    void add(std::size_t round, double a) {
        if (std::isfinite(a) && (best_round_ == 0U || a > best_ + 1e-12)) {
            best_ = a;
            best_round_ = round;
        }
    }

    /// 0 when no round had a defined AUC (single-class validation): keep the log-loss pick.
    [[nodiscard]] std::size_t best_round() const { return best_round_; }
    [[nodiscard]] double best_auc() const { return best_; }

private:
    std::size_t stride_;
    std::size_t best_round_ = 0U;
    double best_ = -std::numeric_limits<double>::infinity();
};

/// Off; Snr: the per-round rule of StepController; Refit: no per-round change, the Python estimator
/// refits once at twice the learning rate when the fit was still improving at the round limit.
enum class StepMode : int { Off = 0, Snr = 1, Refit = 2 };

/// MITER_EXP_STEP: Off (unset, "" or "0"), "snr" or "refit".
inline StepMode step_mode_from_env() {
    const char* v = std::getenv("MITER_EXP_STEP"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return StepMode::Off;
    }
    if (std::string(v) == "snr") {
        return StepMode::Snr;
    }
    if (std::string(v) == "refit") {
        return StepMode::Refit;
    }
    throw std::invalid_argument("MITER_EXP_STEP: expected 0, snr or refit, got " + std::string(v));
}

/// Per-row loss of the validation rows (the terms whose weighted mean is compute_loss /
/// compute_multiclass_loss), as float. scores: n values (regression, binary) or class-major K x n.
/// reg_scale: a power of two multiplying the squared errors so they fit float32 (1 = as is).
inline void row_losses(Objective obj, const double* scores, std::size_t n, std::uint32_t n_classes,
                       std::span<const double> y, std::vector<float>& out, double reg_scale = 1.0) {
    out.resize(n);
    if (obj == Objective::Regression) {
        for (std::size_t i = 0; i < n; ++i) {
            const double d = scores[i] - y[i];
            out[i] = static_cast<float>(d * d * reg_scale);
        }
    } else if (obj == Objective::Binary) {
        for (std::size_t i = 0; i < n; ++i) {
            const double z = scores[i];
            const double max_z = (z > 0.0) ? z : 0.0;
            const double abs_z = (z >= 0.0) ? z : -z;
            out[i] = static_cast<float>(max_z - y[i] * z + detm::log1p_det(detm::exp_det(-abs_z)));
        }
    } else {
        const auto K = static_cast<std::size_t>(n_classes);
        for (std::size_t i = 0; i < n; ++i) {
            double max_z = scores[i];
            for (std::size_t k = 1U; k < K; ++k) {
                max_z = std::max(max_z, scores[k * n + i]);
            }
            double sum_exp = 0.0;
            for (std::size_t k = 0U; k < K; ++k) {
                sum_exp += detm::exp_det(scores[k * n + i] - max_z);
            }
            const auto yi = static_cast<std::size_t>(y[i]);
            out[i] = static_cast<float>(max_z + detm::log_det(sum_exp) - scores[yi * n + i]);
        }
    }
}

/// MITER_EXP_ES=pz0: per-row validation losses at checkpoint rounds in a bounded buffer, and the
/// paired z of the per-row improvement between a checkpoint and now,
///   d_i = L_i(checkpoint) - L_i(now),  z = mean(d) / (sd(d) / sqrt(n))  (weighted: n_eff).
/// The stop "z <= 0 over the patience window" is "the validation loss is not lower than it was
/// one patience ago" (sign of the mean); z itself is the "still improving at the limit" signal.
/// Checkpoints every `spacing` rounds (10 at first); at most kMax kept: when full, the spacing
/// doubles and every other checkpoint goes; checkpoints older than any future window are dropped.
class PairedWindow {
public:
    static constexpr std::size_t kMax = 32U;

    struct Checkpoint {
        std::size_t round;
        std::vector<float> loss;
    };

    void init(std::span<const double> weights) { w_ = weights; }

    [[nodiscard]] bool is_checkpoint(std::size_t round) const { return round % spacing_ == 0U; }

    void add(std::size_t round, const std::vector<float>& loss) {
        buf_.push_back(Checkpoint{round, loss});
        if (buf_.size() > kMax) {
            spacing_ *= 2U;
            std::deque<Checkpoint> kept;
            for (Checkpoint& c : buf_) {
                if (c.round % spacing_ == 0U || &c == &buf_.back()) {
                    kept.push_back(std::move(c));
                }
            }
            buf_ = std::move(kept);
        }
    }

    /// Drops checkpoints no future window can use: keeps the latest one at or before `oldest`.
    void drop_before(std::size_t oldest) {
        while (buf_.size() >= 2U && buf_[1].round <= oldest) {
            buf_.pop_front();
        }
    }

    /// The latest checkpoint with round <= r, or nullptr.
    [[nodiscard]] const Checkpoint* at_or_before(std::size_t r) const {
        const Checkpoint* best = nullptr;
        for (const Checkpoint& c : buf_) {
            if (c.round <= r) {
                best = &c;
            } else {
                break;
            }
        }
        return best;
    }

    /// Paired z of before - now (> 0: improvement). +inf when every row improved by the same
    /// amount (> 0), 0 when no row changed. NaN (no evidence either way: never a stop) with fewer
    /// than 2 rows or no positive weight; it was 0, which stopped a 1-row validation set at the
    /// first checkpoint while its loss still fell (outside audit 2026-12-07, Bug 6).
    [[nodiscard]] double z(const std::vector<float>& before, const std::vector<float>& now) const {
        const std::size_t n = now.size();
        if (n < 2U) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const bool has_w = !w_.empty();
        double sw = 0.0;
        double sw2 = 0.0;
        double sd = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double w = has_w ? w_[i] : 1.0;
            const double d = static_cast<double>(before[i]) - static_cast<double>(now[i]);
            sw += w;
            sw2 += w * w;
            sd += w * d;
        }
        if (!(sw > 0.0)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double mean = sd / sw;
        double ss = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double w = has_w ? w_[i] : 1.0;
            const double e = static_cast<double>(before[i]) - static_cast<double>(now[i]) - mean;
            ss += w * e * e;
        }
        const double n_eff = sw * sw / sw2;
        const double var = ss / sw * n_eff / std::max(n_eff - 1.0, 1.0);
        if (!(var > 0.0)) {
            return mean > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
        }
        return mean / std::sqrt(var / n_eff);
    }

private:
    std::size_t spacing_ = 10U;
    std::deque<Checkpoint> buf_;
    std::span<const double> w_;
};

/// One-sided 2.5 % normal quantile: the "still significantly improving at the round limit" bar.
inline constexpr double kLimitZ = 1.959963984540054;

/// MITER_EXP_STEP: the learning rate of each round. See StepController::after_round.
class StepController {
public:
    StepController(StepMode mode, double base_lr, const char* log_path)
        : mode_(mode), base_(base_lr), eta_(base_lr) {
        if (log_path != nullptr && *log_path != '\0') {
            log_ = std::fopen(log_path, "a"); // NOLINT(cppcoreguidelines-owning-memory)
        }
    }
    StepController(const StepController&) = delete;
    StepController& operator=(const StepController&) = delete;
    ~StepController() {
        if (log_ != nullptr) {
            std::fclose(log_); // NOLINT(cppcoreguidelines-owning-memory)
        }
    }

    /// Whether the trees must report their signal / total scores.
    [[nodiscard]] bool wants_stats() const { return mode_ == StepMode::Snr || log_ != nullptr; }
    [[nodiscard]] bool active() const { return mode_ == StepMode::Snr; }
    [[nodiscard]] double eta() const { return eta_; }
    [[nodiscard]] const std::vector<double>& history() const { return hist_; }

    /// After round t (1-based) with the round's signal / total scores (summed over its trees).
    void after_round(std::size_t t, double sig, double tot, double vloss) {
        if (log_ != nullptr) {
            std::fprintf(log_, "%zu %.6g %.9g %.9g %.9g\n", t, eta_, sig, tot, vloss);
        }
        if (mode_ != StepMode::Snr) {
            return;
        }
        hist_.push_back(eta_);
        update(sig, tot);
    }

private:
    void update(double sig, double tot);

    StepMode mode_;
    double base_;
    double eta_;
    std::FILE* log_ = nullptr;
    std::vector<double> hist_;
    double blk_sig_ = 0.0;
    double blk_tot_ = 0.0;
    std::size_t blk_n_ = 0U;
};

inline void StepController::update(double sig, double tot) {
    // STEP=snr. A tree with Newton leaves -G/(H+lambda) moved by eta changes the expected *test*
    // loss by about -eta S + eta^2 T / 2 (S = sum (G^2 - Q)/(H+lambda): the debiased, i.e. signal,
    // gain; T = sum G^2/(H+lambda): the plain gain, signal plus noise). So the step helps iff
    // c = S / T > eta / 2 (AMENDMENT_4's (w/s)^2 > eta/(2-eta) at model level) and the one-step
    // optimum is eta = c. Blocks of ceil(1/eta) rounds (the memory of boosting with step eta), c as
    // a ratio of the block's sums: halve eta when c <= eta / 2 (this step no longer pays for its
    // noise: SASA's "stationary" with the step condition in place of Yaida's relation); double it
    // when c > eta (the doubled step would still pay: S - eta T > 0). eta stays in
    // [base / 16, 2 base].
    blk_sig_ += sig;
    blk_tot_ += tot;
    ++blk_n_;
    if (static_cast<double>(blk_n_) < std::ceil(1.0 / eta_)) {
        return;
    }
    if (blk_tot_ > 0.0) {
        const double c = blk_sig_ / blk_tot_;
        if (c > eta_ && eta_ * 2.0 <= base_ * 2.0 * (1.0 + 1e-12)) {
            eta_ *= 2.0;
        } else if (c <= 0.5 * eta_ && eta_ * 0.5 >= base_ / 16.0 * (1.0 - 1e-12)) {
            eta_ *= 0.5;
        }
    }
    blk_sig_ = 0.0;
    blk_tot_ = 0.0;
    blk_n_ = 0U;
}

} // namespace miter::exp_step
