#pragma once

// Research switches of the booster loop (off by default; exp/step):
//   MITER_EXP_ES=pz0   paired-window early stop + "still improving at the round limit" signal.
//   MITER_EXP_STEP=... adaptive model step size (the learning rate of each round).
//   MITER_EXP_LADDER_TOP=m  STEP=ladder's first step, m x learning_rate (power of 2, default 8).
//   MITER_EXP_PROBE=k  the tail of the early-stopping patience window is searched at k x the
//                      step (class Probe). "zk": a probe without a new best stops the fit only
//                      when its end is significantly worse than the best round (paired z).
//                      "ek": two-scale probe (k x, then k/2 x) with a two-sided (equivalence)
//                      decision.
//   MITER_EXP_ACCEL=...  step acceleration within one fit, patience in travel (class Accel):
//                      "win:A:B" the step is 2x while the travel is in [A, B) (oracle windows),
//                      "sig" the step is 2x for the next block when the honest look-ahead along
//                      the last block's direction is significantly better (paired z on the
//                      validation rows), else the base step.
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
/// refits once at twice the learning rate when the fit was still improving at the round limit;
/// Ladder: the descending warm-started step ladder of class Ladder.
enum class StepMode : int { Off = 0, Snr = 1, Refit = 2, Ladder = 3 };

/// MITER_EXP_STEP: Off (unset, "" or "0"), "snr", "refit" or "ladder".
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
    if (std::string(v) == "ladder") {
        return StepMode::Ladder;
    }
    throw std::invalid_argument("MITER_EXP_STEP: expected 0, snr, refit or ladder, got " +
                                std::string(v));
}

/// A whole decimal integer (optional sign, nothing after it), else `bad`.
inline long parse_int_or(const char* v, long bad) {
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    return (end == v || *end != '\0') ? bad : x;
}

/// MITER_EXP_LADDER_TOP: the ladder's first step as a multiple of the learning rate (1, 2, 4, 8,
/// 16, ...; default 8).
inline int ladder_top_from_env() {
    const char* v = std::getenv("MITER_EXP_LADDER_TOP"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0') {
        return 8;
    }
    const long m = parse_int_or(v, 0);
    if (m < 1 || m > 1024 || (m & (m - 1)) != 0) {
        throw std::invalid_argument(
            "MITER_EXP_LADDER_TOP: expected a power of 2 in [1, 1024], got " + std::string(v));
    }
    return static_cast<int>(m);
}

/// MITER_EXP_STEP=ladder: a descending, warm-started step ladder within one fit.
///
/// Rungs eta = base * 2^j from base * top down to base. Progress is counted in travel,
/// tau = sum_t eta_t / base ("effective rounds" at the base step: the regulariser of boosting is
/// the travel, Zhang & Yu 2005, Raskutti et al. 2014), and so is the patience: the early-stopping
/// condition "travel since the best round >= patience(travel at the best round)" (today's adaptive
/// patience, in effective rounds). At an upper rung that condition does not stop the fit: the model
/// rolls back to the best round (its trees, training and validation scores; the caller keeps a
/// snapshot at each new best) and the step halves. The validation plateau is an honest test (no
/// split-selection optimism) of "a step of this size no longer pays"; the rollback makes a rung
/// that went wrong cost CPU only. At the base rung (one round = one effective round) the condition
/// is today's stop rule exactly, and the model is cut at the best round as today.
class Ladder {
public:
    Ladder(bool on, double base_lr, int top)
        : on_(on), base_(base_lr), eta_(on ? base_lr * static_cast<double>(top) : base_lr) {}

    [[nodiscard]] bool on() const { return on_; }
    [[nodiscard]] double eta() const { return eta_; }
    /// Exact: the rungs are base * 2^j, so the halvings land on base bit for bit.
    [[nodiscard]] bool at_base() const { return !on_ || eta_ <= base_; }

    /// After a round trained at eta(); `improved`: a new best validation loss.
    void after_round(bool improved) {
        tau_ += eta_ / base_;
        lr_.push_back(eta_);
        if (improved) {
            tau_best_ = tau_;
        }
    }
    /// Travel since the best round, in effective rounds.
    [[nodiscard]] double since_best() const { return tau_ - tau_best_; }
    /// Travel at the best round, in effective rounds (integer-valued: sums of powers of 2).
    [[nodiscard]] std::size_t best_effective() const {
        return static_cast<std::size_t>(std::llround(tau_best_));
    }
    /// Back to the best round (rounds_kept of them) at half the step.
    void rollback_and_halve(std::size_t rounds_kept) {
        tau_ = tau_best_;
        lr_.resize(rounds_kept);
        eta_ *= 0.5;
        ++halvings_;
    }
    [[nodiscard]] const std::vector<double>& lr() const { return lr_; }
    [[nodiscard]] std::size_t halvings() const { return halvings_; }

private:
    bool on_;
    double base_;
    double eta_;
    double tau_ = 0.0;
    double tau_best_ = 0.0;
    std::size_t halvings_ = 0U;
    std::vector<double> lr_;
};

/// MITER_EXP_PROBE: 0 = off (unset, "" or "0"), else the probe's step multiple k (an integer >= 2),
/// written "k", "zk" (see probe_z_from_env) or "ek" (k even, >= 4; see probe_e_from_env).
inline int probe_from_env() {
    const char* v = std::getenv("MITER_EXP_PROBE"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return 0;
    }
    const bool e = *v == 'e';
    const long k = parse_int_or((*v == 'z' || e) ? v + 1 : v, 0);
    if (k < 2 || k > 64 || (e && (k < 4 || k % 2 != 0))) {
        throw std::invalid_argument(
            "MITER_EXP_PROBE: expected 0, k, zk (k in [2, 64]) or ek (k even in [4, 64]), got " +
            std::string(v));
    }
    return static_cast<int>(k);
}

/// MITER_EXP_PROBE=zk: a probe that finds no new best stops the fit only when the validation loss
/// at its end is significantly worse than at the best round (paired per-row z <= -kLimitZ);
/// otherwise it is inconclusive and handled like a probe that found one (roll back, go on).
inline bool probe_z_from_env() {
    const char* v = std::getenv("MITER_EXP_PROBE"); // NOLINT(concurrency-mt-unsafe)
    return v != nullptr && *v == 'z';
}

/// MITER_EXP_PROBE=ek: two-scale probe with a two-sided decision (class Probe, e mode). Stage 1 is
/// the k x probe; along a stage the path's lowest validation loss (round t*) is kept. With
/// d_i = loss_best_i - loss_t*_i (paired per row), mean m and standard error se, and delta = the
/// standard error of the validation loss at the best round (one-SE rule): equivalent
/// (m + z se < delta) -> stop; significantly better (m - z se > 0; also checked at every new best
/// during a stage) -> roll back and go on; else inconclusive: stage 1 -> stage 2, the k/2 x probe
/// from the same snapshot for as many rounds; stage 2 -> roll back if it saw a new best, else stop.
inline bool probe_e_from_env() {
    const char* v = std::getenv("MITER_EXP_PROBE"); // NOLINT(concurrency-mt-unsafe)
    return v != nullptr && *v == 'e';
}

/// MITER_EXP_PROBE=k: a cheaper search of the early-stopping patience window.
///
/// Today's stop waits P rounds (the adaptive patience of the best round) for a new validation best;
/// most of the rounds a fit trains on small data are this wait. With the probe, the first ceil(P/k)
/// rounds of the window run as today; then the remaining travel of the window, P - s rounds' worth
/// of steps, is searched at k times the step in ceil((P - s)/k) rounds from a snapshot of the
/// training and validation scores. A new best during the probe means there is improvement ahead:
/// the fit rolls back to the snapshot and continues at its own step exactly as today (no second
/// probe before a new best). No new best: the fit stops and is cut at the best round, the model
/// today's rule keeps whenever it, too, finds no new best in the window. The probe is a coarse but
/// honest (validation) look-ahead; its only failure is to miss a late, shallow improvement that the
/// small step would have found.
class Probe {
public:
    explicit Probe(int k, bool z = false, bool e = false) : k_(k), z_(z), e_(e) {}

    [[nodiscard]] bool on() const { return k_ > 0; }
    [[nodiscard]] bool active() const { return active_; }
    [[nodiscard]] double multiple() const { return static_cast<double>(stage2_ ? k_ / 2 : k_); }
    /// MITER_EXP_PROBE=zk: the stop needs a significant paired z (the caller keeps the best
    /// round's validation scores).
    [[nodiscard]] bool z_mode() const { return on() && z_; }
    /// MITER_EXP_PROBE=ek: two-scale, two-sided (the caller keeps the best round's and the path
    /// minimum's validation scores).
    [[nodiscard]] bool e_mode() const { return on() && e_; }
    [[nodiscard]] bool keeps_best() const { return on() && (z_ || e_); }
    [[nodiscard]] bool stage2() const { return stage2_; }
    /// e mode: true when vloss is the stage's lowest so far (the caller keeps its scores).
    [[nodiscard]] bool path_low(double vloss) {
        if (vloss < path_min_) {
            path_min_ = vloss;
            return true;
        }
        return false;
    }
    void saw_new_best() { saw_ = true; }
    [[nodiscard]] bool saw() const { return saw_; }
    /// e mode: stage 1 was inconclusive; the caller restores the snapshot, stage 2 runs at k/2 x.
    void start_stage2() {
        stage2_ = true;
        left_ = stage_len_;
        path_min_ = std::numeric_limits<double>::infinity();
        saw_ = false;
        ++inconclusive_;
    }

    /// After a normal round with no new best, s rounds since the best, patience p.
    [[nodiscard]] bool should_start(int s, int p) const {
        return on() && !active_ && !used_ && s < p && s >= (p + k_ - 1) / k_;
    }
    /// Starts a probe with `rounds_now` rounds in the model.
    void start(std::size_t rounds_now, int s, int p) {
        active_ = true;
        start_rounds_ = rounds_now;
        saved_since_ = s;
        left_ = (p - s + k_ - 1) / k_;
        stage_len_ = left_;
        stage2_ = false;
        path_min_ = std::numeric_limits<double>::infinity();
        saw_ = false;
        ++probes_;
    }
    /// After a probe round without a new best: true when the probe is used up (stop).
    [[nodiscard]] bool tick() { return --left_ <= 0; }
    /// The probe found a new best: the caller rolls back to start_rounds().
    void found() {
        active_ = false;
        stage2_ = false;
        used_ = true;
        ++found_;
    }
    /// z mode: the probe found no new best, but its end is not significantly worse than the best
    /// round; the caller rolls back to start_rounds() as for found().
    void inconclusive() {
        active_ = false;
        stage2_ = false;
        used_ = true;
        ++inconclusive_;
    }
    /// A new best at the fit's own step: probing is allowed again.
    void new_best() { used_ = false; }

    [[nodiscard]] std::size_t start_rounds() const { return start_rounds_; }
    [[nodiscard]] int saved_since() const { return saved_since_; }
    [[nodiscard]] std::size_t probes() const { return probes_; }
    [[nodiscard]] std::size_t found_count() const { return found_; }
    [[nodiscard]] std::size_t inconclusive_count() const { return inconclusive_; }

private:
    int k_;
    bool z_;
    bool e_;
    bool active_ = false;
    bool stage2_ = false;
    bool saw_ = false;
    int stage_len_ = 0;
    double path_min_ = std::numeric_limits<double>::infinity();
    bool used_ = false;
    std::size_t start_rounds_ = 0U;
    int saved_since_ = 0;
    int left_ = 0;
    std::size_t probes_ = 0U;
    std::size_t found_ = 0U;
    std::size_t inconclusive_ = 0U;
};

/// Per-row loss of the validation rows (the terms whose weighted mean is compute_loss /
/// compute_multiclass_loss), as float. scores: n values (regression, binary) or class-major K x n.
inline void row_losses(Objective obj, const double* scores, std::size_t n, std::uint32_t n_classes,
                       std::span<const double> y, std::vector<float>& out) {
    out.resize(n);
    if (obj == Objective::Regression) {
        for (std::size_t i = 0; i < n; ++i) {
            const double d = scores[i] - y[i];
            out[i] = static_cast<float>(d * d);
        }
    } else if (obj == Objective::Binary) {
        for (std::size_t i = 0; i < n; ++i) {
            const double z = scores[i];
            const double max_z = (z > 0.0) ? z : 0.0;
            const double abs_z = (z >= 0.0) ? z : -z;
            out[i] = static_cast<float>(max_z - y[i] * z + std::log1p(std::exp(-abs_z)));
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
                sum_exp += std::exp(scores[k * n + i] - max_z);
            }
            const auto yi = static_cast<std::size_t>(y[i]);
            out[i] = static_cast<float>(max_z + std::log(sum_exp) - scores[yi * n + i]);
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

    struct MeanSe {
        double mean;
        double se;
    };
    /// Weighted mean of before - now and its standard error (the same estimator as z). With
    /// now = nullptr: the mean of `before` and its standard error.
    [[nodiscard]] MeanSe mean_se(const std::vector<float>& before,
                                 const std::vector<float>* now) const {
        const std::size_t n = before.size();
        const bool has_w = !w_.empty();
        auto d = [&](std::size_t i) {
            return static_cast<double>(before[i]) -
                   (now != nullptr ? static_cast<double>((*now)[i]) : 0.0);
        };
        double sw = 0.0;
        double sw2 = 0.0;
        double sd = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double w = has_w ? w_[i] : 1.0;
            sw += w;
            sw2 += w * w;
            sd += w * d(i);
        }
        if (n < 2U || !(sw > 0.0)) {
            return {0.0, 0.0};
        }
        const double mean = sd / sw;
        double ss = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double w = has_w ? w_[i] : 1.0;
            const double e = d(i) - mean;
            ss += w * e * e;
        }
        const double n_eff = sw * sw / sw2;
        const double var = ss / sw * n_eff / std::max(n_eff - 1.0, 1.0);
        return {mean, var > 0.0 ? std::sqrt(var / n_eff) : 0.0};
    }

    /// Paired z of before - now (> 0: improvement). +inf when every row improved by the same
    /// amount (> 0), 0 when no row changed.
    [[nodiscard]] double z(const std::vector<float>& before, const std::vector<float>& now) const {
        const std::size_t n = now.size();
        if (n < 2U) {
            return 0.0;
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
            return 0.0;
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

/// MITER_EXP_ACCEL: 0 = off (unset, "" or "0"), 1 = "win:A:B", 2 = "sig".
struct AccelSpec {
    int mode = 0;
    std::size_t a = 0U; ///< win: first travel at 2x (a multiple of Accel::kBlock)
    std::size_t b = 0U; ///< win: first travel back at 1x (a multiple of Accel::kBlock)
};

inline AccelSpec accel_from_env() {
    const char* v = std::getenv("MITER_EXP_ACCEL"); // NOLINT(concurrency-mt-unsafe)
    AccelSpec s;
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return s;
    }
    const std::string str(v);
    if (str == "sig") {
        s.mode = 2;
        return s;
    }
    const auto bad = [&]() {
        return std::invalid_argument(
            "MITER_EXP_ACCEL: expected 0, sig or win:A:B (0 <= A <= B travel rounds, multiples "
            "of 10), got " +
            str);
    };
    if (str.rfind("win:", 0) != 0U) {
        throw bad();
    }
    const std::size_t colon = str.find(':', 4U);
    if (colon == std::string::npos) {
        throw bad();
    }
    const long a = parse_int_or(str.substr(4U, colon - 4U).c_str(), -1);
    const long b = parse_int_or(str.substr(colon + 1U).c_str(), -1);
    if (a < 0 || b < a || a % 10 != 0 || b % 10 != 0 || b > 100000000L) {
        throw bad();
    }
    s.mode = 1;
    s.a = static_cast<std::size_t>(a);
    s.b = static_cast<std::size_t>(b);
    return s;
}

/// MITER_EXP_ACCEL: a step that rises to 2x the learning rate within one fit and comes back.
///
/// Progress is counted in travel, tau = sum_t eta_t / base (integer: the multiple is 1 or 2), and
/// so are the early-stopping patience (travel since the best round >= the adaptive patience of
/// the travel at the best round) and MITER_EXP_ES=pz0's windows: at the base step all the time
/// both are today's rules exactly. Decisions fall on block ends, tau a multiple of kBlock = 10
/// (pz0's first checkpoint spacing); a 2x stretch starts on one, so travel always meets them.
/// - win:A:B: 2x while A <= tau < B (fixed windows; with A, B from a previous fit's best round
///   they are oracle arms, e.g. early or late acceleration at equal travel).
/// - sig: at each block end, with D = the validation scores now minus those one block ago (the
///   last block's update on the validation rows, which no tree was fit on), the paired per-row
///   d_i = loss_i(now) - loss_i(now + D) asks "would one more block of the same travel along the
///   current direction still lower the validation loss?". The next block runs at 2x only when
///   mean(d) - z se(d) > 0 (z = kLimitZ, one-sided 2.5 %): significant evidence that a longer
///   step still pays; otherwise at the base step. The first block (no history) is at the base
///   step, so the fit always starts small.
class Accel {
public:
    static constexpr std::size_t kBlock = 10U;

    Accel(AccelSpec spec, double base_lr) : spec_(spec), base_(base_lr) { plan_window(); }

    [[nodiscard]] bool on() const { return spec_.mode != 0; }
    [[nodiscard]] bool sig() const { return spec_.mode == 2; }
    [[nodiscard]] double eta() const { return base_ * static_cast<double>(mult_); }

    /// After a round trained at eta(); `improved`: a new best validation loss.
    void after_round(bool improved) {
        tau_ += mult_;
        lr_.push_back(eta());
        if (improved) {
            tau_best_ = tau_;
        }
        plan_window();
    }
    [[nodiscard]] std::size_t tau() const { return tau_; }
    [[nodiscard]] std::size_t tau_best() const { return tau_best_; }
    [[nodiscard]] std::size_t since_best() const { return tau_ - tau_best_; }
    /// sig: true after the round that ends a block (the caller then calls decide()).
    [[nodiscard]] bool block_end() const { return sig() && tau_ > 0U && tau_ % kBlock == 0U; }
    /// sig: the look-ahead's mean improvement and its standard error; sets the next block's step.
    void decide(double mean, double se) {
        const bool fast = se > 0.0 ? mean - kLimitZ * se > 0.0 : mean > 0.0;
        mult_ = fast ? 2U : 1U;
        ++blocks_;
        if (fast) {
            ++fast_blocks_;
        }
    }
    [[nodiscard]] const std::vector<double>& lr() const { return lr_; }
    [[nodiscard]] std::size_t blocks() const { return blocks_; }
    [[nodiscard]] std::size_t fast_blocks() const { return fast_blocks_; }

private:
    void plan_window() {
        if (spec_.mode == 1) {
            mult_ = (tau_ >= spec_.a && tau_ < spec_.b) ? 2U : 1U;
        }
    }

    AccelSpec spec_;
    double base_;
    std::size_t mult_ = 1U;
    std::size_t tau_ = 0U;
    std::size_t tau_best_ = 0U;
    std::size_t blocks_ = 0U;
    std::size_t fast_blocks_ = 0U;
    std::vector<double> lr_;
};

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
