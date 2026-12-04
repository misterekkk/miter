#pragma once
// Experiment switch (exp/dl-opt): optimisation ideas from deep learning. Not a public API.
//
//   MITER_EXP_DLOPT="nag=0.5,rs=1,warm=20,plat=0.5,fac=0.5,nd=3,rb=1"
//
// Momentum (Nesterov, one tree per round; Biau et al. 2019 / "VAGBM" in Lu et al. 2019):
//   nag   > 0: constant momentum beta; < 0: Nesterov's schedule beta_k = k / (k + 3), k = rounds
//         since the last restart, capped at bmax
//   bmax  cap on beta for the schedule (default 0.9)
//   rs    1: restart (next beta = 0, k = 0) when the training loss of F goes up
//             (O'Donoghue & Candes 2015, function restart)
//   With F_t the model after t rounds and D_t = F_t - F_{t-1}: gradients and Hessians at
//   Y_t = F_t + beta_t D_t; the tree's (learning-rate scaled) values v_t give F_{t+1} = Y_t + v_t.
//   Early stopping evaluates F_t. F_T = F_0 + sum_s c_s v_s with c_{T-1} = 1,
//   c_s = 1 + beta_{s+1} c_{s+1}: at the end each stored round's leaf values are multiplied by
//   c_s, so the stored model is the plain sum of its trees (up to rounding: the training scores
//   were summed in another order). Prefixes (num_iteration < best) are NOT the training-time F_t.
//
// Learning-rate schedule (multiplier on learning_rate, applied to the leaves of that round):
//   warm  linear warm-up over this many rounds: min(1, (t + 1) / warm)
//   step  multiply by fac every `step` rounds
//   cos   cosine from 1 to `floor` over `cos` rounds, then `floor` (needs a horizon)
//   plat  decay on plateau: when the validation loss has not improved for `plat` rounds
//         (plat < 1: that share of the current early-stopping patience), multiply by fac, at most
//         nd times; each decay restarts the plateau counter. Needs an eval set.
//   rb    1: on each decay, roll back to the best round first (drop the rounds after it,
//         restore the scores), then continue with the smaller rate.
//   fac (default 0.5), nd (default 3), floor (default 0.1)
//
// Unset (or empty): every path is the code as before, bit for bit.

#include <miter/model.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <string>
#include <vector>

namespace miter::detail {

struct ExpDlOpt {
    double nag = 0.0;
    double bmax = 0.9;
    bool rs = false;
    int warm = 0;
    int step = 0;
    int cos = 0;
    double plat = 0.0;
    double fac = 0.5;
    int nd = 3;
    bool rb = false;
    double floor = 0.1;

    [[nodiscard]] bool momentum() const noexcept { return nag != 0.0; }
    [[nodiscard]] bool schedule() const noexcept {
        return warm > 0 || step > 0 || cos > 0 || plat > 0.0;
    }
    [[nodiscard]] bool on() const noexcept { return momentum() || schedule(); }
};

/// Read at every fit (cheap), so tests can switch it within one process.
inline ExpDlOpt exp_dlopt() {
    ExpDlOpt c;
    const char* env = std::getenv("MITER_EXP_DLOPT");
    if (env == nullptr) {
        return c;
    }
    const std::string s(env);
    std::size_t pos = 0;
    while (pos < s.size()) {
        std::size_t end = s.find(',', pos);
        if (end == std::string::npos) {
            end = s.size();
        }
        const std::string kv = s.substr(pos, end - pos);
        const std::size_t eq = kv.find('=');
        if (eq != std::string::npos) {
            const std::string k = kv.substr(0, eq);
            const double v = std::strtod(kv.c_str() + eq + 1, nullptr);
            if (k == "nag") {
                c.nag = v;
            } else if (k == "bmax") {
                c.bmax = v;
            } else if (k == "rs") {
                c.rs = v != 0.0;
            } else if (k == "warm") {
                c.warm = static_cast<int>(v);
            } else if (k == "step") {
                c.step = static_cast<int>(v);
            } else if (k == "cos") {
                c.cos = static_cast<int>(v);
            } else if (k == "plat") {
                c.plat = v;
            } else if (k == "fac") {
                c.fac = v;
            } else if (k == "nd") {
                c.nd = static_cast<int>(v);
            } else if (k == "rb") {
                c.rb = v != 0.0;
            } else if (k == "floor") {
                c.floor = v;
            }
        }
        pos = end + 1;
    }
    return c;
}

/// Per-fit state. `tr` / `va` are the booster's score buffers (train / validation, any layout).
class DlOptRun {
public:
    explicit DlOptRun(const ExpDlOpt& c) : c_(c) {}

    [[nodiscard]] const ExpDlOpt& cfg() const noexcept { return c_; }

    /// Learning-rate multiplier of round t.
    [[nodiscard]] double lr_mult(int t) const {
        double m = level_;
        if (c_.warm > 0) {
            m *= std::min(1.0, static_cast<double>(t + 1) / static_cast<double>(c_.warm));
        }
        if (c_.step > 0) {
            const int steps = t / c_.step; // whole steps taken so far
            m *= std::pow(c_.fac, static_cast<double>(steps));
        }
        if (c_.cos > 0) {
            const double x = std::min(1.0, static_cast<double>(t) / static_cast<double>(c_.cos));
            m *= c_.floor + (1.0 - c_.floor) * 0.5 * (1.0 + std::cos(3.14159265358979323846 * x));
        }
        return m;
    }

    /// Before a round's gradients: move the scores to the look-ahead point Y = F + beta D.
    void before_round(std::vector<double>& tr, std::vector<double>& va) {
        if (!c_.momentum()) {
            return;
        }
        if (F_tr_.empty()) {
            F_tr_ = tr;
            D_tr_.assign(tr.size(), 0.0);
            F_va_ = va;
            D_va_.assign(va.size(), 0.0);
        }
        double beta = 0.0;
        if (!restart_next_) {
            beta = c_.nag > 0.0
                       ? c_.nag
                       : std::min(c_.bmax, static_cast<double>(k_) / static_cast<double>(k_ + 3));
        }
        restart_next_ = false;
        betas_.push_back(beta);
        ++k_;
        if (beta != 0.0) {
            for (std::size_t i = 0; i < tr.size(); ++i) {
                tr[i] = F_tr_[i] + beta * D_tr_[i];
            }
            for (std::size_t i = 0; i < va.size(); ++i) {
                va[i] = F_va_[i] + beta * D_va_[i];
            }
        }
    }

    /// After the round's tree was added to the scores (they now hold F_{t+1}).
    void after_round(const std::vector<double>& tr, const std::vector<double>& va,
                     const std::vector<double>& train_loss) {
        if (!c_.momentum()) {
            return;
        }
        for (std::size_t i = 0; i < tr.size(); ++i) {
            D_tr_[i] = tr[i] - F_tr_[i];
            F_tr_[i] = tr[i];
        }
        for (std::size_t i = 0; i < va.size(); ++i) {
            D_va_[i] = va[i] - F_va_[i];
            F_va_[i] = va[i];
        }
        const std::size_t L = train_loss.size();
        if (c_.rs && L >= 2U && train_loss[L - 1U] > train_loss[L - 2U]) {
            restart_next_ = true;
            k_ = 0;
        }
    }

    /// The validation loss improved: remember the scores for a rollback.
    void on_best(const std::vector<double>& tr, const std::vector<double>& va) {
        if (c_.rb && c_.plat > 0.0) {
            best_tr_ = tr;
            best_va_ = va;
        }
    }

    /// Decay on plateau. Returns true when it fired (the caller resets its plateau counter).
    /// With rb: the scores go back to the best round; the caller truncates trees and logs.
    bool maybe_decay(int since_best, int patience, std::vector<double>& tr,
                     std::vector<double>& va) {
        if (c_.plat <= 0.0 || decays_ >= c_.nd) {
            return false;
        }
        const double lim = c_.plat < 1.0 ? std::max(1.0, std::round(c_.plat * patience)) : c_.plat;
        if (static_cast<double>(since_best) < lim) {
            return false;
        }
        ++decays_;
        level_ *= c_.fac;
        if (c_.rb && !best_tr_.empty()) {
            tr = best_tr_;
            va = best_va_;
            rolled_back_ = true;
            if (c_.momentum()) {
                F_tr_ = tr;
                F_va_ = va;
                restart_next_ = true;
                k_ = 0;
            }
        }
        return true;
    }

    /// Whether the last maybe_decay rolled back (reset by the call).
    bool take_rollback() {
        const bool r = rolled_back_;
        rolled_back_ = false;
        return r;
    }

    /// Keep the momentum history in step with the stored rounds.
    void truncate_rounds(std::size_t rounds) {
        if (betas_.size() > rounds) {
            betas_.resize(rounds);
        }
    }

    /// Fold the momentum into the stored trees: round s's leaves times c_s.
    void fold(Model& model) const {
        if (!c_.momentum()) {
            return;
        }
        const std::size_t R = model.n_rounds();
        const std::size_t per = model.trees_per_round();
        std::vector<double> coef(R, 1.0);
        for (std::size_t s = R; s-- > 1U;) {
            coef[s - 1U] = 1.0 + betas_[s] * coef[s];
        }
        for (std::size_t s = 0; s < R; ++s) {
            if (coef[s] == 1.0) {
                continue;
            }
            for (std::size_t j = 0; j < per; ++j) {
                Tree& tree = model.trees[s * per + j];
                for (Node& nd : tree.nodes) {
                    if (nd.kind == NodeKind::Leaf) {
                        nd.leaf_value *= coef[s];
                    }
                }
                for (double& v : tree.leaf_values) {
                    v *= coef[s];
                }
            }
        }
    }

private:
    ExpDlOpt c_;
    std::vector<double> F_tr_, D_tr_, F_va_, D_va_;
    std::vector<double> betas_;
    std::vector<double> best_tr_, best_va_;
    std::size_t k_ = 0;
    bool restart_next_ = false;
    bool rolled_back_ = false;
    double level_ = 1.0;
    int decays_ = 0;
};

} // namespace miter::detail
