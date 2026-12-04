#pragma once

// Experiment only: fast gradient-based row sampling (CatBoost's MVS) for symmetric trees, aimed at
// training speed on large data at low rates (0.1-0.3).
//
// MITER_EXP_MVS, a comma-separated spec; unset or empty = off (bit-identical to the base):
//   rate=R     expected fraction of rows per tree, in (0, 1] (default 0.2);
//   lam=cb     score s_i = sqrt(lambda + |g_i|^2), lambda = (mean |leaf value| of the previous
//              tree)^2, first tree (mean |g|)^2 (CatBoost's default; default here);
//   lam=0      lambda = 0 (pure importance sampling, p ~ |g|);
//   lam=g      lambda = (mean |g| of this tree's gradients)^2, every tree;
//   lam=unif   uniform Bernoulli sampling at the same rate (control: no gradient information);
//   leaf=all   leaf values from every row's (unweighted) g and h on the structure grown on the
//              sample (default);
//   leaf=samp  leaf values from the weighted sample (as CatBoost and LightGBM's GOSS);
//   min=N      sampling only when the training set has at least N rows (default 0); below, the fit
//              is the base's;
//   nmin=N     expected sample at least N rows: rate_eff = max(rate, N / n); when rate_eff > 0.6
//              (no speed left to gain) the fit is the base's (default 0 = off);
//   esc=S      with a validation set: each time the valid loss has not improved for S rounds
//              (since_best = S, 2S, ...), the rate doubles for the rest of the fit; at >= 1 the
//              trees are the base's (default 0 = off);
//   pk=R       a-priori gate: disable sampling when n_features < R * k_out (default 0 = off);
//   rule=se    per tree, at every level (or d < dmax): the gap between the best split's gain and
//              the runner-up's is compared with its sampling SE (delta method, Poisson sampling).
//              gap < z * SE: the tree is grown again on a sample twice as large (same draws: a
//              superset), up to all rows;
//   z=Z        (default 2); tau=T: pass anyway when z * SE <= T * best gain (default 0);
//   dmax=D     check rule=se only on levels d < D (default 0 = all levels);
//   sticky=0|1 (or rs=tree|sticky): 1 keeps doubled rate for rest of fit, 0 per tree (default 0);
//   rule=eff   zero-overhead Newton efficiency rule: compares sample leaf step vs full-data leaf
//              step (already computed by leaf=all); doubles rate when EMA efficiency drops below
//              thr=T (default 0.80) after warm=W trees (default 10), smoothing ema=A (default
//              0.10).
//   MITER_EXP_MVS_STATS=1 prints the trees / growths / full-data trees / sampled rows at exit.
// mu solves sum_i min(1, s_i / mu) = rate * m on a strided subsample of m <= 16384 scores (an O(m)
// selection, not a sort); row i is kept with p_i = min(1, s_i / mu) (one draw per row, keyed by
// (random_state, tree, block)) and gets weight 1 / p_i on g and h. Histograms, subtraction and the
// row partition work on the sample only (the bagging path). Rows outside the sample are routed
// through the finished tree. Multiclass: per-class trees sample on their own class gradient; the
// shared structure samples on the L2 norm of the K class gradients. Leaf-wise trees are unchanged;
// with bagging_fraction < 1 the switch is ignored.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace miter {

enum class MvsLambda : std::uint8_t { CatBoost, Zero, MeanG, Uniform };

struct MvsFlags {
    bool on = false;
    double rate = 0.2;
    MvsLambda lam = MvsLambda::CatBoost;
    bool leaf_all = true;
    std::size_t min_rows = 0U;
    std::size_t min_sample = 0U;
    int escalate = 0;
    double min_pk = 0.0; // pk=R: disable MVS when n_features < R * k_out
    // rule=se: a tree whose split choice is not clearly above the sampling noise (gain gap to the
    // runner-up < z * SE at some level) is grown again on a sample twice as large (up to all rows);
    // sticky: the larger rate is kept for the following trees, else it applies to this tree only.
    bool rule_se = false;
    double z = 2.0;
    bool sticky = false;
    double tau = 0.0; // tie tolerance: pass if z * SE <= tau * best gain (Hoeffding trees' tau)
    std::size_t rule_dmax = 0U; // dmax=D: check rule=se only on levels d < D (0 = all)
    // rule=eff: Newton efficiency rule comparing sample leaf steps vs full-data leaf steps.
    bool rule_eff = false;
    double eff_thr = 0.80;
    double eff_ema = 0.10;
    std::size_t eff_warm = 10U;
};

/// Process totals for MITER_EXP_MVS_STATS (printed to stderr at exit).
struct MvsStats {
    std::size_t trees = 0U; // trees grown with MVS on
    std::size_t tries = 0U; // sampled growths (a failed rule check adds one)
    std::size_t full = 0U;  // trees that ended on all rows
    double rows = 0.0;      // sum over growths of n_sample / n (all rows: 1)
};
inline MvsStats& mvs_stats() {
    static MvsStats s;
    return s;
}

/// Expected sampling rate for n training rows (times mult, from esc= / rules); 0 = no sampling
/// (the base's trees).
inline double mvs_effective_rate(const MvsFlags& f, std::size_t n, double mult = 1.0,
                                 std::size_t p_feat = 0U, std::size_t k_out = 1U) noexcept {
    if (!f.on || n < 2U || n < f.min_rows) {
        return 0.0;
    }
    if (f.min_pk > 0.0 && p_feat > 0U &&
        static_cast<double>(p_feat) < f.min_pk * static_cast<double>(k_out)) {
        return 0.0;
    }
    double r = f.rate;
    if (f.min_sample > 0U) {
        r = std::max(r, static_cast<double>(f.min_sample) / static_cast<double>(n));
        if (r > 0.6) {
            return 0.0;
        }
    }
    r *= mult;
    if (mult > 1.0 && r > 0.65) {
        return 0.0;
    }
    return (r >= 1.0) ? 0.0 : r;
}

inline MvsFlags parse_mvs_flags(const char* raw) {
    MvsFlags f;
    if (raw == nullptr || raw[0] == '\0') {
        return f;
    }
    f.on = true;
    const std::string s(raw);
    std::size_t pos = 0U;
    while (pos <= s.size()) {
        const std::size_t end = std::min(s.find(',', pos), s.size());
        const std::string item = s.substr(pos, end - pos);
        pos = end + 1U;
        if (item.empty()) {
            continue;
        }
        const std::size_t eq = item.find('=');
        if (eq == std::string::npos) {
            throw std::invalid_argument("MITER_EXP_MVS: expected key=value, got " + item);
        }
        const std::string k = item.substr(0, eq);
        const std::string v = item.substr(eq + 1U);
        if (k == "rate") {
            f.rate = std::stod(v);
            if (!(f.rate > 0.0 && f.rate <= 1.0)) {
                throw std::invalid_argument("MITER_EXP_MVS: rate must be in (0, 1]");
            }
        } else if (k == "lam") {
            if (v == "cb") {
                f.lam = MvsLambda::CatBoost;
            } else if (v == "0") {
                f.lam = MvsLambda::Zero;
            } else if (v == "g") {
                f.lam = MvsLambda::MeanG;
            } else if (v == "unif") {
                f.lam = MvsLambda::Uniform;
            } else {
                throw std::invalid_argument("MITER_EXP_MVS: unknown lam " + v);
            }
        } else if (k == "leaf") {
            if (v == "all") {
                f.leaf_all = true;
            } else if (v == "samp") {
                f.leaf_all = false;
            } else {
                throw std::invalid_argument("MITER_EXP_MVS: unknown leaf " + v);
            }
        } else if (k == "esc") {
            f.escalate = std::stoi(v);
        } else if (k == "nmin") {
            f.min_sample = static_cast<std::size_t>(std::stoull(v));
        } else if (k == "pk") {
            f.min_pk = std::stod(v);
        } else if (k == "rule") {
            if (v == "se") {
                f.rule_se = true;
                f.rule_eff = false;
            } else if (v == "eff") {
                f.rule_eff = true;
                f.rule_se = false;
            } else if (v == "none") {
                f.rule_se = false;
                f.rule_eff = false;
            } else {
                throw std::invalid_argument("MITER_EXP_MVS: unknown rule " + v);
            }
        } else if (k == "z") {
            f.z = std::stod(v);
        } else if (k == "tau") {
            f.tau = std::stod(v);
        } else if (k == "dmax") {
            f.rule_dmax = static_cast<std::size_t>(std::stoull(v));
        } else if (k == "thr") {
            f.eff_thr = std::stod(v);
        } else if (k == "ema") {
            f.eff_ema = std::stod(v);
        } else if (k == "warm") {
            f.eff_warm = static_cast<std::size_t>(std::stoull(v));
        } else if (k == "sticky") {
            if (v == "1") {
                f.sticky = true;
            } else if (v == "0") {
                f.sticky = false;
            } else {
                throw std::invalid_argument("MITER_EXP_MVS: sticky must be 0 or 1, got " + v);
            }
        } else if (k == "rs") {
            if (v == "sticky") {
                f.sticky = true;
            } else if (v == "tree") {
                f.sticky = false;
            } else {
                throw std::invalid_argument("MITER_EXP_MVS: unknown rs " + v);
            }
        } else if (k == "min") {
            f.min_rows = static_cast<std::size_t>(std::stoull(v));
        } else {
            throw std::invalid_argument("MITER_EXP_MVS: unknown key " + k);
        }
    }
    return f;
}

inline const MvsFlags& mvs_flags() {
    static const MvsFlags flags = [] {
        MvsFlags fl = parse_mvs_flags(std::getenv("MITER_EXP_MVS"));
        if (fl.on && std::getenv("MITER_EXP_MVS_STATS") != nullptr) {
            std::atexit([] {
                const MvsStats& st = mvs_stats();
                std::fprintf(stderr, "mvs_stats trees=%zu tries=%zu full=%zu rows=%.4f\n", st.trees,
                             st.tries, st.full, st.rows);
            });
        }
        return fl;
    }();
    return flags;
}

constexpr std::uint64_t kPurposeMvsFast = 0x3F5A11ULL;
constexpr std::size_t kMvsBlock = 8192U;

} // namespace miter
