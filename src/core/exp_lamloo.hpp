#pragma once

// MITER_EXP_LAMLOO (research switch, off by default; exp/lambda-loo, notes/lambda_loo/PREREG.md):
// the L2 leaf prior lambda of each symmetric tree is chosen by the data instead of lambda_l2.
//
//   "loo"     (arm A)   lambda_t minimises the exact leave-one-out second-order loss of the tree's
//                       own leaves over all its rows: row i of leaf l is judged by the leaf value
//                       it would get without itself, w_-i = -(G_l - g_i) / (H_l - h_i + lambda)
//                       (times MITER_EXP_A2's factor of the same sums), with the loss
//                       g_i w_-i + h_i w_-i^2 / 2.
//   "honest"  (arm A+B) the split search sees only a fresh random half A of the rows each tree
//                       (honest_min_depth's hash, without its depth check), and lambda_t is
//                       judged only on the other half B: rows that did not choose the splits.
//                       The leaf values still use every row.
//   ",gain=fixed" (token) the split search keeps lambda_l2; default ("gain=lag"): the search of
//                       tree t uses lambda_{t-1} (per class for per-class multiclass trees;
//                       tree 0 uses lambda_l2). Shared multiclass trees search on unit-hessian
//                       sketches and always keep lambda_l2 there; their K leaf values each get
//                       their own lambda.
//   MITER_EXP_LAMLOO_LOG=path  diagnostic: one line per tree and class.
//
// No new constant: the search runs over lambda = s 2^k (s = mean hessian of a non-empty leaf,
// k = -30..30, a pure numerical bracket) plus 0 and +inf (+inf = no step: chosen when no finite
// lambda lowers the held-out loss below 0, the loss of not moving), then a golden-section refine
// in log lambda. A tree with no held-out information (every evaluation row alone in its leaf)
// keeps the lagged value. Unset (or "0") leaves every fit bit-identical.

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace miter::exp_lamloo {

struct Config {
    int mode = 0;         // 0 = off, 1 = loo, 2 = honest
    bool gain_lag = true; // the split search of tree t uses lambda_{t-1}
};

inline Config config_from_env() {
    Config c;
    const char* v = std::getenv("MITER_EXP_LAMLOO"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return c;
    }
    const std::string s(v);
    std::size_t pos = 0;
    bool first = true;
    while (pos <= s.size()) {
        const std::size_t e = s.find(',', pos);
        const std::string tok = s.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
        if (first) {
            if (tok == "loo") {
                c.mode = 1;
            } else if (tok == "honest") {
                c.mode = 2;
            } else {
                throw std::invalid_argument(
                    "MITER_EXP_LAMLOO: expected 0, loo or honest (then optional ,gain=lag or "
                    ",gain=fixed), got " +
                    s);
            }
            first = false;
        } else if (tok == "gain=lag") {
            c.gain_lag = true;
        } else if (tok == "gain=fixed") {
            c.gain_lag = false;
        } else {
            throw std::invalid_argument("MITER_EXP_LAMLOO: unknown token '" + tok + "' in " + s);
        }
        if (e == std::string::npos) {
            break;
        }
        pos = e + 1;
    }
    return c;
}

// The held-out rows of one tree (one class): row i's leave-one-out leaf value is
// -a_i / (b_i + lambda), a_i = (G_l - g_i) * f_i (f_i = MITER_EXP_A2's leave-one-out factor, 1
// without A2), b_i = H_l - h_i.
struct Rows {
    std::vector<double> a;
    std::vector<double> b;
    std::vector<double> g;
    std::vector<double> h;
    void clear() {
        a.clear();
        b.clear();
        g.clear();
        h.clear();
    }
    void push(double ai, double bi, double gi, double hi) {
        a.push_back(ai);
        b.push_back(bi);
        g.push_back(gi);
        h.push_back(hi);
    }
    [[nodiscard]] std::size_t size() const noexcept { return a.size(); }
};

// Sum over the rows of g_i w + h_i w^2 / 2 at w = -a_i / (b_i + lambda): the held-out
// second-order loss change of the tree's step (learning rate 1: the leaf value's own target).
// +inf when a row with a != 0 has b + lambda <= 0 (a division by a zero hessian). Serial, in row
// order: the same at any thread count.
inline double criterion(const Rows& r, double lam) noexcept {
    double s = 0.0;
    const std::size_t n = r.size();
    if (std::isinf(lam)) {
        return 0.0;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const double ai = r.a[i];
        if (ai == 0.0) {
            continue;
        }
        const double d = r.b[i] + lam;
        if (!(d > 0.0)) {
            return std::numeric_limits<double>::infinity();
        }
        const double u = ai / d;
        s += -r.g[i] * u + 0.5 * r.h[i] * u * u;
    }
    return std::isfinite(s) ? s : std::numeric_limits<double>::infinity();
}

struct Choice {
    double lambda = std::numeric_limits<double>::quiet_NaN(); // NaN = no information
    double crit = 0.0;                                        // criterion at lambda
};

// The lambda in [0, +inf] minimising criterion(r, .); scale = the mean leaf hessian s.
inline Choice choose(const Rows& r, double scale) {
    Choice out;
    bool info = false;
    for (std::size_t i = 0; i < r.size() && !info; ++i) {
        info = r.a[i] != 0.0;
    }
    if (!info || !(scale > 0.0) || !std::isfinite(scale)) {
        return out; // NaN: the caller keeps its lagged value
    }
    constexpr int kLo = -30;
    constexpr int kHi = 30;
    double best_c = criterion(r, 0.0);
    double best_x = -std::numeric_limits<double>::infinity(); // log2(lambda / s); -inf = 0
    for (int k = kLo; k <= kHi; ++k) {
        const double c = criterion(r, std::ldexp(scale, k));
        if (c < best_c) {
            best_c = c;
            best_x = static_cast<double>(k);
        }
    }
    if (!(best_c < 0.0)) {
        out.lambda = std::numeric_limits<double>::infinity();
        out.crit = 0.0;
        return out;
    }
    if (std::isfinite(best_x)) {
        // Golden-section refine of log2(lambda / s) on [x - 1, x + 1] (the grid neighbours).
        constexpr double kInvPhi = 0.6180339887498949;
        double lo = best_x - 1.0;
        double hi = best_x + 1.0;
        auto f = [&](double x) { return criterion(r, scale * std::exp2(x)); };
        double x1 = hi - kInvPhi * (hi - lo);
        double x2 = lo + kInvPhi * (hi - lo);
        double f1 = f(x1);
        double f2 = f(x2);
        for (int it = 0; it < 30; ++it) {
            if (f1 <= f2) {
                hi = x2;
                x2 = x1;
                f2 = f1;
                x1 = hi - kInvPhi * (hi - lo);
                f1 = f(x1);
            } else {
                lo = x1;
                x1 = x2;
                f1 = f2;
                x2 = lo + kInvPhi * (hi - lo);
                f2 = f(x2);
            }
        }
        const double xm = (f1 <= f2) ? x1 : x2;
        const double fm = std::min(f1, f2);
        if (fm < best_c) {
            best_c = fm;
            best_x = xm;
        }
        out.lambda = scale * std::exp2(best_x);
    } else {
        out.lambda = 0.0;
    }
    out.crit = best_c;
    return out;
}

} // namespace miter::exp_lamloo
