#pragma once

// fit(groups=) M5 (notes/grouped_temporal/m5/REPORT.md): a random intercept per group, profiled
// out of the loss during boosting. The model is
//   y_i ~ loss(F(x_i) + b_g),   b_g ~ N(0, tau2) independent of x,
// and boosting minimises the penalised loss sum_i l(y_i, F_i + b_g) + sum_g lambda b_g^2 / 2
// (lambda = phi / tau2, phi the loss's dispersion: the within-group noise variance for squared
// loss, 1 for logloss) jointly in F and b. b is never part of the model: a new group's effect is 0
// (its BLUP), so prediction is unchanged.
//
// Each round, before the tree, b is set to its posterior mode given the current F (one Newton
// step per group, exact for squared loss), and the variance components (tau2, phi) take one EM
// step (Laplace for logloss). The tree is then grown on the gradients at F + b. By the envelope
// theorem these are the gradients of the profiled loss L*(F) = min_b L(F, b): boosting descends
// the marginal (GLS) likelihood of F. tau2 -> 0 (no group effect) gives b = 0 and the plain fit.
//
// The leaf values of the tree come from the joint Newton step in (leaf values w, b): the Schur
// complement of the group block,
//   S = diag(H_l) - sum_g h_g h_g^T / (H_g + lambda),  (h_g)_l = sum of h over rows of g in leaf l
//   S w = G*,  G*_l = sum_{i in l} g_i (g at F + b),
// so a direction that is constant within groups moves at the GLS step size, not shrunk by the
// group block. The split search sees the gradients at F + b (offset, schur) or the whitened
// gradients (whiten, see split_share) and the plain H.

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace miter::exp_re {

enum class Mode : std::uint8_t { Off = 0, Offset = 1, Schur = 2, Whiten = 3 };

// MITER_EXP_GT_M5: off (default while in research) | offset | schur | whiten, each optionally
// with the suffix _orth (orthogonalised effects, RandomEffects::orth). Throws on another value.
struct Config {
    Mode mode = Mode::Off;
    bool orth = false;
    bool cre = false; // suffix _cre: correlated random effects (RandomEffects::cre)
};
Config config_from_env();
inline Mode mode_from_env() {
    return config_from_env().mode;
}

struct RandomEffects {
    Mode mode = Mode::Off;
    // orth: after each update, the part of b linear in the groups' mean fitted value Fbar_g is
    // removed (b <- b - beta (Fbar_g - Fbar), beta the H-weighted regression slope). A random
    // intercept is by assumption independent of x, so it cannot be correlated with any function of
    // the group's x; where it is (b confounded with x, the Mundlak case), that part transfers to
    // new groups through x and is left in the gradients for F to learn.
    bool orth = false;
    double orth_beta = 0.0; // the last slope removed (diagnostic)
    // cre (correlated random effects, Mundlak / Chamberlain): b is constrained orthogonal to the
    // groups' covariates Xbar (a constant column + the groups' mean numeric features, n_groups x
    // xq): X^T b = 0. The group effect then splits into Xbar gamma, which is a function of the
    // groups' x and so transfers to new groups (it stays in the gradients, the trees learn it
    // through x), and the random part u = b, which is independent of x by construction. Without
    // it a random intercept absorbs between-group signal that is correlated with x (a group's
    // mean of x0 predicts its effect) and the trees learn only the within-group slope.
    bool cre = false;
    std::vector<double> xbar; // n_groups x xq, row-major (constant column first)
    std::size_t xq = 0U;
    // Projects v onto {X^T v = 0} in the metric diag(wk): v -= W^-1 X (X^T W^-1 X)^-1 X^T v.
    void cre_project(std::vector<double>& v, const std::vector<double>& wk) const;
    mutable long schur_ok = 0; // diagnostics: joint leaf solves that succeeded / fell back
    mutable long schur_fail = 0;
    bool regression = true;
    std::uint32_t n_groups = 0U;
    const std::uint32_t* grp = nullptr; // per row
    std::vector<double> b;              // per group
    std::vector<double> gsum;           // scratch per group
    std::vector<double> hsum;
    double tau2 = 0.0;
    double phi = 1.0;
    double lambda = 0.0;   // phi / tau2 (inf when tau2 = 0)
    double prior_ss = 0.0; // the phi prior's sum of squares (one pseudo-row, regression)
    bool active() const noexcept { return mode != Mode::Off; }
    // Schur and Whiten take the joint (Schur) Newton leaf values.
    bool joint_leaves() const noexcept { return mode == Mode::Schur || mode == Mode::Whiten; }

    // Moment (one-way ANOVA) start of (tau2, phi) from y - F0 (regression) or the first gradients.
    void init(Mode m, bool is_regression, std::span<const std::uint32_t> groups,
              std::uint32_t n_grp, std::span<const double> scores, std::span<const double> y,
              std::span<const double> sample_weight);
    // cre: the groups' covariates (n_groups x q, row-major; a constant column is prepended).
    void set_covariates(std::span<const double> xb, std::size_t q);

    // n_em EM / Newton steps for b, tau2, phi at the current F (scores).
    void update(std::span<const double> scores, std::span<const double> y,
                std::span<const double> sample_weight, int n_em);

    // One Newton step for b and one EM step for tau2 from the per-group sums gsum / hsum (the
    // gradient and hessian of the loss at F + b), filled by the caller; phi is left to the caller.
    // Returns sum_g H_g Var(b_g | y) (the EM term of the regression phi). With cre b is projected
    // onto X^T b = 0; tau2 stays the ML-type mean over all groups (the REML-type count over the
    // n_groups - rank(X) free dimensions was tried and made new-group loss worse, see em_step).
    double em_step();
    // em_step in two halves, for losses whose Newton step is not the exact mode: newton_step
    // sets lambda and out = the Newton step of each b_g; the caller moves b (e.g. backtracked)
    // and em_finish does the rest of em_step (posterior variances, cre projection, tau2).
    void newton_step(std::vector<double>& out);
    double em_finish();
    std::vector<double> step; // scratch: the last Newton step per group
    // Var(b_g | y) after the last em_step: phi / (H_g + lambda).
    std::vector<double> pvar;

    // MITER_EXP_GT_M5_LOG=path (research): appends "round tau2 phi lambda mean|b| orth_beta
    // schur_ok schur_fail".
    void log_round(int round) const;

    // out[i] = scores[i] + b[grp[i]] * split_share(grp[i]): the scores whose gradients the split
    // search sees (Whiten: the share 1 / (1 + sqrt(s_g)) of b, see split_share).
    void offset_scores(std::span<const double> scores, std::vector<double>& out) const;

    // s_g = lambda / (H_g + lambda): the share of group g's mean residual its BLUP leaves.
    double shrink(std::uint32_t k) const noexcept { return lambda / (hsum[k] + lambda); }
    // Whiten: the gradient at F + b / (1 + sqrt(s_g)) is g - (1 - sqrt(s_g)) h gbar_g, the
    // gradient premultiplied by V^{-1/2} of the random-intercept covariance (Fuller-Battese
    // quasi-demeaning): within-group parts keep weight 1, the group mean part gets sqrt(s_g), so
    // the rows' gradients are uncorrelated with equal noise and the split gains are the GLS ones
    // for both group-level and within-group splits. Other modes: 1 (the full BLUP offset).
    double split_share(std::uint32_t k) const noexcept;
};

// The joint Newton leaf values: w solves (S + lam I) w = -G* for the n_leaves leaves, with S
// above. Position t (0..n_pos) is row rows[t] (rows == nullptr: row t), in leaf leaf_ids[t], with
// g[t] / h[t] at F + b. Returns false (w unspecified) when tau2 = 0 or the system is not positive
// definite; the caller then keeps the plain Newton values.
// Multiclass (softmax): one random intercept per (class, group), b_kg ~ N(0, tau2) (one variance
// shared by the classes, see share_tau2), each class's b_k updated from the softmax gradients at F
// + b (the diagonal Laplace approximation the booster itself uses for the per-class hessians). The
// split search and the leaves see the gradients at F + b (offset); Schur / Whiten leaves are
// single-output only, so a multiclass fit runs them as offset.
struct McRandomEffects {
    std::vector<RandomEffects> cls; // one per class
    std::size_t n = 0U;
    bool active() const noexcept { return !cls.empty() && cls.front().active(); }
    void init(const Config& cfg, std::span<const std::uint32_t> groups, std::uint32_t n_grp,
              std::span<const double> scores, std::span<const double> y,
              std::span<const double> sample_weight, std::size_t k_classes,
              std::span<const double> covariates, std::size_t q);
    void update(std::span<const double> scores, std::span<const double> y,
                std::span<const double> sample_weight, int n_em);
    // b_k += step_k (each class's Newton step), halved per group until the group's penalised
    // softmax loss does not increase (exp_re.cpp).
    void backtrack_softmax(std::span<const double> scores, std::span<const double> y,
                           std::span<const double> sample_weight);
    // One tau2 for all classes (their mean): see the definition.
    void share_tau2();
    // out[k * n + i] = scores[k * n + i] + b_k[grp[i]].
    void offset_scores(std::span<const double> scores, std::vector<double>& out) const;
};

bool schur_leaf_values(const RandomEffects& re, const std::uint8_t* leaf_ids,
                       const std::uint32_t* rows, std::size_t n_pos, const float* g, const float* h,
                       std::size_t n_leaves, double lam, double* w_out);

} // namespace miter::exp_re
