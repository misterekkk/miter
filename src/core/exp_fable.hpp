#pragma once

// MITER_EXP_FABLE (research hooks of the fable-smallbin diagnosis, 2026-12-15; unset = nothing
// changes). A comma list of name=value:
//   depth=K    every tree of a RELAY RAW fit grows K levels (1..8) instead of the selected depth
//   dadd=A     the selected RAW depth + A (clamped to 1..8)
//   cunit=X    strength of the leaf unit prior in pseudo-rows (engine: 1)
//   qfloor=X   q_d <- max(q_d, X) in the level variances (1: no evidence discount of tau^2)
//   qpow=X     q_d <- q_d^X in the level variances
//   bb=K       per-tree Bayesian bootstrap of the split search (binary, scalar loop, trees after
//              the first): row weights w_i = mean of K Exp(1) draws (K = 1: Rubin 1981) multiply
//              g and h of the grower; the nominal Var(g) / h becomes 1 + 1/K; the exact Bernoulli
//              leaves (BRD bp) keep reading the unweighted labels
//   bbq=1      as bb=1 with an evidence dose (exploratory): w_i = 1 + a (e_i - 1), e_i ~ Exp(1),
//              a = 1 - q_bar, q_bar = running mean (rate = learning_rate) of the trees' mean level
//              evidence q_d; nominal Var(g) / h becomes 1 + a^2. Clear signal (q near 1): the
//              observed data; no clear signal (q near 0): the full Bayesian bootstrap
//   gn=S       per-tree gradient replicate: g_i += S xi_i sqrt(h_i), xi ~ N(0, 1); nominal
//              Var(g) / h becomes 1 + S^2
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace miter::exp_fable {

struct Cfg {
    bool on = false;
    int depth = 0;
    int dadd = 0;
    double cunit = 1.0;
    double qfloor = 0.0;
    double qpow = 1.0;
    int bb = 0;
    bool bbq = false;
    bool bbt = false;  // dose = sigmoid(ln n - t lr) (CatBoost's model-size decay)
    bool bbtq = false; // dose = that decay x (1 - q_bar)
    bool bbv = false;  // held-out switch: replicate tree with probability from validation gains
    bool bbvt = false; // held-out switch with the decay dose
    double gnt = 0.0;  // g_i += gnt x dose x rms(g) xi_i (CatBoost's score noise, joint draw; 1 = its default)
    // sn: noise on the split SCORE (CatBoost's random_strength, one draw per numeric feature and
    // level): the axis winner is picked by sqrt(gain / u) + dose xi_f, xi_f ~ N(0, 1) -- one null
    // standard deviation of the score at dose 1. Gradients, evidence and leaves are the observed
    // ones (the chosen split keeps its real gain).
    bool sn = false;
    // sched: the dose over the trees for bbt / gnt / sn. 0: sigmoid(ln n - t lr) (CatBoost);
    // 1: constant 1 (no fade); 2: q_bar, the running mean (rate = learning_rate) of the trees'
    // mean level evidence; 3: learning curve, running mean of the per-round validation gain over
    // its peak (1 until two validation losses were seen); 4: unexplained share, mean g^2 of this
    // round / mean g^2 of the first round (1 - R^2 of the fit so far on the training rows).
    int sched = 0;
    // gnpart: which half of gnt acts. 0: both; 1: the noise only (the nominal Var(g) / h stays, so
    // the evidence reads the noisy gradients as data); 2: the evidence only (no noise is drawn;
    // Var(g) / h is inflated as if it had been: a deterministic, fading evidence discount).
    int gnpart = 0;
    // v41_sbx (research; 0 = the gnt of the V4 round):
    // gform: the per-row form of gnt's noise. 0: sd = gnt st rms(g) for every row (homoscedastic);
    //   1: sd_i = gnt st |g_i| (the Gaussian form of a Bayesian-bootstrap weight on the row's own
    //   gradient: the noise of a leaf sum is gnt st sqrt(sum g^2), its sampling SD); 2: sd_i = gnt st
    //   sqrt(h_i) (a parametric resample of the label at the current fit).
    int gform = 0;
    // nfade: the size in the fade sigmoid(ln N - t lr). 0: N = n (CatBoost); 1: N = the information of
    //   the sample in unit rows, sum h_0 / sup h = 4 sum p0 (1 - p0) at the constant start (binary:
    //   4 n pbar (1 - pbar); a rare class gives a short noisy phase).
    int nfade = 0;
    // v41_critique nscale=1: fixed-horizon fade sigmoid(4 - t lr) with n-vanishing amplitude
    //   1 / sqrt(1 + sum h_0 / 50), so noise shrinks with Fisher information instead of growing
    //   with ln n.
    int nscale = 0;
    bool any() const noexcept {
        return bb > 0 || gn > 0.0 || bbq || bbt || bbtq || bbv || bbvt || gnt > 0.0 || sn;
    }
    double gn = 0.0;
};

inline Cfg parse() {
    Cfg c;
    const char* v = std::getenv("MITER_EXP_FABLE"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return c;
    }
    c.on = true;
    const std::string s(v);
    std::size_t pos = 0U;
    while (pos <= s.size()) {
        const std::size_t end = std::min(s.find(',', pos), s.size());
        const std::string tok = s.substr(pos, end - pos);
        const std::size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            throw std::invalid_argument("MITER_EXP_FABLE: expected name=value, got " + tok);
        }
        const std::string k = tok.substr(0, eq);
        const double x = std::stod(tok.substr(eq + 1U));
        if (k == "depth") {
            c.depth = static_cast<int>(x);
        } else if (k == "dadd") {
            c.dadd = static_cast<int>(x);
        } else if (k == "cunit") {
            c.cunit = x;
        } else if (k == "qfloor") {
            c.qfloor = x;
        } else if (k == "qpow") {
            c.qpow = x;
        } else if (k == "bb") {
            c.bb = static_cast<int>(x);
        } else if (k == "bbq") {
            c.bbq = x != 0.0;
        } else if (k == "bbt") {
            c.bbt = x != 0.0;
        } else if (k == "bbtq") {
            c.bbtq = x != 0.0;
        } else if (k == "bbv") {
            c.bbv = x != 0.0;
        } else if (k == "bbvt") {
            c.bbvt = x != 0.0;
        } else if (k == "gnt") {
            c.gnt = x;
        } else if (k == "sn") {
            c.sn = x != 0.0;
        } else if (k == "gnpart") {
            c.gnpart = static_cast<int>(x);
        } else if (k == "sched") {
            c.sched = static_cast<int>(x);
        } else if (k == "gn") {
            c.gn = x;
        } else if (k == "gform") {
            c.gform = static_cast<int>(x);
        } else if (k == "nfade") {
            c.nfade = static_cast<int>(x);
        } else if (k == "nscale") {
            c.nscale = static_cast<int>(x);
        } else {
            throw std::invalid_argument("MITER_EXP_FABLE: unknown name " + k);
        }
        pos = end + 1U;
    }
    return c;
}

inline const Cfg& cfg() {
    static const Cfg c = parse();
    return c;
}

} // namespace miter::exp_fable
