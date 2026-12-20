#pragma once

// MITER_EXP_STAT_HP (research switch, off by default; unset = bit-identical to v41_base).
// Comma-separated key=value pairs exposing 4 orthogonal statistical hyperparameters:
//   qbar=X   multiplies WY/SBB evidence bar null_bar (and m_bar inside sbb_q); default 1.0
//   cunit=X  multiplies leaf pseudo-observation prior precision across ALL 3 branches; default 1.0
//   dfcost=X complexity penalty multiplier in RAW & MCR6 dloo2 (aic=0.5, auto=1.0, bic=1.5); default 1.0
//   noise=X  multiplies Fisher-scaled NH1 (gnt) split exploration amplitude S; default 1.0
//   hsnu=X   Student-t / Horseshoe local-global leaf interaction posterior df (>2.0; 0=off)
//   noobl=1  disable oblique splits (for geometric diversity in statistical HPO/stacking)

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace miter::exp_stat_hp {

struct Cfg {
    bool on = false;
    double qbar = 1.0;
    double cunit = 1.0;
    double dfcost = 1.0;
    double noise = 1.0;
    double hs_nu = 0.0;
    bool noobl = false;
};

inline Cfg parse() {
    Cfg c;
    const char* v = std::getenv("MITER_EXP_STAT_HP"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return c;
    }
    const std::string s(v);
    std::size_t pos = 0U;
    while (pos <= s.size()) {
        const std::size_t end = std::min(s.find(',', pos), s.size());
        const std::string tok = s.substr(pos, end - pos);
        if (!tok.empty()) {
            const std::size_t eq = tok.find('=');
            if (eq == std::string::npos) {
                throw std::invalid_argument("MITER_EXP_STAT_HP: expected key=val, got " + tok);
            }
            const std::string k = tok.substr(0U, eq);
            const std::string val = tok.substr(eq + 1U);
            if (k == "qbar") {
                c.qbar = std::stod(val);
            } else if (k == "cunit") {
                c.cunit = std::stod(val);
            } else if (k == "dfcost") {
                if (val == "aic" || val == "2.0") {
                    c.dfcost = 0.5;
                } else if (val == "bic") {
                    c.dfcost = 1.5;
                } else if (val == "auto") {
                    c.dfcost = 1.0;
                } else {
                    c.dfcost = std::stod(val);
                }
            } else if (k == "noise") {
                c.noise = std::stod(val);
            } else if (k == "hsnu") {
                c.hs_nu = std::stod(val);
            } else if (k == "noobl") {
                c.noobl = (val == "1" || val == "true" || val == "on");
            } else {
                throw std::invalid_argument("MITER_EXP_STAT_HP: unknown key " + k);
            }
            c.on = true;
        }
        pos = end + 1U;
    }
    return c;
}

inline const Cfg& cfg() {
    static const Cfg c = parse();
    return c;
}

} // namespace miter::exp_stat_hp
