#pragma once

// Experiment gate (experiment only): restricts the MITER_EXP_E26 / MITER_EXP_E27 switches to the
// fits a change claims (METHODOLOGY_v2 §4 rule 4: outside its gate a gated change is
// bit-identical).
//
// MITER_EXP_GATE = "<kinds>:<max rows>", unset or empty = no gate (the switches act on every fit):
//   kinds  bin (binary only), mc (multiclass only), clf (binary and multiclass) or all;
//   rows   the switches act only when the training rows of the fit are <= this number.
// Example: MITER_EXP_GATE=bin:1000. Outside the gate, the fit runs as if both switches were unset.
//
// fit_booster opens or closes the gate at its start (ExpGateScope). The state is process-wide:
// fits that run concurrently in threads of one process must share the same gate decision.

#include "miter/model.hpp"

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace miter {

struct ExpGate {
    bool on = false;    // a gate is configured
    bool binary = true; // kinds admitted
    bool multiclass = false;
    bool regression = false;
    std::size_t max_rows = 0U;

    bool admits(Objective objective, std::size_t n_rows) const noexcept {
        if (!on) {
            return true;
        }
        const bool kind_ok = (objective == Objective::Binary && binary) ||
                             (objective == Objective::Multiclass && multiclass) ||
                             (objective == Objective::Regression && regression);
        return kind_ok && n_rows <= max_rows;
    }
};

inline ExpGate parse_exp_gate(const char* raw) {
    ExpGate g;
    if (raw == nullptr || *raw == '\0') {
        return g;
    }
    const std::string s(raw);
    const std::size_t colon = s.find(':');
    if (colon == std::string::npos || colon + 1U >= s.size()) {
        throw std::invalid_argument("MITER_EXP_GATE must be <bin|mc|clf|all>:<max rows>, got " + s);
    }
    const std::string kinds = s.substr(0, colon);
    if (kinds == "bin") {
        g.binary = true;
    } else if (kinds == "mc") {
        g.binary = false;
        g.multiclass = true;
    } else if (kinds == "clf") {
        g.multiclass = true;
    } else if (kinds == "all") {
        g.multiclass = true;
        g.regression = true;
    } else {
        throw std::invalid_argument("Unknown MITER_EXP_GATE kinds: " + kinds);
    }
    const std::string rows = s.substr(colon + 1U);
    if (rows.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("MITER_EXP_GATE max rows must be a non-negative integer: " +
                                    rows);
    }
    g.on = true;
    g.max_rows = static_cast<std::size_t>(std::stoull(rows));
    return g;
}

inline const ExpGate& exp_gate() {
    static const ExpGate gate = parse_exp_gate(std::getenv("MITER_EXP_GATE"));
    return gate;
}

inline std::atomic<bool>& exp_gate_open() {
    static std::atomic<bool> open{true};
    return open;
}

// Opens the gate for one fit (when it admits the fit) and reopens it afterwards.
class ExpGateScope {
public:
    ExpGateScope(Objective objective, std::size_t n_rows) {
        exp_gate_open().store(exp_gate().admits(objective, n_rows), std::memory_order_relaxed);
    }
    ~ExpGateScope() { exp_gate_open().store(true, std::memory_order_relaxed); }
    ExpGateScope(const ExpGateScope&) = delete;
    ExpGateScope& operator=(const ExpGateScope&) = delete;
    ExpGateScope(ExpGateScope&&) = delete;
    ExpGateScope& operator=(ExpGateScope&&) = delete;
};

inline bool exp_gate_is_open() noexcept {
    return exp_gate_open().load(std::memory_order_relaxed);
}

} // namespace miter
