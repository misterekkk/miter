#pragma once

// MITER_PROF=1: lightweight fit phase profiler (zero overhead beyond one predicted branch when
// unset). Accumulates wall nanoseconds across the fit and prints one summary line to stderr.
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace miter::exp_prof {

inline bool enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("MITER_PROF"); // NOLINT(concurrency-mt-unsafe)
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

struct Stats {
    std::atomic<std::uint64_t> axis_ns{0U};
    std::atomic<std::uint64_t> cat_hist_ns{0U};
    std::atomic<std::uint64_t> cat_anova_ns{0U};
    std::atomic<std::uint64_t> cat_comb_ns{0U};
    std::atomic<std::uint64_t> oblique_ns{0U};
    std::atomic<std::uint64_t> ctr_ns{0U};
    std::atomic<std::uint64_t> pair_ns{0U};
    std::atomic<std::uint64_t> wy_shadows_ns{0U};
    std::atomic<std::uint64_t> leaf_bp_newton_ns{0U};
    std::atomic<std::uint64_t> mcr6_basis_ns{0U};
    std::atomic<std::uint64_t> mcr6_leaves_ns{0U};
    std::atomic<std::uint64_t> mcr6_damp_ns{0U};
    std::atomic<std::uint64_t> grow_total_ns{0U};
    std::atomic<std::uint64_t> total_ns{0U};
    std::atomic<std::size_t> n_trees{0U};
    std::atomic<std::size_t> cat_comb_calls{0U};
    std::atomic<std::size_t> cat_anova_calls{0U};
    std::atomic<std::size_t> bp_newton_leaves{0U};

    void reset() noexcept {
        axis_ns.store(0U, std::memory_order_relaxed);
        cat_hist_ns.store(0U, std::memory_order_relaxed);
        cat_anova_ns.store(0U, std::memory_order_relaxed);
        cat_comb_ns.store(0U, std::memory_order_relaxed);
        oblique_ns.store(0U, std::memory_order_relaxed);
        ctr_ns.store(0U, std::memory_order_relaxed);
        pair_ns.store(0U, std::memory_order_relaxed);
        wy_shadows_ns.store(0U, std::memory_order_relaxed);
        leaf_bp_newton_ns.store(0U, std::memory_order_relaxed);
        mcr6_basis_ns.store(0U, std::memory_order_relaxed);
        mcr6_leaves_ns.store(0U, std::memory_order_relaxed);
        mcr6_damp_ns.store(0U, std::memory_order_relaxed);
        grow_total_ns.store(0U, std::memory_order_relaxed);
        total_ns.store(0U, std::memory_order_relaxed);
        n_trees.store(0U, std::memory_order_relaxed);
        cat_comb_calls.store(0U, std::memory_order_relaxed);
        cat_anova_calls.store(0U, std::memory_order_relaxed);
        bp_newton_leaves.store(0U, std::memory_order_relaxed);
    }

    void report(const char* tag) const noexcept {
        if (!enabled()) {
            return;
        }
        const auto ms = [](const std::atomic<std::uint64_t>& v) {
            return static_cast<double>(v.load(std::memory_order_relaxed)) * 1e-6;
        };
        const std::size_t nt_u = n_trees.load(std::memory_order_relaxed);
        const double nt = static_cast<double>(nt_u > 0U ? nt_u : 1U);
        (void)std::fprintf(
            stderr,
            "MITER_PROF tag=%s trees=%zu total_ms=%.2f ms_per_tree=%.4f "
            "grow=%.2f axis=%.2f cat_hist=%.2f cat_anova=%.2f(n=%zu) cat_comb=%.2f(n=%zu) "
            "oblique=%.2f ctr=%.2f pair=%.2f wy_shadows=%.2f "
            "leaf_bp_newton=%.2f(n=%zu) mcr6_basis=%.2f mcr6_leaves=%.2f mcr6_damp=%.2f\n",
            tag, nt_u, ms(total_ns), ms(total_ns) / nt, ms(grow_total_ns), ms(axis_ns),
            ms(cat_hist_ns), ms(cat_anova_ns), cat_anova_calls.load(std::memory_order_relaxed),
            ms(cat_comb_ns), cat_comb_calls.load(std::memory_order_relaxed), ms(oblique_ns),
            ms(ctr_ns), ms(pair_ns), ms(wy_shadows_ns), ms(leaf_bp_newton_ns),
            bp_newton_leaves.load(std::memory_order_relaxed), ms(mcr6_basis_ns),
            ms(mcr6_leaves_ns), ms(mcr6_damp_ns));
        (void)std::fflush(stderr);
    }
};

inline Stats& global() noexcept {
    static Stats s;
    return s;
}

class ScopedTimer {
public:
    explicit ScopedTimer(std::atomic<std::uint64_t>& acc) noexcept
        : acc_(acc), on_(enabled()), t0_(on_ ? std::chrono::steady_clock::now()
                                              : std::chrono::steady_clock::time_point{}) {}
    ~ScopedTimer() noexcept {
        if (on_) {
            const auto dt = std::chrono::steady_clock::now() - t0_;
            acc_.fetch_add(static_cast<std::uint64_t>(
                               std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count()),
                           std::memory_order_relaxed);
        }
    }
    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer& operator=(const ScopedTimer&) = delete;

private:
    std::atomic<std::uint64_t>& acc_;
    bool on_;
    std::chrono::steady_clock::time_point t0_;
};

} // namespace miter::exp_prof
