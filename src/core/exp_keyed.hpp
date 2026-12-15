#pragma once

// Research switch MITER_EXP_KEYED (R6 port, notes/astra_fix_r6/SPEC_CPP.md "Keyed lever 2",
// reference notes/astra_fix_r6/proto/r6/keyed.py): the scalar projected null for grouped or
// temporal rows.
//
// Plain idea: the RELAY/WY null shuffles rows, which pretends that rows are independent. When rows
// come in groups (one patient, many visits) or in time (eras), a shuffle breaks that dependence and
// makes noise look like signal. The projected null instead keeps every row's residual r_i = g_i -
// mu_l h_i (mu_l = G_l / H_l of the row's parent leaf) and flips its sign together with its whole
// group (or a whole block of consecutive eras, block length from the Politis-White rule), then
// projects back so that every parent's gradient total is unchanged: gp_i = z_i + h_i (mu_l - sum_l
// z / H_l).
//
// Wiring (exp/v4-keyed, notes/port_v4/KEYED_PORT.md): fit(groups=) / fit(time=) put the keys on the
// Dataset; with MITER_EXP_BRD=raw / wy the RELAY RAW within-parent permutations and the WY shadow
// permutations become these draws (symmetric_tree.cpp), when keyed_active() holds. The draws use
// splitmix64, not NumPy's PCG64, so seeded paths differ from the prototype (distributional parity
// only).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace miter::exp_keyed {

enum class KeyKind : std::uint8_t { kOff, kGroup, kTime };

/// MITER_EXP_KEYED (ablation of the keyed null): unset, "" or "auto" = keys given to fit() use the
/// projected null (kAuto); "iid" = keys given, null kept IID (the row permutations of an unkeyed
/// fit; the other key mechanisms stay on).
enum class NullMode : std::uint8_t { kAuto, kIid };
inline NullMode null_mode_from_env() {
    const char* v = std::getenv("MITER_EXP_KEYED"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "auto") {
        return NullMode::kAuto;
    }
    if (std::string(v) == "iid") {
        return NullMode::kIid;
    }
    throw std::invalid_argument("MITER_EXP_KEYED: expected auto or iid, got " + std::string(v));
}

/// Politis-White style automatic block length for a series of era means (proto r4 politis_white_L):
/// one for T < 12, a constant series or a zero bandwidth; else round-half-even of (2 G^2 T /
/// D)^(1/3) clipped to [1, max(1, T/10)].
inline std::size_t pw_block_length(const std::vector<double>& era) {
    const std::size_t T = era.size();
    if (T < 12U) {
        return 1U;
    }
    const double Td = static_cast<double>(T);
    double mean = 0.0;
    for (const double v : era) {
        mean += v;
    }
    mean /= Td;
    std::vector<double> x(T);
    for (std::size_t t = 0; t < T; ++t) {
        x[t] = era[t] - mean;
    }
    double g0 = 0.0;
    for (const double v : x) {
        g0 += v * v;
    }
    g0 /= Td;
    if (g0 <= 1e-18) {
        return 1U;
    }
    const auto k_max =
        std::max<std::size_t>(5U, static_cast<std::size_t>(std::floor(std::sqrt(Td))));
    const auto k_n =
        std::max<std::size_t>(5U, static_cast<std::size_t>(std::ceil(std::sqrt(std::log(Td)))));
    const std::size_t max_lag = std::min(T - 2U, k_max + k_n);
    std::vector<double> gam(max_lag + 1U, 0.0);
    for (std::size_t k = 0; k <= max_lag; ++k) {
        double s = 0.0;
        for (std::size_t t = 0; t + k < T; ++t) {
            s += x[t] * x[t + k];
        }
        gam[k] = s / Td;
    }
    const double thr = 2.0 * std::sqrt(std::log(Td) / Td);
    std::size_t m_hat = max_lag;
    const std::size_t m_end = max_lag + 1U > k_n ? max_lag + 1U - k_n : 0U;
    for (std::size_t m = 0; m < std::max<std::size_t>(1U, m_end); ++m) {
        bool all_small = true;
        for (std::size_t j = m; j < std::min(m + k_n, max_lag + 1U); ++j) {
            if (std::abs(gam[j] / g0) >= thr) {
                all_small = false;
                break;
            }
        }
        if (all_small) {
            m_hat = m;
            break;
        }
    }
    if (m_hat == 0U) {
        return 1U;
    }
    const std::size_t M = std::min({2U * m_hat, T / 4U, max_lag});
    if (M < 1U) {
        return 1U;
    }
    double G = 0.0;
    double Dsum = 0.0;
    for (std::size_t k = 1; k <= M; ++k) {
        const double kd = static_cast<double>(k);
        const double lam = std::min(1.0, 2.0 * std::max(0.0, 1.0 - kd / static_cast<double>(M)));
        G += lam * kd * gam[k];
        Dsum += lam * gam[k];
    }
    G *= 2.0;
    const double D = 2.0 * (g0 + 2.0 * Dsum) * (g0 + 2.0 * Dsum);
    if (D <= 1e-18) {
        return 1U;
    }
    const double l_star =
        std::nearbyint(std::cbrt(2.0 * G * G / D * Td)); // ties to even, as Python round
    const std::size_t cap = std::max<std::size_t>(1U, T / 10U);
    if (!(l_star >= 1.0)) {
        return 1U;
    }
    return std::min(static_cast<std::size_t>(l_star), cap);
}

/// Dense unit ids (sorted unique keys -> 0..U-1), as np.unique(..., return_inverse=True).
inline std::vector<std::uint32_t> dense_ids(const std::vector<double>& keys, std::size_t& n_units) {
    std::vector<double> u(keys);
    for (const double k : u) {
        if (std::isnan(k)) {
            throw std::invalid_argument("MITER_EXP_KEYED: missing key");
        }
    }
    std::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
    n_units = u.size();
    std::vector<std::uint32_t> inv(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) {
        inv[i] =
            static_cast<std::uint32_t>(std::lower_bound(u.begin(), u.end(), keys[i]) - u.begin());
    }
    return inv;
}

/// True when the keys support a keyed null (SPEC: >= 4 groups and not all singletons; >= 12 eras);
/// otherwise the caller keeps the IID permutation null.
inline bool keyed_active(KeyKind kind, std::size_t n_units, std::size_t n_rows) {
    if (kind == KeyKind::kGroup) {
        return n_units >= 4U && n_units < n_rows;
    }
    if (kind == KeyKind::kTime) {
        return n_units >= 12U;
    }
    return false;
}

/// One parent level's projected null (keyed.py prepare/draw). Built once per refreshed level from
/// the observed g, h and parent ids; draw() fills gp (hp = h) and the residual-square channel q.
class ProjectedNull {
public:
    ProjectedNull(KeyKind kind, const std::vector<std::uint32_t>& unit, std::size_t n_units,
                  const std::vector<double>& g, const std::vector<double>& h,
                  const std::vector<std::uint32_t>& leaf, std::size_t n_leaves)
        : kind_(kind), unit_(unit), n_units_(n_units), h_(h), leaf_(leaf), H_(n_leaves, 0.0),
          G_(n_leaves, 0.0), mu_(n_leaves, 0.0), r_(g.size()) {
        const std::size_t n = g.size();
        if (kind == KeyKind::kOff || unit.size() != n || h.size() != n || leaf.size() != n ||
            n_units == 0U) {
            throw std::invalid_argument("MITER_EXP_KEYED: invalid keys");
        }
        std::vector<std::size_t> cnt(n_leaves, 0U);
        for (std::size_t i = 0; i < n; ++i) {
            H_[leaf[i]] += h[i];
            G_[leaf[i]] += g[i];
            ++cnt[leaf[i]];
        }
        for (std::size_t l = 0; l < n_leaves; ++l) {
            if (cnt[l] > 0U && !(H_[l] > 0.0)) {
                throw std::invalid_argument("MITER_EXP_KEYED: nonpositive leaf curvature");
            }
            mu_[l] = H_[l] > 0.0 ? G_[l] / H_[l] : 0.0;
        }
        for (std::size_t i = 0; i < n; ++i) {
            r_[i] = g[i] - mu_[leaf[i]] * h[i];
        }
        if (kind == KeyKind::kTime) {
            std::vector<double> sum(n_units, 0.0);
            std::vector<double> c(n_units, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                sum[unit[i]] += r_[i];
                c[unit[i]] += 1.0;
            }
            for (std::size_t t = 0; t < n_units; ++t) {
                sum[t] = c[t] > 0.0 ? sum[t] / c[t] : 0.0;
            }
            block_ = pw_block_length(sum);
        }
    }

    [[nodiscard]] std::size_t block_length() const { return block_; }
    [[nodiscard]] const std::vector<double>& leaf_g() const { return G_; }

    /// SPEC: |sum_l gp - G_l| <= 1e-12 sum_l |g| for every parent l (in double, before any cast).
    [[nodiscard]] bool conserves(const std::vector<double>& gp) const {
        std::vector<double> s(G_.size(), 0.0);
        std::vector<double> a(G_.size(), 0.0);
        for (std::size_t i = 0; i < gp.size(); ++i) {
            s[leaf_[i]] += gp[i];
            a[leaf_[i]] += std::abs(r_[i] + mu_[leaf_[i]] * h_[i]);
        }
        for (std::size_t l = 0; l < G_.size(); ++l) {
            if (std::abs(s[l] - G_[l]) > 1e-12 * a[l] + 1e-300) {
                return false;
            }
        }
        return true;
    }
    [[nodiscard]] const std::vector<double>& residual() const { return r_; }

    /// One null draw with stream state `state` (splitmix64). gp conserves every parent's total G_l.
    void draw(std::uint64_t& state, std::vector<double>& gp, std::vector<double>& q) const {
        const std::size_t n = r_.size();
        std::vector<double> sign;
        std::size_t phase = 0U;
        if (kind_ == KeyKind::kTime) {
            phase = static_cast<std::size_t>(next(state) % block_);
            sign.resize((n_units_ + block_ - 1U) / block_ + 1U);
        } else {
            sign.resize(n_units_);
        }
        for (double& s : sign) {
            s = (next(state) & 1U) != 0U ? 1.0 : -1.0;
        }
        std::vector<double> z(n);
        std::vector<double> zsum(H_.size(), 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t u =
                kind_ == KeyKind::kTime ? ((unit_[i] + phase) % n_units_) / block_ : unit_[i];
            z[i] = sign[u] * r_[i];
            zsum[leaf_[i]] += z[i];
        }
        gp.resize(n);
        q.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t l = leaf_[i];
            const double shift = H_[l] > 0.0 ? mu_[l] - zsum[l] / H_[l] : 0.0;
            gp[i] = z[i] + h_[i] * shift;
            const double e = gp[i] - mu_[l] * h_[i];
            q[i] = e * e;
        }
    }

private:
    static std::uint64_t next(std::uint64_t& s) {
        s += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = s;
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }

    KeyKind kind_;
    std::vector<std::uint32_t> unit_;
    std::size_t n_units_;
    std::vector<double> h_;
    std::vector<std::uint32_t> leaf_;
    std::vector<double> H_;
    std::vector<double> G_;
    std::vector<double> mu_;
    std::vector<double> r_;
    std::size_t block_ = 1U;
};

} // namespace miter::exp_keyed
