#pragma once

// MITER_EXP_BRD=deff (research switch, off by default; notes/port_fix/REPORT.md): Gemini's
// 2026-12-10 Task A2 detector (notes/gemini_handoff_2026-12-10/HANDOFF.md Entry 3,
// notes/gemfix/proto/test_entry3_taskA2.py detect_tight_x_clusters / estimate_excess_deff), with
// the gate notes/gemfix/README.md asked for: the design effect acts at levels d >= 1 and on the
// final leaves, never at the root nor on the root prior phi0.
//
// 1. Partition (target-free, once per fit): numeric columns standardized by median / (IQR / 1.349)
//    (the population SD if IQR <= 1e-12, else 1; NaN -> 0 after centring; clipped to +-10),
//    categorical columns as 0/1 mismatches; d(i, j) = sqrt(sum of squared differences / p).
//    k_ref = min(12, max(4, floor(sqrt n))); d_ref(i) = the k_ref-th smallest d(i, .) (ties by
//    row index, as numpy's stable argsort), nn_out(i) = that neighbour. i ~ j iff
//    d(i, j) <= 0.5 min(d_ref(i), d_ref(j)) and both d_ref > 1e-12 (such j is among i's
//    k_ref - 1 nearest, so only the k-NN lists are kept: O(n k) memory, O(n^2 p) time). Greedy
//    complete-linkage clusters: rows by degree (descending, ties by index); an unvisited row
//    takes its unvisited neighbours in order of distance (ties by index) while every member is
//    within max_diam = median(d_ref) of it. m = sum c^2 / sum c (Kish mean cluster size).
//    n < 20: all singletons.
// 2. Excess intraclass correlation of a level's residuals r = g - h mu_leaf, z = r / sqrt(h)
//    (centred; var_z = mean z^2): rho_in = min(1, sum_g [(sum z)^2 - sum z^2] / (var_z sum_g
//    c (c - 1))), rho_out = mean over rows of multi-row clusters of z_i z_nn_out(i) / var_z,
//    rho_ex = max(0, rho_in - max(0, rho_out)), D_eff = 1 + (m - 1) rho_ex (1 when m <= 1.05 or
//    var_z <= 1e-18). The level's phi is multiplied by D_eff.
// Under MITER_EXP_MC=shex the clusters are (class, cluster) pairs. Every loop runs in row order
// (serial): the result does not depend on the thread count.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace miter::exp_deff {

struct Partition {
    const void* key = nullptr; // the dataset it was built for
    std::size_t key_n = 0U;
    bool built = false;
    std::vector<std::int32_t> cid;   // cluster of each row
    std::vector<std::uint32_t> nn;   // the row's k_ref-th neighbour (ambient reference)
    std::vector<std::int32_t> count; // rows per cluster
    std::size_t n_g = 0U;
    double m_bar = 1.0;
};

namespace detail {

// numpy's linear-interpolation percentile of sorted finite values.
inline double pct(const std::vector<double>& v, double q) {
    const double pos = q * static_cast<double>(v.size() - 1U);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(lo + 1U, v.size() - 1U);
    return v[lo] + (pos - static_cast<double>(lo)) * (v[hi] - v[lo]);
}

} // namespace detail

/// Standardized numeric column (the prototype's Z), n values.
inline std::vector<double> standardize(const double* x, std::size_t n) {
    std::vector<double> fin;
    fin.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (std::isfinite(x[i])) {
            fin.push_back(x[i]);
        }
    }
    std::vector<double> z(n, 0.0);
    if (fin.empty()) {
        return z;
    }
    double mean = 0.0;
    for (const double v : fin) {
        mean += v;
    }
    mean /= static_cast<double>(fin.size());
    double var = 0.0;
    for (const double v : fin) {
        var += (v - mean) * (v - mean);
    }
    const double sd = std::sqrt(var / static_cast<double>(fin.size()));
    std::sort(fin.begin(), fin.end());
    const double med = detail::pct(fin, 0.5);
    const double iqr = detail::pct(fin, 0.75) - detail::pct(fin, 0.25);
    const double sc = (iqr > 1e-12) ? iqr / 1.349 : ((sd > 1e-12) ? sd : 1.0);
    for (std::size_t i = 0; i < n; ++i) {
        z[i] = std::isfinite(x[i]) ? std::clamp((x[i] - med) / sc, -10.0, 10.0) : 0.0;
    }
    return z;
}

/// The tight-X-cluster partition of n rows from row-major standardized numeric values (n x pn)
/// and row-major categorical codes (n x pc).
inline Partition build(std::size_t n, std::size_t pn, const std::vector<double>& zrm,
                       std::size_t pc, const std::vector<std::uint32_t>& crm) {
    Partition P;
    P.built = true;
    P.cid.resize(n);
    P.nn.resize(n);
    std::iota(P.cid.begin(), P.cid.end(), 0);
    std::iota(P.nn.begin(), P.nn.end(), 0U);
    P.n_g = n;
    P.count.assign(n, 1);
    P.m_bar = 1.0;
    if (n < 20U) {
        return P;
    }
    const double p_tot = static_cast<double>(std::max<std::size_t>(pn + pc, 1U));
    const auto dist = [&](std::size_t i, std::size_t j) {
        double s = 0.0;
        const double* a = zrm.data() + i * pn;
        const double* b = zrm.data() + j * pn;
        for (std::size_t c = 0; c < pn; ++c) {
            const double e = a[c] - b[c];
            s += e * e;
        }
        const std::uint32_t* ca = crm.data() + i * pc;
        const std::uint32_t* cb = crm.data() + j * pc;
        for (std::size_t c = 0; c < pc; ++c) {
            s += (ca[c] != cb[c]) ? 1.0 : 0.0;
        }
        return std::sqrt(s / p_tot);
    };
    const auto ns = static_cast<std::size_t>(std::floor(std::sqrt(static_cast<double>(n))));
    const std::size_t k_ref = std::min<std::size_t>(12U, std::max<std::size_t>(4U, ns));
    // Per row its k_ref nearest (distance, index), ascending; a sorted insertion list.
    struct Nb {
        double d;
        std::uint32_t j;
    };
    const auto less = [](const Nb& x, const Nb& y) {
        return x.d < y.d || (x.d == y.d && x.j < y.j);
    };
    std::vector<Nb> knn(n * k_ref, Nb{std::numeric_limits<double>::infinity(), 0xffffffffU});
    const auto push = [&](std::size_t i, Nb v) {
        Nb* row = knn.data() + i * k_ref;
        if (!less(v, row[k_ref - 1U])) {
            return;
        }
        std::size_t pos = k_ref - 1U;
        while (pos > 0U && less(v, row[pos - 1U])) {
            row[pos] = row[pos - 1U];
            --pos;
        }
        row[pos] = v;
    };
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1U; j < n; ++j) {
            const double d = dist(i, j);
            push(i, Nb{d, static_cast<std::uint32_t>(j)});
            push(j, Nb{d, static_cast<std::uint32_t>(i)});
        }
    }
    std::vector<double> d_ref(n);
    for (std::size_t i = 0; i < n; ++i) {
        d_ref[i] = knn[i * k_ref + k_ref - 1U].d;
        P.nn[i] = knn[i * k_ref + k_ref - 1U].j;
    }
    // Adjacency lists (within the k-NN lists, ascending distance).
    std::vector<std::vector<std::uint32_t>> adj(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!(d_ref[i] > 1e-12)) {
            continue;
        }
        for (std::size_t q = 0; q + 1U < k_ref; ++q) {
            const Nb& v = knn[i * k_ref + q];
            if (v.j >= n || !(d_ref[v.j] > 1e-12)) {
                continue;
            }
            if (v.d <= 0.5 * std::min(d_ref[i], d_ref[v.j])) {
                adj[i].push_back(v.j);
            }
        }
    }
    std::vector<double> dr_sorted(d_ref);
    std::sort(dr_sorted.begin(), dr_sorted.end());
    const double s_amb = detail::pct(dr_sorted, 0.5);
    const double max_diam = 2.0 * 0.5 * std::max(s_amb, 1e-12);
    std::vector<std::uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0U);
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        return adj[a].size() > adj[b].size();
    });
    std::vector<char> visited(n, 0);
    std::vector<std::uint32_t> members;
    std::int32_t cur = 0;
    for (const std::uint32_t i : order) {
        if (visited[i] != 0) {
            continue;
        }
        members.assign(1U, i);
        for (const std::uint32_t j : adj[i]) {
            if (visited[j] != 0) {
                continue;
            }
            bool ok = true;
            for (const std::uint32_t m : members) {
                if (!(dist(j, m) <= max_diam)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                members.push_back(j);
            }
        }
        for (const std::uint32_t m : members) {
            visited[m] = 1;
            P.cid[m] = cur;
        }
        ++cur;
    }
    P.n_g = static_cast<std::size_t>(cur);
    P.count.assign(P.n_g, 0);
    for (std::size_t i = 0; i < n; ++i) {
        ++P.count[static_cast<std::size_t>(P.cid[i])];
    }
    double s1 = 0.0;
    double s2 = 0.0;
    for (const std::int32_t c : P.count) {
        s1 += c;
        s2 += static_cast<double>(c) * c;
    }
    P.m_bar = s2 / std::max(s1, 1.0);
    return P;
}

/// D_eff of one level from the per-(class, row) standardized residuals z (size mck * n, NaN = the
/// row is not in the level's sample).
inline double excess_deff(const Partition& P, std::size_t n, std::size_t mck,
                          const std::vector<double>& zr) {
    if (!P.built || P.n_g == 0U) {
        return 1.0;
    }
    const std::size_t G = P.n_g;
    std::vector<double> cnt(mck * G, 0.0);
    double mean = 0.0;
    double m = 0.0;
    for (std::size_t k = 0; k < mck; ++k) {
        for (std::size_t i = 0; i < n; ++i) {
            const double v = zr[k * n + i];
            if (std::isnan(v)) {
                continue;
            }
            cnt[k * G + static_cast<std::size_t>(P.cid[i])] += 1.0;
            mean += v;
            m += 1.0;
        }
    }
    if (!(m > 0.0)) {
        return 1.0;
    }
    double s1 = 0.0;
    double s2 = 0.0;
    for (const double c : cnt) {
        s1 += c;
        s2 += c * c;
    }
    const double m_bar = s2 / std::max(s1, 1.0);
    if (m_bar <= 1.05) {
        return 1.0;
    }
    mean /= m;
    double var = 0.0;
    std::vector<double> gs(mck * G, 0.0);
    std::vector<double> gs2(mck * G, 0.0);
    for (std::size_t k = 0; k < mck; ++k) {
        for (std::size_t i = 0; i < n; ++i) {
            const double v = zr[k * n + i];
            if (std::isnan(v)) {
                continue;
            }
            const double c = v - mean;
            var += c * c;
            const std::size_t g = k * G + static_cast<std::size_t>(P.cid[i]);
            gs[g] += c;
            gs2[g] += c * c;
        }
    }
    var /= m;
    if (!(var > 1e-18)) {
        return 1.0;
    }
    double num = 0.0;
    double den = 0.0;
    for (std::size_t g = 0; g < mck * G; ++g) {
        num += gs[g] * gs[g] - gs2[g];
        den += cnt[g] * (cnt[g] - 1.0);
    }
    den *= var;
    const double rho_in = (den > 1e-12) ? std::min(1.0, num / den) : 0.0;
    double so = 0.0;
    double no = 0.0;
    for (std::size_t k = 0; k < mck; ++k) {
        for (std::size_t i = 0; i < n; ++i) {
            const double v = zr[k * n + i];
            if (std::isnan(v) || !(cnt[k * G + static_cast<std::size_t>(P.cid[i])] > 1.0)) {
                continue;
            }
            const double w = zr[k * n + P.nn[i]];
            if (std::isnan(w)) {
                continue;
            }
            so += (v - mean) * (w - mean);
            no += 1.0;
        }
    }
    const double rho_out = (no > 0.0) ? (so / no) / var : 0.0;
    const double rho_ex = std::max(0.0, rho_in - std::max(0.0, rho_out));
    return 1.0 + (m_bar - 1.0) * rho_ex;
}

} // namespace miter::exp_deff
