#include "core/exp_groups.hpp"

#include <stdexcept>
#include <string>

namespace miter::exp_groups {

void validate_ablation_env() {
    const char* v = std::getenv("MITER_EXP_GT_ABL"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0') {
        return;
    }
    const std::string s(v);
    std::size_t p = 0U;
    while (p <= s.size()) {
        const std::size_t e = s.find(',', p);
        const std::string tok = s.substr(p, (e == std::string::npos) ? std::string::npos : e - p);
        if (tok != "noctr" && tok != "nonoise" && tok != "noflip") {
            throw std::invalid_argument("MITER_EXP_GT_ABL: unknown token '" + tok +
                                        "' (expected a comma list of noctr, nonoise, noflip)");
        }
        if (e == std::string::npos) {
            break;
        }
        p = e + 1U;
    }
}

namespace {

// Counting sort of positions t by key[t] < n_keys into sc.sorted_t; sc.bucket_start gets the
// n_keys + 1 offsets.
template <class KeyFn>
void sort_by_key(std::size_t n_root, std::size_t n_keys, KeyFn key, GrpScratch& sc) {
    sc.bucket_start.assign(n_keys + 1U, 0U);
    for (std::size_t t = 0; t < n_root; ++t) {
        ++sc.bucket_start[key(t) + 1U];
    }
    for (std::size_t k = 0; k < n_keys; ++k) {
        sc.bucket_start[k + 1U] += sc.bucket_start[k];
    }
    sc.touched.assign(sc.bucket_start.begin(), sc.bucket_start.end() - 1); // cursors
    for (std::size_t t = 0; t < n_root; ++t) {
        sc.sorted_t[sc.touched[key(t)]++] = static_cast<std::uint32_t>(t);
    }
    sc.touched.clear();
}

} // namespace

void grp_sweep(const std::uint8_t* col, const std::uint32_t* rows, std::size_t n_root,
               bool is_contiguous, const std::uint8_t* leaf_ids, const float* h_seq,
               const std::uint32_t* grp_seq, std::size_t n_leaves, std::size_t stride,
               const std::uint8_t* order, std::size_t n_order, std::size_t nan_bin, GrpScratch& sc,
               GrpBin* out) {
    const std::size_t n_cells = n_leaves * stride;
    for (std::size_t c = 0; c < n_cells; ++c) {
        out[c] = GrpBin{};
    }
    const auto bin_of = [&](std::size_t t) -> std::size_t {
        return col[is_contiguous ? t : rows[t]];
    };
    sort_by_key(
        n_root, n_cells,
        [&](std::size_t t) { return static_cast<std::size_t>(leaf_ids[t]) * stride + bin_of(t); },
        sc);
    const bool has_nan = nan_bin < stride;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        const std::size_t c0 = l * stride;
        const std::uint32_t r0 = sc.bucket_start[c0];
        const std::uint32_t r1 = sc.bucket_start[c0 + stride];
        if (r1 - r0 < 2U) {
            continue;
        }
        // Pass 1: each group's H in the leaf (and in its NaN bin); each bin's own pair mass.
        sc.touched.clear();
        for (std::size_t b = 0; b < stride; ++b) {
            const std::uint32_t s0 = sc.bucket_start[c0 + b];
            const std::uint32_t s1 = sc.bucket_start[c0 + b + 1U];
            double ms = 0.0;
            for (std::uint32_t s = s0; s < s1; ++s) {
                const std::uint32_t t = sc.sorted_t[s];
                const std::uint32_t k = grp_seq[t];
                const auto h = static_cast<double>(h_seq[t]);
                if (sc.mark[k] == 0U) {
                    sc.touched.push_back(k);
                    sc.mark[k] = 1U;
                }
                ms += 2.0 * sc.h_bin[k] * h;
                sc.h_bin[k] += h;
                sc.h_leaf[k] += h;
                if (has_nan && b == nan_bin) {
                    sc.h_nan[k] += h;
                }
            }
            for (std::uint32_t s = s0; s < s1; ++s) {
                sc.h_bin[grp_seq[sc.sorted_t[s]]] = 0.0;
            }
            out[c0 + b].ms = ms;
        }
        // Pass 2: the per-row channels x and z (order-free).
        for (std::size_t b = 0; b < stride; ++b) {
            double x = 0.0;
            double z = 0.0;
            for (std::uint32_t s = sc.bucket_start[c0 + b]; s < sc.bucket_start[c0 + b + 1U]; ++s) {
                const std::uint32_t t = sc.sorted_t[s];
                const std::uint32_t k = grp_seq[t];
                const auto h = static_cast<double>(h_seq[t]);
                x += h * (sc.h_leaf[k] - h);
                if (has_nan && b != nan_bin) {
                    z += h * sc.h_nan[k];
                }
            }
            out[c0 + b].x = x;
            out[c0 + b].z = z;
        }
        // Pass 3: dm along the order.
        const std::size_t n_ord = (order == nullptr) ? stride : n_order;
        for (std::size_t j = 0; j < n_ord; ++j) {
            const std::size_t b = (order == nullptr) ? j : order[j];
            if (b >= stride) {
                continue;
            }
            double dm = 0.0;
            for (std::uint32_t s = sc.bucket_start[c0 + b]; s < sc.bucket_start[c0 + b + 1U]; ++s) {
                const std::uint32_t t = sc.sorted_t[s];
                const std::uint32_t k = grp_seq[t];
                const auto h = static_cast<double>(h_seq[t]);
                dm += 2.0 * sc.h_run[k] * h;
                sc.h_run[k] += h;
            }
            out[c0 + b].dm = dm;
        }
        for (const std::uint32_t k : sc.touched) {
            sc.h_leaf[k] = 0.0;
            sc.h_nan[k] = 0.0;
            sc.h_run[k] = 0.0;
            sc.mark[k] = 0U;
        }
        sc.touched.clear();
    }
}

double level_tau2(const float* g_seq, const float* h_seq, const std::uint32_t* grp_seq,
                  const std::uint8_t* leaf_ids, std::size_t n_root, std::size_t n_leaves,
                  const double* leaf_g, const double* leaf_h, GrpScratch& sc, double* leaf_m) {
    sort_by_key(
        n_root, n_leaves, [&](std::size_t t) { return static_cast<std::size_t>(leaf_ids[t]); }, sc);
    // h_run: running H of the group; h_bin: running residual sum R of the group.
    double num = 0.0;
    double den = 0.0;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        leaf_m[l] = 0.0;
        const std::uint32_t r0 = sc.bucket_start[l];
        const std::uint32_t r1 = sc.bucket_start[l + 1U];
        if (r1 - r0 < 2U || !(leaf_h[l] > 0.0)) {
            continue;
        }
        const double mu = leaf_g[l] / leaf_h[l];
        double m = 0.0;
        double cross = 0.0;
        for (std::uint32_t s = r0; s < r1; ++s) {
            const std::uint32_t t = sc.sorted_t[s];
            const std::uint32_t k = grp_seq[t];
            const auto h = static_cast<double>(h_seq[t]);
            const double r = static_cast<double>(g_seq[t]) - h * mu;
            m += 2.0 * sc.h_run[k] * h;
            cross += 2.0 * sc.h_bin[k] * r;
            sc.h_run[k] += h;
            sc.h_bin[k] += r;
        }
        for (std::uint32_t s = r0; s < r1; ++s) {
            const std::uint32_t k = grp_seq[sc.sorted_t[s]];
            sc.h_run[k] = 0.0;
            sc.h_bin[k] = 0.0;
        }
        leaf_m[l] = m;
        num += cross;
        den += m;
    }
    if (!(den > 0.0) || !(num > 0.0)) {
        return 0.0;
    }
    return num / den;
}

} // namespace miter::exp_groups
