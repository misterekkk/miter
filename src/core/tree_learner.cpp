#include "core/tree_learner.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <vector>

#include "core/categorical.hpp"
#include "core/ctr.hpp"
#include "core/exp_mvs.hpp"
#include "core/exp_noise.hpp"
#include "core/rng.hpp"
#include "data/quantizer.hpp"
#include "model/evaluator.hpp"
#include "util/threading.hpp"

namespace miter {

namespace {

// RNG purpose ids (0 is used by oblique candidates, 3 by extra_trees axis thresholds).
constexpr std::uint64_t kPurposeFeatureFraction = 1U;
constexpr std::uint64_t kPurposeBagging = 2U;

// Number of items kept for a fraction in (0, 1]: round(total * fraction), at least 1.
std::size_t fraction_count(std::size_t total, double fraction) noexcept {
    const auto k = static_cast<std::size_t>(std::llround(static_cast<double>(total) * fraction));
    return std::min(total, std::max<std::size_t>(1U, k));
}

// Exact-size sample without replacement (selection sampling over a single counter-based stream
// keyed by (random_state, tree_index, 0, 0, purpose)); bag rows ascending in row_indices[0, n_bag),
// the remaining rows ascending in oob_rows. Returns n_bag.
std::uint32_t draw_bag(const Params& params, std::size_t tree_index, std::size_t n,
                       std::uint32_t* bag, std::vector<std::uint32_t>& oob) {
    const std::size_t n_bag = fraction_count(n, params.bagging_fraction);
    CounterRng rng(params.random_state, static_cast<std::uint64_t>(tree_index), 0U, 0U,
                   kPurposeBagging);
    oob.clear();
    std::size_t needed = n_bag;
    std::size_t taken = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t remaining = n - i;
        if (needed > 0U &&
            rng.next_uniform01() * static_cast<double>(remaining) < static_cast<double>(needed)) {
            bag[taken++] = static_cast<std::uint32_t>(i);
            --needed;
        } else {
            oob.push_back(static_cast<std::uint32_t>(i));
        }
    }
    return static_cast<std::uint32_t>(taken);
}

// Per-tree feature subset (Fisher-Yates prefix over the active features, keyed by
// (random_state, tree_index, 0, 0, purpose)); narrows the layout's active lists and the oblique
// projection pool. Selected features keep ascending order, so iteration order is deterministic.
void select_features(const Params& params, std::size_t tree_index, TreeWorkspace& ws) {
    const auto& all = ws.base_active_features;
    const std::size_t k = fraction_count(all.size(), params.feature_fraction);
    std::vector<std::uint32_t>& perm = ws.feature_perm;
    std::copy(all.begin(), all.end(), perm.begin());
    CounterRng rng(params.random_state, static_cast<std::uint64_t>(tree_index), 0U, 0U,
                   kPurposeFeatureFraction);
    for (std::size_t i = 0; i < k; ++i) {
        const std::size_t j = i + static_cast<std::size_t>(rng.next_u64() % (perm.size() - i));
        std::swap(perm[i], perm[j]);
    }
    std::fill(ws.feature_selected.begin(), ws.feature_selected.end(), std::uint8_t{0});
    for (std::size_t i = 0; i < k; ++i) {
        ws.feature_selected[perm[i]] = 1U;
    }
    auto narrow = [&](const std::vector<std::uint32_t>& src, std::vector<std::uint32_t>& dst) {
        dst.clear();
        for (const std::uint32_t f : src) {
            if (ws.feature_selected[f] != 0U) {
                dst.push_back(f);
            }
        }
    };
    narrow(ws.base_active_features, ws.layout.active_features);
    narrow(ws.base_active_num_features, ws.layout.active_num_features);
    narrow(ws.base_active_cat_features, ws.layout.active_cat_features);
    ws.oblique.restrict_pool(ws.feature_selected, params);
}

struct SplitChoice {
    NodeKind kind = NodeKind::Leaf;
    double gain = -std::numeric_limits<double>::infinity();
    bool valid = false;
    AxisSplitCandidate axis;
    CatSplitCandidate cat;
    ObliqueSplitCandidate oblique;
};

struct LeafState {
    std::uint32_t node_id = 0;
    std::uint32_t start = 0;
    std::uint32_t end = 0;
    int depth = 0;
    bool gh_packed = false;
    std::size_t hist_slot = 0;
    double g_sum = 0.0;
    double h_sum = 0.0;
    SplitChoice split;
};

void sum_leaf_stats(const std::uint32_t* rows, std::uint32_t start, std::uint32_t end,
                    const float* g, const float* h, int n_jobs, TreeWorkspace& ws, double& g_sum,
                    double& h_sum) noexcept {
    const std::size_t n_leaf = static_cast<std::size_t>(end - start);
    const std::size_t n_chunks = (n_leaf + kDetChunkRows - 1U) / kDetChunkRows;
    if (n_chunks <= 1U) {
        double gs = 0.0;
        double hs = 0.0;
        for (std::uint32_t t = start; t < end; ++t) {
            const std::uint32_t r = rows[t];
            gs += static_cast<double>(g[r]);
            hs += static_cast<double>(h[r]);
        }
        g_sum = gs;
        h_sum = hs;
        return;
    }

    const int n_threads = resolve_num_threads(n_jobs);
    const bool use_omp = (n_threads > 1) && (n_leaf >= 32768U);
    if (use_omp) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
            const auto cu = static_cast<std::size_t>(c);
            const std::size_t t0 = static_cast<std::size_t>(start) + cu * kDetChunkRows;
            const std::size_t t1 = std::min(t0 + kDetChunkRows, static_cast<std::size_t>(end));
            double gs = 0.0;
            double hs = 0.0;
            for (std::size_t t = t0; t < t1; ++t) {
                const std::uint32_t r = rows[t];
                gs += static_cast<double>(g[r]);
                hs += static_cast<double>(h[r]);
            }
            ws.chunk_g[cu] = gs;
            ws.chunk_h[cu] = hs;
        }
    } else {
        for (std::size_t c = 0; c < n_chunks; ++c) {
            const std::size_t t0 = static_cast<std::size_t>(start) + c * kDetChunkRows;
            const std::size_t t1 = std::min(t0 + kDetChunkRows, static_cast<std::size_t>(end));
            double gs = 0.0;
            double hs = 0.0;
            for (std::size_t t = t0; t < t1; ++t) {
                const std::uint32_t r = rows[t];
                gs += static_cast<double>(g[r]);
                hs += static_cast<double>(h[r]);
            }
            ws.chunk_g[c] = gs;
            ws.chunk_h[c] = hs;
        }
    }

    double gs = 0.0;
    double hs = 0.0;
    for (std::size_t c = 0; c < n_chunks; ++c) {
        gs += ws.chunk_g[c];
        hs += ws.chunk_h[c];
    }
    g_sum = gs;
    h_sum = hs;
}

void sum_leaf_stats_contiguous(const float* g_leaf, const float* h_leaf, std::size_t n_leaf,
                               int n_jobs, TreeWorkspace& ws, double& g_sum,
                               double& h_sum) noexcept {
    const std::size_t n_chunks = (n_leaf + kDetChunkRows - 1U) / kDetChunkRows;
    if (n_chunks <= 1U) {
        double gs = 0.0;
        double hs = 0.0;
        for (std::size_t t = 0; t < n_leaf; ++t) {
            gs += static_cast<double>(g_leaf[t]);
            hs += static_cast<double>(h_leaf[t]);
        }
        g_sum = gs;
        h_sum = hs;
        return;
    }

    const int n_threads = resolve_num_threads(n_jobs);
    const bool use_omp = (n_threads > 1) && (n_leaf >= 32768U);
    if (use_omp) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
            const auto cu = static_cast<std::size_t>(c);
            const std::size_t t0 = cu * kDetChunkRows;
            const std::size_t t1 = std::min(t0 + kDetChunkRows, n_leaf);
            double gs = 0.0;
            double hs = 0.0;
            for (std::size_t t = t0; t < t1; ++t) {
                gs += static_cast<double>(g_leaf[t]);
                hs += static_cast<double>(h_leaf[t]);
            }
            ws.chunk_g[cu] = gs;
            ws.chunk_h[cu] = hs;
        }
    } else {
        for (std::size_t c = 0; c < n_chunks; ++c) {
            const std::size_t t0 = c * kDetChunkRows;
            const std::size_t t1 = std::min(t0 + kDetChunkRows, n_leaf);
            double gs = 0.0;
            double hs = 0.0;
            for (std::size_t t = t0; t < t1; ++t) {
                gs += static_cast<double>(g_leaf[t]);
                hs += static_cast<double>(h_leaf[t]);
            }
            ws.chunk_g[c] = gs;
            ws.chunk_h[c] = hs;
        }
    }

    double gs = 0.0;
    double hs = 0.0;
    for (std::size_t c = 0; c < n_chunks; ++c) {
        gs += ws.chunk_g[c];
        hs += ws.chunk_h[c];
    }
    g_sum = gs;
    h_sum = hs;
}

void gather_leaf_gh(const std::uint32_t* rows, std::size_t n_leaf, const float* g, const float* h,
                    int n_jobs, float* g_ordered, float* h_ordered) noexcept {
    const int n_threads = resolve_num_threads(n_jobs);
    if (n_threads > 1 && n_leaf >= 16384U) {
        const std::size_t n_chunks = (n_leaf + kDetChunkRows - 1U) / kDetChunkRows;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
            const std::size_t t0 = static_cast<std::size_t>(c) * kDetChunkRows;
            const std::size_t t1 = std::min(t0 + kDetChunkRows, n_leaf);
            for (std::size_t t = t0; t < t1; ++t) {
                const std::uint32_t r = rows[t];
                g_ordered[t] = g[r];
                h_ordered[t] = h[r];
            }
        }
        return;
    }
    for (std::size_t t = 0; t < n_leaf; ++t) {
        const std::uint32_t r = rows[t];
        g_ordered[t] = g[r];
        h_ordered[t] = h[r];
    }
}

template <typename Pred>
std::uint32_t stable_partition_leaf_rows(std::uint32_t* rows, std::uint32_t start,
                                         std::uint32_t end, int n_jobs, bool save_flags,
                                         TreeWorkspace& ws, Pred pred) noexcept {
    const std::size_t n_leaf = static_cast<std::size_t>(end - start);
    std::uint32_t* tmp_left = ws.tmp_left.data();
    std::uint32_t* tmp_right = ws.tmp_right.data();
    std::uint8_t* flags = ws.split_flags.data();
    const int n_threads = resolve_num_threads(n_jobs);

    if (n_threads <= 1 || n_leaf < 32768U) {
        std::uint32_t nl = 0U;
        std::uint32_t nr = 0U;
        if (save_flags) {
            for (std::size_t t = 0; t < n_leaf; ++t) {
                const std::uint32_t r = rows[static_cast<std::size_t>(start) + t];
                const std::uint8_t fl = pred(t, r) ? 1U : 0U;
                flags[t] = fl;
                tmp_left[nl] = r;
                tmp_right[nr] = r;
                nl += fl;
                nr += (fl ^ 1U);
            }
        } else {
            for (std::size_t t = 0; t < n_leaf; ++t) {
                const std::uint32_t r = rows[static_cast<std::size_t>(start) + t];
                const std::uint32_t fl = pred(t, r) ? 1U : 0U;
                tmp_left[nl] = r;
                tmp_right[nr] = r;
                nl += fl;
                nr += (fl ^ 1U);
            }
        }
        if (nl > 0U) {
            std::copy_n(tmp_left, nl, rows + start);
        }
        if (nr > 0U) {
            std::copy_n(tmp_right, nr, rows + start + nl);
        }
        return nl;
    }

    const std::size_t n_chunks = (n_leaf + kDetChunkRows - 1U) / kDetChunkRows;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
    for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
        const auto cu = static_cast<std::size_t>(c);
        const std::size_t r0 = cu * kDetChunkRows;
        const std::size_t r1 = std::min(r0 + kDetChunkRows, n_leaf);
        std::uint32_t nl_c = 0U;
        for (std::size_t t = r0; t < r1; ++t) {
            const bool go_left = pred(t, rows[start + t]);
            flags[t] = go_left ? 1U : 0U;
            nl_c += go_left ? 1U : 0U;
        }
        ws.chunk_left_counts[cu] = nl_c;
    }

    std::uint32_t nl_total = 0U;
    std::uint32_t nr_total = 0U;
    for (std::size_t c = 0; c < n_chunks; ++c) {
        const std::size_t r0 = c * kDetChunkRows;
        const std::size_t r1 = std::min(r0 + kDetChunkRows, n_leaf);
        const auto len_c = static_cast<std::uint32_t>(r1 - r0);
        const std::uint32_t nl_c = ws.chunk_left_counts[c];
        ws.chunk_left_offs[c] = nl_total;
        ws.chunk_right_offs[c] = nr_total;
        nl_total += nl_c;
        nr_total += (len_c - nl_c);
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
    for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
        const auto cu = static_cast<std::size_t>(c);
        const std::size_t r0 = cu * kDetChunkRows;
        const std::size_t r1 = std::min(r0 + kDetChunkRows, n_leaf);
        std::uint32_t local_l[kDetChunkRows + 1U];
        std::uint32_t local_r[kDetChunkRows + 1U];
        std::size_t lo = 0U;
        std::size_t ro = 0U;
        for (std::size_t t = r0; t < r1; ++t) {
            const std::uint32_t r = rows[start + t];
            const std::size_t fl = flags[t];
            local_l[lo] = r;
            local_r[ro] = r;
            lo += fl;
            ro += (fl ^ 1U);
        }
        if (lo > 0U) {
            std::memcpy(tmp_left + ws.chunk_left_offs[cu], local_l, lo * sizeof(std::uint32_t));
        }
        if (ro > 0U) {
            std::memcpy(tmp_right + ws.chunk_right_offs[cu], local_r, ro * sizeof(std::uint32_t));
        }
    }

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
    {
#pragma omp for schedule(static) nowait
        for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(nl_total); ++t) {
            rows[static_cast<std::size_t>(start) + static_cast<std::size_t>(t)] = tmp_left[t];
        }
#pragma omp for schedule(static)
        for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(nr_total); ++t) {
            rows[static_cast<std::size_t>(start) + nl_total + static_cast<std::size_t>(t)] =
                tmp_right[t];
        }
    }
#else
    if (nl_total > 0U) {
        std::copy_n(tmp_left, nl_total, rows + start);
    }
    if (nr_total > 0U) {
        std::copy_n(tmp_right, nr_total, rows + start + nl_total);
    }
#endif
    return nl_total;
}

void partition_work_gh(const float* src_g, const float* src_h, float* dst_g, float* dst_h,
                       std::size_t start, std::size_t n_leaf, std::size_t nl, int n_jobs,
                       TreeWorkspace& ws) noexcept {
    const std::size_t nr = n_leaf - nl;
    const std::uint8_t* flags = ws.split_flags.data();
    float* tmp_l = ws.work_f32_tmp_l.data();
    float* tmp_r = ws.work_f32_tmp_r.data();
    const float* sg = src_g + start;
    const float* sh = src_h + start;
    const int n_threads = resolve_num_threads(n_jobs);

    if (n_threads <= 1 || n_leaf < 32768U) {
        std::size_t lo = 0U;
        std::size_t ro = 0U;
        for (std::size_t t = 0; t < n_leaf; ++t) {
            const std::size_t fl = flags[t];
            tmp_l[lo] = sg[t];
            tmp_r[ro] = sg[t];
            lo += fl;
            ro += (fl ^ 1U);
        }
        if (nl > 0U) {
            std::memcpy(dst_g + start, tmp_l, nl * sizeof(float));
        }
        if (nr > 0U) {
            std::memcpy(dst_g + start + nl, tmp_r, nr * sizeof(float));
        }
        lo = 0U;
        ro = 0U;
        for (std::size_t t = 0; t < n_leaf; ++t) {
            const std::size_t fl = flags[t];
            tmp_l[lo] = sh[t];
            tmp_r[ro] = sh[t];
            lo += fl;
            ro += (fl ^ 1U);
        }
        if (nl > 0U) {
            std::memcpy(dst_h + start, tmp_l, nl * sizeof(float));
        }
        if (nr > 0U) {
            std::memcpy(dst_h + start + nl, tmp_r, nr * sizeof(float));
        }
        return;
    }

    const std::size_t n_chunks = (n_leaf + kDetChunkRows - 1U) / kDetChunkRows;
#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
#endif
    {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
            const auto cu = static_cast<std::size_t>(c);
            const std::size_t r0 = cu * kDetChunkRows;
            const std::size_t r1 = std::min(r0 + kDetChunkRows, n_leaf);
            float local_l[kDetChunkRows + 1U];
            float local_r[kDetChunkRows + 1U];
            std::size_t lo = 0U;
            std::size_t ro = 0U;
            for (std::size_t t = r0; t < r1; ++t) {
                const std::size_t fl = flags[t];
                local_l[lo] = sg[t];
                local_r[ro] = sg[t];
                lo += fl;
                ro += (fl ^ 1U);
            }
            if (lo > 0U) {
                std::memcpy(tmp_l + ws.chunk_left_offs[cu], local_l, lo * sizeof(float));
            }
            if (ro > 0U) {
                std::memcpy(tmp_r + ws.chunk_right_offs[cu], local_r, ro * sizeof(float));
            }
        }
#ifdef _OPENMP
#pragma omp single nowait
#endif
        if (nl > 0U) {
            std::memcpy(dst_g + start, tmp_l, nl * sizeof(float));
        }
#ifdef _OPENMP
#pragma omp single
#endif
        if (nr > 0U) {
            std::memcpy(dst_g + start + nl, tmp_r, nr * sizeof(float));
        }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
            const auto cu = static_cast<std::size_t>(c);
            const std::size_t r0 = cu * kDetChunkRows;
            const std::size_t r1 = std::min(r0 + kDetChunkRows, n_leaf);
            float local_l[kDetChunkRows + 1U];
            float local_r[kDetChunkRows + 1U];
            std::size_t lo = 0U;
            std::size_t ro = 0U;
            for (std::size_t t = r0; t < r1; ++t) {
                const std::size_t fl = flags[t];
                local_l[lo] = sh[t];
                local_r[ro] = sh[t];
                lo += fl;
                ro += (fl ^ 1U);
            }
            if (lo > 0U) {
                std::memcpy(tmp_l + ws.chunk_left_offs[cu], local_l, lo * sizeof(float));
            }
            if (ro > 0U) {
                std::memcpy(tmp_r + ws.chunk_right_offs[cu], local_r, ro * sizeof(float));
            }
        }
#ifdef _OPENMP
#pragma omp single nowait
#endif
        if (nl > 0U) {
            std::memcpy(dst_h + start, tmp_l, nl * sizeof(float));
        }
#ifdef _OPENMP
#pragma omp single
#endif
        if (nr > 0U) {
            std::memcpy(dst_h + start + nl, tmp_r, nr * sizeof(float));
        }
    }
}

void partition_one_code_col(const std::int16_t* sc, std::int16_t* dc, std::int16_t* tl,
                            std::int16_t* tr, const std::uint8_t* flags, std::size_t n_leaf,
                            std::size_t nl) noexcept {
    const std::size_t nr = n_leaf - nl;
    std::size_t lo = 0U;
    std::size_t ro = 0U;
    for (std::size_t t = 0; t < n_leaf; ++t) {
        const std::size_t fl = flags[t];
        const std::int16_t v = sc[t];
        tl[lo] = v;
        tr[ro] = v;
        lo += fl;
        ro += (fl ^ 1U);
    }
    if (nl > 0U) {
        std::memcpy(dc, tl, nl * sizeof(std::int16_t));
    }
    if (nr > 0U) {
        std::memcpy(dc + nl, tr, nr * sizeof(std::int16_t));
    }
}

void partition_work_codes(const std::int16_t* src_codes, std::int16_t* dst_codes,
                          std::size_t n_rows, const std::vector<std::uint32_t>& eligible_num,
                          std::size_t start, std::size_t n_leaf, std::size_t nl, int n_jobs,
                          TreeWorkspace& ws) noexcept {
    if (eligible_num.empty() || n_leaf == 0U) {
        return;
    }
    const std::size_t n_cols = eligible_num.size();
    const bool in_place = (src_codes == dst_codes);
    const std::size_t half_stride = n_rows + 1U;
    const std::size_t thr_stride = 2U * half_stride;
    const std::uint8_t* flags = ws.split_flags.data();
    const int n_threads = resolve_num_threads(n_jobs);

    if (n_threads <= 1 || ws.work_code_threads <= 1U || (n_cols * n_leaf) < 65536U) {
        std::int16_t* tl = ws.work_col_tmp.data();
        std::int16_t* tr = tl + half_stride;
        for (std::size_t q = 0; q < n_cols; ++q) {
            const std::size_t col_off = static_cast<std::size_t>(eligible_num[q]) * n_rows + start;
            partition_one_code_col(src_codes + col_off, dst_codes + col_off, tl, tr, flags, n_leaf,
                                   nl);
        }
        return;
    }

    const int use_threads = std::min(n_threads, static_cast<int>(ws.work_code_threads));
    if (n_cols >= static_cast<std::size_t>(use_threads) || n_leaf < 65536U) {
#ifdef _OPENMP
#pragma omp parallel num_threads(use_threads)
#endif
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            std::int16_t* tl = ws.work_col_tmp.data() + static_cast<std::size_t>(tid) * thr_stride;
            std::int16_t* tr = tl + half_stride;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (std::ptrdiff_t q = 0; q < static_cast<std::ptrdiff_t>(n_cols); ++q) {
                const std::size_t col_off =
                    static_cast<std::size_t>(eligible_num[static_cast<std::size_t>(q)]) * n_rows +
                    start;
                partition_one_code_col(src_codes + col_off, dst_codes + col_off, tl, tr, flags,
                                       n_leaf, nl);
            }
        }
        return;
    }

    // Few numeric columns on a huge leaf: chunk-parallel within each column.
    const std::size_t n_chunks = (n_leaf + kDetChunkRows - 1U) / kDetChunkRows;
    std::int16_t* tmp = ws.work_col_tmp.data();
#ifdef _OPENMP
#pragma omp parallel num_threads(use_threads)
#endif
    {
        for (std::size_t q = 0; q < n_cols; ++q) {
            const std::size_t col_off = static_cast<std::size_t>(eligible_num[q]) * n_rows + start;
            const std::int16_t* sc = src_codes + col_off;
            std::int16_t* dc = dst_codes + col_off;
            std::int16_t* out = in_place ? tmp : dc;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
                const auto cu = static_cast<std::size_t>(c);
                const std::size_t r0 = cu * kDetChunkRows;
                const std::size_t r1 = std::min(r0 + kDetChunkRows, n_leaf);
                std::int16_t local_l[kDetChunkRows + 1U];
                std::int16_t local_r[kDetChunkRows + 1U];
                std::size_t lo = 0U;
                std::size_t ro = 0U;
                for (std::size_t t = r0; t < r1; ++t) {
                    const std::size_t fl = flags[t];
                    const std::int16_t v = sc[t];
                    local_l[lo] = v;
                    local_r[ro] = v;
                    lo += fl;
                    ro += (fl ^ 1U);
                }
                if (lo > 0U) {
                    std::memcpy(out + ws.chunk_left_offs[cu], local_l, lo * sizeof(std::int16_t));
                }
                if (ro > 0U) {
                    std::memcpy(out + nl + ws.chunk_right_offs[cu], local_r,
                                ro * sizeof(std::int16_t));
                }
            }
            if (in_place) {
#ifdef _OPENMP
#pragma omp single
#endif
                std::memcpy(dc, tmp, n_leaf * sizeof(std::int16_t));
            }
        }
    }
}

std::uint32_t partition_leaf_rows_axis(std::uint32_t* rows, std::uint32_t start, std::uint32_t end,
                                       const std::uint8_t* col, const AxisSplitCandidate& split,
                                       std::uint8_t nan_bin, bool has_nan, int n_jobs,
                                       bool save_flags, TreeWorkspace& ws) noexcept {
    const std::uint8_t thr_bin = split.bin_idx;
    if (!has_nan) {
        return stable_partition_leaf_rows(
            rows, start, end, n_jobs, save_flags, ws,
            [col, thr_bin](std::size_t /*t*/, std::uint32_t r) noexcept {
                return col[r] <= thr_bin;
            });
    }
    const bool nan_left = split.nan_go_left;
    return stable_partition_leaf_rows(
        rows, start, end, n_jobs, save_flags, ws,
        [col, thr_bin, nan_bin, nan_left](std::size_t /*t*/, std::uint32_t r) noexcept {
            const std::uint8_t b = col[r];
            return (b == nan_bin) ? nan_left : (b <= thr_bin);
        });
}

std::uint32_t partition_leaf_rows_cat(std::uint32_t* rows, std::uint32_t start, std::uint32_t end,
                                      const std::uint8_t* col, const CatBitset& bitset, int n_jobs,
                                      bool save_flags, TreeWorkspace& ws) noexcept {
    return stable_partition_leaf_rows(rows, start, end, n_jobs, save_flags, ws,
                                      [col, &bitset](std::size_t /*t*/, std::uint32_t r) noexcept {
                                          return cat_bitset_test(bitset, col[r]);
                                      });
}

std::uint32_t partition_leaf_rows_oblique(std::uint32_t* rows, std::uint32_t start,
                                          std::uint32_t end, const std::int16_t* codes,
                                          std::size_t n_rows, std::size_t codes_offset,
                                          bool codes_contiguous, const ObliqueSplitCandidate& split,
                                          int n_jobs, bool save_flags, TreeWorkspace& ws) noexcept {
    const std::uint8_t k = split.k;
    const bool nan_left = split.nan_go_left;
    const std::size_t base_off = codes_contiguous ? codes_offset : 0U;

    if (k <= 3U) {
        const auto thr = static_cast<std::int32_t>(split.threshold);
        const std::int16_t* col0 =
            codes + static_cast<std::size_t>(split.num_indices[0]) * n_rows + base_off;
        const std::int16_t* col1 =
            codes + static_cast<std::size_t>(split.num_indices[1]) * n_rows + base_off;
        const std::int16_t* col2 =
            (k == 3U) ? (codes + static_cast<std::size_t>(split.num_indices[2]) * n_rows + base_off)
                      : col0;
        const std::int32_t w0 = split.weights[0];
        const std::int32_t w1 = split.weights[1];
        const std::int32_t w2 = (k == 3U) ? split.weights[2] : 0;

        if (codes_contiguous) {
            return stable_partition_leaf_rows(
                rows, start, end, n_jobs, save_flags, ws,
                [col0, col1, col2, thr, w0, w1, w2, nan_left](std::size_t t,
                                                              std::uint32_t /*r*/) noexcept {
                    const std::int16_t c0 = col0[t];
                    const std::int16_t c1 = col1[t];
                    const std::int16_t c2 = col2[t];
                    if (c0 == kQ16SignedNanCode || c1 == kQ16SignedNanCode ||
                        c2 == kQ16SignedNanCode) {
                        return nan_left;
                    }
                    const std::int32_t p32 = w0 * c0 + w1 * c1 + w2 * c2;
                    return p32 < thr;
                });
        }
        return stable_partition_leaf_rows(
            rows, start, end, n_jobs, save_flags, ws,
            [col0, col1, col2, thr, w0, w1, w2, nan_left](std::size_t /*t*/,
                                                          std::uint32_t r) noexcept {
                const std::int16_t c0 = col0[r];
                const std::int16_t c1 = col1[r];
                const std::int16_t c2 = col2[r];
                if (c0 == kQ16SignedNanCode || c1 == kQ16SignedNanCode || c2 == kQ16SignedNanCode) {
                    return nan_left;
                }
                const std::int32_t p32 = w0 * c0 + w1 * c1 + w2 * c2;
                return p32 < thr;
            });
    }

    const std::int64_t thr = split.threshold;
    if (codes_contiguous) {
        return stable_partition_leaf_rows(
            rows, start, end, n_jobs, save_flags, ws,
            [codes, n_rows, base_off, &split, k, thr, nan_left](std::size_t t,
                                                                std::uint32_t /*r*/) noexcept {
                std::int64_t acc = 0;
                for (std::uint8_t q = 0; q < k; ++q) {
                    const std::int16_t c =
                        codes[static_cast<std::size_t>(split.num_indices[q]) * n_rows + base_off +
                              t];
                    if (c == kQ16SignedNanCode) {
                        return nan_left;
                    }
                    acc +=
                        static_cast<std::int64_t>(split.weights[q]) * static_cast<std::int64_t>(c);
                }
                return acc < thr;
            });
    }
    return stable_partition_leaf_rows(
        rows, start, end, n_jobs, save_flags, ws,
        [codes, n_rows, &split, k, thr, nan_left](std::size_t /*t*/, std::uint32_t r) noexcept {
            std::int64_t acc = 0;
            for (std::uint8_t q = 0; q < k; ++q) {
                const std::int16_t c =
                    codes[static_cast<std::size_t>(split.num_indices[q]) * n_rows + r];
                if (c == kQ16SignedNanCode) {
                    return nan_left;
                }
                acc += static_cast<std::int64_t>(split.weights[q]) * static_cast<std::int64_t>(c);
            }
            return acc < thr;
        });
}

SplitChoice evaluate_leaf_splits(const Dataset& ds, LeafState& leaf, const std::int16_t* codes_base,
                                 std::size_t leaf_code_offset, bool is_contiguous_leaf,
                                 const float* g_seq, const float* h_seq, std::size_t tree_index,
                                 const Params& params, TreeWorkspace& ws) noexcept {
    SplitChoice choice;
    const auto n_leaf = static_cast<std::size_t>(leaf.end - leaf.start);
    const auto parent_c = static_cast<std::int32_t>(n_leaf);
    if (parent_c < 2 * params.min_data_in_leaf) {
        return choice;
    }

    if (!ws.layout.active_num_features.empty()) {
        choice.axis = find_best_axis_split(ds, ws.layout, ws.pool.slot(leaf.hist_slot), leaf.g_sum,
                                           leaf.h_sum, parent_c, params, tree_index, leaf.node_id);
        if (choice.axis.valid) {
            choice.kind = NodeKind::Axis;
            choice.gain = choice.axis.gain;
            choice.valid = true;
        }
    }

    if (!ws.layout.active_cat_features.empty()) {
        choice.cat = find_best_cat_split(ws.layout, ws.pool.slot(leaf.hist_slot), leaf.g_sum,
                                         leaf.h_sum, parent_c, params, ws.ebcat_v);
        // Fixed tie-breaking order: axis < categorical < oblique.
        if (choice.cat.valid && (!choice.valid || choice.cat.gain > choice.gain)) {
            choice.kind = NodeKind::Categorical;
            choice.gain = choice.cat.gain;
            choice.valid = true;
        }
    }

    const bool allow_oblique = (params.m_mult > 0) && (params.oblique_max_depth < 0 ||
                                                       leaf.depth <= params.oblique_max_depth);
    if (allow_oblique && ws.oblique.cur_m > 0U) {
        choice.oblique = find_best_oblique_split(
            ds, codes_base, leaf_code_offset, is_contiguous_leaf,
            ws.row_indices.data() + leaf.start, n_leaf, g_seq, h_seq, leaf.g_sum, leaf.h_sum,
            parent_c, tree_index, leaf.node_id, params, ws.oblique);
        if (choice.oblique.valid && (!choice.valid || choice.oblique.gain > choice.gain)) {
            choice.kind = NodeKind::Oblique;
            choice.gain = choice.oblique.gain;
            choice.valid = true;
        }
    }

    return choice;
}

} // namespace

void TreeWorkspace::prepare(const Dataset& ds, const Params& params) {
    layout = FeatureHistLayout::build(ds);
    base_active_features = layout.active_features;
    base_active_num_features = layout.active_num_features;
    base_active_cat_features = layout.active_cat_features;
    feature_selected.assign(ds.n_features(), 1U);
    feature_perm.assign(base_active_features.size(), 0U);
    feature_to_num_idx.assign(ds.n_features(), 0U);
    feature_to_cat_idx.assign(ds.n_features(), 0U);
    {
        const auto& num_indices = ds.num_feature_indices();
        for (std::size_t j = 0; j < num_indices.size(); ++j) {
            feature_to_num_idx[num_indices[j]] = j;
        }
        const auto& cat_indices = ds.cat_feature_indices();
        for (std::size_t j = 0; j < cat_indices.size(); ++j) {
            feature_to_cat_idx[cat_indices[j]] = j;
        }
    }
    oob_rows.clear();
    mvs_last_leaf = -1.0;
    mvs_rate_override = 0.0;
    mvs_snr_s = 0.0;
    mvs_snr_n = 0.0;
    mvs_rate_mult = 1.0;
    mvs_try_mult = 1.0;
    mvs_rule_fail = false;
    mvs_eff_ema = 1.0;
    mvs_eff_trees = 0U;
    mvs_active = false;
    mvs_pre_gathered = false;
    mvs_n_root = 0U;
    mvs_score_g = nullptr;
    mvs_score_k = 0U;
    mvs_ready = false;
    if (params.grow_policy == GrowPolicy::Symmetric && params.bagging_fraction >= 1.0 &&
        mvs_effective_rate(mvs_flags(), ds.n_rows(), 1.0, ds.n_features(), 1U) > 0.0) {
        const std::size_t nr = ds.n_rows();
        const std::size_t nb = (nr + kMvsBlock - 1U) / kMvsBlock;
        const auto nt = static_cast<std::size_t>(std::max(resolve_num_threads(params.n_jobs), 1));
        oob_rows.resize(nr);
        mvs_ready = true;
        mvs_wt.resize(nr);
        if (mvs_flags().rule_se) {
            mvs_qgg.resize(nr);
            mvs_qgh.resize(nr);
            mvs_qhh.resize(nr);
        } else {
            mvs_qgg.clear();
            mvs_qgh.clear();
            mvs_qhh.clear();
        }
        mvs_leaf_of.resize(nr);
        mvs_scratch.resize(nt * 2U * kMvsBlock);
        mvs_blk_cnt.resize(nb);
    }
    if (params.bagging_fraction < 1.0) {
        oob_rows.reserve(ds.n_rows());
    }
    oblique.prepare(ds, params);
    const std::size_t n = ds.n_rows();
    const std::size_t max_chunks = (n + kDetChunkRows - 1U) / kDetChunkRows;
    row_indices.resize(n);
    chunk_g.resize(max_chunks);
    chunk_h.resize(max_chunks);
    g_ordered.resize(n);
    h_ordered.resize(n);

    if (params.grow_policy == GrowPolicy::Symmetric) {
        sym.prepare(ds, params);
        ebcat = false;
        ebcat_v = -1.0;
        pool.reset(0U, 0U);
        axis_wave_hists.resize(0U);
        tmp_left.resize(0U);
        tmp_right.resize(0U);
        split_flags.resize(0U);
        chunk_left_counts.resize(0U);
        chunk_left_offs.resize(0U);
        chunk_right_offs.resize(0U);
        work_g.resize(0U);
        work_h.resize(0U);
        work_f32_tmp_l.resize(0U);
        work_f32_tmp_r.resize(0U);
        work_codes.resize(0U);
        work_code_threads = 0U;
        work_col_tmp.resize(0U);
        return;
    }

    // The research switches act on symmetric trees only (MITER_EXP_EBCAT excepted); their values
    // are still validated here so a typo raises for every grow policy.
    validate_exp_switches_from_env();
    ebcat = ebcat_from_env();
    ebcat_v = -1.0;
    const std::size_t slots = static_cast<std::size_t>(std::max(params.num_leaves, 1)) + 1U;
    pool.reset(slots, layout.total_bins);
    if (layout.active_features.size() < 16U && n >= 32768U) {
        axis_wave_hists.resize(kWaveChunks * layout.total_bins);
    } else {
        axis_wave_hists.resize(0U);
    }
    tmp_left.resize(n + 1U);
    tmp_right.resize(n + 1U);
    split_flags.resize(n);
    chunk_left_counts.resize(max_chunks);
    chunk_left_offs.resize(max_chunks);
    chunk_right_offs.resize(max_chunks);

    const bool alloc_work_gh = (params.bagging_fraction >= 1.0) && (n >= 16384U) &&
                               (params.num_leaves > 1) && (params.m_mult > 0) &&
                               (params.oblique_max_depth != 0) && (oblique.cur_m > 0U);
    if (alloc_work_gh) {
        work_g.resize(n);
        work_h.resize(n);
        work_f32_tmp_l.resize(n + 1U);
        work_f32_tmp_r.resize(n + 1U);
    } else {
        work_g.resize(0U);
        work_h.resize(0U);
        work_f32_tmp_l.resize(0U);
        work_f32_tmp_r.resize(0U);
    }

    const std::size_t p_num = ds.n_num_features();
    constexpr std::size_t kMaxWorkCodeElems = 64'000'000U;
    const bool alloc_work_codes =
        alloc_work_gh && (p_num > 0U) && (p_num <= (kMaxWorkCodeElems / n));
    if (alloc_work_codes) {
        work_codes.resize(p_num * n);
        work_code_threads = static_cast<std::size_t>(resolve_num_threads(params.n_jobs));
        work_col_tmp.resize(work_code_threads * 2U * (n + 1U));
    } else {
        work_codes.resize(0U);
        work_code_threads = 0;
        work_col_tmp.resize(0U);
    }
}

namespace {

// ---------------------------------------------------------------------------------------------
// MITER_EXP_MVS: fast MVS draw.

// mu > 0 with sum_i min(1, v_i / mu) = target (target < m, v_i >= 0), by a three-way quickselect
// in expected O(m); v is permuted. Returns 0 when no finite mu exists (then the rows with v > 0 are
// kept with p = 1 and the others never: only possible when some v_i = 0).
double mvs_threshold(double* v, std::size_t m, double target) noexcept {
    std::size_t lo = 0U;
    std::size_t hi = m;
    double s_small = 0.0; // sum of values known to be below mu
    double n_large = 0.0; // count of values known to be >= mu (p = 1)
    while (lo < hi) {
        const double a = v[lo];
        const double b = v[lo + (hi - lo) / 2U];
        const double c = v[hi - 1U];
        const double x = std::max(std::min(a, b), std::min(std::max(a, b), c));
        std::size_t lt = lo;
        std::size_t i = lo;
        std::size_t gt = hi;
        double sum_lt = 0.0;
        while (i < gt) {
            const double vi = v[i];
            if (vi < x) {
                sum_lt += vi;
                std::swap(v[lt], v[i]);
                ++lt;
                ++i;
            } else if (vi > x) {
                --gt;
                std::swap(v[i], v[gt]);
            } else {
                ++i;
            }
        }
        // f(x) = sum min(1, v / x): values >= x count 1, the others v / x.
        if (x <= 0.0) {
            // Values below 0 do not exist; at mu -> 0+ the zeros get p = 0, the rest p = 1.
            const double f = n_large + static_cast<double>(hi - gt);
            if (f > target) {
                lo = gt;
            } else {
                n_large += static_cast<double>(hi - gt);
                hi = lt;
            }
            continue;
        }
        const double f = n_large + static_cast<double>(hi - lt) + (s_small + sum_lt) / x;
        if (f > target) { // mu > x: values <= x are small
            s_small += sum_lt + x * static_cast<double>(gt - lt);
            lo = gt;
        } else { // mu <= x: values >= x are large
            n_large += static_cast<double>(hi - lt);
            hi = lt;
        }
    }
    const double denom = target - n_large;
    if (denom <= 0.0 || s_small <= 0.0) {
        return 0.0;
    }
    return s_small / denom;
}

// The rows' MVS scores: s_i = sqrt(lambda + |g_i|^2) (|g_i|^2 over the K class gradients for a
// shared multiclass round), lambda per lam= (computed once per tree, thread-independent).
struct MvsScorer {
    const float* sg;
    std::size_t K;
    std::size_t n;
    double lambda = 0.0;
    MvsScorer(const float* g, std::size_t n_rows, const TreeWorkspace& ws) noexcept
        : sg((ws.mvs_score_g != nullptr) ? ws.mvs_score_g : g),
          K((ws.mvs_score_g != nullptr) ? ws.mvs_score_k : 1U), n(n_rows) {
        const MvsFlags& f = mvs_flags();
        if (f.lam == MvsLambda::CatBoost && ws.mvs_last_leaf >= 0.0) {
            lambda = ws.mvs_last_leaf * ws.mvs_last_leaf;
        } else if (f.lam == MvsLambda::CatBoost || f.lam == MvsLambda::MeanG) {
            // (mean |g|)^2, summed per fixed chunk in order (thread-independent).
            double m = 0.0;
            for (std::size_t c0 = 0U; c0 < n; c0 += kDetChunkRows) {
                const std::size_t c1 = std::min(n, c0 + kDetChunkRows);
                double cs = 0.0;
                for (std::size_t i = c0; i < c1; ++i) {
                    cs += std::sqrt(gnorm2(i));
                }
                m += cs;
            }
            m /= static_cast<double>(n);
            lambda = m * m;
        }
    }
    [[nodiscard]] double gnorm2(std::size_t i) const noexcept {
        if (K == 1U) {
            const double gi = static_cast<double>(sg[i]);
            return gi * gi;
        }
        double acc = 0.0;
        for (std::size_t k = 0U; k < K; ++k) {
            const double gi = static_cast<double>(sg[k * n + i]);
            acc += gi * gi;
        }
        return acc;
    }
};

// MITER_EXP_MVS gate=snr: this tree's rate, or 0 = all rows. The sampling adds to a node's Q the
// variance of its weighted sum, sum g^2 (1 - p) / p; relative to the node's own noise sum g^2 that
// is rho = sum g^2 (1 - p) / p / sum g^2 (estimated at the root on the strided subsample the
// threshold uses). The previous tree measured its signal S and noise N in gain units (all rows),
// so the sample may add at most snr * S / N: the smallest rate >= rate= with rho <= snr * S / N.
// rho falls as the rate grows (mu shrinks), so mu is found by bisection.
double mvs_gate_rate(std::size_t n, const float* g, TreeWorkspace& ws) {
    const MvsFlags& f = mvs_flags();
    if (!(ws.mvs_snr_n > 0.0)) {
        return 0.0; // first tree: no measurement yet
    }
    const double allow = f.snr_c * ws.mvs_snr_s / ws.mvs_snr_n;
    if (!(allow > 0.0) || !std::isfinite(allow)) {
        return 0.0;
    }
    const double floor_rate = f.rate;
    if (f.lam == MvsLambda::Uniform) {
        // p = r for every row: rho = (1 - r) / r.
        return std::max(floor_rate, 1.0 / (1.0 + allow));
    }
    const MvsScorer sc(g, n, ws);
    constexpr std::size_t kSub = 16384U;
    const std::size_t stride = std::max<std::size_t>((n + kSub - 1U) / kSub, 1U);
    const std::size_t m = (n + stride - 1U) / stride;
    std::vector<double> s(m);
    std::vector<double> q(m);
    double q_sum = 0.0;
    for (std::size_t j = 0U; j < m; ++j) {
        q[j] = sc.gnorm2(j * stride);
        s[j] = std::sqrt(sc.lambda + q[j]);
        q_sum += q[j];
    }
    if (!(q_sum > 0.0)) {
        return 0.0;
    }
    const auto eval = [&](double mu, double& rate, double& rho) {
        double ps = 0.0;
        double extra = 0.0;
        for (std::size_t j = 0U; j < m; ++j) {
            const double p = (mu > 0.0) ? std::min(1.0, s[j] / mu) : 1.0;
            ps += p;
            if (p > 0.0 && p < 1.0) {
                extra += q[j] * (1.0 - p) / p;
            }
        }
        rate = ps / static_cast<double>(m);
        rho = extra / q_sum;
    };
    std::vector<double> v(s);
    const double mu_floor = mvs_threshold(v.data(), m, floor_rate * static_cast<double>(m));
    double r_at = 1.0;
    double rho_at = 0.0;
    eval(mu_floor, r_at, rho_at);
    if (rho_at <= allow) {
        return floor_rate;
    }
    // rho(mu) increases with mu; rho(lo) = 0 at mu = min s (every p = 1).
    double lo = *std::min_element(s.begin(), s.end());
    double hi = mu_floor;
    for (int it = 0; it < 50 && hi > lo; ++it) {
        const double mid = 0.5 * (lo + hi);
        eval(mid, r_at, rho_at);
        if (rho_at <= allow) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    eval(lo, r_at, rho_at);
    return std::min(r_at, 1.0);
}

// One MVS sample for this tree: row_indices[0, n_s) ascending, g_ordered / h_ordered = w * g, w *
// h, mvs_wt = w, oob_rows[0, n - n_s) the rest. mu is solved once on a fixed strided subsample of
// the scores (any mu keeps the 1 / p weights unbiased; only the sample size varies a little), then
// one branch-free pass per block of kMvsBlock rows (RNG keyed by (random_state, tree, block))
// writes the block's rows in place, and an in-order compaction moves them to their final offsets.
// The result does not depend on the thread count. Returns n_s.
std::size_t mvs_draw(const Dataset& ds, const Params& params, std::size_t tree_index, std::size_t n,
                     const float* g, const float* h, TreeWorkspace& ws) {
    const MvsFlags& f = mvs_flags();
    const MvsScorer sc(g, n, ws);
    const auto gnorm2 = [&sc](std::size_t i) noexcept { return sc.gnorm2(i); };
    const bool uniform = (f.lam == MvsLambda::Uniform);
    const double lambda = sc.lambda;
    const std::size_t k_out =
        (ws.mvs_score_g != nullptr && ws.mvs_score_k > 0U) ? ws.mvs_score_k : 1U;
    // gate=snr: the rate solved for this tree (grow_tree); else the configured one.
    const double rate =
        (ws.mvs_rate_override > 0.0)
            ? ws.mvs_rate_override
            : mvs_effective_rate(f, n, ws.mvs_rate_mult * ws.mvs_try_mult, ds.n_features(), k_out);
    bool keep_all = rate >= 1.0;
    double inv_mu = 0.0; // p = min(1, s * inv_mu); 0 with mu "0+" (keep s > 0 only)
    bool mu_zero = false;
    if (!uniform && !keep_all) {
        constexpr std::size_t kSub = 16384U;
        const std::size_t stride = std::max<std::size_t>((n + kSub - 1U) / kSub, 1U);
        const std::size_t m = (n + stride - 1U) / stride;
        double* v = ws.mvs_scratch.data();
        for (std::size_t j = 0U; j < m; ++j) {
            v[j] = std::sqrt(lambda + gnorm2(j * stride));
        }
        const double mu = mvs_threshold(v, m, rate * static_cast<double>(m));
        if (mu > 0.0) {
            inv_mu = 1.0 / mu;
        } else {
            mu_zero = true;
        }
    }
    const std::size_t n_blk = (n + kMvsBlock - 1U) / kMvsBlock;
    const int n_threads = std::max(resolve_num_threads(params.n_jobs), 1);
    std::uint32_t* rows = ws.row_indices.data();
    std::uint32_t* oob = ws.oob_rows.data();
    float* go = ws.g_ordered.data();
    float* ho = ws.h_ordered.data();
    double* wt = ws.mvs_wt.data();
    const bool need_se = f.rule_se;
    double* qgg = need_se ? ws.mvs_qgg.data() : nullptr;
    double* qgh = need_se ? ws.mvs_qgh.data() : nullptr;
    double* qhh = need_se ? ws.mvs_qhh.data() : nullptr;
    const auto draw_block = [&](std::size_t blk) noexcept {
        const std::size_t b0 = blk * kMvsBlock;
        const std::size_t b1 = std::min(n, b0 + kMvsBlock);
        CounterRng rng(params.random_state, static_cast<std::uint64_t>(tree_index),
                       static_cast<std::uint64_t>(blk), 0U, kPurposeMvsFast);
        std::size_t pos = b0;
        std::size_t opos = b0;
        for (std::size_t i = b0; i < b1; ++i) {
            double p = 1.0;
            if (!keep_all) {
                if (uniform) {
                    p = rate;
                } else {
                    const double si = std::sqrt(lambda + gnorm2(i));
                    p = mu_zero ? (si > 0.0 ? 1.0 : 0.0) : std::min(1.0, si * inv_mu);
                }
            }
            const double u = rng.next_uniform01();
            const bool keep = u < p;
            const double w = keep ? 1.0 / p : 0.0;
            const float gf = static_cast<float>(w * static_cast<double>(g[i]));
            const float hf = static_cast<float>(w * static_cast<double>(h[i]));
            rows[pos] = static_cast<std::uint32_t>(i);
            go[pos] = gf;
            ho[pos] = hf;
            wt[pos] = w;
            if (need_se) {
                const double q = keep ? (1.0 - p) : 0.0;
                const double gv = static_cast<double>(gf);
                const double hv = static_cast<double>(hf);
                qgg[pos] = q * gv * gv;
                qgh[pos] = q * gv * hv;
                qhh[pos] = q * hv * hv;
            }
            oob[opos] = static_cast<std::uint32_t>(i);
            pos += keep ? 1U : 0U;
            opos += keep ? 0U : 1U;
        }
        ws.mvs_blk_cnt[blk] = pos - b0;
    };
    if (n_threads > 1 && n_blk > 1U) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
        for (std::ptrdiff_t b = 0; b < static_cast<std::ptrdiff_t>(n_blk); ++b) {
            draw_block(static_cast<std::size_t>(b));
        }
    } else {
        for (std::size_t b = 0U; b < n_blk; ++b) {
            draw_block(b);
        }
    }
    // Compaction in block order: every destination offset is at most the block start, so the
    // moves never overwrite a block not yet moved.
    std::size_t n_s = 0U;
    std::size_t n_o = 0U;
    for (std::size_t b = 0U; b < n_blk; ++b) {
        const std::size_t b0 = b * kMvsBlock;
        const std::size_t cnt = ws.mvs_blk_cnt[b];
        const std::size_t ocnt = std::min(n, b0 + kMvsBlock) - b0 - cnt;
        if (n_s != b0 && cnt > 0U) {
            std::memmove(rows + n_s, rows + b0, cnt * sizeof(std::uint32_t));
            std::memmove(go + n_s, go + b0, cnt * sizeof(float));
            std::memmove(ho + n_s, ho + b0, cnt * sizeof(float));
            std::memmove(wt + n_s, wt + b0, cnt * sizeof(double));
            if (need_se) {
                std::memmove(qgg + n_s, qgg + b0, cnt * sizeof(double));
                std::memmove(qgh + n_s, qgh + b0, cnt * sizeof(double));
                std::memmove(qhh + n_s, qhh + b0, cnt * sizeof(double));
            }
        }
        if (n_o != b0 && ocnt > 0U) {
            std::memmove(oob + n_o, oob + b0, ocnt * sizeof(std::uint32_t));
        }
        n_s += cnt;
        n_o += ocnt;
    }
    return n_s;
}

// Leaf values on all rows (leaf_all) and the training scores of every row, for a tree grown on the
// sample; also lambda's state for the next draw.
void mvs_finish_tree(const Dataset& ds, const Params& params, Tree& tree, const float* g,
                     const float* h, TreeWorkspace& ws, double* train_scores) {
    const std::size_t n = ds.n_rows();
    mvs_route_all_rows(ds, params, tree, ws);
    const std::size_t L = tree.n_leaves;
    // Oblivious form: the values in leaf_values; full form: in the last L nodes.
    const bool obl = tree.oblivious;
    const std::size_t first_leaf = obl ? 0U : tree.nodes.size() - L;
    double val[256] = {};
    const bool leaf_all = mvs_flags().leaf_all;
    const std::uint8_t* leaf_of = ws.mvs_leaf_of.data();
    const int n_threads = std::max(resolve_num_threads(params.n_jobs), 1);
    const std::size_t n_chunks = (n + kDetChunkRows - 1U) / kDetChunkRows;
    if (leaf_all) {
        SymmetricWorkspace& sym = ws.sym;
        const auto acc_chunk = [&](std::size_t c) noexcept {
            const std::size_t r0 = c * kDetChunkRows;
            const std::size_t r1 = std::min(r0 + kDetChunkRows, n);
            double* cg = sym.chunk_leaf_g.data() + c * L;
            double* ch = sym.chunk_leaf_h.data() + c * L;
            std::int32_t* cc = sym.chunk_leaf_c.data() + c * L;
            std::fill(cg, cg + L, 0.0);
            std::fill(ch, ch + L, 0.0);
            std::fill(cc, cc + L, 0);
            for (std::size_t i = r0; i < r1; ++i) {
                const std::uint8_t l = leaf_of[i];
                cg[l] += static_cast<double>(g[i]);
                ch[l] += static_cast<double>(h[i]);
                cc[l] += 1;
            }
        };
        if (n_threads > 1 && n_chunks > 1U) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
            for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
                acc_chunk(static_cast<std::size_t>(c));
            }
        } else {
            for (std::size_t c = 0U; c < n_chunks; ++c) {
                acc_chunk(c);
            }
        }
        double G[256] = {};
        double H[256] = {};
        std::int64_t C[256] = {};
        for (std::size_t c = 0U; c < n_chunks; ++c) {
            for (std::size_t l = 0U; l < L; ++l) {
                G[l] += sym.chunk_leaf_g[c * L + l];
                H[l] += sym.chunk_leaf_h[c * L + l];
                C[l] += sym.chunk_leaf_c[c * L + l];
            }
        }
        // The noise engine on the leaf values, as grow_symmetric_tree does on all rows:
        // MITER_EXP_A2's shrink with Q = sum of g^2 per leaf (UGAIN=pq: H * pooled phi),
        // MITER_EXP_STEP's signal / total, gate=snr's S and N. Serial in row order.
        const int a2 = sym.a2;
        const bool a2_pq = a2 > 0 && sym.ucfg.mode == 3;
        const bool gate = mvs_flags().gate_snr;
        const bool need_q = a2 > 0 || sym.step_stats || gate || sym.loo_f;
        double Q[256] = {};
        double Qraw[256] = {};
        double phi[256] = {};
        if (need_q) {
            for (std::size_t i = 0U; i < n; ++i) {
                const auto gv = static_cast<double>(g[i]);
                Qraw[leaf_of[i]] += gv * gv;
            }
            std::copy(Qraw, Qraw + L, Q);
            if (a2_pq) {
                double cnt[256];
                for (std::size_t l = 0U; l < L; ++l) {
                    cnt[l] = static_cast<double>(C[l]);
                }
                (void)exp_noise::fit_level(L, cnt, G, H, Qraw, phi);
                for (std::size_t l = 0U; l < L; ++l) {
                    Q[l] = H[l] * phi[l];
                }
            }
        }
        const double lam = params.lambda_l2;
        double sig = 0.0;
        double tot = 0.0;
        double sn_s = 0.0;
        double sn_n = 0.0;
        for (std::size_t l = 0U; l < L; ++l) {
            const double denom = H[l] + lam;
            val[l] = (C[l] > 0 && denom > 0.0) ? params.learning_rate * (-G[l] / denom) : 0.0;
            if (a2 > 0 && val[l] != 0.0) {
                val[l] = params.learning_rate * ((-G[l] / denom) * a2_leaf_factor(a2, G[l], Q[l]));
            }
            if (C[l] > 0 && denom > 0.0) {
                sig += (G[l] * G[l] - Q[l]) / denom;
                tot += G[l] * G[l] / denom;
                sn_s += (G[l] * G[l] - Qraw[l]) / denom;
                sn_n += Qraw[l] / denom;
            }
            if (obl) {
                tree.leaf_values[l] = val[l];
            } else {
                tree.nodes[first_leaf + l].leaf_value = val[l];
            }
        }
        if (sym.step_stats) {
            sym.step_sig = sig;
            sym.step_tot = tot;
        }
        if (gate) {
            ws.mvs_snr_s = sn_s;
            ws.mvs_snr_n = sn_n;
        }
        if (mvs_flags().rule_eff) {
            mvs_update_eff(ws, L, G, H, params.lambda_l2);
        }
        if (sym.loo_f && train_scores != nullptr) {
            // MITER_EXP_LOO_F: each row moves by its leave-one-out leaf value (all rows).
            const double lr = params.learning_rate;
            for (std::size_t i = 0U; i < n; ++i) {
                const std::uint8_t l = leaf_of[i];
                const auto gi = static_cast<double>(g[i]);
                const double denom = H[l] - static_cast<double>(h[i]) + lam;
                double v = (C[l] > 0 && denom > 0.0) ? lr * (-(G[l] - gi) / denom) : 0.0;
                if (a2 > 0 && v != 0.0) {
                    const double q_loo =
                        a2_pq ? Q[l] - static_cast<double>(h[i]) * phi[l] : Q[l] - gi * gi;
                    v = lr * ((-(G[l] - gi) / denom) * a2_leaf_factor(a2, G[l] - gi, q_loo));
                }
                train_scores[i] += v;
            }
            train_scores = nullptr; // done
        }
    } else {
        for (std::size_t l = 0U; l < L; ++l) {
            val[l] = obl ? tree.leaf_values[l] : tree.nodes[first_leaf + l].leaf_value;
        }
    }
    double abs_sum = 0.0;
    for (std::size_t l = 0U; l < L; ++l) {
        abs_sum += std::abs(val[l]);
    }
    ws.mvs_last_leaf = (L > 0U) ? abs_sum / static_cast<double>(L) : 0.0;
    if (train_scores != nullptr) {
        if (n_threads > 1 && n_chunks > 1U) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
            for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
                const std::size_t r0 = static_cast<std::size_t>(c) * kDetChunkRows;
                const std::size_t r1 = std::min(r0 + kDetChunkRows, n);
                for (std::size_t i = r0; i < r1; ++i) {
                    train_scores[i] += val[leaf_of[i]];
                }
            }
        } else {
            for (std::size_t i = 0U; i < n; ++i) {
                train_scores[i] += val[leaf_of[i]];
            }
        }
    }
}

} // namespace

void mvs_set_last_leaf(const Tree& tree, TreeWorkspace& ws) noexcept {
    const std::size_t L = tree.n_leaves;
    if (L == 0U) {
        return;
    }
    const std::size_t first_leaf = tree.oblivious ? 0U : tree.nodes.size() - L;
    double abs_sum = 0.0;
    for (std::size_t l = 0U; l < L; ++l) {
        abs_sum +=
            std::abs(tree.oblivious ? tree.leaf_values[l] : tree.nodes[first_leaf + l].leaf_value);
    }
    ws.mvs_last_leaf = abs_sum / static_cast<double>(L);
}

void mvs_route_all_rows(const Dataset& ds, const Params& params, const Tree& tree,
                        TreeWorkspace& ws) {
    const std::size_t n = ds.n_rows();
    std::uint8_t* leaf_of = ws.mvs_leaf_of.data();
    const std::size_t p_num = ds.n_num_features();
    const std::int16_t* codes = (p_num > 0U) ? ds.codes_col_major().data() : nullptr;
    const std::uint8_t* ctr_bits = ws.mvs_ctr_bits.data();
    // Level by level over contiguous rows (a symmetric tree shares one split per level), with the
    // evaluator's predicates, so every row lands where prediction puts it.
    const std::size_t depth = [&tree] {
        std::size_t d = 0U;
        while ((std::size_t{1} << d) < tree.n_leaves) {
            ++d;
        }
        return d;
    }();
    const std::uint8_t* bins = ds.bins_col_major().data();
    const auto& f2n = ws.feature_to_num_idx;
    const auto route_chunk = [&](std::size_t r0, std::size_t r1) noexcept {
        std::memset(leaf_of + r0, 0, r1 - r0);
        for (std::size_t d = 0U; d < depth; ++d) {
            // The level's split: node d (oblivious form) or the level's first node (full form).
            const Node& nd = tree.nodes[tree.oblivious ? d : (std::size_t{1} << d) - 1U];
            if (nd.kind == NodeKind::Axis) {
                const std::int16_t* col = codes + f2n[nd.feature] * n;
                const std::uint16_t thr = nd.threshold_u16;
                const std::uint8_t nan_right = nd.nan_go_left ? 0U : 1U;
                for (std::size_t i = r0; i < r1; ++i) {
                    const std::uint16_t u = Q16Quantizer::to_unsigned_code(col[i]);
                    const std::uint8_t right =
                        (u == kQ16NanCode) ? nan_right : static_cast<std::uint8_t>(u >= thr);
                    leaf_of[i] = static_cast<std::uint8_t>((leaf_of[i] << 1U) | right);
                }
            } else if (nd.kind == NodeKind::Ctr) {
                for (std::size_t i = r0; i < r1; ++i) {
                    const auto right = static_cast<std::uint8_t>((ctr_bits[i] >> d) & 1U);
                    leaf_of[i] = static_cast<std::uint8_t>((leaf_of[i] << 1U) | right);
                }
            } else if (nd.kind == NodeKind::Categorical) {
                const std::uint8_t* col = bins + static_cast<std::size_t>(nd.feature) * n;
                const CatBitset& bs = tree.cat_bitsets[nd.cat_bitset_offset];
                for (std::size_t i = r0; i < r1; ++i) {
                    const std::uint8_t right = cat_bitset_test(bs, col[i]) ? 0U : 1U;
                    leaf_of[i] = static_cast<std::uint8_t>((leaf_of[i] << 1U) | right);
                }
            } else if (nd.oblique_k <= 3U) {
                const std::uint8_t k = nd.oblique_k;
                const std::int16_t* c0 = codes + f2n[nd.oblique_features[0]] * n;
                const std::int16_t* c1 = codes + f2n[nd.oblique_features[1]] * n;
                const std::int16_t* c2 = (k == 3U) ? codes + f2n[nd.oblique_features[2]] * n : c0;
                const std::int32_t w0 = nd.oblique_weights[0];
                const std::int32_t w1 = nd.oblique_weights[1];
                const std::int32_t w2 = (k == 3U) ? nd.oblique_weights[2] : 0;
                const std::int32_t thr = nd.threshold_i32;
                const std::uint8_t nan_right = nd.nan_go_left ? 0U : 1U;
                for (std::size_t i = r0; i < r1; ++i) {
                    const std::int16_t x0 = c0[i];
                    const std::int16_t x1 = c1[i];
                    const std::int16_t x2 = c2[i];
                    const bool miss = x0 == kQ16SignedNanCode || x1 == kQ16SignedNanCode ||
                                      x2 == kQ16SignedNanCode;
                    const std::int32_t p = w0 * x0 + w1 * x1 + w2 * x2;
                    const std::uint8_t right =
                        miss ? nan_right : static_cast<std::uint8_t>(p >= thr);
                    leaf_of[i] = static_cast<std::uint8_t>((leaf_of[i] << 1U) | right);
                }
            } else {
                const auto& ov = tree.oblique_overflow[nd.overflow_offset];
                const std::uint8_t nan_right = nd.nan_go_left ? 0U : 1U;
                for (std::size_t i = r0; i < r1; ++i) {
                    std::int64_t acc = 0;
                    bool miss = false;
                    for (std::size_t q = 0U; q < ov.features.size(); ++q) {
                        const std::int16_t c = codes[f2n[ov.features[q]] * n + i];
                        if (c == kQ16SignedNanCode) {
                            miss = true;
                            break;
                        }
                        acc +=
                            static_cast<std::int64_t>(ov.weights[q]) * static_cast<std::int64_t>(c);
                    }
                    const std::uint8_t right =
                        miss ? nan_right : static_cast<std::uint8_t>(acc >= ov.threshold_i64);
                    leaf_of[i] = static_cast<std::uint8_t>((leaf_of[i] << 1U) | right);
                }
            }
        }
    };
    constexpr std::size_t kChunk = 16384U;
    const std::size_t n_chunks = (n + kChunk - 1U) / kChunk;
    const int n_threads = std::max(resolve_num_threads(params.n_jobs), 1);
    if (n_threads > 1 && n_chunks > 1U) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
            const std::size_t r0 = static_cast<std::size_t>(c) * kChunk;
            route_chunk(r0, std::min(n, r0 + kChunk));
        }
    } else {
        route_chunk(0U, n);
    }
    static const bool check = std::getenv("MITER_EXP_MVS_CHECK") != nullptr;
    if (check) {
        std::size_t bad = 0U;
        for (std::size_t t = 0U; t < ws.mvs_n_root; ++t) {
            bad += (leaf_of[ws.row_indices[t]] != ws.sym.leaf_ids[t]) ? 1U : 0U;
        }
        if (bad > 0U) {
            std::fprintf(stderr, "MVS check: %zu of %zu sample rows routed differently\n", bad,
                         ws.mvs_n_root);
        }
    }
}

void mvs_update_eff(TreeWorkspace& ws, std::size_t L, const double* G_all, const double* H_all,
                    double lam) {
    const MvsFlags& mf = mvs_flags();
    double num = 0.0;
    double den = 0.0;
    for (std::size_t l = 0U; l < L; ++l) {
        const double da = H_all[l] + lam;
        const double ds = ws.mvs_samp_h[l] + lam;
        const double ua = (da > 0.0) ? (-G_all[l] / da) : 0.0;
        const double us = (ds > 0.0) ? (-ws.mvs_samp_g[l] / ds) : 0.0;
        const double d = us - ua;
        num += da * d * d;
        den += da * ua * ua;
    }
    const double eff = (den > 0.0) ? std::clamp(1.0 - num / den, -1.0, 1.0) : 1.0;
    const double a = mf.eff_ema;
    ws.mvs_eff_ema = (1.0 - a) * ws.mvs_eff_ema + a * eff;
    ++ws.mvs_eff_trees;
    if (ws.mvs_eff_trees >= mf.eff_warm && ws.mvs_eff_ema < mf.eff_thr) {
        ws.mvs_rate_mult *= 2.0;
        ws.mvs_eff_ema = 1.0;
        ws.mvs_eff_trees = 0U;
    }
}

Tree grow_tree(const Dataset& ds, const float* g, const float* h, const Params& params,
               std::size_t tree_index, TreeWorkspace& ws, double* train_scores,
               const CtrGrowContext* ctr_ctx) {
    const std::size_t n = ds.n_rows();
    const auto max_leaves = static_cast<std::size_t>(std::max(params.num_leaves, 1));
    const bool bagging = params.bagging_fraction < 1.0;
    const std::size_t k_out =
        (ws.mvs_score_g != nullptr && ws.mvs_score_k > 0U) ? ws.mvs_score_k : 1U;
    bool mvs_on =
        params.grow_policy == GrowPolicy::Symmetric && !bagging && ws.mvs_ready &&
        mvs_effective_rate(mvs_flags(), n, ws.mvs_rate_mult, ds.n_features(), k_out) > 0.0;
    ws.mvs_rate_override = 0.0;
    if (mvs_on && mvs_flags().gate_snr) {
        // gate=snr: the rate follows the previous tree's signal-to-noise ratio; all rows when
        // it exceeds rmax= (nothing left to gain).
        const double r = mvs_gate_rate(n, g, ws);
        if (r > 0.0 && r <= mvs_flags().rmax) {
            ws.mvs_rate_override = r;
        } else {
            mvs_on = false;
            ++mvs_stats().trees;
            ++mvs_stats().full;
            mvs_stats().add_rows(1.0);
        }
    }
    std::size_t n_root = n;
    if (bagging) {
        n_root = draw_bag(params, tree_index, n, ws.row_indices.data(), ws.oob_rows);
    } else if (!mvs_on) {
        std::iota(ws.row_indices.begin(), ws.row_indices.end(), 0U);
    }
    if (params.feature_fraction < 1.0) {
        select_features(params, tree_index, ws);
    }
    ws.mvs_active = false;
    if (mvs_on) {
        const MvsFlags& mf = mvs_flags();
        ws.mvs_try_mult = 1.0;
        ++mvs_stats().trees;
        for (;;) {
            n_root = mvs_draw(ds, params, tree_index, n, g, h, ws);
            ++mvs_stats().tries;
            mvs_stats().add_rows(static_cast<double>(n_root) / static_cast<double>(n));
            // The oblique search reads the sample's codes from one contiguous matrix.
            const std::size_t p_num = ds.n_num_features();
            if (params.m_mult > 0 && ws.oblique.cur_m > 0U && p_num > 0U && n_root > 0U) {
                ws.mvs_codes.resize(p_num * n_root);
                const std::int16_t* src = ds.codes_col_major().data();
                const std::uint32_t* rows = ws.row_indices.data();
                [[maybe_unused]] const int nt = std::max(resolve_num_threads(params.n_jobs), 1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1 && p_num > 1U)
#endif
                for (std::ptrdiff_t fs = 0; fs < static_cast<std::ptrdiff_t>(p_num); ++fs) {
                    const auto f = static_cast<std::size_t>(fs);
                    const std::int16_t* col = src + f * n;
                    std::int16_t* dst = ws.mvs_codes.data() + f * n_root;
                    for (std::size_t t = 0U; t < n_root; ++t) {
                        dst[t] = col[rows[t]];
                    }
                }
            } else {
                ws.mvs_codes.clear();
            }
            ws.mvs_n_root = n_root;
            ws.mvs_active = true;
            ws.mvs_pre_gathered = true;
            if (ctr_ctx != nullptr && ds.n_cat_features() > 0U) {
                ws.mvs_ctr_bits.assign(n, 0U);
            }
            ws.mvs_rule_fail = false;
            Tree t = grow_symmetric_tree(ds, g, h, params, tree_index, ws, n_root, true, nullptr,
                                         ctr_ctx);
            ws.mvs_pre_gathered = false;
            if (!ws.mvs_rule_fail) {
                ws.sym.samp_codes_stride = 0U;
                if (train_scores != nullptr) {
                    mvs_finish_tree(ds, params, t, g, h, ws, train_scores);
                }
                return t;
            }
            // rule=se: the split choice was within the sampling noise; a sample twice as large.
            if (mf.sticky) {
                ws.mvs_rate_mult *= 2.0;
            } else {
                ws.mvs_try_mult *= 2.0;
            }
            if (mvs_effective_rate(mf, n, ws.mvs_rate_mult * ws.mvs_try_mult, ds.n_features(),
                                   k_out) <= 0.0) {
                break;
            }
        }
        // All rows: the base's tree.
        ws.mvs_active = false;
        ws.mvs_try_mult = 1.0;
        ws.mvs_rule_fail = false;
        ws.sym.samp_codes_stride = 0U;
        ++mvs_stats().full;
        mvs_stats().add_rows(1.0);
        n_root = n;
        std::iota(ws.row_indices.begin(), ws.row_indices.end(), 0U);
        Tree full_tree = grow_symmetric_tree(ds, g, h, params, tree_index, ws, n_root, false,
                                             train_scores, ctr_ctx);
        // lam=cb's state for the next draw comes from this tree (the port left it stale).
        mvs_set_last_leaf(full_tree, ws);
        return full_tree;
    }
    if (params.grow_policy == GrowPolicy::Symmetric) {
        return grow_symmetric_tree(ds, g, h, params, tree_index, ws, n_root, bagging, train_scores,
                                   ctr_ctx);
    }

    Tree tree;
    tree.nodes.reserve(2U * max_leaves);
    tree.nodes.push_back(Node{});

    std::vector<LeafState> leaves;
    leaves.reserve(max_leaves);

    const std::uint8_t* bins_base = ds.bins_col_major().data();
    const std::size_t p_num = ds.n_num_features();
    const std::int16_t* codes_base = (p_num > 0U) ? ds.codes_col_major().data() : nullptr;

    // MITER_EXP_EBCAT: this tree's noise variance v = sum g^2 / sum h over its rows (serial, in
    // row order: the same at any thread count).
    ws.ebcat_v = -1.0;
    if (ws.ebcat && ds.n_cat_features() > 0U) {
        double sg2 = 0.0;
        double sh = 0.0;
        for (std::size_t t = 0; t < n_root; ++t) {
            const std::size_t r = bagging ? ws.row_indices[t] : t;
            const auto gv = static_cast<double>(g[r]);
            sg2 += gv * gv;
            sh += static_cast<double>(h[r]);
        }
        ws.ebcat_v = (sh > 0.0 && std::isfinite(sg2 / sh)) ? sg2 / sh : 0.0;
    }

    LeafState root;
    root.node_id = 0U;
    root.start = 0U;
    root.end = static_cast<std::uint32_t>(n_root);
    root.depth = 0;
    root.hist_slot = 0U;
    if (!bagging) {
        sum_leaf_stats_contiguous(g, h, n_root, params.n_jobs, ws, root.g_sum, root.h_sum);
    } else {
        sum_leaf_stats(ws.row_indices.data(), root.start, root.end, g, h, params.n_jobs, ws,
                       root.g_sum, root.h_sum);
    }

    const bool root_can_split = (max_leaves > 1U) &&
                                (params.max_depth < 0 || root.depth < params.max_depth) &&
                                (static_cast<std::int32_t>(n_root) >= 2 * params.min_data_in_leaf);
    if (root_can_split) {
        if (!bagging) {
            if (ws.layout.total_bins > 0U) {
                build_axis_histograms(ds, ws.layout, ws.row_indices.data(), n, true, g, h,
                                      ws.g_ordered.data(), ws.h_ordered.data(), ws.pool.slot(0),
                                      params.n_jobs, ws.axis_wave_hists.data(), false);
            }
            root.split =
                evaluate_leaf_splits(ds, root, codes_base, 0U, true, g, h, tree_index, params, ws);
        } else {
            // The bag is a row subset: gradients are gathered into bag order.
            gather_leaf_gh(ws.row_indices.data(), n_root, g, h, params.n_jobs, ws.g_ordered.data(),
                           ws.h_ordered.data());
            if (ws.layout.total_bins > 0U) {
                build_axis_histograms(ds, ws.layout, ws.row_indices.data(), n_root, false, g, h,
                                      ws.g_ordered.data(), ws.h_ordered.data(), ws.pool.slot(0),
                                      params.n_jobs, ws.axis_wave_hists.data(), true);
            }
            root.split = evaluate_leaf_splits(ds, root, codes_base, 0U, false, ws.g_ordered.data(),
                                              ws.h_ordered.data(), tree_index, params, ws);
        }
    }
    leaves.push_back(root);

    std::size_t next_slot = 1U;
    const bool use_work_gh = !bagging && (ws.work_g.size() == n);
    const bool use_work_codes = !bagging && (p_num > 0U) && (ws.work_codes.size() == p_num * n);

    while (leaves.size() < max_leaves) {
        std::size_t best_leaf_idx = leaves.size();
        double best_gain = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < leaves.size(); ++i) {
            if (leaves[i].split.valid && leaves[i].split.gain > best_gain) {
                best_gain = leaves[i].split.gain;
                best_leaf_idx = i;
            }
        }
        if (best_leaf_idx == leaves.size()) {
            break;
        }

        const LeafState parent = leaves[best_leaf_idx];
        const auto& split = parent.split;
        const int child_depth = parent.depth + 1;
        const bool will_continue = (leaves.size() + 1U < max_leaves) &&
                                   (params.max_depth < 0 || child_depth < params.max_depth);
        const bool children_allow_oblique =
            (params.m_mult > 0) &&
            (params.oblique_max_depth < 0 || child_depth <= params.oblique_max_depth) &&
            (ws.oblique.cur_m > 0U);
        const bool need_gh_children = will_continue && use_work_gh && children_allow_oblique &&
                                      (parent.depth == 0 || parent.gh_packed);
        const bool need_codes_children = will_continue && use_work_codes && children_allow_oblique;
        const bool need_save_flags = need_gh_children || need_codes_children;

        std::uint32_t nl = 0U;
        if (split.kind == NodeKind::Axis) {
            const std::uint8_t* col = bins_base + static_cast<std::size_t>(split.axis.feature) * n;
            const auto& binner = ds.binner(split.axis.feature);
            nl = partition_leaf_rows_axis(ws.row_indices.data(), parent.start, parent.end, col,
                                          split.axis, binner.nan_bin(), binner.has_nan,
                                          params.n_jobs, need_save_flags, ws);
        } else if (split.kind == NodeKind::Categorical) {
            const std::uint8_t* col = bins_base + static_cast<std::size_t>(split.cat.feature) * n;
            nl = partition_leaf_rows_cat(ws.row_indices.data(), parent.start, parent.end, col,
                                         split.cat.left_bitset, params.n_jobs, need_save_flags, ws);
        } else {
            const bool parent_codes_contig = !bagging && ((parent.depth == 0) || use_work_codes);
            const std::int16_t* parent_codes_ptr =
                (parent.depth == 0 || !use_work_codes) ? codes_base : ws.work_codes.data();
            const std::size_t parent_codes_off = parent_codes_contig ? parent.start : 0U;
            nl = partition_leaf_rows_oblique(ws.row_indices.data(), parent.start, parent.end,
                                             parent_codes_ptr, n, parent_codes_off,
                                             parent_codes_contig, split.oblique, params.n_jobs,
                                             need_save_flags, ws);
        }

        const std::uint32_t mid = parent.start + nl;
        const std::uint32_t nr = parent.end - mid;
        const auto n_parent = static_cast<std::size_t>(parent.end - parent.start);

        if (need_gh_children) {
            const float* src_g = (parent.depth == 0) ? g : ws.work_g.data();
            const float* src_h = (parent.depth == 0) ? h : ws.work_h.data();
            partition_work_gh(src_g, src_h, ws.work_g.data(), ws.work_h.data(), parent.start,
                              n_parent, nl, params.n_jobs, ws);
        }
        if (need_codes_children) {
            const std::int16_t* src_codes = (parent.depth == 0) ? codes_base : ws.work_codes.data();
            partition_work_codes(src_codes, ws.work_codes.data(), n,
                                 ws.oblique.eligible_num_indices, parent.start, n_parent, nl,
                                 params.n_jobs, ws);
        }

        const auto left_node_id = static_cast<std::uint32_t>(tree.nodes.size());
        const auto right_node_id = left_node_id + 1U;
        tree.nodes.push_back(Node{});
        tree.nodes.push_back(Node{});

        Node& pnode = tree.nodes[parent.node_id];
        pnode.kind = split.kind;
        pnode.left_child = left_node_id;
        pnode.right_child = right_node_id;
        pnode.split_gain = split.gain;

        if (split.kind == NodeKind::Axis) {
            pnode.nan_go_left = split.axis.nan_go_left;
            pnode.feature = split.axis.feature;
            pnode.threshold_u16 = split.axis.threshold_u16;
        } else if (split.kind == NodeKind::Categorical) {
            pnode.nan_go_left = split.cat.default_go_left;
            pnode.feature = split.cat.feature;
            pnode.cat_bitset_offset = static_cast<std::uint32_t>(tree.cat_bitsets.size());
            tree.cat_bitsets.push_back(split.cat.left_bitset);
        } else {
            const auto& ob = split.oblique;
            pnode.nan_go_left = ob.nan_go_left;
            pnode.oblique_k = ob.k;
            if (ob.k <= 3U) {
                for (std::uint8_t q = 0; q < ob.k; ++q) {
                    pnode.oblique_features[q] = ob.features[q];
                    pnode.oblique_weights[q] = ob.weights[q];
                }
                pnode.threshold_i32 = static_cast<std::int32_t>(ob.threshold);
            } else {
                pnode.overflow_offset = static_cast<std::uint32_t>(tree.oblique_overflow.size());
                ObliqueOverflow ov;
                ov.features.assign(ob.features, ob.features + ob.k);
                ov.weights.assign(ob.weights, ob.weights + ob.k);
                ov.threshold_i64 = ob.threshold;
                tree.oblique_overflow.push_back(std::move(ov));
            }
        }

        LeafState left_leaf;
        left_leaf.node_id = left_node_id;
        left_leaf.start = parent.start;
        left_leaf.end = mid;
        left_leaf.depth = child_depth;

        LeafState right_leaf;
        right_leaf.node_id = right_node_id;
        right_leaf.start = mid;
        right_leaf.end = parent.end;
        right_leaf.depth = child_depth;

        const bool work_gh_ready = need_gh_children;
        left_leaf.gh_packed = work_gh_ready;
        right_leaf.gh_packed = work_gh_ready;
        if (nl <= nr) {
            if (work_gh_ready) {
                sum_leaf_stats_contiguous(ws.work_g.data() + left_leaf.start,
                                          ws.work_h.data() + left_leaf.start, nl, params.n_jobs, ws,
                                          left_leaf.g_sum, left_leaf.h_sum);
            } else {
                sum_leaf_stats(ws.row_indices.data(), left_leaf.start, left_leaf.end, g, h,
                               params.n_jobs, ws, left_leaf.g_sum, left_leaf.h_sum);
            }
            right_leaf.g_sum = parent.g_sum - left_leaf.g_sum;
            right_leaf.h_sum = parent.h_sum - left_leaf.h_sum;
        } else {
            if (work_gh_ready) {
                sum_leaf_stats_contiguous(ws.work_g.data() + right_leaf.start,
                                          ws.work_h.data() + right_leaf.start, nr, params.n_jobs,
                                          ws, right_leaf.g_sum, right_leaf.h_sum);
            } else {
                sum_leaf_stats(ws.row_indices.data(), right_leaf.start, right_leaf.end, g, h,
                               params.n_jobs, ws, right_leaf.g_sum, right_leaf.h_sum);
            }
            left_leaf.g_sum = parent.g_sum - right_leaf.g_sum;
            left_leaf.h_sum = parent.h_sum - right_leaf.h_sum;
        }

        if (will_continue) {
            const std::size_t small_slot = next_slot++;
            const std::size_t large_slot = parent.hist_slot;

            auto eval_children = [&](LeafState& small_leaf, LeafState& large_leaf) noexcept {
                small_leaf.hist_slot = small_slot;
                large_leaf.hist_slot = large_slot;
                const auto n_small = static_cast<std::size_t>(small_leaf.end - small_leaf.start);
                const auto n_large = static_cast<std::size_t>(large_leaf.end - large_leaf.start);
                const bool codes_ready = need_codes_children;
                const std::int16_t* c_ptr = codes_ready ? ws.work_codes.data() : codes_base;
                const std::size_t s_off = codes_ready ? small_leaf.start : 0U;
                const std::size_t l_off = codes_ready ? large_leaf.start : 0U;

                if (work_gh_ready) {
                    float* s_g = ws.work_g.data() + small_leaf.start;
                    float* s_h = ws.work_h.data() + small_leaf.start;
                    if (ws.layout.total_bins > 0U) {
                        build_axis_histograms(ds, ws.layout,
                                              ws.row_indices.data() + small_leaf.start, n_small,
                                              false, g, h, s_g, s_h, ws.pool.slot(small_slot),
                                              params.n_jobs, ws.axis_wave_hists.data(), true);
                        subtract_histograms(ws.pool.slot(large_slot),
                                            ws.pool.slot(parent.hist_slot),
                                            ws.pool.slot(small_slot), ws.layout.total_bins);
                    }
                    small_leaf.split =
                        evaluate_leaf_splits(ds, small_leaf, c_ptr, s_off, codes_ready, s_g, s_h,
                                             tree_index, params, ws);
                    float* l_g = ws.work_g.data() + large_leaf.start;
                    float* l_h = ws.work_h.data() + large_leaf.start;
                    large_leaf.split =
                        evaluate_leaf_splits(ds, large_leaf, c_ptr, l_off, codes_ready, l_g, l_h,
                                             tree_index, params, ws);
                } else {
                    if (ws.layout.total_bins > 0U) {
                        build_axis_histograms(ds, ws.layout,
                                              ws.row_indices.data() + small_leaf.start, n_small,
                                              false, g, h, ws.g_ordered.data(), ws.h_ordered.data(),
                                              ws.pool.slot(small_slot), params.n_jobs,
                                              ws.axis_wave_hists.data(), false);
                        subtract_histograms(ws.pool.slot(large_slot),
                                            ws.pool.slot(parent.hist_slot),
                                            ws.pool.slot(small_slot), ws.layout.total_bins);
                    } else {
                        gather_leaf_gh(ws.row_indices.data() + small_leaf.start, n_small, g, h,
                                       params.n_jobs, ws.g_ordered.data(), ws.h_ordered.data());
                    }
                    small_leaf.split = evaluate_leaf_splits(
                        ds, small_leaf, c_ptr, s_off, codes_ready, ws.g_ordered.data(),
                        ws.h_ordered.data(), tree_index, params, ws);

                    const bool large_needs_oblique =
                        children_allow_oblique &&
                        (static_cast<std::int32_t>(n_large) >= 2 * params.min_data_in_leaf);
                    if (large_needs_oblique) {
                        gather_leaf_gh(ws.row_indices.data() + large_leaf.start, n_large, g, h,
                                       params.n_jobs, ws.g_ordered.data(), ws.h_ordered.data());
                    }
                    large_leaf.split = evaluate_leaf_splits(
                        ds, large_leaf, c_ptr, l_off, codes_ready, ws.g_ordered.data(),
                        ws.h_ordered.data(), tree_index, params, ws);
                }
            };

            if (nl <= nr) {
                eval_children(left_leaf, right_leaf);
            } else {
                eval_children(right_leaf, left_leaf);
            }
        }

        leaves[best_leaf_idx] = left_leaf;
        leaves.push_back(right_leaf);
    }

    tree.n_leaves = static_cast<std::uint32_t>(leaves.size());
    const double lr = params.learning_rate;
    const double lam = params.lambda_l2;
    const int n_threads = resolve_num_threads(params.n_jobs);

    for (const auto& leaf : leaves) {
        double gs = 0.0;
        double hs = 0.0;
        sum_leaf_stats(ws.row_indices.data(), leaf.start, leaf.end, g, h, params.n_jobs, ws, gs,
                       hs);
        const double val = lr * (-gs / (hs + lam));
        tree.nodes[leaf.node_id].kind = NodeKind::Leaf;
        tree.nodes[leaf.node_id].leaf_value = val;
        if (train_scores != nullptr) {
            const std::uint32_t* rows_ptr = ws.row_indices.data();
            const std::size_t n_leaf = static_cast<std::size_t>(leaf.end - leaf.start);
            if (n_threads > 1 && n_leaf >= 32768U) {
                const std::size_t n_chunks = (n_leaf + kDetChunkRows - 1U) / kDetChunkRows;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
                for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
                    const std::size_t t0 = static_cast<std::size_t>(leaf.start) +
                                           static_cast<std::size_t>(c) * kDetChunkRows;
                    const std::size_t t1 =
                        std::min(t0 + kDetChunkRows, static_cast<std::size_t>(leaf.end));
                    for (std::size_t t = t0; t < t1; ++t) {
                        train_scores[rows_ptr[t]] += val;
                    }
                }
            } else {
                for (std::uint32_t t = leaf.start; t < leaf.end; ++t) {
                    train_scores[rows_ptr[t]] += val;
                }
            }
        }
    }

    if (bagging && train_scores != nullptr && !ws.oob_rows.empty()) {
        // Rows outside the bag follow the finished tree, exactly as prediction would.
        const std::int16_t* codes = (p_num > 0U) ? ds.codes_col_major().data() : nullptr;
        Evaluator::add_tree_predictions_from_codes(tree, codes, n, p_num, ws.feature_to_num_idx,
                                                   train_scores, bins_base, params.n_jobs,
                                                   ws.oob_rows.data(), ws.oob_rows.size());
    }

    return tree;
}

Tree grow_axis_tree(const Dataset& ds, const float* g, const float* h, const Params& params,
                    TreeWorkspace& ws, double* train_scores) {
    Params ax = params;
    ax.m_mult = 0;
    return grow_tree(ds, g, h, ax, 0U, ws, train_scores);
}

} // namespace miter
